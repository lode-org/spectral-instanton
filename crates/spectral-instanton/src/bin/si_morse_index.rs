//! Morse index and cold-rate measurements (serial, one thread).
//!
//! ```text
//! si-morse-index --surface proton --temperature 150 --samples 6
//! si-morse-index --surface cbe --temperature 100 --samples 6
//! ```
//!
//! `--temperature` is the nominal pre-CODATA i-PI 3.3.1 referee temperature.
//! The solver rescales it so CODATA 2018 `k_B` produces the referee's `beta`.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use spectral_instanton::{
    cbe_masses, certify_instanton, cold_ln_kappa, coupled_masses, fluctuation_nq,
    malonaldehyde_morse_index, morse_certificate, pre_codata_kelvin, CbePes, ChirpMap, ColdRate,
    ColdSystem, CoupledWell, Pes, KB_DEFAULT,
};

// House referees from the independent H + CH4 bead ladder in
// docs/measurements/h2h-lineb.md.
const CBE_LN_150: f64 = 11.45022621209;
const CBE_LN_100: f64 = 28.543903951198;

// House referees from the independent pure-mpmath Gel'fand-Yaglom calculation
// in scripts/si/proton_gy_referee.py of the paper repository.
const PROTON_LN_150: f64 = 1114.3970945219859;
const PROTON_LN_100: f64 = 2150.6218435445658;
const PROTON_LN_50: f64 = 5274.9484154905357;

/// Coupled-well saddle and minima, matching `cold_hybrid_bench.proton_inputs`.
const PROTON_SADDLE: [f64; 2] = [0.0, 0.0];
const PROTON_MINIMA: [f64; 4] = [-5.0, 5.0, 5.0, 5.0];

fn minimum_energies<P: Pes>(
    pes: &mut P,
    minima: &[f64],
    n_dof: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if minima.is_empty() || n_dof == 0 || minima.len() % n_dof != 0 {
        return Err("minima length".into());
    }
    let n_geom = minima.len() / n_dof;
    let got = pes.evaluate(minima, n_geom, n_dof, 1);
    let gradient = got
        .gradient
        .as_ref()
        .ok_or("the minimum gradient is missing")?;
    if gradient.len() != minima.len() || got.energy.len() != n_geom {
        return Err("the minimum gradient length does not match".into());
    }
    if gradient
        .iter()
        .chain(got.energy.iter())
        .any(|value| !value.is_finite())
    {
        return Err("a minimum energy or gradient was not finite".into());
    }
    Ok(())
}

fn saddle_energy<P: Pes>(
    pes: &mut P,
    saddle: &[f64],
    n_dof: usize,
) -> Result<f64, Box<dyn std::error::Error>> {
    let spot = pes.evaluate(saddle, 1, n_dof, 1);
    let gradient = spot
        .gradient
        .as_ref()
        .ok_or("the saddle gradient is missing")?;
    let e_ts = spot
        .energy
        .first()
        .copied()
        .filter(|value| value.is_finite())
        .ok_or("the saddle energy is missing")?;
    if gradient.iter().any(|value| !value.is_finite()) {
        return Err("the saddle gradient was not finite".into());
    }
    Ok(e_ts)
}

struct Args {
    surface: String,
    temperature: f64,
    samples: usize,
}

fn usage() -> ! {
    eprintln!(
        "usage: si-morse-index --surface proton|cbe|malonaldehyde --temperature K --samples N (N >= 6)"
    );
    std::process::exit(2);
}

fn parse_args() -> Args {
    let argv: Vec<String> = env::args().collect();
    let mut surface: Option<String> = None;
    let mut temperature: Option<f64> = None;
    let mut samples: Option<usize> = None;
    let mut index = 1usize;
    while index < argv.len() {
        match argv[index].as_str() {
            "--surface" => {
                index += 1;
                surface = argv.get(index).cloned();
            }
            "--temperature" => {
                index += 1;
                temperature = argv.get(index).and_then(|s| s.parse().ok());
            }
            "--samples" => {
                index += 1;
                samples = argv.get(index).and_then(|s| s.parse().ok());
            }
            _ => usage(),
        }
        index += 1;
    }
    let surface = match surface {
        Some(s) if s == "proton" || s == "cbe" || s == "malonaldehyde" => s,
        _ => usage(),
    };
    let temperature = match temperature {
        Some(t) if t.is_finite() && t > 0.0 => t,
        _ => usage(),
    };
    let samples = match samples {
        Some(n) if n >= 6 => n,
        _ => usage(),
    };
    Args {
        surface,
        temperature,
        samples,
    }
}

fn quartiles(values: &mut [f64]) -> (f64, f64, f64) {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let median = values[n / 2];
    let q1 = values[n / 4];
    let q3 = values[(3 * n) / 4];
    (median, q1, q3)
}

fn proton_reference(temperature: f64) -> Result<f64, Box<dyn std::error::Error>> {
    let reference = match temperature {
        t if (t - 150.0).abs() == 0.0 => PROTON_LN_150,
        t if (t - 100.0).abs() == 0.0 => PROTON_LN_100,
        t if (t - 50.0).abs() == 0.0 => PROTON_LN_50,
        _ => return Err("proton reference is tabulated at 150 K, 100 K, and 50 K".into()),
    };
    Ok(reference)
}

struct SturmCert {
    negative: usize,
    zero: usize,
    sturm_oscillations: usize,
    sturm_conjugates: usize,
    sturm_maslov: usize,
}

fn morse_on_cold_orbit<P: Pes>(
    row: &ColdRate,
    beta: f64,
    masses: &[f64],
    n_remove: usize,
    pes: &mut P,
) -> Result<SturmCert, Box<dyn std::error::Error>> {
    let d = masses.len();
    let nodes = fluctuation_nq(row.k_count);
    let times: Vec<f64> = (0..nodes).map(|j| beta * j as f64 / nodes as f64).collect();
    let map = ChirpMap::new(row.theta_star, row.sigma)?;
    let phases: Vec<f64> = times
        .iter()
        .map(|tau| {
            let theta = 2.0 * std::f64::consts::PI * tau / beta;
            map.forward(if theta > std::f64::consts::PI {
                2.0 * std::f64::consts::PI - theta
            } else {
                theta
            })
        })
        .collect::<Result<_, _>>()?;
    let mut path = vec![0.0; nodes * d];
    for (node, phase) in phases.iter().enumerate() {
        for mode in 0..row.k_count {
            let weight = rgsafemath_core::cos_certified(mode as f64 * phase);
            for coordinate in 0..d {
                path[node * d + coordinate] += weight * row.coeff[mode * d + coordinate];
            }
        }
    }
    let (morse, _) = morse_certificate(
        &row.coeff,
        row.k_count,
        beta,
        &times,
        &path,
        masses,
        pes,
        n_remove,
        Some(map),
    )?;
    if n_remove == 1 {
        certify_instanton(&morse)?;
    }
    Ok(SturmCert {
        negative: morse.negative,
        zero: morse.zero,
        sturm_oscillations: morse.oscillations,
        sturm_conjugates: morse.conjugate.len(),
        sturm_maslov: morse.maslov,
    })
}

fn proton_once(temperature: f64) -> Result<ColdMeasureRow, Box<dyn std::error::Error>> {
    let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
    let masses = coupled_masses();
    let d = masses.len();
    let mut pes = CoupledWell::new(1.0);
    minimum_energies(&mut pes, &PROTON_MINIMA, d)?;
    let e_ts = saddle_energy(&mut pes, &PROTON_SADDLE, d)?;
    let system = ColdSystem {
        masses: &masses,
        x_ts: &PROTON_SADDLE,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let started = Instant::now();
    let row = cold_ln_kappa(&mut pes, &system, beta)?;
    let sturm = morse_on_cold_orbit(&row, beta, &masses, 1, &mut pes)?;
    let wall_s = started.elapsed().as_secs_f64();
    let reference = proton_reference(temperature)?;
    let gap = (row.log_kappa - reference).abs();
    let bar = row.bar;
    if gap > bar {
        return Err(format!("proton ln kappa gap {gap} exceeds the certified bar {bar}").into());
    }
    Ok(ColdMeasureRow {
        ln_kappa: row.log_kappa,
        reference,
        gap,
        bar,
        log_det: row.log_det,
        action: row.action,
        forces: row.forces,
        hvps: row.hvps,
        det_hvps: row.det_hvps,
        sturm,
        wall_s,
    })
}

fn cbe_once(temperature: f64) -> Result<ColdMeasureRow, Box<dyn std::error::Error>> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located().map_err(|e| format!("libcbe: {e}"))?;
    let bytes = std::fs::read(manifest.join("testdata/cbe_saddle_x.f64"))?;
    let mut saddle = vec![0.0; bytes.len() / 8];
    for (slot, chunk) in saddle.iter_mut().zip(bytes.chunks_exact(8)) {
        *slot = f64::from_le_bytes(chunk.try_into()?);
    }
    let masses = cbe_masses();
    let d = masses.len();
    minimum_energies(&mut pes, &saddle, d)?;
    let energy = saddle_energy(&mut pes, &saddle, d)?;
    let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
    let system = ColdSystem {
        masses: &masses,
        x_ts: &saddle,
        e_ts: energy,
        molecule: true,
        periodic: false,
    };
    let started = Instant::now();
    let row = cold_ln_kappa(&mut pes, &system, beta)?;
    let sturm = morse_on_cold_orbit(&row, beta, &masses, 7, &mut pes)?;
    let wall_s = started.elapsed().as_secs_f64();
    let reference = match temperature {
        t if (t - 150.0).abs() == 0.0 => CBE_LN_150,
        t if (t - 100.0).abs() == 0.0 => CBE_LN_100,
        _ => return Err("CBE reference is only tabulated at 150 K and 100 K".into()),
    };
    let gap = (row.log_kappa - reference).abs();
    let bar = row.bar;
    if gap > bar {
        return Err(
            format!("CBE ln kappa gap {gap} exceeds the tabulated certificate {bar}").into(),
        );
    }
    Ok(ColdMeasureRow {
        ln_kappa: row.log_kappa,
        reference,
        gap,
        bar,
        log_det: row.log_det,
        action: row.action,
        forces: row.forces,
        hvps: row.hvps,
        det_hvps: row.det_hvps,
        sturm,
        wall_s,
    })
}

struct ColdMeasureRow {
    ln_kappa: f64,
    reference: f64,
    gap: f64,
    bar: f64,
    log_det: f64,
    action: f64,
    forces: u64,
    hvps: u64,
    det_hvps: u64,
    sturm: SturmCert,
    wall_s: f64,
}

fn emit_row(
    surface: &str,
    temperature: f64,
    samples: usize,
    anchor: &ColdMeasureRow,
    wall_iqr: f64,
    wall_median: f64,
) {
    println!(
        "{{\"surface\":\"{surface}\",\"temperature\":{temperature},\"temperature_convention\":\"pre-CODATA i-PI 3.3.1\",\"beta_temperature_codata2018_K\":{:.16e},\"samples\":{samples},\"certificate\":\"cold_ln_kappa_and_sturm\",\"solver\":\"cold\",\"ln_kappa\":{:.16e},\"reference\":{:.16e},\"gap\":{:.16e},\"bar\":{:.16e},\"log_det\":{:.16e},\"action\":{:.16e},\"negative\":{},\"zero\":{},\"sturm_oscillations\":{},\"sturm_conjugates\":{},\"sturm_maslov\":{},\"forces\":{},\"hvps\":{},\"det_hvps\":{},\"wall_median_s\":{:.6},\"wall_iqr_s\":{:.6}}}",
        pre_codata_kelvin(temperature),
        anchor.ln_kappa,
        anchor.reference,
        anchor.gap,
        anchor.bar,
        anchor.log_det,
        anchor.action,
        anchor.sturm.negative,
        anchor.sturm.zero,
        anchor.sturm.sturm_oscillations,
        anchor.sturm.sturm_conjugates,
        anchor.sturm.sturm_maslov,
        anchor.forces,
        anchor.hvps,
        anchor.det_hvps,
        wall_median,
        wall_iqr,
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args();
    if args.surface == "malonaldehyde" {
        malonaldehyde_morse_index()?;
    }
    let mut rows = Vec::with_capacity(args.samples);
    for _ in 0..args.samples {
        let row = match args.surface.as_str() {
            "proton" => proton_once(args.temperature)?,
            "cbe" => cbe_once(args.temperature)?,
            _ => usage(),
        };
        rows.push(row);
    }
    let mut walls: Vec<f64> = rows.iter().map(|r| r.wall_s).collect();
    let (_, q1, q3) = quartiles(&mut walls);
    let wall_iqr = q3 - q1;
    let anchor = &rows[0];
    if args.surface == "proton" {
        eprintln!(
            "proton {t} K cold ln kappa {ln:.12} gap {gap:.3e} Morse {neg}/{zero} Sturm {osc}/{conj}/{maslov}",
            t = args.temperature,
            ln = anchor.ln_kappa,
            gap = anchor.gap,
            neg = anchor.sturm.negative,
            zero = anchor.sturm.zero,
            osc = anchor.sturm.sturm_oscillations,
            conj = anchor.sturm.sturm_conjugates,
            maslov = anchor.sturm.sturm_maslov,
        );
    }
    emit_row(
        &args.surface,
        args.temperature,
        args.samples,
        anchor,
        wall_iqr,
        walls[args.samples / 2],
    );
    Ok(())
}
