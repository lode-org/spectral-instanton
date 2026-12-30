//! Serial force counts at 150 K and 75 K.
//!
//! Every geometry is one rgpot callback. The saddle index is rgsaddle's
//! Lanczos check. The reactant is one warm L-BFGS session. The production
//! orbit step is indefinite Newton–Krylov on Hessian-vector products.
//! A temperature change follows
//! `dx/dβ` from one product solve, prolonging the cosine count of the
//! warmer orbit. Cosine counts grow until `ln κ` moves by no more than
//! the directional-product roundoff of the primed fluctuation.
//!
//! ```
//! si-same-host --cbe build/libcbe.so --saddle testdata/cbe_saddle_x.f64 --samples 6 --out build/same-host-forces.json
//! ```

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use spectral_instanton::{
    bracket_amplitude, cbe_masses, lowest_mode, relax_minimum, saddle_index, CbePes, OrbitMethod,
    OrbitSplit, Pes, RgpotGate, SiError, TemperatureClimb, KB_DEFAULT,
};

fn write_body(path: &std::path::Path, body: &str) -> Result<(), std::io::Error> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut file = fs::File::create(path)?;
    file.write_all(body.as_bytes())?;
    Ok(())
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--cbe", "--method", "--out", "--saddle", "--samples"],
        switches: &[],
        positional: false,
    });
    let cbe_path = PathBuf::from(arg("--cbe").ok_or("--cbe is required")?);
    let saddle_path = PathBuf::from(arg("--saddle").ok_or("--saddle is required")?);
    let out_path = PathBuf::from(arg("--out").ok_or("--out is required")?);
    let samples: usize = match arg("--samples") {
        Some(s) => s.parse()?,
        None => 6,
    };
    let method = match arg("--method").as_deref() {
        None | Some("newton") => OrbitMethod::Newton,
        Some("krylov") => OrbitMethod::Krylov,
        Some(other) => return Err(format!("--method {other}").into()),
    };
    let bytes = fs::read(&saddle_path)?;
    if bytes.len() % 8 != 0 {
        return Err("saddle file length is not a multiple of 8 bytes".into());
    }
    let x_ts: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|chunk| {
            f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect();
    let masses = cbe_masses();
    let mut body = String::from("{\n  \"samples\": [\n");
    for sample in 0..samples {
        let started = Instant::now();
        let row = one_sample(&cbe_path, &x_ts, &masses, method);
        let wall = started.elapsed().as_secs_f64();
        if sample > 0 {
            body.push_str(",\n");
        }
        body.push_str(&format!(
            "    {{\"sample\": {sample}, \"wall_s\": {wall:.6}, \"forces\": {}, \"forces_150\": {}, \"forces_75\": {}, \"hessians\": {}, \"hessian_force_cost\": {}, \"hits\": {}, \"hvp\": {}, \"index_negative\": {}, \"minimum_energy\": {}, \"cosines_150\": {}, \"cosines_75\": {}, \"grad_150\": {}, \"grad_75\": {}, \"log_rate\": {}, \"log_settled\": {}, \"prefactor_orbit\": {}, \"prefactor_forces\": {}, \"prefactor_hessians\": {}, \"prefactor_nq\": {}, \"split_150\": {}, \"split_100\": {}, \"split_75\": {}, \"stages\": {}, \"error\": {}}}",
            row.forces,
            row.forces_150,
            row.forces_75,
            row.hessians,
            row.hessian_force_cost,
            row.hits,
            row.hvp,
            row.index_negative,
            row.minimum_energy,
            row.cosines_150,
            row.cosines_75,
            row.grad_150,
            row.grad_75,
            match row.log_rate {
                Some(value) => format!("{value:.16e}"),
                None => "null".to_string(),
            },
            match row.log_settled {
                Some(true) => "true".to_string(),
                Some(false) => "false".to_string(),
                None => "null".to_string(),
            },
            row.prefactor_orbit,
            row.prefactor_forces,
            row.prefactor_hessians,
            row.prefactor_nq,
            split_json(&row.split_150),
            split_json(&row.split_100),
            split_json(&row.split_75),
            stage_json(&row.stages),
            json_string(&row.error),
        ));
        let finished = sample + 1;
        let mut snapshot = body.clone();
        snapshot.push_str("\n  ],\n  \"n\": ");
        snapshot.push_str(&finished.to_string());
        snapshot.push_str(",\n  \"temperatures_K\": [150, 100, 75, 50]\n}\n");
        write_body(&out_path, &snapshot)?;
        let log_rate = match row.log_rate {
            Some(value) => format!("{value:.6e}"),
            None => "null".to_string(),
        };
        let settled = match row.log_settled {
            Some(true) => "true",
            Some(false) => "false",
            None => "null",
        };
        let error = match row.error.as_deref() {
            Some(text) => text,
            None => "null",
        };
        eprintln!(
            "sample {finished}/{samples} wall_s {wall:.3} cosines_75 {} log_rate {log_rate} settled {settled} error {error}",
            row.cosines_75,
        );
    }
    body.push_str("\n  ],\n  \"n\": ");
    body.push_str(&samples.to_string());
    body.push_str(",\n  \"temperatures_K\": [150, 100, 75, 50]\n}\n");
    write_body(&out_path, &body)?;
    Ok(())
}

struct Row {
    forces: u64,
    forces_150: u64,
    forces_75: u64,
    hessians: u64,
    hits: u64,
    hvp: u64,
    index_negative: i64,
    minimum_energy: String,
    cosines_150: i64,
    cosines_75: i64,
    grad_150: String,
    grad_75: String,
    log_rate: Option<f64>,
    log_settled: Option<bool>,
    prefactor_orbit: i64,
    prefactor_forces: i64,
    prefactor_hessians: i64,
    prefactor_nq: i64,
    hessian_force_cost: u64,
    split_150: OrbitSplit,
    split_100: OrbitSplit,
    split_75: OrbitSplit,
    stages: Vec<Stage>,
    error: Option<String>,
}

struct Stage {
    temperature: i32,
    ln_kappa: f64,
    bar: f64,
    steps: u64,
    forces: u64,
    hvp: u64,
    wall_s: f64,
    cosines: usize,
}

struct Cursor {
    steps: u64,
    forces: u64,
    hvp: u64,
    wall: f64,
}

fn stage_json(stages: &[Stage]) -> String {
    let mut out = String::from("[");
    for (index, stage) in stages.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"T\": {}, \"ln\": {:.16e}, \"bar\": {:.16e}, \"steps\": {}, \"forces\": {}, \"hvp\": {}, \"wall_s\": {:.6}, \"cosines\": {}}}",
            stage.temperature,
            stage.ln_kappa,
            stage.bar,
            stage.steps,
            stage.forces,
            stage.hvp,
            stage.wall_s,
            stage.cosines,
        ));
    }
    out.push(']');
    out
}

fn stamp<F>(
    stages: &mut Vec<Stage>,
    cursor: &mut Cursor,
    started: Instant,
    climb: &TemperatureClimb<F>,
    temperature: i32,
    ln_kappa: f64,
    bar: f64,
) -> Result<(), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let steps = climb.split().newton_steps;
    let forces = climb.calls();
    let hvp = climb.product_calls()?;
    let wall = started.elapsed().as_secs_f64();
    let stage = Stage {
        temperature,
        ln_kappa,
        bar,
        steps: steps - cursor.steps,
        forces: forces - cursor.forces,
        hvp: hvp - cursor.hvp,
        wall_s: wall - cursor.wall,
        cosines: climb.cosines(),
    };
    let logdet = climb.logdet_products();
    eprintln!(
        "stage T {} ln {:.8e} bar {:.3e} steps {} forces {} hvp {} logdet_hvp {} wall_s {:.3} cosines {}",
        stage.temperature,
        stage.ln_kappa,
        stage.bar,
        stage.steps,
        stage.forces,
        stage.hvp,
        logdet,
        stage.wall_s,
        stage.cosines,
    );
    *cursor = Cursor {
        steps,
        forces,
        hvp,
        wall,
    };
    stages.push(stage);
    Ok(())
}

fn split_json(split: &OrbitSplit) -> String {
    format!(
        "{{\"newton_steps\": {}, \"newton_forces\": {}, \"rebuilds\": {}, \"rebuild_forces\": {}, \"cauchy_steps\": {}, \"cauchy_forces\": {}, \"products\": {}, \"product_forces\": {}, \"cold_forces\": {}, \"continued_forces\": {}, \"lifted_forces\": {}}}",
        split.newton_steps,
        split.newton_forces,
        split.rebuilds,
        split.rebuild_forces,
        split.cauchy_steps,
        split.cauchy_forces,
        split.products,
        split.product_forces,
        split.cold_forces,
        split.continued_forces,
        split.lifted_forces,
    )
}

fn split_delta(after: &OrbitSplit, before: &OrbitSplit) -> OrbitSplit {
    OrbitSplit {
        newton_steps: after.newton_steps - before.newton_steps,
        newton_forces: after.newton_forces - before.newton_forces,
        rebuilds: after.rebuilds - before.rebuilds,
        rebuild_forces: after.rebuild_forces - before.rebuild_forces,
        cauchy_steps: after.cauchy_steps - before.cauchy_steps,
        cauchy_forces: after.cauchy_forces - before.cauchy_forces,
        products: after.products - before.products,
        product_forces: after.product_forces - before.product_forces,
        cold_forces: after.cold_forces - before.cold_forces,
        continued_forces: after.continued_forces - before.continued_forces,
        lifted_forces: after.lifted_forces - before.lifted_forces,
    }
}

fn json_string(value: &Option<String>) -> String {
    match value {
        None => "null".to_string(),
        Some(text) => format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\"")),
    }
}

fn curvature_truncation(cbe: &CbePes, x: &[f64]) -> Result<f64, SiError> {
    let mut direction = vec![0.0; x.len()];
    direction[0] = 1.0;
    Ok(cbe.directional(x, &direction)?.roundoff())
}

fn settle<F>(
    climb: &mut TemperatureClimb<F>,
    beta: f64,
    cbe: &Arc<Mutex<CbePes>>,
    saddle: &[f64],
) -> Result<(f64, f64), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let mut previous: Option<f64> = None;
    let mut history = Vec::new();
    loop {
        let k_now = climb.cosines();
        let nq = spectral_instanton::fluctuation_nq(k_now);
        let coeff_now = climb.coefficients().to_vec();
        let (value, slope) =
            climb.orbit_log_on(beta, spectral_instanton::HILL_REMOVE, nq, &coeff_now, k_now)?;
        let trunc = {
            let surface = cbe
                .lock()
                .map_err(|_| SiError::runtime("cbe lock poisoned"))?;
            curvature_truncation(&surface, saddle)?
        };
        let allowance = slope * trunc + spectral_instanton::action_tolerance();
        let settled = match previous {
            Some(before) => (value - before).abs() <= allowance,
            None => false,
        };
        history.push((k_now, value, allowance));
        eprintln!("ln k {k_now} value {value:.8e} allowance {allowance:.3e} settled {settled}");
        if settled {
            return Ok((value, allowance));
        }
        let next = match k_now.checked_mul(2) {
            Some(next) => next,
            None => {
                return Err(SiError::runtime(format!(
                    "ln κ did not meet its truncation; history {history:?}"
                )))
            }
        };
        if next > spectral_instanton::COSINE_LIMIT {
            return Err(SiError::runtime(format!(
                "ln κ did not meet its truncation before the orbit limit; history {history:?}"
            )));
        }
        previous = Some(value);
        climb.double_and_polish(beta)?;
    }
}

fn record_products<F>(blank: &mut Row, climb: &TemperatureClimb<F>)
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    match climb.product_calls() {
        Ok(calls) => blank.hvp = calls,
        Err(err) => {
            let extra = err.to_string();
            blank.error = Some(match blank.error.take() {
                Some(prev) => format!("{prev}; {extra}"),
                None => extra,
            });
        }
    }
}

fn one_sample(
    cbe_path: &std::path::Path,
    x_ts: &[f64],
    masses: &[f64],
    method: OrbitMethod,
) -> Row {
    let mut blank = Row {
        forces: 0,
        forces_150: 0,
        forces_75: 0,
        hessians: 0,
        hits: 0,
        hvp: 0,
        index_negative: -1,
        minimum_energy: "null".to_string(),
        cosines_150: -1,
        cosines_75: -1,
        grad_150: "null".to_string(),
        grad_75: "null".to_string(),
        log_rate: None,
        log_settled: None,
        prefactor_orbit: -1,
        prefactor_forces: -1,
        prefactor_hessians: -1,
        prefactor_nq: -1,
        hessian_force_cost: 0,
        split_150: OrbitSplit::default(),
        split_100: OrbitSplit::default(),
        split_75: OrbitSplit::default(),
        stages: Vec::new(),
        error: None,
    };
    let started = Instant::now();
    let mut cursor = Cursor {
        steps: 0,
        forces: 0,
        hvp: 0,
        wall: 0.0,
    };
    let cbe = match CbePes::open(cbe_path) {
        Ok(cbe) => cbe,
        Err(err) => {
            blank.error = Some(err.to_string());
            return blank;
        }
    };
    let cbe = Arc::new(Mutex::new(cbe));
    let eval = Arc::clone(&cbe);
    let mut gate = RgpotGate::new(move |x: &[f64]| {
        let mut cbe = eval
            .lock()
            .map_err(|_| SiError::runtime("cbe lock poisoned"))?;
        let got = cbe.evaluate(x, 1, x.len(), 1);
        let gradient = match got.gradient {
            Some(gradient) => gradient,
            None => return Err(SiError::runtime("cbe gradient is missing")),
        };
        let energy = match got.energy.first() {
            Some(value) => *value,
            None => return Err(SiError::runtime("cbe energy is missing")),
        };
        Ok((energy, gradient))
    });
    let rate_cbe = Arc::clone(&cbe);
    let curvature = cbe;
    let roundoff = gate.roundoff_slot();
    gate.set_product(move |x, v| {
        let cbe = curvature
            .lock()
            .map_err(|_| SiError::runtime("cbe lock poisoned"))?;
        let got = cbe.directional(x, v)?;
        roundoff.store(
            got.roundoff().to_bits(),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(got.value)
    });
    let (energy, _) = match gate.one(x_ts) {
        Ok(pair) => pair,
        Err(err) => {
            blank.error = Some(err.to_string());
            blank.forces = gate.calls();
            return blank;
        }
    };
    let (gate, mode, _curvature) = match lowest_mode(gate, x_ts) {
        Ok(got) => got,
        Err(err) => {
            blank.error = Some(err.to_string());
            return blank;
        }
    };
    let (mut gate, index) = match saddle_index(gate, x_ts) {
        Ok(got) => got,
        Err(err) => {
            blank.error = Some(err.to_string());
            return blank;
        }
    };
    blank.index_negative = index.negative as i64;
    if index.unresolved > 0 {
        eprintln!(
            "warning: the saddle has {} negative modes and {} modes whose sign the noise of the forces leaves open",
            index.negative, index.unresolved
        );
    } else if !index.is_first_order() {
        eprintln!(
            "warning: the saddle has {} negative modes, not 1",
            index.negative
        );
    }
    let escape = rgsaddle_escape();
    let mut best_energy = f64::INFINITY;
    let mut best_x = x_ts.to_vec();
    for sign in [1.0, -1.0] {
        let mut start = x_ts.to_vec();
        for (slot, component) in start.iter_mut().zip(&mode) {
            *slot += sign * escape * component;
        }
        match relax_minimum(
            gate,
            &start,
            spectral_instanton::ExternalMotion::Molecule { linear: false },
        ) {
            Ok((returned, x, report, _)) => {
                gate = returned;
                if report.value < best_energy {
                    best_energy = report.value;
                    best_x = x;
                }
            }
            Err(err) => {
                blank.error = Some(err.to_string());
                return blank;
            }
        }
    }
    blank.minimum_energy = format!("{best_energy:.8e}");
    let _ = best_x;
    let rayleigh = match index.values.first() {
        Some(value) => *value,
        None => {
            blank.error = Some("the saddle Lanczos spectrum is empty".to_string());
            return blank;
        }
    };
    let beta_150 = 1.0 / (KB_DEFAULT * 150.0);
    let beta_75 = 1.0 / (KB_DEFAULT * 75.0);
    let mut counter = spectral_instanton::CallCounter::default();
    let amplitude = match bracket_amplitude(
        x_ts,
        &mode,
        masses,
        beta_150,
        rayleigh,
        &mut gate,
        &mut counter,
        spectral_instanton::action_tolerance(),
        &spectral_instanton::OrbitOptions::default(),
    ) {
        Ok(amplitude) => amplitude,
        Err(err) => {
            blank.error = Some(err.to_string());
            blank.forces = gate.calls();
            blank.hits = gate.hits();
            return blank;
        }
    };
    let coeff = spectral_instanton::initial_coefficients(x_ts, &mode, amplitude, 2);
    let mut climb = TemperatureClimb::new(
        gate,
        masses,
        spectral_instanton::ExternalMotion::Molecule { linear: false },
        energy,
        coeff,
        2,
        &mode,
    );
    climb.set_method(method);
    climb.set_saddle(x_ts);
    if let Err(err) = climb.polish_here(beta_150) {
        blank.error = Some(format!("150 K: {err}"));
        blank.forces = climb.calls();
        record_products(&mut blank, &climb);
        return blank;
    }
    if let Err(err) = climb.double_and_polish(beta_150) {
        blank.error = Some(format!("150 K: {err}"));
        blank.forces = climb.calls();
        record_products(&mut blank, &climb);
        return blank;
    }
    let at_four = climb.checkpoint();
    let (baseline, split_after_prefactor) = match climb.at_beta(beta_150) {
        Ok(report) => {
            let (ln_150, bar_150) = match settle(&mut climb, beta_150, &rate_cbe, x_ts) {
                Ok(pair) => pair,
                Err(err) => {
                    blank.error = Some(format!("150 K rate: {err}"));
                    blank.forces = climb.calls();
                    blank.forces_150 = climb.calls();
                    blank.split_150 = climb.split();
                    blank.cosines_150 = climb.cosines() as i64;
                    blank.grad_150 = format!("{:.6e}", report.grad_norm);
                    record_products(&mut blank, &climb);
                    return blank;
                }
            };
            blank.forces_150 = climb.calls();
            blank.split_150 = climb.split();
            blank.cosines_150 = climb.cosines() as i64;
            blank.grad_150 = format!("{:.6e}", report.grad_norm);
            if let Err(err) = stamp(
                &mut blank.stages,
                &mut cursor,
                started,
                &climb,
                150,
                ln_150,
                bar_150,
            ) {
                blank.error = Some(format!("150 K: {err}"));
                blank.forces = climb.calls();
                record_products(&mut blank, &climb);
                return blank;
            }
            let beta_100 = 1.0 / (KB_DEFAULT * 100.0);
            let at_orbit = climb.calls();
            climb.restore(&at_four);
            if let Err(err) = climb.continue_beta(beta_100) {
                blank.error = Some(format!("100 K: {err}"));
                blank.forces = climb.calls();
                blank.split_100 = split_delta(&climb.split(), &blank.split_150);
                record_products(&mut blank, &climb);
                return blank;
            }
            if let Err(err) = climb.at_beta(beta_100) {
                blank.error = Some(format!("100 K orbit: {err}"));
                blank.forces = climb.calls();
                record_products(&mut blank, &climb);
                return blank;
            }
            let (ln_100, bar_100) = match settle(&mut climb, beta_100, &rate_cbe, x_ts) {
                Ok(pair) => pair,
                Err(err) => {
                    blank.error = Some(format!("100 K rate: {err}"));
                    blank.forces = climb.calls();
                    blank.split_100 = split_delta(&climb.split(), &blank.split_150);
                    record_products(&mut blank, &climb);
                    return blank;
                }
            };
            blank.split_100 = split_delta(&climb.split(), &blank.split_150);
            blank.prefactor_orbit = (climb.calls() - at_orbit) as i64;
            match climb.prefactor(beta_100, spectral_instanton::HILL_REMOVE) {
                Ok((forces, hessians, nq)) => {
                    blank.prefactor_forces = forces as i64;
                    blank.prefactor_hessians = hessians as i64;
                    blank.prefactor_nq = nq as i64;
                    if let Err(err) = stamp(
                        &mut blank.stages,
                        &mut cursor,
                        started,
                        &climb,
                        100,
                        ln_100,
                        bar_100,
                    ) {
                        blank.error = Some(format!("100 K: {err}"));
                        blank.forces = climb.calls();
                        record_products(&mut blank, &climb);
                        return blank;
                    }
                    (climb.calls(), climb.split())
                }
                Err(err) => {
                    blank.error = Some(format!("100 K prefactor: {err}"));
                    blank.forces = climb.calls();
                    record_products(&mut blank, &climb);
                    return blank;
                }
            }
        }
        Err(err) => {
            blank.error = Some(err.to_string());
            blank.forces = climb.calls();
            blank.forces_150 = climb.calls();
            blank.split_150 = climb.split();
            blank.hessians = climb.hessians();
            blank.hessian_force_cost = climb
                .hessians()
                .saturating_mul(2)
                .saturating_mul(masses.len() as u64);
            record_products(&mut blank, &climb);
            return blank;
        }
    };
    if let Err(err) = climb.continue_beta(beta_75) {
        blank.error = Some(format!("75 K: {err}"));
        blank.forces = climb.calls();
        record_products(&mut blank, &climb);
        return blank;
    }
    match climb.at_beta(beta_75) {
        Ok(report) => {
            match settle(&mut climb, beta_75, &rate_cbe, x_ts) {
                Ok((value, allowance)) => {
                    blank.log_rate = Some(value);
                    blank.log_settled = Some(true);
                    if let Err(err) = stamp(
                        &mut blank.stages,
                        &mut cursor,
                        started,
                        &climb,
                        75,
                        value,
                        allowance,
                    ) {
                        blank.error = Some(format!("75 K: {err}"));
                        blank.forces = climb.calls();
                        record_products(&mut blank, &climb);
                        return blank;
                    }
                }
                Err(err) => {
                    blank.error = Some(format!("75 K rate: {err}"));
                    blank.forces = climb.calls();
                    blank.split_75 = split_delta(&climb.split(), &split_after_prefactor);
                    blank.forces_75 = climb.calls() - baseline;
                    blank.cosines_75 = climb.cosines() as i64;
                    blank.grad_75 = format!("{:.6e}", report.grad_norm);
                    record_products(&mut blank, &climb);
                    return blank;
                }
            }
            blank.cosines_75 = climb.cosines() as i64;
            blank.grad_75 = format!("{:.6e}", report.grad_norm);
            blank.split_75 = split_delta(&climb.split(), &split_after_prefactor);
            blank.forces_75 = climb.calls() - baseline;
        }
        Err(err) => {
            blank.error = Some(format!("75 K: {err}"));
            blank.forces = climb.calls();
            blank.split_75 = split_delta(&climb.split(), &split_after_prefactor);
            blank.forces_75 = climb.calls() - baseline;
            blank.cosines_75 = climb.cosines() as i64;
            record_products(&mut blank, &climb);
            return blank;
        }
    }
    if blank.log_settled == Some(true) {
        for temperature in [50.0] {
            let beta_cold = 1.0 / (KB_DEFAULT * temperature);
            let landed = match climb.continue_beta(beta_cold) {
                Ok(_) => match climb.at_beta(beta_cold) {
                    Ok(_) => match settle(&mut climb, beta_cold, &rate_cbe, x_ts) {
                        Ok((value, allowance)) => stamp(
                            &mut blank.stages,
                            &mut cursor,
                            started,
                            &climb,
                            temperature as i32,
                            value,
                            allowance,
                        ),
                        Err(err) => Err(err),
                    },
                    Err(err) => Err(err),
                },
                Err(err) => Err(err),
            };
            if let Err(err) = landed {
                eprintln!("{temperature} K did not land: {err}");
                break;
            }
        }
    }
    blank.forces = climb.calls();
    blank.hessians = climb.hessians();
    blank.hessian_force_cost = climb
        .hessians()
        .saturating_mul(2)
        .saturating_mul(masses.len() as u64);
    let gate = match climb.into_gate() {
        Ok(gate) => gate,
        Err(err) => {
            blank.error = Some(format!("surface gate: {err}"));
            return blank;
        }
    };
    blank.hits = gate.hits();
    blank.hvp = gate.product_calls();
    blank
}

fn rgsaddle_escape() -> f64 {
    rgsaddle::IndexCheck::first_order().escape
}
