//! Serial RPI versus RPI+PC versus exact scoreboard.
//!
//! Each row runs the adaptive bead ladder of `rpipc_ladder`, seeded from the
//! spectral cold orbit and started at the system's resolving bead count. A
//! row is `ok` only when the last three rungs pass the ladder's contraction
//! gate (an observed order between 1 and 3 on doubling rungs), both
//! extrapolation bars meet the section's target (`--eckart-target`,
//! `--asymmetric-target`, `--proton-target`); the bars are estimates, not
//! certified bounds.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spectral_instanton::{
    cold_ln_kappa, cold_ln_kappa_with_sector_options, coupled_masses, crossover_beta, ln_tst_flux,
    pre_codata_kelvin, resolving_beads, rpipc_ladder, saddle_normal, semiclassical_eckart_rate,
    spectral_orbit, AsymmetricEckart, ColdOptions, ColdRate, ColdSystem, CoupledWell,
    DividingSurface, Eckart, LadderEstimate, Pes, QuarterSymmetry, Reactant, RpiPcLadder,
    RpiPcSystem, RpiPcTerms, SectorOptions, SiError, KB_DEFAULT,
};

const PI: f64 = std::f64::consts::PI;

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    args.iter()
        .position(|item| item == name)
        .and_then(|index| args.get(index + 1).cloned())
}

fn required(name: &str) -> Result<String, SiError> {
    argument(name).ok_or_else(|| SiError::runtime(format!("{name} is required")))
}

fn parse_one<T: std::str::FromStr>(name: &str) -> Result<T, SiError> {
    required(name)?
        .trim()
        .parse()
        .map_err(|_| SiError::runtime(format!("{name} is malformed")))
}

fn parse_list(name: &str) -> Result<Vec<f64>, SiError> {
    let values = required(name)?
        .split(',')
        .map(|text| {
            text.trim()
                .parse::<f64>()
                .map_err(|_| SiError::runtime(format!("{name} has a malformed entry")))
        })
        .collect::<Result<Vec<f64>, SiError>>()?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime(format!("{name} has a non-finite entry")));
    }
    Ok(values)
}

fn finite_field(text: &str, what: &str) -> Result<f64, SiError> {
    let value: f64 = text
        .trim()
        .parse()
        .map_err(|_| SiError::runtime(format!("exact log: malformed {what}")))?;
    if !value.is_finite() {
        return Err(SiError::runtime(format!("exact log: non-finite {what}")));
    }
    Ok(value)
}

/// Exact symmetric rows `(T/Tc, ln κ)` and the asymmetric rate from the
/// mpmath log written by `certify/rpipc_eckart_exact.py`. Every value must
/// be finite, every ratio and rate positive, and every ratio unique.
fn exact_table(path: &Path) -> Result<(Vec<(f64, f64)>, f64), SiError> {
    let text = fs::read_to_string(path)
        .map_err(|error| SiError::runtime(format!("{}: {error}", path.display())))?;
    let mut rows: Vec<(f64, f64)> = Vec::new();
    let mut asymmetric = None;
    let mut in_symmetric = false;
    for line in text.lines() {
        if line.starts_with('#') {
            in_symmetric = line.contains("exact_ln_kappa");
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.first() == Some(&"asymmetric_exact_rate") {
            let rate = finite_field(fields.get(1).copied().unwrap_or(""), "asymmetric rate")?;
            if rate <= 0.0 || asymmetric.replace(rate).is_some() {
                return Err(SiError::runtime(
                    "exact log: asymmetric rate must be positive and given once",
                ));
            }
        } else if in_symmetric {
            if fields.len() != 7 {
                return Err(SiError::runtime("exact log: symmetric row needs 7 fields"));
            }
            let ratio = finite_field(fields[0], "T/Tc")?;
            let value = finite_field(fields[2], "exact ln kappa")?;
            if ratio <= 0.0 || rows.iter().any(|(r, _)| *r == ratio) {
                return Err(SiError::runtime(format!(
                    "exact log: T/Tc {ratio} is not positive or is repeated"
                )));
            }
            rows.push((ratio, value));
        }
    }
    let asymmetric =
        asymmetric.ok_or_else(|| SiError::runtime("exact log has no asymmetric rate"))?;
    if rows.is_empty() {
        return Err(SiError::runtime("exact log has no symmetric rows"));
    }
    Ok((rows, asymmetric))
}

const LADDER_HEADER: &str = "# case\tN\tN_a\ttau\tlead\thbar_gamma1\tGx_A\tGx_B\tGx_C\tGt_A\tGt_B\tGt_C\tGr_A\tGr_B\tnegative_modes\tjets\tresidual\tallowance\td2S_dtau2\td2S_bound_rel\n";

/// What one row's ladder needs beyond the surface and the system.
struct Row<'a> {
    rate: &'a ColdRate,
    x_ts: &'a [f64],
    target: f64,
    max_dense: usize,
    /// Added to `ln(k0 Zr,0)` in the ladder log.
    lead_offset: f64,
    label: String,
}

/// The adaptive ladder of one row, every rung appended to `log`.
fn run_ladder<P: Pes>(
    pes: &mut P,
    system: &RpiPcSystem<'_>,
    row: &Row<'_>,
    log: &mut String,
) -> Result<RpiPcLadder, SiError> {
    let Row {
        rate,
        x_ts,
        target,
        max_dense,
        lead_offset,
        ref label,
    } = *row;
    let start = resolving_beads(pes, system, x_ts)?;
    let mut orbit = spectral_orbit(rate, system.beta * system.hbar, system.masses.len())?;
    let mut observe = |terms: &RpiPcTerms| {
        eprintln!(
            "{label}: N = {} lead {:.12} hbar_gamma1 {:.10e}",
            terms.beads,
            terms.ln_flux + lead_offset,
            system.hbar * terms.gamma
        );
        let _ = writeln!(
            log,
            "{label}\t{}\t{}\t{:.6}\t{:.12}\t{:.12e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{}\t{}\t{:.3e}\t{:.3e}\t{:.6e}\t{:.2e}",
            terms.beads,
            terms.beads_a,
            terms.tau,
            terms.ln_flux + lead_offset,
            system.hbar * terms.gamma,
            terms.spatial[0],
            terms.spatial[1],
            terms.spatial[2],
            terms.temporal[0],
            terms.temporal[1],
            terms.temporal[2],
            terms.reactant[0],
            terms.reactant[1],
            terms.negative_modes,
            terms.jets,
            terms.residual,
            terms.allowance,
            terms.time_derivatives[0],
            terms.time_curvature_bound / terms.time_derivatives[0].abs(),
        );
    };
    rpipc_ladder(
        pes,
        system,
        &mut orbit,
        start,
        target,
        max_dense,
        &mut observe,
    )
}

/// `ln k1` from `ln k0` and `ħΓ1` in the linear form `ln k0 + ln(1 + ħΓ1)`
/// and the cumulant form `ln k0 + ħΓ1`, with their bars.
#[derive(Debug)]
struct Corrected {
    linear: f64,
    linear_bar: f64,
    cumulant: f64,
    cumulant_bar: f64,
}

/// The corrected rates of an accepted ladder, or the reason the row is
/// refused: a linear factor `1 + ħΓ1 <= 0` is no rate, the gamma bar must
/// stay strictly inside that factor so `ln(1 + ħΓ1)` is defined on the
/// whole stated interval, and every value and bar must be finite.
fn corrected(lead: &LadderEstimate, gamma: &LadderEstimate) -> Result<Corrected, String> {
    let factor = 1.0 + gamma.value;
    if !factor.is_finite() || factor <= 0.0 {
        return Err(format!(
            "linear correction refused: 1 + hbar Gamma1 = {factor:.3e} <= 0"
        ));
    }
    // `[factor − bar, factor + bar]` has to lie in `(0, ∞)`. A bar that
    // meets or passes the factor reaches a non-positive argument of the
    // logarithm, where the first-order `bar / factor` is not a finite error.
    if !gamma.bar.is_finite() || gamma.bar >= factor {
        return Err(format!(
            "linear correction refused: gamma bar {:.3e} crosses the logarithm domain of 1 + hbar Gamma1 = {factor:.3e}",
            gamma.bar
        ));
    }
    let fixed = Corrected {
        linear: lead.value + rgsafemath_core::ln_certified(factor),
        linear_bar: lead.bar + gamma.bar / factor,
        cumulant: lead.value + gamma.value,
        cumulant_bar: lead.bar + gamma.bar,
    };
    if all_finite(&[
        fixed.linear,
        fixed.linear_bar,
        fixed.cumulant,
        fixed.cumulant_bar,
    ]) {
        Ok(fixed)
    } else {
        Err("non-finite corrected rate".into())
    }
}

fn rungs_text(ladder: &RpiPcLadder) -> String {
    let counts: Vec<String> = ladder.rungs.iter().map(|r| r.beads.to_string()).collect();
    counts.join(",")
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// The exact value scored by a row, or the reason it cannot be scored.
fn exact_for(exact: &[(f64, f64)], ratio: f64) -> Result<f64, SiError> {
    exact
        .iter()
        .find(|(r, _)| *r == ratio)
        .map(|(_, v)| *v)
        .ok_or_else(|| SiError::runtime(format!("no exact Eckart row at T/Tc = {ratio}")))
}

fn eckart(
    ratios: &[f64],
    exact: &[(f64, f64)],
    target: f64,
    max_dense: usize,
    out: &Path,
) -> Result<(), SiError> {
    let crossover = 300.0;
    let opacity = 12.0;
    let mut log = String::from(LADDER_HEADER);
    let mut table = format!(
        "# symmetric Eckart gamma={opacity}, Tc={crossover} K, hbar=m=1; ln kappa = ln(k Zr) + beta V0 + ln(2 pi beta)\n\
         # ladder target {target:.1e}; bars are extrapolation estimates; err_* = value - exact in ln kappa\n\
         # T/Tc\texact\tRPI\tRPI_bar\tRPI_analytic\tRPIPC_linear\tlinear_bar\tRPIPC_cumulant\tcumulant_bar\thbar_gamma1\tgamma_bar\terr_RPI\terr_PC_linear\terr_PC_cumulant\trungs\tladder_ratios\tstatus\n",
    );
    for &ratio in ratios {
        let reference = exact_for(exact, ratio)?;
        let mut pes = Eckart::from_opacity(opacity, crossover)?;
        let temperature = ratio * crossover;
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let masses = [pes.mass];
        let origin = [0.0];
        let beta_c = crossover_beta(&mut pes, &masses, &origin, 1.0)?;
        let refused = |table: &mut String, reason: &str| {
            let _ = writeln!(
                table,
                "{ratio}\t{reference:.12}\trefused\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t{reason}"
            );
        };
        if beta <= beta_c {
            refused(
                &mut table,
                &format!("T >= Tc: beta {beta:.6e} <= crossover {beta_c:.6e}; no published RPI+PC at T >= Tc"),
            );
            continue;
        }
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &origin,
            e_ts: pes.barrier,
            molecule: false,
            periodic: false,
        };
        let rate = match cold_ln_kappa(&mut pes, &cold, beta) {
            Ok(rate) => rate,
            Err(error) => {
                refused(&mut table, &format!("cold solver: {error}"));
                continue;
            }
        };
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &origin,
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta,
            hbar: 1.0,
        };
        let offset = beta * pes.barrier + rgsafemath_core::ln_certified(2.0 * PI * beta);
        let row = Row {
            rate: &rate,
            x_ts: &origin,
            target,
            max_dense,
            lead_offset: offset,
            label: format!("eckart_{ratio}"),
        };
        let ladder = match run_ladder(&mut pes, &system, &row, &mut log) {
            Ok(ladder) => ladder,
            Err(error) => {
                refused(&mut table, &error.to_string());
                continue;
            }
        };
        let analytic = semiclassical_eckart_rate(&pes, temperature)?;
        let (lead, gamma) = (ladder.lead.value + offset, ladder.gamma);
        let fixed = match corrected(&ladder.lead, &gamma) {
            Ok(fixed) => fixed,
            Err(reason) => {
                refused(&mut table, &reason);
                continue;
            }
        };
        let cumulant = fixed.cumulant + offset;
        let linear = fixed.linear + offset;
        if !all_finite(&[lead, analytic, linear, cumulant]) {
            refused(&mut table, "non-finite derived output");
            continue;
        }
        let _ = writeln!(
            table,
            "{ratio}\t{reference:.12}\t{lead:.10}\t{:.1e}\t{analytic:.10}\t{linear:.10}\t{:.1e}\t{cumulant:.10}\t{:.1e}\t{:.10}\t{:.1e}\t{:+.6e}\t{:+.6e}\t{:+.6e}\t{}\t{:.3},{:.3}\tok",
            ladder.lead.bar,
            fixed.linear_bar,
            fixed.cumulant_bar,
            gamma.value,
            gamma.bar,
            lead - reference,
            linear - reference,
            cumulant - reference,
            rungs_text(&ladder),
            ladder.lead.ratio,
            gamma.ratio,
        );
    }
    write(out, "eckart_ladder.tsv", &log)?;
    write(out, "eckart_table.tsv", &table)?;
    Ok(())
}

fn asymmetric(
    planes: &[f64],
    exact: f64,
    target: f64,
    max_dense: usize,
    out: &Path,
) -> Result<(), SiError> {
    let mut pes = AsymmetricEckart {
        barrier: 13.5 / PI,
        asymptote: -18.0 / PI,
        width: 8.0 / (3.0 * PI).sqrt(),
        mass: 1.0,
    };
    let (x_ts, e_ts) = pes.top()?;
    let beta = 4.0 * PI;
    let masses = [1.0];
    let top = [x_ts];
    let beta_c = crossover_beta(&mut pes, &masses, &top, 1.0)?;
    if beta <= beta_c {
        return Err(SiError::runtime(format!(
            "asymmetric Eckart beta {beta:.6e} is not below the crossover {beta_c:.6e}"
        )));
    }
    let cold = ColdSystem {
        masses: &masses,
        x_ts: &top,
        e_ts,
        molecule: false,
        periodic: false,
    };
    // The ωh ≤ 1 ladder is pre-asymptotic here: the level-5 geometric tail
    // exceeds the sector budget. A doubled grid is certified by the same test.
    let rate = cold_ln_kappa_with_sector_options(
        &mut pes,
        &cold,
        beta,
        ColdOptions::default(),
        SectorOptions {
            unbounded_grid_doublings: 1,
            ..SectorOptions::default()
        },
        QuarterSymmetry::HalfPeriod,
    )?;
    let mut log = String::from(LADDER_HEADER);
    let mut table = format!(
        "# asymmetric Eckart (DLR 2026 Sec. IV B), beta = 4 pi, barrier top x = {x_ts:.12}, ladder target {target:.1e}\n\
         # exact k = {exact:.12e}; paper Table I: k0 = 3.674e-8, k1 = 4.04e-8, hbar Gamma1 = 10%\n\
         # plane\tk0\tln_k0_bar\tk1_linear\tln_k1_bar\thbar_gamma1\tgamma_bar\tGx_sum\tGt_sum\tnegative_modes\terr_k0\terr_k1\trungs\tladder_ratios\tstatus\n"
    );
    for &plane in planes {
        let point = [plane];
        let system = RpiPcSystem {
            masses: &masses,
            surface: DividingSurface {
                point: &point,
                normal: &[1.0],
            },
            reactant: Reactant::Translational,
            beta,
            hbar: 1.0,
        };
        let offset = 0.5 * rgsafemath_core::ln_certified(2.0 * PI * beta);
        let row = Row {
            rate: &rate,
            x_ts: &top,
            target,
            max_dense,
            lead_offset: offset,
            label: format!("asym_{plane}"),
        };
        let refused = |table: &mut String, reason: &str| {
            let _ = writeln!(
                table,
                "{plane}\trefused\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t{reason}"
            );
        };
        let ladder = match run_ladder(&mut pes, &system, &row, &mut log) {
            Ok(ladder) => ladder,
            Err(error) => {
                refused(&mut table, &error.to_string());
                continue;
            }
        };
        let fixed = match corrected(&ladder.lead, &ladder.gamma) {
            Ok(fixed) => fixed,
            Err(reason) => {
                refused(&mut table, &reason);
                continue;
            }
        };
        let ln_k1 = fixed.linear + offset;
        let (k0, k1) = (
            rgsafemath_core::exp_certified(ladder.lead.value + offset),
            rgsafemath_core::exp_certified(ln_k1),
        );
        let top_rung = &ladder.rungs[ladder.rungs.len() - 1];
        if !all_finite(&[k0, k1, ladder.gamma.value]) {
            refused(&mut table, "non-finite derived output");
            continue;
        }
        let _ = writeln!(
            table,
            "{plane}\t{k0:.6e}\t{:.1e}\t{k1:.6e}\t{:.1e}\t{:.8}\t{:.1e}\t{:.6e}\t{:.6e}\t{}\t{:+.4}%\t{:+.4}%\t{}\t{:.3},{:.3}\tok",
            ladder.lead.bar,
            fixed.linear_bar,
            ladder.gamma.value,
            ladder.gamma.bar,
            top_rung.spatial.iter().sum::<f64>(),
            top_rung.temporal.iter().sum::<f64>(),
            top_rung.negative_modes,
            100.0 * (k0 / exact - 1.0),
            100.0 * (k1 / exact - 1.0),
            rungs_text(&ladder),
            ladder.lead.ratio,
            ladder.gamma.ratio,
        );
    }
    write(out, "asymmetric_ladder.tsv", &log)?;
    write(out, "asymmetric_table.tsv", &table)
}

const PROTON_REFEREES: [(f64, f64); 6] = [
    (150.0, 1114.397094521986),
    (100.0, 2150.6218435445658),
    (50.0, 5274.948415490536),
    (30.0, 9440.741908895678),
    (20.0, 14647.75078264344),
    (10.0, 30268.254155744762),
];

/// Newton seed for the reactant well of `CoupledWell(1.0)`, `x = -x0`,
/// `y = x²/x0` with `x0 = 5`; the reactant solve refines it to stationarity.
const PROTON_REACTANT: [f64; 2] = [-5.0, 5.0];

fn proton_system<'a>(
    masses: &'a [f64],
    x_ts: &'a [f64],
    normal: &'a [f64],
    beta: f64,
) -> RpiPcSystem<'a> {
    RpiPcSystem {
        masses,
        surface: DividingSurface {
            point: x_ts,
            normal,
        },
        reactant: Reactant::Bound {
            minimum: &PROTON_REACTANT,
        },
        beta,
        hbar: 1.0,
    }
}

fn proton(temperatures: &[f64], target: f64, max_dense: usize, out: &Path) -> Result<(), SiError> {
    let masses = coupled_masses();
    let mut pes = CoupledWell::new(1.0);
    let x_ts = [0.0, 0.0];
    let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
    let normal = saddle_normal(&mut pes, &masses, &x_ts, 1.0)?;
    let beta_c = crossover_beta(&mut pes, &masses, &x_ts, 1.0)?;
    let mut log = String::from(LADDER_HEADER);
    let mut table = format!(
        "# CoupledWell(1.0) proton, pre-CODATA kelvin, ln kappa = ln(k/k_TST) with quantum harmonic saddle Z; ladder target {target:.1e}, max dense {max_dense}\n\
         # corrected ln kappa uses Gamma1 = Gx + Gt - Gr; the referees are converged RPI values, not exact quantum rates\n\
         # T\treferee\tcold_spectral\tRPI\tRPI_bar\tRPI_minus_referee\tRPIPC_linear\tlinear_bar\tRPIPC_cumulant\tcumulant_bar\thbar_gamma1\tgamma_bar\tGr_sum\trungs\tladder_ratios\tstatus\n",
    );
    for &temperature in temperatures {
        let referee = PROTON_REFEREES
            .iter()
            .find(|(t, _)| *t == temperature)
            .map(|(_, v)| *v)
            .ok_or_else(|| SiError::runtime(format!("no proton referee at {temperature} K")))?;
        let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
        let refused = |table: &mut String, cold: &str, reason: &str| {
            let _ = writeln!(
                table,
                "{temperature}\t{referee:.10}\t{cold}\trefused\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t{reason}"
            );
        };
        if beta <= beta_c {
            refused(
                &mut table,
                "-",
                &format!("T >= Tc: beta {beta:.6e} <= crossover {beta_c:.6e}"),
            );
            continue;
        }
        let cold = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let rate = match cold_ln_kappa(&mut pes, &cold, beta) {
            Ok(rate) => rate,
            Err(error) => {
                refused(&mut table, "refused", &format!("cold solver: {error}"));
                continue;
            }
        };
        let cold_text = format!("{:.10}", rate.log_kappa);
        let tst = ln_tst_flux(&mut pes, &masses, &x_ts, beta, 1.0)?;
        let system = proton_system(&masses, &x_ts, &normal, beta);
        let row = Row {
            rate: &rate,
            x_ts: &x_ts,
            target,
            max_dense,
            lead_offset: -tst,
            label: format!("proton_{temperature}"),
        };
        let ladder = match run_ladder(&mut pes, &system, &row, &mut log) {
            Ok(ladder) => ladder,
            Err(error) => {
                refused(&mut table, &cold_text, &error.to_string());
                continue;
            }
        };
        let lead = ladder.lead.value - tst;
        let fixed = match corrected(&ladder.lead, &ladder.gamma) {
            Ok(fixed) => fixed,
            Err(reason) => {
                refused(&mut table, &cold_text, &reason);
                continue;
            }
        };
        let linear = fixed.linear - tst;
        let top_rung = &ladder.rungs[ladder.rungs.len() - 1];
        if !all_finite(&[lead, linear]) {
            refused(&mut table, &cold_text, "non-finite derived output");
            continue;
        }
        let _ = writeln!(
            table,
            "{temperature}\t{referee:.10}\t{cold_text}\t{lead:.10}\t{:.1e}\t{:+.3e}\t{linear:.10}\t{:.1e}\t{:.10}\t{:.1e}\t{:.8}\t{:.1e}\t{:.6e}\t{}\t{:.3},{:.3}\tok",
            ladder.lead.bar,
            lead - referee,
            fixed.linear_bar,
            fixed.cumulant - tst,
            fixed.cumulant_bar,
            ladder.gamma.value,
            ladder.gamma.bar,
            top_rung.reactant.iter().sum::<f64>(),
            rungs_text(&ladder),
            ladder.lead.ratio,
            ladder.gamma.ratio,
        );
    }
    write(out, "proton_ladder.tsv", &log)?;
    write(out, "proton_table.tsv", &table)?;
    Ok(())
}

fn write(dir: &Path, name: &str, text: &str) -> Result<(), SiError> {
    let path = dir.join(name);
    fs::write(&path, text)
        .map_err(|error| SiError::runtime(format!("{}: {error}", path.display())))?;
    print!("== {name}\n{text}");
    Ok(())
}

fn run() -> Result<(), SiError> {
    let out = PathBuf::from(required("--out-dir")?);
    fs::create_dir_all(&out)
        .map_err(|error| SiError::runtime(format!("{}: {error}", out.display())))?;
    let (exact, asymmetric_exact) = exact_table(Path::new(&required("--exact")?))?;
    let target = |name: &str| -> Result<f64, SiError> {
        let value: f64 = parse_one(name)?;
        if !(value.is_finite() && value > 0.0) {
            return Err(SiError::runtime(format!("{name} must be positive")));
        }
        Ok(value)
    };
    let max_dense: usize = parse_one("--max-dense")?;
    eckart(
        &parse_list("--ratios")?,
        &exact,
        target("--eckart-target")?,
        max_dense,
        &out,
    )?;
    asymmetric(
        &parse_list("--planes")?,
        asymmetric_exact,
        target("--asymmetric-target")?,
        max_dense,
        &out,
    )?;
    proton(
        &parse_list("--proton-temperatures")?,
        target("--proton-target")?,
        max_dense,
        &out,
    )?;
    Ok(())
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[
            "--asymmetric-target",
            "--eckart-target",
            "--exact",
            "--max-dense",
            "--out-dir",
            "--planes",
            "--proton-target",
            "--proton-temperatures",
            "--ratios",
        ],
        switches: &[],
        positional: false,
    });
    if let Err(error) = run() {
        eprintln!("si-rpipc-scoreboard: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(value: f64, bar: f64) -> LadderEstimate {
        LadderEstimate {
            value,
            two_term: value,
            previous: Some(value),
            bar,
            ratio: 1.0,
            contracted: true,
        }
    }

    #[test]
    fn a_non_positive_linear_factor_refuses_the_row() {
        let lead = estimate(2.0, 1.0e-8);
        let fixed = corrected(&lead, &estimate(0.25, 1.0e-8)).unwrap();
        assert!((fixed.linear - (2.0 + 1.25_f64.ln())).abs() < 1.0e-15);
        assert!((fixed.cumulant - 2.25).abs() < 1.0e-15);
        for gamma in [-1.0, -1.5, f64::NAN] {
            let reason = corrected(&lead, &estimate(gamma, 1.0e-8)).unwrap_err();
            assert!(
                reason.contains("linear correction refused"),
                "{gamma}: {reason}"
            );
        }
        let infinite = corrected(&lead, &estimate(0.25, f64::INFINITY)).unwrap_err();
        assert!(infinite.contains("crosses the logarithm"), "{infinite}");
    }

    #[test]
    fn corrected_bars_combine_the_lead_and_gamma_bars() {
        let lead = estimate(2.0, 1.0e-8);
        let gamma = estimate(0.25, 1.0e-8);
        let fixed = corrected(&lead, &gamma).unwrap();
        // linear_bar = lead.bar + gamma.bar / (1 + gamma.value)
        assert!((fixed.linear_bar - 1.8e-8).abs() < 1.0e-16);
        // cumulant_bar = lead.bar + gamma.bar
        assert!((fixed.cumulant_bar - 2.0e-8).abs() < 1.0e-16);

        let lead2 = estimate(-1.0, 4.0e-6);
        let gamma2 = estimate(1.0, 2.0e-6);
        let fixed2 = corrected(&lead2, &gamma2).unwrap();
        // factor = 2.0, linear = -1 + ln(2)
        assert!((fixed2.linear - (-1.0 + 2.0_f64.ln())).abs() < 1.0e-15);
        assert!((fixed2.linear_bar - (4.0e-6 + 2.0e-6 / 2.0)).abs() < 1.0e-16);
        assert!((fixed2.cumulant - 0.0).abs() < 1.0e-15);
        assert!((fixed2.cumulant_bar - 6.0e-6).abs() < 1.0e-16);
    }

    /// `γ = −1/2` with bar `3/4` has central factor `1/2 > 0`, but the
    /// interval `[1/2 − 3/4, 1/2 + 3/4]` crosses zero. The row is refused.
    /// A bar equal to the factor touches zero and is refused as well. A bar
    /// strictly inside the factor keeps the summed linear bar
    /// `lead.bar + gamma.bar / factor`.
    #[test]
    fn corrected_refuses_a_gamma_bar_that_crosses_the_logarithm() {
        let lead = estimate(-4.0, 1.0e-6);
        let crossed = corrected(&lead, &estimate(-0.5, 0.75)).unwrap_err();
        assert!(crossed.contains("crosses the logarithm"), "{crossed}");
        let touched = corrected(&lead, &estimate(-0.5, 0.5)).unwrap_err();
        assert!(touched.contains("crosses the logarithm"), "{touched}");
        let fixed = corrected(&lead, &estimate(-0.5, 0.25)).unwrap();
        assert!((fixed.linear - (-4.0 + 0.5_f64.ln())).abs() < 1.0e-15);
        assert!((fixed.linear_bar - (1.0e-6 + 0.25 / 0.5)).abs() < 1.0e-15);
        assert!((fixed.cumulant - (-4.0 - 0.5)).abs() < 1.0e-15);
        assert!((fixed.cumulant_bar - (1.0e-6 + 0.25)).abs() < 1.0e-15);
    }

    /// `1 + hbar Gamma1` stays finite while `ln k0 + hbar Gamma1` overflows.
    #[test]
    fn corrected_refuses_a_non_finite_sum() {
        let lead = estimate(f64::MAX, 1.0e-8);
        let reason = corrected(&lead, &estimate(f64::MAX / 2.0, 1.0)).unwrap_err();
        assert!(reason.contains("non-finite corrected rate"), "{reason}");
    }

    fn write_exact_log(name: &str, text: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "si-rpipc-scoreboard-test-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::write(&path, text).expect("write temp exact log");
        path
    }

    const SYMMETRIC_HEADER: &str =
        "# T/Tc\tb\texact_ln_kappa\tquadrature_gap\tanalytic_rpi\tanalytic_rpipc\tanalytic_rpipc_cumulant\n";

    #[test]
    fn exact_table_parses_symmetric_rows_and_the_asymmetric_rate() {
        let text = format!(
            "# symmetric Eckart\n{SYMMETRIC_HEADER}0.3\t3.33\t21.7\t0.0\t21.5\t21.6\t21.7\n0.4\t2.5\t13.0\t0.0\t12.8\t13.0\t13.0\n# asymmetric Eckart\nasymmetric_exact_rate\t4.056e-8\trelative_quadrature_gap\t8.5e-14\n"
        );
        let path = write_exact_log("ok", &text);
        let (rows, asymmetric) = exact_table(&path).unwrap();
        fs::remove_file(&path).ok();
        assert_eq!(rows, vec![(0.3, 21.7), (0.4, 13.0)]);
        assert!((asymmetric - 4.056e-8).abs() < 1.0e-18);
    }

    #[test]
    fn exact_table_requires_the_asymmetric_rate() {
        let text = format!(
            "# symmetric Eckart\n{SYMMETRIC_HEADER}0.3\t3.33\t21.7\t0.0\t21.5\t21.6\t21.7\n"
        );
        let path = write_exact_log("no-asym", &text);
        let error = exact_table(&path).unwrap_err().to_string();
        fs::remove_file(&path).ok();
        assert!(error.contains("no asymmetric rate"), "{error}");
    }

    #[test]
    fn exact_table_requires_at_least_one_symmetric_row() {
        let text = "# symmetric Eckart\n# asymmetric Eckart\nasymmetric_exact_rate\t4.056e-8\trelative_quadrature_gap\t8.5e-14\n";
        let path = write_exact_log("no-symmetric", text);
        let error = exact_table(&path).unwrap_err().to_string();
        fs::remove_file(&path).ok();
        assert!(error.contains("no symmetric rows"), "{error}");
    }

    #[test]
    fn exact_table_rejects_a_repeated_ratio() {
        let text = format!(
            "# symmetric Eckart\n{SYMMETRIC_HEADER}0.3\t3.33\t21.7\t0.0\t21.5\t21.6\t21.7\n0.3\t3.33\t21.7\t0.0\t21.5\t21.6\t21.7\n# asymmetric Eckart\nasymmetric_exact_rate\t4.056e-8\trelative_quadrature_gap\t8.5e-14\n"
        );
        let path = write_exact_log("dup-ratio", &text);
        let error = exact_table(&path).unwrap_err().to_string();
        fs::remove_file(&path).ok();
        assert!(error.contains("not positive or is repeated"), "{error}");
    }

    #[test]
    fn exact_table_rejects_a_non_positive_ratio() {
        let text = format!(
            "# symmetric Eckart\n{SYMMETRIC_HEADER}-0.3\t3.33\t21.7\t0.0\t21.5\t21.6\t21.7\n# asymmetric Eckart\nasymmetric_exact_rate\t4.056e-8\trelative_quadrature_gap\t8.5e-14\n"
        );
        let path = write_exact_log("neg-ratio", &text);
        let error = exact_table(&path).unwrap_err().to_string();
        fs::remove_file(&path).ok();
        assert!(error.contains("not positive or is repeated"), "{error}");
    }

    #[test]
    fn exact_table_rejects_a_symmetric_row_with_the_wrong_field_count() {
        let text = format!("# symmetric Eckart\n{SYMMETRIC_HEADER}0.3\t3.33\t21.7\n# asymmetric Eckart\nasymmetric_exact_rate\t4.056e-8\trelative_quadrature_gap\t8.5e-14\n");
        let path = write_exact_log("bad-fields", &text);
        let error = exact_table(&path).unwrap_err().to_string();
        fs::remove_file(&path).ok();
        assert!(error.contains("needs 7 fields"), "{error}");
    }

    #[test]
    fn exact_table_rejects_a_non_positive_asymmetric_rate() {
        let text = format!(
            "# symmetric Eckart\n{SYMMETRIC_HEADER}0.3\t3.33\t21.7\t0.0\t21.5\t21.6\t21.7\n# asymmetric Eckart\nasymmetric_exact_rate\t-4.056e-8\trelative_quadrature_gap\t8.5e-14\n"
        );
        let path = write_exact_log("neg-asym", &text);
        let error = exact_table(&path).unwrap_err().to_string();
        fs::remove_file(&path).ok();
        assert!(error.contains("must be positive and given once"), "{error}");
    }

    #[test]
    fn exact_table_rejects_a_repeated_asymmetric_rate() {
        let text = format!(
            "# symmetric Eckart\n{SYMMETRIC_HEADER}0.3\t3.33\t21.7\t0.0\t21.5\t21.6\t21.7\n# asymmetric Eckart\nasymmetric_exact_rate\t4.056e-8\trelative_quadrature_gap\t8.5e-14\nasymmetric_exact_rate\t5.0e-8\trelative_quadrature_gap\t8.5e-14\n"
        );
        let path = write_exact_log("dup-asym", &text);
        let error = exact_table(&path).unwrap_err().to_string();
        fs::remove_file(&path).ok();
        assert!(error.contains("must be positive and given once"), "{error}");
    }

    #[test]
    fn exact_for_finds_the_row_at_an_exact_ratio_match() {
        let exact = vec![(0.3, 21.7), (0.4, 13.0), (0.5, 8.3)];
        assert!((exact_for(&exact, 0.4).unwrap() - 13.0).abs() < 1.0e-15);
        assert!((exact_for(&exact, 0.3).unwrap() - 21.7).abs() < 1.0e-15);
    }

    #[test]
    fn exact_for_refuses_a_ratio_with_no_exact_row() {
        let exact = vec![(0.3, 21.7), (0.4, 13.0)];
        let error = exact_for(&exact, 0.35).unwrap_err().to_string();
        assert!(
            error.contains("no exact Eckart row at T/Tc = 0.35"),
            "{error}"
        );
    }
}
