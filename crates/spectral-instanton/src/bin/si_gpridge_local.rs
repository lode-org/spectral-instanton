//! Local Gaussian-process rate on H + CH4 or the coupled proton well.
//!
//! `--direct` runs the cold rate on the true surface and prints its true
//! force and Hessian-product counts. Without it the rate comes from a
//! gpridge process refined by true points until `ln kappa` moves by no more
//! than the bar; `--referee-lo` and `--referee-hi` score the result and are
//! never read by the loop.
//!
//! ```
//! si-gpridge-local --system hch4 --temperature 300 --capi libgpr_optim.so \
//!     --cbe libcbe.so --saddle testdata/cbe_saddle_x.f64 --rounds 14 \
//!     --sweeps 400 --round-budget 1000000 --gp-sigma2 1e-20 --gp-jitter 1e-20 --curvature final-true
//! si-gpridge-local --system proton --temperature 50 --capi libgpr_optim.so \
//!     --rounds 14 --sweeps 400 --round-budget 1000000 --curvature true
//! ```
//!
//! `--curvature` names where the fluctuation curvature of each solve comes
//! from: `true` (true Hessian products in every round) or `final-true` (the
//! process until it settles, then true products). `process` (gpridge alone)
//! is refused with `untrained_curvature`: the model fits energies and
//! gradients only, so its Hessians have no error bar.
//!
//! `--acquire` picks the acquisition criterion: `conservative` (the default,
//! the larger of the energy and gradient variances), `energy-scale` (an
//! energy variance that does not mix units) or `rate-directed` (the deviation
//! of the orbit action, against the bar itself). `--max-validations` (default 3)
//! bounds the validation passes below.
//!
//! # Validation
//!
//! A settled surrogate rate is not reported on its own. The true engine
//! corrects the settled orbit and recomputes `ln kappa` (`VALIDATE` lines).
//! The run reports `converged=true` only if the two rates differ by at most
//! the bar, and then prints the true engine's rate. Otherwise the pass's true
//! points join the fit and the loop continues; after `--max-validations`
//! passes it fails with `validation_refused` (exit 2). The true forces and
//! Hessian products of the passes are counted apart from the loop's and added
//! in `total_true_forces` and `total_true_products`; a refused run prints them
//! in its `SPENT` line. The measured costs are in
//! `docs/measurements/gp-local-cost.md`: the route is slower than the direct
//! engine on every row tried.
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::time::Instant;

use spectral_instanton::{
    cbe_masses, cold_ln_kappa, cold_ln_kappa_from_orbit, cold_ln_kappa_with_orbit, coupled_masses,
    local_gp_rate, pre_codata_kelvin, seed_from_mode_scan, AcquisitionCriterion, CbePes,
    ChartedOracle, ChartedPes, ChirpMap, ColdOptions, ColdSystem, CoupledWell, CurvatureSource,
    GpCurvaturePes, HillPolicy, LinearChart, LocalGpOptions, LocalGpReport, MemoPes, Pes, SiError,
    KB_DEFAULT, LN_KAPPA_CERTIFICATION_BAR,
};

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn parsed<T: std::str::FromStr>(name: &str) -> Result<Option<T>, SiError> {
    match arg(name) {
        None => Ok(None),
        Some(text) => text
            .parse::<T>()
            .map(Some)
            .map_err(|_| SiError::value(format!("{name}: cannot parse {text}"))),
    }
}

fn required<T: std::str::FromStr>(name: &str) -> Result<T, SiError> {
    parsed(name)?.ok_or_else(|| SiError::value(format!("{name} is required")))
}

fn read_f64(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes =
        std::fs::read(path).map_err(|e| SiError::runtime(format!("{}: {e}", path.display())))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::value("not a sequence of f64"));
    }
    let values: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime("a coordinate is not finite"));
    }
    Ok(values)
}

fn beta_at(kelvin: f64, convention: &str) -> Result<f64, SiError> {
    if !(kelvin.is_finite() && kelvin > 0.0) {
        return Err(SiError::value("temperature must be positive"));
    }
    let effective = match convention {
        "precodata" => pre_codata_kelvin(kelvin),
        "codata" => kelvin,
        other => {
            return Err(SiError::value(format!(
                "--convention {other}: precodata or codata"
            )))
        }
    };
    let beta = 1.0 / (KB_DEFAULT * effective);
    if !beta.is_finite() {
        return Err(SiError::runtime("beta is not finite"));
    }
    Ok(beta)
}

fn score(system: &str, kelvin: f64, ln_kappa: f64) -> Result<(), SiError> {
    let lo: Option<f64> = parsed("--referee-lo")?;
    let hi: Option<f64> = parsed("--referee-hi")?;
    match (lo, hi) {
        (Some(lo), Some(hi)) => {
            let inside = ln_kappa >= lo && ln_kappa <= hi;
            let gap = if inside {
                0.0
            } else if ln_kappa < lo {
                lo - ln_kappa
            } else {
                ln_kappa - hi
            };
            println!("SCORE system={system} T={kelvin} referee=[{lo},{hi}] gap_to_window={gap:e} inside={inside}");
        }
        (None, None) => println!("SCORE system={system} T={kelvin} referee=absent"),
        _ => return Err(SiError::value("--referee-lo and --referee-hi go together")),
    }
    Ok(())
}

fn centre_score(system: &str, kelvin: f64, ln_kappa: f64) -> Result<(), SiError> {
    if let Some(reference) = parsed::<f64>("--referee")? {
        let gap = (ln_kappa - reference).abs();
        println!(
            "SCORE system={system} T={kelvin} referee={reference} gap={gap:e} within_bar={}",
            gap <= LN_KAPPA_CERTIFICATION_BAR
        );
        return Ok(());
    }
    score(system, kelvin, ln_kappa)
}

type Orbit = RefCell<Option<(Vec<f64>, usize, ChirpMap)>>;

/// Every true evaluation the validation passes made, kept apart from the
/// loop's own counts and added to them in the totals.
#[derive(Default)]
struct Tally {
    passes: Cell<usize>,
    forces: Cell<u64>,
    products: Cell<u64>,
    wall_s: Cell<f64>,
    hybrid: Cell<f64>,
}

impl Tally {
    fn record(
        &self,
        hybrid: f64,
        outcome: &Result<f64, SiError>,
        forces: u64,
        products: u64,
        wall_s: f64,
    ) {
        self.passes.set(self.passes.get() + 1);
        self.forces.set(self.forces.get() + forces);
        self.products.set(self.products.get() + products);
        self.wall_s.set(self.wall_s.get() + wall_s);
        match outcome {
            Ok(validated) => {
                let gap = (validated - hybrid).abs();
                println!(
                    "VALIDATE {} hybrid={hybrid:.12} validated={validated:.12} gap={gap:e} true_forces={forces} true_products={products} wall_s={wall_s:.3}",
                    self.passes.get()
                );
            }
            Err(error) => println!(
                "VALIDATE {} hybrid={hybrid:.12} refused={error} true_forces={forces} true_products={products} wall_s={wall_s:.3}",
                self.passes.get()
            ),
        }
    }
}

/// A solve on the surrogate view that keeps the converged orbit the
/// validation pass starts from.
fn solve_keeping_orbit(
    pes: &mut impl Pes,
    sys: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
) -> Result<f64, SiError> {
    *orbit.borrow_mut() = None;
    let rate =
        cold_ln_kappa_with_orbit(pes, sys, beta, ColdOptions::default(), |coeff, k, map| {
            *orbit.borrow_mut() = Some((coeff.to_vec(), k, map));
            Ok(())
        })?;
    Ok(rate.log_kappa)
}

/// The true engine's rate from the orbit the last solve settled on.
fn validate_from_orbit(
    pes: &mut impl Pes,
    sys: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
) -> Result<f64, SiError> {
    let held = orbit.borrow();
    let (coeff, k, map) = held
        .as_ref()
        .ok_or_else(|| SiError::runtime("no settled orbit to validate"))?;
    Ok(cold_ln_kappa_from_orbit(pes, sys, beta, coeff, *k, *map)?.log_kappa)
}

struct Truth(Box<dyn Pes>);

impl Pes for Truth {
    fn evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> spectral_instanton::PesDeriv {
        self.0.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<spectral_instanton::DirectionalProduct, SiError> {
        self.0.directional(x, v)
    }

    fn set_phase(&mut self, phase: spectral_instanton::Phase) {
        self.0.set_phase(phase);
    }
}

struct Case {
    masses: Vec<f64>,
    x_ts: Vec<f64>,
    e_ts: f64,
    molecule: bool,
}

fn direct(
    case: &Case,
    pes: &mut impl Pes,
    system: &str,
    kelvin: f64,
    beta: f64,
) -> Result<(), SiError> {
    let sys = ColdSystem {
        masses: &case.masses,
        x_ts: &case.x_ts,
        e_ts: case.e_ts,
        molecule: case.molecule,
        periodic: false,
    };
    let started = Instant::now();
    let rate = cold_ln_kappa(pes, &sys, beta)?;
    println!(
        "DIRECT system={system} T={kelvin} beta={beta} ln_kappa={:.12} bar={:e} true_forces={} true_hvps={} k_count={} wall_s={:.3}",
        rate.log_kappa,
        rate.bar,
        rate.forces,
        rate.hvps,
        rate.k_count,
        started.elapsed().as_secs_f64()
    );
    centre_score(system, kelvin, rate.log_kappa)
}

/// On a refusal, print what the loop and the validation passes had spent
/// before returning the error, so a refused run still has its cost.
fn unwrap_or_account<O: Pes>(
    outcome: Result<LocalGpReport, SiError>,
    gp: &GpCurvaturePes<O>,
    tally: &Tally,
    started: Instant,
) -> Result<LocalGpReport, SiError> {
    if let Err(error) = &outcome {
        println!(
            "SPENT refused={error} true_gradient={} validations={} validation_true_forces={} validation_true_products={} total_true_forces={} fits={} observations={} wall_s={:.3}",
            gp.stats.true_gradient_calls,
            tally.passes.get(),
            tally.forces.get(),
            tally.products.get(),
            gp.stats.true_gradient_calls + tally.forces.get(),
            gp.stats.fits,
            gp.stats.observations,
            started.elapsed().as_secs_f64()
        );
    }
    outcome
}

fn run() -> Result<bool, SiError> {
    let system: String = required("--system")?;
    let kelvin: f64 = required("--temperature")?;
    let convention = arg("--convention").unwrap_or_else(|| "precodata".to_string());
    let beta = beta_at(kelvin, &convention)?;
    let is_direct = std::env::args().any(|a| a == "--direct");
    let bar: f64 = parsed("--bar")?.unwrap_or(LN_KAPPA_CERTIFICATION_BAR);

    let (case, mut truth): (Case, Truth) = match system.as_str() {
        "proton" => {
            let masses = coupled_masses();
            let x_ts = vec![0.0; masses.len()];
            let mut well = CoupledWell::new(1.0);
            let e_ts = well.evaluate(&x_ts, 1, masses.len(), 0).energy[0];
            (
                Case {
                    masses,
                    x_ts,
                    e_ts,
                    molecule: false,
                },
                Truth(Box::new(well)),
            )
        }
        "hch4" => {
            let cbe: PathBuf = required("--cbe")?;
            let saddle: PathBuf = required("--saddle")?;
            let mut pes = CbePes::open(&cbe)?;
            let masses = cbe_masses();
            let x_ts = read_f64(&saddle)?;
            if x_ts.len() != masses.len() {
                return Err(SiError::value("the H+CH4 saddle does not match the masses"));
            }
            let e_ts = pes.evaluate(&x_ts, 1, masses.len(), 0).energy[0];
            (
                Case {
                    masses,
                    x_ts,
                    e_ts,
                    molecule: true,
                },
                Truth(Box::new(pes)),
            )
        }
        other => return Err(SiError::value(format!("--system {other}: proton or hch4"))),
    };
    if !case.e_ts.is_finite() {
        return Err(SiError::runtime("the saddle energy is not finite"));
    }
    if is_direct {
        direct(&case, &mut truth, &system, kelvin, beta)?;
        return Ok(true);
    }

    let capi: PathBuf = required("--capi")?;
    let max_rounds: usize = required("--rounds")?;
    let max_sweeps: usize = required("--sweeps")?;
    let sigma2: Option<f64> = parsed("--gp-sigma2")?;
    let jitter: Option<f64> = parsed("--gp-jitter")?;
    let max_iter: Option<i32> = parsed("--gp-max-iter")?;
    let configure = |cfg: &mut spectral_instanton::GprModelConfig| {
        if let Some(v) = sigma2 {
            cfg.sigma2 = v;
        }
        if let Some(v) = jitter {
            cfg.jitter_sigma2 = v;
        }
        if let Some(v) = max_iter {
            cfg.max_iter = v;
        }
    };
    let hill = match arg("--hill").as_deref() {
        None | Some("gp") => HillPolicy::Gp,
        Some("true") => HillPolicy::True,
        Some(other) => return Err(SiError::value(format!("--hill {other}: gp or true"))),
    };
    let curvature = match arg("--curvature").as_deref() {
        None => {
            return Err(SiError::value(
                "--curvature is required: true, final-true or process (process is refused)",
            ))
        }
        Some("process") => CurvatureSource::Process,
        Some("true") => CurvatureSource::True,
        Some("final-true") => CurvatureSource::FinalTrue,
        Some(other) => {
            return Err(SiError::value(format!(
                "--curvature {other}: process, true or final-true"
            )))
        }
    };
    let round_budget: u64 = required("--round-budget")?;
    let acquisition = match arg("--acquire").as_deref() {
        None | Some("conservative") => AcquisitionCriterion::Conservative,
        Some("energy-scale") => AcquisitionCriterion::EnergyScale,
        Some("rate-directed") => AcquisitionCriterion::RateDirected,
        Some(other) => {
            return Err(SiError::value(format!(
                "--acquire {other}: conservative, energy-scale or rate-directed"
            )))
        }
    };
    let max_validations: usize = parsed("--max-validations")?.unwrap_or(3);
    let options = LocalGpOptions {
        bar,
        max_rounds,
        max_sweeps,
        curvature,
        beta,
        round_budget,
        acquisition,
        max_validations,
    };
    let orbit: Orbit = RefCell::new(None);
    let tally = Tally::default();
    let started = Instant::now();
    let sys = ColdSystem {
        masses: &case.masses,
        x_ts: &case.x_ts,
        e_ts: case.e_ts,
        molecule: case.molecule,
        periodic: false,
    };

    let report = match system.as_str() {
        "proton" => {
            let d = case.masses.len();
            let span: f64 = parsed("--chart-offset")?.unwrap_or(20.0);
            let mut origin = vec![0.0; 9];
            origin[3] = span;
            origin[7] = span;
            let mut basis = vec![0.0; 9 * d];
            basis[3 * d] = 1.0;
            basis[7 * d + 1] = 1.0;
            let chart = LinearChart::new(origin, basis, d)?;
            let mut oracle = ChartedOracle::new(CoupledWell::new(1.0), chart.clone());
            let mut x9 = vec![0.0; 9];
            x9[3] = span + case.x_ts[0];
            x9[7] = span + case.x_ts[1];
            let spot = oracle.evaluate(&x9, 1, 9, 2);
            let h9 = spot
                .hessian
                .ok_or_else(|| SiError::runtime("the saddle Hessian is missing"))?;
            let mut gp = GpCurvaturePes::new(oracle, &capi, &x9, case.e_ts, &h9, hill, configure)?;
            let chart_ref = &chart;
            let rep = local_gp_rate(
                &mut gp,
                options,
                |gp| {
                    let mut charted = ChartedPes::new(gp, chart_ref);
                    let mut memo = MemoPes::new(&mut charted);
                    let rungs = seed_from_mode_scan(&mut memo, &case.x_ts, &case.masses, beta)?;
                    eprintln!(
                        "seed: {rungs} rungs, {} true points forwarded",
                        memo.forwarded
                    );
                    Ok(())
                },
                |view| {
                    let mut charted = ChartedPes::new(view, chart_ref);
                    let rate = solve_keeping_orbit(&mut charted, &sys, beta, &orbit)?;
                    tally.hybrid.set(rate);
                    Ok(rate)
                },
                |view| {
                    let asked = Instant::now();
                    let mut charted = ChartedPes::new(view, chart_ref);
                    let outcome = validate_from_orbit(&mut charted, &sys, beta, &orbit);
                    tally.record(
                        tally.hybrid.get(),
                        &outcome,
                        view.forces,
                        view.products,
                        asked.elapsed().as_secs_f64(),
                    );
                    outcome
                },
            );
            let rep = unwrap_or_account(rep, &gp, &tally, started)?;
            (rep, 1u64)
        }
        _ => {
            let n = case.masses.len();
            let mut cbe = truth;
            let mut h = vec![0.0; n * n];
            for column in 0..n {
                let weight = case.masses[column].sqrt();
                let mut direction = vec![0.0; n];
                direction[column] = 1.0 / weight;
                let product = cbe.directional(&case.x_ts, &direction)?;
                for row in 0..n {
                    h[row * n + column] = product.value[row] * weight;
                }
            }
            let mut sym = vec![0.0; n * n];
            for row in 0..n {
                for column in 0..n {
                    sym[row * n + column] = 0.5 * (h[row * n + column] + h[column * n + row]);
                }
            }
            let mut gp =
                GpCurvaturePes::new(cbe, &capi, &case.x_ts, case.e_ts, &sym, hill, configure)?;
            let rep = local_gp_rate(
                &mut gp,
                options,
                |gp| {
                    let mut memo = MemoPes::new(gp);
                    let rungs = seed_from_mode_scan(&mut memo, &case.x_ts, &case.masses, beta)?;
                    eprintln!(
                        "seed: {rungs} rungs, {} true points forwarded",
                        memo.forwarded
                    );
                    Ok(())
                },
                |view| {
                    let rate = solve_keeping_orbit(view, &sys, beta, &orbit)?;
                    tally.hybrid.set(rate);
                    Ok(rate)
                },
                |view| {
                    let asked = Instant::now();
                    let outcome = validate_from_orbit(view, &sys, beta, &orbit);
                    tally.record(
                        tally.hybrid.get(),
                        &outcome,
                        view.forces,
                        view.products,
                        asked.elapsed().as_secs_f64(),
                    );
                    outcome
                },
            );
            let rep = unwrap_or_account(rep, &gp, &tally, started)?;
            (rep, n as u64)
        }
    };
    let (report, saddle_products) = report;
    for (i, r) in report.rounds.iter().enumerate() {
        println!(
            "ROUND {} true_curvature={} ln_kappa={} untrained_ln_kappa={} refusal={:?} nodes={} max_sigma={:e} acquired={} floor={} true_gradients={} observations={} fits={} wall_s={:.3} fit_s={:.3} predict_s={:.3} variance_s={:.3} curvature_s={:.3} oracle_s={:.3} engine_s={:.3}",
            i + 1, r.true_curvature, r.ln_kappa.map_or("none".to_string(), |v| format!("{v:.12}")), r.untrained_ln_kappa.map_or("none".to_string(), |v| format!("{v:.12}")), r.refusal, r.nodes, r.max_sigma, r.acquired, r.floor, r.true_gradients, r.observations, r.fits, r.wall_s,
            r.timers.fit.as_secs_f64(), r.timers.predict.as_secs_f64(), r.timers.variance.as_secs_f64(), r.timers.curvature.as_secs_f64(), r.timers.oracle.as_secs_f64(), r.engine_s
        );
    }
    println!(
        "LOCALGP system={system} T={kelvin} beta={beta} bar={bar:e} ln_kappa={} converged={} rounds={} true_energy={} true_gradient={} true_curvature_products={} saddle_true_products={saddle_products} validations={} validation_true_forces={} validation_true_products={} validation_wall_s={:.3} total_true_forces={} total_true_products={} gp_hessians={} fits={} observations={} wall_s={:.3} fit_s={:.3} predict_s={:.3} variance_s={:.3} curvature_s={:.3} oracle_s={:.3} engine_s={:.3}",
        report.ln_kappa.map_or("none".to_string(), |v| format!("{v:.12}")),
        report.converged,
        report.rounds.len(),
        report.stats.true_energy_calls,
        report.stats.true_gradient_calls,
        report.true_products,
        tally.passes.get(),
        tally.forces.get(),
        tally.products.get(),
        tally.wall_s.get(),
        report.stats.true_gradient_calls + tally.forces.get(),
        report.true_products + tally.products.get(),
        report.stats.gp_hessians,
        report.stats.fits,
        report.stats.observations,
        started.elapsed().as_secs_f64(),
        report.timers.fit.as_secs_f64(),
        report.timers.predict.as_secs_f64(),
        report.timers.variance.as_secs_f64(),
        report.timers.curvature.as_secs_f64(),
        report.timers.oracle.as_secs_f64(),
        report.rounds.iter().map(|r| r.engine_s).sum::<f64>(),
    );
    match report.ln_kappa {
        Some(value) => centre_score(&system, kelvin, value)?,
        None => println!("SCORE system={system} T={kelvin} no rate"),
    }
    Ok(report.converged)
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[
            "--acquire",
            "--bar",
            "--capi",
            "--cbe",
            "--chart-offset",
            "--convention",
            "--curvature",
            "--gp-jitter",
            "--gp-max-iter",
            "--gp-sigma2",
            "--hill",
            "--max-validations",
            "--referee",
            "--referee-hi",
            "--referee-lo",
            "--round-budget",
            "--rounds",
            "--saddle",
            "--sweeps",
            "--system",
            "--temperature",
        ],
        switches: &["--direct"],
        positional: false,
    });
    match run() {
        Ok(true) => {}
        Ok(false) => {
            println!("LOCALGP not converged");
            std::process::exit(1);
        }
        Err(e) => {
            println!("LOCALGP failed: {e}");
            std::process::exit(2);
        }
    }
}
