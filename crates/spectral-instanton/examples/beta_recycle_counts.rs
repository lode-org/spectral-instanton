//! Operation counts of the cold temperature ladder against independent cold
//! starts. Prints one CSV row per rung and route. No clocks are read.

use std::path::PathBuf;

use spectral_instanton::{
    cbe_masses, cold_ladder_with_options, cold_ln_kappa_with_options, coupled_masses,
    pre_codata_kelvin, CbePes, ColdLadderRoute, ColdOptions, ColdRate, ColdSystem, CoupledWell,
    Pes, SiError, KB_DEFAULT,
};

/// GY referees (`docs/measurements/hill-oracle.md`, 2014 k_B); each literal is
/// the shortest decimal of the binary64 the tabulated referee rounds to.
const PROTON_REFEREES: [(f64, f64); 6] = [
    (150.0, 1114.397094521986),
    (100.0, 2150.6218435445658),
    (50.0, 5274.948415490536),
    (20.0, 14647.75078264344),
    (10.0, 30268.254155744762),
    (5.0, 61508.567754766846),
];

fn beta_at(kelvin: f64) -> f64 {
    1.0 / (KB_DEFAULT * pre_codata_kelvin(kelvin))
}

fn kind(error: &SiError) -> &'static str {
    match error {
        SiError::Index { .. } => "Index",
        SiError::UnresolvedMorse { .. } => "UnresolvedMorse",
        SiError::UnresolvedKinkSign { .. } => "UnresolvedKinkSign",
        SiError::ConditioningSvd => "ConditioningSvd",
        SiError::Runtime(_) => "Runtime",
        SiError::Value(_) => "Value",
        SiError::Coarse(_) => "Coarse",
        SiError::Resumed(_) => "Resumed",
        SiError::Sector(_) => "Sector",
        SiError::Acc1x(_) => "Acc1x",
        SiError::UnresolvedHillMode { .. } => "UnresolvedHillMode",
        SiError::UncertifiedNodalModel { .. } => "UncertifiedNodalModel",
        SiError::UnresolvedSpectrum { .. } => "UnresolvedSpectrum",
        SiError::AmbiguousCrossing { .. } => "AmbiguousCrossing",
        SiError::InstantonCertificate { .. } => "InstantonCertificate",
        SiError::MorseDrift { .. } => "MorseDrift",
        SiError::IndexDisagreement { .. } => "IndexDisagreement",
        SiError::NonMonotonicInstantonRate { .. } => "NonMonotonicInstantonRate",
        SiError::UnsettledCurvature { .. } => "UnsettledCurvature",
        SiError::DftSocketTimeout { .. } => "DftSocketTimeout",
        SiError::DftResponseTooLong { .. } => "DftResponseTooLong",
        SiError::ReactantRigidCount { .. } => "ReactantRigidCount",
        SiError::InconsistentTsProduct { .. } => "InconsistentTsProduct",
        SiError::Degenerate => "Degenerate",
        SiError::FrameMismatch { .. } => "FrameMismatch",
        SiError::Numeric(_) => "Numeric",
        SiError::Checkpoint(_) => "Checkpoint",
        SiError::GridCeiling { .. } => "GridCeiling",
        SiError::CosineGate { .. } => "CosineGate",
        SiError::KinkTail { .. } => "KinkTail",
        SiError::CosineLimit { .. } => "CosineLimit",
        SiError::UnstableReactant { .. } => "UnstableReactant",
        SiError::Prefactor(_) => "Prefactor",
        SiError::InconsistentCurvature { .. } => "InconsistentCurvature",
        SiError::Budget(_) => "Budget",
        SiError::UnpricedColumnRoundoff { .. } => "UnpricedColumnRoundoff",
        #[cfg(feature = "thimble")]
        SiError::Thimble(_) => "Thimble",
        SiError::Uncertified(_) => "Uncertified",
        _ => "Other",
    }
}

fn print_row(
    surface: &str,
    kelvin: f64,
    route: &str,
    referee: Option<f64>,
    row: &Result<ColdRate, SiError>,
    conditioning: bool,
) {
    match row {
        Ok(rate) => {
            let gap = referee.map(|r| (rate.log_kappa - r).abs());
            if conditioning {
                println!(
                    "{surface},{kelvin},{route},ok,{:.15e},{:.6e},{},{},{},{},{},{},{},{},{},{},{:.6e},{:.6e},{},{},{}",
                    rate.log_kappa,
                    rate.bar,
                    gap.map_or(String::from("none"), |g| format!("{g:.6e}")),
                    rate.forces,
                    rate.hvps,
                    rate.orbit_hvps,
                    rate.det_hvps,
                    rate.saddle_hvps,
                    rate.k_count,
                    rate.newton_steps,
                    rate.index_one_count,
                    rate.det_levels,
                    rate.morse_hessian_cond,
                    rate.morse_kink_schur,
                    rate.sector_dirichlet_cond
                        .map_or_else(|| "none".to_string(), |value| format!("{value:.6e}")),
                    rate.sector_neumann_cond
                        .map_or_else(|| "none".to_string(), |value| format!("{value:.6e}")),
                    rate.sector_kink_schur_abs
                        .map_or_else(|| "none".to_string(), |value| format!("{value:.6e}")),
                );
            } else {
                println!(
                    "{surface},{kelvin},{route},ok,{:.15e},{:.6e},{},{},{},{},{},{},{},{},{}",
                    rate.log_kappa,
                    rate.bar,
                    gap.map_or(String::from("none"), |g| format!("{g:.6e}")),
                    rate.forces,
                    rate.hvps,
                    rate.orbit_hvps,
                    rate.det_hvps,
                    rate.saddle_hvps,
                    rate.k_count,
                    rate.newton_steps,
                    rate.index_one_count,
                );
            }
        }
        Err(error) => {
            let message = error.to_string().replace(',', ";").replace('\n', " ");
            if conditioning {
                println!(
                    "{surface},{kelvin},{route},{},{message},,,,,,,,,,,,,,,,",
                    kind(error)
                );
            } else {
                println!(
                    "{surface},{kelvin},{route},{},{message},,,,,,,,,,",
                    kind(error)
                );
            }
        }
    }
}

fn read_f64(path: &std::path::Path) -> Result<Vec<f64>, SiError> {
    let bytes = std::fs::read(path).map_err(|e| SiError::runtime(e.to_string()))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::value("the saddle file is not a sequence of f64"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| {
            let mut a = [0u8; 8];
            a.copy_from_slice(chunk);
            f64::from_le_bytes(a)
        })
        .collect())
}

fn controls(options: &ColdOptions<'_>) -> ColdOptions<'static> {
    ColdOptions {
        minimum_cosines: options.minimum_cosines,
        grid_map: options.grid_map,
        slope_rung: options.slope_rung,
        determinant: options.determinant,
        certify: options.certify,
        fluctuation: options.fluctuation,
        estimate: options.estimate,
        principal_axes: options.principal_axes,
        curvature: options.curvature,
        trace: None,
        map: options.map,
        amplitude: options.amplitude,
        amplitude_coefficient: options.amplitude_coefficient,
        ln_kappa_target: options.ln_kappa_target,
        rotors: options.rotors,
        noisy_forces: options.noisy_forces,
    }
}

fn proton(
    rungs: &[(f64, f64)],
    ladder_only: bool,
    cold_only: bool,
    options: &ColdOptions<'_>,
    conditioning: bool,
) -> Result<(), SiError> {
    let temperatures: Vec<f64> = rungs.iter().map(|r| r.0).collect();
    let referees: Vec<f64> = rungs.iter().map(|r| r.1).collect();
    let masses = coupled_masses();
    let x_ts = [0.0, 0.0];
    let mut probe = CoupledWell::new(1.0);
    let e_ts = probe.evaluate(&x_ts, 1, 2, 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let betas: Vec<f64> = temperatures.iter().map(|t| beta_at(*t)).collect();
    for ((t, b), r) in temperatures.iter().zip(&betas).zip(&referees) {
        if ladder_only {
            break;
        }
        let mut pes = CoupledWell::new(1.0);
        print_row(
            "proton",
            *t,
            "cold",
            Some(*r),
            &cold_ln_kappa_with_options(&mut pes, &system, *b, controls(options)),
            conditioning,
        );
    }
    if !cold_only {
        let mut pes = CoupledWell::new(1.0);
        let ladder = cold_ladder_with_options(
            &mut pes,
            &system,
            &betas,
            ColdLadderRoute::BetaRecycled,
            controls(options),
        );
        for ((t, r), row) in temperatures.iter().zip(&referees).zip(&ladder) {
            print_row("proton", *t, "ladder", Some(*r), row, conditioning);
        }
    }
    Ok(())
}

fn cbe(
    temperatures: &[f64],
    referees: &[Option<f64>],
    ladder_only: bool,
    cold_only: bool,
    options: &ColdOptions<'_>,
    conditioning: bool,
) -> Result<(), SiError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located()?;
    let x_ts = read_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };
    let betas: Vec<f64> = temperatures.iter().map(|t| beta_at(*t)).collect();
    for ((t, b), r) in temperatures.iter().zip(&betas).zip(referees) {
        if ladder_only {
            break;
        }
        print_row(
            "cbe",
            *t,
            "cold",
            *r,
            &cold_ln_kappa_with_options(&mut pes, &system, *b, controls(options)),
            conditioning,
        );
    }
    if !cold_only {
        let ladder = cold_ladder_with_options(
            &mut pes,
            &system,
            &betas,
            ColdLadderRoute::BetaRecycled,
            controls(options),
        );
        for ((t, r), row) in temperatures.iter().zip(referees).zip(&ladder) {
            print_row("cbe", *t, "ladder", *r, row, conditioning);
        }
    }
    Ok(())
}

/// One live `CbePes` per process: `CbePes::open` reruns the non-idempotent
/// `prepot()` on the library's shared state, so a second instance sits on a
/// different surface.
fn main() -> Result<(), SiError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ladder_only = args.iter().any(|a| a == "--ladder-only");
    let cold_only = args.iter().any(|a| a == "--cold-only");
    let fj = args.iter().any(|a| a == "--fairgrieve-jepson");
    let strict = args.iter().any(|a| a == "--strict");
    let conditioning = args.iter().any(|a| a == "--conditioning");
    let mut options = ColdOptions::default().with_fairgrieve_jepson(fj);
    options.certify.strict = strict;
    if conditioning {
        println!("surface,T_K,route,status,ln_kappa,bar,referee_gap,forces,hvps,orbit_hvps,det_hvps,saddle_hvps,k_count,newton_steps,index,det_levels,morse_hessian_cond,morse_kink_schur,sector_dirichlet_cond,sector_neumann_cond,sector_kink_schur_abs");
    } else {
        println!("surface,T_K,route,status,ln_kappa,bar,referee_gap,forces,hvps,orbit_hvps,det_hvps,saddle_hvps,k_count,newton_steps,index");
    }
    let which = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map_or("table", String::as_str);
    match which {
        "table" => {
            let rungs = &PROTON_REFEREES[..3];
            proton(rungs, ladder_only, cold_only, &options, conditioning)?;
            cbe(
                &[150.0, 100.0],
                &[Some(11.45022621209), Some(28.543903951198)],
                ladder_only,
                cold_only,
                &options,
                conditioning,
            )?;
        }
        "proton" => proton(
            &PROTON_REFEREES[..3],
            ladder_only,
            cold_only,
            &options,
            conditioning,
        )?,
        "cbe" => cbe(
            &[150.0, 100.0],
            &[Some(11.45022621209), Some(28.543903951198)],
            ladder_only,
            cold_only,
            &options,
            conditioning,
        )?,
        "proton-deep" => proton(
            &PROTON_REFEREES,
            ladder_only,
            cold_only,
            &options,
            conditioning,
        )?,
        "hch4" => cbe(
            &[300.0, 250.0, 200.0, 150.0],
            &[Some(2.27340607912810677), None, None, Some(11.45022621209)],
            ladder_only,
            cold_only,
            &options,
            conditioning,
        )?,
        "cbe-deep" => cbe(
            &[150.0, 100.0, 50.0, 40.0],
            &[Some(11.45022621209), Some(28.543903951198), None, None],
            ladder_only,
            cold_only,
            &options,
            conditioning,
        )?,
        other => return Err(SiError::value(format!("unknown surface set {other}"))),
    }
    Ok(())
}
