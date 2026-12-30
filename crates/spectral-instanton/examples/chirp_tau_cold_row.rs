//! One cold-path row, generic over `Pes`.
//!
//! Prints the gap against an optional referee and, when the solve returns a
//! rate, can write the orbit JSON the physical-tau oracle rescores.
//! Temperatures and referees come from the command line.

use std::fs;
use std::path::{Path, PathBuf};

use spectral_instanton::{
    cbe_masses, cold_ln_kappa_with_options, coupled_masses, pre_codata_kelvin, CbePes, ColdGridMap,
    ColdOptions, ColdRate, ColdSystem, CoupledWell, Pes, SiError, KB_DEFAULT,
};

fn kind_name(error: &SiError) -> &'static str {
    match error {
        SiError::Value(_) => "Value",
        SiError::Runtime(_) => "Runtime",
        SiError::Continuation(_) => "Continuation",
        SiError::ColdContinuation(_) => "ColdContinuation",
        SiError::Coarse(_) => "Coarse",
        SiError::Spectral(_) => "Spectral",
        SiError::SpectralExclusion(_) => "SpectralExclusion",
        SiError::OutsidePredictionSupport(_) => "OutsidePredictionSupport",
        SiError::Resumed(_) => "Resumed",
        SiError::Index { .. } => "Index",
        SiError::UnresolvedKinkSign { .. } => "UnresolvedKinkSign",
        SiError::ConditioningSvd => "ConditioningSvd",
        SiError::SingularInertia => "SingularInertia",
        SiError::UnresolvedMorse { .. } => "UnresolvedMorse",
        SiError::ZeroModes { .. } => "ZeroModes",
        SiError::SingularDeterminant { .. } => "SingularDeterminant",
        SiError::Gamma2(_) => "Gamma2",
        SiError::Coupled(_) => "Coupled",
        SiError::MorseIndex(_) => "MorseIndex",
        SiError::Golden(_) => "Golden",
        SiError::Dtn(_) => "Dtn",
        SiError::Quadrature(_) => "Quadrature",
        SiError::MorseBorder { .. } => "MorseBorder",
        SiError::NonFiniteCurvature => "NonFiniteCurvature",
        SiError::NonFinite { .. } => "NonFinite",
        SiError::UnanchoredGrid => "UnanchoredGrid",
        SiError::AsymmetricGrid => "AsymmetricGrid",
        SiError::OptimizerNotConverged { .. } => "OptimizerNotConverged",
        SiError::AsymmetricOperator { .. } => "AsymmetricOperator",
        SiError::NonMonotonicInstantonRate { .. } => "NonMonotonicInstantonRate",
        SiError::RouteUnavailable { .. } => "RouteUnavailable",
        SiError::Symmetry(_) => "Symmetry",
        SiError::Sector(_) => "Sector",
        SiError::Nodal(_) => "Nodal",
        SiError::Numeric(_) => "Numeric",
        SiError::Checkpoint(_) => "Checkpoint",
        SiError::NextOrder(_) => "NextOrder",
        SiError::UntrainedCurvature { .. } => "UntrainedCurvature",
        SiError::BudgetExhausted { .. } => "BudgetExhausted",
        SiError::ValidationRefused { .. } => "ValidationRefused",
        SiError::SurfaceInUse { .. } => "SurfaceInUse",
        SiError::NoDirectional => "NoDirectional",
        SiError::TwoLoop(_) => "TwoLoop",
        SiError::FdJet(_) => "FdJet",
        SiError::RpiPc(_) => "RpiPc",
        SiError::Acc1x(_) => "Acc1x",
        SiError::UnresolvedHillMode { .. } => "UnresolvedHillMode",
        SiError::UncertifiedNodalModel { .. } => "UncertifiedNodalModel",
        SiError::Shape(_) => "Shape",
        SiError::Spd(_) => "Spd",
        SiError::Preconditioner(_) => "Preconditioner",
        SiError::Krylov(_) => "Krylov",
        SiError::RigidRankMismatch { .. } => "RigidRankMismatch",
        SiError::RotationalRankMismatch { .. } => "RotationalRankMismatch",
        SiError::NonFiniteInertia => "NonFiniteInertia",
        SiError::UnrepresentableInertiaFloor => "UnrepresentableInertiaFloor",
        SiError::UnresolvedSpectrum { .. } => "UnresolvedSpectrum",
        SiError::AmbiguousCrossing { .. } => "AmbiguousCrossing",
        SiError::InstantonCertificate { .. } => "InstantonCertificate",
        SiError::MorseDrift { .. } => "MorseDrift",
        SiError::IndexDisagreement { .. } => "IndexDisagreement",
        SiError::UnsettledCurvature { .. } => "UnsettledCurvature",
        SiError::DftSocketTimeout { .. } => "DftSocketTimeout",
        SiError::DftResponseTooLong { .. } => "DftResponseTooLong",
        SiError::ReactantRigidCount { .. } => "ReactantRigidCount",
        SiError::InconsistentTsProduct { .. } => "InconsistentTsProduct",
        SiError::Degenerate => "Degenerate",
        SiError::FrameMismatch { .. } => "FrameMismatch",
        SiError::Prefactor(_) => "Prefactor",
        SiError::GridCeiling { .. } => "GridCeiling",
        SiError::CosineGate { .. } => "CosineGate",
        SiError::KinkTail { .. } => "KinkTail",
        SiError::CosineLimit { .. } => "CosineLimit",
        SiError::UnstableReactant { .. } => "UnstableReactant",
        SiError::InconsistentCurvature { .. } => "InconsistentCurvature",
        SiError::Budget(_) => "Budget",
        SiError::UnpricedColumnRoundoff { .. } => "UnpricedColumnRoundoff",
        #[cfg(feature = "thimble")]
        SiError::Thimble(_) => "Thimble",
        SiError::Uncertified(_) => "Uncertified",
        _ => "Other",
    }
}

fn describe(error: &SiError) -> String {
    match error {
        SiError::Index { expected, found, .. } => {
            format!("Index expected={expected} found={found}")
        }
        SiError::MorseBorder { negative, border } => {
            format!("MorseBorder negative={negative} border={border}")
        }
        SiError::UnresolvedMorse {
            certified_negative,
            unresolved,
            tolerance,
            smallest_abs,
        } => format!(
            "UnresolvedMorse certified_negative={certified_negative} unresolved={unresolved} tolerance={tolerance} smallest_abs={smallest_abs}"
        ),
        SiError::RouteUnavailable { surface, detail } => {
            format!("RouteUnavailable surface={surface} detail={detail}")
        }
        SiError::NonFiniteCurvature => "NonFiniteCurvature".to_string(),
        SiError::UnanchoredGrid => "UnanchoredGrid".to_string(),
        SiError::AsymmetricGrid => "AsymmetricGrid".to_string(),
        SiError::Symmetry(refusal) => format!("Symmetry {refusal}"),
        SiError::Nodal(refusal) => format!("Nodal {refusal}"),
        other => format!("{} detail={other}", kind_name(other)),
    }
}

fn beta_at(kelvin: f64) -> Result<f64, SiError> {
    if kelvin.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(SiError::value("temperature must be positive"));
    }
    let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(kelvin));
    if !beta.is_finite() {
        return Err(SiError::runtime("beta was not finite"));
    }
    Ok(beta)
}

fn push_finite(out: &mut String, value: f64) -> Result<(), SiError> {
    if !value.is_finite() {
        return Err(SiError::runtime("a reported value was not finite"));
    }
    out.push_str(&value.to_string());
    Ok(())
}

fn write_orbit(
    path: &Path,
    surface: &str,
    beta: f64,
    e_ts: f64,
    masses: &[f64],
    rate: &ColdRate,
) -> Result<(), SiError> {
    let mut out = String::new();
    out.push_str("{\n  \"surface\": \"");
    out.push_str(surface);
    out.push_str("\",\n  \"k_count\": ");
    out.push_str(&rate.k_count.to_string());
    out.push_str(",\n  \"theta_star\": ");
    push_finite(&mut out, rate.theta_star)?;
    out.push_str(",\n  \"sigma\": ");
    push_finite(&mut out, rate.sigma)?;
    out.push_str(",\n  \"beta\": ");
    push_finite(&mut out, beta)?;
    out.push_str(",\n  \"e_ts\": ");
    push_finite(&mut out, e_ts)?;
    out.push_str(",\n  \"action\": ");
    push_finite(&mut out, rate.action)?;
    out.push_str(",\n  \"b_int\": ");
    push_finite(&mut out, rate.b_int)?;
    out.push_str(",\n  \"grad_inf_norm\": ");
    push_finite(&mut out, rate.residual_norm)?;
    out.push_str(",\n  \"cold_ln_kappa\": ");
    push_finite(&mut out, rate.log_kappa)?;
    out.push_str(",\n  \"cold_bar\": ");
    push_finite(&mut out, rate.bar)?;
    out.push_str(",\n  \"masses\": [");
    for (i, mass) in masses.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_finite(&mut out, *mass)?;
    }
    out.push_str("],\n  \"coeff\": [");
    for (i, coeff) in rate.coeff.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_finite(&mut out, *coeff)?;
    }
    out.push_str("]\n}\n");
    fs::write(path, out).map_err(|err| SiError::runtime(format!("orbit file: {err}")))
}

fn cold_row<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: ColdOptions<'_>,
) -> Result<ColdRate, SiError> {
    cold_ln_kappa_with_options(pes, system, beta, options)
}

fn print_ok(
    surface: &str,
    kelvin: f64,
    map_name: &str,
    beta: f64,
    referee: Option<f64>,
    rate: &ColdRate,
) -> Result<(), SiError> {
    let ln_kappa = rate.log_kappa;
    let bar = rate.bar;
    if !ln_kappa.is_finite() || !bar.is_finite() {
        return Err(SiError::runtime("the cold rate was not finite"));
    }
    let (gap_text, within_text) = match referee {
        Some(reference) => {
            if !reference.is_finite() {
                return Err(SiError::value("the referee was not finite"));
            }
            let gap = (ln_kappa - reference).abs();
            if !gap.is_finite() {
                return Err(SiError::runtime("the referee gap was not finite"));
            }
            (gap.to_string(), (gap <= bar).to_string())
        }
        None => ("unscored".to_string(), "unscored".to_string()),
    };
    let referee_text = match referee {
        Some(reference) => reference.to_string(),
        None => "absent".to_string(),
    };
    println!(
        "ROW surface={surface} temperature_K={kelvin} map={map_name} status=ok beta={beta} ln_kappa={ln_kappa} bar={bar} referee={referee_text} gap={gap_text} summed_bar={bar} gap_within_bar={within_text} k_count={} forces={} hvps={} index={} theta_star={} sigma={} action={} b_int={} residual={}",
        rate.k_count,
        rate.forces,
        rate.hvps,
        rate.index_one_count,
        rate.theta_star,
        rate.sigma,
        rate.action,
        rate.b_int,
        rate.residual_norm,
    );
    Ok(())
}

fn read_f64(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes = fs::read(path).map_err(|err| SiError::runtime(format!("saddle file: {err}")))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::value("the saddle file is not a sequence of f64"));
    }
    let mut values = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let mut array = [0u8; 8];
        array.copy_from_slice(chunk);
        let value = f64::from_le_bytes(array);
        if !value.is_finite() {
            return Err(SiError::runtime("a saddle coordinate was not finite"));
        }
        values.push(value);
    }
    Ok(values)
}

struct Request {
    surface: String,
    kelvin: f64,
    referee: Option<f64>,
    map_name: String,
    grid_map: ColdGridMap,
    slope_rung: bool,
    orbit: Option<PathBuf>,
}

fn parse_request() -> Result<Request, SiError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut surface: Option<String> = None;
    let mut kelvin: Option<f64> = None;
    let mut referee: Option<f64> = None;
    let mut grid_map = ColdGridMap::KineticMoments;
    let mut slope_rung = false;
    let mut orbit: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--slope" {
            slope_rung = true;
            index += 1;
            continue;
        }
        if arg == "--map" || arg == "--referee" || arg == "--orbit" {
            let value = args
                .get(index + 1)
                .ok_or_else(|| SiError::value(format!("{arg} needs a value")))?;
            match arg.as_str() {
                "--map" => {
                    grid_map = match value.as_str() {
                        "kinetic" => ColdGridMap::KineticMoments,
                        "decay" => ColdGridMap::CosineDecay,
                        "pole" => ColdGridMap::NearestPole,
                        _ => {
                            return Err(SiError::value(
                                "the chirp map must be kinetic, decay, or pole",
                            ));
                        }
                    };
                }
                "--referee" => {
                    let parsed = value
                        .parse::<f64>()
                        .map_err(|_| SiError::value("the referee is not a float"))?;
                    if !parsed.is_finite() {
                        return Err(SiError::value("the referee was not finite"));
                    }
                    referee = Some(parsed);
                }
                "--orbit" => orbit = Some(PathBuf::from(value)),
                _ => return Err(SiError::value("unknown flag")),
            }
            index += 2;
            continue;
        }
        if surface.is_none() {
            surface = Some(arg.clone());
        } else if kelvin.is_none() {
            let parsed = arg
                .parse::<f64>()
                .map_err(|_| SiError::value("the temperature is not a float"))?;
            kelvin = Some(parsed);
        } else {
            return Err(SiError::value(format!("unexpected argument {arg}")));
        }
        index += 1;
    }
    let surface = surface.ok_or_else(|| SiError::value("usage: chirp_tau_cold_row <proton|hch4> <kelvin> [--referee X] [--map kinetic|decay|pole] [--slope] [--orbit path]"))?;
    let kelvin = kelvin.ok_or_else(|| SiError::value("a temperature in kelvin is required"))?;
    let map_name = match (grid_map, slope_rung) {
        (ColdGridMap::KineticMoments, false) => "kinetic",
        (ColdGridMap::KineticMoments, true) => "slope",
        (ColdGridMap::CosineDecay, false) => "decay",
        (ColdGridMap::CosineDecay, true) => "decay-slope",
        (ColdGridMap::NearestPole, false) => "pole",
        (ColdGridMap::NearestPole, true) => "pole-slope",
    }
    .to_string();
    Ok(Request {
        surface,
        kelvin,
        referee,
        map_name,
        grid_map,
        slope_rung,
        orbit,
    })
}

fn dispatch() -> Result<(), SiError> {
    let request = parse_request()?;
    let beta = beta_at(request.kelvin)?;
    let options = ColdOptions {
        grid_map: request.grid_map,
        slope_rung: request.slope_rung,
        ..ColdOptions::default()
    };
    let outcome = match request.surface.as_str() {
        "proton" => {
            let masses = coupled_masses();
            let x_ts = vec![0.0; masses.len()];
            let mut pes = CoupledWell::new(1.0);
            let evaluated = pes.evaluate(&x_ts, 1, masses.len(), 0);
            let e_ts = evaluated.energy.first().copied().ok_or_else(|| {
                SiError::runtime("the proton saddle evaluation returned no energy")
            })?;
            if !e_ts.is_finite() {
                return Err(SiError::runtime("the proton saddle energy was not finite"));
            }
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts,
                molecule: false,
                periodic: false,
            };
            match cold_row(&mut pes, &system, beta, options) {
                Ok(rate) => {
                    print_ok(
                        "proton",
                        request.kelvin,
                        &request.map_name,
                        beta,
                        request.referee,
                        &rate,
                    )?;
                    if let Some(path) = &request.orbit {
                        write_orbit(path, "coupled_well", beta, e_ts, &masses, &rate)?;
                    }
                    Ok(())
                }
                Err(error) => {
                    println!(
                        "ROW surface=proton temperature_K={} map={} status={} gap=unscored summed_bar=unscored",
                        request.kelvin,
                        request.map_name,
                        describe(&error)
                    );
                    Ok(())
                }
            }
        }
        "hch4" => {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let mut pes = CbePes::open_located()?;
            let x_ts = read_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
            let masses = cbe_masses();
            if x_ts.len() != masses.len() {
                return Err(SiError::value("the H+CH4 saddle does not match the masses"));
            }
            let evaluated = pes.evaluate(&x_ts, 1, masses.len(), 0);
            let e_ts = evaluated.energy.first().copied().ok_or_else(|| {
                SiError::runtime("the H+CH4 saddle evaluation returned no energy")
            })?;
            if !e_ts.is_finite() {
                return Err(SiError::runtime("the H+CH4 saddle energy was not finite"));
            }
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts,
                molecule: true,
                periodic: false,
            };
            match cold_row(&mut pes, &system, beta, options) {
                Ok(rate) => {
                    print_ok(
                        "hch4",
                        request.kelvin,
                        &request.map_name,
                        beta,
                        request.referee,
                        &rate,
                    )?;
                    if let Some(path) = &request.orbit {
                        write_orbit(path, "hch4", beta, e_ts, &masses, &rate)?;
                    }
                    Ok(())
                }
                Err(error) => {
                    println!(
                        "ROW surface=hch4 temperature_K={} map={} status={} gap=unscored summed_bar=unscored",
                        request.kelvin,
                        request.map_name,
                        describe(&error)
                    );
                    Ok(())
                }
            }
        }
        _other => {
            return Err(SiError::RouteUnavailable {
                surface: std::borrow::Cow::Borrowed("chirp_tau_cold_row"),
                detail: std::borrow::Cow::Borrowed("only proton and hch4 are wired"),
            });
        }
    };
    outcome
}

fn main() -> Result<(), SiError> {
    if let Err(error) = dispatch() {
        println!("ROW status={} detail={error}", kind_name(&error));
        return Err(error);
    }
    Ok(())
}
