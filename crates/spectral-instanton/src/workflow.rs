//! Configuration-driven command surface shared by the CLI and Python module.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use readcon_core::helpers::symbol_to_atomic_number;
use readcon_core::iterators::ConFrameIterator;
use rgpot_core::engine::{EnginePotential, EngineRequest};
use serde::{Deserialize, Serialize};

use crate::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};
use crate::{
    cold_eckart_rate_with_options, cold_ln_kappa_with_orbit, BendRate, BendSettings, CbePes,
    CertifyOptions, ColdFluctuation, ColdGridMap, ColdOptions, ColdRate, ColdSystem, GaussianOrbit,
    Pes, RgpotGate, Rotation, RotationOrbit, RotationRate, RotationSettings, SiError, AMU,
    KB_DEFAULT,
};

const HVP_STEP_BOHR: f64 = 5.0e-3;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Strictness {
    Production,
    Certified,
}

impl Default for Strictness {
    fn default() -> Self {
        Self::Production
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KbConvention {
    #[default]
    Codata2018,
    PreCodata,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OutputFormat {
    Json,
    Csv,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum WorkflowCommand {
    Rate,
    Orbit,
    Scan,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowConfig {
    #[serde(default = "schema_version")]
    pub schema_version: u32,
    pub system: SystemConfig,
    pub pes: PesConfig,
    pub temperatures: Vec<f64>,
    #[serde(default)]
    pub strictness: Strictness,
    #[serde(default)]
    pub kb_convention: KbConvention,
    /// Integrate the rate over a soft, doubly degenerate bend of the orbit.
    /// Default: yes with `kind = "cbe"` and no on every other surface.
    #[serde(default)]
    pub bend_integral: Option<bool>,
    /// Integrate the rate over a hindered internal rotation. Default: no.
    #[serde(default)]
    pub internal_rotation: Option<Rotation>,
    #[serde(default)]
    pub output: Option<OutputConfig>,
}

fn schema_version() -> u32 {
    1
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemConfig {
    pub name: String,
    pub geometry: Option<PathBuf>,
    #[serde(default)]
    pub molecule: bool,
    /// Required for XYZ files. CON masses are read from the frame.
    pub masses_amu: Option<Vec<f64>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum PesConfig {
    Eckart {
        opacity: f64,
        crossover_temperature: f64,
    },
    Proton,
    Cbe {
        library: PathBuf,
    },
    Rgpot {
        engine: PathBuf,
        config: PathBuf,
    },
    Gpridge {
        capi: PathBuf,
        oracle: Box<OracleConfig>,
        saddle_hessian: PathBuf,
        #[serde(default)]
        hill_true: bool,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum OracleConfig {
    Cbe { library: PathBuf },
    Rgpot { engine: PathBuf, config: PathBuf },
}

impl PesConfig {
    fn kind(&self) -> &'static str {
        match self {
            Self::Eckart { .. } => "eckart",
            Self::Proton => "proton",
            Self::Cbe { .. } => "cbe",
            Self::Rgpot { .. } => "rgpot",
            Self::Gpridge { .. } => "gpridge",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputConfig {
    #[serde(default = "default_format")]
    pub format: OutputFormat,
    pub path: Option<PathBuf>,
}

fn default_format() -> OutputFormat {
    OutputFormat::Json
}

#[derive(Clone, Debug)]
struct Geometry {
    symbols: Vec<String>,
    coordinates_bohr: Vec<f64>,
    masses_au: Vec<f64>,
    cell_angstrom: [f64; 9],
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkflowReport {
    pub schema_version: u32,
    pub command: WorkflowCommand,
    pub system: String,
    pub strictness: Strictness,
    pub kb_convention: KbConvention,
    pub pes: String,
    pub geometry: Option<String>,
    pub provenance: Provenance,
    pub results: Vec<RateRecord>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Provenance {
    pub git_sha: String,
    pub crate_version: String,
    pub blas: String,
    pub thread_policy: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RateRecord {
    pub temperature_k: f64,
    pub status: &'static str,
    /// Formula behind `ln_kappa`. `None` on a refused row.
    pub formula: Option<RateFormula>,
    pub ln_kappa: Option<f64>,
    pub stopping_bar: StoppingBar,
    pub evaluations: Evaluations,
    pub components: RateComponents,
    pub orbit: OrbitSummary,
    /// The rate integrated over the bend and the Gaussian rate, side by side.
    /// `None` when the bend is not integrated on this surface.
    pub bend: Option<BendSummary>,
    /// The rate integrated over an internal rotation and the Gaussian rate,
    /// side by side. `None` when the configuration names no rotation.
    pub internal_rotation: Option<RotationSummary>,
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

/// Formula of a returned `ln_kappa`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RateFormula {
    /// Every fluctuation of one orbit of Morse index 1 is Gaussian.
    Gaussian,
    /// The soft bend is integrated and every other fluctuation is Gaussian.
    BendIntegrated,
    /// One internal rotation is integrated and every other fluctuation is
    /// Gaussian.
    RotationIntegrated,
}

impl RateFormula {
    fn name(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::BendIntegrated => "bend-integrated",
            Self::RotationIntegrated => "rotation-integrated",
        }
    }
}

/// See [`crate::BendRate`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct BendSummary {
    pub integrated: BendIntegrated,
    pub gaussian: BendGaussian,
    /// 1 where the straight orbit is stable against the bend and 3 where it
    /// is not.
    pub straight_orbit_morse_index: Option<usize>,
    /// Eigenvalue of the bend on the straight orbit in atomic units.
    pub soft_eigenvalue: Option<f64>,
    /// Beads of the two full rings that carry the integral.
    pub beads: Option<[usize; 2]>,
    pub evaluations: IntegralEvaluations,
    /// Why there is no integrated rate next to a Gaussian one.
    pub refusal: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct BendIntegrated {
    pub ln_kappa: Option<f64>,
    pub bar: BendBarSummary,
}

/// `gaussian` is a stopping bar and every other part an estimate.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BendBarSummary {
    pub total: Option<f64>,
    pub gaussian: Option<f64>,
    pub beads: Option<f64>,
    pub radial: Option<f64>,
    pub angular: Option<f64>,
    pub cut: Option<f64>,
    pub coordinate: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct BendGaussian {
    /// `straight`, or `one-bent-orbit` for one of the three equivalent bent
    /// orbits. The value is not multiplied by three.
    pub orbit: Option<&'static str>,
    pub ln_kappa: Option<f64>,
    pub bar: Option<f64>,
    pub morse_index: Option<usize>,
}

/// Surface calls of an integral, which `evaluations` leaves out.
#[derive(Clone, Debug, Default, Serialize)]
pub struct IntegralEvaluations {
    pub forces: u64,
    pub hvps: u64,
}

impl BendSummary {
    fn refused(reason: impl Into<String>) -> Self {
        Self {
            refusal: Some(reason.into()),
            ..Self::default()
        }
    }

    fn new(rate: &BendRate) -> Self {
        let bar = &rate.bar;
        Self {
            integrated: BendIntegrated {
                ln_kappa: Some(rate.log_kappa),
                bar: BendBarSummary {
                    total: Some(bar.total()),
                    gaussian: Some(bar.gaussian),
                    beads: Some(bar.beads),
                    radial: Some(bar.radial),
                    angular: Some(bar.angular),
                    cut: Some(bar.cut),
                    coordinate: Some(bar.coordinate),
                },
            },
            gaussian: BendGaussian {
                orbit: Some(match rate.gaussian_orbit {
                    GaussianOrbit::Straight => "straight",
                    GaussianOrbit::Bent => "one-bent-orbit",
                }),
                ln_kappa: Some(rate.gaussian.log_kappa),
                bar: Some(rate.gaussian.bar),
                morse_index: Some(1),
            },
            straight_orbit_morse_index: Some(rate.straight_index),
            soft_eigenvalue: Some(rate.soft_eigenvalue),
            beads: Some(rate.beads),
            evaluations: IntegralEvaluations {
                forces: rate.forces,
                hvps: rate.hvps,
            },
            refusal: None,
        }
    }
}

/// See [`crate::RotationRate`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct RotationSummary {
    pub integrated: RotationIntegrated,
    pub gaussian: RotationGaussian,
    /// Integrated `κ` over the Gaussian one.
    pub integrated_over_gaussian: Option<f64>,
    /// 1 where the orbit continued from the saddle is stable against the
    /// rotation and 2 where it is not.
    pub saddle_orbit_morse_index: Option<usize>,
    /// `σ`. The integral covers one period, `2π/σ`, and `κ` multiplies the
    /// transition-state rate with its usual symmetry number.
    pub symmetry_number: Option<usize>,
    pub period_degrees: Option<f64>,
    /// Largest less smallest action over the period, in units of `ħ`.
    pub action_range: Option<f64>,
    /// Weight of the paths that exchange identical nuclei by one period. They
    /// are left out, also of the bar.
    pub exchange: Option<f64>,
    /// Angles in one period.
    pub angles: Option<usize>,
    /// Beads of the two full rings that carry the integral.
    pub beads: Option<[usize; 2]>,
    pub evaluations: IntegralEvaluations,
    /// Why there is no integrated rate next to a Gaussian one.
    pub refusal: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RotationIntegrated {
    pub ln_kappa: Option<f64>,
    pub bar: RotationBarSummary,
}

/// `gaussian` is a stopping bar and every other part an estimate.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RotationBarSummary {
    pub total: Option<f64>,
    pub gaussian: Option<f64>,
    pub beads: Option<f64>,
    pub angle: Option<f64>,
    pub coordinate: Option<f64>,
    pub winding: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RotationGaussian {
    /// `saddle`, or `half-period` for the orbit turned by half a period.
    pub orbit: Option<&'static str>,
    pub ln_kappa: Option<f64>,
    pub bar: Option<f64>,
    pub morse_index: Option<usize>,
}

impl RotationSummary {
    fn refused(reason: impl Into<String>) -> Self {
        Self {
            refusal: Some(reason.into()),
            ..Self::default()
        }
    }

    fn new(rate: &RotationRate) -> Self {
        let bar = &rate.bar;
        Self {
            integrated: RotationIntegrated {
                ln_kappa: Some(rate.log_kappa),
                bar: RotationBarSummary {
                    total: Some(bar.total()),
                    gaussian: Some(bar.gaussian),
                    beads: Some(bar.beads),
                    angle: Some(bar.angle),
                    coordinate: Some(bar.coordinate),
                    winding: Some(bar.winding),
                },
            },
            gaussian: RotationGaussian {
                orbit: Some(match rate.gaussian_orbit {
                    RotationOrbit::Saddle => "saddle",
                    RotationOrbit::HalfPeriod => "half-period",
                }),
                ln_kappa: Some(rate.gaussian),
                bar: Some(rate.gaussian_bar),
                morse_index: Some(1),
            },
            integrated_over_gaussian: Some((rate.log_kappa - rate.gaussian).exp()),
            saddle_orbit_morse_index: Some(rate.saddle_orbit_index),
            symmetry_number: Some(rate.symmetry),
            period_degrees: Some(360.0 / rate.symmetry as f64),
            action_range: Some(rate.action_range),
            exchange: Some(rate.exchange),
            angles: Some(rate.angles),
            beads: Some(rate.beads),
            evaluations: IntegralEvaluations {
                forces: rate.forces,
                hvps: rate.hvps,
            },
            refusal: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StoppingBar {
    pub total: Option<f64>,
    pub determinant: Option<f64>,
    pub orbit: Option<f64>,
    pub roundoff: Option<f64>,
    pub symmetry: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Evaluations {
    pub forces: u64,
    pub solver_force_requests: Option<u64>,
    pub hvps: u64,
    pub saddle_hvps: u64,
    pub orbit_hvps: u64,
    pub determinant_hvps: u64,
    pub gpridge: Option<GpridgeStats>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct GpridgeStats {
    pub true_energy_calls: u64,
    pub true_gradient_calls: u64,
    pub true_hessian_calls: u64,
    pub gp_hessians: u64,
    pub gp_predictions: u64,
    pub fits: u64,
    pub observations: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RateComponents {
    pub action: Option<f64>,
    pub log_determinant: Option<f64>,
    pub phase: Option<f64>,
    pub rotation: Option<f64>,
    pub stable_modes: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct OrbitSummary {
    pub cosines: Option<usize>,
    pub rungs: Option<usize>,
    pub rejected_steps: Option<usize>,
    pub newton_steps: Option<usize>,
    pub residual_norm: Option<f64>,
    pub morse_index: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Refusal {
    pub kind: String,
    pub reason: String,
}

impl WorkflowConfig {
    pub fn from_path(path: &Path) -> Result<Self, SiError> {
        let text = fs::read_to_string(path)
            .map_err(|error| SiError::runtime(format!("read {}: {error}", path.display())))?;
        let mut config: Self = toml::from_str(&text)
            .map_err(|error| SiError::value(format!("TOML {}: {error}", path.display())))?;
        if config.schema_version != 1 {
            return Err(SiError::value(format!(
                "unsupported config schema {}; expected 1",
                config.schema_version
            )));
        }
        if config.temperatures.is_empty()
            || config
                .temperatures
                .iter()
                .any(|temperature| !temperature.is_finite() || *temperature <= 0.0)
        {
            return Err(SiError::value(
                "temperatures must contain positive finite kelvin values",
            ));
        }
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        if let Some(geometry) = &mut config.system.geometry {
            resolve_path(base, geometry);
        }
        match &mut config.pes {
            PesConfig::Eckart { .. } | PesConfig::Proton => {}
            PesConfig::Cbe { library } => resolve_path(base, library),
            PesConfig::Rgpot { engine, config } => {
                resolve_path(base, engine);
                resolve_path(base, config);
            }
            PesConfig::Gpridge { oracle, .. } => resolve_oracle_paths(base, oracle),
        }
        if let PesConfig::Gpridge {
            capi,
            saddle_hessian,
            ..
        } = &mut config.pes
        {
            resolve_path(base, capi);
            resolve_path(base, saddle_hessian);
        }
        if let Some(output) = &mut config.output {
            if let Some(path) = &mut output.path {
                if path != Path::new("-") {
                    resolve_path(base, path);
                }
            }
        }
        Ok(config)
    }
}

fn resolve_oracle_paths(base: &Path, oracle: &mut OracleConfig) {
    match oracle {
        OracleConfig::Cbe { library } => resolve_path(base, library),
        OracleConfig::Rgpot { engine, config } => {
            resolve_path(base, engine);
            resolve_path(base, config);
        }
    }
}

fn resolve_path(base: &Path, path: &mut PathBuf) {
    if path.is_relative() {
        *path = base.join(&*path);
    }
}

pub fn execute_path(path: &Path, command: WorkflowCommand) -> Result<WorkflowReport, SiError> {
    let config = WorkflowConfig::from_path(path)?;
    execute(&config, command)
}

pub fn execute(
    config: &WorkflowConfig,
    command: WorkflowCommand,
) -> Result<WorkflowReport, SiError> {
    if matches!(config.pes, PesConfig::Eckart { .. } | PesConfig::Proton) {
        validate_config(config, None)?;
    }
    let geometry = read_geometry(&config.system)?;
    validate_config(config, geometry.as_ref())?;
    let provenance = Provenance {
        git_sha: option_env!("SPECTRAL_INSTANTON_GIT_SHA")
            .unwrap_or("unknown")
            .to_string(),
        crate_version: env!("CARGO_PKG_VERSION").to_string(),
        blas: blas_provenance(),
        thread_policy: crate::THREAD_POLICY.to_string(),
    };
    let mut report = WorkflowReport {
        schema_version: 1,
        command,
        system: config.system.name.clone(),
        strictness: config.strictness,
        kb_convention: config.kb_convention,
        pes: config.pes.kind().to_string(),
        geometry: config
            .system
            .geometry
            .as_ref()
            .map(|path| path.display().to_string()),
        provenance,
        results: Vec::new(),
    };
    match &config.pes {
        PesConfig::Eckart {
            opacity,
            crossover_temperature,
        } => {
            let barrier = crate::Eckart::from_opacity(*opacity, *crossover_temperature)?;
            for &temperature in command_temperatures(config, command) {
                let started = Instant::now();
                let row = match cold_eckart_rate_with_options(
                    &barrier,
                    effective_temperature(config, temperature),
                    ColdOptions {
                        certify: CertifyOptions {
                            strict: config.strictness == Strictness::Certified,
                            jacobi_flow: false,
                        },
                        ..ColdOptions::default()
                    },
                ) {
                    Ok(rate) => RateRecord {
                        temperature_k: temperature,
                        status: "ok",
                        formula: Some(RateFormula::Gaussian),
                        ln_kappa: Some(rate.log_kappa),
                        stopping_bar: StoppingBar {
                            total: Some(rate.bar),
                            determinant: Some(rate.det_bar),
                            orbit: Some(rate.orbit_bar),
                            roundoff: Some(rate.roundoff_bar),
                            symmetry: Some(rate.symmetry_bar),
                        },
                        evaluations: Evaluations {
                            forces: rate.forces,
                            hvps: rate.hvps,
                            saddle_hvps: rate.saddle_hvps,
                            orbit_hvps: rate.orbit_hvps,
                            determinant_hvps: rate.det_hvps,
                            ..Evaluations::default()
                        },
                        components: RateComponents {
                            action: Some(rate.action),
                            log_determinant: Some(rate.log_det),
                            phase: Some(rate.phase),
                            ..RateComponents::default()
                        },
                        orbit: OrbitSummary {
                            cosines: Some(rate.cosines),
                            rungs: Some(rate.rungs),
                            rejected_steps: Some(rate.rejected),
                            newton_steps: Some(rate.newton_steps),
                            ..OrbitSummary::default()
                        },
                        bend: None,
                        internal_rotation: None,
                        refusal: None,
                        wall_seconds: started.elapsed().as_secs_f64(),
                    },
                    Err(error) => refused(temperature, error, started),
                };
                report.results.push(row);
            }
        }
        PesConfig::Proton => {
            let mut pes = crate::CoupledWell::new(1.0);
            let coordinates_bohr = vec![0.0, 0.0];
            let masses_au = crate::coupled_masses();
            let proton = Geometry {
                symbols: vec!["H".to_string()],
                coordinates_bohr,
                masses_au,
                cell_angstrom: [0.0; 9],
            };
            let point = pes.evaluate(
                &proton.coordinates_bohr,
                1,
                proton.coordinates_bohr.len(),
                0,
            );
            let energy = point
                .energy
                .first()
                .copied()
                .ok_or_else(|| SiError::runtime("proton toy returned no saddle energy"))?;
            run_generic(config, command, &proton, energy, &mut pes, &mut report);
        }
        PesConfig::Cbe { library } => {
            let geometry = require_geometry(geometry.as_ref(), "CBE")?;
            let mut pes = CbePes::open(library)?;
            validate_pes_dimension(geometry, pes.dimension(), "CBE")?;
            let point = pes.evaluate(
                &geometry.coordinates_bohr,
                1,
                geometry.coordinates_bohr.len(),
                0,
            );
            let energy = point
                .energy
                .first()
                .copied()
                .ok_or_else(|| SiError::runtime("CBE returned no saddle energy"))?;
            run_generic(config, command, geometry, energy, &mut pes, &mut report);
        }
        PesConfig::Rgpot {
            engine,
            config: engine_config,
        } => {
            let geometry = require_geometry(geometry.as_ref(), "rgpot")?;
            let (mut pes, stats) = engine_gate(engine, engine_config, geometry)?;
            let energy = pes.one(&geometry.coordinates_bohr)?.0;
            run_generic_monitored(
                config,
                command,
                geometry,
                energy,
                &mut pes,
                &mut report,
                move |gate| engine_stats(gate, &stats),
            );
        }
        PesConfig::Gpridge {
            capi,
            oracle,
            saddle_hessian,
            hill_true,
        } => {
            #[cfg(feature = "gpridge")]
            {
                let geometry = require_geometry(geometry.as_ref(), "gpridge")?;
                let (mut oracle, oracle_stats) = build_oracle(oracle, geometry)?;
                let energy = oracle.saddle_energy(&geometry.coordinates_bohr)?;
                let hessian = read_f64_inline(saddle_hessian)?;
                let policy = if *hill_true {
                    crate::HillPolicy::True
                } else {
                    crate::HillPolicy::Gp
                };
                let mut pes = crate::GpCurvaturePes::new(
                    oracle,
                    capi,
                    &geometry.coordinates_bohr,
                    energy,
                    &hessian,
                    policy,
                    |_| {},
                )?;
                run_generic_monitored(
                    config,
                    command,
                    geometry,
                    energy,
                    &mut pes,
                    &mut report,
                    move |gp| gpridge_stats(gp, &oracle_stats),
                );
            }
            #[cfg(not(feature = "gpridge"))]
            {
                let _ = (capi, oracle, saddle_hessian, hill_true);
                return Err(SiError::RouteUnavailable {
                    surface: std::borrow::Cow::Borrowed("gpridge"),
                    detail: std::borrow::Cow::Borrowed("rebuild with --features gpridge"),
                });
            }
        }
    }
    Ok(report)
}

fn command_temperatures(config: &WorkflowConfig, command: WorkflowCommand) -> &[f64] {
    match command {
        WorkflowCommand::Orbit => &config.temperatures[..1],
        WorkflowCommand::Rate | WorkflowCommand::Scan => &config.temperatures,
    }
}

fn effective_temperature(config: &WorkflowConfig, temperature: f64) -> f64 {
    match config.kb_convention {
        KbConvention::Codata2018 => temperature,
        KbConvention::PreCodata => crate::spectral::pre_codata_kelvin(temperature),
    }
}

fn validate_config(config: &WorkflowConfig, geometry: Option<&Geometry>) -> Result<(), SiError> {
    let analytic = matches!(config.pes, PesConfig::Eckart { .. } | PesConfig::Proton);
    if config.bend_integral == Some(true)
        && !matches!(config.pes, PesConfig::Cbe { .. } | PesConfig::Rgpot { .. })
    {
        return Err(SiError::value(
            "bend_integral needs a molecule on a cbe or rgpot surface",
        ));
    }
    if config.internal_rotation.is_some() {
        if !matches!(config.pes, PesConfig::Cbe { .. } | PesConfig::Rgpot { .. })
            || !config.system.molecule
        {
            return Err(SiError::value(
                "internal_rotation needs a molecule on a cbe or rgpot surface",
            ));
        }
        if integrates_bend(config) {
            return Err(SiError::value(
                "internal_rotation and bend_integral cannot be combined: set bend_integral = false",
            ));
        }
    }
    if analytic {
        if config.system.geometry.is_some()
            || config.system.masses_amu.is_some()
            || config.system.molecule
        {
            return Err(SiError::value(
                "analytic toy systems must omit system.geometry and system.masses_amu and set system.molecule = false",
            ));
        }
        return Ok(());
    }
    let geometry = require_geometry(geometry, config.pes.kind())?;
    if geometry.coordinates_bohr.is_empty()
        || geometry.coordinates_bohr.len() != geometry.masses_au.len()
    {
        return Err(SiError::value("geometry coordinates and masses disagree"));
    }
    Ok(())
}

fn require_geometry<'a>(
    geometry: Option<&'a Geometry>,
    surface: &str,
) -> Result<&'a Geometry, SiError> {
    geometry.ok_or_else(|| SiError::value(format!("{surface} requires system.geometry")))
}

fn validate_pes_dimension(
    geometry: &Geometry,
    expected: usize,
    surface: &str,
) -> Result<(), SiError> {
    if geometry.coordinates_bohr.len() != expected {
        return Err(SiError::value(format!(
            "{surface} reports {expected} coordinates but the geometry has {}",
            geometry.coordinates_bohr.len()
        )));
    }
    Ok(())
}

fn run_generic<P: Pes>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    saddle_energy: f64,
    pes: &mut P,
    report: &mut WorkflowReport,
) {
    run_generic_monitored(
        config,
        command,
        geometry,
        saddle_energy,
        pes,
        report,
        |_| SurfaceSnapshot::default(),
    );
}

#[derive(Clone, Debug, Default)]
struct SurfaceSnapshot {
    force_calls: Option<u64>,
    failure: Option<String>,
    gp: Option<GpridgeStats>,
}

fn run_generic_monitored<P: Pes>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    saddle_energy: f64,
    pes: &mut P,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let mut previous = monitor(pes);
    if let Some(reason) = previous.failure.as_deref() {
        for &temperature in command_temperatures(config, command) {
            report.results.push(refused(
                temperature,
                SiError::runtime(reason),
                Instant::now(),
            ));
        }
        return;
    }
    for &temperature in command_temperatures(config, command) {
        let started = Instant::now();
        let system = ColdSystem {
            masses: &geometry.masses_au,
            x_ts: &geometry.coordinates_bohr,
            e_ts: saddle_energy,
            molecule: config.system.molecule,
            periodic: false,
        };
        let effective = effective_temperature(config, temperature);
        let mut orbit = None;
        let result = cold_ln_kappa_with_orbit(
            pes,
            &system,
            1.0 / (KB_DEFAULT * effective),
            cold_options(config),
            |coeff, k_count, map| {
                orbit = Some(crate::rotation::OrbitCosines {
                    coeff: coeff.to_vec(),
                    k_count,
                    map,
                });
                Ok(())
            },
        );
        let current = monitor(pes);
        let surface_failure = current.failure.as_deref();
        let failed = surface_failure.is_some();
        let mut record = match (result, surface_failure) {
            (_, Some(reason)) => refused(temperature, SiError::runtime(reason), started),
            (Ok(rate), None) => record_from_cold(temperature, rate, started),
            (Err(error), None) => refused(temperature, error, started),
        };
        apply_surface_delta(&mut record, &previous, &current);
        previous = current;
        if !failed && integrates_bend(config) && takes_integral(&record) {
            let mut rate =
                crate::bend_integrated_rate(pes, &system, effective, &BendSettings::default());
            previous = monitor(pes);
            if let Some(reason) = previous.failure.as_deref() {
                rate = Err(SiError::runtime(reason));
            }
            apply_bend(&mut record, rate);
            record.wall_seconds = started.elapsed().as_secs_f64();
        }
        if let (Some(rotation), Some(orbit), false, true) = (
            &config.internal_rotation,
            &orbit,
            failed,
            takes_integral(&record),
        ) {
            let mut rate = crate::rotation::integrate_over_rotation(
                pes,
                &system,
                effective,
                rotation,
                &RotationSettings::default(),
                orbit,
                record.ln_kappa.zip(record.stopping_bar.total),
                cold_options(config),
            );
            previous = monitor(pes);
            if let Some(reason) = previous.failure.as_deref() {
                rate = Err(SiError::runtime(reason));
            }
            apply_rotation(&mut record, rate);
            record.wall_seconds = started.elapsed().as_secs_f64();
        }
        report.results.push(record);
    }
}

fn cold_options(config: &WorkflowConfig) -> ColdOptions<'static> {
    ColdOptions {
        minimum_cosines: 3,
        grid_map: ColdGridMap::KineticMoments,
        determinant: crate::cold::ColdDeterminant::UniformStormer,
        certify: CertifyOptions {
            strict: config.strictness == Strictness::Certified,
            jacobi_flow: false,
        },
        fluctuation: ColdFluctuation::Shooting,
        estimate: Default::default(),
        principal_axes: false,
        ..ColdOptions::default()
    }
}

fn integrates_bend(config: &WorkflowConfig) -> bool {
    config
        .bend_integral
        .unwrap_or(matches!(config.pes, PesConfig::Cbe { .. }))
}

/// A soft mode is integrated next to a rate, and in place of one when the
/// orbit has more than one negative mode.
fn takes_integral(record: &RateRecord) -> bool {
    record
        .refusal
        .as_ref()
        .is_none_or(|refusal| refusal.kind == "morse-index")
}

/// Put the integrated rate beside the Gaussian one of the row. A row that was
/// refused because the straight orbit has index 3 returns the integrated rate.
fn apply_bend(record: &mut RateRecord, rate: Result<BendRate, SiError>) {
    let rate = match (rate, record.refusal.as_mut()) {
        (Ok(rate), _) => rate,
        (Err(error), None) => {
            record.bend = Some(BendSummary::refused(error.to_string()));
            return;
        }
        (Err(error), Some(refusal)) => {
            refusal.reason = format!(
                "{}; the rate integrated over the bend was refused too: {error}",
                refusal.reason
            );
            return;
        }
    };
    let mut bend = BendSummary::new(&rate);
    match (record.ln_kappa, rate.gaussian_orbit) {
        (Some(returned), GaussianOrbit::Straight) => {
            let bar = record.stopping_bar.total.unwrap_or(0.0);
            let miss = (returned - rate.gaussian.log_kappa).abs();
            if !(miss <= bar + rate.gaussian.bar) {
                record.bend = Some(BendSummary::refused(format!(
                    "the two Gaussian rates of the straight orbit differ by {miss:.2e}"
                )));
                return;
            }
            bend.gaussian.ln_kappa = Some(returned);
            bend.gaussian.bar = Some(bar);
        }
        (None, GaussianOrbit::Bent) => {
            let gaussian = &rate.gaussian;
            record.status = "ok";
            record.refusal = None;
            record.formula = Some(RateFormula::BendIntegrated);
            record.ln_kappa = Some(rate.log_kappa);
            record.stopping_bar.total = Some(rate.bar.total());
            record.evaluations = Evaluations {
                forces: gaussian.forces,
                hvps: gaussian.hvps,
                saddle_hvps: gaussian.saddle_hvps,
                orbit_hvps: gaussian.orbit_hvps,
                determinant_hvps: gaussian.det_hvps,
                ..Evaluations::default()
            };
            bend.evaluations.forces -= gaussian.forces;
            bend.evaluations.hvps -= gaussian.hvps;
            record.orbit = OrbitSummary {
                cosines: Some(gaussian.k_count),
                morse_index: Some(1),
                ..OrbitSummary::default()
            };
        }
        (Some(_), GaussianOrbit::Bent) => {
            bend = BendSummary::refused(
                "the temperature is too close to the split: two counts of the negative modes of \
                 the straight orbit disagree",
            );
        }
        (None, GaussianOrbit::Straight) => return,
    }
    record.bend = Some(bend);
}

/// Put the rate integrated over the rotation beside the Gaussian one of the
/// row. A row that was refused because the orbit from the saddle has index 2
/// returns the integrated rate.
fn apply_rotation(record: &mut RateRecord, rate: Result<RotationRate, SiError>) {
    let rate = match (rate, record.refusal.as_mut()) {
        (Ok(rate), _) => rate,
        (Err(error), None) => {
            record.internal_rotation = Some(RotationSummary::refused(error.to_string()));
            return;
        }
        (Err(error), Some(refusal)) => {
            refusal.reason = format!(
                "{}; the rate integrated over the rotation was refused too: {error}",
                refusal.reason
            );
            return;
        }
    };
    if let Some(solved) = &rate.turned {
        let turned = record_from_cold(record.temperature_k, (**solved).clone(), Instant::now());
        *record = RateRecord {
            formula: Some(RateFormula::RotationIntegrated),
            ln_kappa: Some(rate.log_kappa),
            stopping_bar: StoppingBar {
                total: Some(rate.bar.total()),
                ..StoppingBar::default()
            },
            components: RateComponents::default(),
            ..turned
        };
    }
    record.internal_rotation = Some(RotationSummary::new(&rate));
}

fn apply_surface_delta(record: &mut RateRecord, before: &SurfaceSnapshot, after: &SurfaceSnapshot) {
    // A refused row keeps its refusal and does not take this interval's call delta.
    if row_is_refused(record.status, record.refusal.is_some()) {
        return;
    }
    if let (Some(before), Some(after)) = (before.force_calls, after.force_calls) {
        record.evaluations.solver_force_requests = Some(record.evaluations.forces);
        record.evaluations.forces = after - before;
    }
    if let (Some(before), Some(after)) = (before.gp, after.gp) {
        record.evaluations.gpridge = Some(GpridgeStats {
            true_energy_calls: after.true_energy_calls - before.true_energy_calls,
            true_gradient_calls: after.true_gradient_calls - before.true_gradient_calls,
            true_hessian_calls: after.true_hessian_calls - before.true_hessian_calls,
            gp_hessians: after.gp_hessians - before.gp_hessians,
            gp_predictions: after.gp_predictions - before.gp_predictions,
            fits: after.fits - before.fits,
            observations: after.observations - before.observations,
        });
    }
}

fn record_from_cold(temperature: f64, rate: ColdRate, started: Instant) -> RateRecord {
    RateRecord {
        temperature_k: temperature,
        status: "ok",
        formula: Some(RateFormula::Gaussian),
        ln_kappa: Some(rate.log_kappa),
        stopping_bar: StoppingBar {
            total: Some(rate.bar),
            determinant: Some(rate.det_bar),
            orbit: Some(rate.orbit_bar),
            roundoff: Some(rate.roundoff_bar),
            symmetry: Some(rate.symmetry_bar),
        },
        evaluations: Evaluations {
            forces: rate.forces,
            hvps: rate.hvps,
            saddle_hvps: rate.saddle_hvps,
            orbit_hvps: rate.orbit_hvps,
            determinant_hvps: rate.det_hvps,
            ..Evaluations::default()
        },
        components: RateComponents {
            action: Some(rate.action),
            log_determinant: Some(rate.log_det),
            phase: Some(rate.phase),
            rotation: Some(rate.log_rot),
            stable_modes: Some(rate.log_2sinh),
        },
        orbit: OrbitSummary {
            cosines: Some(rate.k_count),
            rungs: Some(rate.rungs),
            rejected_steps: Some(rate.rejected),
            newton_steps: Some(rate.newton_steps),
            residual_norm: Some(rate.residual_norm),
            morse_index: Some(rate.index_one_count),
        },
        bend: None,
        internal_rotation: None,
        refusal: None,
        wall_seconds: started.elapsed().as_secs_f64(),
    }
}

fn refused(temperature: f64, error: SiError, started: Instant) -> RateRecord {
    RateRecord {
        temperature_k: temperature,
        status: "refused",
        formula: None,
        ln_kappa: None,
        stopping_bar: StoppingBar::default(),
        evaluations: Evaluations::default(),
        components: RateComponents::default(),
        orbit: OrbitSummary::default(),
        bend: None,
        internal_rotation: None,
        refusal: Some(Refusal {
            kind: refusal_kind(&error).to_string(),
            reason: error.to_string(),
        }),
        wall_seconds: started.elapsed().as_secs_f64(),
    }
}

/// A row is refused when its status says so or a typed refusal is attached.
/// The surface-delta update, the JSON writer, and the CSV writer all use
/// this check, so a rate, bar, count, or log term is not published beside a refusal.
fn row_is_refused(status: &str, refusal_present: bool) -> bool {
    status == "refused" || refusal_present
}

fn refusal_kind(error: &SiError) -> &'static str {
    match error {
        SiError::Value(_) => "invalid-input",
        SiError::Index { .. } | SiError::MorseBorder { .. } | SiError::ZeroModes { .. } => {
            "morse-index"
        }
        SiError::OutsidePredictionSupport(_) => "outside-prediction-support",
        SiError::OptimizerNotConverged { .. } | SiError::Continuation(_) | SiError::Resumed(_) => {
            "non-convergence"
        }
        SiError::Coarse(_) => "insufficient-resolution",
        SiError::RouteUnavailable { .. } => "route-unavailable",
        _ => "numerical-refusal",
    }
}

pub fn render(report: &WorkflowReport, format: OutputFormat) -> Result<String, SiError> {
    match format {
        OutputFormat::Json => {
            let mut value = serde_json::to_value(report)
                .map_err(|error| SiError::runtime(format!("serialize JSON: {error}")))?;
            blank_refused_measurements(&mut value);
            serde_json::to_string_pretty(&value)
                .map(|mut text| {
                    text.push('\n');
                    text
                })
                .map_err(|error| SiError::runtime(format!("serialize JSON: {error}")))
        }
        OutputFormat::Csv => render_csv(report),
    }
}

/// A refused row carries its refusal and no rate, bar, count, or log term.
fn blank_refused_measurements(value: &mut serde_json::Value) {
    let Some(rows) = value
        .get_mut("results")
        .and_then(|item| item.as_array_mut())
    else {
        return;
    };
    for row in rows {
        let status = row
            .get("status")
            .and_then(|item| item.as_str())
            .unwrap_or("");
        let refusal_present = matches!(row.get("refusal"), Some(item) if !item.is_null());
        if !row_is_refused(status, refusal_present) {
            continue;
        }
        for key in ["ln_kappa", "formula", "bend", "internal_rotation"] {
            if let Some(slot) = row.get_mut(key) {
                *slot = serde_json::Value::Null;
            }
        }
        for key in ["stopping_bar", "evaluations", "components", "orbit"] {
            if let Some(object) = row.get_mut(key) {
                null_object_fields(object);
            }
        }
    }
}

fn null_object_fields(value: &mut serde_json::Value) {
    let Some(map) = value.as_object_mut() else {
        return;
    };
    for field in map.values_mut() {
        *field = serde_json::Value::Null;
    }
}

fn publish_cell(refused: bool, text: String) -> String {
    if refused {
        String::new()
    } else {
        text
    }
}

fn render_csv(report: &WorkflowReport) -> Result<String, SiError> {
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer
        .write_record([
            "system",
            "command",
            "strictness",
            "kb_convention",
            "temperature_k",
            "status",
            "ln_kappa",
            "bar_total",
            "bar_determinant",
            "bar_orbit",
            "bar_roundoff",
            "bar_symmetry",
            "forces",
            "solver_force_requests",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
            "action",
            "log_determinant",
            "phase",
            "rotation",
            "stable_modes",
            "cosines",
            "gp_true_energy_calls",
            "gp_true_gradient_calls",
            "gp_true_hessian_calls",
            "gp_hessians",
            "gp_predictions",
            "gp_fits",
            "gp_observations",
            "refusal_kind",
            "refusal_reason",
            "git_sha",
            "blas",
            "formula",
            "bend_integrated_ln_kappa",
            "bend_integrated_bar",
            "bend_bar_gaussian",
            "bend_bar_beads",
            "bend_bar_radial",
            "bend_bar_angular",
            "bend_bar_cut",
            "bend_bar_coordinate",
            "gaussian_orbit",
            "gaussian_ln_kappa",
            "gaussian_bar",
            "gaussian_morse_index",
            "straight_orbit_morse_index",
            "soft_eigenvalue",
            "bend_refusal",
            "internal_rotation_ln_kappa",
            "internal_rotation_bar",
            "internal_rotation_bar_gaussian",
            "internal_rotation_bar_beads",
            "internal_rotation_bar_angle",
            "internal_rotation_bar_coordinate",
            "internal_rotation_bar_winding",
            "internal_rotation_gaussian_orbit",
            "internal_rotation_gaussian_ln_kappa",
            "internal_rotation_gaussian_bar",
            "internal_rotation_saddle_orbit_morse_index",
            "internal_rotation_symmetry_number",
            "internal_rotation_action_range",
            "internal_rotation_exchange",
            "internal_rotation_refusal",
        ])
        .map_err(|error| SiError::runtime(format!("serialize CSV header: {error}")))?;
    for row in &report.results {
        let refusal = row.refusal.as_ref();
        let refused = row_is_refused(row.status, refusal.is_some());
        let gp = row.evaluations.gpridge;
        let bend = row.bend.clone().unwrap_or_default();
        let (integrated, gaussian) = (&bend.integrated, &bend.gaussian);
        let turn = row.internal_rotation.clone().unwrap_or_default();
        let count = |value: Option<usize>| {
            publish_cell(refused, value.map(|n| n.to_string()).unwrap_or_default())
        };
        let number = |value: Option<f64>| publish_cell(refused, optional(value));
        writer
            .write_record([
                report.system.clone(),
                format!("{:?}", report.command).to_lowercase(),
                format!("{:?}", report.strictness).to_lowercase(),
                match report.kb_convention {
                    KbConvention::Codata2018 => "codata2018".to_string(),
                    KbConvention::PreCodata => "pre_codata".to_string(),
                },
                row.temperature_k.to_string(),
                row.status.to_string(),
                publish_cell(refused, optional(row.ln_kappa)),
                publish_cell(refused, optional(row.stopping_bar.total)),
                publish_cell(refused, optional(row.stopping_bar.determinant)),
                publish_cell(refused, optional(row.stopping_bar.orbit)),
                publish_cell(refused, optional(row.stopping_bar.roundoff)),
                publish_cell(refused, optional(row.stopping_bar.symmetry)),
                publish_cell(refused, row.evaluations.forces.to_string()),
                publish_cell(
                    refused,
                    row.evaluations
                        .solver_force_requests
                        .map(|value| value.to_string())
                        .unwrap_or_default(),
                ),
                publish_cell(refused, row.evaluations.hvps.to_string()),
                publish_cell(refused, row.evaluations.saddle_hvps.to_string()),
                publish_cell(refused, row.evaluations.orbit_hvps.to_string()),
                publish_cell(refused, row.evaluations.determinant_hvps.to_string()),
                publish_cell(refused, optional(row.components.action)),
                publish_cell(refused, optional(row.components.log_determinant)),
                publish_cell(refused, optional(row.components.phase)),
                publish_cell(refused, optional(row.components.rotation)),
                publish_cell(refused, optional(row.components.stable_modes)),
                publish_cell(
                    refused,
                    row.orbit
                        .cosines
                        .map(|value| value.to_string())
                        .unwrap_or_default(),
                ),
                publish_cell(
                    refused,
                    gp.map(|stats| stats.true_energy_calls.to_string())
                        .unwrap_or_default(),
                ),
                publish_cell(
                    refused,
                    gp.map(|stats| stats.true_gradient_calls.to_string())
                        .unwrap_or_default(),
                ),
                publish_cell(
                    refused,
                    gp.map(|stats| stats.true_hessian_calls.to_string())
                        .unwrap_or_default(),
                ),
                publish_cell(
                    refused,
                    gp.map(|stats| stats.gp_hessians.to_string())
                        .unwrap_or_default(),
                ),
                publish_cell(
                    refused,
                    gp.map(|stats| stats.gp_predictions.to_string())
                        .unwrap_or_default(),
                ),
                publish_cell(
                    refused,
                    gp.map(|stats| stats.fits.to_string()).unwrap_or_default(),
                ),
                publish_cell(
                    refused,
                    gp.map(|stats| stats.observations.to_string())
                        .unwrap_or_default(),
                ),
                refusal.map(|item| item.kind.clone()).unwrap_or_default(),
                refusal.map(|item| item.reason.clone()).unwrap_or_default(),
                report.provenance.git_sha.clone(),
                report.provenance.blas.clone(),
                publish_cell(
                    refused,
                    row.formula
                        .map(|f| f.name().to_string())
                        .unwrap_or_default(),
                ),
                number(integrated.ln_kappa),
                number(integrated.bar.total),
                number(integrated.bar.gaussian),
                number(integrated.bar.beads),
                number(integrated.bar.radial),
                number(integrated.bar.angular),
                number(integrated.bar.cut),
                number(integrated.bar.coordinate),
                publish_cell(
                    refused,
                    gaussian.orbit.map(str::to_string).unwrap_or_default(),
                ),
                number(gaussian.ln_kappa),
                number(gaussian.bar),
                count(gaussian.morse_index),
                count(bend.straight_orbit_morse_index),
                number(bend.soft_eigenvalue),
                publish_cell(refused, bend.refusal.clone().unwrap_or_default()),
                number(turn.integrated.ln_kappa),
                number(turn.integrated.bar.total),
                number(turn.integrated.bar.gaussian),
                number(turn.integrated.bar.beads),
                number(turn.integrated.bar.angle),
                number(turn.integrated.bar.coordinate),
                number(turn.integrated.bar.winding),
                publish_cell(
                    refused,
                    turn.gaussian.orbit.map(str::to_string).unwrap_or_default(),
                ),
                number(turn.gaussian.ln_kappa),
                number(turn.gaussian.bar),
                count(turn.saddle_orbit_morse_index),
                count(turn.symmetry_number),
                number(turn.action_range),
                number(turn.exchange),
                publish_cell(refused, turn.refusal.clone().unwrap_or_default()),
            ])
            .map_err(|error| SiError::runtime(format!("serialize CSV row: {error}")))?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("finish CSV: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

fn optional(value: Option<f64>) -> String {
    value
        .map(|number| format!("{number:.17e}"))
        .unwrap_or_default()
}

pub fn write_or_print(
    report: &WorkflowReport,
    format: OutputFormat,
    path: Option<&Path>,
) -> Result<(), SiError> {
    let rendered = render(report, format)?;
    match path {
        Some(path) => fs::write(path, rendered)
            .map_err(|error| SiError::runtime(format!("write {}: {error}", path.display()))),
        None => {
            print!("{rendered}");
            Ok(())
        }
    }
}

fn read_geometry(config: &SystemConfig) -> Result<Option<Geometry>, SiError> {
    let Some(path) = config.geometry.as_ref() else {
        return Ok(None);
    };
    let geometry = match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("con") => {
            if config.masses_amu.is_some() {
                return Err(SiError::value(
                    "CON geometry carries its own masses; omit system.masses_amu",
                ));
            }
            read_con(path)
        }
        Some("xyz") => read_xyz(path, config.masses_amu.as_deref()),
        _ => Err(SiError::value(format!(
            "{}: geometry must have .con or .xyz extension",
            path.display()
        ))),
    }?;
    Ok(Some(geometry))
}

fn finite_after_conversion(value: f64, message: &'static str) -> Result<f64, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SiError::value(message))
    }
}

fn read_con(path: &Path) -> Result<Geometry, SiError> {
    let text = fs::read_to_string(path)
        .map_err(|error| SiError::runtime(format!("read {}: {error}", path.display())))?;
    let frame = ConFrameIterator::new(&text)
        .next()
        .ok_or_else(|| SiError::value(format!("{}: no CON frame", path.display())))?
        .map_err(|error| SiError::value(format!("{}: {error}", path.display())))?;
    if frame.atom_data.is_empty() {
        return Err(SiError::value(
            "CON geometry must contain at least one atom",
        ));
    }
    let mut coordinates_bohr = Vec::with_capacity(frame.atom_data.len() * 3);
    let mut symbols = Vec::with_capacity(frame.atom_data.len());
    let mut masses_au = Vec::with_capacity(frame.atom_data.len() * 3);
    for atom in 0..frame.atom_data.len() {
        symbols.push(frame.atom_data[atom].symbol.to_string());
        for value in frame.positions.as_f64_row(atom) {
            if !value.is_finite() {
                return Err(SiError::value("CON coordinates must be finite"));
            }
            coordinates_bohr.push(finite_after_conversion(
                value * ANGSTROM_TO_BOHR,
                "CON coordinates must be finite after conversion to bohr",
            )?);
        }
        let mass_amu = frame.masses.get_f64(atom);
        if !mass_amu.is_finite() || mass_amu <= 0.0 {
            return Err(SiError::value("CON masses must be positive and finite"));
        }
        let mass = finite_after_conversion(
            mass_amu * AMU,
            "CON masses must be finite after conversion to atomic units",
        )?;
        masses_au.extend_from_slice(&[mass, mass, mass]);
    }
    let [a, b, c] = frame.header.boxl;
    Ok(Geometry {
        symbols,
        coordinates_bohr,
        masses_au,
        cell_angstrom: [a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, c],
    })
}

fn read_xyz(path: &Path, masses: Option<&[f64]>) -> Result<Geometry, SiError> {
    let text = fs::read_to_string(path)
        .map_err(|error| SiError::runtime(format!("read {}: {error}", path.display())))?;
    let mut lines = text.lines();
    let count: usize = lines
        .next()
        .ok_or_else(|| SiError::value("XYZ is empty"))?
        .trim()
        .parse()
        .map_err(|_| SiError::value("XYZ first line is not an atom count"))?;
    if count == 0 {
        return Err(SiError::value(
            "XYZ geometry must contain at least one atom",
        ));
    }
    let _comment = lines.next();
    let masses = masses.ok_or_else(|| SiError::value("XYZ geometry requires system.masses_amu"))?;
    if masses.len() != count {
        return Err(SiError::value(
            "system.masses_amu must contain one value per XYZ atom",
        ));
    }
    if masses.iter().any(|mass| !mass.is_finite() || *mass <= 0.0) {
        return Err(SiError::value(
            "system.masses_amu values must be positive and finite",
        ));
    }
    let mut symbols = Vec::with_capacity(count);
    let mut coordinates_bohr = Vec::with_capacity(3 * count);
    let mut masses_au = Vec::with_capacity(3 * count);
    for (atom, line) in lines.take(count).enumerate() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() < 4 {
            return Err(SiError::value(format!(
                "XYZ atom {} is incomplete",
                atom + 1
            )));
        }
        symbols.push(fields[0].to_string());
        for field in &fields[1..4] {
            let value = field
                .parse::<f64>()
                .map_err(|_| SiError::value("XYZ coordinate is not a number"))?;
            if !value.is_finite() {
                return Err(SiError::value("XYZ coordinates must be finite"));
            }
            coordinates_bohr.push(finite_after_conversion(
                value * ANGSTROM_TO_BOHR,
                "XYZ coordinates must be finite after conversion to bohr",
            )?);
        }
        let mass = finite_after_conversion(
            masses[atom] * AMU,
            "system.masses_amu values must be finite after conversion to atomic units",
        )?;
        masses_au.extend_from_slice(&[mass, mass, mass]);
    }
    if symbols.len() != count {
        return Err(SiError::value("XYZ has fewer atoms than its header"));
    }
    Ok(Geometry {
        symbols,
        coordinates_bohr,
        masses_au,
        cell_angstrom: [0.0; 9],
    })
}

struct EngineSurface {
    engine: EnginePotential,
    atomic_numbers: Vec<i32>,
    cell: [f64; 9],
    calls: u64,
}

impl EngineSurface {
    fn open(engine: &Path, config: &Path, geometry: &Geometry) -> Result<Self, SiError> {
        let bytes = fs::read(config)
            .map_err(|error| SiError::runtime(format!("read {}: {error}", config.display())))?;
        let atomic_numbers: Vec<i32> = geometry
            .symbols
            .iter()
            .map(|symbol| symbol_to_atomic_number(symbol) as i32)
            .collect();
        if atomic_numbers.contains(&0) {
            return Err(SiError::value(
                "rgpot geometry contains an unknown element symbol",
            ));
        }
        let engine = unsafe { EnginePotential::load(engine, &bytes) }
            .map_err(|error| SiError::runtime(format!("rgpot engine: {error}")))?;
        Ok(Self {
            engine,
            atomic_numbers,
            cell: geometry.cell_angstrom,
            calls: 0,
        })
    }

    fn one(&mut self, coordinates: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.calls += 1;
        let positions: Vec<f64> = coordinates
            .iter()
            .map(|value| value / ANGSTROM_TO_BOHR)
            .collect();
        let result = self
            .engine
            .force(&EngineRequest {
                positions: &positions,
                atomic_numbers: &self.atomic_numbers,
                box_matrix: &self.cell,
            })
            .map_err(|error| SiError::runtime(format!("rgpot force: {error}")))?;
        let gradient = result
            .forces
            .into_iter()
            .map(|force| -force * EV_TO_HARTREE / ANGSTROM_TO_BOHR)
            .collect();
        Ok((result.energy * EV_TO_HARTREE, gradient))
    }
}

type EngineHandle = Arc<Mutex<EngineSurface>>;
type EngineEval = Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send + 'static>;
type EngineGate = RgpotGate<EngineEval>;

fn lock_engine(handle: &EngineHandle) -> Result<std::sync::MutexGuard<'_, EngineSurface>, SiError> {
    handle
        .lock()
        .map_err(|_| SiError::runtime("the rgpot engine lock was poisoned"))
}

fn finite_difference_product(
    handle: &EngineHandle,
    x: &[f64],
    v: &[f64],
) -> Result<Vec<f64>, SiError> {
    if x.len() != v.len() {
        return Err(SiError::value("HVP dimensions disagree"));
    }
    let norm = v.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm <= f64::EPSILON {
        return Ok(vec![0.0; x.len()]);
    }
    let displaced = |sign: f64, width: f64| {
        x.iter()
            .zip(v)
            .map(|(point, direction)| point + sign * width * direction / norm)
            .collect::<Vec<_>>()
    };
    let mut engine = lock_engine(handle)?;
    let (_, gp) = engine.one(&displaced(1.0, HVP_STEP_BOHR))?;
    let (_, gm) = engine.one(&displaced(-1.0, HVP_STEP_BOHR))?;
    let (_, wp) = engine.one(&displaced(1.0, 2.0 * HVP_STEP_BOHR))?;
    let (_, wm) = engine.one(&displaced(-1.0, 2.0 * HVP_STEP_BOHR))?;
    Ok(gp
        .iter()
        .zip(gm)
        .zip(wp.iter().zip(wm))
        .map(|((gp, gm), (wp, wm))| {
            let narrow = (gp - gm) * norm / (2.0 * HVP_STEP_BOHR);
            let wide = (wp - wm) * norm / (4.0 * HVP_STEP_BOHR);
            (4.0 * narrow - wide) / 3.0
        })
        .collect())
}

fn engine_gate(
    engine: &Path,
    config: &Path,
    geometry: &Geometry,
) -> Result<(EngineGate, EngineHandle), SiError> {
    let handle = Arc::new(Mutex::new(EngineSurface::open(engine, config, geometry)?));
    let evaluator = Arc::clone(&handle);
    let callback: EngineEval =
        Box::new(move |coordinates| lock_engine(&evaluator)?.one(coordinates));
    let mut gate = RgpotGate::new(callback);
    let curvature = Arc::clone(&handle);
    gate.set_product(move |x, v| finite_difference_product(&curvature, x, v));
    Ok((gate, handle))
}

fn engine_stats(gate: &mut EngineGate, handle: &EngineHandle) -> SurfaceSnapshot {
    SurfaceSnapshot {
        force_calls: lock_engine(handle).ok().map(|engine| engine.calls),
        failure: gate.take_failure().map(|error| error.to_string()),
        gp: None,
    }
}

#[cfg(feature = "gpridge")]
enum WorkflowOracle {
    Cbe(CbePes),
    Rgpot(EngineGate),
}

#[cfg(feature = "gpridge")]
impl WorkflowOracle {
    fn saddle_energy(&mut self, coordinates: &[f64]) -> Result<f64, SiError> {
        match self {
            Self::Cbe(pes) => pes
                .evaluate(coordinates, 1, coordinates.len(), 0)
                .energy
                .first()
                .copied()
                .ok_or_else(|| SiError::runtime("CBE returned no saddle energy")),
            Self::Rgpot(pes) => pes.one(coordinates).map(|point| point.0),
        }
    }

    fn take_failure(&mut self) -> Option<SiError> {
        match self {
            Self::Cbe(_) => None,
            Self::Rgpot(pes) => pes.take_failure(),
        }
    }
}

#[cfg(feature = "gpridge")]
impl Pes for WorkflowOracle {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> crate::PesDeriv {
        match self {
            Self::Cbe(pes) => pes.evaluate(xs, n_geom, n_dof, deriv),
            Self::Rgpot(pes) => pes.evaluate(xs, n_geom, n_dof, deriv),
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        match self {
            Self::Cbe(pes) => pes.product(x, v),
            Self::Rgpot(pes) => pes.product(x, v),
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<crate::DirectionalProduct, SiError> {
        match self {
            Self::Cbe(pes) => pes.directional(x, v),
            Self::Rgpot(pes) => pes.directional(x, v),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        match self {
            Self::Cbe(pes) => pes.has_directional_second_derivative(),
            Self::Rgpot(pes) => pes.has_directional_second_derivative(),
        }
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, crate::TaylorRefusal> {
        match self {
            Self::Cbe(pes) => pes.taylor_jet(x, v, order),
            Self::Rgpot(pes) => pes.taylor_jet(x, v, order),
        }
    }

    fn set_phase(&mut self, phase: crate::Phase) {
        match self {
            Self::Cbe(pes) => pes.set_phase(phase),
            Self::Rgpot(pes) => pes.set_phase(phase),
        }
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        match self {
            Self::Cbe(pes) => pes.certified_bernstein_hessian_bound(orbit),
            Self::Rgpot(pes) => pes.certified_bernstein_hessian_bound(orbit),
        }
    }

    fn certified_real_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        match self {
            Self::Cbe(pes) => pes.certified_real_hessian_bound(orbit),
            Self::Rgpot(pes) => pes.certified_real_hessian_bound(orbit),
        }
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        match self {
            Self::Cbe(pes) => pes.coupled_well_mpfr_v0(),
            Self::Rgpot(pes) => pes.coupled_well_mpfr_v0(),
        }
    }
}

#[cfg(feature = "gpridge")]
fn build_oracle(
    config: &OracleConfig,
    geometry: &Geometry,
) -> Result<(WorkflowOracle, Option<EngineHandle>), SiError> {
    match config {
        OracleConfig::Cbe { library } => {
            let pes = CbePes::open(library)?;
            validate_pes_dimension(geometry, pes.dimension(), "CBE")?;
            Ok((WorkflowOracle::Cbe(pes), None))
        }
        OracleConfig::Rgpot { engine, config } => {
            let (pes, handle) = engine_gate(engine, config, geometry)?;
            Ok((WorkflowOracle::Rgpot(pes), Some(handle)))
        }
    }
}

#[cfg(feature = "gpridge")]
fn gpridge_stats(
    gp: &mut crate::GpCurvaturePes<WorkflowOracle>,
    handle: &Option<EngineHandle>,
) -> SurfaceSnapshot {
    let stats = gp.stats;
    let failure = gp.oracle().take_failure().map(|error| error.to_string());
    SurfaceSnapshot {
        force_calls: handle
            .as_ref()
            .and_then(|engine| lock_engine(engine).ok().map(|state| state.calls)),
        failure,
        gp: Some(GpridgeStats {
            true_energy_calls: stats.true_energy_calls,
            true_gradient_calls: stats.true_gradient_calls,
            true_hessian_calls: stats.true_hessian_calls,
            gp_hessians: stats.gp_hessians,
            gp_predictions: stats.gp_predictions,
            fits: stats.fits,
            observations: stats.observations,
        }),
    }
}

#[cfg(feature = "gpridge")]
fn read_f64_inline(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes = fs::read(path)
        .map_err(|error| SiError::runtime(format!("read {}: {error}", path.display())))?;
    if bytes.is_empty() || bytes.len() % 8 != 0 {
        return Err(SiError::value(format!(
            "{} is not a non-empty f64 file",
            path.display()
        )));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight-byte chunk")))
        .collect())
}

fn blas_provenance() -> String {
    if let Ok(executable) = std::env::current_exe() {
        if let Ok(output) = Command::new("ldd").arg(executable).output() {
            let linked = String::from_utf8_lossy(&output.stdout).to_ascii_lowercase();
            for (needle, name) in [
                ("openblas", "OpenBLAS"),
                ("mkl", "Intel MKL"),
                ("blis", "BLIS"),
            ] {
                if linked.contains(needle) {
                    return name.to_string();
                }
            }
            if linked.contains("libblas") {
                return "system BLAS".to_string();
            }
        }
    }
    for candidate in [
        "/etc/alternatives/libblas.so.3-x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu/libblas.so.3",
    ] {
        if let Ok(target) = fs::canonicalize(candidate) {
            let target = target.to_string_lossy().to_ascii_lowercase();
            if target.contains("openblas") {
                return "OpenBLAS".to_string();
            }
            if target.contains("blas") {
                return "Netlib BLAS".to_string();
            }
        }
    }
    "unknown".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_row_prints_no_counts() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [1000.0]
                [system]
                name = "eckart"
                [pes]
                kind = "eckart"
                opacity = 12.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let report = execute(&config, WorkflowCommand::Rate).expect("report");
        assert_eq!(report.results.len(), 1);
        let row = &report.results[0];
        assert_eq!(row.status, "refused");
        assert!(row.ln_kappa.is_none());
        assert!(row.refusal.is_some());
        let json = render(&report, OutputFormat::Json).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let evaluations = &parsed["results"][0]["evaluations"];
        for key in [
            "forces",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
        ] {
            assert!(
                evaluations[key].is_null(),
                "{key} printed {}",
                evaluations[key]
            );
        }
        let csv = render(&report, OutputFormat::Csv).expect("csv");
        let mut reader = csv::Reader::from_reader(csv.as_bytes());
        let headers = reader.headers().expect("header").clone();
        let record = reader.records().next().expect("row").expect("record");
        for key in [
            "ln_kappa",
            "forces",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
        ] {
            let index = headers.iter().position(|name| name == key).expect(key);
            let cell = record.get(index).unwrap_or("");
            assert!(cell.is_empty(), "{key} printed {cell}");
        }
        let mut kept = report;
        kept.results[0].status = "ok";
        kept.results[0].refusal = None;
        kept.results[0].ln_kappa = Some(1.0);
        kept.results[0].evaluations.forces = 4;
        let kept_json = render(&kept, OutputFormat::Json).expect("ok json");
        let kept_parsed: serde_json::Value = serde_json::from_str(&kept_json).expect("parse ok");
        assert_eq!(kept_parsed["results"][0]["evaluations"]["forces"], 4);
    }

    fn any_cold_rate() -> crate::ColdRate {
        let mut pes = crate::CoupledWell::new(1.0);
        let masses = crate::coupled_masses();
        let x_ts = [0.0, 0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: pes.evaluate(&x_ts, 1, 2, 0).energy[0],
            molecule: false,
            periodic: false,
        };
        crate::cold_ln_kappa(&mut pes, &system, 1.0 / (KB_DEFAULT * 150.0)).expect("cold rate")
    }

    fn bend_rate(orbit: GaussianOrbit) -> BendRate {
        BendRate {
            log_kappa: 5.0,
            bar: crate::BendBar {
                gaussian: 1e-6,
                beads: 1e-3,
                radial: 0.0,
                angular: 0.0,
                cut: 0.0,
                coordinate: 1e-2,
            },
            gaussian: crate::ColdRate {
                log_kappa: 8.0,
                bar: 1e-6,
                k_count: 128,
                forces: 100,
                hvps: 60,
                saddle_hvps: 11,
                orbit_hvps: 30,
                det_hvps: 19,
                ..any_cold_rate()
            },
            gaussian_orbit: orbit,
            straight_index: match orbit {
                GaussianOrbit::Straight => 1,
                GaussianOrbit::Bent => 3,
            },
            soft_eigenvalue: 1e-8,
            beads: [256, 512],
            forces: 1000,
            hvps: 5000,
        }
    }

    fn gaussian_row(ln_kappa: f64) -> RateRecord {
        let mut row = measurement_row("ok", None);
        row.formula = Some(RateFormula::Gaussian);
        row.ln_kappa = Some(ln_kappa);
        row
    }

    fn index_refusal() -> RateRecord {
        let mut row = refused(50.0, SiError::runtime("index 3"), Instant::now());
        row.refusal.as_mut().expect("refusal").kind = "morse-index".to_string();
        row
    }

    #[test]
    fn a_gaussian_row_keeps_its_rate_beside_the_integrated_one() {
        let mut row = gaussian_row(8.0);
        apply_bend(&mut row, Ok(bend_rate(GaussianOrbit::Straight)));
        assert_eq!(row.ln_kappa, Some(8.0));
        assert_eq!(row.formula, Some(RateFormula::Gaussian));
        let bend = row.bend.as_ref().expect("bend");
        assert_eq!(bend.integrated.ln_kappa, Some(5.0));
        assert_eq!(bend.gaussian.orbit, Some("straight"));

        let mut row = gaussian_row(80.0);
        apply_bend(&mut row, Ok(bend_rate(GaussianOrbit::Straight)));
        assert_eq!(row.ln_kappa, Some(80.0));
        assert!(row
            .bend
            .as_ref()
            .is_some_and(|bend| bend.refusal.is_some() && bend.integrated.ln_kappa.is_none()));

        for rate in [
            Ok(bend_rate(GaussianOrbit::Bent)),
            Err(SiError::runtime("no path")),
        ] {
            let mut row = gaussian_row(8.0);
            apply_bend(&mut row, rate);
            assert_eq!(row.ln_kappa, Some(8.0));
            assert!(row.bend.expect("bend").refusal.is_some());
        }
    }

    fn rotation_rate(orbit: RotationOrbit) -> RotationRate {
        let turned = (orbit == RotationOrbit::HalfPeriod).then(|| {
            let masses = crate::coupled_masses();
            let system = ColdSystem {
                masses: &masses,
                x_ts: &[0.0, 0.0],
                e_ts: 0.0,
                molecule: false,
                periodic: false,
            };
            let beta = 1.0 / (KB_DEFAULT * 150.0);
            let mut well = crate::CoupledWell::new(1.0);
            let options = ColdOptions::default();
            Box::new(
                crate::cold_ln_kappa_with_options(&mut well, &system, beta, options)
                    .expect("proton rate"),
            )
        });
        RotationRate {
            log_kappa: 5.0,
            bar: crate::RotationBar {
                gaussian: 0.25,
                beads: 0.5,
                angle: 0.0,
                coordinate: 1.0,
                winding: 0.0,
            },
            gaussian: 8.0,
            gaussian_bar: 0.25,
            gaussian_orbit: orbit,
            saddle_orbit_index: if turned.is_some() { 2 } else { 1 },
            turned,
            symmetry: 3,
            action_range: 0.02,
            exchange: 1e-3,
            angles: 4,
            beads: [32, 64],
            forces: 1000,
            hvps: 5000,
        }
    }

    #[test]
    fn a_rate_integrated_over_a_rotation_stands_beside_the_gaussian_one() {
        let mut row = gaussian_row(8.0);
        apply_rotation(&mut row, Ok(rotation_rate(RotationOrbit::Saddle)));
        assert_eq!(row.ln_kappa, Some(8.0));
        assert_eq!(row.formula, Some(RateFormula::Gaussian));
        let turn = row.internal_rotation.as_ref().expect("rotation");
        assert_eq!(turn.integrated.ln_kappa, Some(5.0));
        assert_eq!(turn.integrated.bar.total, Some(1.75));
        assert_eq!(turn.integrated_over_gaussian, Some((-3.0_f64).exp()));
        assert_eq!(turn.period_degrees, Some(120.0));
        let csv = render(&report_of(row), OutputFormat::Csv).expect("csv");
        let mut reader = csv::Reader::from_reader(csv.as_bytes());
        let headers = reader.headers().expect("header").clone();
        let record = reader.records().next().expect("row").expect("record");
        for (key, value) in [
            ("internal_rotation_ln_kappa", "5.00000000000000000e0"),
            ("internal_rotation_bar", "1.75000000000000000e0"),
            ("internal_rotation_gaussian_orbit", "saddle"),
            (
                "internal_rotation_gaussian_ln_kappa",
                "8.00000000000000000e0",
            ),
            ("internal_rotation_symmetry_number", "3"),
            ("internal_rotation_refusal", ""),
        ] {
            let index = headers.iter().position(|name| name == key).expect(key);
            assert_eq!(record.get(index), Some(value), "{key}");
        }

        let mut row = gaussian_row(8.0);
        apply_rotation(&mut row, Err(SiError::runtime("no path")));
        assert_eq!(row.ln_kappa, Some(8.0));
        let turn = row.internal_rotation.expect("rotation");
        assert!(turn.refusal.is_some() && turn.integrated.ln_kappa.is_none());
    }

    #[test]
    fn an_orbit_unstable_against_the_rotation_returns_the_integrated_rate() {
        let mut row = index_refusal();
        apply_rotation(&mut row, Ok(rotation_rate(RotationOrbit::HalfPeriod)));
        assert_eq!(row.status, "ok");
        assert!(row.refusal.is_none());
        assert_eq!(row.formula, Some(RateFormula::RotationIntegrated));
        assert_eq!(row.ln_kappa, Some(5.0));
        assert_eq!(row.stopping_bar.total, Some(1.75));
        assert!(row.components.action.is_none() && row.evaluations.hvps > 0);
        let turn = row.internal_rotation.as_ref().expect("rotation");
        assert_eq!(turn.gaussian.orbit, Some("half-period"));
        assert_eq!(turn.saddle_orbit_morse_index, Some(2));

        let mut row = index_refusal();
        apply_rotation(&mut row, Err(SiError::runtime("no path")));
        assert_eq!(row.status, "refused");
        let reason = &row.refusal.as_ref().expect("refusal").reason;
        assert!(reason.contains("index 3") && reason.contains("no path"));
    }

    #[test]
    fn a_rotation_is_refused_where_it_cannot_be_integrated() {
        let turn = "[internal_rotation]\naxis = [0, 1]\nrotor = [2]\nframe = [3]\n";
        for (text, reason) in [
            (
                "temperatures = [150.0]\n[system]\nname = \"p\"\n[pes]\nkind = \"proton\"\n",
                "needs a molecule",
            ),
            (
                "temperatures = [150.0]\n[system]\nname = \"c\"\nmolecule = true\n\
                 [pes]\nkind = \"cbe\"\nlibrary = \"libcbe.so\"\n",
                "cannot be combined",
            ),
        ] {
            let config: WorkflowConfig = toml::from_str(&format!("{text}{turn}")).expect("config");
            let error = validate_config(&config, None).expect_err("refused");
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    #[test]
    fn a_row_refused_for_its_index_returns_the_integrated_rate() {
        let mut row = index_refusal();
        assert!(takes_integral(&row));
        apply_bend(&mut row, Ok(bend_rate(GaussianOrbit::Bent)));
        assert_eq!(row.status, "ok");
        assert_eq!(row.formula, Some(RateFormula::BendIntegrated));
        assert_eq!(row.ln_kappa, Some(5.0));
        assert_eq!(row.stopping_bar.total, Some(1e-6 + 1e-3 + 1e-2));
        assert_eq!(row.evaluations.hvps, 60);
        assert_eq!(row.evaluations.determinant_hvps, 19);
        let bend = row.bend.as_ref().expect("bend");
        assert_eq!(bend.evaluations.forces, 900);
        assert_eq!(bend.evaluations.hvps, 4940);

        let csv = render(&report_of(row), OutputFormat::Csv).expect("csv");
        let mut reader = csv::Reader::from_reader(csv.as_bytes());
        let headers = reader.headers().expect("header").clone();
        let record = reader.records().next().expect("row").expect("record");
        for (key, value) in [
            ("formula", "bend-integrated"),
            ("ln_kappa", "5.00000000000000000e0"),
            ("bend_integrated_ln_kappa", "5.00000000000000000e0"),
            ("gaussian_orbit", "one-bent-orbit"),
            ("gaussian_ln_kappa", "8.00000000000000000e0"),
            ("straight_orbit_morse_index", "3"),
        ] {
            let index = headers.iter().position(|name| name == key).expect(key);
            assert_eq!(record.get(index), Some(value), "{key}");
        }

        let mut row = index_refusal();
        apply_bend(&mut row, Err(SiError::runtime("no path")));
        assert_eq!(row.status, "refused");
        assert!(row.ln_kappa.is_none());
        let reason = &row.refusal.as_ref().expect("refusal").reason;
        assert!(reason.contains("index 3") && reason.contains("no path"));
        assert!(!takes_integral(&refused(
            50.0,
            SiError::runtime("other"),
            Instant::now()
        )));
    }

    #[test]
    fn a_refused_row_takes_no_surface_delta() {
        let before = SurfaceSnapshot {
            force_calls: Some(10),
            failure: None,
            gp: Some(gp_stats([1, 2, 3, 4, 5, 6, 7])),
        };
        let after = SurfaceSnapshot {
            force_calls: Some(18),
            failure: None,
            gp: Some(gp_stats([4, 6, 8, 9, 11, 13, 15])),
        };
        let mut refused_row = refused(1000.0, SiError::runtime("surface failed"), Instant::now());
        apply_surface_delta(&mut refused_row, &before, &after);
        assert_eq!(refused_row.status, "refused");
        assert!(refused_row.ln_kappa.is_none());
        assert_eq!(refused_row.evaluations.forces, 0);
        assert_eq!(refused_row.evaluations.hvps, 0);
        assert!(refused_row.evaluations.solver_force_requests.is_none());
        assert!(refused_row.evaluations.gpridge.is_none());
        assert_eq!(
            refused_row
                .refusal
                .as_ref()
                .map(|item| item.reason.as_str()),
            Some("surface failed")
        );

        let mut stuffed = refused_row.clone();
        stuffed.evaluations.forces = 8;
        stuffed.evaluations.solver_force_requests = Some(0);
        stuffed.evaluations.hvps = 3;
        stuffed.evaluations.saddle_hvps = 1;
        stuffed.evaluations.orbit_hvps = 1;
        stuffed.evaluations.determinant_hvps = 1;
        stuffed.evaluations.gpridge = Some(gp_stats([3, 4, 5, 5, 6, 7, 8]));
        assert_printed_counts_absent(&report_of(stuffed));

        let mut ok = RateRecord {
            temperature_k: 150.0,
            status: "ok",
            formula: Some(RateFormula::Gaussian),
            ln_kappa: Some(1.0),
            stopping_bar: StoppingBar::default(),
            evaluations: Evaluations {
                forces: 4,
                hvps: 2,
                ..Evaluations::default()
            },
            components: RateComponents::default(),
            orbit: OrbitSummary::default(),
            bend: None,
            internal_rotation: None,
            refusal: None,
            wall_seconds: 0.0,
        };
        apply_surface_delta(&mut ok, &before, &after);
        assert_eq!(ok.evaluations.forces, 8);
        assert_eq!(ok.evaluations.solver_force_requests, Some(4));
        assert_eq!(ok.evaluations.hvps, 2);
        let stats = ok.evaluations.gpridge.expect("ok surface delta");
        assert_eq!(stats.true_energy_calls, 3);
        assert_eq!(stats.true_gradient_calls, 4);
        assert_eq!(stats.true_hessian_calls, 5);
        assert_eq!(stats.gp_hessians, 5);
        assert_eq!(stats.gp_predictions, 6);
        assert_eq!(stats.fits, 7);
        assert_eq!(stats.observations, 8);
        let json = render(&report_of(ok), OutputFormat::Json).expect("ok json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse ok");
        let evaluations = &parsed["results"][0]["evaluations"];
        assert_eq!(evaluations["forces"], 8);
        assert_eq!(evaluations["solver_force_requests"], 4);
        assert_eq!(evaluations["hvps"], 2);
        assert_eq!(evaluations["gpridge"]["true_energy_calls"], 3);
        assert_eq!(evaluations["gpridge"]["observations"], 8);
    }

    #[test]
    fn a_refused_row_withholds_rates_bars_and_log_terms() {
        assert!(row_is_refused("refused", true));
        assert!(row_is_refused("refused", false));
        assert!(row_is_refused("ok", true));
        assert!(!row_is_refused("ok", false));

        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [1000.0]
                [system]
                name = "eckart"
                [pes]
                kind = "eckart"
                opacity = 12.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let report = execute(&config, WorkflowCommand::Rate).expect("report");
        let row = &report.results[0];
        let refusal = row.refusal.as_ref().expect("typed refusal");
        assert_eq!(refusal.kind, "numerical-refusal");
        assert_eq!(
            refusal.reason,
            "the canonical Eckart instanton exists only below crossover"
        );

        let numerical = Refusal {
            kind: refusal_kind(&SiError::runtime("surface failed")).to_string(),
            reason: "surface failed".to_string(),
        };
        assert_eq!(numerical.kind, "numerical-refusal");
        let invalid = Refusal {
            kind: refusal_kind(&SiError::value("bad geometry")).to_string(),
            reason: "bad geometry".to_string(),
        };
        assert_eq!(invalid.kind, "invalid-input");

        let before = SurfaceSnapshot {
            force_calls: Some(10),
            failure: None,
            gp: Some(gp_stats([1, 2, 3, 4, 5, 6, 7])),
        };
        let after = SurfaceSnapshot {
            force_calls: Some(18),
            failure: None,
            gp: Some(gp_stats([4, 6, 8, 9, 11, 13, 15])),
        };
        for (status, refusal) in [
            ("refused", None),
            ("ok", Some(numerical.clone())),
            ("refused", Some(numerical.clone())),
        ] {
            let mut skipped = measurement_row(status, refusal);
            skipped.evaluations.forces = 4;
            skipped.evaluations.solver_force_requests = None;
            skipped.evaluations.gpridge = None;
            apply_surface_delta(&mut skipped, &before, &after);
            assert_eq!(skipped.evaluations.forces, 4, "{status}");
            assert!(skipped.evaluations.solver_force_requests.is_none());
            assert!(skipped.evaluations.gpridge.is_none());
        }

        let stuffed = measurement_row("refused", Some(numerical));
        assert_measurements_withheld(&report_of(stuffed), "numerical-refusal", "surface failed");
        let status_only = measurement_row("refused", None);
        assert_measurements_withheld(&report_of(status_only), "", "");
        let refusal_only = measurement_row("ok", Some(invalid));
        assert_measurements_withheld(&report_of(refusal_only), "invalid-input", "bad geometry");

        let accepted = measurement_row("ok", None);
        let accepted_report = report_of(accepted);
        let csv = render(&accepted_report, OutputFormat::Csv).expect("ok csv");
        let mut lines = csv.lines();
        assert_eq!(
            lines.next().expect("header"),
            "system,command,strictness,kb_convention,temperature_k,status,ln_kappa,bar_total,bar_determinant,bar_orbit,bar_roundoff,bar_symmetry,forces,solver_force_requests,hvps,saddle_hvps,orbit_hvps,determinant_hvps,action,log_determinant,phase,rotation,stable_modes,cosines,gp_true_energy_calls,gp_true_gradient_calls,gp_true_hessian_calls,gp_hessians,gp_predictions,gp_fits,gp_observations,refusal_kind,refusal_reason,git_sha,blas,formula,bend_integrated_ln_kappa,bend_integrated_bar,bend_bar_gaussian,bend_bar_beads,bend_bar_radial,bend_bar_angular,bend_bar_cut,bend_bar_coordinate,gaussian_orbit,gaussian_ln_kappa,gaussian_bar,gaussian_morse_index,straight_orbit_morse_index,soft_eigenvalue,bend_refusal,internal_rotation_ln_kappa,internal_rotation_bar,internal_rotation_bar_gaussian,internal_rotation_bar_beads,internal_rotation_bar_angle,internal_rotation_bar_coordinate,internal_rotation_bar_winding,internal_rotation_gaussian_orbit,internal_rotation_gaussian_ln_kappa,internal_rotation_gaussian_bar,internal_rotation_saddle_orbit_morse_index,internal_rotation_symmetry_number,internal_rotation_action_range,internal_rotation_exchange,internal_rotation_refusal"
        );
        assert_eq!(
            lines.next().expect("ok row"),
            "toy,rate,production,codata2018,150,ok,1.25000000000000000e0,5.00000000000000000e-1,2.50000000000000000e-1,-1.50000000000000000e0,0.00000000000000000e0,1.25000000000000000e0,8,4,2,1,1,0,-1.50000000000000000e0,5.00000000000000000e-1,2.50000000000000000e-1,1.25000000000000000e0,5.00000000000000000e-1,12,3,4,5,5,6,7,8,,,0,test,gaussian,1.25000000000000000e0,,,,,,,,,,,,,,,,,,,,,,,,,,,,,"
        );
        assert!(lines.next().is_none());
        let json = render(&accepted_report, OutputFormat::Json).expect("ok json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse ok");
        let got = &parsed["results"][0];
        assert_eq!(got["status"], "ok");
        assert_eq!(got["ln_kappa"], 1.25);
        assert_eq!(got["stopping_bar"]["total"], 0.5);
        assert_eq!(got["stopping_bar"]["roundoff"], 0.0);
        assert_eq!(got["components"]["action"], -1.5);
        assert_eq!(got["components"]["log_determinant"], 0.5);
        assert_eq!(got["components"]["stable_modes"], 0.5);
        assert_eq!(got["orbit"]["cosines"], 12);
        assert_eq!(got["orbit"]["morse_index"], 1);
        assert_eq!(got["evaluations"]["forces"], 8);
        assert_eq!(got["evaluations"]["solver_force_requests"], 4);
        assert_eq!(got["evaluations"]["gpridge"]["observations"], 8);
        assert!(got["refusal"].is_null());
    }

    fn measurement_row(status: &'static str, refusal: Option<Refusal>) -> RateRecord {
        RateRecord {
            temperature_k: if status == "ok" && refusal.is_none() {
                150.0
            } else {
                1000.0
            },
            status,
            formula: Some(RateFormula::Gaussian),
            ln_kappa: Some(1.25),
            stopping_bar: StoppingBar {
                total: Some(0.5),
                determinant: Some(0.25),
                orbit: Some(-1.5),
                roundoff: Some(0.0),
                symmetry: Some(1.25),
            },
            evaluations: Evaluations {
                forces: 8,
                solver_force_requests: Some(4),
                hvps: 2,
                saddle_hvps: 1,
                orbit_hvps: 1,
                determinant_hvps: 0,
                gpridge: Some(gp_stats([3, 4, 5, 5, 6, 7, 8])),
            },
            components: RateComponents {
                action: Some(-1.5),
                log_determinant: Some(0.5),
                phase: Some(0.25),
                rotation: Some(1.25),
                stable_modes: Some(0.5),
            },
            orbit: OrbitSummary {
                cosines: Some(12),
                rungs: Some(3),
                rejected_steps: Some(1),
                newton_steps: Some(9),
                residual_norm: Some(0.25),
                morse_index: Some(1),
            },
            bend: Some(BendSummary {
                integrated: BendIntegrated {
                    ln_kappa: Some(1.25),
                    ..BendIntegrated::default()
                },
                ..BendSummary::default()
            }),
            internal_rotation: Some(RotationSummary::default()),
            refusal,
            wall_seconds: 0.0,
        }
    }

    fn assert_measurements_withheld(report: &WorkflowReport, kind: &str, reason: &str) {
        let json = render(report, OutputFormat::Json).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let row = &parsed["results"][0];
        assert!(row["ln_kappa"].is_null(), "ln_kappa {}", row["ln_kappa"]);
        for key in ["total", "determinant", "orbit", "roundoff", "symmetry"] {
            assert!(
                row["stopping_bar"][key].is_null(),
                "bar {key} {}",
                row["stopping_bar"][key]
            );
        }
        for key in [
            "forces",
            "solver_force_requests",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
            "gpridge",
        ] {
            assert!(
                row["evaluations"][key].is_null(),
                "{key} {}",
                row["evaluations"][key]
            );
        }
        for key in [
            "action",
            "log_determinant",
            "phase",
            "rotation",
            "stable_modes",
        ] {
            assert!(
                row["components"][key].is_null(),
                "{key} {}",
                row["components"][key]
            );
        }
        for key in [
            "cosines",
            "rungs",
            "rejected_steps",
            "newton_steps",
            "residual_norm",
            "morse_index",
        ] {
            assert!(row["orbit"][key].is_null(), "{key} {}", row["orbit"][key]);
        }
        if kind.is_empty() {
            assert!(row["refusal"].is_null());
        } else {
            assert_eq!(row["refusal"]["kind"], kind);
            assert_eq!(row["refusal"]["reason"], reason);
        }
        assert_eq!(row["temperature_k"], 1000.0);

        let csv = render(report, OutputFormat::Csv).expect("csv");
        let mut reader = csv::Reader::from_reader(csv.as_bytes());
        let headers = reader.headers().expect("header").clone();
        let record = reader.records().next().expect("row").expect("record");
        for key in [
            "ln_kappa",
            "bar_total",
            "bar_determinant",
            "bar_orbit",
            "bar_roundoff",
            "bar_symmetry",
            "forces",
            "solver_force_requests",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
            "action",
            "log_determinant",
            "phase",
            "rotation",
            "stable_modes",
            "cosines",
            "gp_true_energy_calls",
            "gp_true_gradient_calls",
            "gp_true_hessian_calls",
            "gp_hessians",
            "gp_predictions",
            "gp_fits",
            "gp_observations",
        ] {
            let index = headers.iter().position(|name| name == key).expect(key);
            let cell = record.get(index).unwrap_or("missing");
            assert!(cell.is_empty(), "{key} printed {cell}");
        }
        let kind_index = headers
            .iter()
            .position(|name| name == "refusal_kind")
            .expect("refusal_kind");
        let reason_index = headers
            .iter()
            .position(|name| name == "refusal_reason")
            .expect("refusal_reason");
        assert_eq!(record.get(kind_index).unwrap_or(""), kind);
        assert_eq!(record.get(reason_index).unwrap_or(""), reason);
    }

    fn gp_stats(values: [u64; 7]) -> GpridgeStats {
        GpridgeStats {
            true_energy_calls: values[0],
            true_gradient_calls: values[1],
            true_hessian_calls: values[2],
            gp_hessians: values[3],
            gp_predictions: values[4],
            fits: values[5],
            observations: values[6],
        }
    }

    fn report_of(row: RateRecord) -> WorkflowReport {
        WorkflowReport {
            schema_version: 1,
            command: WorkflowCommand::Rate,
            system: "toy".to_string(),
            strictness: Strictness::Production,
            kb_convention: KbConvention::Codata2018,
            pes: "toy".to_string(),
            geometry: None,
            provenance: Provenance {
                git_sha: "0".to_string(),
                crate_version: "0".to_string(),
                blas: "test".to_string(),
                thread_policy: "serial".to_string(),
            },
            results: vec![row],
        }
    }

    fn assert_printed_counts_absent(report: &WorkflowReport) {
        let json = render(report, OutputFormat::Json).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let evaluations = &parsed["results"][0]["evaluations"];
        for key in [
            "forces",
            "solver_force_requests",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
            "gpridge",
        ] {
            assert!(
                evaluations[key].is_null(),
                "{key} printed {}",
                evaluations[key]
            );
        }
        let csv = render(report, OutputFormat::Csv).expect("csv");
        let mut reader = csv::Reader::from_reader(csv.as_bytes());
        let headers = reader.headers().expect("header").clone();
        let record = reader.records().next().expect("row").expect("record");
        for key in [
            "forces",
            "solver_force_requests",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
            "gp_true_energy_calls",
            "gp_true_gradient_calls",
            "gp_true_hessian_calls",
            "gp_hessians",
            "gp_predictions",
            "gp_fits",
            "gp_observations",
        ] {
            let index = headers.iter().position(|name| name == key).expect(key);
            let cell = record.get(index).unwrap_or("");
            assert!(cell.is_empty(), "{key} printed {cell}");
        }
    }

    #[test]
    fn zero_mode_mismatch_is_reported_as_morse_index() {
        assert_eq!(refusal_kind(&SiError::zero_modes(1, 2)), "morse-index");
        assert_eq!(
            refusal_kind(&SiError::MorseBorder {
                negative: 0,
                border: 1,
            }),
            "morse-index"
        );
    }

    #[test]
    fn strictness_default_matches_cold_options() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [150.0]
                [system]
                name = "toy"
                [pes]
                kind = "proton"
            "#,
        )
        .expect("config");
        assert_eq!(config.strictness, Strictness::Production);
        assert_eq!(config.kb_convention, KbConvention::Codata2018);
        assert!(!ColdOptions::default().certify.strict);
    }

    #[test]
    fn analytic_toys_reject_ignored_geometry_fields() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [150.0]
                [system]
                name = "toy"
                geometry = "ignored.xyz"
                masses_amu = [1.0]
                [pes]
                kind = "proton"
            "#,
        )
        .expect("config");
        let error = execute(&config, WorkflowCommand::Rate)
            .expect_err("ignored fields must be rejected before geometry I/O");
        assert!(error.to_string().contains("must omit"));

        let molecule: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [150.0]
                [system]
                name = "toy"
                molecule = true
                [pes]
                kind = "eckart"
                opacity = 12.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let error = execute(&molecule, WorkflowCommand::Rate)
            .expect_err("analytic molecule flag must be rejected");
        assert!(error.to_string().contains("molecule"));
    }

    #[test]
    fn geometry_inputs_reject_ignored_and_nonfinite_values() {
        let con =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/malonaldehyde_saddle.con");
        let system = SystemConfig {
            name: "CON".to_string(),
            geometry: Some(con),
            molecule: true,
            masses_amu: Some(vec![1.0]),
        };
        let error = read_geometry(&system).expect_err("CON masses must not be ignored");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert!(error.to_string().contains("masses_amu"));

        let path = std::env::temp_dir().join(format!(
            "spectral-instanton-geometry-{}.xyz",
            std::process::id()
        ));
        fs::write(&path, "0\nempty\n").expect("write empty XYZ");
        let error = read_xyz(&path, Some(&[])).expect_err("empty XYZ");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "XYZ geometry must contain at least one atom"
        );

        fs::write(&path, "1\nnonfinite\nH NaN 0 0\n").expect("write nonfinite XYZ");
        let error = read_xyz(&path, Some(&[1.0])).expect_err("nonfinite XYZ");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert_eq!(error.to_string(), "XYZ coordinates must be finite");

        fs::write(&path, "1\nbad mass\nH 0 0 0\n").expect("write bad-mass XYZ");
        for mass in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = read_xyz(&path, Some(&[mass])).expect_err("bad mass");
            assert!(matches!(error, SiError::Value(_)), "{mass}: {error}");
            assert_eq!(
                error.to_string(),
                "system.masses_amu values must be positive and finite"
            );
        }
        fs::remove_file(path).expect("remove temporary XYZ");

        let source = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/malonaldehyde_saddle.con"),
        )
        .expect("read CON fixture");
        let path = std::env::temp_dir().join(format!(
            "spectral-instanton-geometry-{}.con",
            std::process::id()
        ));
        fs::write(&path, source.replace("15.9994", "0.0")).expect("write bad-mass CON");
        let error = read_con(&path).expect_err("bad CON mass");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert_eq!(error.to_string(), "CON masses must be positive and finite");
        fs::remove_file(path).expect("remove temporary CON");
    }

    #[test]
    fn geometry_conversion_overflow_is_a_value_error() {
        let path = std::env::temp_dir().join(format!(
            "spectral-instanton-overflow-{}.xyz",
            std::process::id()
        ));
        fs::write(&path, "1\noverflow coordinate\nH 1e308 0 0\n").expect("write overflowing XYZ");
        let error = read_xyz(&path, Some(&[1.0])).expect_err("overflowing XYZ coordinate");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "XYZ coordinates must be finite after conversion to bohr"
        );

        fs::write(&path, "1\noverflow mass\nH 0 0 0\n").expect("write overflowing XYZ mass");
        let error = read_xyz(&path, Some(&[1e305])).expect_err("overflowing XYZ mass");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "system.masses_amu values must be finite after conversion to atomic units"
        );

        fs::write(&path, "1\nlarge finite\nH 1e307 0 0\n").expect("write large XYZ");
        let geometry = read_xyz(&path, Some(&[1.0])).expect("large finite coordinate");
        assert_eq!(geometry.symbols, ["H"]);
        assert_eq!(
            geometry.coordinates_bohr,
            vec![1e307 * ANGSTROM_TO_BOHR, 0.0, 0.0]
        );
        assert!(geometry
            .coordinates_bohr
            .iter()
            .all(|value| value.is_finite()));
        assert!(geometry.masses_au.iter().all(|value| value.is_finite()));
        fs::remove_file(&path).expect("remove temporary XYZ");

        let source = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/malonaldehyde_saddle.con"),
        )
        .expect("read CON fixture");
        let path = std::env::temp_dir().join(format!(
            "spectral-instanton-overflow-{}.con",
            std::process::id()
        ));
        fs::write(&path, source.replace("0.101817504528185", "1e308"))
            .expect("write overflowing CON");
        let error = read_con(&path).expect_err("overflowing CON coordinate");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "CON coordinates must be finite after conversion to bohr"
        );
        fs::write(&path, source.replace("15.9994", "1e305")).expect("write overflowing CON mass");
        let error = read_con(&path).expect_err("overflowing CON mass");
        assert!(matches!(error, SiError::Value(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "CON masses must be finite after conversion to atomic units"
        );
        fs::remove_file(path).expect("remove temporary CON");
    }

    #[test]
    fn production_reports_the_library_bar_split() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [150.0]
                strictness = "production"
                [system]
                name = "toy"
                [pes]
                kind = "proton"
            "#,
        )
        .expect("config");
        let report = execute(&config, WorkflowCommand::Rate).expect("production proton rate");
        let row = &report.results[0];
        assert_eq!(row.status, "ok");
        let total = row.stopping_bar.total.expect("total bar");
        let determinant = row.stopping_bar.determinant.expect("determinant bar");
        let orbit = row.stopping_bar.orbit.expect("orbit bar");
        let roundoff = row.stopping_bar.roundoff.expect("roundoff bar");
        let symmetry = row.stopping_bar.symmetry.expect("symmetry bar");
        assert_eq!(total, determinant + orbit + roundoff + symmetry);
        assert!(orbit > crate::action_tolerance());
        assert!(roundoff > 0.0);
        assert_eq!(symmetry, 0.0);

        let mut pes = crate::CoupledWell::new(1.0);
        let masses = crate::coupled_masses();
        let x_ts = [0.0, 0.0];
        let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let symmetric = crate::cold_ln_kappa_with_symmetry(
            &mut pes,
            &system,
            1.0 / (KB_DEFAULT * 150.0),
            ColdOptions::default(),
            crate::QuarterSymmetry::Auto,
        )
        .expect("quarter-symmetric cold rate");
        let record = record_from_cold(150.0, symmetric, Instant::now());
        let total = record.stopping_bar.total.expect("total bar");
        let determinant = record.stopping_bar.determinant.expect("determinant bar");
        let orbit = record.stopping_bar.orbit.expect("orbit bar");
        let roundoff = record.stopping_bar.roundoff.expect("roundoff bar");
        let symmetry = record.stopping_bar.symmetry.expect("symmetry bar");
        assert!(symmetry > 0.0);
        assert_eq!(total, determinant + orbit + roundoff + symmetry);
        assert_ne!(total, determinant + orbit + roundoff);
    }

    #[test]
    fn eckart_strictness_reaches_solver_and_reports_bar_split() {
        let source = |strictness| {
            format!(
                r#"
                    schema_version = 1
                    temperatures = [150.0]
                    strictness = "{strictness}"
                    [system]
                    name = "Eckart"
                    [pes]
                    kind = "eckart"
                    opacity = 12.0
                    crossover_temperature = 300.0
                "#
            )
        };
        let production: WorkflowConfig =
            toml::from_str(&source("production")).expect("production config");
        let certified: WorkflowConfig =
            toml::from_str(&source("certified")).expect("certified config");
        let production =
            execute(&production, WorkflowCommand::Rate).expect("production Eckart rate");
        let certified = execute(&certified, WorkflowCommand::Rate).expect("certified Eckart rate");

        for row in [&production.results[0], &certified.results[0]] {
            assert_eq!(row.status, "ok");
            let total = row.stopping_bar.total.expect("total bar");
            let determinant = row.stopping_bar.determinant.expect("determinant bar");
            let orbit = row.stopping_bar.orbit.expect("orbit bar");
            let roundoff = row.stopping_bar.roundoff.expect("roundoff bar");
            let symmetry = row.stopping_bar.symmetry.expect("symmetry bar");
            assert_eq!(total, determinant + orbit + roundoff + symmetry);
            assert!(row.evaluations.saddle_hvps > 0);
            assert!(row.evaluations.orbit_hvps > 0);
            assert!(row.evaluations.determinant_hvps > 0);
            assert_ne!(row.evaluations.determinant_hvps, row.evaluations.hvps);
            assert_eq!(
                row.evaluations.hvps,
                row.evaluations.saddle_hvps
                    + row.evaluations.orbit_hvps
                    + row.evaluations.determinant_hvps
            );
        }
        assert_ne!(
            production.results[0].stopping_bar.orbit,
            certified.results[0].stopping_bar.orbit
        );
    }
}
