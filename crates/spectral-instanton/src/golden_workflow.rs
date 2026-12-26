//! The `golden-rule` command: rates of a two-state model at weak coupling.
//!
//! The rate is of second order in the diabatic coupling, so it holds for weak
//! coupling only. Nothing here says how weak the coupling of a system has to be, and
//! a rate at a strong coupling is wrong without a refusal. Every row has the instanton
//! rate of [`crate::nonadiabatic_lobatto`] next to the exact golden-rule rate of the
//! same model. At a temperature both are also given over the classical rate of Marcus
//! theory, or of nonadiabatic transition-state theory for a molecule. At a fixed energy the rate comes from thermal instantons through
//! [`crate::laplace_inversion`].

pub mod any_coupling;
mod bound_to_free;
mod correlation;
mod diabatic;
mod fixed_energy;
mod input_range;
mod line_integral;
mod line_paths;
mod molecule;

use std::fs;
use std::path::Path;
use std::time::Instant;

use rgsafemath_core::{exp_certified, ln_certified};
use serde::{Deserialize, Serialize};

use crate::crossed_lines::CrossedLines;
use crate::dft::{AMU_TO_AU, AU_TIME_S, BOHR_PER_ANGSTROM};
use crate::error::SiError;
use crate::nonadiabatic_lobatto::{
    lobatto_golden_rule_rate, ElementLengths, LobattoGoldenOptions, LobattoGoldenRate,
};
use crate::spin_boson::{SpinBoson, APPROXIMATE_RETURN};
use crate::units::KB_HARTREE;
use crate::workflow::{
    optional, provenance, refusal_kind, resolve_path, write_text, OutputConfig, OutputFormat,
    Provenance, Refusal,
};

use diabatic::Diabatic;
pub use crate::diabatic_states::StatesConfig;
pub use diabatic::{CrossingSummary, PathRecord, StatesSummary, WellSummary};
pub use fixed_energy::EnergyRecord;
pub use molecule::{ChannelRecord, EngineConfig, MoleculeSummary, SurfacesConfig};
use molecule::Molecule;

/// Hartree per kcal/mol, with the thermochemical calorie and CODATA 2018.
const KCAL_MOL: f64 = 1.0 / 627.509_474_063_1;
/// Hartree per inverse centimetre, CODATA 2018.
const INVERSE_CM: f64 = 4.556_335_252_912e-6;

/// Statement of the range of the method that every report carries.
const VALIDITY: &str = "weak coupling only: the rate is of second order in the coupling";

const DIABATIC_ENERGIES: &str = "diabatic has rates at temperatures only; give temperatures";

fn schema_version() -> u32 {
    1
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldenConfig {
    #[serde(default = "schema_version")]
    pub schema_version: u32,
    pub system: GoldenSystem,
    pub model: ModelConfig,
    /// Temperatures of the rows. Either these or `energies_kcal_mol`.
    #[serde(default)]
    pub temperatures: Option<Vec<f64>>,
    /// Fixed energies of the rows, from the point that the report names.
    #[serde(default)]
    pub energies_kcal_mol: Option<Vec<f64>>,
    #[serde(default)]
    pub output: Option<OutputConfig>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldenSystem {
    pub name: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum ModelConfig {
    /// Two harmonic states in a bath with the Debye spectral density, from `cutoff_cm1`, or
    /// with that of a damped oscillator, from its frequency and its friction.
    SpinBoson {
        modes: usize,
        reorganization_energy_kcal_mol: f64,
        driving_force_kcal_mol: f64,
        #[serde(default)]
        cutoff_cm1: Option<f64>,
        #[serde(default)]
        oscillator_cm1: Option<f64>,
        #[serde(default)]
        friction_cm1: Option<f64>,
        coupling_cm1: f64,
    },
    /// Two straight lines in one coordinate that cross.
    CrossingLines {
        mass_amu: f64,
        reactant_slope_kcal_mol_angstrom: f64,
        product_slope_kcal_mol_angstrom: f64,
        coupling_cm1: f64,
        /// Vibration of the reactant that brings it to the crossing once in a period.
        #[serde(default)]
        attempt_frequency_cm1: Option<f64>,
    },
    /// A molecule that is free to move and turn, with two surfaces in its Cartesian
    /// coordinates.
    Molecule {
        /// Masses in the order of the atoms in the files of the surfaces.
        masses_amu: Vec<f64>,
        coupling_cm1: f64,
        surfaces: SurfacesConfig,
    },
    /// Diabatic states in coordinates of their own, with a coupling that can depend on them.
    Diabatic {
        /// Masses in the order of the coordinates in the file of the states.
        masses_amu: Vec<f64>,
        states: StatesConfig,
    },
}

/// A model in atomic units.
enum Model {
    SpinBoson(SpinBoson),
    CrossedLines(Lines),
    Molecule(Box<Molecule>),
    Diabatic(Box<Diabatic>),
}

struct Lines {
    lines: CrossedLines,
    /// Angular frequency of the vibration of the reactant.
    attempt: Option<f64>,
}

impl Model {
    fn modes(&self) -> usize {
        match self {
            Self::SpinBoson(bath) => bath.modes(),
            Self::CrossedLines(_) => 1,
            Self::Molecule(molecule) => molecule.modes(),
            Self::Diabatic(model) => model.modes(),
        }
    }

    /// What the energies of the configuration count from.
    fn energy_reference(&self) -> &'static str {
        match self {
            Self::SpinBoson(_) | Self::Molecule(_) | Self::Diabatic(_) => {
                "lowest vibrational level of the reactant"
            }
            Self::CrossedLines(_) => "crossing of the two lines",
        }
    }
}

fn refused(error: &SiError) -> Refusal {
    Refusal {
        kind: refusal_kind(error).to_string(),
        reason: error.to_string(),
    }
}

/// Two surfaces with a thermal instanton between them.
trait ThermalPaths {
    /// Options of the path. The numbers of elements are those of the coarsest one.
    fn options(&self, _beta: f64) -> LobattoGoldenOptions {
        LobattoGoldenOptions::default()
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError>;

    /// `ln(k Z)` of a path without its free motions as a rigid body.
    fn log_internal_flux(&self, path: &LobattoGoldenRate, _beta: f64) -> f64 {
        path.log_rate_times_zr
    }
}

impl ThermalPaths for SpinBoson {
    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let mut pair = self.pair(beta, coupling)?;
        lobatto_golden_rule_rate(&mut pair, &self.crossing_seed(beta), options)
    }
}

impl ThermalPaths for Lines {
    fn options(&self, _beta: f64) -> LobattoGoldenOptions {
        LobattoGoldenOptions {
            hop_held: true,
            ..LobattoGoldenOptions::default()
        }
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let mut pair = self.lines.pair(beta, coupling)?;
        lobatto_golden_rule_rate(&mut pair, &self.lines.crossing_seed(beta), options)
    }
}

impl ModelConfig {
    fn kind(&self) -> &'static str {
        match self {
            Self::SpinBoson { .. } => "spin-boson",
            Self::CrossingLines { .. } => "crossing-lines",
            Self::Molecule { .. } => "molecule",
            Self::Diabatic { .. } => "diabatic",
        }
    }

    /// The model and its coupling in atomic units. The file of diabatic states has a coupling
    /// of its own, and the one here is 1.
    fn build(&self) -> Result<(Model, f64), SiError> {
        let (model, coupling_cm1) = match *self {
            Self::Diabatic {
                ref masses_amu,
                ref states,
            } => {
                let model = Diabatic::read(masses_amu, states)?;
                return Ok((Model::Diabatic(Box::new(model)), 1.0));
            }
            Self::Molecule {
                ref masses_amu,
                coupling_cm1,
                ref surfaces,
            } => {
                let molecule = Molecule::read(masses_amu, surfaces)?;
                (Model::Molecule(Box::new(molecule)), coupling_cm1)
            }
            Self::SpinBoson {
                modes,
                reorganization_energy_kcal_mol,
                driving_force_kcal_mol,
                cutoff_cm1,
                oscillator_cm1,
                friction_cm1,
                coupling_cm1,
            } => {
                let reorganization = reorganization_energy_kcal_mol * KCAL_MOL;
                let driving_force = driving_force_kcal_mol * KCAL_MOL;
                let bath = match (cutoff_cm1, oscillator_cm1, friction_cm1) {
                    (Some(cutoff), None, None) => {
                        SpinBoson::debye(modes, reorganization, cutoff * INVERSE_CM, driving_force)
                    }
                    (None, Some(frequency), Some(friction)) => SpinBoson::brownian_oscillator(
                        modes,
                        reorganization,
                        frequency * INVERSE_CM,
                        friction * INVERSE_CM,
                        driving_force,
                    ),
                    _ => Err(SiError::value(
                        "a spin-boson model needs either cutoff_cm1, or oscillator_cm1 with \
                         friction_cm1",
                    )),
                }?;
                (Model::SpinBoson(bath), coupling_cm1)
            }
            Self::CrossingLines {
                mass_amu,
                reactant_slope_kcal_mol_angstrom,
                product_slope_kcal_mol_angstrom,
                coupling_cm1,
                attempt_frequency_cm1,
            } => {
                let slopes = [
                    reactant_slope_kcal_mol_angstrom,
                    product_slope_kcal_mol_angstrom,
                ];
                let slopes = slopes.map(|slope| slope * KCAL_MOL / BOHR_PER_ANGSTROM);
                let lines = CrossedLines::new(mass_amu * AMU_TO_AU, slopes)?;
                let attempt = attempt_frequency_cm1.map(|frequency| frequency * INVERSE_CM);
                if attempt.is_some_and(|frequency| !(frequency.is_finite() && frequency > 0.0)) {
                    return Err(SiError::value(
                        "model.attempt_frequency_cm1 has to be positive",
                    ));
                }
                (Model::CrossedLines(Lines { lines, attempt }), coupling_cm1)
            }
        };
        Ok((model, coupling_cm1 * INVERSE_CM))
    }
}

/// What the rows of a report are for.
enum Rows<'a> {
    Temperatures(&'a [f64]),
    Energies(&'a [f64]),
}

impl GoldenConfig {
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
        config.rows()?;
        let temperatures = config.temperatures.as_deref().unwrap_or_default();
        input_range::require(temperatures, &config.model)?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        match &mut config.model {
            // The files are read once, for the report.
            ModelConfig::Molecule { surfaces, .. } => surfaces.resolve(base),
            ModelConfig::Diabatic { states, .. } => states.resolve(base),
            model => {
                model.build()?;
            }
        }
        if let Some(path) = config
            .output
            .as_mut()
            .and_then(|output| output.path.as_mut())
        {
            if path != Path::new("-") {
                resolve_path(base, path);
            }
        }
        Ok(config)
    }

    fn rows(&self) -> Result<Rows<'_>, SiError> {
        match (&self.temperatures, &self.energies_kcal_mol) {
            (Some(temperatures), None) => {
                let positive = |value: &f64| value.is_finite() && *value > 0.0;
                if temperatures.is_empty() || !temperatures.iter().all(positive) {
                    return Err(SiError::value(
                        "temperatures must contain positive finite kelvin values",
                    ));
                }
                if matches!(self.model, ModelConfig::CrossingLines { .. }) {
                    return Err(SiError::value(
                        "crossing-lines has no bound reactant and so no rate at a temperature; give energies_kcal_mol",
                    ));
                }
                Ok(Rows::Temperatures(temperatures))
            }
            (None, Some(energies)) => {
                if energies.is_empty() || !energies.iter().all(|value| value.is_finite()) {
                    return Err(SiError::value(
                        "energies_kcal_mol must contain finite values",
                    ));
                }
                if matches!(self.model, ModelConfig::Diabatic { .. }) {
                    return Err(SiError::value(DIABATIC_ENERGIES));
                }
                Ok(Rows::Energies(energies))
            }
            _ => Err(SiError::value(
                "the configuration needs either temperatures or energies_kcal_mol",
            )),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct GoldenReport {
    pub schema_version: u32,
    pub command: &'static str,
    pub validity: &'static str,
    pub system: String,
    pub model: &'static str,
    pub modes: usize,
    pub provenance: Provenance,
    /// The point that the energies count from, in a report at fixed energies.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_reference: Option<&'static str>,
    /// What the files of a molecule contain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub molecule: Option<MoleculeSummary>,
    /// What the file of the diabatic states contains.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub states: Option<StatesSummary>,
    pub results: GoldenResults,
}

/// The rows of a report. JSON has them as one list.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum GoldenResults {
    Temperatures(Vec<GoldenRecord>),
    Energies(Vec<EnergyRecord>),
}

impl GoldenReport {
    /// Whether no row has an instanton rate.
    pub fn every_row_refused(&self) -> bool {
        match &self.results {
            GoldenResults::Temperatures(rows) => rows.iter().all(|row| row.refusal.is_some()),
            GoldenResults::Energies(rows) => rows.iter().all(|row| row.refusal.is_some()),
        }
    }
}

/// One temperature. The numbers of the instanton are absent from a refused row; those
/// of the exact and of the classical rate stay.
#[derive(Clone, Debug, Serialize)]
pub struct GoldenRecord {
    pub temperature_k: f64,
    /// `ok`, `approximate` for a rate that depends on where the time integral ends or that
    /// steepest descent does not hold for, or `refused`.
    pub status: &'static str,
    /// Ratio of the thermal integral over the energy to its value by steepest descent, along
    /// straight lines, for a crossing next to a barrier of the reactant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integral_over_leading: Option<f64>,
    /// [`SpinBoson::correlation_return`]. For a molecule it is that of the quadratic surfaces of
    /// its crossing point.
    pub correlation_return: Option<f64>,
    pub ratio_to_classical: Option<f64>,
    pub exact_ratio_to_classical: Option<f64>,
    pub rate_per_s: Option<f64>,
    pub exact_rate_per_s: Option<f64>,
    /// Marcus theory for a bath, and nonadiabatic transition-state theory for a molecule.
    pub classical_rate_per_s: Option<f64>,
    /// `ln k` with `k` in inverse seconds.
    pub ln_rate: Option<f64>,
    /// Estimated error of `ln_rate` as a solution of the instanton equations. The
    /// distance of the instanton from the exact rate is not part of it.
    pub ln_rate_error: Option<f64>,
    /// `S / hbar`.
    pub action: Option<f64>,
    /// Share of `beta hbar` that the path spends on the product.
    pub product_time_fraction: Option<f64>,
    pub newton_steps: Option<usize>,
    pub gradients: Option<usize>,
    pub hessians: Option<usize>,
    /// Why the rate is less certain than its status says, from [`joined`]: that it is far from
    /// the exact rate and by which factor, what the harmonic surfaces of a molecule show,
    /// or that steepest descent does not hold for paths next to a barrier.
    pub warning: Option<String>,
    pub refusal: Option<Refusal>,
    pub exact_refusal: Option<Refusal>,
    /// Why a molecule has no classical rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub classical_refusal: Option<Refusal>,
    /// The crossing points of a molecule.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<Vec<ChannelRecord>>,
    /// The paths through the crossings of diabatic states.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paths: Option<Vec<PathRecord>>,
    pub wall_seconds: f64,
}

/// Error of `ln k` that needs no finer path. The instanton itself is not better than one
/// per cent.
const FINE_ENOUGH: f64 = 5e-3;
/// Error over that of the coarser mesh from which on a finer mesh does not help.
const HELPFUL: f64 = 0.7;
/// Largest number of elements of a path.
const MOST_ELEMENTS: usize = 16;
/// Factor to the exact rate, in either direction, above which a row has a warning.
const FAR_FROM_EXACT: f64 = 1.1;

/// The path on `elements`, and the elements that would resolve it better. A path that is
/// too coarse for an estimate of its error is a refusal, but tells where to refine.
fn path_on(
    model: &(impl ThermalPaths + ?Sized),
    beta: f64,
    coupling: f64,
    elements: &ElementLengths,
    options: LobattoGoldenOptions,
) -> (Result<LobattoGoldenRate, SiError>, ElementLengths) {
    let options = LobattoGoldenOptions {
        element_shares: Some(elements.shares()),
        keep_coarse: true,
        ..options
    };
    let found = model.path(beta, coupling, &options);
    let finer = elements.finer(found.as_ref().ok().map(|rate| &rate.orbit));
    let found = found.and_then(|rate| {
        if rate.error.path.is_finite() {
            Ok(rate)
        } else {
            Err(SiError::runtime(
                "the path is too coarse for an estimate of its error",
            ))
        }
    });
    (found, finer)
}

/// Result on the first mesh with an error below [`FINE_ENOUGH`], or else the one with the
/// smallest error. The first mesh is `coarsest`, and each other one is that which `solve`
/// returns for the mesh before it. The refinement ends at [`MOST_ELEMENTS`], or when it no
/// longer helps because the error is one of rounding. Without any result the refusal is that
/// of the finest mesh, and says how many elements that has.
fn on_a_fine_mesh<T>(
    coarsest: ElementLengths,
    mut solve: impl FnMut(&ElementLengths) -> (Result<T, SiError>, ElementLengths),
    error: impl Fn(&T) -> f64,
) -> Result<T, SiError> {
    let mut elements = coarsest;
    let (mut best, mut finer) = solve(&elements);
    loop {
        let before = best.as_ref().map_or(f64::INFINITY, &error);
        if before <= FINE_ENOUGH {
            return best;
        }
        if finer.count() > MOST_ELEMENTS {
            return best.map_err(|error| match refusal_kind(&error) {
                "numerical-refusal" => SiError::runtime(format!(
                    "no rate on {} elements, and the command uses at most {MOST_ELEMENTS}: {error}",
                    elements.count()
                )),
                _ => error,
            });
        }
        elements = finer;
        let found;
        (found, finer) = solve(&elements);
        let after = found.as_ref().map_or(f64::INFINITY, &error);
        if best.is_err() || after < before {
            best = found;
        }
        if before.is_finite() && after > HELPFUL * before {
            return best;
        }
    }
}

/// The thermal instanton on elements that are fine enough for it. The stiff modes decay
/// within a small part of a long panel at low temperature, and a coarse path does not
/// resolve this.
fn instanton(
    model: &impl ThermalPaths,
    beta: f64,
    coupling: f64,
) -> Result<LobattoGoldenRate, SiError> {
    let options = model.options(beta);
    on_a_fine_mesh(
        ElementLengths::of(&options),
        |elements| path_on(model, beta, coupling, elements, options.clone()),
        |rate| rate.error.total().unwrap_or(f64::INFINITY),
    )
}

/// The warning of a row with all its reasons.
fn joined(reasons: impl IntoIterator<Item = String>) -> Option<String> {
    let reasons: Vec<String> = reasons.into_iter().collect();
    (!reasons.is_empty()).then(|| reasons.join("; "))
}

/// The warning of `rate` when it is more than a factor of [`FAR_FROM_EXACT`] from the exact
/// one. Its argument is the logarithm of the instanton rate over the exact rate.
fn far_from_exact(rate: &str, log_ratio: f64) -> Option<String> {
    (log_ratio.abs() > ln_certified(FAR_FROM_EXACT)).then(|| {
        let ratio = exp_certified(log_ratio);
        format!("{rate} is {ratio:.2} times the exact golden-rule rate of this model")
    })
}

fn row(model: &SpinBoson, temperature: f64, coupling: f64) -> GoldenRecord {
    let started = Instant::now();
    let beta = 1.0 / (KB_HARTREE * temperature);
    let classical = model.log_marcus_rate(beta, coupling);
    let per_second = ln_certified(AU_TIME_S);
    let returned = model.correlation_return(beta).ok();
    let has_rate = model.require_rate(beta);
    let damped = has_rate.is_ok();
    let instanton = has_rate.and_then(|_| instanton(model, beta, coupling));
    let exact = model.exact_rate(beta, coupling);
    let refusal = |error: &SiError| Refusal {
        kind: if damped {
            refusal_kind(error)
        } else {
            "no-rate"
        }
        .to_string(),
        reason: error.to_string(),
    };
    let log_rate = instanton.as_ref().ok().map(|rate| rate.log_rate);
    let exact_log_rate = exact.as_ref().ok().map(|rate| rate.log_rate);
    let ratio = |value: f64| exp_certified(value - classical);
    let rate = |value: f64| exp_certified(value - per_second);
    let solved = instanton.as_ref().ok();
    GoldenRecord {
        temperature_k: temperature,
        status: match solved {
            None => "refused",
            Some(_) if returned.is_some_and(|share| share < APPROXIMATE_RETURN) => "ok",
            Some(_) => "approximate",
        },
        integral_over_leading: None,
        correlation_return: returned,
        ratio_to_classical: log_rate.map(ratio),
        exact_ratio_to_classical: exact_log_rate.map(ratio),
        rate_per_s: log_rate.map(rate),
        exact_rate_per_s: exact_log_rate.map(rate),
        classical_rate_per_s: Some(rate(classical)),
        ln_rate: log_rate.map(|value| value - per_second),
        ln_rate_error: solved.and_then(|rate| rate.error.total()),
        action: solved.map(|rate| rate.orbit.action()),
        product_time_fraction: solved.map(|rate| 1.0 - rate.orbit.tau() / beta),
        newton_steps: solved.map(|rate| rate.orbit.iterations()),
        gradients: solved.map(|rate| rate.calls.gradients),
        hessians: solved.map(|rate| rate.calls.hessians),
        warning: log_rate
            .zip(exact_log_rate)
            .and_then(|(found, exact)| far_from_exact("the instanton rate", found - exact)),
        refusal: instanton.as_ref().err().map(refusal),
        exact_refusal: exact.as_ref().err().map(refusal),
        classical_refusal: None,
        channels: None,
        paths: None,
        wall_seconds: started.elapsed().as_secs_f64(),
    }
}

pub fn execute(config: &GoldenConfig) -> Result<GoldenReport, SiError> {
    let temperatures = config.temperatures.as_deref().unwrap_or_default();
    input_range::require(temperatures, &config.model)?;
    let (model, coupling) = config.model.build()?;
    input_range::require_warm(temperatures, &model)?;
    let (energy_reference, results) = match (config.rows()?, &model) {
        (Rows::Temperatures(temperatures), Model::SpinBoson(bath)) => {
            let rows = temperatures
                .iter()
                .map(|kelvin| row(bath, *kelvin, coupling));
            (None, GoldenResults::Temperatures(rows.collect()))
        }
        (Rows::Temperatures(temperatures), Model::Molecule(molecule)) => {
            let rows = temperatures
                .iter()
                .map(|kelvin| molecule.thermal_row(*kelvin, coupling));
            (None, GoldenResults::Temperatures(rows.collect()))
        }
        (Rows::Temperatures(temperatures), Model::Diabatic(model)) => {
            let rows = temperatures.iter().map(|kelvin| model.thermal_row(*kelvin));
            (None, GoldenResults::Temperatures(rows.collect()))
        }
        (Rows::Temperatures(_), Model::CrossedLines(_)) => {
            return Err(SiError::value(
                "crossing-lines has no rate at a temperature",
            ));
        }
        (Rows::Energies(energies), _) => {
            let row = |energy: &f64| match &model {
                Model::SpinBoson(bath) => Ok(fixed_energy::row(bath, *energy, coupling)),
                Model::CrossedLines(lines) => Ok(fixed_energy::row(lines, *energy, coupling)),
                Model::Molecule(molecule) => Ok(molecule.energy_row(*energy, coupling)),
                Model::Diabatic(_) => Err(SiError::value(DIABATIC_ENERGIES)),
            };
            let rows = energies.iter().map(row).collect::<Result<_, _>>()?;
            let reference = Some(model.energy_reference());
            (reference, GoldenResults::Energies(rows))
        }
    };
    Ok(GoldenReport {
        schema_version: 1,
        command: "golden-rule",
        validity: VALIDITY,
        system: config.system.name.clone(),
        model: config.model.kind(),
        modes: model.modes(),
        provenance: provenance(),
        energy_reference,
        molecule: match &model {
            Model::Molecule(molecule) => Some(molecule.summary()),
            _ => None,
        },
        states: match &model {
            Model::Diabatic(model) => Some(model.summary()),
            _ => None,
        },
        results,
    })
}

/// Columns before those of a row, and the one after them.
const REPORT_COLUMNS: [&str; 4] = ["system", "command", "model", "modes"];
const LAST_COLUMN: &str = "git_sha";

const CSV_COLUMNS: [&str; 19] = [
    "temperature_k",
    "status",
    "correlation_return",
    "ratio_to_classical",
    "exact_ratio_to_classical",
    "rate_per_s",
    "exact_rate_per_s",
    "classical_rate_per_s",
    "ln_rate",
    "ln_rate_error",
    "action",
    "product_time_fraction",
    "newton_steps",
    "gradients",
    "hessians",
    "refusal_kind",
    "refusal_reason",
    "exact_refusal_reason",
    "warning",
];

fn csv_cells(row: &GoldenRecord) -> Vec<String> {
    let count = |value: Option<usize>| value.map(|n| n.to_string()).unwrap_or_default();
    let refusal = row.refusal.as_ref();
    let exact = row.exact_refusal.as_ref();
    let cells: [String; CSV_COLUMNS.len()] = [
        row.temperature_k.to_string(),
        row.status.to_string(),
        optional(row.correlation_return),
        optional(row.ratio_to_classical),
        optional(row.exact_ratio_to_classical),
        optional(row.rate_per_s),
        optional(row.exact_rate_per_s),
        optional(row.classical_rate_per_s),
        optional(row.ln_rate),
        optional(row.ln_rate_error),
        optional(row.action),
        optional(row.product_time_fraction),
        count(row.newton_steps),
        count(row.gradients),
        count(row.hessians),
        refusal.map(|item| item.kind.clone()).unwrap_or_default(),
        refusal.map(|item| item.reason.clone()).unwrap_or_default(),
        exact.map(|item| item.reason.clone()).unwrap_or_default(),
        row.warning.clone().unwrap_or_default(),
    ];
    cells.into()
}

fn render_csv(report: &GoldenReport) -> Result<String, SiError> {
    let failed = |error: csv::Error| SiError::runtime(format!("serialize CSV: {error}"));
    let (columns, rows): (&[&str], Vec<Vec<String>>) = match &report.results {
        GoldenResults::Temperatures(rows) => (&CSV_COLUMNS, rows.iter().map(csv_cells).collect()),
        GoldenResults::Energies(rows) => (
            &fixed_energy::CSV_COLUMNS,
            rows.iter().map(fixed_energy::csv_cells).collect(),
        ),
    };
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer
        .write_record(REPORT_COLUMNS.iter().chain(columns).chain([&LAST_COLUMN]))
        .map_err(failed)?;
    for cells in rows {
        let mut line = vec![
            report.system.clone(),
            report.command.to_string(),
            report.model.to_string(),
            report.modes.to_string(),
        ];
        line.extend(cells);
        line.push(report.provenance.git_sha.clone());
        writer.write_record(&line).map_err(failed)?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("finish CSV: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

/// Write the report to `path`, or to standard output without one.
pub fn write_or_print(
    report: &GoldenReport,
    format: OutputFormat,
    path: Option<&Path>,
) -> Result<(), SiError> {
    let text = match format.without_text()? {
        OutputFormat::Json => serde_json::to_string_pretty(report)
            .map(|text| text + "\n")
            .map_err(|error| SiError::runtime(format!("serialize JSON: {error}")))?,
        OutputFormat::Csv | OutputFormat::Text => render_csv(report)?,
    };
    write_text(&text, path)
}
