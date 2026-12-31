//! The `golden-rule` command: rates of a two-state model at weak coupling.
//!
//! The rate is of second order in the diabatic coupling, so it holds for weak
//! coupling only. Nothing here says how weak the coupling of a system has to be, and
//! a rate at a strong coupling is wrong without a refusal. Every row has the instanton
//! rate of [`crate::nonadiabatic_lobatto`] next to the exact golden-rule rate of the
//! same model. At a temperature both are also given over the classical rate of Marcus
//! theory, or of nonadiabatic transition-state theory for a molecule. At a fixed energy the rate comes from thermal instantons through
//! [`crate::laplace_inversion`]. A crossing point that is known by its frequencies has the
//! rates of its counted states, with the golden rule and with Landau-Zener, next to the
//! instanton.

pub mod any_coupling;
mod bend_integral;
mod bond;
mod bound_to_bound;
mod bound_to_free;
mod bridge;
mod correlation;
mod coupled_levels;
mod crossing_point;
mod diabatic;
mod effective;
mod fitted_surfaces;
mod fixed_energy;
mod flat_seam;
mod fourth_order;
mod harmonic_orders;
mod input_range;
mod known_rate;
mod line_check;
mod line_integral;
mod line_paths;
mod lowest_levels;
mod lowest_pass;
mod miss;
mod molecule;
mod near_line;
mod on_line;
mod outgoing_waves;
mod noise;
mod reach;
mod real_time;
mod shared_wells;
mod three_atoms;
mod turning;
mod unlisted_wells;
mod valence;
mod wide_bend;

use std::fs;
use std::path::Path;
use std::time::Instant;

use rgsafemath_core::{exp_certified, ln_certified};
use serde::{Deserialize, Serialize};

use crate::crossed_lines::CrossedLines;
use crate::dft::{AMU_TO_AU, AU_TIME_S, BOHR_PER_ANGSTROM};
use crate::error::{GoldenRefusal, SiError};
use crate::nonadiabatic_lobatto::{
    lobatto_golden_rule_rate, ElementLengths, LobattoGoldenOptions, LobattoGoldenRate,
};
use crate::spin_boson::{SpinBoson, APPROXIMATE_RETURN};
use crate::units::KB_HARTREE;
use crate::workflow::{
    optional, provenance, refusal_kind, resolve_path, write_text, OutputConfig, OutputFormat,
    Provenance, Refusal,
};

pub use crate::diabatic_states::bridged::BridgedStatesConfig;
pub use crate::diabatic_states::StatesConfig;
pub use bound_to_bound::LevelAverage;
pub use coupled_levels::CoupledLevelsRecord;
pub use outgoing_waves::OutgoingWavesRecord;
pub use bridge::{BridgeConfig, BridgeErrors, BridgeRecord, BridgeSummary, BridgeSurfaceConfig};
use bridge::Bridged;
pub use crossing_point::{CrossingEnergyRecord, CrossingPointSummary, CrossingThermalRecord};
use crossing_point::{CrossingData, Slopes, StatisticalCrossing};
use diabatic::Diabatic;
pub use diabatic::{BranchRecord, CrossingSummary, PathRecord, StatesSummary, WellSummary};
pub use fixed_energy::EnergyRecord;
pub use lowest_levels::{SharpLevel, SmoothPart};
use fixed_energy::FixedEnergy;
use known_rate::KnownRate;
use outgoing_waves::ByWaves;
pub use molecule::{
    ChannelRecord, EngineConfig, LevelMeanRecord, MoleculeSummary, StatesSource,
    StraightLevelsRecord, SurfaceFitRecord, SurfacesConfig,
};
pub use fourth_order::FourthOrders;
pub use near_line::{AlmostStraight, NearLine};
pub use on_line::{MovedOntoLine, OntoLine};
pub use reach::{CouplingChange, Departure, FreeBend, ReachRecord};
use molecule::Molecule;
pub use real_time::TimeIntegralRecord;
pub use three_atoms::{PassRecord, StateSum, StateSumError};

/// Hartree per kcal/mol, with the thermochemical calorie and CODATA 2018.
const KCAL_MOL: f64 = 1.0 / 627.509_474_063_1;
/// Hartree per inverse centimetre, CODATA 2018.
const INVERSE_CM: f64 = 4.556_335_252_912e-6;

/// Statement of the range of the method that every report carries.
const VALIDITY: &str = "weak coupling only: the rate is of second order in the coupling";
const BRIDGE_VALIDITY: &str =
    "weak couplings only: the rate is of second order in each of the two \
    couplings of the bridge";

const DIABATIC_ENERGIES: &str = "diabatic has rates at temperatures only; give temperatures";
const BRIDGE_ENERGIES: &str = "bridge has rates at temperatures only; give temperatures";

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
    /// Temperatures of the rows, or of the averages where there are energies too.
    #[serde(default)]
    pub temperatures: Option<Vec<f64>>,
    /// Fixed energies of the rows, from the point that the report names.
    #[serde(default)]
    pub energies_kcal_mol: Option<Vec<f64>>,
    /// Angular momenta that each energy has a row for.
    #[serde(default)]
    pub angular_momenta: Option<Vec<u32>>,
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
        /// Whether a fixed energy contains the rotation. A rate at a temperature always does.
        #[serde(default)]
        rotation: bool,
        surfaces: SurfacesConfig,
    },
    /// Diabatic states in coordinates of their own, with a coupling that can depend on them.
    Diabatic {
        /// Masses in the order of the coordinates in the file of the states, or of the atoms of
        /// a potlibc surface.
        masses_amu: Vec<f64>,
        states: StatesConfig,
        /// Whether the exact golden-rule rate is looked for when the states from a file have two
        /// or three coupled coordinates. It is without this key.
        #[serde(default)]
        outgoing_waves: Option<bool>,
    },
    /// Two states without a coupling of their own, and a third one that both couple to.
    Bridge(BridgeConfig),
    /// A crossing point with its vibrations, its rotation and two straight lines through it.
    CrossingPoint {
        /// Mass of the coordinate that crosses. The gradients give it when it is missing.
        #[serde(default)]
        reduced_mass_amu: Option<f64>,
        /// `sqrt(|F_0 F_1|)` of the slopes along the coordinate of the crossing. The two
        /// lengths take the place of the gradients.
        #[serde(default)]
        mean_gradient_hartree_bohr: Option<f64>,
        /// `|F_0 - F_1|`.
        #[serde(default)]
        gradient_difference_hartree_bohr: Option<f64>,
        /// Masses in the order of the atoms in the gradients.
        #[serde(default)]
        masses_amu: Option<Vec<f64>>,
        #[serde(default)]
        reactant_gradient_hartree_bohr: Option<Vec<[f64; 3]>>,
        #[serde(default)]
        product_gradient_hartree_bohr: Option<Vec<[f64; 3]>>,
        coupling_cm1: f64,
        /// Energy of the crossing point above the reactant minimum without vibrations.
        crossing_height_kcal_mol: f64,
        reactant_frequencies_cm1: Vec<f64>,
        /// Without the coordinate of the crossing.
        crossing_frequencies_cm1: Vec<f64>,
        #[serde(default)]
        reactant_moments_amu_bohr2: Option<[f64; 3]>,
        #[serde(default)]
        crossing_moments_amu_bohr2: Option<[f64; 3]>,
        #[serde(default = "one")]
        reactant_symmetry_number: u32,
        #[serde(default = "one")]
        crossing_symmetry_number: u32,
        #[serde(default = "one")]
        reactant_optical_isomers: u32,
        #[serde(default = "one")]
        crossing_optical_isomers: u32,
    },
}

fn one() -> u32 {
    1
}

/// A model in atomic units.
enum Model {
    SpinBoson(SpinBoson),
    CrossedLines(Lines),
    Molecule(Box<Molecule>),
    CrossingPoint(Box<StatisticalCrossing>),
    Diabatic(Box<Diabatic>),
    Bridge(Bridged),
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
            Self::CrossingPoint(crossing) => crossing.modes(),
            Self::Diabatic(model) => model.modes(),
            Self::Bridge(model) => model.modes(),
        }
    }

    /// What the energies of the configuration count from.
    fn energy_reference(&self) -> &'static str {
        match self {
            Self::SpinBoson(_)
            | Self::Molecule(_)
            | Self::CrossingPoint(_)
            | Self::Diabatic(_)
            | Self::Bridge(_) => "lowest vibrational level of the reactant",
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

    /// Whether the refusal of the path at `beta` stays on every finer mesh.
    fn is_settled(&self, _beta: f64) -> bool {
        false
    }

    /// What the searches at `beta` met, for the refusal of a path that stays too coarse.
    fn met(&self, _beta: f64) -> Option<&'static str> {
        None
    }

    /// Forgets the last path and, when `keeps`, takes at every later temperature the one next to the
    /// path before. `false` when no search has met another path, and then nothing changes.
    fn keeps_to_one_path(&self, _keeps: bool) -> bool {
        false
    }

    /// The inverse temperature at which the one path was last looked for and is lost.
    fn beyond_the_end(&self) -> Option<f64> {
        None
    }

    /// Whether a search without a stationary point on the first mesh is the last one. A finer
    /// mesh rarely finds it, and takes several times as long.
    fn gives_up(&self) -> bool {
        false
    }

    /// `ln(k Z)` of a path without its free motions as a rigid body.
    fn log_internal_flux(&self, path: &LobattoGoldenRate, _beta: f64) -> f64 {
        path.log_rate_times_zr
    }

    /// Standard deviation of `ln(k Z)` by the noise of the forces along a path. `None` without
    /// noise.
    fn noise(&self, _path: &LobattoGoldenRate) -> Option<f64> {
        None
    }

    /// Logarithm of the integral over the time of the hop, divided by its leading order that a
    /// path has. `None` where it is not known.
    fn log_time_factor(
        &self,
        _path: &LobattoGoldenRate,
        _beta: f64,
        _coupling: f64,
    ) -> Option<f64> {
        None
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

    fn log_time_factor(&self, path: &LobattoGoldenRate, beta: f64, coupling: f64) -> Option<f64> {
        let exact = FixedEnergy::exact_thermal_flux(self, beta, coupling)?;
        Some(exact - self.log_internal_flux(path, beta))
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

    /// The path of two lines has the whole integral.
    fn log_time_factor(&self, _: &LobattoGoldenRate, _: f64, _: f64) -> Option<f64> {
        Some(0.0)
    }
}

impl ModelConfig {
    fn kind(&self) -> &'static str {
        match self {
            Self::SpinBoson { .. } => "spin-boson",
            Self::CrossingLines { .. } => "crossing-lines",
            Self::Molecule { .. } => "molecule",
            Self::CrossingPoint { .. } => "crossing-point",
            Self::Diabatic { .. } => "diabatic",
            Self::Bridge(_) => "bridge",
        }
    }

    /// Whether two or three coupled coordinates from a file have their rate from the outgoing waves.
    fn has_waves(&self) -> bool {
        let is_off = matches!(
            self,
            Self::Diabatic {
                outgoing_waves: Some(false),
                ..
            }
        );
        !is_off
    }

    /// The model and its coupling in atomic units. The file of diabatic states has a coupling
    /// of its own, as has a bridge, and the one here is 1. That of a potlibc surface is the one at
    /// the crossing point.
    fn build(&self) -> Result<(Model, f64), SiError> {
        let (model, coupling_cm1) = match *self {
            Self::Bridge(ref bridge) => return Ok((Model::Bridge(bridge.build()?), 1.0)),
            Self::Diabatic {
                ref masses_amu,
                states: StatesConfig::Potlibc(ref states),
                outgoing_waves,
            } => {
                if outgoing_waves.is_some() {
                    return Err(SiError::value(
                        "outgoing_waves is for states from a file, not for a potlibc surface",
                    ));
                }
                let (molecule, coupling) = Molecule::of_states(masses_amu, states)?;
                return Ok((Model::Molecule(Box::new(molecule)), coupling));
            }
            Self::Diabatic {
                ref masses_amu,
                ref states,
                ..
            } => {
                let model = Diabatic::read(masses_amu, states)?;
                return Ok((Model::Diabatic(Box::new(model)), 1.0));
            }
            Self::Molecule {
                ref masses_amu,
                coupling_cm1,
                rotation,
                ref surfaces,
            } => {
                let molecule = Molecule::read(masses_amu, surfaces)?.rotating(rotation);
                (Model::Molecule(Box::new(molecule)), coupling_cm1)
            }
            Self::CrossingPoint {
                reduced_mass_amu,
                mean_gradient_hartree_bohr,
                gradient_difference_hartree_bohr,
                ref masses_amu,
                ref reactant_gradient_hartree_bohr,
                ref product_gradient_hartree_bohr,
                coupling_cm1,
                crossing_height_kcal_mol,
                ref reactant_frequencies_cm1,
                ref crossing_frequencies_cm1,
                reactant_moments_amu_bohr2,
                crossing_moments_amu_bohr2,
                reactant_symmetry_number,
                crossing_symmetry_number,
                reactant_optical_isomers,
                crossing_optical_isomers,
            } => {
                let lengths = (mean_gradient_hartree_bohr, gradient_difference_hartree_bohr);
                let gradients = (
                    masses_amu,
                    reactant_gradient_hartree_bohr,
                    product_gradient_hartree_bohr,
                );
                let slopes = match (lengths, gradients) {
                    ((Some(mean), Some(difference)), (None, None, None)) => {
                        Slopes::Lengths { mean, difference }
                    }
                    ((None, None), (Some(masses_amu), Some(reactant), Some(product))) => {
                        Slopes::Gradients {
                            masses_amu,
                            states: [reactant, product],
                        }
                    }
                    _ => {
                        return Err(SiError::value(
                            "the slopes of a crossing point are either masses_amu, \
                             reactant_gradient_hartree_bohr and product_gradient_hartree_bohr, or \
                             mean_gradient_hartree_bohr and gradient_difference_hartree_bohr",
                        ));
                    }
                };
                let crossing = StatisticalCrossing::new(&CrossingData {
                    reduced_mass_amu,
                    slopes,
                    height_kcal_mol: crossing_height_kcal_mol,
                    frequencies: [reactant_frequencies_cm1, crossing_frequencies_cm1],
                    moments: [reactant_moments_amu_bohr2, crossing_moments_amu_bohr2],
                    symmetry: [reactant_symmetry_number, crossing_symmetry_number],
                    isomers: [reactant_optical_isomers, crossing_optical_isomers],
                })?;
                (Model::CrossingPoint(Box::new(crossing)), coupling_cm1)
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

/// What the rows of a report are for. At least one of the two is there.
struct Scales<'a> {
    temperatures: Option<&'a [f64]>,
    energies: Option<&'a [f64]>,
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
        config.scales()?;
        let temperatures = config.temperatures.as_deref().unwrap_or_default();
        input_range::require(temperatures, &config.model)?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        match &mut config.model {
            // The files are read once, for the report.
            ModelConfig::Molecule { surfaces, .. } => surfaces.resolve(base),
            ModelConfig::Diabatic { states, .. } => states.resolve(base),
            ModelConfig::Bridge(bridge) => bridge.resolve(base),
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

    fn scales(&self) -> Result<Scales<'_>, SiError> {
        let scales = Scales {
            temperatures: self.temperatures.as_deref(),
            energies: self.energies_kcal_mol.as_deref(),
        };
        if let Some(temperatures) = scales.temperatures {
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
        }
        if let Some(energies) = scales.energies {
            if energies.is_empty() || !energies.iter().all(|value| value.is_finite()) {
                return Err(SiError::value(
                    "energies_kcal_mol must contain finite values",
                ));
            }
            if matches!(self.model, ModelConfig::Diabatic { .. }) {
                return Err(SiError::value(DIABATIC_ENERGIES));
            }
            if matches!(self.model, ModelConfig::Bridge(_)) {
                return Err(SiError::value(BRIDGE_ENERGIES));
            }
        }
        if scales.temperatures.is_none() && scales.energies.is_none() {
            return Err(SiError::value(
                "the configuration needs temperatures, energies_kcal_mol or both",
            ));
        }
        if let Some(momenta) = &self.angular_momenta {
            let rotates = match &self.model {
                ModelConfig::Molecule { .. } => true,
                ModelConfig::CrossingPoint {
                    reactant_moments_amu_bohr2,
                    ..
                } => reactant_moments_amu_bohr2.is_some(),
                _ => false,
            };
            if momenta.is_empty() || scales.energies.is_none() || !rotates {
                return Err(SiError::value(
                    "angular_momenta needs at least one value, energies_kcal_mol, and a molecule or a \
                     crossing-point with moments of inertia",
                ));
            }
        }
        Ok(scales)
    }

    /// The configured energies, each with every configured angular momentum.
    fn at_energies<'a>(
        &'a self,
        energies: &'a [f64],
    ) -> impl Iterator<Item = (f64, Option<u32>)> + 'a {
        let momenta: Vec<Option<u32>> = match &self.angular_momenta {
            Some(momenta) => momenta.iter().copied().map(Some).collect(),
            None => vec![None],
        };
        energies
            .iter()
            .flat_map(move |energy| momenta.clone().into_iter().map(move |j| (*energy, j)))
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
    /// What the data of a crossing point amount to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crossing_point: Option<CrossingPointSummary>,
    /// What the file of the diabatic states contains.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub states: Option<StatesSummary>,
    /// The three states of a bridge.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bridge: Option<BridgeSummary>,
    pub results: GoldenResults,
    /// Thermal rates next to rows at fixed energies.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub averages: Option<GoldenResults>,
}

/// The rows of a report. JSON has them as one list.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum GoldenResults {
    Temperatures(Vec<GoldenRecord>),
    Energies(Vec<EnergyRecord>),
    CrossingTemperatures(Vec<CrossingThermalRecord>),
    CrossingEnergies(Vec<CrossingEnergyRecord>),
    BridgeTemperatures(Vec<BridgeRecord>),
}

impl GoldenResults {
    fn every_row_refused(&self) -> bool {
        match self {
            Self::Temperatures(rows) => rows.iter().all(|row| row.refusal.is_some()),
            Self::Energies(rows) => rows.iter().all(|row| row.refusal.is_some()),
            Self::CrossingTemperatures(rows) => rows.iter().all(|row| row.refusal.is_some()),
            Self::CrossingEnergies(rows) => rows.iter().all(|row| row.refusal.is_some()),
            Self::BridgeTemperatures(rows) => rows.iter().all(|row| row.refusal.is_some()),
        }
    }
}

impl GoldenReport {
    /// Whether no row has a rate. Except for a crossing point, that is the instanton rate.
    pub fn every_row_refused(&self) -> bool {
        let averages = self.averages.as_ref();
        self.results.every_row_refused() && averages.is_none_or(GoldenResults::every_row_refused)
    }
}

/// One temperature. The numbers of the instanton are absent from a refused row; those
/// of the exact and of the classical rate stay.
#[derive(Clone, Debug, Serialize)]
pub struct GoldenRecord {
    pub temperature_k: f64,
    /// `ok`, `approximate` for a rate that depends on where the time integral ends, that
    /// steepest descent does not hold for, whose error is above a factor of 2 or unknown for the
    /// noise of an engine, or that [`ReachRecord`] has remarks on, or `refused`.
    pub status: &'static str,
    /// Ratio of the thermal integral over the energy to its value by steepest descent, along
    /// straight lines, for a crossing next to a barrier of the reactant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integral_over_leading: Option<f64>,
    /// [`SpinBoson::correlation_return`]. For a molecule it is that of the quadratic surfaces of
    /// its crossing point.
    pub correlation_return: Option<f64>,
    /// Instanton over exact rate on the harmonic surfaces at the crossing point of a molecule,
    /// without the return of its correlation function. `None` where that rate says nothing, and
    /// for a model without a crossing point.
    pub harmonic_ratio_to_exact: Option<f64>,
    pub ratio_to_classical: Option<f64>,
    pub exact_ratio_to_classical: Option<f64>,
    pub rate_per_s: Option<f64>,
    pub exact_rate_per_s: Option<f64>,
    /// Marcus theory for a bath, and nonadiabatic transition-state theory for a molecule.
    pub classical_rate_per_s: Option<f64>,
    /// `ln k` with `k` in inverse seconds.
    pub ln_rate: Option<f64>,
    /// Estimated error of `ln_rate`: that of the instanton equations and, for a bath and for states
    /// from a file, the distance to `exact_rate_per_s` or the logarithm of
    /// `harmonic_ratio_to_exact`. Where a row has neither, `warning` says that the distance is not
    /// known. With an integral over a bend it has the error of the sum over its steps. With an
    /// integral over real time and with several wells it is an estimate of the distance to the
    /// exact rate, and at least that distance where it is known. With a sum over quantum states it is
    /// the error of that sum, and nothing is left out but what [`StateSumRecord`] names.
    /// `None` when a molecule comes back to the crossing point, because the rate has the first
    /// pass only. An integral over real time keeps the error of the first pass then.
    pub ln_rate_error: Option<f64>,
    /// Lowest and highest `ln k` by the error, where the line from the minimum to the hop adds to
    /// one side only. `ln_rate_error` is the distance to the farther one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_rate_range: Option<[f64; 2]>,
    /// Whether `ln_rate_error` is at most a factor of 2 and no molecule comes back, for a row with an
    /// integral over real time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_met: Option<bool>,
    /// Part of `ln_rate_error` that the noise of the forces of an engine sets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub noise_bar: Option<f64>,
    /// `S / hbar`.
    pub action: Option<f64>,
    /// Share of `beta hbar` that the path spends on the product.
    pub product_time_fraction: Option<f64>,
    pub newton_steps: Option<usize>,
    pub gradients: Option<usize>,
    pub hessians: Option<usize>,
    /// Every call of the engines of a molecule in this row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_calls: Option<u64>,
    /// Why the rate is less certain than its status says, from [`joined`]: that it is far from
    /// the exact rate and by which factor, what the harmonic surfaces of a molecule show,
    /// that steepest descent does not hold for paths next to a barrier, or that a molecule is
    /// almost linear.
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
    /// The integral over real time that has the place of the paths through inverted crossings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_integral: Option<TimeIntegralRecord>,
    /// The instanton of two atoms, whose rate is the mean over the levels of their bond.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level_mean: Option<LevelMeanRecord>,
    /// The instanton beside the rate of a straight molecule of three atoms from its levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub straight_levels: Option<StraightLevelsRecord>,
    /// What the rate leaves out, for the states of a potlibc surface.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reach: Option<ReachRecord>,
    /// For three atoms with the states of a potlibc surface, the sum over their quantum states.
    /// Where it has a rate, that is the rate of the row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_sum: Option<StateSumRecord>,
    /// Where the rate of the row comes from, when it is better than the instanton.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_rate: Option<KnownRateRecord>,
    /// For states in one coordinate whose product is bound, the instanton rate over the average
    /// over its levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level_average: Option<LevelAverage>,
    /// For states in two or three coupled coordinates, the rate from the levels of both. Where it
    /// has no refusal, that is the rate of the row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coupled_levels: Option<CoupledLevelsRecord>,
    /// For states in two or three coupled coordinates with a product that is open, how the exact rate from
    /// the outgoing waves was found, or why there is none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outgoing_waves: Option<OutgoingWavesRecord>,
    pub wall_seconds: f64,
}

/// The refusal of a rate that no number can hold.
fn no_number() -> Refusal {
    Refusal {
        kind: "no-number".to_string(),
        reason: "the rate is infinite or not a number".to_string(),
    }
}

impl GoldenRecord {
    /// Refuses a row whose rate is infinite or not a number, which a report has no value for.
    fn with_a_number(self) -> Self {
        match self.rate_per_s.is_none_or(f64::is_finite) {
            true => self,
            false => self.without_rate(no_number()),
        }
    }

    fn without_rate(self, refusal: Refusal) -> Self {
        Self {
            status: "refused",
            refusal: Some(refusal),
            ratio_to_classical: None,
            rate_per_s: None,
            ln_rate: None,
            ln_rate_error: None,
            target_met: self.target_met.map(|_| false),
            action: None,
            product_time_fraction: None,
            newton_steps: None,
            gradients: None,
            hessians: None,
            warning: None,
            ..self
        }
    }
}

/// A rate that takes the place of the instanton, because it is known for the states of a file.
#[derive(Clone, Debug, Serialize)]
pub struct KnownRateRecord {
    /// `one-coordinate` for the exact rate in the only coordinate that differs between the states,
    /// `outgoing-waves` for the exact rate of two or three coupled coordinates into an open product,
    /// `quadratic-states` for the integral of the correlation function over its first pass, and
    /// `levels` for the average over the levels of a bound product.
    pub source: &'static str,
    /// The path and the other numbers of the row belong to it. It is refused in a row that has only
    /// the exact rate.
    pub instanton: InstantonRecord,
}

/// The sum over quantum states in a row, or why it has none.
#[derive(Clone, Debug, Serialize)]
pub struct StateSumRecord {
    #[serde(flatten)]
    pub sum: Option<StateSum>,
    /// The row then has the rate of the instanton.
    pub refusal: Option<Refusal>,
    /// The instanton that the sum takes the place of. The path, `reach` and the other numbers of
    /// the row are its own.
    pub instanton: Option<InstantonRecord>,
}

/// What a row has without the rate that takes its place.
#[derive(Clone, Debug, Serialize)]
pub struct InstantonRecord {
    pub status: &'static str,
    pub rate_per_s: Option<f64>,
    pub ln_rate: Option<f64>,
    pub ln_rate_error: Option<f64>,
    pub warning: Option<String>,
    pub refusal: Option<Refusal>,
}

/// [`GoldenRecord::target_met`] of a row that has the field and prints `error`.
fn in_target(field: Option<bool>, error: Option<f64>) -> Option<bool> {
    field.map(|_| error.is_some_and(|error| error <= std::f64::consts::LN_2))
}

impl GoldenRecord {
    fn instanton(&self) -> InstantonRecord {
        InstantonRecord {
            status: self.status,
            rate_per_s: self.rate_per_s,
            ln_rate: self.ln_rate,
            ln_rate_error: self.ln_rate_error,
            warning: self.warning.clone(),
            refusal: self.refusal.clone(),
        }
    }

    /// Puts a rate that is known in the place of the instanton. `closed` says why neither of
    /// them is the rate into a product that a barrier closes, and `further` is about both too.
    fn with_known_rate(
        self,
        known: KnownRate,
        closed: Option<String>,
        further: Option<String>,
    ) -> Self {
        let rate = exp_certified(known.ln_rate);
        let ln_rate_error = closed.is_none().then_some(known.error);
        Self {
            status: match closed {
                None => "ok",
                Some(_) => "approximate",
            },
            refusal: None,
            rate_per_s: Some(rate),
            ln_rate: Some(known.ln_rate),
            ln_rate_error,
            target_met: in_target(self.target_met, ln_rate_error),
            ratio_to_classical: self.classical_rate_per_s.map(|classical| rate / classical),
            warning: joined(closed.into_iter().chain(further)),
            known_rate: Some(KnownRateRecord {
                source: known.source,
                instanton: self.instanton(),
            }),
            ..self
        }
        .with_a_number()
    }

    /// Puts the sum over quantum states in the place of the instanton. A sum without a rate
    /// leaves the row as it is. A rate with the warning of a wide bend of the reactant has no
    /// error. One of `light` atoms over the harmonic partition function of the reactant is not sure
    /// and keeps its error.
    fn with_state_sum(
        self,
        sum: Option<Result<(StateSum, Option<String>), SiError>>,
        light: Option<String>,
        started: Instant,
    ) -> Self {
        let wall_seconds = started.elapsed().as_secs_f64();
        let (sum, bend) = match sum {
            None => return self,
            Some(Ok(sum)) => sum,
            Some(Err(error)) => {
                let refusal = Refusal {
                    kind: refusal_kind(&error).to_string(),
                    reason: error.to_string(),
                };
                return Self {
                    state_sum: Some(StateSumRecord {
                        sum: None,
                        refusal: Some(refusal),
                        instanton: None,
                    }),
                    wall_seconds,
                    ..self
                };
            }
        };
        let rate = exp_certified(sum.ln_rate);
        let harmonic = self.reach.as_ref().filter(|_| !sum.reactant_levels);
        let warning = joined(
            (sum.warning().into_iter())
                .chain(bend.clone())
                .chain(light.filter(|_| !sum.reactant_levels))
                .chain(harmonic.and_then(harmonic_reactant)),
        );
        let ln_rate_error = sum.ln_rate_error.filter(|_| bend.is_none());
        Self {
            status: if warning.is_none() {
                "ok"
            } else {
                "approximate"
            },
            rate_per_s: Some(rate),
            ln_rate: Some(sum.ln_rate),
            ln_rate_error,
            target_met: in_target(self.target_met, ln_rate_error),
            ratio_to_classical: self.classical_rate_per_s.map(|classical| rate / classical),
            warning,
            refusal: None,
            state_sum: Some(StateSumRecord {
                sum: Some(sum),
                refusal: None,
                instanton: Some(self.instanton()),
            }),
            wall_seconds,
            ..self
        }
    }
}

/// Largest departure of a vibration of the reactant from the harmonic one over `k_B T`, at its
/// thermal width, for a harmonic partition function.
const HARMONIC: f64 = 0.25;

/// Why the partition function of the reactant is not the harmonic one that a sum over quantum
/// states is divided by.
fn harmonic_reactant(reach: &ReachRecord) -> Option<String> {
    let found = reach.reactant_of_sum.as_ref()?;
    let harmonic = found
        .excess_over_kt
        .is_some_and(|excess| excess.abs() <= HARMONIC);
    (!harmonic).then(|| {
        format!(
            "the rate is over the harmonic partition function of the reactant, and its vibration \
             of {:.0} cm^-1 is not harmonic",
            found.wavenumber_cm1
        )
    })
}

/// Error of `ln k` that needs no finer path. The instanton itself is not better than one
/// per cent.
const FINE_ENOUGH: f64 = 5e-3;
/// Error over that of the coarser mesh from which on a finer mesh does not help.
const HELPFUL: f64 = 0.7;
/// Largest number of elements of a path.
const MOST_ELEMENTS: usize = 16;
/// Smallest part of the thermal time on either surface at the start of a normal path.
const START_SHARE: f64 = 0.1;
/// Largest time on the reactant at the start of an inverted path, in thermal times.
const INVERTED_SHARE: f64 = 2.0;
/// Meshes without a result, one after the other, that end the refinement of a known result.
const MOST_FAILURES: usize = 2;
/// Newton steps for the mesh after such a one. A path mostly needs about ten, and a mesh without
/// one takes all that it may have.
const FEW_STEPS: usize = 20;
/// Factor to the exact rate, in either direction, above which a row has a warning.
const FAR_FROM_EXACT: f64 = 1.1;
/// Factor to the exact rate, in either direction, above which a rate is not `ok`.
const WRONG: f64 = 1.5;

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
            let coarse = "the path is too coarse for an estimate of its error";
            Err(SiError::runtime(match model.met(beta) {
                Some(met) => format!("{coarse}, and {met}"),
                None => coarse.to_string(),
            }))
        }
    });
    (found, finer)
}

/// Result on the first mesh with an error of at most `enough`, or else the one with the
/// smallest error. The first mesh is `coarsest`, and each other one is that which `solve`
/// returns for the mesh before it, with at most the given number of Newton steps. The refinement
/// ends at [`MOST_ELEMENTS`], or when it no longer helps because the error is one of rounding. A
/// mesh without a result does not end it, but [`MOST_FAILURES`] of them do once there is a result.
/// Without any result the refusal is that of the finest mesh, and says how many elements that
/// has. In place of the next mesh `solve` returns why there is none, after the number of elements.
pub(super) fn on_a_fine_mesh<T>(
    coarsest: ElementLengths,
    enough: f64,
    mut solve: impl FnMut(
        &ElementLengths,
        usize,
    ) -> (Result<T, SiError>, Result<ElementLengths, &'static str>),
    error: impl Fn(&T) -> f64,
) -> Result<T, SiError> {
    let mut elements = coarsest;
    let (mut best, mut finer) = solve(&elements, usize::MAX);
    let mut failures = 0;
    loop {
        let before = best.as_ref().map_or(f64::INFINITY, &error);
        if before <= enough {
            return best;
        }
        let ends = match &finer {
            Err(why) => Some(why.to_string()),
            Ok(finer) => (finer.count() > MOST_ELEMENTS)
                .then(|| format!("the command uses at most {MOST_ELEMENTS}")),
        };
        if let Some(why) = ends {
            return best.map_err(|error| match refusal_kind(&error) {
                "numerical-refusal" => SiError::runtime(format!(
                    "no rate on {} elements, and {why}: {error}",
                    elements.count()
                )),
                _ => error,
            });
        }
        elements = finer.unwrap_or(elements);
        let found;
        let failed = before.is_finite() && failures > 0;
        (found, finer) = solve(&elements, if failed { FEW_STEPS } else { usize::MAX });
        let after = found.as_ref().ok().map(&error);
        failures = if after.is_some() { 0 } else { failures + 1 };
        if best.is_err() || after.is_some_and(|after| after < before) {
            best = found;
        }
        let helps = after.map_or(failures < MOST_FAILURES, |after| after <= HELPFUL * before);
        if before.is_finite() && !helps {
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
    let mut may_be_found = false;
    on_a_fine_mesh(
        ElementLengths::of(&options),
        FINE_ENOUGH,
        |elements, steps| {
            let options = LobattoGoldenOptions {
                max_iterations: options.max_iterations.min(steps),
                ..options.clone()
            };
            let (found, finer) = path_on(model, beta, coupling, elements, options);
            let unfound = matches!(
                found,
                Err(SiError::Golden(
                    GoldenRefusal::StationaryTau { .. } | GoldenRefusal::HoppingPoint { .. }
                ))
            );
            // A path that is too coarse for its error is an error too, but finer elements help it.
            may_be_found |= !unfound;
            let finer = if found.is_err() && model.is_settled(beta) {
                Err("more of them give the same path")
            } else if model.gives_up() && !may_be_found {
                Err("this search is not repeated on more of them")
            } else {
                Ok(finer)
            };
            (found, finer)
        },
        |rate| rate.error.of_elements().unwrap_or(f64::INFINITY),
    )
}

/// Share of the thermal time on the reactant at the start, from two lines with the slopes of
/// the reactant and the product along the normal of the seam. Slopes of one sign belong to the
/// inverted regime, and the share is then outside of 0 to 1.
fn start_share([reactant, product]: [f64; 2]) -> f64 {
    let share = product / (product - reactant);
    if share.is_nan() {
        0.5
    } else if is_normal(share) {
        share.clamp(START_SHARE, 1.0 - START_SHARE)
    } else {
        share.clamp(1.0 - INVERTED_SHARE, INVERTED_SHARE)
    }
}

/// Whether a path has a positive time on both surfaces.
fn is_normal(share: f64) -> bool {
    (0.0..=1.0).contains(&share)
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

/// The warning of a row that knows no distance to an exact rate.
const NUMERICAL_ALONE: &str =
    "the error bar is that of the instanton equations alone, and how far \
    the instanton is from the exact rate is not known";

/// Error of `ln k` where `numerical` is that of the equations and `away` the logarithm of the rate
/// over the exact one. They are added, since the equations could have hidden a part of the distance.
fn error_from_exact(numerical: f64, away: f64) -> f64 {
    numerical + away.abs()
}

/// The warning of an error bar with which a rate is approximate.
fn too_wide(error: f64) -> Option<String> {
    (error > valence::LARGEST_ERROR).then(|| {
        let factor = exp_certified(error);
        format!("the rate is approximate: its error bar is a factor of {factor:.1}")
    })
}

/// Whether a rate is within a factor of `limit` of the exact one, by the logarithm of the ratio.
fn within(limit: f64, log_ratio: f64) -> bool {
    log_ratio.abs() <= ln_certified(limit)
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
    let log_ratio = log_rate
        .zip(exact_log_rate)
        .map(|(found, exact)| found - exact);
    let close = log_ratio.is_none_or(|log_ratio| within(WRONG, log_ratio));
    let numerical = solved.and_then(|rate| rate.error.total());
    let error = numerical.map(|error| error_from_exact(error, log_ratio.unwrap_or(0.0)));
    let wide = error.and_then(too_wide);
    let far = log_ratio.and_then(|log_ratio| far_from_exact("the instanton rate", log_ratio));
    let alone = numerical.filter(|_| log_ratio.is_none());
    let alone = alone.map(|_| NUMERICAL_ALONE.to_string());
    let damped_enough = returned.is_some_and(|share| share < APPROXIMATE_RETURN);
    GoldenRecord {
        temperature_k: temperature,
        status: match solved {
            None => "refused",
            Some(_) if close && wide.is_none() && damped_enough => "ok",
            Some(_) => "approximate",
        },
        integral_over_leading: None,
        correlation_return: returned,
        harmonic_ratio_to_exact: None,
        ratio_to_classical: log_rate.map(ratio),
        exact_ratio_to_classical: exact_log_rate.map(ratio),
        rate_per_s: log_rate.map(rate),
        exact_rate_per_s: exact_log_rate.map(rate),
        classical_rate_per_s: Some(rate(classical)),
        ln_rate: log_rate.map(|value| value - per_second),
        ln_rate_error: error,
        noise_bar: None,
        action: solved.map(|rate| rate.orbit.action()),
        product_time_fraction: solved.map(|rate| 1.0 - rate.orbit.tau() / beta),
        newton_steps: solved.map(|rate| rate.orbit.iterations()),
        gradients: solved.map(|rate| rate.calls.gradients),
        hessians: solved.map(|rate| rate.calls.hessians),
        engine_calls: None,
        warning: joined([wide, far, alone].into_iter().flatten()),
        refusal: instanton.as_ref().err().map(refusal),
        exact_refusal: exact.as_ref().err().map(refusal),
        classical_refusal: None,
        channels: None,
        paths: None,
        time_integral: None,
        level_mean: None,
        ln_rate_range: None,
        straight_levels: None,
        target_met: None,
        reach: None,
        state_sum: None,
        known_rate: None,
        level_average: None,
        coupled_levels: None,
        outgoing_waves: None,
        wall_seconds: started.elapsed().as_secs_f64(),
    }
    .with_a_number()
}

fn thermal_rows(
    model: &Model,
    temperatures: &[f64],
    coupling: f64,
    with_waves: bool,
) -> Result<GoldenResults, SiError> {
    let kelvin = temperatures.iter().copied();
    Ok(match model {
        Model::SpinBoson(bath) => {
            GoldenResults::Temperatures(kelvin.map(|at| row(bath, at, coupling)).collect())
        }
        Model::Molecule(molecule) => {
            molecule.expect_rows_at(temperatures);
            GoldenResults::Temperatures(
                kelvin
                    .map(|at| molecule.thermal_row(at, coupling))
                    .collect(),
            )
        }
        Model::CrossingPoint(crossing) => GoldenResults::CrossingTemperatures(
            kelvin
                .map(|at| crossing.thermal_row(at, coupling))
                .collect(),
        ),
        Model::Diabatic(model) => {
            let waves = ByWaves::new(model, temperatures, with_waves);
            GoldenResults::Temperatures(kelvin.map(|at| model.thermal_row(at, &waves)).collect())
        }
        Model::Bridge(model) => {
            GoldenResults::BridgeTemperatures(kelvin.map(|at| model.thermal_row(at)).collect())
        }
        Model::CrossedLines(_) => {
            return Err(SiError::value(
                "crossing-lines has no rate at a temperature",
            ));
        }
    })
}

fn energy_rows(
    model: &Model,
    energies: impl Iterator<Item = (f64, Option<u32>)>,
    coupling: f64,
) -> Result<GoldenResults, SiError> {
    Ok(match model {
        Model::CrossingPoint(crossing) => GoldenResults::CrossingEnergies(
            energies
                .map(|(energy, momentum)| crossing.energy_row(energy, momentum, coupling))
                .collect(),
        ),
        Model::SpinBoson(bath) => GoldenResults::Energies(
            energies
                .map(|(energy, _)| fixed_energy::row(bath, energy, coupling))
                .collect(),
        ),
        Model::CrossedLines(lines) => GoldenResults::Energies(
            energies
                .map(|(energy, _)| fixed_energy::row(lines, energy, coupling))
                .collect(),
        ),
        Model::Molecule(molecule) => {
            GoldenResults::Energies(molecule.energy_rows(energies, coupling))
        }
        Model::Diabatic(_) => return Err(SiError::value(DIABATIC_ENERGIES)),
        Model::Bridge(_) => return Err(SiError::value(BRIDGE_ENERGIES)),
    })
}

pub fn execute(config: &GoldenConfig) -> Result<GoldenReport, SiError> {
    let scales = config.scales()?;
    input_range::require(scales.temperatures.unwrap_or_default(), &config.model)?;
    let (model, coupling) = config.model.build()?;
    input_range::require_warm(scales.temperatures.unwrap_or_default(), &model)?;
    let at_energies = scales
        .energies
        .map(|energies| energy_rows(&model, config.at_energies(energies), coupling))
        .transpose()?;
    let with_waves = config.model.has_waves();
    let thermal = scales
        .temperatures
        .map(|temperatures| thermal_rows(&model, temperatures, coupling, with_waves))
        .transpose()?;
    let energy_reference = at_energies.as_ref().map(|_| model.energy_reference());
    let (results, averages) = match (at_energies, thermal) {
        (Some(rows), averages) => (rows, averages),
        (None, Some(rows)) => (rows, None),
        (None, None) => return Err(SiError::value("the configuration has no rows")),
    };
    Ok(GoldenReport {
        schema_version: 1,
        command: "golden-rule",
        validity: match &model {
            Model::Bridge(_) => BRIDGE_VALIDITY,
            _ => VALIDITY,
        },
        system: config.system.name.clone(),
        model: config.model.kind(),
        modes: model.modes(),
        provenance: provenance(),
        energy_reference,
        molecule: match &model {
            Model::Molecule(molecule) => Some(molecule.summary()),
            Model::Bridge(Bridged::Molecule(bridged)) => Some(bridged.molecule().summary()),
            _ => None,
        },
        crossing_point: match &model {
            Model::CrossingPoint(crossing) => Some(crossing.summary()),
            _ => None,
        },
        states: match &model {
            Model::Diabatic(model) => Some(model.summary()),
            _ => None,
        },
        bridge: match &model {
            Model::Bridge(model) => Some(model.summary()),
            _ => None,
        },
        results,
        averages,
    })
}

/// Columns before those of a row, and the one after them.
const REPORT_COLUMNS: [&str; 4] = ["system", "command", "model", "modes"];
const LAST_COLUMN: &str = "git_sha";

const CSV_COLUMNS: [&str; 21] = [
    "temperature_k",
    "status",
    "correlation_return",
    "harmonic_ratio_to_exact",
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
    "engine_calls",
];

fn csv_cells(row: &GoldenRecord) -> Vec<String> {
    let count = |value: Option<usize>| value.map(|n| n.to_string()).unwrap_or_default();
    let refusal = row.refusal.as_ref();
    let exact = row.exact_refusal.as_ref();
    let cells: [String; CSV_COLUMNS.len()] = [
        row.temperature_k.to_string(),
        row.status.to_string(),
        optional(row.correlation_return),
        optional(row.harmonic_ratio_to_exact),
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
        row.engine_calls.map(|n| n.to_string()).unwrap_or_default(),
    ];
    cells.into()
}

/// Rows with the names of their columns.
struct Table {
    columns: Vec<&'static str>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn of(results: &GoldenResults) -> Self {
        let (columns, rows): (Vec<&str>, Vec<Vec<String>>) = match results {
            GoldenResults::Temperatures(rows) => {
                (CSV_COLUMNS.into(), rows.iter().map(csv_cells).collect())
            }
            GoldenResults::Energies(rows) => (
                fixed_energy::CSV_COLUMNS.into(),
                rows.iter().map(fixed_energy::csv_cells).collect(),
            ),
            GoldenResults::CrossingTemperatures(rows) => (
                crossing_point::THERMAL_COLUMNS.into(),
                rows.iter().map(crossing_point::thermal_cells).collect(),
            ),
            GoldenResults::CrossingEnergies(rows) => (
                crossing_point::ENERGY_COLUMNS.into(),
                rows.iter().map(crossing_point::energy_cells).collect(),
            ),
            GoldenResults::BridgeTemperatures(rows) => (
                bridge::CSV_COLUMNS.into(),
                rows.iter().map(bridge::csv_cells).collect(),
            ),
        };
        let mut table = Self { columns, rows };
        if let GoldenResults::Temperatures(records) = results {
            let beside = |row: &GoldenRecord| {
                let coupled = row.coupled_levels.as_ref();
                match (&row.level_mean, coupled, &row.straight_levels) {
                    (Some(mean), _, _) => Some(mean.ln_instanton_rate),
                    (_, Some(own), _) if own.refusal.is_some() => Some(row.ln_rate),
                    (_, Some(own), _) => Some(own.ln_instanton_rate),
                    (_, _, Some(own)) if own.refusal.is_none() => Some(own.ln_instanton_rate),
                    _ => None,
                }
            };
            let any_known = records.iter().any(|row| row.known_rate.is_some());
            if any_known || records.iter().any(|row| beside(row).is_some()) {
                table.columns.push("ln_instanton_rate");
                for (cells, record) in table.rows.iter_mut().zip(records) {
                    let instanton = match &record.known_rate {
                        Some(known) => known.instanton.ln_rate,
                        None => beside(record).unwrap_or(record.ln_rate.filter(|_| any_known)),
                    };
                    cells.push(optional(instanton));
                }
            }
        }
        if let GoldenResults::Energies(records) = results {
            if records.iter().any(|row| row.angular_momentum.is_some()) {
                table.columns.push("angular_momentum");
                for (cells, record) in table.rows.iter_mut().zip(records) {
                    let momentum = record.angular_momentum.map(|j| j.to_string());
                    cells.push(momentum.unwrap_or_default());
                }
            }
        }
        table
    }

    /// The rows of `other` below these. A column that only one of the tables has is empty in the
    /// rows of the other one.
    fn append(&mut self, other: Self) {
        for column in &other.columns {
            if !self.columns.contains(column) {
                self.columns.push(column);
            }
        }
        for cells in &mut self.rows {
            cells.resize(self.columns.len(), String::new());
        }
        self.rows.extend(other.rows.into_iter().map(|cells| {
            let mut line = vec![String::new(); self.columns.len()];
            for (column, cell) in other.columns.iter().zip(cells) {
                let place = self.columns.iter().position(|own| own == column);
                line[place.expect("a column of both tables")] = cell;
            }
            line
        }));
    }
}

fn render_csv(report: &GoldenReport) -> Result<String, SiError> {
    let failed = |error: csv::Error| SiError::runtime(format!("serialize CSV: {error}"));
    let mut table = Table::of(&report.results);
    if let Some(averages) = &report.averages {
        table.append(Table::of(averages));
    }
    let Table { columns, rows } = table;
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer
        .write_record(REPORT_COLUMNS.iter().chain(&columns).chain([&LAST_COLUMN]))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nonadiabatic_lobatto::ReactantCheck;

    /// Error of the result on each mesh in turn, `None` for a mesh without one, and the error
    /// of the result that is reported with whether each solved mesh had all its Newton steps.
    fn refined(errors: &[Option<f64>]) -> (Option<f64>, Vec<bool>) {
        let mut solved = Vec::new();
        let coarsest = ElementLengths::of(&LobattoGoldenOptions::default());
        let solve = |elements: &ElementLengths, steps: usize| {
            let found = errors[solved.len()].ok_or_else(|| SiError::runtime("no path"));
            solved.push(steps > FEW_STEPS);
            (found, Ok(elements.finer(None)))
        };
        let found = on_a_fine_mesh(coarsest, FINE_ENOUGH, solve, |error| *error);
        (found.ok(), solved)
    }

    #[test]
    fn a_known_rate_meets_the_target_by_the_error_that_the_row_prints() {
        let bath = SpinBoson::debye(20, 0.02, 5e-4, 0.01).unwrap();
        let instanton = GoldenRecord {
            target_met: Some(true),
            ..row(&bath, 300.0, 1e-4)
        };
        let met = |row: &GoldenRecord, error: f64, closed: Option<&str>| {
            let known = KnownRate {
                source: "levels",
                ln_rate: 20.0,
                error,
                is_exact: false,
            };
            let row = (row.clone()).with_known_rate(known, closed.map(str::to_string), None);
            (row.status, row.ln_rate_error, row.target_met)
        };
        let closed = Some("a barrier closes the product");
        assert_eq!(met(&instanton, 0.1, None), ("ok", Some(0.1), Some(true)));
        assert_eq!(met(&instanton, 0.7, None), ("ok", Some(0.7), Some(false)));
        assert_eq!(
            met(&instanton, 0.1, closed),
            ("approximate", None, Some(false))
        );
        let without_the_field = GoldenRecord {
            target_met: None,
            ..instanton
        };
        assert_eq!(met(&without_the_field, 0.1, None).2, None);
    }

    #[test]
    fn one_mesh_without_a_path_does_not_end_the_refinement() {
        let cases = [
            (
                &[Some(0.1), None, Some(1e-3)][..],
                Some(1e-3),
                &[true, true, false][..],
            ),
            (
                &[Some(0.1), None, None, Some(1e-3)],
                Some(0.1),
                &[true, true, false],
            ),
            (&[None, None, Some(0.1), Some(1e-3)], Some(1e-3), &[true; 4]),
            (&[None; 4], None, &[true; 4]),
            (&[Some(0.1), Some(0.09)], Some(0.09), &[true; 2]),
        ];
        for (errors, best, full) in cases {
            assert_eq!(refined(errors), (best, full.to_vec()));
        }
    }

    /// A path whose search has no stationary point on these meshes, and whose first mesh can be too
    /// coarse for an estimate of its error.
    struct Unconverged {
        lines: Lines,
        meshes: std::ops::Range<usize>,
        refusal: GoldenRefusal,
        coarse: bool,
        gives_up: bool,
        solved: std::cell::Cell<usize>,
    }

    impl ThermalPaths for Unconverged {
        fn options(&self, beta: f64) -> LobattoGoldenOptions {
            LobattoGoldenOptions {
                reactant_check: ReactantCheck::NoReactant,
                ..self.lines.options(beta)
            }
        }

        fn path(
            &self,
            beta: f64,
            coupling: f64,
            options: &LobattoGoldenOptions,
        ) -> Result<LobattoGoldenRate, SiError> {
            let solved = self.solved.get();
            self.solved.set(solved + 1);
            if self.meshes.contains(&solved) {
                return Err(SiError::golden(self.refusal));
            }
            let mut rate = self.lines.path(beta, coupling, options)?;
            if self.coarse && solved == 0 {
                rate.error.path = f64::INFINITY;
            }
            Ok(rate)
        }

        fn met(&self, _beta: f64) -> Option<&'static str> {
            self.gives_up.then_some("the search went away")
        }

        fn gives_up(&self) -> bool {
            self.gives_up
        }
    }

    #[test]
    fn a_path_that_is_too_coarse_says_what_its_search_met() {
        for (gives_up, end) in [
            (false, "its error"),
            (true, "its error, and the search went away"),
        ] {
            let model = Unconverged {
                lines: Lines {
                    lines: CrossedLines::new(AMU_TO_AU, [0.03, -0.02]).unwrap(),
                    attempt: None,
                },
                meshes: 0..0,
                refusal: GoldenRefusal::StationaryTau {
                    residual: 1.0,
                    tolerance: 1e-10,
                    iterations: 60,
                },
                coarse: true,
                gives_up,
                solved: Default::default(),
            };
            let beta = model.lines.start(-5.0 * KCAL_MOL).unwrap();
            let options = model.options(beta);
            let mesh = ElementLengths::of(&options);
            let refusal = path_on(&model, beta, 5e-5, &mesh, options).0.err().unwrap();
            assert!(refusal.to_string().ends_with(end), "{refusal}");
        }
    }

    /// The lowest levels need cold paths, and a search that fails takes several times as long on
    /// each finer mesh. A rate still has all of them.
    #[test]
    fn only_a_path_of_a_rate_is_searched_again_on_finer_elements() {
        let (residual, tolerance, iterations) = (1.0, 1e-10, 60);
        let tau = GoldenRefusal::StationaryTau {
            residual,
            tolerance,
            iterations,
        };
        // The same search, with its largest residual in the place of the hop.
        let hop = GoldenRefusal::HoppingPoint {
            residual,
            tolerance,
            iterations,
        };
        for (gives_up, coarse, meshes, refusal, solved) in [
            (false, false, 0..1, tau, 2),
            (true, false, 0..1, tau, 1),
            (true, false, 0..1, hop, 1),
            (true, false, 0..0, tau, 1),
            (true, true, 1..2, tau, 3),
        ] {
            let found_once = !meshes.contains(&0);
            let model = Unconverged {
                lines: Lines {
                    lines: CrossedLines::new(AMU_TO_AU, [0.03, -0.02]).unwrap(),
                    attempt: None,
                },
                meshes,
                refusal,
                coarse,
                gives_up,
                solved: Default::default(),
            };
            let beta = model.lines.start(-5.0 * KCAL_MOL).unwrap();
            let found = instanton(&model, beta, 5e-5);
            assert_eq!(model.solved.get(), solved, "{gives_up} {coarse}");
            match found {
                Ok(_) => assert!(!gives_up || found_once),
                Err(error) => {
                    let reason = error.to_string();
                    let expected = "elements, and this search is not repeated on more of them: \
                                    golden_rule_refusal:";
                    assert!(gives_up && reason.contains(expected), "{reason}");
                }
            }
        }
    }

    /// Two crossed lines whose paths have an error from their Hessians.
    struct RoughHessians {
        lines: Lines,
        error: f64,
        solved: std::cell::Cell<usize>,
    }

    impl ThermalPaths for RoughHessians {
        fn options(&self, beta: f64) -> LobattoGoldenOptions {
            LobattoGoldenOptions {
                reactant_check: ReactantCheck::NoReactant,
                ..self.lines.options(beta)
            }
        }

        fn path(
            &self,
            beta: f64,
            coupling: f64,
            options: &LobattoGoldenOptions,
        ) -> Result<LobattoGoldenRate, SiError> {
            self.solved.set(self.solved.get() + 1);
            let mut found = self.lines.path(beta, coupling, options)?;
            found.error.hessians = Some(self.error);
            Ok(found)
        }
    }

    /// Finer elements cost more engine calls and leave this error as it is. At a fixed energy
    /// it is a part of the error once.
    #[test]
    fn an_error_of_the_hessians_asks_for_no_finer_elements() {
        const ERROR: f64 = 0.1;
        let energy = -5.0 * KCAL_MOL;
        let [exact, rough] = [0.0, ERROR].map(|error| {
            let lines = Lines {
                lines: CrossedLines::new(AMU_TO_AU, [0.03, -0.02]).unwrap(),
                attempt: None,
            };
            let start = lines.start(energy).unwrap();
            let model = RoughHessians {
                lines,
                error,
                solved: Default::default(),
            };
            instanton(&model, start, 5e-5).unwrap();
            let thermal = model.solved.take();
            let mut cost = fixed_energy::Cost::default();
            let flux = fixed_energy::flux(&model, energy, start, 5e-5, &mut cost).unwrap();
            ([thermal, model.solved.take()], flux.total_error())
        });
        assert_eq!(rough.0, exact.0);
        assert!((rough.1 - exact.1 - ERROR).abs() < 1e-6 * ERROR);
    }
}
