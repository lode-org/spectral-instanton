//! Configuration-driven command surface shared by the CLI and Python module.

use std::cell::RefCell;
use std::collections::hash_map::{Entry, HashMap};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use readcon_core::helpers::symbol_to_atomic_number;
use readcon_core::iterators::ConFrameIterator;
use readcon_core::types::lengths_and_angles;
use rgpot_core::engine::{
    EngineCaps, EngineError, EnginePotential, EngineRequest, JetBatchRequest,
    ENGINE_ERR_UNSUPPORTED,
};
use serde::{Deserialize, Serialize};

use crate::bend::{softest_candidate, Candidate, OtherPairs, Pair, NEAR_SPLIT};
use crate::gpridge_abi;
use crate::held::{changes_of_the_gradient, FreeCoordinates, FreeSurface};
use crate::line;
use crate::pes::unit_directions;
use crate::pbc::{con_cell, con_periodic_axes, has_length, repeats_atoms, translation, Translation};
use crate::product_error::{ln_kappa_product_error, Answers};
use crate::step_error::{
    extrapolation, ln_kappa_step_error, measured_step_error, noise_of_ln_kappa, product_noise,
    saddle_step_error, step_error_products, MeasuredAlong, Orbit, Row,
};
use crate::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE, KB_HARTREE};
use crate::{
    cold_eckart_rate_with_options, BendRate, BendSettings, CbePes, CertifyOptions, ColdCurvature,
    ColdFluctuation, ColdGridMap, ColdOptions, ColdRate, ColdRotors, ColdSystem, ForceNoise,
    GaussianOrbit, OrbitRoute, Pes, RgpotGate, Rotation, RotationOrbit, RotationRate,
    RotationSettings, SiError, AMU, KB_DEFAULT,
};
use crate::forcegate::{LARGEST_ENERGY_JUMP, SMALLEST_GRADIENT_JUMP, WRONG_STATE};
use crate::cold::leave::{rate_again, NearOrbit};
use crate::orbit_hessians::Missed;
use crate::sector_det::SectorOptions;
use crate::orbit_file::{self, CosineOrbit, OrbitAtoms, OrbitFile};

pub(crate) const FOUR_CALL_STEP_BOHR: f64 = 5.0e-3;
const TWO_CALL_STEP_BOHR: f64 = 3.0e-4;

/// Noise of a product times its step, by the noise of a gradient:
/// `√4214 / 60` for six calls, `√130 / 12` for four and `√½` for two.
const SIX_CALL_NOISE: f64 = 1.081_922_157_807_832;
const FOUR_CALL_NOISE: f64 = 0.950_146_187_582_615_1;
const TWO_CALL_NOISE: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Error of a product by the sixth power of the step. It puts the default step
/// for noisy forces where the runs on H + CH4 at 195 K and 115 K had the least
/// sum of noise and step error, 0.07 to 0.08 bohr with 1e-6 hartree/bohr. A
/// Morse bond alone would allow twice that step.
const SIX_CALL_MISS: f64 = 13.0;
/// Error of a product along a stretched bond, by the fourth and the second
/// power of the step. A Morse bond of depth 0.17 hartree and width 1/bohr has
/// `V⁗ = 14 D` and a sixth derivative of `62 D` at its minimum. They enter as
/// `h² V⁗ / 6` and `h⁴ V⁽⁶⁾ / 30`. The step with the least sum of this and the
/// noise is the default for noisy forces.
const FOUR_CALL_MISS: f64 = 0.35;
const TWO_CALL_MISS: f64 = 0.4;

/// Standard deviations of the noise in `ln κ` that count as its error.
const NOISE_BAR: f64 = 2.0;

/// How often the extrapolated error of six-call products counts. The
/// extrapolation takes two factors for equal that are only alike.
const SERIES_BAR: f64 = 2.0;

/// Steps of a differenced product after the first one, by that one. The last is short enough
/// for a surface that bends too much for a long step.
const OTHER_PRODUCT_STEPS: [f64; 3] = [0.9, 1.1, 0.5];
/// Largest change of a central difference when its step doubles, by the largest curvature met
/// so far. AM1 of hydroxymethylene stays below 0.004, and a wrong state gives about 1.
const LARGEST_STEP_CHANGE: f64 = 0.05;

mod anharmonic;
mod corner;
mod coupling;
mod crossover;
mod further_hill;
mod heavy_ends;
mod line_noise;
mod meeting;
mod rate_constant;
mod reactant_level;
pub(crate) mod remedy;
mod resonance;
mod soft_direction;
pub(crate) mod saddle;
mod soft_mode;
mod symmetry;
mod text;
mod torsion;
mod uniform;

pub use anharmonic::{
    AnharmonicBar, AnharmonicCalls, AnharmonicConfig, AnharmonicSummary, ReactantTerm,
};
pub use coupling::CouplingSummary;
pub use crossover::{
    CrossoverSummary, FailedOrbit, Formula, Recommendation, UniformBar, UniformCalls,
    UniformSummary,
};
pub use further_hill::{HillBar, HillRecord, HillSearch, HillSummary, WellRate};
pub use heavy_ends::{HeavyEnds, Returns};
pub use soft_direction::SoftDirection;
pub use rate_constant::{
    RateConstant, RateConstantConfig, RateConstantReport, ReactantConfig, ReactionSummary,
    RowRateConstants, SpeciesSummary,
};
pub use reactant_level::{LevelBar, LevelSummary};
pub use resonance::ResonanceSummary;
pub use saddle::StationaryPoint;
use remedy::{Remedies, JUMPING_ERROR, START_AGAIN, STEP_TOO_LONG, THE_DETERMINANT_NEEDS};
use saddle::Target;
pub use uniform::RateRoute;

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
    Text,
}

impl OutputFormat {
    /// The format of a command whose report has no text form.
    pub fn without_text(self) -> Result<Self, SiError> {
        match self {
            Self::Text => Err(SiError::value(
                "format = \"text\" is only for rate, scan and orbit; use json or csv",
            )),
            other => Ok(other),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum WorkflowCommand {
    Rate,
    Orbit,
    Scan,
}

/// Largest `target`. Looser ones were not tested.
const LARGEST_TARGET: f64 = 0.1;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowConfig {
    #[serde(default = "schema_version")]
    pub schema_version: u32,
    pub system: SystemConfig,
    pub pes: PesConfig,
    pub temperatures: Vec<f64>,
    /// Where the Hessians that steer the search of the orbit come from. Absent
    /// is `interpolated` where that is available and `direct` elsewhere.
    #[serde(default)]
    pub orbit: Option<OrbitRoute>,
    /// How the orbit is laid out in imaginary time.
    #[serde(default)]
    pub route: RateRoute,
    /// Where the Hessians of the fluctuation determinant come from.
    #[serde(default)]
    pub determinant: crate::DeterminantRoute,
    #[serde(default)]
    pub strictness: Strictness,
    /// Largest accepted bar of `ln κ`, 1e-4 without the key and 1e-2 with
    /// `[surrogate]`, which checks its whole bar. Any other solver shares it
    /// out between the orbit and the determinant, and refuses a temperature
    /// whose bar is larger, with exceptions, see [`StoppingBar::target_met`].
    #[serde(default)]
    pub target: Option<f64>,
    #[serde(default)]
    pub kb_convention: KbConvention,
    /// Give the rate that holds through the crossover beside the plain one.
    /// Default: yes on the chirped route and no on the uniform one, which would
    /// solve every orbit a second time.
    #[serde(default)]
    pub uniform: Option<bool>,
    /// Integrate the rate over a soft, doubly degenerate bend of the orbit: at
    /// every temperature or at none. Default: with `kind = "cbe"` on the chirped
    /// route where the recommended rate needs it, and nowhere otherwise.
    #[serde(default)]
    pub bend_integral: Option<bool>,
    /// Integrate the rate over the softest direction across the orbit where its motion
    /// is not harmonic. Default: on the chirped route of a surface that has the bend
    /// integral, without `internal_rotation` and `anharmonic`.
    #[serde(default)]
    pub direction_integral: Option<bool>,
    /// Integrate the rate over a hindered internal rotation. Default: no.
    #[serde(default)]
    pub internal_rotation: Option<Rotation>,
    #[serde(default)]
    pub output: Option<OutputConfig>,
    /// Reactants of an absolute rate constant.
    #[serde(default)]
    pub rate_constant: Option<RateConstantConfig>,
    /// Solve each temperature on a Gaussian process that learns the forces and
    /// Hessians of the surface.
    #[serde(default)]
    pub surrogate: Option<SurrogateConfig>,
    /// Energy of the lowest level of the separate reactants, zero-point energy
    /// included, on the scale of the surface. With `rate_constant` the command
    /// finds it.
    #[serde(default)]
    pub reactant_level_hartree: Option<f64>,
    /// Whether the wells beside the barrier are ends of the reaction. Then no hill
    /// behind them lowers the rate. Default: the one with the reactant of
    /// `rate_constant` is, and both are in a periodic cell.
    #[serde(default)]
    pub well_is_end: Option<bool>,
    /// Give the first-order anharmonic correction beside `ln_kappa`.
    #[serde(default)]
    pub anharmonic: Option<AnharmonicConfig>,
    /// Count with trajectories how often a light atom comes back between two heavy ends.
    #[serde(default)]
    pub returns_by_trajectories: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurrogateConfig {
    /// The gpridge C library, with C ABI 2.0 or 1.30.
    pub library: PathBuf,
    /// Standard deviation of the energies, in hartree.
    #[serde(default)]
    pub energy_noise: f64,
    /// Standard deviation of each component of a gradient, in hartree/bohr.
    #[serde(default)]
    pub gradient_noise: f64,
}

/// `target` with `[surrogate]`, where each digit costs true Hessians.
const SURROGATE_TARGET: f64 = 1e-2;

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
    /// Nothing holds the atoms of a periodic system in place: the three
    /// translations are left out of the rate, and no rotation.
    #[serde(default)]
    pub periodic: bool,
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
        hvp: Option<HvpMethod>,
        hvp_step_bohr: Option<f64>,
        /// Refuse an engine that misses periodic images in a short cell.
        #[serde(default = "default_check_periodic_images")]
        check_periodic_images: bool,
        /// Most geometries in one call of an engine that answers many
        /// together. No limit without the key, and no batches with 1.
        batch: Option<NonZeroUsize>,
    },
    Potlibc(crate::potlibc::PotlibcConfig),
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
    Cbe {
        library: PathBuf,
    },
    Rgpot {
        engine: PathBuf,
        config: PathBuf,
        hvp: Option<HvpMethod>,
        hvp_step_bohr: Option<f64>,
        #[serde(default = "default_check_periodic_images")]
        check_periodic_images: bool,
        /// Most geometries in one call of an engine that answers many
        /// together. No limit without the key, and no batches with 1.
        batch: Option<NonZeroUsize>,
    },
}

fn default_check_periodic_images() -> bool {
    true
}

/// How a Hessian-vector product is made on an rgpot engine.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum HvpMethod {
    /// Central difference of four force calls, with an error of fourth order
    /// in the step.
    FourCall,
    /// Central difference of two force calls, with an error of second order
    /// in the step.
    TwoCall,
    /// Central difference of six force calls, with an error of sixth order in
    /// the step. It allows the long steps that noisy forces need.
    SixCall,
    /// The exact product of the engine itself. An engine that does not report
    /// one is refused.
    Exact,
}

/// The products that a run used.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct HvpSource {
    pub method: HvpMethod,
    /// Length of the displacement in bohr. `None` with [`HvpMethod::Exact`].
    pub step_bohr: Option<f64>,
}

impl HvpSource {
    /// Standard deviation of a component of a product along a unit vector, by
    /// that of the gradients behind it. An exact product counts as exact.
    fn noise_of_a_product(self) -> f64 {
        let Some(step) = self.step_bohr else {
            return 0.0;
        };
        match self.method {
            HvpMethod::Exact => 0.0,
            HvpMethod::TwoCall => TWO_CALL_NOISE / step,
            HvpMethod::FourCall => FOUR_CALL_NOISE / step,
            HvpMethod::SixCall => SIX_CALL_NOISE / step,
        }
    }

    /// Typical distance of a product along a unit vector from the one with half
    /// the step, per unit of independent noise in a force component.
    fn noise_per_force(&self) -> Option<f64> {
        // The weights of the points at half the step, the step and twice the step.
        let weights: &[f64] = match self.method {
            HvpMethod::FourCall => &[4.0 / 3.0, 5.0 / 6.0, 1.0 / 12.0],
            // Those at half the step, the step, one and a half times, twice and
            // three times the step.
            HvpMethod::SixCall => &[1.5, 1.05, 1.0 / 30.0, 0.15, 1.0 / 60.0],
            HvpMethod::TwoCall => &[1.0, 0.5],
            HvpMethod::Exact => return None,
        };
        let squares: f64 = weights.iter().map(|weight| 2.0 * weight * weight).sum();
        self.step_bohr.map(|step| squares.sqrt() / step)
    }

    /// The exact product where the engine reports one and the four-call
    /// difference elsewhere, or the six-call one with noisy forces, unless
    /// `method` names another. A step asks for a difference.
    fn choose(
        method: Option<HvpMethod>,
        step_bohr: Option<f64>,
        engine_has_exact: bool,
        gradient_noise: f64,
    ) -> Result<Self, SiError> {
        let source = Self::with_noise(
            method.unwrap_or(if engine_has_exact && step_bohr.is_none() {
                HvpMethod::Exact
            } else if gradient_noise > 0.0 {
                HvpMethod::SixCall
            } else {
                HvpMethod::FourCall
            }),
            step_bohr,
            gradient_noise,
        )?;
        if source.method == HvpMethod::Exact && !engine_has_exact {
            return Err(SiError::value(
                "hvp = \"exact\" needs an rgpot engine that reports an exact Hessian-vector \
                 product, and this one does not; choose \"four-call\", \"six-call\" or \
                 \"two-call\"",
            ));
        }
        Ok(source)
    }

    pub fn new(method: HvpMethod, step_bohr: Option<f64>) -> Result<Self, SiError> {
        Self::with_noise(method, step_bohr, 0.0)
    }

    /// The default step grows with the noise of the gradients.
    fn with_noise(
        method: HvpMethod,
        step_bohr: Option<f64>,
        gradient_noise: f64,
    ) -> Result<Self, SiError> {
        let default = match method {
            HvpMethod::FourCall => {
                let quiet = (FOUR_CALL_NOISE * gradient_noise / (4.0 * FOUR_CALL_MISS)).powf(0.2);
                FOUR_CALL_STEP_BOHR.max(quiet)
            }
            HvpMethod::SixCall => {
                let quiet = SIX_CALL_NOISE * gradient_noise / (6.0 * SIX_CALL_MISS);
                FOUR_CALL_STEP_BOHR.max(quiet.powf(1.0 / 7.0))
            }
            HvpMethod::TwoCall => {
                let quiet = (TWO_CALL_NOISE * gradient_noise / (2.0 * TWO_CALL_MISS)).cbrt();
                TWO_CALL_STEP_BOHR.max(quiet)
            }
            HvpMethod::Exact if step_bohr.is_some() => {
                return Err(SiError::value(
                    "hvp_step_bohr has no meaning with hvp = \"exact\"",
                ));
            }
            HvpMethod::Exact => {
                return Ok(Self {
                    method,
                    step_bohr: None,
                });
            }
        };
        let step = step_bohr.unwrap_or(default);
        if !(step.is_finite() && step > 0.0) {
            return Err(SiError::value("hvp_step_bohr must be positive and finite"));
        }
        Ok(Self {
            method,
            step_bohr: Some(step),
        })
    }
}

impl PesConfig {
    fn kind(&self) -> &'static str {
        match self {
            Self::Eckart { .. } => "eckart",
            Self::Proton => "proton",
            Self::Cbe { .. } => "cbe",
            Self::Rgpot { .. } => "rgpot",
            Self::Potlibc(_) => "potlibc",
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
    /// Trajectory of the orbit, written by the `orbit` command only.
    pub orbit_file: Option<PathBuf>,
}

fn default_format() -> OutputFormat {
    OutputFormat::Json
}

#[derive(Clone, Debug)]
pub(crate) struct Geometry {
    pub symbols: Vec<String>,
    pub coordinates_bohr: Vec<f64>,
    masses_au: Vec<f64>,
    cell_angstrom: [f64; 9],
    /// Axes along which the cell repeats: those with a length that the `pbc`
    /// metadata does not leave open. An XYZ file has none.
    periodic_axes: [bool; 3],
    /// The coordinates that a CON file marks as fixed.
    fixed: Vec<bool>,
}

impl Geometry {
    fn has_fixed(&self) -> bool {
        self.fixed.contains(&true)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkflowReport {
    pub schema_version: u32,
    pub command: WorkflowCommand,
    pub system: String,
    pub strictness: Strictness,
    /// See [`WorkflowConfig::target`].
    pub target: f64,
    pub kb_convention: KbConvention,
    pub pes: String,
    /// Absent on a surface that is not an rgpot engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hvp: Option<HvpSource>,
    pub geometry: Option<String>,
    /// `None` when the surface is not one of potlibc.
    pub charge: Option<crate::SurfaceCharge>,
    /// The saddle that the rates refer to. Absent when it is the geometry of
    /// the file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saddle: Option<StationaryPoint>,
    pub provenance: Provenance,
    /// The crossover and the orbits behind `uniform`. `None` when the command
    /// or the configuration does not ask for the uniform rate.
    pub crossover: Option<CrossoverSummary>,
    pub results: Vec<RateRecord>,
    /// What no bar of `recommended`, `uniform` or a rate constant has a part for.
    /// Absent where nothing is across the path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bar_leaves_out: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_constant: Option<RateConstantReport>,
    /// The orbit of an `orbit` run whose configuration names a file for it. See
    /// [`crate::write_orbit_file`].
    #[serde(skip)]
    pub orbit_file: Option<OrbitFile>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Provenance {
    pub git_sha: String,
    pub crate_version: String,
    pub blas: String,
    pub thread_policy: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RateRecord {
    pub temperature_k: f64,
    /// `ok` when the row has a rate, plain or uniform, and `noise-limited` when
    /// noise of the forces keeps that rate from the `certified` that was asked
    /// for. [`StoppingBar::above_target`] then has the reason. `bend-unfinished`
    /// when the integral over the bend, or over another pair of modes that can be the
    /// bend, was begun and could not be finished, so the bar of the rate does not hold
    /// what that mode does. `uncertain` when the run did not or could not measure the error
    /// of the approximation for another reason, or when the bar is so wide that it says
    /// nothing about the rate, see
    /// [`RateRecord::warning`]. `hill-undecided` when it is not known what a further
    /// hill takes off, and the rate over it has no bar.
    pub status: &'static str,
    /// The value to use, and why.
    pub recommended: Option<Recommendation>,
    /// The recommendation before the integrals over a soft mode and the error of
    /// the products.
    #[serde(skip)]
    pub unsettled: Option<Recommendation>,
    /// How far the integral over the bend would move the recommended rate, where its bar
    /// has the estimate of that.
    #[serde(skip)]
    pub bend_left_out: Option<f64>,
    /// What can make the rate wrong by more than its bar.
    pub warning: Option<String>,
    /// Why noise of the forces hides the sign of a mode at the saddle.
    #[serde(skip)]
    pub hidden_mode: Option<String>,
    /// The plain rate of the single orbit at this temperature.
    /// Formula behind `ln_kappa`. `None` on a refused row.
    pub formula: Option<RateFormula>,
    pub ln_kappa: Option<f64>,
    pub stopping_bar: StoppingBar,
    pub evaluations: Evaluations,
    /// The calls of `evaluations` and of every other rate and estimate of the
    /// row. `None` on a refused row.
    pub total_evaluations: Option<TotalEvaluations>,
    pub components: RateComponents,
    pub orbit: OrbitSummary,
    /// The rate that holds through the crossover.
    pub uniform: Option<UniformSummary>,
    /// Why there is no plain rate in a row that has the uniform one.
    pub plain_refusal: Option<Refusal>,
    /// The rate integrated over the bend and the Gaussian rate, side by side.
    /// `None` when the bend is not integrated in this row.
    pub bend: Option<BendSummary>,
    /// What decided whether the bend is integrated. `None` where the
    /// configuration or a refused orbit decides it.
    pub bend_estimate: Option<BendEstimate>,
    /// The softest direction across the orbit. `None` where it is not looked at.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soft_direction: Option<SoftDirection>,
    /// How far the bend moves the rate where the orbit is bent beside a straight
    /// saddle, or straight beside a bent one. `None` where both have one shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub straightening: Option<StraighteningSummary>,
    /// The rate averaged over the bend of a saddle that can become straight. `None`
    /// where the soft modes of the row are too stiff to matter, where the saddle has
    /// no straight shape within reach, and away from the crossover temperature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bend_average: Option<BendAverageSummary>,
    /// The rate integrated over an internal rotation and the Gaussian rate,
    /// side by side. `None` when the configuration names no rotation.
    pub internal_rotation: Option<RotationSummary>,
    /// The first-order anharmonic correction. `None` when the configuration does
    /// not ask for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anharmonic: Option<AnharmonicSummary>,
    /// Whether a resonance carries the rate. `None` where the bend is not
    /// integrated, at and above the crossover temperature, and without a
    /// degenerate bend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resonance: Option<ResonanceSummary>,
    /// What the motion along the path and across it do to each other. `None` where
    /// the recommended rate is not the plain one, or `resonance` has a rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_coupling: Option<CouplingSummary>,
    /// A light atom between two heavy ends, whose returns no orbit has. `None` where
    /// there is none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heavy_ends: Option<HeavyEnds>,
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_constant: Option<RowRateConstants>,
    /// The energies of the rate against the lowest level of the reactants.
    /// `None` where that level is not known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reactant_level: Option<LevelSummary>,
    /// The rate into the well beside the barrier and over a further hill behind it.
    /// `None` where no hill takes anything off the rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub further_hill: Option<HillSummary>,
}

/// `status` of a row with a rate that noise of the forces keeps from the
/// `certified` that was asked for.
const NOISE_LIMITED: &str = "noise-limited";
/// `status` of a row with a rate that leaves out an unknown effect of the bend.
const BEND_UNFINISHED: &str = "bend-unfinished";

/// `status` of a row with a rate and no measure of its error but the size of the
/// tunnelling itself, or with a bar as wide as that.
const UNCERTAIN: &str = "uncertain";

/// What noise of the forces keeps from the accuracy `asked`, and by how much.
fn too_noisy(size: f64, allowed: f64, asked: &str) -> String {
    // To one digit, on the side that is certain to be enough.
    let digit = |value: f64, round: fn(f64) -> f64| {
        let power = 10.0_f64.powf(value.log10().floor());
        round(value / power) * power
    };
    format!(
        "the forces carry an error of about {size:.0e} hartree/bohr {JUMPING_ERROR}. The {asked} \
         needs {:.0e} or less, which is at least {:.0} times smaller",
        digit(allowed, f64::floor),
        digit(size / allowed, f64::ceil),
    )
}

impl RateRecord {
    /// Adds a reason to the warning, unless it is there from an earlier pass.
    fn warn(&mut self, text: &str) {
        match &mut self.warning {
            Some(before) if before.contains(text) => {}
            Some(before) => *before += &format!("; {text}"),
            None => self.warning = Some(text.to_string()),
        }
    }
}

/// Noise of the forces that keeps a determinant from `certified`, or products from
/// differences of forces that do.
#[derive(Clone)]
struct NoisyForces {
    /// What it leaves uncertain in `ln κ`.
    ln_kappa_error: f64,
    /// Typical error of one component in hartree/bohr, where that was measured.
    force: Option<f64>,
    /// How far two forms of the determinant were apart, where that showed it.
    forms_apart: Option<f64>,
    /// The determinant did not converge, which noise need not explain. Its size is
    /// not known where none was found, and the first field is what a rate may carry.
    unsettled: bool,
}

impl NoisyForces {
    /// The noise that refused a determinant. `differences` says whether the
    /// products are differences of forces.
    fn met_in(error: &SiError, differences: bool) -> Option<Self> {
        use crate::SectorRefusal;
        let mut unsettled = false;
        let (ln_kappa_error, forms_apart) = match error {
            SiError::Sector(SectorRefusal::ProductNoise { bar, .. }) => (*bar, None),
            // Both forms have converged. With exact products only a fault of the
            // calculation would explain that they disagree.
            SiError::Sector(SectorRefusal::FormsApart { apart, .. }) if differences => {
                (*apart, Some(*apart))
            }
            // The target of the corrections stands for the orbit's part of the
            // certified accuracy.
            SiError::OrbitFloor { size, target, .. } => {
                (size / target * crate::hill::action_tolerance(), None)
            }
            // The products take the mean of the curvature over their step. Where it
            // jumps, finer time steps never show the certified accuracy.
            SiError::Sector(
                SectorRefusal::Stalled { .. }
                | SectorRefusal::UnboundedGap { .. }
                | SectorRefusal::CurvatureUnresolved { .. }
                | SectorRefusal::LevelLimit { .. },
            ) if differences => {
                unsettled = true;
                (crate::hill::LN_KAPPA_CERTIFICATION_BAR, None)
            }
            // The same where a table settles with a bar that no rate may carry.
            error if differences && error.is_above_the_bar() => {
                unsettled = true;
                (crate::hill::LN_KAPPA_CERTIFICATION_BAR, None)
            }
            _ => return None,
        };
        Some(Self {
            ln_kappa_error,
            force: None,
            forms_apart,
            unsettled,
        })
    }

    /// The error of the `products` in the bar of a row, not less than what two
    /// forms of the determinant have shown of it.
    fn charge(&self, products: Option<f64>) -> Option<f64> {
        let shown = self.forms_apart.into_iter().chain(products);
        shown.reduce(f64::max)
    }

    /// The settings that the noise leaves room for. A gap of the determinant
    /// may show three times the noise, and half of the target is for the orbit.
    fn loosen(&self, config: &WorkflowConfig) -> WorkflowConfig {
        let target = (6.0 * self.ln_kappa_error).min(crate::hill::LN_KAPPA_CERTIFICATION_BAR);
        WorkflowConfig {
            strictness: Strictness::Production,
            target: Some(target),
            ..config.clone()
        }
    }

    /// Error of the forces at which `certified` can be reached.
    fn allowed(&self) -> Option<f64> {
        let ratio = crate::hill::action_tolerance() / self.ln_kappa_error;
        self.force.map(|force| force * ratio)
    }

    fn reason(&self) -> String {
        if self.unsettled {
            return "the determinant does not converge to it with the time step. The products are \
                    differences of forces, which smear a jump or a corner of the curvature over \
                    their step, and noise of the forces can do the same"
                .to_string();
        }
        self.force.zip(self.allowed()).map_or_else(
            || {
                let times = (self.ln_kappa_error / crate::hill::action_tolerance()).ceil();
                format!(
                    "the forces carry an error {JUMPING_ERROR}. {THE_DETERMINANT_NEEDS} one that \
                     is {times:.0} times smaller"
                )
            },
            |(force, allowed)| {
                format!(
                    "the forces carry an error of about {force:.0e} hartree/bohr {JUMPING_ERROR}. \
                     {THE_DETERMINANT_NEEDS} {allowed:.0e} or less"
                )
            },
        )
    }

    /// Mark a row that was calculated with [`Self::loosen`].
    fn mark(&self, asked: &WorkflowConfig, row: &mut RateRecord) {
        let total = row.stopping_bar.total.or(numerical_of_uniform(row));
        let how = format!(
            "The row was calculated with strictness = \"production\" and target = {:.1e} instead",
            target(&self.loosen(asked))
        );
        self.mark_with(row, total, &how);
    }

    /// Mark a row that takes its rate from the orbits near the crossover, which
    /// were calculated for a row with this noise.
    fn mark_shared(&self, row: &mut RateRecord) {
        let how = "The orbits near the crossover temperature that its rate rests on were \
                   calculated with strictness = \"production\" instead";
        self.mark_with(row, numerical_of_uniform(row), how);
    }

    fn mark_with(&self, row: &mut RateRecord, shown: Option<f64>, how: &str) {
        if row_is_refused(row.status, row.refusal.is_some()) {
            return;
        }
        row.status = NOISE_LIMITED;
        let bar = &mut row.stopping_bar;
        bar.target_met = Some(false);
        bar.force_noise = self.force;
        bar.force_noise_allowed = self.allowed();
        // The estimate of a small noise can stay below that accuracy.
        let missed = match shown {
            Some(bar) if bar > crate::hill::ln_kappa_target() => {
                format!("the bar {bar:.1e} is above the accuracy that was asked for")
            }
            _ => "the accuracy that was asked for is out of reach".to_string(),
        };
        bar.above_target = Some(format!("{missed}: {}. {how}", self.reason()));
    }
}

fn numerical_of_uniform(row: &RateRecord) -> Option<f64> {
    row.uniform.as_ref()?.bar.numerical
}

/// Why the bar of an accepted rate is above the target. `None` when it is not.
fn above_target(
    target: f64,
    bar: f64,
    formula: Option<RateFormula>,
    parts: &StoppingBar,
    status: &str,
) -> Option<String> {
    let noise = parts.force_noise.zip(parts.force_noise_allowed);
    // The orbit of a plain rate has met the target where its own search asked
    // nothing about noise, whatever its neighbours met.
    let of_others = parts.noise_of_neighbours && parts.total.is_some();
    if let (NOISE_LIMITED, Some((size, allowed))) = (status, noise) {
        return Some(format!(
            "the bar {bar:.1e} is above the accuracy that was asked for: {}. The row was calculated \
             with strictness = \"production\" instead",
            too_noisy(size, allowed, "accuracy")
        ));
    }
    if bar <= target {
        return None;
    }
    if let Some((size, allowed)) = noise.filter(|(size, allowed)| size > allowed && !of_others) {
        return Some(format!(
            "the bar {bar:.1e} is above the target {target:.1e}: {}",
            too_noisy(size, allowed, "target")
        ));
    }
    let products = parts.products.unwrap_or(0.0);
    let energies = parts.energies.unwrap_or(0.0);
    let unstable = parts.unstable_mode.unwrap_or(0.0);
    // A rate is refused above the target, except for what the noise of the
    // products adds to the determinant.
    let jump = parts.force_jump.unwrap_or(0.0);
    let others = jump.max(energies).max(products);
    let soft = parts.soft_direction.unwrap_or(0.0);
    let steady = parts.force_error.unwrap_or(0.0);
    let added = parts.added_after_the_check();
    let noisy = bar - added > target.max(added);
    let source = match formula {
        Some(RateFormula::Gaussian) if soft > 0.5 * bar => format!(
            "one direction across the orbit is soft, which leaves an estimated error of {soft:.1e} \
             and is added after the target was checked"
        ),
        Some(RateFormula::Gaussian) if noisy && parts.at_corner => format!(
            "the surface has a corner beside the orbit, where its curvature jumps or has a \
             kink. That leaves an estimated error of {:.1e}, which a smaller target does not \
             change",
            parts.orbit.unwrap_or(0.0)
        ),
        Some(RateFormula::Gaussian) if noisy => {
            "the forces are noisy, and what that does to the rate is not limited by the \
             target"
                .to_string()
        }
        Some(RateFormula::Gaussian) if steady > others.max(unstable) => format!(
            "the forces are not quite the derivatives of the energy, which leaves an estimated \
             error of {steady:.1e}, added after the target was checked. A tighter limit of the \
             self-consistent field makes it smaller, and a smaller target does not"
        ),
        Some(RateFormula::Gaussian) if unstable > others => format!(
            "the orbit's own unstable mode responds strongly to what the time steps of the \
             determinant leave of the curvature, an estimated error of {unstable:.1e}, which is \
             added after the target was checked. The bar of this row holds the error"
        ),
        Some(RateFormula::Gaussian) if jump >= energies && jump >= products && jump > 0.0 => {
            format!(
                "the force of the surface jumps where the fluctuations of the orbit reach, which \
             leaves an estimated error of {jump:.1e}, added after the target was checked"
            )
        }
        Some(RateFormula::Gaussian) if energies > products => format!(
            "the energies along the orbit, or between it and the saddle, do not quite fit the \
             gradients, which leaves an estimated error of {energies:.1e} and is added after \
             the target was checked. The bar of this row holds the error, and a smaller target does not change it"
        ),
        Some(RateFormula::Gaussian) if products > 0.0 => format!(
            "products that are not quite the derivatives of the forces, or noise of the forces at \
             the saddle, leave an estimated error of {products:.1e}, which is added after the target was checked{}",
            if products < bar - products {
                format!(". The rest of it is {:.1e}", bar - products)
            } else {
                String::new()
            }
        ),
        Some(RateFormula::BendIntegrated | RateFormula::RotationIntegrated) => {
            "the target does not limit the error of the integral over the soft mode".to_string()
        }
        _ => "the target does not limit every part of it".to_string(),
    };
    let tried = (parts.shorter_step.as_ref()).map_or(String::new(), |found| {
        format!(". The rate with a shorter step of the products {found}")
    });
    Some(format!(
        "the bar {bar:.1e} is above the target {target:.1e}: {source}{tried}"
    ))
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
    /// The pairs of modes beside the integrated one that can be the bend too.
    pub other_pairs: Option<OtherPairs>,
    /// The straight orbit with the integrated rate on it.
    #[serde(skip)]
    pub(crate) own: Option<crate::OwnOrbit>,
    #[serde(skip)]
    pub(crate) pair: Option<Pair>,
}

/// How far the bend would move the rate: the plain one, from a small part of the
/// integral, and at and above the crossover the uniform one, from the potential
/// of the bend at the saddle.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BendEstimate {
    /// Estimate of `ln κ` integrated over the bend less the one without it.
    pub shift: Option<f64>,
    /// Estimated error of `shift`: of the integral at the saddle, and below the
    /// crossover the distance to the integral over the bend. `None` where the
    /// estimate was refused.
    pub bar: Option<f64>,
    pub evaluations: UniformCalls,
    /// Why there is no estimate. The bend then counts as soft.
    pub refusal: Option<String>,
    /// The pairs of modes that can be the bend too and move the rate less.
    pub other_pairs: Option<OtherPairs>,
    #[serde(skip)]
    pub(crate) pair: Option<Pair>,
}

impl BendEstimate {
    fn new(candidates: &Result<Vec<Candidate>, SiError>, evaluations: UniformCalls) -> Self {
        let candidates = match candidates {
            Ok(candidates) => candidates,
            Err(error) => {
                return Self {
                    evaluations,
                    refusal: Some(error.to_string()),
                    ..Self::default()
                }
            }
        };
        let chosen = softest_candidate(candidates);
        let best = candidates.get(chosen);
        let shift = best.map(|best| &best.shift);
        Self {
            shift: shift.and_then(|shift| Some(shift.as_ref().ok()?.0)),
            bar: shift.and_then(|shift| Some(shift.as_ref().ok()?.1)),
            evaluations,
            refusal: shift.and_then(|shift| Some(shift.as_ref().err()?.to_string())),
            other_pairs: OtherPairs::beside(candidates, chosen),
            pair: best.map(|best| best.pair.clone()),
        }
    }
}

/// See [`crate::cold::leave::straightening_shift`], and
/// [`crate::cold::leave::soft_bend_shift`] where the orbit has the shape of the
/// saddle.
#[derive(Clone, Debug, Default, Serialize)]
pub struct StraighteningSummary {
    /// Whether the orbit and the saddle are both straight or both bent.
    pub same_shape: bool,
    /// Integral over the bend less the harmonic one, in `ln κ`.
    pub shift: Option<f64>,
    pub evaluations: UniformCalls,
    /// Why there is no shift.
    pub refusal: Option<String>,
}

/// See [`crate::bend_average`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct BendAverageSummary {
    pub ln_kappa: Option<f64>,
    pub bar: BendAverageBar,
    /// Why there is no such rate.
    pub refusal: Option<String>,
}

/// An estimate, not a bound.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BendAverageBar {
    pub total: Option<f64>,
    /// The first correction in `ħ` along the barrier.
    pub next_order: Option<f64>,
    /// What the quantum fluctuations of the bend about its centroid change.
    pub smearing: Option<f64>,
    /// The points along the bend and the end of the path.
    pub path: Option<f64>,
    /// What a light atom that goes over between heavy ones can add to any rate from an orbit.
    pub skew: Option<f64>,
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
    pub energies: Option<f64>,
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
    /// As in [`Evaluations`].
    pub engine_calls: Option<u64>,
    pub solver_force_requests: Option<u64>,
    pub hvps: u64,
    /// Those of `hvps` that an rgpot engine served as exact products.
    pub exact_hvps: Option<u64>,
    /// Whole Hessians of the rgpot engine, which are not among `hvps`.
    pub hessians: Option<u64>,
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
                    energies: Some(bar.energies),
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
                engine_calls: None,
                solver_force_requests: None,
                hvps: rate.hvps,
                exact_hvps: None,
                hessians: None,
            },
            refusal: None,
            other_pairs: rate.others.clone(),
            own: rate.own.clone().ok(),
            pair: Some(rate.pair.clone()),
        }
    }
}

/// See [`crate::RotationRate`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct RotationSummary {
    pub integrated: RotationIntegrated,
    pub gaussian: RotationGaussian,
    /// What the potential of the other modes softer than the barrier does to `ln κ` at
    /// the saddle. It is in the recommended bar where the integral starts from the
    /// plain rate, and not in the one of [`Self::integrated`].
    pub other_soft_modes: Option<f64>,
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
    pub energies: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RotationGaussian {
    /// `saddle`, `half-period` for the orbit turned by half a period, or
    /// `turned` for one turned by another angle.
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
                    energies: Some(bar.energies),
                },
            },
            gaussian: RotationGaussian {
                orbit: Some(match rate.gaussian_orbit {
                    RotationOrbit::Saddle => "saddle",
                    RotationOrbit::HalfPeriod => "half-period",
                    RotationOrbit::Turned => "turned",
                }),
                ln_kappa: Some(rate.gaussian),
                bar: Some(rate.gaussian_bar),
                morse_index: Some(1),
            },
            other_soft_modes: None,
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
                engine_calls: None,
                solver_force_requests: None,
                hvps: rate.hvps,
                exact_hvps: None,
                hessians: None,
            },
            refusal: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StoppingBar {
    pub total: Option<f64>,
    /// What the finite time steps of the determinant leave of its continuum
    /// limit. An estimate, not a bound.
    pub continuum_estimate: Option<f64>,
    /// The rest of the determinant's bar, so that the parts add up to `total`.
    pub determinant: Option<f64>,
    pub orbit: Option<f64>,
    pub roundoff: Option<f64>,
    pub symmetry: Option<f64>,
    /// Part of `determinant` that comes from interpolated Hessians. Absent
    /// with the direct determinant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interpolation: Option<f64>,
    /// Estimated error of `ln κ` from the orbit's own unstable mode: what it makes of
    /// the curvature that the time steps of the determinant leave out. Absent where it
    /// responds no more than the other modes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unstable_mode: Option<f64>,
    /// Estimated error of `ln κ` from products that are not the derivatives of the forces,
    /// and from what noisy forces leave of the distance to the saddle. `None`
    /// where it is not estimated.
    pub products: Option<f64>,
    /// Estimated error of the action from energies along the orbit, or between it
    /// and the saddle, that do not fit the gradients. Absent where it is less than one hundredth of the rest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energies: Option<f64>,
    /// Why the error in `products` is unknown although the surface has a way to
    /// measure it. Every bar of the row that would contain it is then `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub products_failure: Option<String>,
    /// Estimated error of `ln κ` from a jump of the force along the orbit or
    /// beside it, which the determinant does not see. Absent where none was
    /// found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_jump: Option<f64>,
    /// Why the search for a jump of the force ended without an answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_jump_refusal: Option<String>,
    /// What the softest direction across the orbit does to `ln κ` where the rate goes
    /// without it. Absent where [`RateRecord::recommended`] has a bar of its own for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soft_direction: Option<f64>,
    /// Estimated error of `ln κ` from forces that are not the derivatives of the energy.
    /// Absent where it is too small to count beside the target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_error: Option<f64>,
    /// Why the forces were not compared with the energy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_error_refusal: Option<String>,
    /// Whether `total` is at most the target. It can be more in a row that has
    /// a rate, because the target does not limit these errors:
    /// [`Self::unstable_mode`], [`Self::products`], [`Self::energies`], [`Self::force_jump`],
    /// [`Self::soft_direction`], [`Self::force_error`], that of noisy forces in the
    /// determinant, and that of the integral over a soft mode.
    pub target_met: Option<bool>,
    /// Why `total` is above the target.
    pub above_target: Option<String>,
    /// Typical error of one force component in hartree/bohr that jumps from one
    /// geometry to the next. Set where the search for an orbit measured it, or
    /// where a limit was lifted because `certified` was out of reach.
    pub force_noise: Option<f64>,
    /// The `force_noise` at which the accuracy that was asked for can be reached.
    /// Where that is the smaller one, the orbit has the smallest target that the
    /// noise allows.
    pub force_noise_allowed: Option<f64>,
    /// Whether the search of the row measured no noise, and these two come from the
    /// other orbits behind its uniform rate.
    #[serde(skip)]
    noise_of_neighbours: bool,
    /// Whether `orbit` is above its share of the target beside a corner of the surface.
    #[serde(skip)]
    at_corner: bool,
    /// What became of the row with a shorter step of the products, where the first one stays.
    #[serde(skip)]
    shorter_step: Option<String>,
}

impl StoppingBar {
    /// `total` keeps the parts that are known until [`RateRecord::forget_bars`].
    fn add_products(&mut self, error: ProductError) {
        self.total = self.total.map(|total| total + error.known());
        self.set_products(error);
    }

    /// Whether `products` would leave the bar above `limit` and be most of it.
    fn is_wide_from(&self, products: &ProductError, limit: f64) -> bool {
        let size = products.known();
        let rest = self.total.unwrap_or(0.0);
        size + rest > limit && size > rest
    }

    fn set_products(&mut self, error: ProductError) {
        (self.products, self.products_failure) = match error {
            ProductError::Estimate(size) => (size, None),
            ProductError::Unknown(reason) => (None, Some(reason)),
        };
    }

    fn product_error(&self) -> ProductError {
        match &self.products_failure {
            Some(reason) => ProductError::Unknown(reason.clone()),
            None => ProductError::Estimate(self.products),
        }
    }

    /// Add what [`jump_of_the_force`] found.
    fn add_force_jump(&mut self, jump: Jump) {
        self.total = self.total.map(|total| total + jump.known());
        self.set_force_jump(jump);
    }

    fn set_force_jump(&mut self, jump: Jump) {
        self.force_jump = jump.part;
        self.force_jump_refusal = jump.refusal;
        self.force_error = jump.error;
        self.force_error_refusal = jump.error_refusal;
    }

    /// The errors the solver did not know when it checked the target.
    fn added_after_the_check(&self) -> f64 {
        [
            self.unstable_mode,
            self.products,
            self.energies,
            self.force_jump,
            self.soft_direction,
            self.force_error,
        ]
        .into_iter()
        .flatten()
        .sum()
    }

    fn compare(&mut self, target: f64, formula: Option<RateFormula>, status: &str) {
        // `NoisyForces::mark` gave the reason, which the parts do not always show.
        if status == NOISE_LIMITED && self.above_target.is_some() {
            return;
        }
        let Some(total) = self.total else {
            return;
        };
        self.target_met = Some(total <= target && status != NOISE_LIMITED);
        // Noise that kept this orbit from the target is in the other parts of the bar too,
        // which shrink with it at best.
        let noise = self.force_noise.filter(|_| !self.noise_of_neighbours);
        if let Some((noise, allowed)) = noise.zip(self.force_noise_allowed.as_mut()) {
            if noise > *allowed {
                *allowed = allowed.min(noise * target / total);
            }
        }
        // The noise that limits a row has given its reason where it was found.
        if status != NOISE_LIMITED || self.above_target.is_none() {
            self.above_target = above_target(target, total, formula, self, status);
        }
    }
}

/// What the products and the place of the saddle leave uncertain in `ln κ`.
#[derive(Clone, Debug)]
enum ProductError {
    /// `None` where the surface has no estimate.
    Estimate(Option<f64>),
    /// Why the measurement failed.
    Unknown(String),
}

impl ProductError {
    fn known(&self) -> f64 {
        match self {
            Self::Estimate(size) => size.unwrap_or(0.0),
            Self::Unknown(_) => 0.0,
        }
    }
}

impl RateRecord {
    /// Take away the bars of all rates of the row where a part of them is
    /// unknown.
    fn forget_bars(&mut self) {
        if self.stopping_bar.products_failure.is_none() {
            return;
        }
        self.stopping_bar.total = None;
        if let Some(bend) = &mut self.bend {
            bend.integrated.bar.total = None;
            bend.integrated.bar.gaussian = None;
            bend.gaussian.bar = None;
        }
        if let Some(turn) = &mut self.internal_rotation {
            turn.integrated.bar.total = None;
            turn.integrated.bar.gaussian = None;
            turn.gaussian.bar = None;
        }
        if let Some(uniform) = &mut self.uniform {
            uniform.bar.total = None;
            uniform.bar.numerical = None;
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Evaluations {
    pub forces: u64,
    /// Calls that an rgpot engine answered one after the other. A batch is one
    /// call, however many geometries it holds.
    pub engine_calls: Option<u64>,
    pub solver_force_requests: Option<u64>,
    pub hvps: u64,
    /// Those of `hvps` that an rgpot engine served as exact products.
    pub exact_hvps: Option<u64>,
    /// Whole Hessians of the rgpot engine, which are not among `hvps`.
    pub hessians: Option<u64>,
    pub saddle_hvps: u64,
    pub orbit_hvps: u64,
    pub determinant_hvps: u64,
    /// Step in bohr of the differenced products, where the run had to take a
    /// shorter one than that of [`WorkflowReport::hvp`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hvp_step_bohr: Option<f64>,
    /// Points on the orbit where the Hessian was measured. Absent with the
    /// direct determinant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interpolation_nodes: Option<usize>,
    /// The values of `ln κ` on the way with `[surrogate]`, the accepted one last.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub surrogate_steps: Vec<crate::SurrogateStep>,
    /// The interpolated orbit search was given up and the direct one ran. The
    /// calls of both are in the counts above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub orbit_fallback: Option<String>,
    /// Why the interpolated determinant was given up for the direct one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub determinant_fallback: Option<String>,
    pub gpridge: Option<GpridgeStats>,
}

/// Every surface call of a row, without those of `[anharmonic]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TotalEvaluations {
    pub forces: u64,
    pub hvps: u64,
    pub hessians: Option<u64>,
    /// A gradient counts one, a product that is not a difference of `forces`
    /// two, and a whole Hessian one such product for each coordinate. `None`
    /// with gpridge, whose products come from the fit.
    pub gradient_equivalents: Option<u64>,
}

impl TotalEvaluations {
    /// The calls of `row` on a surface of `coordinates` coordinates. `surface` has
    /// all calls so far. A row without a plain rate does not say how its products
    /// were made.
    fn of_row(row: &RateRecord, coordinates: usize, surface: &SurfaceSnapshot) -> Option<Self> {
        if row_is_refused(row.status, row.refusal.is_some()) {
            return None;
        }
        let plain = &row.evaluations;
        // An engine counts the forces of its differenced products in `forces`.
        let engine = surface.force_calls.is_some();
        let exact = surface.exact_hvps.is_some_and(|exact| exact > 0);
        let bend = row.bend.as_ref().map(|bend| &bend.evaluations);
        let turn = (row.internal_rotation.as_ref()).map(|turn| &turn.evaluations);
        let integrals = bend.into_iter().chain(turn);
        let uniform = row.uniform.as_ref().map(|uniform| uniform.evaluations);
        let estimate = (row.bend_estimate.as_ref()).map(|estimate| estimate.evaluations);
        let straightening = (row.straightening.as_ref()).map(|bend| bend.evaluations);
        let resonance = (row.resonance.as_ref()).map(|check| check.evaluations);
        let direction = (row.soft_direction.as_ref()).map(|own| own.evaluations);
        let coupling = (row.path_coupling.as_ref()).map(|coupling| coupling.evaluations);
        let parts = std::iter::once((plain.forces, plain.hvps, plain.hessians))
            .chain(integrals.map(|calls| (calls.forces, calls.hvps, calls.hessians)))
            .chain(
                (uniform.into_iter().chain(estimate))
                    .chain(
                        straightening
                            .into_iter()
                            .chain(resonance)
                            .chain(direction)
                            .chain(coupling),
                    )
                    .map(|calls| (calls.forces, calls.hvps, calls.hessians)),
            );
        let mut total = Self::default();
        for (forces, hvps, hessians) in parts {
            total.forces += forces;
            total.hvps += hvps;
            if let Some(more) = hessians {
                total.hessians = Some(total.hessians.unwrap_or(0) + more);
            }
        }
        let products = if engine && !exact { 0 } else { total.hvps };
        let columns = total.hessians.unwrap_or(0) * coordinates as u64;
        total.gradient_equivalents =
            (plain.gpridge.is_none()).then(|| total.forces + 2 * (products + columns));
        Some(total)
    }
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
    /// [`ColdRate::meeting`]: above 1 where the orbit is about to meet another one.
    pub meeting: Option<f64>,
    /// Positions of all atoms in Angstrom where the orbit turns round, one row
    /// per atom. `None` for a surface that is not one of atoms.
    pub turning_points: Option<[Vec<[f64; 3]>; 2]>,
    /// The orbit itself, for `[rate_constant]`.
    #[serde(skip)]
    pub(crate) course: Option<Orbit>,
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
        // The parent of a bare file name is the empty path. A library joined to
        // it has no slash, and the loader looks for it in the system folders.
        let base = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if let Some(geometry) = &mut config.system.geometry {
            resolve_path(base, geometry);
        }
        match &mut config.pes {
            PesConfig::Eckart { .. } | PesConfig::Proton => {}
            PesConfig::Cbe { library } => resolve_path(base, library),
            PesConfig::Rgpot { engine, config, .. } => {
                resolve_path(base, engine);
                resolve_path(base, config);
            }
            PesConfig::Potlibc(potlibc) => {
                if let Some(library) = &mut potlibc.library {
                    resolve_path(base, library);
                }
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
        if let Some(settings) = &mut config.rate_constant {
            settings.resolve_paths(base);
        }
        if let Some(surrogate) = &mut config.surrogate {
            resolve_path(base, &mut surrogate.library);
        }
        let reactants = (config.anharmonic.iter_mut())
            .filter_map(|settings| settings.reactants.as_mut())
            .flatten();
        for path in reactants.filter_map(|reactant| reactant.geometry.as_mut()) {
            resolve_path(base, path);
        }
        if let Some(output) = &mut config.output {
            if let Some(path) = &mut output.path {
                if path != Path::new("-") {
                    resolve_path(base, path);
                }
            }
            if let Some(path) = &mut output.orbit_file {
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
        OracleConfig::Rgpot { engine, config, .. } => {
            resolve_path(base, engine);
            resolve_path(base, config);
        }
    }
}

pub(crate) fn resolve_path(base: &Path, path: &mut PathBuf) {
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
    orbit_file::check_request(config, command)?;
    if matches!(config.pes, PesConfig::Eckart { .. } | PesConfig::Proton) {
        validate_config(config, None)?;
    }
    let geometry = read_geometry(&config.system)?;
    check_geometry(config, command, geometry.as_ref())?;
    let _library = open_gpridge(config)?;
    let provenance = provenance();
    let mut report = WorkflowReport {
        schema_version: 1,
        command,
        system: config.system.name.clone(),
        strictness: config.strictness,
        target: target(config),
        kb_convention: config.kb_convention,
        pes: config.pes.kind().to_string(),
        hvp: None,
        geometry: config
            .system
            .geometry
            .as_ref()
            .map(|path| path.display().to_string()),
        charge: None,
        saddle: None,
        provenance,
        crossover: None,
        results: Vec::new(),
        bar_leaves_out: None,
        rate_constant: None,
        orbit_file: None,
    };
    run_surface(config, command, geometry.as_ref(), &mut report)
        .map_err(|error| Remedies::of(config, report.hvp).added_to_error(error))?;
    let target = report.target;
    for row in &mut report.results {
        row.stopping_bar.compare(target, row.formula, row.status);
    }
    crossover::mark_wide_bars(&mut report.results);
    soft_mode::mark(&mut report.results);
    crossover::mark_without_recommendation(config, command, &mut report.results);
    Remedies::of(config, report.hvp).add_to_report(&mut report);
    Ok(report)
}

/// The gpridge library of the run, opened before a surface so that a refused
/// one costs no call. The process opens it again, and this one keeps it loaded.
fn open_gpridge(config: &WorkflowConfig) -> Result<Option<libloading::Library>, SiError> {
    if let Some(surrogate) = &config.surrogate {
        return gpridge_abi::open(&surrogate.library, gpridge_abi::Uses::Hessians).map(Some);
    }
    match &config.pes {
        #[cfg(feature = "gpridge")]
        PesConfig::Gpridge { capi, .. } => {
            gpridge_abi::open(capi, gpridge_abi::Uses::Model).map(Some)
        }
        _ => Ok(None),
    }
}

fn run_surface(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: Option<&Geometry>,
    report: &mut WorkflowReport,
) -> Result<(), SiError> {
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
                    eckart_options(config),
                ) {
                    Ok(rate) => RateRecord {
                        temperature_k: temperature,
                        status: "ok",
                        recommended: None,
                        unsettled: None,
                        bend_left_out: None,
                        warning: None,
                        hidden_mode: None,
                        formula: Some(RateFormula::Gaussian),
                        ln_kappa: Some(rate.log_kappa),
                        stopping_bar: StoppingBar {
                            total: Some(rate.bar),
                            continuum_estimate: rate.continuum_estimate,
                            determinant: Some(determinant_rest(
                                rate.det_bar,
                                rate.continuum_estimate,
                            )),
                            orbit: Some(rate.orbit_bar),
                            roundoff: Some(rate.roundoff_bar),
                            symmetry: Some(rate.symmetry_bar),
                            unstable_mode: rate.unstable_bar,
                            products: Some(0.0),
                            ..StoppingBar::default()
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
                        uniform: None,
                        plain_refusal: None,
                        bend: None,
                        bend_estimate: None,
                        soft_direction: None,
                        straightening: None,
                        bend_average: None,
                        total_evaluations: None,
                        internal_rotation: None,
                        anharmonic: None,
                        resonance: None,
                        path_coupling: None,
                        heavy_ends: None,
                        refusal: None,
                        wall_seconds: started.elapsed().as_secs_f64(),
                        rate_constant: None,
                        reactant_level: None,
                        further_hill: None,
                    },
                    Err(error) => refused(temperature, error, started),
                };
                report.results.push(row);
            }
            let system = ColdSystem {
                masses: &[barrier.mass],
                x_ts: &[0.0],
                e_ts: barrier.barrier,
                molecule: false,
                periodic: false,
            };
            crossover::add_uniform(
                config,
                &mut barrier.clone(),
                &system,
                &saddle::Left::default(),
                || eckart_options(config),
                vec![],
                &[],
                &mut None,
                report,
                &mut |_| SurfaceSnapshot::default(),
            );
            if config.anharmonic.is_some() && command == WorkflowCommand::Rate {
                let mut barrier = barrier.clone();
                for row in &mut report.results {
                    let beta =
                        1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
                    let mut orbit = None;
                    // The closed form of the row has no orbit to hand out.
                    let _ = crate::cold::cold_ln_kappa_with_orbit(
                        &mut barrier,
                        &system,
                        beta,
                        eckart_options(config),
                        |coeff, k_count, map| {
                            orbit = Some(Orbit::new(coeff, k_count, map));
                            Ok(())
                        },
                    );
                    row.anharmonic =
                        anharmonic::of_path(config, &mut barrier, &system, row, orbit.as_ref());
                }
                anharmonic::near_crossover(
                    config,
                    &mut barrier,
                    &system,
                    || eckart_options(config),
                    report,
                    |_| None,
                );
                for row in &mut report.results {
                    let beta =
                        1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
                    anharmonic::finish(row, beta, &mut |_| Ok(Vec::new()));
                }
                anharmonic::charge(&mut report.results);
            }
            for row in &mut report.results {
                row.total_evaluations =
                    TotalEvaluations::of_row(row, 1, &SurfaceSnapshot::default());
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
                periodic_axes: [false; 3],
                fixed: vec![false; 2],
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
            run_generic(config, command, &proton, energy, &mut pes, report);
        }
        PesConfig::Cbe { library } => {
            let geometry = require_geometry(geometry, "CBE")?;
            crate::cbe::check_atoms(&geometry.symbols, &geometry.coordinates_bohr)?;
            let mut pes = CbePes::open(library)?;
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
            let softest = softest_hold(command_temperatures(config, command), &geometry.masses_au);
            check_translation(&config.system, geometry, softest, |x| {
                let point = pes.evaluate(x, 1, x.len(), 1);
                point
                    .gradient
                    .ok_or_else(|| SiError::runtime("CBE returned no gradient"))
            })?;
            run_generic(config, command, geometry, energy, &mut pes, report);
        }
        PesConfig::Rgpot {
            engine,
            config: engine_config,
            hvp,
            hvp_step_bohr,
            check_periodic_images,
            batch,
        } => {
            let geometry = require_geometry(geometry, "rgpot")?;
            let noise =
                (config.surrogate.as_ref()).map_or(0.0, |surrogate| surrogate.gradient_noise);
            let (mut pes, stats, source) = engine_gate(
                engine,
                engine_config,
                *hvp,
                *hvp_step_bohr,
                noise,
                *check_periodic_images,
                *batch,
                geometry,
            )?;
            report.hvp = Some(source);
            if config.determinant == crate::DeterminantRoute::Interpolated {
                use_whole_hessians(&mut pes, &stats)?;
            }
            if config.surrogate.is_some() {
                lock_engine(&stats)?.known = Some(HashMap::new());
            }
            let energy = pes.settled(&geometry.coordinates_bohr)?.0;
            let softest = softest_hold(command_temperatures(config, command), &geometry.masses_au);
            check_translation(&config.system, geometry, softest, |x| Ok(pes.one(x)?.1))?;
            run_generic_monitored(
                config,
                command,
                geometry,
                energy,
                &mut pes,
                report,
                |gate| engine_stats(gate, &stats),
                |system, beta, products, calls, free| {
                    let target = target(config);
                    engine_step_error(
                        &stats, source, system, beta, products, calls, target, free, noise,
                    )
                },
            );
        }
        PesConfig::Potlibc(potlibc) => {
            let opened = crate::potlibc::open_surface(
                potlibc,
                geometry.map(|geometry| crate::potlibc::Atoms {
                    symbols: &geometry.symbols,
                    coordinates_bohr: &geometry.coordinates_bohr,
                }),
            )?;
            let published;
            let geometry = match opened.reference {
                Some(reference) => {
                    report.geometry = Some(reference.origin);
                    published = Geometry {
                        masses_au: masses_au(
                            config.system.masses_amu.as_deref(),
                            reference.symbols.len(),
                            "potlibc",
                        )?,
                        symbols: reference.symbols,
                        fixed: vec![false; reference.coordinates_bohr.len()],
                        coordinates_bohr: reference.coordinates_bohr,
                        cell_angstrom: [0.0; 9],
                        periodic_axes: [false; 3],
                    };
                    Some(&published)
                }
                None => geometry,
            };
            check_geometry(config, command, geometry)?;
            let geometry = require_geometry(geometry, "potlibc")?;
            report.charge = Some(opened.charge);
            let (mut pes, surface) = (opened.gate, opened.handle);
            let energy = pes.one(&geometry.coordinates_bohr)?.0;
            let softest = softest_hold(command_temperatures(config, command), &geometry.masses_au);
            check_translation(&config.system, geometry, softest, |x| Ok(pes.one(x)?.1))?;
            run_generic_monitored(
                config,
                command,
                geometry,
                energy,
                &mut pes,
                report,
                move |gate| {
                    let latched = gate.take_failure();
                    SurfaceSnapshot {
                        changed_step: None,
                        other_steps: 0,
                        force_calls: Some(gate.calls()),
                        engine_calls: None,
                        exact_hvps: None,
                        hessians: None,
                        failure: surface
                            .take_failure()
                            .or(latched)
                            .map(|error| error.to_string()),
                        gp: None,
                    }
                },
                |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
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
                let geometry = require_geometry(geometry, "gpridge")?;
                let (mut oracle, oracle_stats, source) = build_oracle(oracle, geometry)?;
                report.hvp = source;
                let energy = oracle.saddle_energy(&geometry.coordinates_bohr)?;
                let softest =
                    softest_hold(command_temperatures(config, command), &geometry.masses_au);
                check_translation(&config.system, geometry, softest, |x| oracle.gradient(x))?;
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
                    crate::gpridge::GprModelConfig::solve_by_cholesky,
                )?;
                run_generic_monitored(
                    config,
                    command,
                    geometry,
                    energy,
                    &mut pes,
                    report,
                    move |gp| gpridge_stats(gp, &oracle_stats),
                    |_, _, _, _, _| Ok(ProductError::Estimate(None)),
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
    Ok(())
}

fn command_temperatures(config: &WorkflowConfig, command: WorkflowCommand) -> &[f64] {
    match command {
        WorkflowCommand::Orbit => &config.temperatures[..1],
        WorkflowCommand::Rate | WorkflowCommand::Scan => &config.temperatures,
    }
}

fn certify_options(config: &WorkflowConfig) -> CertifyOptions {
    CertifyOptions {
        strict: config.strictness == Strictness::Certified,
        jacobi_flow: false,
        feast_hill: false,
    }
}

/// See [`WorkflowConfig::target`].
fn target(config: &WorkflowConfig) -> f64 {
    config.target.unwrap_or(if config.surrogate.is_some() {
        SURROGATE_TARGET
    } else {
        crate::hill::LN_KAPPA_CERTIFICATION_BAR
    })
}

fn validate_target(config: &WorkflowConfig) -> Result<(), SiError> {
    let Some(target) = config.target else {
        return Ok(());
    };
    if !(target > 0.0 && target <= LARGEST_TARGET) {
        return Err(SiError::value(format!(
            "target is an error of ln kappa: give a number above 0 and up to {LARGEST_TARGET}"
        )));
    }
    if config.strictness == Strictness::Certified {
        return Err(SiError::value(
            "strictness = \"certified\" has its own tighter tolerances and takes no target",
        ));
    }
    Ok(())
}

fn eckart_options(config: &WorkflowConfig) -> ColdOptions<'static> {
    ColdOptions {
        certify: certify_options(config),
        ln_kappa_target: target(config),
        ..ColdOptions::default()
    }
}

fn effective_temperature(config: &WorkflowConfig, temperature: f64) -> f64 {
    match config.kb_convention {
        KbConvention::Codata2018 => temperature,
        KbConvention::PreCodata => crate::spectral::pre_codata_kelvin(temperature),
    }
}

/// The Eckart barrier and the surrogate have routes of their own.
fn has_interpolated_routes(pes: &PesConfig) -> bool {
    !matches!(pes, PesConfig::Eckart { .. } | PesConfig::Gpridge { .. })
}

fn orbit_route(config: &WorkflowConfig) -> OrbitRoute {
    config.orbit.unwrap_or(
        if config.strictness == Strictness::Production && has_interpolated_routes(&config.pes) {
            OrbitRoute::Interpolated
        } else {
            OrbitRoute::Direct
        },
    )
}

/// `certified` keeps the direct routes: the interpolation of the determinant is
/// judged by an estimate, and the interpolated search was not tried at the
/// tighter residual.
fn validate_interpolation(config: &WorkflowConfig) -> Result<(), SiError> {
    for (key, asked) in [
        ("orbit", config.orbit == Some(OrbitRoute::Interpolated)),
        (
            "determinant",
            config.determinant == crate::DeterminantRoute::Interpolated,
        ),
    ] {
        if asked && config.strictness == Strictness::Certified {
            return Err(SiError::value(format!(
                "{key} = \"interpolated\" needs strictness = \"production\""
            )));
        }
        if asked && !has_interpolated_routes(&config.pes) {
            return Err(SiError::value(format!(
                "{key} = \"interpolated\" needs a proton, cbe, rgpot or potlibc surface"
            )));
        }
    }
    Ok(())
}

/// The process is one of an isolated molecule, and its rate stands beside no
/// other: the other rates ask the surface for far more than it saves.
fn validate_surrogate(config: &WorkflowConfig) -> Result<(), SiError> {
    if config.surrogate.is_none() {
        return Ok(());
    }
    let refuse = |what: &str| Err(SiError::value(format!("[surrogate] {what}")));
    if !config.system.molecule || !surface_takes_bend(&config.pes) {
        return refuse("needs system.molecule = true and a cbe, rgpot or potlibc surface");
    }
    if config.strictness == Strictness::Certified {
        return refuse("needs strictness = \"production\": its error is an estimate");
    }
    if config.route == RateRoute::Uniform
        || config.orbit.is_some()
        || config.determinant != crate::DeterminantRoute::Direct
    {
        return refuse("takes no route, orbit or determinant setting");
    }
    if config.uniform == Some(true)
        || config.bend_integral == Some(true)
        || config.direction_integral == Some(true)
        || config.internal_rotation.is_some()
        || config.anharmonic.is_some()
    {
        return refuse(
            "cannot be combined with uniform, bend_integral, direction_integral, \
             internal_rotation or anharmonic",
        );
    }
    Ok(())
}

/// Everything that is refused before a surface is asked for a rate. potlibc can
/// give the geometry after this has run without one, and it then runs again.
fn check_geometry(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: Option<&Geometry>,
) -> Result<(), SiError> {
    if let Some(geometry) = geometry.filter(|_| config.orbit_file(command).is_some()) {
        orbit_file::check_masses(&orbit_atoms(config, geometry))?;
    }
    validate_config(config, geometry)
}

fn validate_config(config: &WorkflowConfig, geometry: Option<&Geometry>) -> Result<(), SiError> {
    if let Some(settings) = &config.rate_constant {
        settings.validate(config, geometry)?;
    }
    reactant_level::validate(config)?;
    further_hill::validate(config)?;
    validate_target(config)?;
    soft_direction::validate(config)?;
    anharmonic::validate(config, geometry)?;
    validate_interpolation(config)?;
    uniform::validate(config)?;
    validate_surrogate(config)?;
    let analytic = matches!(config.pes, PesConfig::Eckart { .. } | PesConfig::Proton);
    if config.bend_integral == Some(true) && !surface_takes_bend(&config.pes) {
        return Err(SiError::value(
            "bend_integral needs a molecule on a cbe, rgpot or potlibc surface",
        ));
    }
    if config.returns_by_trajectories
        && !(surface_takes_bend(&config.pes) && crossover::is_asked(config))
    {
        return Err(SiError::value(
            "returns_by_trajectories needs a cbe, rgpot or potlibc surface and the uniform rate",
        ));
    }
    if config.internal_rotation.is_some() {
        if !matches!(
            config.pes,
            PesConfig::Cbe { .. } | PesConfig::Rgpot { .. } | PesConfig::Potlibc(_)
        ) || !config.system.molecule
        {
            return Err(SiError::value(
                "internal_rotation needs a molecule on a cbe, rgpot or potlibc surface",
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
            || config.system.periodic
        {
            return Err(SiError::value(
                "analytic toy systems must omit system.geometry and system.masses_amu and set system.molecule = false and system.periodic = false",
            ));
        }
        return Ok(());
    }
    if geometry.is_none() && matches!(config.pes, PesConfig::Potlibc(_)) {
        return Ok(());
    }
    let geometry = require_geometry(geometry, config.pes.kind())?;
    if geometry.coordinates_bohr.is_empty()
        || geometry.coordinates_bohr.len() != geometry.masses_au.len()
    {
        return Err(SiError::value("geometry coordinates and masses disagree"));
    }
    if free_coordinates(&config.system, geometry).is_some_and(|free| free.masses().is_empty()) {
        return Err(SiError::value(
            "the CON file fixes every coordinate that a rate depends on, so nothing is left to move",
        ));
    }
    if config.system.periodic {
        if config.system.molecule {
            return Err(SiError::value(
                "system.molecule and system.periodic exclude each other: a periodic system does not turn freely",
            ));
        }
        match geometry.periodic_axes.iter().filter(|axis| **axis).count() {
            0 => return Err(SiError::value(
                "system.periodic = true, but the geometry repeats along no axis: an XYZ file has no cell, and the pbc metadata of a CON file can leave every axis open; use system.molecule for a free molecule",
            )),
            // Fixed atoms can hold the rotation, which `check_held` finds out.
            1 if !geometry.has_fixed() => return Err(SiError::value(
                "system.periodic = true removes no rotation, and a system that is periodic along one axis turns freely about it",
            )),
            _ => {}
        }
    }
    Ok(())
}

fn orbit_atoms<'a>(config: &'a WorkflowConfig, geometry: &'a Geometry) -> OrbitAtoms<'a> {
    OrbitAtoms {
        symbols: &geometry.symbols,
        masses_au: &geometry.masses_au,
        fixed: &geometry.fixed,
        source: config.system.geometry.as_deref(),
    }
}

/// Force constant of the weakest hold of the whole system that matters at the
/// lowest of the temperatures. A crossover there has a barrier with the
/// frequency `2π k T`, and a hold far below it does not differ from none.
fn softest_hold(temperatures: &[f64], masses_au: &[f64]) -> f64 {
    const SHARE: f64 = 1e-3;
    let lowest = temperatures.iter().copied().fold(f64::INFINITY, f64::min);
    let total: f64 = masses_au.iter().step_by(3).sum();
    SHARE * total * (std::f64::consts::TAU * KB_HARTREE * lowest).powi(2)
}

/// Hold `system.periodic` against the surface: free translations must be left
/// out of the rate, and the vibrations of a held system must stay in it.
/// `softest` is that of [`translation`].
fn check_translation(
    system: &SystemConfig,
    geometry: &Geometry,
    softest: f64,
    mut gradient: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<(), SiError> {
    if geometry.has_fixed() {
        check_repeats(system, geometry, &mut gradient)?;
        return check_held(system, geometry, gradient);
    }
    if system.molecule {
        return Ok(());
    }
    match (
        translation(&geometry.coordinates_bohr, softest, &mut gradient)?,
        system.periodic,
    ) {
        (Translation::Free, false) => Err(SiError::value(
            "the forces do not change when all atoms move together, so nothing holds the system in place; set system.periodic = true for a periodic system or system.molecule = true for a free molecule",
        )),
        (Translation::Held, true) => Err(SiError::value(
            "system.periodic = true, but the forces change when all atoms move together, so something holds the system in place; set system.periodic = false",
        )),
        _ => check_repeats(system, geometry, gradient),
    }
}

/// Refuse a periodic system on a surface that takes its atoms as they are: it
/// would give the rate of isolated atoms.
fn check_repeats(
    system: &SystemConfig,
    geometry: &Geometry,
    gradient: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<(), SiError> {
    if system.periodic
        && !repeats_atoms(
            &geometry.coordinates_bohr,
            &geometry.cell_angstrom,
            geometry.periodic_axes,
            gradient,
        )?
    {
        return Err(SiError::value(
            "system.periodic = true, but the forces change when some atoms move by a lattice vector, so the surface does not repeat the atoms and the rate would be that of isolated ones",
        ));
    }
    Ok(())
}

/// Hold the flags of the system against what its fixed coordinates leave free. A
/// translation is left out of the rate when it is free and refused when nothing
/// says so. A free rotation is refused: its factor in the rate is missing.
fn check_held(
    system: &SystemConfig,
    geometry: &Geometry,
    mut gradient: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<(), SiError> {
    // Shares of the change under a motion of neighbours against each other. The
    // rounding of a surface in single precision is below the first. Above the
    // second a translation counts as a vibration, as in `pbc::translation`.
    const FREE: f64 = 1e-4;
    const HELD: f64 = 1e-2;
    let open = FreeCoordinates::open_axes(&geometry.fixed);
    let names: Vec<_> = (0..3)
        .filter(|&axis| open[axis])
        .map(|axis| ["x", "y", "z"][axis])
        .collect();
    let along = names.join(", ");
    let without = |centred: [bool; 3]| {
        FreeCoordinates::new(
            &geometry.coordinates_bohr,
            &geometry.masses_au,
            &geometry.fixed,
            centred,
        )
    };
    let all = without([false; 3]);
    let free = without(open);
    if !names.is_empty() {
        let translations: Vec<_> = (0..3)
            .filter(|&axis| open[axis])
            .map(|axis| all.translation(axis))
            .collect();
        let (least, most) = changes_of_the_gradient(&all, &translations, &mut gradient)?;
        if !(system.periodic || system.molecule) && least <= FREE {
            return Err(SiError::value(format!(
                "no coordinate along {along} is fixed, and the forces do not change when all atoms move together along {along}, so nothing holds the system there; set system.periodic = true for a periodic system or system.molecule = true for a molecule, or fix a coordinate"
            )));
        }
        if (system.periodic || system.molecule) && most > HELD {
            let key = if system.periodic {
                "periodic"
            } else {
                "molecule"
            };
            return Err(SiError::value(format!(
                "system.{key} = true, and no coordinate along {along} is fixed, but the forces change when all atoms move together along {along}, so something else holds the system there; set system.{key} = false"
            )));
        }
    }
    let turns = free.rigid_motions()?;
    if !turns.is_empty() {
        let (least, _) = changes_of_the_gradient(&free, &turns, &mut gradient)?;
        if least <= FREE {
            return Err(SiError::value(
                "the fixed coordinates let the system turn as a whole without a change of the forces, and the rate with such a rotation is not supported; fix more coordinates, such as three atoms that are not on one line",
            ));
        }
    }
    Ok(())
}

/// The coordinates that the solver moves, when that is not all of them.
fn free_coordinates(system: &SystemConfig, geometry: &Geometry) -> Option<FreeCoordinates> {
    let declared = system.periodic || system.molecule;
    geometry.has_fixed().then(|| {
        FreeCoordinates::new(
            &geometry.coordinates_bohr,
            &geometry.masses_au,
            &geometry.fixed,
            FreeCoordinates::open_axes(&geometry.fixed).map(|open| open && declared),
        )
    })
}

fn require_geometry<'a>(
    geometry: Option<&'a Geometry>,
    surface: &str,
) -> Result<&'a Geometry, SiError> {
    geometry.ok_or_else(|| SiError::value(format!("{surface} requires system.geometry")))
}

fn run_generic<P: Pes + Send>(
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
        |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
    );
}

/// The rate from the process of `[surrogate]`.
#[allow(clippy::too_many_arguments)]
fn surrogate_rate<P: Pes>(
    config: &WorkflowConfig,
    geometry: &Geometry,
    free: Option<&FreeCoordinates>,
    hvp: Option<HvpSource>,
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    saddle: Option<&crate::surrogate::Point>,
    found_orbit: impl FnMut(&[f64], usize, crate::ChirpMap) -> Result<(), SiError>,
    products: impl FnMut(&MeasuredAlong<'_>, f64) -> Result<Option<f64>, SiError>,
) -> Result<crate::SurrogateRate, SiError> {
    let Some(surrogate) = config.surrogate.as_ref().filter(|_| free.is_none()) else {
        return Err(SiError::value(
            "[surrogate] needs a molecule without fixed atoms",
        ));
    };
    let mut elements: Vec<&str> = Vec::new();
    let atom_types: Vec<i32> = geometry
        .symbols
        .iter()
        .map(|symbol| {
            let known = elements.iter().position(|element| element == symbol);
            known.unwrap_or_else(|| {
                elements.push(symbol);
                elements.len() - 1
            }) as i32
        })
        .collect();
    crate::surrogate::surrogate_with_orbit(
        pes,
        system,
        beta,
        crate::SurrogateOptions {
            library: &surrogate.library,
            atom_types: &atom_types,
            target: target(config),
            noise: crate::Noise {
                energy: surrogate.energy_noise,
                gradient: surrogate.gradient_noise,
                hessian: surrogate.gradient_noise * hvp.map_or(0.0, HvpSource::noise_of_a_product),
            },
        },
        saddle,
        found_orbit,
        products,
    )
}

/// Share of a row's Hessian-vector products that the Hessians along the orbit
/// may add once a jump of the force is found.
const FORCE_JUMP_SHARE: f64 = 0.03;

/// Error of `ln κ` from a jump of the force and from forces that do not fit the energy, and
/// the calls that it took to find them.
#[derive(Clone, Debug, Default)]
struct Jump {
    part: Option<f64>,
    refusal: Option<String>,
    error: Option<f64>,
    error_refusal: Option<String>,
    forces: u64,
    products: u64,
}

impl Jump {
    fn known(&self) -> f64 {
        self.part.unwrap_or(0.0) + self.error.unwrap_or(0.0)
    }

    /// Add the errors of the orbit in the row to the rate integrated over the bend.
    fn add_to_bend(&self, products: &ProductError, bend: &mut BendRate) {
        let error = products.known() + self.known();
        bend.gaussian.bar += error;
        bend.bar.gaussian += error;
    }

    /// Add the errors of the turned orbit to the rate integrated over the rotation.
    fn add_to_turn(&self, products: &ProductError, turn: &mut RotationRate) {
        let error = products.known() + self.known();
        turn.gaussian_bar += error;
        turn.bar.gaussian += error;
    }
}

/// Look for a jump of the force where the fluctuations of `orbit` reach, and compare the
/// forces with the energy. `calls` are the forces and the products of the row. The
/// rate does not rest on the geometries that this asks for, so a surface that
/// fails there leaves it as it is.
fn jump_of_the_force<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    (forces, products): (u64, u64),
    target: f64,
    saddle: &mut Option<Vec<f64>>,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) -> (Jump, SurfaceSnapshot) {
    let budget = (FORCE_JUMP_SHARE * products as f64) as u64;
    let (found, calls) =
        crate::force_jump::ln_kappa_force_jump(pes, system, beta, orbit, budget, saddle);
    let mut after = monitor(pes);
    let found = match after.failure.take() {
        Some(reason) => Err(SiError::runtime(reason)),
        None => found,
    };
    let mut jump = Jump {
        part: (found.as_ref().ok()).copied().filter(|part| *part > 0.0),
        refusal: found.err().map(|error| error.to_string()),
        forces: calls.forces,
        products: calls.products,
        ..Jump::default()
    };
    if let Some(hessian) = saddle {
        let row = forces + products;
        let (found, forces) = crate::force_error::ln_kappa_force_error(
            pes, system, beta, orbit, row, target, hessian,
        );
        after = monitor(pes);
        let found = match after.failure.take() {
            Some(reason) => Err(SiError::runtime(reason)),
            None => found,
        };
        jump.forces += forces;
        jump.error = (found.as_ref().ok()).copied().filter(|part| *part > 0.0);
        jump.error_refusal = found.err().map(|error| error.to_string());
    } else {
        jump.error_refusal = jump.refusal.clone();
    }
    (jump, after)
}

impl RateRecord {
    /// Add the calls of the search for a jump to those of the orbit. The calls of an engine
    /// may stand in place of the gradients already.
    fn count_jump(&mut self, jump: &Jump) {
        let counts = &mut self.evaluations;
        if let Some(asked) = counts.solver_force_requests.take() {
            counts.forces = asked;
        }
        counts.forces += jump.forces;
        counts.hvps += jump.products;
        counts.determinant_hvps += jump.products;
    }
}

/// Add the calls of the search for a jump to those of the orbit's rate.
fn count_jump(rate: &mut ColdRate, jump: &Jump) {
    rate.forces += jump.forces;
    rate.hvps += jump.products;
    rate.det_hvps += jump.products;
}

fn calls_between(before: &SurfaceSnapshot, after: &SurfaceSnapshot) -> u64 {
    before
        .force_calls
        .zip(after.force_calls)
        .map_or(0, |(before, after)| after - before)
}

/// Exact products between two snapshots. The comparison of products and forces takes them, and
/// no count of the rate has them.
fn exact_between(before: &SurfaceSnapshot, after: &SurfaceSnapshot) -> u64 {
    before
        .exact_hvps
        .zip(after.exact_hvps)
        .map_or(0, |(before, after)| after - before)
}

#[derive(Clone, Debug, Default)]
struct SurfaceSnapshot {
    force_calls: Option<u64>,
    engine_calls: Option<u64>,
    exact_hvps: Option<u64>,
    hessians: Option<u64>,
    failure: Option<String>,
    gp: Option<GpridgeStats>,
    /// Step in bohr of the differenced products, where the run took another than the default.
    changed_step: Option<f64>,
    /// Differenced products that needed another step than the rest.
    other_steps: u64,
}

#[allow(clippy::too_many_arguments)]
fn run_generic_monitored<P: Pes + Send>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    saddle_energy: f64,
    pes: &mut P,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
    step_error: impl FnMut(
        &ColdSystem<'_>,
        f64,
        Differenced<'_>,
        u64,
        Option<&FreeCoordinates>,
    ) -> Result<ProductError, SiError>,
) {
    let before = monitor(pes);
    let mut step = before.changed_step;
    let (found, after) = loop {
        let found = match &before.failure {
            Some(reason) => Err(SiError::runtime(reason.clone())),
            None => settle(config, command, geometry, saddle_energy, pes, report),
        };
        let after = monitor(pes);
        if found.is_ok() || after.changed_step == step {
            break (found, after);
        }
        step = after.changed_step;
    };
    let (settled, saddle_energy, left) = match found {
        Ok(found) => found,
        Err(error) => {
            // A failed engine call answers with zeros and explains more.
            let reason = after.failure;
            for &temperature in command_temperatures(config, command) {
                let error = (reason.as_ref())
                    .map_or_else(|| error.clone(), |reason| SiError::runtime(reason.clone()));
                (report.results).push(refused(temperature, error, Instant::now()));
            }
            return;
        }
    };
    if let (Some(saddle), Some(_)) = (&mut report.saddle, after.force_calls) {
        saddle.forces = calls_between(&before, &after);
    }
    // The calls so far that `report.saddle` does not have: the energy that
    // `execute` asked for, and the look at a file that is the saddle already.
    let searched = report.saddle.as_ref().map(|saddle| saddle.forces);
    let asked = (after.force_calls).map_or_else(
        || 1 + u64::from(searched.is_none()),
        |calls| calls - searched.unwrap_or(0),
    );
    let geometry = settled.as_ref().unwrap_or(geometry);
    let atoms = orbit_atoms(config, geometry);
    let free = free_coordinates(&config.system, geometry);
    let sides = match &free {
        None => run_rows(
            config,
            command,
            geometry,
            None,
            saddle_energy,
            asked,
            &left,
            pes,
            report,
            &mut monitor,
            step_error,
            |pes: &mut P, kelvin, orbit: &CosineOrbit<'_>| {
                OrbitFile::sample(pes, &atoms, saddle_energy, kelvin, orbit)
            },
        ),
        Some(free) => run_rows(
            config,
            command,
            geometry,
            Some(free),
            saddle_energy,
            asked,
            &left,
            &mut FreeSurface { surface: pes, free },
            report,
            |pes: &mut FreeSurface<'_, P>| monitor(pes.surface),
            step_error,
            // The file has all atoms, and the forces on the fixed ones.
            |pes: &mut FreeSurface<'_, P>, kelvin, orbit: &CosineOrbit<'_>| {
                let whole = CosineOrbit {
                    coeff: &free.series(orbit.coeff),
                    ..*orbit
                };
                OrbitFile::sample(pes.surface, &atoms, saddle_energy, kelvin, &whole)
            },
        ),
    };
    anharmonic::attach(config, command, geometry, pes, report, |pes| {
        monitor(pes).failure
    });
    let coordinates = geometry.coordinates_bohr.len();
    if crossover::has_modes_across(&config.system, coordinates, free.as_ref()) {
        anharmonic::warn_in_the_cold(&mut report.results);
        let corrected =
            |row: &RateRecord| (row.anharmonic.as_ref()).is_some_and(|own| own.is_known());
        if report.results.iter().any(corrected) {
            report.bar_leaves_out = Some(
                "the anharmonicity of the modes across the path, other than how their zero-point \
                 energy moves the path, what the ones softer than the barrier do at the \
                 saddle, and how far a soft bend moves the recommended rate. The first-order \
                 correction estimates it, and the bar of recommended is at least as large as that, \
                 except on a bend-averaged row",
            );
        } else if (report.results.iter()).any(|row| crossover::best(row).is_some()) {
            report.bar_leaves_out = Some(
                "the anharmonicity of the modes across the path, other than how their zero-point \
                 energy moves the path, what the ones softer than the barrier do at the \
                 saddle, and how far a soft bend moves the recommended rate. For a molecule the \
                 table [anharmonic] estimates it with the rate command",
            );
        }
    }
    let mut step = monitor(pes).changed_step;
    let reaction = loop {
        let reaction = rate_constant::solve(
            config,
            command,
            geometry,
            saddle_energy,
            pes,
            report,
            |pes| monitor(pes).failure,
        );
        let changed_step = monitor(pes).changed_step;
        if changed_step == step {
            break reaction;
        }
        step = changed_step;
    };
    let found = reaction.as_ref().and_then(|solved| solved.as_ref().ok());
    if let Some(reaction) = found {
        reaction.settle_counts(config, geometry, &mut report.results);
    }
    let given = |energy| reactant_level::Level::of_reactants(energy, 0.0);
    let known = (config.reactant_level_hartree.map(given))
        .or_else(|| found.map(|reaction| reaction.lowest_level(saddle_energy)));
    let level = reactant_level::highest(known, sides);
    if let Some(level) = level {
        let system = cold_system(config, geometry, free.as_ref(), saddle_energy);
        match &free {
            None => reactant_level::cut(config, pes, &system, level, report, &mut monitor),
            Some(free) => reactant_level::cut(
                config,
                &mut FreeSurface { surface: pes, free },
                &system,
                level,
                report,
                |pes| monitor(pes.surface),
            ),
        }
    }
    reactant_level::name_unknown_side(config, known.is_some(), &mut report.results);
    resonance::charge(report);
    coupling::charge(report);
    meeting::mark(&mut report.results);
    anharmonic::charge(&mut report.results);
    heavy_ends::charge(config, geometry, free.as_ref(), pes, report, |pes| {
        monitor(pes).failure
    });
    let reactant = (found.zip(config.rate_constant.as_ref()))
        .and_then(|(reaction, settings)| reaction.one_reactant(settings));
    let system = cold_system(config, geometry, free.as_ref(), saddle_energy);
    match &free {
        None => further_hill::attach(
            config,
            geometry,
            pes,
            &system,
            None,
            reactant.as_deref(),
            report,
            &mut monitor,
        ),
        Some(free) => further_hill::attach(
            config,
            geometry,
            &mut FreeSurface { surface: pes, free },
            &system,
            Some(free),
            reactant.as_deref(),
            report,
            |pes| monitor(pes.surface),
        ),
    }
    if let Some(reaction) = reaction {
        rate_constant::attach(config, geometry, &left, reaction, pes, report, |pes| {
            monitor(pes).failure
        });
    }
    if config.system.molecule && !config.system.periodic && free.is_none() {
        let saddle = [("the saddle", &geometry.coordinates_bohr[..])];
        if let Some(text) = line::warning(&saddle) {
            report.results.iter_mut().for_each(|row| row.warn(&text));
        }
    }
}

/// The translations that fixed coordinates leave free are taken out of the free
/// ones already, and no rotation is left.
fn cold_system<'a>(
    config: &WorkflowConfig,
    geometry: &'a Geometry,
    free: Option<&'a FreeCoordinates>,
    saddle_energy: f64,
) -> ColdSystem<'a> {
    let moves = |flag: bool| flag && free.is_none();
    ColdSystem {
        masses: free.map_or(&geometry.masses_au, |free| free.masses()),
        x_ts: free.map_or(&geometry.coordinates_bohr, |free| free.start()),
        e_ts: saddle_energy,
        molecule: moves(config.system.molecule),
        periodic: moves(config.system.periodic),
    }
}

/// The geometry of the saddle where the file misses it, the energy there, and
/// what the noise of the forces leaves uncertain about it.
fn settle<P: Pes>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    energy: f64,
    pes: &mut P,
    report: &mut WorkflowReport,
) -> Result<(Option<Geometry>, f64, saddle::Left), SiError> {
    // The surrogate is an expansion about the geometry of the file.
    if config.pes.kind() == "gpridge" {
        return Ok((None, energy, saddle::Left::default()));
    }
    let given = &geometry.coordinates_bohr;
    let system = &config.system;
    let temperatures = command_temperatures(config, command).iter();
    let lowest = temperatures.fold(f64::INFINITY, |a, t| {
        a.min(effective_temperature(config, *t))
    });
    let slowest = std::f64::consts::TAU * KB_DEFAULT * lowest;
    let (found, left) = match free_coordinates(system, geometry) {
        None => {
            let (molecule, periodic) = (system.molecule, system.periodic);
            let masses = &geometry.masses_au;
            let noise = (config.surrogate.as_ref()).map_or(0.0, |known| known.gradient_noise);
            let search = saddle::locate(
                Target::Saddle,
                pes,
                given,
                masses,
                molecule,
                periodic,
                None,
                slowest,
                noise,
            )?;
            let point = |saddle: saddle::Found| (saddle.x.clone(), saddle);
            (search.found.map(point), search.left)
        }
        Some(free) => {
            let mut surface = FreeSurface {
                surface: pes,
                free: &free,
            };
            let (start, masses) = (free.start(), free.masses());
            let kept = Some(&free);
            let search = saddle::locate(
                Target::Saddle,
                &mut surface,
                start,
                masses,
                false,
                false,
                kept,
                slowest,
                0.0,
            )?;
            let point = |saddle: saddle::Found| (free.point(&saddle.x), saddle);
            (search.found.map(point), search.left)
        }
    };
    let Some((x, saddle)) = found else {
        return Ok((None, energy, left));
    };
    report.saddle = Some(saddle.shift(&x, given, energy));
    let mut settled = geometry.clone();
    settled.coordinates_bohr = x;
    Ok((Some(settled), saddle.energy, left))
}

/// A certified rate whose bar is wide from the step of the products, while the row looks for a
/// narrower one with a shorter step.
struct Kept {
    record: RateRecord,
    solved: Option<ColdRate>,
    orbit: Orbit,
    step: Option<f64>,
    file: Option<OrbitFile>,
}

/// The rows of a surface in the coordinates that the solver moves. `sample`
/// makes the orbit file at a temperature in kelvin and counts its gradients.
#[allow(clippy::too_many_arguments)]
fn run_rows<P: Pes>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    free: Option<&FreeCoordinates>,
    saddle_energy: f64,
    asked: u64,
    left: &saddle::Left,
    pes: &mut P,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
    mut step_error: impl FnMut(
        &ColdSystem<'_>,
        f64,
        Differenced<'_>,
        u64,
        Option<&FreeCoordinates>,
    ) -> Result<ProductError, SiError>,
    sample: impl Fn(&mut P, f64, &CosineOrbit<'_>) -> Result<(OrbitFile, u64), SiError>,
) -> Option<resonance::Sides> {
    // The noise that shows in the products also leaves the saddle uncertain.
    let mut step_error =
        |system: &ColdSystem<'_>, beta: f64, products: Differenced<'_>, calls: u64, free| {
            let left = left.error(beta)?;
            Ok::<_, SiError>(match step_error(system, beta, products, calls, free)? {
                ProductError::Estimate(error) => ProductError::Estimate(
                    error
                        .map(|error| error + left)
                        .or((left > 0.0).then_some(left)),
                ),
                unknown => unknown,
            })
        };
    let writes_orbit = config.orbit_file(command).is_some();
    let turning = |orbit: Option<&Orbit>| orbit.and_then(|orbit| turning_points(orbit, free));
    let mut previous = monitor(pes);
    if let Some(reason) = previous.failure.as_deref() {
        for &temperature in command_temperatures(config, command) {
            report.results.push(refused(
                temperature,
                SiError::runtime(reason),
                Instant::now(),
            ));
        }
        return None;
    }
    let system = cold_system(config, geometry, free, saddle_energy);
    let noise = match config.strictness {
        Strictness::Certified => crate::saddle_noise::measure(pes, &system),
        Strictness::Production => Ok(None),
    }
    .unwrap_or_else(|error| {
        eprintln!(
            "spectral-instanton: the noise of the forces was not measured at the saddle: {error}"
        );
        None
    });
    let source = report.hvp;
    let remedies = Remedies::of(config, source);
    let mut orbit_limit: Vec<Option<ForceNoise>> = Vec::new();
    let differences = source.is_some_and(|source| source.noise_per_force().is_some());
    let mut limited: Vec<Option<NoisyForces>> = Vec::new();
    let mut lost_to_noise = Vec::new();
    let mut orbits = Vec::new();
    let mut coupled = Vec::new();
    let mut straight = Vec::new();
    let mut across = Vec::new();
    let mut near_a_line = Vec::new();
    // `execute` asked for the energy at the saddle before this loop. The first
    // accepted row counts it on the uniform route, and with `[surrogate]` it
    // counts every call before the loop that the search did not report.
    let mut saddle_calls = if config.surrogate.is_some() {
        asked
    } else {
        u64::from(config.route == RateRoute::Uniform)
    };
    // The same for the products of a file that is the saddle already.
    let mut saddle_products = if config.surrogate.is_some() && report.saddle.is_none() {
        left.products
    } else {
        0
    };
    // The step of the products that `left` holds.
    let saddle_step = previous.changed_step;
    let mut saddle_hessian = None;
    let temperatures = command_temperatures(config, command);
    let asked = config;
    // Start and calls before a row that starts again with a shorter step.
    let mut again: Option<(Instant, SurfaceSnapshot)> = None;
    // The orbit of a certified row that starts again. A step of the products does
    // not move it.
    let mut known: Option<NearOrbit> = None;
    // Its rate from before the shorter step.
    let mut kept: Option<Kept> = None;
    // The first rate of a row that starts again because its step alone misses the target.
    let mut first_rate: Option<FirstRate> = None;
    // Whether the row looks for another orbit than the one that no integral took.
    let mut searches = false;
    // Whether a determinant of the row did not settle. Products with a shorter step have more
    // noise, so what they are refused for need not be the first cause.
    let mut did_not_settle = false;
    while let Some(&temperature) = temperatures.get(report.results.len()) {
        if again.is_none() {
            known = None;
            kept = None;
            did_not_settle = false;
        }
        let (started, first) = again
            .take()
            .unwrap_or_else(|| (Instant::now(), previous.clone()));
        let mut changed_step = previous.changed_step;
        let other_steps = previous.other_steps;
        previous = first.clone();
        let effective = effective_temperature(config, temperature);
        let beta = 1.0 / (KB_DEFAULT * effective);
        let mut too_noisy_for = None;
        let announce = |noisy: &NoisyForces| {
            let uncertain = if noisy.unsettled {
                "The".to_string()
            } else {
                format!(
                    "The noise leaves ln kappa uncertain by about {:.1e}, and the",
                    noisy.ln_kappa_error
                )
            };
            eprintln!(
                "spectral-instanton: strictness = \"certified\" is out of reach at {temperature} K: {}. {uncertain} run goes on with strictness = \"production\"",
                remedies.added_to(noisy.reason()),
            );
            noisy.loosen(config)
        };
        let mut noisy = noise.as_ref().and_then(|noise| {
            let error = noise.above(beta, crate::hill::action_tolerance())?;
            Some(NoisyForces {
                ln_kappa_error: error,
                force: source.and_then(|source| Some(noise.product / source.noise_per_force()?)),
                forms_apart: None,
                unsettled: false,
            })
        });
        let mut loosened = noisy.as_ref().map(announce);
        let integrates = integrates_bend(config) || config.internal_rotation.is_some();
        let missed = if integrates && !searches {
            Missed::Refused
        } else {
            Missed::Searched
        };
        // The uniform rate and its orbits keep the rotations of the saddle: a
        // harmonic rate diverges where an orbit straightens, and a fit through such
        // orbits would carry that to every temperature.
        let own_rotor = missed == Missed::Searched;
        let mut solved = None;
        // The integral over a rotation starts from this orbit, on the chirped
        // route also when its Morse index refuses the rate.
        let orbit = RefCell::new(None);
        let mut found_orbit = |coeff: &[f64], k_count: usize, map| {
            orbit.replace(Some(Orbit::new(coeff, k_count, map)));
            Ok(())
        };
        let mut interpolation = None;
        // The uniform route also asks for energies alone, and counts them in
        // `forces`.
        let mut gradients = None;
        let sample_orbit = |pes: &mut P, rate: &mut ColdRate| {
            if !writes_orbit {
                return Ok(None);
            }
            let (file, forces) = sample(pes, effective, &CosineOrbit::from_cold(rate)?)?;
            rate.forces += forces;
            Ok::<_, SiError>(Some(file))
        };
        let mut surrogate_steps = Vec::new();
        let mut products = ProductError::Estimate(None);
        let hvp = report.hvp;
        let mut stopped = None;
        let (mut changes_step, mut went_back) = (false, false);
        let result = loop {
            if std::mem::take(&mut changes_step) {
                if let Err(error) = step_error(&system, beta, Differenced::SoughtInVain, 0, free) {
                    eprintln!("the products keep their step: {error}");
                }
                changed_step = monitor(pes).changed_step;
            }
            let config = loosened.as_ref().unwrap_or(config);
            let mut keep_orbit = |pes: &mut P, rate: &mut ColdRate| -> Result<(), SiError> {
                solved = Some(rate.clone());
                report.orbit_file = sample_orbit(pes, rate)?;
                Ok(())
            };
            let mut options = cold_options(config);
            options.rotors = if own_rotor {
                ColdRotors::Any
            } else {
                ColdRotors::Same
            };
            let result = match (config.route, config.determinant) {
                _ if config.surrogate.is_some() => {
                    let errors = |along: &MeasuredAlong<'_>, room| {
                        let products = Differenced::Measured(along, room);
                        match step_error(&system, beta, products, 0, None)? {
                            ProductError::Estimate(error) => Ok(error),
                            // The process stops where its whole bar is small enough.
                            ProductError::Unknown(reason) => Err(SiError::runtime(reason)),
                        }
                    };
                    surrogate_rate(
                        config,
                        geometry,
                        free,
                        hvp,
                        pes,
                        &system,
                        beta,
                        (left.known.as_ref()).filter(|_| changed_step == saddle_step),
                        &mut found_orbit,
                        errors,
                    )
                    .and_then(|mut found| {
                        keep_orbit(pes, &mut found.rate)?;
                        if let Some(last) = found.steps.last() {
                            products = ProductError::Estimate(last.product_error);
                            interpolation = Some((last.nodes, last.error(), None));
                        }
                        surrogate_steps = found.steps;
                        Ok(record_from_cold(temperature, found.rate, started))
                    })
                }
                (RateRoute::Uniform, _) => {
                    let keep = |pes: &mut P, orbit: &CosineOrbit<'_>| {
                        if !writes_orbit {
                            return Ok(0);
                        }
                        let (file, forces) = sample(pes, effective, orbit)?;
                        report.orbit_file = Some(file);
                        Ok(forces)
                    };
                    uniform::record(
                        pes,
                        &system,
                        target(config),
                        temperature,
                        effective,
                        started,
                        &mut found_orbit,
                        keep,
                    )
                    .map(|(row, asked)| {
                        gradients = Some(asked);
                        row
                    })
                }
                (RateRoute::Chirped, crate::DeterminantRoute::Direct) => {
                    let mut find = |pes: &mut P, mut options: ColdOptions<'_>| {
                        let found = &mut found_orbit;
                        let sector = SectorOptions::default();
                        if let Some(orbit) = known.take() {
                            let options = &mut options.reborrow(true);
                            let found = &mut *found;
                            match rate_again(pes, &system, beta, options, &orbit, sector, found) {
                                Err(error) if !error.stays_on_a_tighter_orbit() => eprintln!(
                                    "searching for the orbit again, the known one gave: {error}"
                                ),
                                rate => return rate,
                            }
                        }
                        crate::cold::found_or_on_the_surface(
                            pes, &system, beta, options, sector, missed, found,
                        )
                    };
                    let strict = options.certify.strict;
                    let rotors = options.rotors;
                    match find(pes, options) {
                        Err(error) if strict => {
                            ForceNoise::of(&error).map_or(Err(error), |noise| {
                                eprintln!(
                                "spectral-instanton: strictness = \"certified\" is out of reach at \
                                 {temperature} K: {}",
                                remedies.added_to(too_noisy(noise.size, noise.allowed, "accuracy"))
                            );
                                too_noisy_for = Some(noise);
                                let mut production = production_options(config);
                                production.rotors = rotors;
                                find(pes, production)
                            })
                        }
                        result => result,
                    }
                    .and_then(|mut rate| {
                        keep_orbit(pes, &mut rate)?;
                        Ok(record_from_cold(temperature, rate, started))
                    })
                }
                (RateRoute::Chirped, crate::DeterminantRoute::Interpolated) => {
                    crate::interpolated::interpolated_with_orbit(
                        pes,
                        &system,
                        beta,
                        options,
                        missed,
                        first_rate.as_ref().map(FirstRate::points),
                        &mut found_orbit,
                    )
                    .and_then(|mut found| {
                        keep_orbit(pes, &mut found.rate)?;
                        interpolation = Some((found.nodes, found.change, found.direct));
                        Ok(record_from_cold(temperature, found.rate, started))
                    })
                }
            };
            let met = match &result {
                Err(error) if config.strictness == Strictness::Certified => {
                    NoisyForces::met_in(error, differences)
                }
                _ => None,
            };
            let Some(mut found) = met else {
                if went_back && matches!(result, Err(SiError::Sector(_))) {
                    went_back = false;
                    changes_step = true;
                    continue;
                }
                break result;
            };
            if kept.is_some() {
                break result;
            }
            // Noise that all levels share, and a jump that the step smears, show as a table
            // that does not settle.
            let in_products =
                found.unsettled || result.as_ref().is_err_and(SiError::is_product_noise);
            did_not_settle |= found.unsettled;
            if in_products {
                if let Some(orbit) = orbit.borrow().as_ref() {
                    let limiting = Differenced::Limiting {
                        orbit,
                        refused: changed_step,
                        certified: false,
                    };
                    if let Err(error) = step_error(&system, beta, limiting, 0, free) {
                        eprintln!("no shorter step of the products was looked for: {error}");
                    }
                }
            }
            let after = monitor(pes);
            stopped = after.failure;
            // With another step the row starts again below, and its products
            // scatter less.
            if stopped.is_some() || after.changed_step != changed_step {
                if in_products {
                    known = orbit.borrow().as_ref().map(NearOrbit::from);
                }
                break result;
            }
            // The step that was sought for `certified` is short, so that the noise of the
            // forces is larger in the products. A `production` row does without it.
            if changed_step.is_some_and(|step| step < FOUR_CALL_STEP_BOHR) {
                went_back = true;
                changes_step = true;
            }
            found.unsettled = did_not_settle;
            loosened = Some(announce(noisy.insert(found)));
        };
        let mut orbit = orbit.into_inner();
        let mut config = loosened.as_ref().unwrap_or(config);
        let mut lost = noisy.is_some() && result.as_ref().is_err_and(SiError::can_be_noise);
        let mut current = monitor(pes);
        // The monitor gives a failure only once.
        current.failure = current.failure.or(stopped);
        let mut jump = Jump::default();
        let mut stepped = false;
        let result = match (result, &orbit) {
            // The learned rate has the error of its products already.
            (Ok(mut row), Some(orbit))
                if current.failure.is_none() && config.surrogate.is_none() =>
            {
                let calls = calls_between(&previous, &current) + exact_between(&previous, &current);
                // The interpolated determinant takes whole Hessians where the
                // surface makes them. The integrals below never do.
                let differenced = if current.hessians > previous.hessians {
                    Differenced::Saddle {
                        orbit,
                        noise: solved.as_ref().and_then(|rate| rate.force_noise),
                        measured: solved.as_ref().and_then(|rate| rate.measured_noise),
                    }
                } else {
                    Differenced::of(solved.as_ref(), orbit)
                };
                let calls = calls_for_step_error(calls, solved.as_ref());
                let failure = step_error(&system, beta, differenced, calls, free).map(|error| {
                    products = match (&noisy, error) {
                        (Some(noisy), ProductError::Estimate(size)) => {
                            ProductError::Estimate(noisy.charge(size))
                        }
                        (_, error) => error,
                    };
                });
                let before = std::mem::replace(&mut current, monitor(pes));
                let calls = (row.evaluations.forces, row.evaluations.hvps);
                let compared = exact_between(&before, &current);
                row.evaluations.hvps += compared;
                row.evaluations.determinant_hvps += compared;
                // The levels of a determinant share one Hessian for each geometry, so
                // they converge also with a step that is too long.
                let strict = config.strictness == Strictness::Certified
                    && noisy.is_none()
                    && too_noisy_for.is_none();
                let too_wide = strict
                    && (row.stopping_bar).is_wide_from(&products, WIDE_SHARE * target(config));
                if too_wide && failure.is_ok() && current.failure.is_none() {
                    let limiting = Differenced::Limiting {
                        orbit,
                        refused: changed_step,
                        certified: true,
                    };
                    if let Err(error) = step_error(&system, beta, limiting, 0, free) {
                        eprintln!("no shorter step of the products was looked for: {error}");
                    }
                    current = monitor(pes);
                    stepped = current.changed_step != changed_step;
                    known = Some(orbit.into()).filter(|_| stepped);
                }
                if !stepped && failure.is_ok() && current.failure.is_none() {
                    (jump, current) = jump_of_the_force(
                        pes,
                        &system,
                        beta,
                        orbit,
                        calls,
                        target(config),
                        &mut saddle_hessian,
                        &mut monitor,
                    );
                    gradients = gradients.map(|asked| asked + jump.forces);
                    row.count_jump(&jump);
                }
                failure.map(|()| row)
            }
            // Above the crossover there is no orbit.
            (Ok(row), None) => left.error(beta).map(|error| {
                products = ProductError::Estimate((error > 0.0).then_some(error));
                row
            }),
            (result, _) => result,
        };
        let leaves_open = missed == Missed::Refused
            && result
                .as_ref()
                .is_err_and(crate::cold::leave::may_have_missed);
        let surface_failure = current.failure.as_deref();
        let mut failed = surface_failure.is_some();
        let mut scattered = matches!(&result, Err(error) if error.stays_on_a_tighter_orbit());
        // A fault of the surface says something about the rate before it too.
        let uncertified = result.is_err() || noisy.is_some() || too_noisy_for.is_some();
        let mut record = match (result, surface_failure) {
            (_, Some(reason)) => refused(temperature, SiError::runtime(reason), started),
            (Ok(mut row), None) => {
                row.stopping_bar.add_products(products.clone());
                row.stopping_bar.add_force_jump(jump);
                row.orbit.turning_points = turning(orbit.as_ref());
                row.orbit.course =
                    (orbit.clone()).filter(|_| config.rate_constant.is_some() && free.is_none());
                row
            }
            (Err(error), None) => {
                let skips_bend = !integrates_bend(config)
                    && free.is_none()
                    && bend_may_apply(config, &system, &error);
                let mut row = refused(temperature, error, started);
                if let Some(refusal) = row.refusal.as_mut().filter(|_| skips_bend) {
                    refusal.reason.push_str(BEND_SKIPPED);
                }
                row
            }
        };
        if let Some((nodes, change, direct)) = interpolation.filter(|_| record.refusal.is_none()) {
            record.evaluations.interpolation_nodes = Some(nodes);
            record.stopping_bar.interpolation = direct.is_none().then_some(change);
            record.evaluations.determinant_fallback = direct;
        }
        record.evaluations.surrogate_steps = surrogate_steps;
        apply_surface_delta(&mut record, &previous, &current);
        if let (Some(requests), Some(asked)) =
            (&mut record.evaluations.solver_force_requests, gradients)
        {
            *requests = asked;
        }
        let mut row_step = changed_step;
        if let Some(kept) = first_rate.take() {
            let stayed = current.changed_step == changed_step;
            if failed || !stayed || !kept.is_improved_by(&record) {
                (failed, scattered) = (false, false);
                row_step = None;
                let reason = record.refusal.or(record.plain_refusal);
                record = kept.record;
                record.stopping_bar.shorter_step = Some(reason.map_or_else(
                    || "has no better bar".to_string(),
                    |refusal| format!("is refused: {}", refusal.reason),
                ));
                count_again(&mut record, &previous, &current);
                record.wall_seconds = started.elapsed().as_secs_f64();
                (solved, orbit, report.orbit_file) = (kept.solved, kept.orbit, kept.orbit_file);
            }
            if let Err(error) = step_error(&system, beta, Differenced::Again, 0, free) {
                eprintln!("the first step of the products was not taken again: {error}");
            }
            current = monitor(pes);
            changed_step = current.changed_step;
            saddle_hessian = None;
        } else if let (Some(orbit), Some(rate)) = (&orbit, &solved) {
            // The target does not limit what the step leaves in the rate. Points on the orbit are
            // cheap to take again, and the direct determinant is not.
            let gaussian =
                record.refusal.is_none() && record.formula == Some(RateFormula::Gaussian);
            let points = record.evaluations.interpolation_nodes.is_some()
                && current.hessians == previous.hessians;
            // A row whose step became shorter on the way starts again below.
            let stayed = current.changed_step == changed_step;
            let integral = config.internal_rotation.is_some() || config.bend_integral == Some(true);
            let quiet = noisy.is_none() && rate.force_noise.is_none();
            let error = products.known() - left.error(beta).unwrap_or(f64::INFINITY);
            if gaussian
                && points
                && stayed
                && !integral
                && quiet
                && !failed
                && error > target(config)
            {
                let shorter = Differenced::Settled { orbit, error };
                if let Err(error) = step_error(&system, beta, shorter, 0, free) {
                    eprintln!("no shorter step of the products was tried: {error}");
                }
                current = monitor(pes);
                if current.failure.is_none() && current.changed_step != changed_step {
                    first_rate = Some(FirstRate {
                        record,
                        solved,
                        orbit: Some(orbit.clone()),
                        orbit_file: report.orbit_file.take(),
                    });
                    previous = current;
                    saddle_hessian = None;
                    again = Some((started, first));
                    continue;
                }
                count_again(&mut record, &previous, &current);
            }
        }
        previous = current;
        // Products with different steps on one orbit scatter as noise does. The
        // determinant can have asked for a shorter step already.
        if scattered && !failed {
            if previous.changed_step == changed_step && previous.other_steps > other_steps {
                if let Err(error) = step_error(&system, beta, Differenced::Scattered, 0, free) {
                    eprintln!("the step of the products was not judged: {error}");
                }
                previous = monitor(pes);
            }
            if previous.changed_step != changed_step {
                again = Some((started, first));
                continue;
            }
        }
        if stepped && !failed {
            kept = orbit.map(|orbit| Kept {
                record,
                solved,
                orbit,
                step: changed_step,
                file: report.orbit_file.clone(),
            });
            again = Some((started, first));
            continue;
        }
        if let Some(before) = kept.take().filter(|_| uncertified && !failed) {
            eprintln!(
                "spectral-instanton: the shorter step of the products gave no certified rate at \
                 {temperature} K, and the one before it stays"
            );
            let back = Differenced::Back(before.step);
            if let Err(error) = step_error(&system, beta, back, 0, free) {
                eprintln!("the step of the products was not taken back: {error}");
            }
            saddle_hessian = None;
            (config, noisy, too_noisy_for, lost) = (asked, None, None, false);
            (record, solved) = (before.record, before.solved);
            (changed_step, report.orbit_file) = (before.step, before.file);
            row_step = before.step;
            // The search for a jump was left to the rate with the shorter step.
            let counts = &record.evaluations;
            let forces = counts.solver_force_requests.unwrap_or(counts.forces);
            let calls = (forces, counts.hvps);
            let (jump, after) = jump_of_the_force(
                pes,
                &system,
                beta,
                &before.orbit,
                calls,
                target(config),
                &mut saddle_hessian,
                &mut monitor,
            );
            record.count_jump(&jump);
            record.stopping_bar.add_force_jump(jump);
            record.wall_seconds = started.elapsed().as_secs_f64();
            apply_surface_delta(&mut record, &first, &after);
            previous = after;
            orbit = Some(before.orbit);
        }
        // The rate over the bend of a row that has a rate is integrated below, once
        // it is known whether the recommended one needs it.
        // The correction needs the integral while the orbit is at hand.
        let needed = config.bend_integral == Some(true)
            || config.anharmonic.is_some()
            || record.refusal.is_some();
        if !failed && integrates_bend(config) && takes_integral(&record) && needed {
            previous = integrate_bend(
                pes,
                &system,
                effective,
                &mut record,
                &previous,
                None,
                target(config),
                &mut saddle_hessian,
                &mut monitor,
                |bent, calls| step_error(&system, beta, bent, calls, free),
                |pes, rate| {
                    report.orbit_file = sample_orbit(pes, rate)?;
                    Ok(())
                },
                turning,
            );
            record.wall_seconds = started.elapsed().as_secs_f64();
        }
        if config.internal_rotation.is_some()
            && orbit.is_none()
            && record.refusal.is_some()
            && takes_integral(&record)
        {
            let reason = match config.route {
                RateRoute::Uniform => {
                    "the uniform route returns no orbit that is unstable against the turn; \
                     use route = \"chirped\""
                }
                RateRoute::Chirped => "the refused search returns no orbit to start the turn from",
            };
            apply_rotation(&mut record, Err(SiError::runtime(reason)));
        }
        if let (Some(rotation), Some(orbit), false, true) = (
            &config.internal_rotation,
            &orbit,
            failed,
            takes_integral(&record),
        ) {
            let mut before_turned = None;
            let mut rate = crate::rotation::integrate_over_rotation(
                pes,
                &system,
                effective,
                rotation,
                &RotationSettings::default(),
                orbit,
                record.ln_kappa.zip(record.stopping_bar.total),
                ColdOptions {
                    curvature: ColdCurvature::Surface,
                    ..if too_noisy_for.is_some() {
                        production_options(config)
                    } else {
                        cold_options(config)
                    }
                },
                |pes| before_turned = Some(monitor(pes)),
            );
            let mut turn_failure = None;
            let mut turned_points = None;
            let mut turned_jump = Jump::default();
            if let (Ok(turn), Some(before)) = (&mut rate, &before_turned) {
                let after = monitor(pes);
                turn_failure = after.failure.clone();
                let calls = calls_between(before, &after) + exact_between(before, &after);
                match turn.turned_orbit().map(|orbit| {
                    let orbit = orbit?;
                    turned_points = turning(Some(&orbit));
                    let error = step_error(
                        &system,
                        beta,
                        Differenced::of(turn.turned.as_deref(), &orbit),
                        calls_for_step_error(calls, turn.turned.as_deref()),
                        free,
                    )?;
                    Ok((error, orbit))
                }) {
                    Some(Ok((error, orbit))) => {
                        products = error;
                        let compared = monitor(pes);
                        turn_failure = turn_failure.or(compared.failure.clone());
                        let cold = turn.turned.as_mut();
                        let calls = cold
                            .as_ref()
                            .map_or((0, 0), |rate| (rate.forces, rate.hvps));
                        let (found, _) = jump_of_the_force(
                            pes,
                            &system,
                            beta,
                            &orbit,
                            calls,
                            target(config),
                            &mut saddle_hessian,
                            &mut monitor,
                        );
                        if let Some(rate) = cold {
                            count_jump(rate, &found);
                            let compared = exact_between(&after, &compared);
                            rate.hvps += compared;
                            rate.det_hvps += compared;
                        }
                        found.add_to_turn(&products, turn);
                        turned_jump = found;
                    }
                    Some(Err(error)) => rate = Err(error),
                    None => {}
                }
            }
            // The row then counts the turned orbit, and so does the orbit file.
            if let Ok(RotationRate {
                turned: Some(turned),
                ..
            }) = &mut rate
            {
                match sample_orbit(pes, turned) {
                    Ok(file) => report.orbit_file = file,
                    Err(error) => rate = Err(error),
                }
            }
            let current = monitor(pes);
            let failure = before_turned
                .as_ref()
                .and_then(|snapshot| snapshot.failure.as_deref())
                .or(turn_failure.as_deref())
                .or(current.failure.as_deref());
            if let Some(reason) = failure {
                rate = Err(SiError::runtime(reason));
            }
            apply_rotation(&mut record, rate);
            if record.formula == Some(RateFormula::RotationIntegrated) {
                record.orbit.turning_points = turned_points;
                record.stopping_bar.set_products(products);
                record.stopping_bar.set_force_jump(turned_jump);
            }
            apply_integral_delta(&mut record, &previous, before_turned.as_ref(), &current);
            previous = current;
            record.wall_seconds = started.elapsed().as_secs_f64();
        }
        // The products before and after a change of the step do not belong to one rate.
        let stepped = previous.changed_step != changed_step;
        // An integral over a soft mode comes first, also after a change of the step.
        // Where it gives no rate either, there may still be an orbit of index one.
        let search = leaves_open && !stepped && !failed && record.refusal.is_some();
        if stepped || search {
            searches = search;
            report.orbit_file = None;
            saddle_hessian = None;
            again = Some((started, first));
            continue;
        }
        record.evaluations.hvp_step_bohr = row_step;
        // An integral above can replace a refused row, with counts of its own.
        if record.refusal.is_none() {
            record.evaluations.forces += std::mem::take(&mut saddle_calls);
            let products = std::mem::take(&mut saddle_products);
            record.evaluations.saddle_hvps += products;
            record.evaluations.hvps += products;
        }
        let undecided =
            integrates_bend(config) && record.bend.is_none() && record.refusal.is_none() && !failed;
        straight.push(orbit.clone().filter(|_| undecided));
        let gaussian = record.formula == Some(RateFormula::Gaussian);
        // A refused row can get the uniform rate.
        let rated = gaussian || record.refusal.is_some();
        let looks = soft_direction::asked(config).is_some() && rated && !failed;
        let from_saddle = solved.as_ref().map_or(0.0, |rate| rate.from_saddle);
        let looked_at = orbit.clone().filter(|_| looks);
        across.push(looked_at.map(|orbit| (orbit, from_saddle)));
        // The integral over a rotation has an orbit of its own. The learned route refuses an
        // orbit of another shape than the saddle, and the test here can ask the true surface.
        let asks = config.internal_rotation.is_none()
            && config.surrogate.is_none()
            && !failed
            && record.refusal.is_none();
        let mut soft = None;
        if let Some(Orbit {
            coeff,
            k_count,
            map,
        }) = orbit.as_ref().filter(|_| asks)
        {
            // A failure of this test is one of the shift too, which then says why. An
            // orbit that had to have the rotations of its saddle has its shape.
            let linear = solved.as_ref().and_then(|rate| rate.linear);
            let mut same_shape = !own_rotor
                || !crate::cold::leave::may_have_another_shape(
                    pes, &system, beta, coeff, *k_count, *map, linear,
                )
                .unwrap_or(true);
            if !same_shape {
                let (shift, evaluations) = crossover::counted(pes, &mut monitor, |pes| {
                    crate::cold::leave::straightening_shift(
                        pes, &system, beta, coeff, *k_count, *map, linear,
                    )
                });
                match shift.transpose() {
                    Some(shift) => {
                        record.straightening = Some(StraighteningSummary {
                            same_shape,
                            evaluations,
                            refusal: shift.as_ref().err().map(ToString::to_string),
                            shift: shift.ok(),
                        });
                    }
                    None => {
                        same_shape = true;
                        record.evaluations.forces += evaluations.forces;
                        record.evaluations.hvps += evaluations.hvps;
                        if let Some(hessians) = evaluations.hessians {
                            *record.evaluations.hessians.get_or_insert(0) += hessians;
                        }
                    }
                }
                previous = monitor(pes);
                record.wall_seconds = started.elapsed().as_secs_f64();
            }
            if same_shape
                && crate::cold::leave::is_near_a_line(pes, &system, beta, coeff, *k_count, *map)
                    .unwrap_or(false)
            {
                let hessians = solved.as_ref().and_then(|rate| rate.at_nodes.0.clone());
                soft = orbit.clone().map(|orbit| (orbit, hessians));
            }
        }
        near_a_line.push(soft);
        if config.anharmonic.is_some() && record.straightening.is_some() {
            record.anharmonic = Some(AnharmonicSummary::refused(
                "the orbit is bent and the saddle straight, or the other way round, and the \
                 correction takes one count of rotations for both"
                    .to_string(),
            ));
        } else if !failed && command == WorkflowCommand::Rate {
            record.anharmonic = anharmonic::of_path(config, pes, &system, &record, orbit.as_ref());
            if record.anharmonic.is_some() {
                previous = monitor(pes);
                if let (Some(summary), Some(reason)) =
                    (&mut record.anharmonic, previous.failure.clone())
                {
                    *summary = AnharmonicSummary::refused(reason);
                }
                record.wall_seconds = started.elapsed().as_secs_f64();
            }
        }
        // A row that a soft mode was integrated for has another orbit.
        if let Some(rate) = &mut solved {
            rate.at_nodes.0 = None;
        }
        let plain = record.formula == Some(RateFormula::Gaussian);
        coupled.push(orbit.filter(|_| plain && command == WorkflowCommand::Rate));
        orbits.push(solved.filter(|_| plain));
        // Not before the row is finished: it can have started again.
        lost_to_noise.push(lost);
        limited.push(noisy);
        orbit_limit.push(too_noisy_for);
        report.results.push(record);
        searches = false;
    }
    let any_limited =
        limited.iter().any(Option::is_some) || orbit_limit.iter().any(Option::is_some);
    // The orbits of the family belong to no single row.
    let loosened = WorkflowConfig {
        strictness: Strictness::Production,
        ..config.clone()
    };
    let worst = (limited.iter().flatten())
        .max_by(|a, b| a.ln_kappa_error.total_cmp(&b.ln_kappa_error))
        .cloned();
    let config = if any_limited { &loosened } else { config };
    crossover::add_uniform(
        config,
        pes,
        &system,
        left,
        // The tighter checks of `certified` took 20 times the calls of the row. The bar
        // of the uniform rate has the error that these orbits leave, and most of it is
        // the next order of the formula.
        || cold_options(&loosened),
        orbits,
        &lost_to_noise,
        &mut saddle_hessian,
        report,
        &mut monitor,
    );
    let loose = (report.crossover.as_mut()).and_then(|summary| summary.loose.take());
    for (((((row, orbit), soft), across), noisy), orbit_noise) in report
        .results
        .iter_mut()
        .zip(straight)
        .zip(near_a_line)
        .zip(across)
        .zip(&limited)
        .zip(&orbit_limit)
    {
        if let Some(orbit) = orbit {
            let started = Instant::now();
            let kelvin = effective_temperature(config, row.temperature_k);
            let beta = 1.0 / (KB_DEFAULT * kelvin);
            let is_soft = crossover::over_bend(row).is_some();
            let mut known = None;
            if !is_soft {
                let (candidates, evaluations) = crossover::counted(pes, &mut monitor, |pes| {
                    let saddle = &mut saddle_hessian;
                    crate::bend::estimated_shifts(pes, &system, beta, &orbit, saddle, true)
                });
                row.bend_estimate = Some(BendEstimate::new(&candidates, evaluations));
                known = candidates.ok();
            }
            let needed = if is_soft {
                crossover::needs_bend_along_orbit(row)
            } else {
                crossover::needs_bend(row)
            };
            if needed {
                let before = monitor(pes);
                integrate_bend(
                    pes,
                    &system,
                    kelvin,
                    row,
                    &before,
                    known,
                    target(config),
                    &mut saddle_hessian,
                    &mut monitor,
                    |bent, calls| step_error(&system, beta, bent, calls, free),
                    |_, _| Ok(()),
                    turning,
                );
            }
            row.wall_seconds += started.elapsed().as_secs_f64();
        } else if crossover::needs_bend_at_rest(config, row) {
            let started = Instant::now();
            let kelvin = effective_temperature(config, row.temperature_k);
            let beta = 1.0 / (KB_DEFAULT * kelvin);
            let (shift, evaluations) = crossover::counted(pes, &mut monitor, |pes| {
                crate::bend::shift_at_rest(pes, &system, beta)
            });
            row.bend_estimate = Some(match shift {
                Ok(rest) => BendEstimate {
                    shift: Some(rest.shift),
                    bar: Some(rest.error),
                    evaluations,
                    refusal: None,
                    other_pairs: rest.others,
                    pair: Some(rest.pair),
                },
                Err(error) => BendEstimate {
                    evaluations,
                    refusal: Some(error.to_string()),
                    ..BendEstimate::default()
                },
            });
            row.wall_seconds += started.elapsed().as_secs_f64();
        }
        if let Some(((orbit, hessians), enough)) = soft.zip(crossover::shift_that_moves(row)) {
            let started = Instant::now();
            let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
            let (shift, evaluations) = crossover::counted(pes, &mut monitor, |pes| {
                crate::cold::leave::soft_bend_shift(
                    pes,
                    &system,
                    beta,
                    &orbit.coeff,
                    orbit.k_count,
                    orbit.map,
                    hessians.as_deref(),
                    enough,
                )
            });
            row.straightening = (!matches!(shift, Ok(None))).then(|| StraighteningSummary {
                same_shape: true,
                evaluations,
                refusal: shift.as_ref().err().map(ToString::to_string),
                shift: shift.ok().flatten(),
            });
            row.wall_seconds += started.elapsed().as_secs_f64();
        }
        let alone = soft_direction::is_uniform_alone(row);
        let looks = alone || (across.is_some() && looks_across(row));
        if let Some(measures) = soft_direction::asked(config).filter(|_| looks) {
            let started = Instant::now();
            let kelvin = effective_temperature(config, row.temperature_k);
            let beta = 1.0 / (KB_DEFAULT * kelvin);
            let (found, evaluations) = crossover::counted(pes, &mut monitor, |pes| {
                let (orbit, saddle) = (across.as_ref(), &mut saddle_hessian);
                soft_direction::of_row((config, row), pes, &system, beta, orbit, saddle)
            });
            row.soft_direction = SoftDirection::new(found, evaluations, measures);
            let (measured, calls) = crossover::counted(pes, &mut monitor, |pes| {
                soft_direction::measure_others(row, loose.as_ref(), (pes, &system), beta);
                Ok(())
            });
            if let Some(own) = &mut row.soft_direction {
                own.count_others(measured, calls);
            }
            row.wall_seconds += started.elapsed().as_secs_f64();
        }
        crossover::settle(config, row);
        match (noisy, &worst) {
            (Some(noisy), _) => noisy.mark(asked, row),
            (None, Some(worst)) if crossover::shares_orbits(row) => worst.mark_shared(row),
            _ => {}
        }
        if let Some(noise) = orbit_noise.filter(|_| row.refusal.is_none()) {
            row.status = NOISE_LIMITED;
            row.stopping_bar.force_noise = Some(noise.size);
            row.stopping_bar.force_noise_allowed = Some(noise.allowed);
            // Without a plain rate there is no bar to compare with the target.
            if let (None, Some(shown)) = (row.stopping_bar.total, numerical_of_uniform(row)) {
                let (formula, status) = (row.formula, row.status);
                let bar = &mut row.stopping_bar;
                bar.target_met = Some(false);
                bar.above_target = above_target(target(config), shown, formula, bar, status);
            }
        }
    }
    soft_mode::check(
        config,
        pes,
        &system,
        &mut saddle_hessian,
        report,
        &mut monitor,
    );
    let sides = resonance::check(config, pes, &system, report, &mut monitor);
    coupling::measure(config, pes, &system, &coupled, report, &mut monitor);
    let coordinates = geometry.coordinates_bohr.len();
    for row in &mut report.results {
        row.total_evaluations = TotalEvaluations::of_row(row, coordinates, &monitor(pes));
    }
    anharmonic::near_crossover(
        config,
        pes,
        &system,
        || cold_options(config),
        report,
        |pes| monitor(pes).failure,
    );
    sides
}

/// Integrate the rate of `record` over the soft bend, and return the calls of the
/// surface after it. `before` has those before it. `candidates` are the pairs that
/// were estimated. `keep` takes the bent orbit that replaces a straight one of
/// index 3.
#[allow(clippy::too_many_arguments)]
fn integrate_bend<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    kelvin: f64,
    record: &mut RateRecord,
    before: &SurfaceSnapshot,
    candidates: Option<Vec<Candidate>>,
    target: f64,
    saddle_hessian: &mut Option<Vec<f64>>,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    mut step_error: impl FnMut(Differenced<'_>, u64) -> Result<ProductError, SiError>,
    mut keep: impl FnMut(&mut P, &mut ColdRate) -> Result<(), SiError>,
    turning: impl Fn(Option<&Orbit>) -> Option<[Vec<[f64; 3]>; 2]>,
) -> SurfaceSnapshot {
    let mut products = record.stopping_bar.product_error();
    let mut jump = Jump {
        part: record.stopping_bar.force_jump,
        refusal: record.stopping_bar.force_jump_refusal.clone(),
        error: record.stopping_bar.force_error,
        error_refusal: record.stopping_bar.force_error_refusal.clone(),
        ..Jump::default()
    };
    let mut before_bent = None;
    let mut rate = crate::bend::integrated_rate_watched(
        pes,
        system,
        kelvin,
        &BendSettings::default(),
        candidates,
        |pes| before_bent = Some(monitor(pes)),
    );
    let mut bend_failure = None;
    if let (Ok(bend), Some(before)) = (&mut rate, &before_bent) {
        let after = monitor(pes);
        bend_failure = after.failure.clone();
        let calls = calls_between(before, &after) + exact_between(before, &after);
        let bent = Some(&bend.gaussian).filter(|_| bend.gaussian_orbit == GaussianOrbit::Bent);
        match (bend.bent_orbit.as_ref()).map(|orbit| {
            let calls = calls_for_step_error(calls, bent);
            step_error(Differenced::of(bent, orbit), calls)
        }) {
            Some(Ok(error)) => {
                products = error;
                let compared = monitor(pes);
                bend_failure = bend_failure.or(compared.failure.clone());
                if let Some(orbit) = &bend.bent_orbit {
                    let beta = 1.0 / (KB_DEFAULT * kelvin);
                    let calls = (bend.gaussian.forces, bend.gaussian.hvps);
                    (jump, _) = jump_of_the_force(
                        pes,
                        system,
                        beta,
                        orbit,
                        calls,
                        target,
                        saddle_hessian,
                        monitor,
                    );
                    count_jump(&mut bend.gaussian, &jump);
                    let compared = exact_between(&after, &compared);
                    bend.gaussian.hvps += compared;
                    bend.gaussian.det_hvps += compared;
                    bend.forces += jump.forces;
                    bend.hvps += jump.products + compared;
                }
            }
            Some(Err(error)) => rate = Err(error),
            None => {}
        }
    }
    // A straight orbit with more negative modes gives no rate. The row then counts
    // the bent orbit, and so does the orbit file.
    if record.refusal.is_some() {
        rate = rate.and_then(|mut bend| {
            if bend.gaussian_orbit == GaussianOrbit::Bent {
                let counted = bend.gaussian.forces;
                keep(pes, &mut bend.gaussian)?;
                bend.forces += bend.gaussian.forces - counted;
            }
            Ok(bend)
        });
    }
    let current = monitor(pes);
    let failure = before_bent
        .as_ref()
        .and_then(|snapshot| snapshot.failure.as_deref())
        .or(bend_failure.as_deref())
        .or(current.failure.as_deref());
    if let Some(reason) = failure {
        rate = Err(SiError::runtime(reason));
    }
    if let Ok(bend) = &mut rate {
        jump.add_to_bend(&products, bend);
    }
    let bent = (rate.as_ref().ok()).and_then(|bend| turning(bend.bent_orbit.as_ref()));
    apply_bend(record, rate);
    if record.formula == Some(RateFormula::BendIntegrated) {
        record.orbit.turning_points = bent;
        record.stopping_bar.set_products(products);
        record.stopping_bar.set_force_jump(jump);
    }
    apply_integral_delta(record, before, before_bent.as_ref(), &current);
    current
}

/// Where the atoms of the orbit turn round, in Angstrom.
fn turning_points(orbit: &Orbit, free: Option<&FreeCoordinates>) -> Option<[Vec<[f64; 3]>; 2]> {
    let dimension = orbit.coeff.len().checked_div(orbit.k_count)?;
    // The modes are `cos(k phi)`, and the orbit turns at 0 and at pi.
    let [start, end] = [1.0, -1.0].map(|cosine: f64| {
        let mut point = vec![0.0; dimension];
        let mut value = 1.0;
        for mode in orbit.coeff.chunks_exact(dimension.max(1)) {
            for (entry, coefficient) in point.iter_mut().zip(mode) {
                *entry += value * coefficient;
            }
            value *= cosine;
        }
        let point = free.map_or(point.clone(), |free| free.point(&point));
        let (atoms, rest) = point.as_chunks::<3>();
        rest.is_empty().then(|| {
            atoms
                .iter()
                .map(|atom| atom.map(|x| x / ANGSTROM_TO_BOHR))
                .collect()
        })
    });
    Some([start?, end?])
}

fn cold_options(config: &WorkflowConfig) -> ColdOptions<'static> {
    ColdOptions {
        minimum_cosines: 3,
        grid_map: ColdGridMap::KineticMoments,
        determinant: crate::cold::ColdDeterminant::UniformStormer,
        certify: certify_options(config),
        fluctuation: ColdFluctuation::Shooting,
        estimate: Default::default(),
        principal_axes: false,
        curvature: orbit_route(config).into(),
        ln_kappa_target: target(config),
        ..ColdOptions::default()
    }
}

/// [`cold_options`] with `strictness = "production"`.
fn production_options(config: &WorkflowConfig) -> ColdOptions<'static> {
    let mut options = cold_options(config);
    options.certify.strict = false;
    options
}

/// Whether the rate of the row is harmonic in every direction across the orbit. An
/// integral over a pair of modes relaxes the others for that pair alone.
fn looks_across(row: &RateRecord) -> bool {
    let over_a_pair =
        (row.straightening.as_ref()).is_some_and(|own| !own.same_shape || crossover::is_moved(row));
    !over_a_pair && row.formula == Some(RateFormula::Gaussian)
}

fn integrates_bend(config: &WorkflowConfig) -> bool {
    config.bend_integral.unwrap_or(
        (config.route == RateRoute::Chirped || config.anharmonic.is_some())
            && config.surrogate.is_none()
            && matches!(config.pes, PesConfig::Cbe { .. }),
    )
}

fn surface_takes_bend(pes: &PesConfig) -> bool {
    matches!(
        pes,
        PesConfig::Cbe { .. } | PesConfig::Rgpot { .. } | PesConfig::Potlibc(_)
    )
}

/// Added to the refusal of an orbit that [`bend_may_apply`] accepts.
const BEND_SKIPPED: &str = "; the bend is not integrated in this run: bend_integral = true does it where the two extra negative modes are one soft bend";

/// Whether the bend integral may give a rate where `error` refused one. A
/// soft bend adds one pair of negative modes to the orbit of index 1. The
/// integral itself checks that the pair is degenerate.
fn bend_may_apply(config: &WorkflowConfig, system: &ColdSystem<'_>, error: &SiError) -> bool {
    matches!(
        error,
        SiError::Index {
            expected: 1,
            found: 3,
            ..
        }
    ) && surface_takes_bend(&config.pes)
        && config.internal_rotation.is_none()
        && matches!(
            crate::cold::system_motion(system),
            Ok(crate::spectral::ExternalMotion::Molecule { linear: false })
        )
}

/// A soft mode is integrated next to a rate, and in place of one when the
/// orbit has more than one negative mode.
fn takes_integral(record: &RateRecord) -> bool {
    record
        .refusal
        .as_ref()
        .is_none_or(|refusal| refusal.kind == "morse-index")
}

/// Between the refusal of an orbit and that of the integral about it.
const REFUSED_TOO: &str = " was refused too: ";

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
                "{}; the rate integrated over the bend{REFUSED_TOO}{error}",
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
            // The bend solves the straight orbit again. Its integral over its
            // own Gaussian rate multiplies the rate that the row returns.
            let parts = crate::BendBar {
                gaussian: bar,
                ..rate.bar
            };
            bend.integrated.ln_kappa = Some(returned + (rate.log_kappa - rate.gaussian.log_kappa));
            bend.integrated.bar.gaussian = Some(bar);
            bend.integrated.bar.total = Some(parts.total());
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
            record.stopping_bar.force_noise = gaussian.measured_noise.map(|noise| noise.size);
            record.stopping_bar.force_noise_allowed =
                gaussian.measured_noise.map(|noise| noise.allowed);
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
                meeting: gaussian.meeting,
                ..OrbitSummary::default()
            };
        }
        (Some(_), GaussianOrbit::Bent) => {
            bend = BendSummary::refused(format!(
                "{NEAR_SPLIT} the split: two counts of the negative modes of the straight orbit \
                 disagree"
            ));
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
                "{}; the rate integrated over the rotation{REFUSED_TOO}{error}",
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
                force_noise: turned.stopping_bar.force_noise,
                force_noise_allowed: turned.stopping_bar.force_noise_allowed,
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
    if let (Some(before), Some(after)) = (before.engine_calls, after.engine_calls) {
        record.evaluations.engine_calls = Some(after - before);
    }
    if let (Some(before), Some(after)) = (before.exact_hvps, after.exact_hvps) {
        record.evaluations.exact_hvps = Some(after - before);
    }
    if let (Some(before), Some(after)) = (before.hessians, after.hessians) {
        record.evaluations.hessians = Some(after - before);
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

/// Count the calls of a row again after [`apply_surface_delta`], when more were made.
fn count_again(record: &mut RateRecord, before: &SurfaceSnapshot, after: &SurfaceSnapshot) {
    let requests = record.evaluations.solver_force_requests;
    apply_surface_delta(record, before, after);
    record.evaluations.solver_force_requests = requests;
}

/// The rate of a row that starts again with a shorter step of the products.
struct FirstRate {
    record: RateRecord,
    solved: Option<ColdRate>,
    orbit: Option<Orbit>,
    orbit_file: Option<OrbitFile>,
}

impl FirstRate {
    /// Most points for the shorter step: one set more than this rate needed.
    fn points(&self) -> usize {
        2 * self.record.evaluations.interpolation_nodes.unwrap_or(0)
    }

    /// Whether `other` has a smaller bar, with every part known, and agrees with this rate.
    /// The part of the orbit's unstable mode does not count for the size.
    fn is_improved_by(&self, other: &RateRecord) -> bool {
        let rate = |row: &RateRecord| {
            let bar = &row.stopping_bar;
            let known = bar.products_failure.is_none()
                && bar.force_jump_refusal.is_none()
                && bar.force_error_refusal.is_none();
            row.ln_kappa.zip(bar.total).filter(|_| known)
        };
        let Some((value, bar)) = rate(other).filter(|_| other.refusal.is_none()) else {
            return false;
        };
        let first = self.record.ln_kappa.zip(self.record.stopping_bar.total);
        let own = |row: &RateRecord| row.stopping_bar.unstable_mode.unwrap_or(0.0);
        first.is_none_or(|(before, wide)| {
            bar - own(other) < wide - own(&self.record) && (value - before).abs() <= bar + wide
        })
    }
}

/// The calls of the engine during the integral over a soft mode.
/// `before_gaussian` was taken before the Gaussian rate of another orbit than
/// the straight one, whose calls belong to the row.
fn apply_integral_delta(
    record: &mut RateRecord,
    before: &SurfaceSnapshot,
    before_gaussian: Option<&SurfaceSnapshot>,
    after: &SurfaceSnapshot,
) {
    let bend = record.bend.as_mut().filter(|bend| bend.refusal.is_none());
    let turn = record.internal_rotation.as_mut();
    let turn = turn.filter(|turn| turn.refusal.is_none());
    let Some(evaluations) = bend
        .map(|bend| &mut bend.evaluations)
        .or(turn.map(|turn| &mut turn.evaluations))
    else {
        return;
    };
    let end = before_gaussian.unwrap_or(after);
    if let (Some(before), Some(end)) = (before.force_calls, end.force_calls) {
        evaluations.solver_force_requests = Some(evaluations.forces);
        evaluations.forces = end - before;
    }
    if let (Some(before), Some(end)) = (before.engine_calls, end.engine_calls) {
        evaluations.engine_calls = Some(end - before);
    }
    if let (Some(before), Some(end)) = (before.exact_hvps, end.exact_hvps) {
        evaluations.exact_hvps = Some(end - before);
    }
    if let (Some(before), Some(end)) = (before.hessians, end.hessians) {
        evaluations.hessians = Some(end - before);
    }
    if let Some(before_gaussian) = before_gaussian {
        apply_surface_delta(record, before_gaussian, after);
    }
}

/// The determinant's bar without its continuum remainder. The two parts add up
/// to `det_bar` in `f64`, or to the next number above it when no `f64` rest
/// gives it exactly, and never to less.
fn determinant_rest(det_bar: f64, continuum: Option<f64>) -> f64 {
    let continuum = continuum.unwrap_or(0.0);
    let rest = det_bar - continuum;
    if continuum + rest < det_bar {
        rest.next_up()
    } else {
        rest
    }
}

fn record_from_cold(temperature: f64, rate: ColdRate, started: Instant) -> RateRecord {
    let (abandoned_forces, abandoned_hvps) = rate
        .carried_fallback
        .as_ref()
        .map_or((0, 0), |abandoned| (abandoned.forces, abandoned.hvps));
    RateRecord {
        temperature_k: temperature,
        status: "ok",
        recommended: None,
        unsettled: None,
        bend_left_out: None,
        warning: None,
        hidden_mode: None,
        formula: Some(RateFormula::Gaussian),
        ln_kappa: Some(rate.log_kappa),
        stopping_bar: StoppingBar {
            total: Some(rate.bar),
            continuum_estimate: rate.continuum_estimate,
            determinant: Some(determinant_rest(rate.det_bar, rate.continuum_estimate)),
            orbit: Some(rate.orbit_bar),
            roundoff: Some(rate.roundoff_bar),
            symmetry: Some(rate.symmetry_bar),
            unstable_mode: rate.unstable_bar,
            energies: rate.energy_bar,
            force_noise: rate.measured_noise.map(|noise| noise.size),
            force_noise_allowed: rate.measured_noise.map(|noise| noise.allowed),
            at_corner: rate.at_corner,
            ..StoppingBar::default()
        },
        evaluations: Evaluations {
            forces: rate.forces + abandoned_forces,
            hvps: rate.hvps + abandoned_hvps,
            saddle_hvps: rate.saddle_hvps,
            orbit_hvps: rate.orbit_hvps + abandoned_hvps,
            determinant_hvps: rate.det_hvps,
            orbit_fallback: rate.carried_fallback.map(|abandoned| abandoned.reason),
            determinant_fallback: None,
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
            meeting: rate.meeting,
            turning_points: None,
            course: None,
        },
        uniform: None,
        plain_refusal: None,
        bend: None,
        bend_estimate: None,
        soft_direction: None,
        straightening: None,
        bend_average: None,
        total_evaluations: None,
        internal_rotation: None,
        anharmonic: None,
        resonance: None,
        path_coupling: None,
        heavy_ends: None,
        refusal: None,
        wall_seconds: started.elapsed().as_secs_f64(),
        rate_constant: None,
        reactant_level: None,
        further_hill: None,
    }
}

fn refused(temperature: f64, error: SiError, started: Instant) -> RateRecord {
    RateRecord {
        temperature_k: temperature,
        status: "refused",
        recommended: None,
        unsettled: None,
        bend_left_out: None,
        warning: None,
        hidden_mode: None,
        formula: None,
        ln_kappa: None,
        stopping_bar: StoppingBar::default(),
        evaluations: Evaluations::default(),
        components: RateComponents::default(),
        orbit: OrbitSummary::default(),
        uniform: None,
        plain_refusal: None,
        bend: None,
        bend_estimate: None,
        soft_direction: None,
        straightening: None,
        bend_average: None,
        total_evaluations: None,
        internal_rotation: None,
        anharmonic: None,
        resonance: None,
        path_coupling: None,
        heavy_ends: None,
        refusal: Some(Refusal {
            kind: refusal_kind(&error).to_string(),
            reason: refusal_reason(&error),
        }),
        wall_seconds: started.elapsed().as_secs_f64(),
        rate_constant: None,
        reactant_level: None,
        further_hill: None,
    }
}

/// A row is refused when its status says so or a typed refusal is attached.
/// The surface-delta update, the JSON writer, and the CSV writer all use
/// this check, so a rate, bar, count, or log term is not published beside a refusal.
fn row_is_refused(status: &str, refusal_present: bool) -> bool {
    status == "refused" || refusal_present
}

/// The message of `error`, with the meaning of a code that does not say it.
fn refusal_reason(error: &SiError) -> String {
    match error {
        SiError::CosineLimit { .. } => format!(
            "{error}: the orbit does not reach the tolerance with the largest basis that can be checked; the limit is {} cosines",
            crate::orbit::COSINE_LIMIT
        ),
        SiError::ForceNoise {
            noise,
            allowed,
            target,
        } => format!(
            "{error}: {}. With this noise no target below {target:.0e} can be reached",
            too_noisy(*noise, *allowed, "accuracy that was asked for")
        ),
        _ => error.to_string(),
    }
}

/// The kind of a refusal that no other temperature of the run can avoid,
/// because all have the same forces.
const FORCE_NOISE: &str = "force-noise";

pub(crate) fn refusal_kind(error: &SiError) -> &'static str {
    match error {
        SiError::Value(_) => "invalid-input",
        SiError::Index { .. } | SiError::MorseBorder { .. } | SiError::ZeroModes { .. } => {
            "morse-index"
        }
        SiError::OutsidePredictionSupport(_) => "outside-prediction-support",
        SiError::OptimizerNotConverged { .. } | SiError::Continuation(_) | SiError::Resumed(_) => {
            "non-convergence"
        }
        SiError::Coarse(_) | SiError::CosineLimit { .. } => "insufficient-resolution",
        SiError::RouteUnavailable { .. } => "route-unavailable",
        SiError::Memory { .. } => "insufficient-memory",
        SiError::ForceNoise { .. } => FORCE_NOISE,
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
        OutputFormat::Csv => render_csv(report)
            .and_then(|table| rate_constant::add_columns(report, table))
            .and_then(|table| anharmonic::add_columns(report, table)),
        OutputFormat::Text => Ok(text::render(report)),
    }
}

/// A row whose plain rate was refused carries the refusal and no plain rate,
/// bar, count, or log term.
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
            .unwrap_or("")
            .to_string();
        let refusal_present = ["refusal", "plain_refusal"]
            .iter()
            .any(|key| matches!(row.get(*key), Some(item) if !item.is_null()));
        if !row_is_refused(&status, refusal_present) {
            continue;
        }
        for key in ["ln_kappa", "formula", "bend", "internal_rotation"] {
            if let Some(slot) = row.get_mut(key) {
                *slot = serde_json::Value::Null;
            }
        }
        // These belong to the rate of the row, whichever that is.
        let of_any_rate = [
            "target_met",
            "above_target",
            "force_noise",
            "force_noise_allowed",
        ];
        let has_rate = !row_is_refused(
            &status,
            matches!(row.get("refusal"), Some(item) if !item.is_null()),
        );
        let kept = has_rate.then(|| of_any_rate.map(|key| row["stopping_bar"][key].clone()));
        for key in ["stopping_bar", "evaluations", "components", "orbit"] {
            if let Some(object) = row.get_mut(key) {
                null_object_fields(object);
            }
        }
        for (key, value) in of_any_rate.into_iter().zip(kept.into_iter().flatten()) {
            row["stopping_bar"][key] = value;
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
        .write_record(
            crossover::header([
                "system",
                "command",
                "strictness",
                "kb_convention",
                "temperature_k",
                "status",
                "ln_kappa",
                "bar_total",
                "bar_continuum_estimate",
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
                "exact_hvps",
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
                "bar_products",
                "hessians",
                "target",
                "target_met",
                "bar_force_jump",
            ])
            .into_iter()
            .chain([
                "charge",
                "charge_note",
                "bar_energies",
                "force_noise",
                "force_noise_allowed",
                "uniform_bar_soft_modes",
                "reactant_level_bar_stiff_modes",
                "soft_direction_ratio",
                "soft_direction_shift",
                "soft_direction_bar",
                "soft_direction_refusal",
                "bar_soft_direction",
            ])
            .into_iter()
            .chain(further_hill::CSV_COLUMNS)
            .chain([
                "bar_force_error",
                "bend_bar_energies",
                "internal_rotation_bar_energies",
                "bar_unstable_mode",
            ]),
        )
        .map_err(|error| SiError::runtime(format!("serialize CSV header: {error}")))?;
    let charge = report.charge.as_ref();
    for row in &report.results {
        let refusal = row.refusal.as_ref();
        let refused = row_is_refused(row.status, refusal.is_some() || row.plain_refusal.is_some());
        let gp = row.evaluations.gpridge;
        let with_uniform = |plain| crossover::cells(row, plain);
        let bend = row.bend.clone().unwrap_or_default();
        let across = row.soft_direction.as_ref();
        let (integrated, gaussian) = (&bend.integrated, &bend.gaussian);
        let turn = row.internal_rotation.clone().unwrap_or_default();
        let count = |value: Option<usize>| {
            publish_cell(refused, value.map(|n| n.to_string()).unwrap_or_default())
        };
        let number = |value: Option<f64>| publish_cell(refused, optional(value));
        // These say something of a row with the uniform rate alone, too.
        let no_rate = row_is_refused(row.status, refusal.is_some());
        let of_any_rate = |value: Option<f64>| publish_cell(no_rate, optional(value));
        writer
            .write_record(
                with_uniform([
                    report.system.clone(),
                    format!("{:?}", report.command).to_lowercase(),
                    if row.status == NOISE_LIMITED {
                        "production".to_string()
                    } else {
                        format!("{:?}", report.strictness).to_lowercase()
                    },
                    match report.kb_convention {
                        KbConvention::Codata2018 => "codata2018".to_string(),
                        KbConvention::PreCodata => "pre_codata".to_string(),
                    },
                    row.temperature_k.to_string(),
                    row.status.to_string(),
                    publish_cell(refused, optional(row.ln_kappa)),
                    publish_cell(refused, optional(row.stopping_bar.total)),
                    publish_cell(refused, optional(row.stopping_bar.continuum_estimate)),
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
                    publish_cell(
                        refused,
                        row.evaluations
                            .exact_hvps
                            .map(|value| value.to_string())
                            .unwrap_or_default(),
                    ),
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
                    number(row.stopping_bar.products),
                    publish_cell(
                        refused,
                        row.evaluations
                            .hessians
                            .map(|value| value.to_string())
                            .unwrap_or_default(),
                    ),
                    report.target.to_string(),
                    publish_cell(
                        no_rate,
                        row.stopping_bar
                            .target_met
                            .map(|met| met.to_string())
                            .unwrap_or_default(),
                    ),
                    number(row.stopping_bar.force_jump),
                ])
                .into_iter()
                .chain([
                    charge
                        .and_then(|charge| charge.value)
                        .map(|value| value.to_string())
                        .unwrap_or_default(),
                    charge
                        .and_then(|charge| charge.note.clone())
                        .unwrap_or_default(),
                    number(row.stopping_bar.energies),
                    of_any_rate(row.stopping_bar.force_noise),
                    of_any_rate(row.stopping_bar.force_noise_allowed),
                    of_any_rate(crossover::soft_modes(row)),
                    optional(
                        row.reactant_level
                            .as_ref()
                            .and_then(|level| level.bar.stiff_modes),
                    ),
                    of_any_rate(across.and_then(|own| own.ratio)),
                    of_any_rate(across.and_then(|own| own.shift)),
                    of_any_rate(across.and_then(|own| own.bar)),
                    publish_cell(
                        no_rate,
                        across
                            .and_then(|own| own.refusal.clone())
                            .unwrap_or_default(),
                    ),
                    number(row.stopping_bar.soft_direction),
                ])
                .into_iter()
                .chain(further_hill::cells(row))
                .chain([
                    number(row.stopping_bar.force_error),
                    number(integrated.bar.energies),
                    number(turn.integrated.bar.energies),
                    number(row.stopping_bar.unstable_mode),
                ]),
            )
            .map_err(|error| SiError::runtime(format!("serialize CSV row: {error}")))?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("finish CSV: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

pub(crate) fn optional(value: Option<f64>) -> String {
    value
        .map(|number| format!("{number:.17e}"))
        .unwrap_or_default()
}

pub fn write_or_print(
    report: &WorkflowReport,
    format: OutputFormat,
    path: Option<&Path>,
) -> Result<(), SiError> {
    write_text(&render(report, format)?, path)
}

pub(crate) fn write_text(text: &str, path: Option<&Path>) -> Result<(), SiError> {
    match path {
        Some(path) => fs::write(path, text)
            .map_err(|error| SiError::runtime(format!("write {}: {error}", path.display()))),
        None => {
            print!("{text}");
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

/// `system.masses_amu` for each coordinate of `count` atoms.
fn masses_au(masses: Option<&[f64]>, count: usize, source: &str) -> Result<Vec<f64>, SiError> {
    let masses =
        masses.ok_or_else(|| SiError::value(format!("{source} geometry requires masses_amu")))?;
    if masses.len() != count {
        return Err(SiError::value(format!(
            "masses_amu must contain one value per {source} atom"
        )));
    }
    if masses.iter().any(|mass| !mass.is_finite() || *mass <= 0.0) {
        return Err(SiError::value(
            "masses_amu values must be positive and finite",
        ));
    }
    let mut masses_au = Vec::with_capacity(3 * count);
    for mass in masses {
        let mass = finite_after_conversion(
            mass * AMU,
            "masses_amu values must be finite after conversion to atomic units",
        )?;
        masses_au.extend_from_slice(&[mass, mass, mass]);
    }
    Ok(masses_au)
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
    let mut frames = ConFrameIterator::new(&text);
    let frame = (frames.next())
        .ok_or_else(|| SiError::value(format!("{}: no CON frame", path.display())))?
        .map_err(|error| {
            let mut message = format!("{}: {error}", path.display());
            if let (true, Some(angles)) = (message.contains("cell angles"), text.lines().nth(3)) {
                message += &format!(" (angles {})", angles.trim());
            }
            SiError::value(message)
        })?;
    if frame.atom_data.is_empty() {
        return Err(SiError::value(
            "CON geometry must contain at least one atom",
        ));
    }
    if frames.next().is_some() {
        return Err(more_than_one_geometry(path, frame.atom_data.len(), ""));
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
    let cell_angstrom = con_cell(&frame.header)?;
    Ok(Geometry {
        symbols,
        coordinates_bohr,
        masses_au,
        cell_angstrom,
        periodic_axes: con_periodic_axes(&frame.header, &cell_angstrom)?,
        fixed: frame
            .atom_data
            .iter()
            .flat_map(|atom| atom.fixed())
            .collect(),
    })
}

/// Refuse an axis that is open and has a length. The rgpot engine interface has
/// the lattice vectors only, so the engine would repeat the atoms along it. An
/// engine that is told the open axes needs no refusal.
fn refuse_open_axes(geometry: &Geometry) -> Result<(), SiError> {
    let open: Vec<_> = (0..3)
        .filter(|&axis| !geometry.periodic_axes[axis] && has_length(&geometry.cell_angstrom, axis))
        .map(|axis| ["a", "b", "c"][axis])
        .collect();
    if open.is_empty() {
        return Ok(());
    }
    let (axes, them) = match open.len() {
        1 => (format!("axis {}", open[0]), "it"),
        _ => (format!("axes {}", open.join(", ")), "them"),
    };
    Err(SiError::value(format!(
        "the pbc metadata of the CON file leaves {axes} open, but an rgpot engine cannot be told so and would repeat the atoms along {them}; if there is enough empty space along {them} for the images not to matter, mark {them} as periodic in pbc"
    )))
}

/// The angles of a cell that is not rectangular, for a message.
fn skew_angles(cell: &[f64; 9]) -> Option<String> {
    let skew = (0..9).any(|entry| entry % 4 != 0 && cell[entry] != 0.0);
    skew.then(|| {
        let row = |axis: usize| [cell[3 * axis], cell[3 * axis + 1], cell[3 * axis + 2]];
        let (_, [alpha, beta, gamma]) = lengths_and_angles([row(0), row(1), row(2)]);
        format!("alpha = {alpha:.4}, beta = {beta:.4}, gamma = {gamma:.4} degrees")
    })
}

/// Whether an engine reads only the diagonal of a cell that is not
/// rectangular. The engine ABI has no flag for this. The test moves a lattice
/// vector by one part in a hundred, first along its diagonal entry and then
/// along the others: an engine that answers to the first and not to the
/// second does not see the angles. An atom that feels no image answers to
/// neither, and either cell is right for it.
fn reads_only_the_diagonal(
    cell: &[f64; 9],
    mut force: impl FnMut(&[f64; 9]) -> Result<(f64, Vec<f64>), SiError>,
) -> Result<bool, SiError> {
    let (energy, gradient) = force(cell)?;
    let mut change = |moved: &[f64; 9]| {
        // A moved cell that the engine refuses decides nothing.
        force(moved).map_or(f64::NAN, |(e, g)| {
            g.iter()
                .zip(&gradient)
                .fold((e - energy).abs(), |sum, (new, old)| {
                    sum + (new - old).abs()
                })
        })
    };
    for axis in 0..3 {
        let row = 3 * axis..3 * axis + 3;
        let step = 0.01 * cell[row.clone()].iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut stretched = *cell;
        stretched[4 * axis] += step;
        let mut sheared = *cell;
        for entry in row.filter(|entry| entry % 4 != 0 && cell[*entry] != 0.0) {
            sheared[entry] += step;
        }
        if sheared == *cell {
            continue;
        }
        let stretch = change(&stretched);
        if stretch > 0.0 && change(&sheared) <= 1e-6 * stretch {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A count that misses atoms and the first of several geometries look the same
/// from here, and either could be another system than the one that was meant.
/// `first` says where the first geometry is.
fn more_than_one_geometry(path: &Path, atoms: usize, first: &str) -> SiError {
    SiError::value(format!(
        "{} goes on after atom {atoms}, the last one that its header counts: the count is wrong, \
         or the file has more than one geometry. To use one frame of a trajectory, copy it to a \
         file of its own{first}",
        path.display()
    ))
}

pub(crate) fn read_xyz(path: &Path, masses: Option<&[f64]>) -> Result<Geometry, SiError> {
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
    let masses_au = masses_au(masses, count, "XYZ")?;
    let mut symbols = Vec::with_capacity(count);
    let mut coordinates_bohr = Vec::with_capacity(3 * count);
    for (atom, line) in lines.by_ref().take(count).enumerate() {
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
    }
    if symbols.len() != count {
        return Err(SiError::value("XYZ has fewer atoms than its header"));
    }
    if lines.any(|line| !line.trim().is_empty()) {
        let first = format!(". The first one is the first {} lines", count + 2);
        return Err(more_than_one_geometry(path, count, &first));
    }
    let fixed = vec![false; coordinates_bohr.len()];
    Ok(Geometry {
        symbols,
        coordinates_bohr,
        masses_au,
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed,
    })
}

/// The last search of [`seek_step`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sought {
    No,
    /// For the row of this `beta`.
    For(f64),
    /// The row was refused again with the step that was found. What limits it is noise, and the
    /// run looks for no other step.
    InVain,
}

/// What [`EngineSurface::shorten`] multiplies the step of the four-call products by.
const SHORTER_STEP: f64 = 1.0 / 4.0;
/// The shortest step in parts of the first one, about the default of the two-call products.
const SHORTEST_STEP: f64 = 1.0 / 16.0;
/// What noise in the forces multiplies the first step by.
const LONGER_STEPS: [f64; 2] = [8.0, 4.0];

/// Errors of one component of a force, in hartree/bohr, from which on products take the longer
/// steps in [`LONGER_STEPS`]. With 2e-7 the default step leaves an error of 4e-5 hartree/bohr²
/// in a product, more than the longer one adds on the surfaces tried.
const NOISE_FOR_LONGER_STEPS: [f64; 2] = [1.0e-5, 2.0e-7];
/// Largest such error that is noise, in hartree/bohr. More belongs to different electronic
/// states.
const LARGEST_NOISE: f64 = 1.0e-4;
/// A path is rough all along when its largest fifth difference is at most this many times the
/// median one. One jump leaves most of them small.
const EVENLY_ROUGH: f64 = 4.0;
/// How far the two differences of a product may be apart, by what noise makes typical.
const NOISE_ROOM: f64 = 4.0;
/// How much larger than the known noise a new sample is that changes it.
const MORE_NOISE: f64 = 1.2;

/// Weights of a fifth difference.
const BINOMIALS: [f64; 6] = [-1.0, 5.0, -10.0, 10.0, -5.0, 1.0];

/// What a surface shows on a path besides its smooth course.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rough {
    Not,
    /// The gradient alone jumps somewhere, as at a kink.
    Kink,
    /// The energy jumps somewhere, whatever the gradient does.
    Jump,
    /// Every part of the path carries an error of this size in the components of the gradient,
    /// in hartree/bohr.
    Noise(f64),
}

impl Rough {
    fn jumps(self) -> bool {
        matches!(self, Self::Kink | Self::Jump)
    }
}

/// Intervals that [`EngineSurface::roughness`] cuts the displacements of a product into, one after
/// the other.
const LINE_INTERVALS: [i32; 4] = [16, 32, 64, 128];
/// The same for an orbit from one turning point to the other.
const ORBIT_INTERVALS: [i32; 5] = [32, 64, 128, 256, 512];

/// `RgpotEngineCaps::reentrancy` of an engine with one calculation per process.
const PROCESS_SERIAL: i32 = 2;
/// An engine slower than this is not asked for a larger cell.
const SLOW_ENGINE_SECONDS: f64 = 10.0;

/// Absolute fifth differences of the energy and of the gradient in each six neighbours of
/// `course`, and the error of one component of the gradient that leaves the latter.
fn fifth_differences(course: &[(f64, Vec<f64>)]) -> (Vec<(f64, f64)>, f64) {
    let mut squares = 0.0;
    let mut count = 0;
    let differences = (course.windows(BINOMIALS.len()))
        .map(|window| {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; window[0].1.len()];
            for ((value, slopes), weight) in window.iter().zip(BINOMIALS) {
                energy += weight * value;
                for (sum, slope) in gradient.iter_mut().zip(slopes) {
                    *sum += weight * slope;
                }
            }
            let size = length(&gradient);
            squares += size * size;
            count += gradient.len();
            (energy.abs(), size)
        })
        .collect();
    let amplified: f64 = BINOMIALS.iter().map(|weight| weight * weight).sum();
    (differences, (squares / (amplified * count as f64)).sqrt())
}

/// A product with the way to it: another step gives another number.
type Asked = (HvpSource, Row);

/// Energies and forces by the bits of the geometry.
type Forces = HashMap<Vec<u64>, (f64, Vec<f64>)>;

pub(crate) struct EngineSurface {
    engine: EnginePotential,
    atomic_numbers: Vec<i32>,
    cell: [f64; 9],
    calls: u64,
    exact_products: u64,
    hessians: u64,
    /// Length of the largest product along a unit vector that was in order, in atomic units.
    largest_curvature: f64,
    /// Calls of the engine library, where a batch is one.
    rounds: u64,
    /// Most geometries in one call for forces. One where the engine has no
    /// batches.
    batch: usize,
    /// The same for exact products.
    product_batch: usize,
    /// Products of [`Self::expect`] that were not asked for yet, in order.
    ready: VecDeque<(Asked, Vec<f64>)>,
    /// Products that were asked for one at a time. The saddle point is
    /// analysed more than once, each time by a recurrence that needs one
    /// product to choose the next. Empty without batches.
    alone: Vec<(Asked, Vec<f64>)>,
    /// Whether the run chose the step of the four-call products, and may then shorten it.
    own_step: bool,
    /// The step that the run chose, in parts of the first one.
    factor: f64,
    /// Error of one component of a force that changes from one geometry to the next, in
    /// hartree/bohr, where the products showed it. Otherwise zero.
    noise: f64,
    /// Whether [`Self::lengthen_steps`] measured it.
    measured: bool,
    /// Whether a row that noise kept from `certified` made the run look for a shorter step.
    sought: Sought,
    /// The `beta` of a row that this search did not help, and the steps that it has yet to
    /// try, the last one first. It tries each once, so that it does not start again for ever.
    untried: (f64, Vec<f64>),
    /// The step before a shorter one made the bar of a certified row narrower.
    before_narrow: Option<f64>,
    /// A jump was seen where products disagreed or on an orbit. The run then keeps the first
    /// step, which is less likely to miss one.
    jumped: bool,
    /// Every answer by its geometry, for a run where one costs more than the
    /// memory. `None` asks the engine each time.
    known: Option<Forces>,
    /// The last step error of a rate was measured next to a kink. A shorter step does not help there.
    kept_a_kink: bool,
    /// Differenced products that were in order only with one of [`OTHER_PRODUCT_STEPS`].
    other_steps: u64,
    /// The line of the last one of them.
    mixed: Option<Line>,
    /// Whether the orbit was seen to be smooth after that one.
    smooth_orbit: bool,
    /// Differences disagreed on a smooth surface, and the step cannot be shortened.
    too_long: bool,
    /// What was last said of a jump or of a step that is too long.
    misfit: Option<String>,
    /// The points of the last differenced product: their distance from the middle, and the
    /// energies on both sides.
    beside: Vec<[f64; 3]>,
}

/// The displacements of a differenced product.
struct Line {
    x: Vec<f64>,
    unit: Vec<f64>,
    /// The longest one with the first step.
    longest: f64,
}

impl Line {
    /// From one end of the displacements with any step to the other.
    fn at(&self, share: f64) -> Vec<f64> {
        let reach = (OTHER_PRODUCT_STEPS.into_iter()).fold(1.0_f64, |far, f| far.max(f));
        let place = reach * self.longest * (2.0 * share - 1.0);
        (self.x.iter().zip(&self.unit))
            .map(|(point, direction)| point + place * direction)
            .collect()
    }
}

impl EngineSurface {
    fn open(
        engine: &Path,
        config: &Path,
        check_images: bool,
        geometry: &Geometry,
    ) -> Result<Self, SiError> {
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
        refuse_open_axes(geometry)?;
        let load = || {
            Ok(Self {
                engine: unsafe { EnginePotential::load(engine, &bytes) }
                    .map_err(|error| SiError::runtime(format!("rgpot engine: {error}")))?,
                atomic_numbers: atomic_numbers.clone(),
                cell: geometry.cell_angstrom,
                calls: 0,
                exact_products: 0,
                hessians: 0,
                largest_curvature: 0.0,
                rounds: 0,
                batch: 1,
                product_batch: 1,
                ready: VecDeque::new(),
                alone: Vec::new(),
                own_step: false,
                factor: 1.0,
                noise: 0.0,
                measured: false,
                sought: Sought::No,
                untried: (0.0, Vec::new()),
                before_narrow: None,
                jumped: false,
                known: None,
                kept_a_kink: false,
                other_steps: 0,
                mixed: None,
                smooth_orbit: false,
                too_long: false,
                misfit: None,
                beside: Vec::new(),
            })
        };
        if let Some(angles) = skew_angles(&geometry.cell_angstrom) {
            // An instance of its own, so that an engine that learns from its
            // calls does not learn from the moved cells.
            let mut probe: Self = load()?;
            let diagonal = reads_only_the_diagonal(&geometry.cell_angstrom, |cell| {
                probe.cell = *cell;
                probe.one(&geometry.coordinates_bohr)
            })?;
            if diagonal {
                return Err(SiError::value(format!(
                    "the rgpot engine ignores the cell angles {angles}: it reads only the diagonal of the cell matrix, so the rate would be that of another cell. The TIP4P, SPC/E, TIP4P-Pt and EAM potentials of rgpot read the full cell from rgpot 3.10.0 on"
                )));
            }
        }
        if check_images && crate::pbc::short_axes(&geometry.cell_angstrom) != [false; 3] {
            load()?.require_every_image(geometry)?;
        }
        load()
    }

    /// Send up to `most` geometries in one call where the engine says that it
    /// answers many together.
    fn use_batches(&mut self, most: usize) {
        let caps = self.engine.caps().unwrap_or_default();
        self.batch = if caps.batched { most } else { 1 };
        self.product_batch = if caps.jet_order > 0 { self.batch } else { 1 };
    }

    /// Refuse an engine that counts too few periodic images in a short cell.
    /// `self` is an instance of its own, as in [`Self::open`].
    fn require_every_image(mut self, geometry: &Geometry) -> Result<(), SiError> {
        // An engine that gives no capabilities is taken as periodic.
        let caps = self.engine.caps().unwrap_or(EngineCaps {
            periodic: true,
            ..EngineCaps::default()
        });
        if !caps.periodic {
            return Ok(());
        }
        let skipped = |why: &str| {
            eprintln!("spectral-instanton: the cell is short, and whether the rgpot engine counts every periodic image was not checked: {why}");
            Ok(())
        };
        if caps.reentrancy == PROCESS_SERIAL {
            return skipped(
                "it runs one calculation at a time, as programs for electronic structure do",
            );
        }
        let started = Instant::now();
        self.one(&geometry.coordinates_bohr)?;
        let seconds = started.elapsed().as_secs_f64();
        if seconds > SLOW_ENGINE_SECONDS {
            return skipped(&format!("one call takes {seconds:.0} s, and the check needs a cell with up to eight times the atoms"));
        }
        let numbers = self.atomic_numbers.clone();
        let check = crate::pbc::doubled_cell(
            &geometry.coordinates_bohr,
            &numbers,
            &geometry.cell_angstrom,
            |x, numbers, cell| {
                self.atomic_numbers = numbers.to_vec();
                self.cell = *cell;
                self.one(x)
            },
        )?;
        let difference = match check {
            crate::pbc::DoubledCell::Same => return Ok(()),
            crate::pbc::DoubledCell::Refused(error) => {
                return skipped(&format!("it does not take the doubled cell ({error})"))
            }
            crate::pbc::DoubledCell::NotPeriodic => {
                return skipped("the energy or the forces change when some atoms move by a lattice vector, so it does not take the system as periodic")
            }
            crate::pbc::DoubledCell::Differs(difference) => difference,
        };
        let axes: Vec<_> = (0..3)
            .filter(|&axis| difference.axes[axis])
            .map(|axis| ["a", "b", "c"][axis])
            .collect();
        let force = ANGSTROM_TO_BOHR / EV_TO_HARTREE;
        Err(SiError::value(format!(
            "the rgpot engine misses periodic images in this short cell: with the cell doubled along {} it gives {:.6} eV per cell in place of {:.6} eV, and a force differs by up to {:.1e} eV/Angstrom (the same cell moved by a lattice vector differs by {:.1e} eV and {:.1e} eV/Angstrom). An engine that takes only the nearest image needs a cell whose faces are at least twice its cutoff apart; the classical potentials of rgpot count every image from rgpot 3.10.0 on, but not in a cell with a length of zero: give that axis a long length with vacuum in place of the zero. If the engine is right and its energy is meant to depend on the cell, as in electronic structure with one k-point, set check_periodic_images = false beside engine",
            axes.join(", "),
            difference.doubled / EV_TO_HARTREE,
            difference.single / EV_TO_HARTREE,
            difference.gradient * force,
            difference.energy_noise / EV_TO_HARTREE,
            difference.gradient_noise * force,
        )))
    }

    /// Energies and gradients at `points`, in batches where the engine has
    /// them.
    fn many(&mut self, points: &[Vec<f64>]) -> Result<Vec<(f64, Vec<f64>)>, SiError> {
        let Some(mut known) = self.known.take() else {
            return self.ask_many(points);
        };
        let mut missing = Vec::new();
        let mut asked = HashSet::new();
        for point in points {
            let key = bits(point);
            if !known.contains_key(&key) && asked.insert(key) {
                missing.push(point.clone());
            }
        }
        let answers = self.ask_many(&missing).map(|answers| {
            known.extend(missing.iter().map(|point| bits(point)).zip(answers));
            points.iter().map(|x| known[&bits(x)].clone()).collect()
        });
        self.known = Some(known);
        answers
    }

    fn ask_many(&mut self, points: &[Vec<f64>]) -> Result<Vec<(f64, Vec<f64>)>, SiError> {
        self.in_batches(
            points,
            |engine| &mut engine.batch,
            Self::together,
            |engine, point| engine.ask(point),
        )
    }

    /// The answers to `all`, at most `limit` in one call of `together`. A batch
    /// that fails is halved, so that one too large for the memory of the device
    /// gets through, and a geometry that the engine refuses is found and
    /// reported by `one`. The largest part that got through is the new limit.
    fn in_batches<Q, A>(
        &mut self,
        all: &[Q],
        limit: fn(&mut Self) -> &mut usize,
        together: fn(&mut Self, &[Q]) -> Result<Vec<A>, EngineError>,
        one: fn(&mut Self, &Q) -> Result<A, SiError>,
    ) -> Result<Vec<A>, SiError> {
        let mut answers = Vec::with_capacity(all.len());
        let mut rest = all;
        while !rest.is_empty() {
            let (now, later) = rest.split_at(rest.len().min((*limit(self)).max(1)));
            rest = later;
            if let [single] = now {
                answers.push(one(self, single)?);
                continue;
            }
            match together(self, now) {
                Ok(more) => answers.extend(more),
                // rgpot-core gives the code of the engine for a batch of forces.
                Err(
                    EngineError::Unsupported { .. }
                    | EngineError::Recoverable {
                        code: ENGINE_ERR_UNSUPPORTED,
                        ..
                    },
                ) => {
                    *limit(self) = 1;
                    answers.extend(self.in_batches(now, limit, together, one)?);
                }
                Err(_) => {
                    let (first, second) = now.split_at(now.len().div_ceil(2));
                    let mut largest = 1;
                    for half in [first, second] {
                        // Only single geometries got through so far: one of
                        // them may be at fault, and not the size.
                        *limit(self) = if largest > 1 { largest } else { half.len() };
                        answers.extend(self.in_batches(half, limit, together, one)?);
                        largest = largest.max(*limit(self));
                    }
                    *limit(self) = largest;
                }
            }
        }
        Ok(answers)
    }

    fn together(&mut self, points: &[Vec<f64>]) -> Result<Vec<(f64, Vec<f64>)>, EngineError> {
        let positions: Vec<f64> = points.iter().flat_map(|x| angstrom(x)).collect();
        self.rounds += 1;
        let answers = self.engine.force_batch(
            &self.atomic_numbers,
            &positions,
            &self.cell.repeat(points.len()),
        )?;
        self.calls += points.len() as u64;
        Ok(answers
            .into_iter()
            .map(|answer| atomic_units(answer.energy, answer.forces))
            .collect())
    }

    fn one(&mut self, coordinates: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let Some(mut known) = self.known.take() else {
            return self.ask(coordinates);
        };
        let answer = match known.entry(bits(coordinates)) {
            Entry::Occupied(answer) => Ok(answer.get().clone()),
            Entry::Vacant(free) => self
                .ask(coordinates)
                .map(|answer| free.insert(answer).clone()),
        };
        self.known = Some(known);
        answer
    }

    fn ask(&mut self, coordinates: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.calls += 1;
        self.rounds += 1;
        let positions = angstrom(coordinates);
        let result = self
            .engine
            .force(&EngineRequest {
                positions: &positions,
                atomic_numbers: &self.atomic_numbers,
                box_matrix: &self.cell,
            })
            .map_err(|error| {
                let cell = skew_angles(&self.cell)
                    .map(|angles| format!(" (cell angles {angles})"))
                    .unwrap_or_default();
                SiError::runtime(format!("rgpot force: {error}{cell}"))
            })?;
        Ok(atomic_units(result.energy, result.forces))
    }

    fn has_exact_products(&self) -> bool {
        self.engine.caps().is_ok_and(|caps| caps.analytic_hvp)
    }

    fn exact_product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.exact_products += 1;
        self.engine_product(&angstrom(x), v)
    }

    fn engine_product(&mut self, positions: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.rounds += 1;
        let product = self
            .engine
            .hvp(
                &EngineRequest {
                    positions,
                    atomic_numbers: &self.atomic_numbers,
                    box_matrix: &self.cell,
                },
                v,
            )
            .map_err(|error| SiError::runtime(format!("rgpot hvp: {error}")))?;
        Ok(product.into_iter().map(|value| value * PRODUCT).collect())
    }

    /// The Hessian from the exact products along every coordinate. An engine
    /// that keeps the Hessian of its last geometry, such as that of NWChem,
    /// calculates it once for all of them.
    fn whole_hessian(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        self.hessians += 1;
        let d = x.len();
        let axes: Vec<_> = unit_directions(x).collect();
        let counted = self.exact_products;
        let products = self.exact_products(&axes);
        self.exact_products = counted;
        let mut hessian = vec![0.0; d * d];
        for (column, product) in products?.into_iter().enumerate() {
            if product.len() != d {
                return Err(SiError::value("Hessian action length"));
            }
            for (row, value) in product.into_iter().enumerate() {
                hessian[row * d + column] = value;
            }
        }
        Ok(hessian)
    }

    /// Central differences of the gradient of every pair along the unit vector
    /// of its direction, one for each of `widths`. `fit` also gets the change of
    /// the energy over each less the integral of the two gradients. A pair
    /// whose differences do not `fit` met a gradient of another electronic
    /// state and is taken again with other steps, before the next pair is
    /// judged: `fit` may depend on the pairs before it, and the answer must not
    /// depend on the size of a batch. `None` where noise in the forces changed
    /// the step, and the caller asks again with it.
    ///
    /// Where they fit with no step, `keep` gets the differences of the first one and what the
    /// surface does on their line, and says whether they stay.
    fn central_differences(
        &mut self,
        pairs: &[Row],
        widths: &[f64],
        nominal: f64,
        fit: impl Fn(&mut Self, &[(Vec<f64>, f64)], f64) -> bool,
        mut keep: impl FnMut(&mut Self, &[(Vec<f64>, f64)], Rough) -> Result<bool, SiError>,
    ) -> Result<Option<Vec<Vec<Vec<f64>>>>, SiError> {
        let around = |x: &[f64], unit: &[f64], factor: f64| -> Vec<Vec<f64>> {
            let steps = widths.iter().flat_map(|width| {
                let step = factor * width;
                [step, -step]
            });
            let moved = |step: f64| x.iter().zip(unit).map(|(x, v)| x + step * v).collect();
            steps.map(moved).collect()
        };
        let unit = |v: &[f64]| {
            let norm = length(v);
            if norm <= f64::EPSILON {
                return None;
            }
            Some(v.iter().map(|value| value / norm).collect::<Vec<_>>())
        };
        let units: Vec<_> = pairs.iter().map(|(_, v)| unit(v)).collect();
        let points: Vec<_> = pairs
            .iter()
            .zip(&units)
            .filter_map(|((x, _), unit)| Some(around(x, unit.as_ref()?, 1.0)))
            .flatten()
            .collect();
        let mut answers = self.many(&points)?.into_iter();
        let mut found = Vec::with_capacity(pairs.len());
        for ((x, _), unit) in pairs.iter().zip(&units) {
            let Some(unit) = unit else {
                found.push(vec![vec![0.0; x.len()]; widths.len()]);
                continue;
            };
            let mut sides: Vec<_> = answers.by_ref().take(2 * widths.len()).collect();
            let line = || Line {
                x: x.clone(),
                unit: unit.clone(),
                longest: widths.iter().copied().fold(0.0, f64::max),
            };
            let mut factor = 1.0;
            let mut first = None;
            let mut others = OTHER_PRODUCT_STEPS.into_iter();
            loop {
                let differences: Vec<_> = sides
                    .chunks_exact(2)
                    .zip(widths)
                    .map(|(sides, width)| {
                        central_difference(&sides[0], &sides[1], unit, factor * width)
                    })
                    .collect();
                if fit(self, &differences, factor) {
                    if self.may_be_noisy(&differences, widths) && self.lengthen_steps(x, unit)? {
                        return Ok(None);
                    }
                    if factor != 1.0 {
                        self.other_steps += 1;
                        self.mixed = Some(line());
                        self.smooth_orbit = false;
                    }
                    let points = sides.chunks_exact(2).zip(widths);
                    self.beside = points
                        .map(|(sides, width)| [factor * width, sides[0].0, sides[1].0])
                        .collect();
                    found.push(differences.into_iter().map(|(along, _)| along).collect());
                    break;
                }
                let first = first.get_or_insert(differences);
                let Some(next) = others.next() else {
                    // The surface bends within the longer step, which would pass for a jump.
                    if self.own_step && self.factor > 1.0 {
                        self.change_step(1.0);
                        return Ok(None);
                    }
                    let rough = self.roughness_along(&line())?;
                    if let Rough::Noise(size) = rough {
                        if size > MORE_NOISE * self.noise {
                            if self.take_noise(size) {
                                return Ok(None);
                            }
                            // The differences may be further apart now.
                            others = OTHER_PRODUCT_STEPS.into_iter();
                            continue;
                        }
                    }
                    if keep(self, first, rough)? {
                        found.push(first.drain(..).map(|(along, _)| along).collect());
                        break;
                    }
                    if !rough.jumps() {
                        return Err(self.shorten_step(nominal));
                    }
                    self.jumped = true;
                    return Err(self.surface_at_fault(format!(
                        "the gradients of the engine near one geometry do not belong to one smooth surface: the Hessian-vector product along one direction stays inconsistent with {} different steps. {WRONG_STATE}{START_AGAIN}",
                        1 + OTHER_PRODUCT_STEPS.len(),
                    )));
                };
                factor = next;
                sides = self.many(&around(x, unit, factor))?;
            }
        }
        Ok(Some(found))
    }

    /// Keep the noise of the forces. The first time, products take a longer step from here on
    /// where the run chooses it and the noise is worth it. Whether they do.
    fn take_noise(&mut self, size: f64) -> bool {
        let first = self.noise == 0.0;
        self.noise = size;
        let longer = (LONGER_STEPS.into_iter().zip(NOISE_FOR_LONGER_STEPS))
            .find(|(_, from)| size >= *from)
            .filter(|_| first && self.own_step && self.factor == 1.0 && !self.jumped);
        let Some((factor, _)) = longer else {
            return false;
        };
        self.change_step(factor);
        true
    }

    fn change_step(&mut self, factor: f64) {
        self.factor = factor;
        self.mixed = None;
        self.ready.clear();
        self.alone.clear();
    }

    /// Whether the two differences of a product may carry noise that is worth a longer step.
    ///
    /// The change of the energy misses the integral of the gradients by the cube of the step on
    /// a smooth surface. That cancels between a step and twice of it, and what is left is the
    /// noise of the four gradients along the line.
    fn may_be_noisy(&self, differences: &[(Vec<f64>, f64)], widths: &[f64]) -> bool {
        let ([(_, narrow), (_, wide)], [step, _]) = (differences, widths) else {
            return false;
        };
        let typical = (2.0_f64 * (4.0 + 64.0)).sqrt() * step * NOISE_FOR_LONGER_STEPS[1];
        (wide - 8.0 * narrow).abs() >= typical
    }

    /// See [`Pes::lengthen_steps`]. The noise is measured on the line of a product, once.
    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        const NODES: i32 = 8;
        let norm = length(v);
        if !self.own_step || self.measured || self.factor != 1.0 || norm <= f64::EPSILON {
            return Ok(false);
        }
        let line = |node: i32| -> Vec<f64> {
            let place = 2.0 * FOUR_CALL_STEP_BOHR * f64::from(node) / f64::from(NODES);
            (x.iter().zip(v))
                .map(|(x, v)| x + place * v / norm)
                .collect()
        };
        let points: Vec<_> = (-NODES..=NODES).map(line).collect();
        let size = line_noise::noise_on(&self.many(&points)?)?;
        // More than noise can be says nothing about the noise elsewhere.
        self.measured = size <= LARGEST_NOISE;
        let worth_it = self.measured && size >= NOISE_FOR_LONGER_STEPS[1];
        Ok(worth_it && self.take_noise(size))
    }

    /// How rough the energy and the gradient are on a path, which `at` gives from 0 to 1 and a
    /// little beyond. `levels` are the numbers of intervals to cut it into.
    ///
    /// The fifth differences of values at even distances `h` are `h⁵` times the fifth
    /// derivative where the surface is smooth, and shrink by 32 with half the distance. A jump
    /// of size `j` puts `j, -4j, 6j, -4j, j` into five in a row at any distance. What the
    /// smooth part adds hardly changes from one to the next and cannot hide that, so no jump
    /// above a fifth of the limits is left once all of them are below. The path is longer
    /// by four intervals at both ends, for a jump next to an end to be in five of them too.
    /// Noise is in all of them.
    fn roughness(
        &mut self,
        levels: &[i32],
        at: impl Fn(f64) -> Vec<f64>,
    ) -> Result<Rough, SiError> {
        let finest = levels[levels.len() - 1];
        let mut known = std::collections::BTreeMap::new();
        let mut before = f64::INFINITY;
        let mut rough = Rough::Jump;
        for &intervals in levels {
            let stride = finest / intervals;
            let nodes: Vec<i32> = (-4..=intervals + 4).map(|node| node * stride).collect();
            for node in &nodes {
                if let std::collections::btree_map::Entry::Vacant(entry) = known.entry(*node) {
                    let point = at(f64::from(*node) / f64::from(finest));
                    entry.insert(self.one(&point)?);
                }
            }
            let course: Vec<_> = nodes.iter().map(|node| known[node].clone()).collect();
            let (differences, noise) = fifth_differences(&course);
            let size = |(energy, gradient): &(f64, f64)| {
                (energy / LARGEST_ENERGY_JUMP).max(gradient / SMALLEST_GRADIENT_JUMP)
            };
            let mut sizes: Vec<f64> = differences.iter().map(size).collect();
            if !sizes.iter().all(|size| size.is_finite()) {
                return Ok(Rough::Jump);
            }
            sizes.sort_by(f64::total_cmp);
            let (median, largest) = (sizes[sizes.len() / 2], sizes[sizes.len() - 1]);
            if largest <= 1.0 {
                return Ok(Rough::Not);
            }
            let even = largest <= EVENLY_ROUGH * median && noise <= LARGEST_NOISE;
            let energies = differences.iter().map(|(energy, _)| energy);
            rough = match energies.fold(0.0, |most: f64, e| most.max(*e)) <= LARGEST_ENERGY_JUMP {
                true if even => Rough::Noise(noise),
                true => Rough::Kink,
                false => Rough::Jump,
            };
            // Half the distance leaves a jump, or noise, as large as it was.
            if largest > 0.5 * before {
                return Ok(rough);
            }
            before = largest;
        }
        Ok(rough)
    }

    /// How rough the surface is on `line`. One that jumped before does so everywhere.
    fn roughness_along(&mut self, line: &Line) -> Result<Rough, SiError> {
        if self.jumped {
            return Ok(Rough::Jump);
        }
        self.roughness(&LINE_INTERVALS, |share| line.at(share))
    }

    /// A step that fits everywhere, in place of one that some products could not take. The
    /// surface has no jump where the last one of them was. A jump there can be beside the
    /// orbit, so it says nothing about other products, and [`Self::check_orbit`] looks for
    /// one on the orbit. Where it found none, the last line is not asked: it can reach a jump
    /// past the end of the orbit while the step was too long for the other products.
    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        let before = self.factor;
        if let Some(line) = self.mixed.take().filter(|_| self.own_step && !self.jumped) {
            let rough = if self.smooth_orbit {
                Rough::Not
            } else {
                self.roughness(&LINE_INTERVALS, |share| line.at(share))?
            };
            match rough {
                Rough::Not => {
                    self.shorten();
                }
                Rough::Noise(size) if size > self.noise => {
                    self.take_noise(size);
                }
                Rough::Noise(_) | Rough::Kink | Rough::Jump => (),
            }
        }
        Ok(self.factor != before)
    }

    /// The step of the products where it is not the first one, in bohr.
    fn changed_step(&self) -> Option<f64> {
        (self.step_factor() != 1.0).then(|| self.step_factor() * FOUR_CALL_STEP_BOHR)
    }

    fn can_be_shorter(&self) -> bool {
        self.own_step && self.factor > SHORTEST_STEP
    }

    /// Take the next shorter step, where the run chooses it and has one.
    fn shorten(&mut self) -> bool {
        let shorter = self.can_be_shorter();
        if shorter {
            // A longer step for noise goes back to the first one.
            let next = (SHORTER_STEP * self.factor).clamp(SHORTEST_STEP, 1.0);
            self.change_step(if self.factor > 1.0 { 1.0 } else { next });
        }
        shorter
    }

    /// Refuse an orbit on which the surface jumps, where the products have a shorter step. The
    /// step was too long where a product failed first, and the jump can be at another place that
    /// the shorter displacements do not reach.
    ///
    /// With the first step nothing is refused. Where products took different steps, the first
    /// one then stays for an orbit with a jump.
    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        let first_step = self.factor >= 1.0;
        if self.jumped || first_step && self.mixed.is_none() {
            return Ok(());
        }
        let rough = self.roughness(&ORBIT_INTERVALS, |share| at(share * std::f64::consts::PI))?;
        if first_step {
            self.mixed.take_if(|_| rough.jumps());
            self.smooth_orbit = rough == Rough::Not;
            return Ok(());
        }
        self.jumped = rough.jumps();
        if !self.jumped {
            return Ok(());
        }
        Err(self.surface_at_fault(format!(
            "the gradients of the engine on the orbit do not belong to one smooth surface: the energy or the gradient jumps there. {WRONG_STATE}{START_AGAIN}"
        )))
    }

    /// The error of a product whose differences do not agree with the step `failed` on a
    /// smooth surface. Where the run chose the step, it is shorter from here on, and the caller
    /// starts again.
    fn shorten_step(&mut self, failed: f64) -> SiError {
        if !self.shorten() {
            self.too_long = true;
        }
        self.surface_at_fault(format!(
            "the displacements of {failed:.1e} bohr {STEP_TOO_LONG} for this surface: near one geometry the product changes by more than {:.0} % with the displacement, and the gradients between show no jump",
            100.0 * LARGEST_STEP_CHANGE,
        ))
    }

    fn surface_at_fault(&mut self, reason: String) -> SiError {
        self.misfit = Some(reason.clone());
        SiError::runtime(reason)
    }

    /// Whether `error` says that products disagreed because of the surface or the step, and
    /// not that a call failed. A run goes on after such an error at another temperature.
    fn is_misfit(&self, error: &SiError) -> bool {
        let said = self.misfit.as_deref();
        said.is_some_and(|reason| error.to_string().contains(reason))
    }

    /// Factor of the step of the differenced products.
    fn step_factor(&self) -> f64 {
        if self.jumped {
            1.0
        } else {
            self.factor
        }
    }

    /// Whether the central differences with `step` and with twice of it belong to one smooth
    /// surface. A gradient of another state is in one of them only, or enters both with
    /// different weights.
    fn steps_agree(&mut self, narrow: &[f64], wide: &[f64], step: f64) -> bool {
        let change: Vec<f64> = narrow.iter().zip(wide).map(|(a, b)| a - b).collect();
        let (change, larger) = (length(&change), length(narrow).max(length(wide)));
        // Numbers that are not finite pass, and the caller refuses them. A shorter step gets no
        // more room for the noise of the curvature than the first one.
        let typical = (5.0 / 8.0 * narrow.len() as f64).sqrt() * self.noise / step;
        let apart = change > LARGEST_STEP_CHANGE * larger.max(self.largest_curvature)
            && 2.0 * step * change > SMALLEST_GRADIENT_JUMP * self.step_factor().min(1.0)
            && change > NOISE_ROOM * typical;
        if !apart {
            self.largest_curvature = self.largest_curvature.max(larger);
        }
        !apart
    }

    /// `H v` of every pair from central differences of the gradient along `v`.
    fn difference_products(
        &mut self,
        pairs: &[Row],
        method: HvpMethod,
        step: f64,
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let series = self.difference_series(pairs, method, step)?;
        Ok(series.into_iter().map(|[.., product]| product).collect())
    }

    fn difference_product(
        &mut self,
        x: &[f64],
        v: &[f64],
        method: HvpMethod,
        step: f64,
    ) -> Result<Vec<f64>, SiError> {
        let pair = (x.to_vec(), v.to_vec());
        Ok(self.difference_products(&[pair], method, step)?.remove(0))
    }

    /// `H v` of every pair by the formulas of second, fourth and sixth order that
    /// the calls of `method` give. Its own is the last, also in place of higher ones.
    fn difference_series(
        &mut self,
        pairs: &[Row],
        method: HvpMethod,
        step: f64,
    ) -> Result<Vec<[Vec<f64>; 3]>, SiError> {
        let refuse = |_: &mut Self, _: &[_], _| Ok(false);
        let all = loop {
            let step = self.step_factor() * step;
            let widths = [step, 2.0 * step, 3.0 * step];
            let all = match method {
                HvpMethod::TwoCall => {
                    let fit = |_: &mut Self, d: &[(Vec<f64>, f64)], _| energies_fit(d);
                    self.central_differences(pairs, &widths[..1], step, fit, refuse)?
                }
                HvpMethod::SixCall => {
                    let fit = |engine: &mut Self, d: &[(Vec<f64>, f64)], factor: f64| {
                        engine.six_calls_agree(d, factor * step)
                    };
                    self.central_differences(pairs, &widths, step, fit, refuse)?
                }
                HvpMethod::FourCall | HvpMethod::Exact => {
                    let fit = |engine: &mut Self, d: &[(Vec<f64>, f64)], factor: f64| {
                        engine.steps_agree(&d[0].0, &d[1].0, factor * step)
                    };
                    self.central_differences(pairs, &widths[..2], step, fit, refuse)?
                }
            };
            if let Some(all) = all {
                break all;
            }
        };
        let orders = |(d, (_, v)): (Vec<Vec<f64>>, &Row)| {
            let mut series = match &d[..] {
                [narrow, wide, widest] => [
                    narrow.clone(),
                    fourth_order(narrow, wide),
                    sixth_order(narrow, wide, widest),
                ],
                [narrow, wide] => {
                    let near = fourth_order(narrow, wide);
                    [narrow.clone(), near.clone(), near]
                }
                _ => [(); 3].map(|()| d[0].clone()),
            };
            let norm = length(v);
            (series.iter_mut().flatten()).for_each(|value| *value *= norm);
            series
        };
        Ok(all.into_iter().zip(pairs).map(orders).collect())
    }

    /// [`Self::steps_agree`] for three central differences. Their leading errors are
    /// large at the long steps of noisy forces, so they are taken out before the
    /// steps are compared: that of second order in the products, and that of third
    /// order in the energies.
    fn six_calls_agree(&mut self, differences: &[(Vec<f64>, f64)], step: f64) -> bool {
        let [(narrow, jump), (wide, wide_jump), (widest, widest_jump)] = differences else {
            return false;
        };
        let near = fourth_order(narrow, wide);
        let far = mix([(9.0 / 8.0, narrow), (-1.0 / 8.0, widest)]);
        let smooth = |times: f64, other: f64| {
            !((times * jump - other).abs() > (times + 1.0) * LARGEST_ENERGY_JUMP)
        };
        self.steps_agree(&near, &far, step) && smooth(8.0, *wide_jump) && smooth(27.0, *widest_jump)
    }

    /// Products of each pair with the step and with half of it.
    ///
    /// A long step alone can keep the energies from fitting their gradients. With `orbit`, the
    /// one of a rate that has all its products, that does not count against products that agree
    /// as those of the rate had to, next to a kink of the surface: what the step does to them is
    /// in the difference with half of it. A shorter step does not help where the kink is on the
    /// orbit, see [`Self::check_orbit`].
    fn step_pairs(
        &mut self,
        pairs: &[Row],
        method: HvpMethod,
        step: f64,
        orbit: Option<&dyn Fn(f64) -> Vec<f64>>,
    ) -> Result<Vec<Row>, SiError> {
        let used = match method {
            HvpMethod::TwoCall => 2,
            HvpMethod::SixCall => 5,
            HvpMethod::FourCall | HvpMethod::Exact => 3,
        };
        let mut kink = None;
        let all = loop {
            let step = self.step_factor() * step;
            let widths = [0.5 * step, step, 2.0 * step, 3.0 * step, 1.5 * step];
            let keep = |engine: &mut Self, first: &[(Vec<f64>, f64)], rough: Rough| {
                let (Some(orbit), [_, run, wide]) = (orbit, first) else {
                    return Ok(false);
                };
                if rough == Rough::Jump || !engine.steps_agree(&run.0, &wide.0, step) {
                    return Ok(false);
                }
                if !rough.jumps() && kink.is_none() {
                    let at = |share: f64| orbit(share * std::f64::consts::PI);
                    kink = Some(engine.roughness(&ORBIT_INTERVALS, at)? == Rough::Kink);
                }
                let kept = rough == Rough::Kink || kink == Some(true);
                engine.kept_a_kink |= kept;
                Ok(kept)
            };
            let fit = |_: &mut Self, d: &[(Vec<f64>, f64)], _| energies_fit(d);
            if let Some(all) = self.central_differences(pairs, &widths[..used], step, fit, keep)? {
                break all;
            }
        };
        let orders = |(mut d, (_, v)): (Vec<Vec<f64>>, &Row)| {
            let norm = length(v);
            d.iter_mut().flatten().for_each(|value| *value *= norm);
            match &d[..] {
                [half, run, wide, widest, inner] => (
                    sixth_order(run, wide, widest),
                    sixth_order(half, run, inner),
                ),
                [half, run, wide] => (fourth_order(run, wide), fourth_order(half, run)),
                _ => (d[1].clone(), d[0].clone()),
            }
        };
        Ok(all.into_iter().zip(pairs).map(orders).collect())
    }

    fn exact_products(&mut self, pairs: &[Row]) -> Result<Vec<Vec<f64>>, SiError> {
        self.in_batches(
            pairs,
            |engine| &mut engine.product_batch,
            Self::exact_batch,
            |engine, (x, v)| engine.exact_product(x, v),
        )
    }

    /// Exact products of all pairs in one call, from an engine with batches of
    /// them.
    fn exact_batch(&mut self, pairs: &[Row]) -> Result<Vec<Vec<f64>>, EngineError> {
        let positions: Vec<f64> = pairs.iter().flat_map(|(x, _)| angstrom(x)).collect();
        let directions: Vec<f64> = pairs.iter().flat_map(|(_, v)| v.clone()).collect();
        self.rounds += 1;
        let jet = self.engine.taylor_jet(
            &JetBatchRequest {
                positions: &positions,
                directions: &directions,
                atomic_numbers: &self.atomic_numbers,
                boxes: &self.cell.repeat(pairs.len()),
            },
            1,
        )?;
        self.exact_products += pairs.len() as u64;
        let products = jet.derivative(1).unwrap_or_default();
        Ok(products
            .chunks_exact(3 * self.atomic_numbers.len())
            .map(|product| product.iter().map(|value| value * PRODUCT).collect())
            .collect())
    }

    /// Work out the products that [`Self::product`] is asked for next, all at
    /// once. A failure is met again when the product is asked for, and what a
    /// failed batch found out about the surface is forgotten: products that are
    /// taken again must be judged as if there had been no batch.
    fn expect(&mut self, source: HvpSource, pairs: crate::forcegate::Pairs) -> bool {
        let batch = if source.step_bohr.is_some() {
            self.batch
        } else {
            self.product_batch
        };
        if batch == 1 {
            return false;
        }
        let pairs: Vec<Row> = pairs.collect();
        let mut known = self.ready.iter().map(|(asked, _)| asked);
        if pairs.iter().all(|pair| {
            known
                .next()
                .is_some_and(|(by, at)| *by == source && at == pair)
        }) {
            return true;
        }
        self.ready.clear();
        if pairs.iter().any(|(x, v)| x.len() != v.len()) {
            return false;
        }
        let largest_curvature = self.largest_curvature;
        let products = match source.step_bohr {
            Some(step) => self.difference_products(&pairs, source.method, step),
            None => self.exact_products(&pairs),
        };
        if products.is_err() {
            self.largest_curvature = largest_curvature;
        }
        let asked = pairs.into_iter().map(|pair| (source, pair));
        self.ready.extend(asked.zip(products.into_iter().flatten()));
        !self.ready.is_empty()
    }

    fn product(&mut self, source: HvpSource, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if x.len() != v.len() {
            return Err(SiError::value("HVP dimensions disagree"));
        }
        self.beside.clear();
        let same = |(by, (at, along)): &Asked| *by == source && at == x && along == v;
        if self.ready.front().is_some_and(|(asked, _)| same(asked)) {
            if let Some((_, product)) = self.ready.pop_front() {
                return Ok(product);
            }
        }
        if let Some((_, product)) = self.alone.iter().find(|(asked, _)| same(asked)) {
            return Ok(product.clone());
        }
        let pair = (x.to_vec(), v.to_vec());
        let product = match source.step_bohr {
            Some(step) => {
                let asked = std::slice::from_ref(&pair);
                self.difference_products(asked, source.method, step)?
                    .remove(0)
            }
            None => self.exact_product(x, v)?,
        };
        if self.batch > 1 {
            if self.alone.len() == KEPT_ALONE {
                self.alone.clear();
            }
            self.alone.push(((source, pair), product.clone()));
        }
        Ok(product)
    }
}

/// Most products in [`EngineSurface::alone`].
const KEPT_ALONE: usize = 512;

/// Hartree/bohr² in a product of the engine, for a direction in bohr.
const PRODUCT: f64 = EV_TO_HARTREE / (ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR);

/// Energy and gradient from the energy and the forces of the engine.
fn atomic_units(energy: f64, forces: Vec<f64>) -> (f64, Vec<f64>) {
    let gradient = forces
        .into_iter()
        .map(|force| -force * EV_TO_HARTREE / ANGSTROM_TO_BOHR)
        .collect();
    (energy * EV_TO_HARTREE, gradient)
}

fn length(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// Central difference of the gradient along `unit` between two geometries that
/// are `step` from the middle, and the change of the energy less the integral
/// of the two gradients.
fn central_difference(
    plus: &(f64, Vec<f64>),
    minus: &(f64, Vec<f64>),
    unit: &[f64],
    step: f64,
) -> (Vec<f64>, f64) {
    let pairs = || plus.1.iter().zip(&minus.1);
    let slopes: f64 = pairs().zip(unit).map(|((a, b), unit)| (a + b) * unit).sum();
    let difference = pairs().map(|(a, b)| (a - b) / (2.0 * step)).collect();
    (difference, plus.0 - minus.0 - step * slopes)
}

/// Whether no difference has a jump of the energy between its two sides. One
/// that is not finite passes, and the caller refuses it.
fn energies_fit(differences: &[(Vec<f64>, f64)]) -> bool {
    !differences
        .iter()
        .any(|(_, jump)| jump.abs() > LARGEST_ENERGY_JUMP)
}

/// Error of second order removed from two central differences, the second of
/// twice the step.
pub(crate) fn fourth_order(narrow: &[f64], wide: &[f64]) -> Vec<f64> {
    narrow
        .iter()
        .zip(wide)
        .map(|(narrow, wide)| (4.0 * narrow - wide) / 3.0)
        .collect()
}

/// Errors of second and fourth order removed from three central differences,
/// the others of two and three times the step.
fn sixth_order(narrow: &[f64], wide: &[f64], widest: &[f64]) -> Vec<f64> {
    mix([(1.5, narrow), (-0.6, wide), (0.1, widest)])
}

/// Weighted sum of vectors of one length.
fn mix<const N: usize>(parts: [(f64, &[f64]); N]) -> Vec<f64> {
    let mut sum = vec![0.0; parts[0].1.len()];
    for (weight, values) in parts {
        for (sum, value) in sum.iter_mut().zip(values) {
            *sum += weight * value;
        }
    }
    sum
}

/// A geometry as the key of [`EngineSurface::known`].
fn bits(coordinates: &[f64]) -> Vec<u64> {
    coordinates.iter().map(|value| value.to_bits()).collect()
}

fn angstrom(bohr: &[f64]) -> Vec<f64> {
    bohr.iter().map(|value| value / ANGSTROM_TO_BOHR).collect()
}

pub(crate) type EngineHandle = Arc<Mutex<EngineSurface>>;
pub(crate) type EngineEval =
    Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send + 'static>;
pub(crate) type EngineGate = RgpotGate<EngineEval>;

fn lock_engine(handle: &EngineHandle) -> Result<std::sync::MutexGuard<'_, EngineSurface>, SiError> {
    handle
        .lock()
        .map_err(|_| SiError::runtime("the rgpot engine lock was poisoned"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn engine_gate(
    engine: &Path,
    config: &Path,
    hvp: Option<HvpMethod>,
    hvp_step_bohr: Option<f64>,
    gradient_noise: f64,
    check_images: bool,
    batch: Option<NonZeroUsize>,
    geometry: &Geometry,
) -> Result<(EngineGate, EngineHandle, HvpSource), SiError> {
    let mut surface = EngineSurface::open(engine, config, check_images, geometry)?;
    surface.use_batches(batch.map_or(usize::MAX, NonZeroUsize::get));
    let exact = surface.has_exact_products();
    let source = HvpSource::choose(hvp, hvp_step_bohr, exact, gradient_noise)?;
    // The step for noisy forces is long because of the noise.
    surface.own_step =
        hvp_step_bohr.is_none() && source.method == HvpMethod::FourCall && gradient_noise == 0.0;
    let (gate, handle) = surface_gate(surface, source);
    Ok((gate, handle, source))
}

/// Energies with gradients that the engine has calculated, also those for products, which the
/// gate does not count.
pub(crate) fn force_calls(engine: &EngineHandle) -> Result<u64, SiError> {
    Ok(lock_engine(engine)?.calls)
}

/// The step of the differenced products of an engine, by its first one.
pub(crate) fn step_share(engine: &EngineHandle) -> Result<f64, SiError> {
    Ok(lock_engine(engine)?.step_factor())
}

/// `run` from the start again for as long as it fails with a step that was too long for one of the
/// engines, which has a shorter one from then on.
pub(crate) fn with_shorter_steps<T>(
    engines: &[&EngineHandle],
    mut run: impl FnMut() -> Result<T, SiError>,
) -> Result<T, SiError> {
    let shares = || -> Result<Vec<f64>, SiError> {
        engines.iter().map(|engine| step_share(engine)).collect()
    };
    loop {
        let before = shares()?;
        let found = run();
        if found.is_ok() || shares()? == before {
            return found;
        }
    }
}

fn surface_gate(surface: EngineSurface, source: HvpSource) -> (EngineGate, EngineHandle) {
    let handle = Arc::new(Mutex::new(surface));
    let evaluator = Arc::clone(&handle);
    let callback: EngineEval =
        Box::new(move |coordinates| lock_engine(&evaluator)?.one(coordinates));
    let mut gate = RgpotGate::new(callback);
    gate.set_remedies(Remedies::of_forces(Some(source)));
    let curvature = Arc::clone(&handle);
    gate.set_product(move |x, v| lock_engine(&curvature)?.product(source, x, v));
    let path = Arc::clone(&handle);
    gate.set_orbit_check(move |at| lock_engine(&path)?.check_orbit(at));
    let longer = Arc::clone(&handle);
    gate.set_lengthen(move |x, v| lock_engine(&longer)?.lengthen_steps(x, v));
    let mixed = Arc::clone(&handle);
    gate.set_mixed_step(move || lock_engine(&mixed)?.shorten_a_mixed_step());
    let step = Arc::clone(&handle);
    gate.set_product_step(move || {
        let factor = lock_engine(&step).ok()?.step_factor();
        source.step_bohr.map(|step| factor * step)
    });
    // Half the step moves every point of the difference and doubles the noise of
    // the forces in the product.
    let halved = source.step_bohr.map(|step| HvpSource {
        step_bohr: Some(0.5 * step),
        ..source
    });
    if let Some(halved) = halved {
        let again = Arc::clone(&handle);
        gate.set_independent_product(move |x, v| lock_engine(&again)?.product(halved, x, v));
    }
    let beside = Arc::clone(&handle);
    gate.set_energies_of_product(move || {
        lock_engine(&beside).map_or_else(
            |_| Vec::new(),
            |mut engine| std::mem::take(&mut engine.beside),
        )
    });
    let batches = Arc::clone(&handle);
    gate.set_batch(move |points| lock_engine(&batches)?.many(points));
    let expected = Arc::clone(&handle);
    gate.set_expected(move |independent, pairs| {
        let Some(source) = (if independent { halved } else { Some(source) }) else {
            return false;
        };
        lock_engine(&expected).is_ok_and(|mut engine| engine.expect(source, pairs))
    });
    (gate, handle)
}

/// Let the gate answer with whole Hessians where the engine has exact products,
/// whichever way it makes a single product.
fn use_whole_hessians(gate: &mut EngineGate, handle: &EngineHandle) -> Result<(), SiError> {
    if lock_engine(handle)?.has_exact_products() {
        let engine = Arc::clone(handle);
        gate.set_hessian(move |x| lock_engine(&engine)?.whole_hessian(x));
    }
    Ok(())
}

/// The force calls of a row that set the number of points for the estimate of its step error.
/// What a corner of the curvature took is no reason for more of them: it says nothing about the
/// products, and beside a jump of the slope other points give another estimate.
fn calls_for_step_error(calls: u64, rate: Option<&ColdRate>) -> u64 {
    calls.saturating_sub(rate.map_or(0, |rate| rate.corner_forces))
}

/// Share of a row's force calls that the estimate of the step error may add.
const STEP_ERROR_SHARE: f64 = 0.03;
const STEP_ERROR_POINTS: std::ops::RangeInclusive<usize> = 3..=64;

/// Where a rate took differenced products that `ln κ` depends on.
#[derive(Clone, Copy)]
enum Differenced<'a> {
    /// At the saddle and in the determinant along this orbit.
    Along {
        orbit: &'a Orbit,
        /// What half the step changes, where the rate measured it:
        /// [`ColdRate::product_change`].
        change: Option<&'a Result<f64, String>>,
        noise: Option<ForceNoise>,
        /// The noise of the forces, also where the target has room for it.
        measured: Option<ForceNoise>,
    },
    /// At the saddle only. The determinant along this orbit had whole Hessians.
    Saddle {
        orbit: &'a Orbit,
        noise: Option<ForceNoise>,
        measured: Option<ForceNoise>,
    },
    /// At the saddle and in Hessians at a few places of the orbit.
    /// The error may be up to the second value.
    Measured(&'a MeasuredAlong<'a>, f64),
    /// The determinant did not settle with them, and some had another step.
    Scattered,
    /// A shorter step gave no certified rate, and the products take this one again.
    Back(Option<f64>),
    /// Their error keeps the determinant along this orbit from `certified` or its bar from the
    /// target, with this shorter step or with the first one.
    Limiting {
        orbit: &'a Orbit,
        refused: Option<f64>,
        /// The row is certified with that step, and its bar is above the target.
        certified: bool,
    },
    /// The step that [`seek_step`] found does not make the row `certified` either, so it
    /// takes the one before. Where that gives no rate, it takes the found one again.
    SoughtInVain,
    /// Their step leaves `error` in a rate that settled along this orbit, more than its target.
    Settled { orbit: &'a Orbit, error: f64 },
    /// The row that a shorter step was tried for is over, and the first step holds again.
    Again,
}

impl<'a> Differenced<'a> {
    fn of(rate: Option<&'a ColdRate>, orbit: &'a Orbit) -> Self {
        let change = rate.and_then(|rate| rate.product_change.as_ref());
        Self::Along {
            orbit,
            change,
            noise: rate.and_then(|rate| rate.force_noise),
            measured: rate.and_then(|rate| rate.measured_noise),
        }
    }

    /// Error of one component of a force, where it kept the orbit from the target.
    fn noise(self) -> f64 {
        match self {
            Self::Along { noise, .. } | Self::Saddle { noise, .. } => {
                noise.map_or(0.0, |noise| noise.size)
            }
            _ => 0.0,
        }
    }
}

/// Error of `ln κ` from the step of differenced products, or from exact products that are not
/// the derivatives of the forces. `calls` are the forces and the exact products that the rate took,
/// and `target` is what was asked for.
///
/// The rate stands without this error, so a call that fails here leaves it unknown. An
/// `Err` is what the comparison finds about the surface: no rate holds where it jumps, or
/// where the step is too long for it.
#[allow(clippy::too_many_arguments)]
fn engine_step_error(
    handle: &EngineHandle,
    source: HvpSource,
    system: &ColdSystem<'_>,
    beta: f64,
    products: Differenced<'_>,
    calls: u64,
    target: f64,
    free: Option<&FreeCoordinates>,
    gradient_noise: f64,
) -> Result<ProductError, SiError> {
    let whole = match products {
        Differenced::Along { orbit, .. } => Some(orbit),
        Differenced::Measured(along, _) => Some(along.orbit),
        _ => None,
    };
    if let (Some(_), Some(orbit)) = (source.step_bohr, whole) {
        let mut engine = lock_engine(handle)?;
        let checked = engine.check_orbit(&|angle| {
            let x = orbit.at_mapped(angle);
            free.map_or_else(|| x.clone(), |free| free.point(&x))
        });
        match checked {
            Ok(()) => (),
            Err(error) if engine.is_misfit(&error) => return Err(error),
            Err(error) => {
                return Ok(ProductError::Unknown(format!(
                    "the search for a jump on the orbit failed: {error}"
                )))
            }
        }
    }
    let error = match products {
        Differenced::Measured(along, room) => {
            learned_step_error(handle, source, system, beta, along, room, gradient_noise)
        }
        _ if source.method == HvpMethod::Exact => {
            wrong_product_error(handle, system, beta, products, calls, target, free)
        }
        _ => compared_step_error(handle, source, system, beta, products, calls, free),
    };
    match error {
        Ok(error) => Ok(ProductError::Estimate(Some(error))),
        Err(error) if lock_engine(handle)?.is_misfit(&error) => Err(error),
        Err(error) => Ok(ProductError::Unknown(error.to_string())),
    }
}

/// See [`ln_kappa_product_error`]. The products of an engine and its forces are two answers
/// that nothing else compares.
fn wrong_product_error(
    handle: &EngineHandle,
    system: &ColdSystem<'_>,
    beta: f64,
    products: Differenced<'_>,
    calls: u64,
    target: f64,
    free: Option<&FreeCoordinates>,
) -> Result<f64, SiError> {
    let (Differenced::Along {
        orbit, measured, ..
    }
    | Differenced::Saddle {
        orbit, measured, ..
    }) = products
    else {
        return Ok(0.0);
    };
    let whole = |x: &Vec<f64>| free.map_or_else(|| x.clone(), |free| free.point(x));
    let of_free = |all: Vec<f64>| free.map_or_else(|| all.clone(), |free| free.gradient(&all));
    let answers = Answers {
        products: &mut |rows| {
            let rows: Vec<Row> = (rows.iter())
                .map(|(x, v)| {
                    let v = free.map_or_else(|| v.clone(), |free| free.direction(v));
                    (whole(x), v)
                })
                .collect();
            let products = lock_engine(handle)?.exact_products(&rows)?;
            Ok(products.into_iter().map(of_free).collect())
        },
        gradients: &mut |places| {
            let places: Vec<Vec<f64>> = places.iter().map(whole).collect();
            let answers = lock_engine(handle)?.many(&places)?;
            Ok(answers.into_iter().map(|(_, g)| of_free(g)).collect())
        },
    };
    let noise = measured.map(|noise| noise.size);
    ln_kappa_product_error(system, beta, orbit, noise, target, calls, answers).map_err(|error| {
        SiError::runtime(format!(
            "the comparison of the products with the forces failed: {error}"
        ))
    })
}

fn compared_step_error(
    handle: &EngineHandle,
    source: HvpSource,
    system: &ColdSystem<'_>,
    beta: f64,
    products: Differenced<'_>,
    calls: u64,
    free: Option<&FreeCoordinates>,
) -> Result<f64, SiError> {
    let Some(step) = source.step_bohr else {
        return Ok(0.0);
    };
    let (order, each) = match source.method {
        HvpMethod::FourCall => (4, 6),
        HvpMethod::SixCall => (6, 10),
        HvpMethod::TwoCall => (2, 4),
        HvpMethod::Exact => return Ok(0.0),
    };
    if let Differenced::Scattered = products {
        lock_engine(handle)?.shorten_a_mixed_step()?;
        return Ok(0.0);
    }
    if let Differenced::Back(step) = products {
        lock_engine(handle)?.change_step(step.map_or(1.0, |step| step / FOUR_CALL_STEP_BOHR));
        return Ok(0.0);
    }
    if let Differenced::SoughtInVain = products {
        let mut engine = lock_engine(handle)?;
        if engine.untried.0 == beta {
            if let Some(step) = engine.untried.1.pop() {
                engine.change_step(step);
            }
        }
        return Ok(0.0);
    }
    if let Differenced::Again = products {
        first_step(handle)?;
        return Ok(0.0);
    }
    let along = match &products {
        Differenced::Along { orbit, .. } => {
            lock_engine(handle)?.kept_a_kink = false;
            Some(*orbit)
        }
        _ => None,
    };
    let at = along.map(|orbit| {
        move |angle: f64| {
            let x = orbit.at_mapped(angle);
            free.map_or_else(|| x.clone(), |free| free.point(&x))
        }
    });
    let path = at.as_ref().map(|at| at as &dyn Fn(f64) -> Vec<f64>);
    let pairs = |asked: &[Row]| {
        let mut engine = lock_engine(handle)?;
        let Some(free) = free else {
            return engine.step_pairs(asked, source.method, step, path);
        };
        let whole = asked
            .iter()
            .map(|(x, v)| (free.point(x), free.direction(v)));
        let products = engine.step_pairs(&whole.collect::<Vec<_>>(), source.method, step, path)?;
        let kept = |(run, half): &Row| (free.gradient(run), free.gradient(half));
        Ok(products.iter().map(kept).collect())
    };
    let failed = |error: SiError| {
        SiError::runtime(format!("the comparison with half the step failed: {error}"))
    };
    if let Differenced::Limiting {
        orbit,
        refused,
        certified,
    } = products
    {
        seek_step(handle, beta, refused, certified, |points| {
            ln_kappa_step_error(system, beta, orbit, order, points, 0.0, &pairs)
        })
        .map_err(failed)?;
        return Ok(0.0);
    }
    if let Differenced::Settled { orbit, error } = products {
        improve_step(handle, error, |points| {
            ln_kappa_step_error(system, beta, orbit, order, points, 0.0, &pairs)
        })
        .map_err(failed)?;
        return Ok(0.0);
    }
    let (noise, step) = {
        let engine = lock_engine(handle)?;
        (
            products.noise().max(engine.noise),
            engine.step_factor() * step,
        )
    };
    let noise = noise * product_noise(order) / step;
    let Differenced::Along { orbit, change, .. } = products else {
        return saddle_step_error(system, beta, order, noise, pairs).map_err(failed);
    };
    // The samples below can miss most of what the failed measurement was for.
    let change = change
        .map(|change| change.as_ref().map_err(SiError::runtime))
        .transpose()?;
    let budget = (STEP_ERROR_SHARE * calls as f64 / each as f64) as usize;
    // A barrier that needs a shorter step is so narrow that few samples meet or
    // miss it by chance. They then have to suffice where nothing else was measured.
    let narrow = lock_engine(handle)?.step_factor() < 1.0;
    let points = if narrow && change.is_none() {
        *STEP_ERROR_POINTS.end()
    } else {
        STEP_ERROR_POINTS
            .rev()
            .find(|points| step_error_products(system.masses.len(), *points) <= budget)
            .unwrap_or(*STEP_ERROR_POINTS.start())
    };
    let sampled =
        ln_kappa_step_error(system, beta, orbit, order, points, noise, pairs).map_err(failed)?;
    // The samples miss how errors add up along the propagated columns, and the
    // first grids of the determinant can cancel by accident. Neither has been
    // seen where the other failed.
    let measured = change.map_or(0.0, |change| extrapolation(order) * change);
    Ok(sampled.max(measured))
}

/// The error of the learned rate from the step of the products and the noise in
/// them. It may be up to `room`. The products are those behind the Hessians at
/// the saddle and at a few places of the orbit.
fn learned_step_error(
    handle: &EngineHandle,
    source: HvpSource,
    system: &ColdSystem<'_>,
    beta: f64,
    along: &MeasuredAlong<'_>,
    room: f64,
    gradient_noise: f64,
) -> Result<f64, SiError> {
    let Some(step) = source.step_bohr else {
        return Ok(0.0);
    };
    let order = match source.method {
        HvpMethod::FourCall => 4,
        HvpMethod::SixCall => 6,
        HvpMethod::TwoCall => 2,
        HvpMethod::Exact => return Ok(0.0),
    };
    // The effect of a difference between products on `ln κ`.
    let effect = |everywhere, change: &dyn Fn(&mut EngineSurface, &[f64], &[f64]) -> _| {
        measured_step_error(system, beta, along, everywhere, |x| {
            let mut engine = lock_engine(handle)?;
            // The directions of `invariant_hessian`, which made the Hessians.
            // Its rigid motions have no error without a gradient.
            crate::carried::invariant_matrix(x, &vec![0.0; x.len()], |v| change(&mut engine, x, v))
        })
    };
    let against = |everywhere, scale: f64, method, other_step| {
        effect(everywhere, &|engine, x, v| {
            let run = engine.difference_product(x, v, source.method, step)?;
            let other = engine.difference_product(x, v, method, other_step)?;
            Ok(mix([(scale, &run), (-scale, &other)]))
        })
    };
    let between = |lower: usize| {
        effect(true, &|engine, x, v| {
            let pair = (x.to_vec(), v.to_vec());
            let series = engine
                .difference_series(&[pair], source.method, step)?
                .remove(0);
            Ok(mix([(1.0, &series[lower]), (-1.0, &series[lower + 1])]))
        })
    };
    let seen = scatter(handle, source, step, along)?;
    eprintln!(
        "products: the forces scatter by about {:.1e} hartree/bohr",
        seen / source.noise_of_a_product()
    );
    if gradient_noise > 0.0 || source.method == HvpMethod::SixCall {
        let noise = seen.max(gradient_noise * source.noise_of_a_product());
        let noise = NOISE_BAR * noise_of_ln_kappa(system, beta, along, noise)?;
        let left = if source.method == HvpMethod::SixCall {
            // The six forces also give the formulas of second and fourth
            // order. Each two orders take the error down by about the
            // same factor, and one more of them is left.
            let (first, second) = (between(0)?, between(1)?);
            SERIES_BAR * next_in_series(first, second)
        } else {
            // Half a step would double the noise of the forces. Twice
            // the step halves it and has `2^order` times the error, so
            // noise hardly shows in the difference.
            let share = 1.0 / (2.0_f64.powi(order) - 1.0);
            against(false, share, source.method, 2.0 * step)?
        };
        eprintln!("products: noise can change ln kappa by {noise:.1e}, and the step by {left:.1e}");
        return Ok(noise + left);
    }
    // The engine still knows every force behind these Hessians. Those
    // of a four-call product hold the two-call one of twice the step,
    // whose error is larger and is seen for free. Noise shows in it
    // too: what this misses of it has three eighths of the size of the
    // noise in the product.
    if source.method == HvpMethod::FourCall {
        let coarse = against(true, 1.0, HvpMethod::TwoCall, 2.0 * step)?;
        if coarse <= room {
            return Ok(coarse);
        }
    }
    let half = extrapolation(order);
    against(false, half, source.method, 0.5 * step)
}

/// The next number after two that fall by one factor. It is never above the last.
fn next_in_series(first: f64, second: f64) -> f64 {
    if second < first {
        second * (second / first)
    } else {
        second
    }
}

/// Standard deviation of a component of the products behind the Hessians of
/// `along`, from how far they are from symmetric. The engine knows their forces.
fn scatter(
    handle: &EngineHandle,
    source: HvpSource,
    step: f64,
    along: &MeasuredAlong<'_>,
) -> Result<f64, SiError> {
    let mut engine = lock_engine(handle)?;
    let (mut squares, mut count) = (0.0, 0_u32);
    for x in along.sites.iter().copied().chain([along.saddle]) {
        let mut products: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        crate::carried::invariant_matrix(x, &vec![0.0; x.len()], |v| {
            let image = engine.difference_product(x, v, source.method, step)?;
            products.push((v.to_vec(), image.clone()));
            Ok(image)
        })?;
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        for (i, (v, hv)) in products.iter().enumerate() {
            for (w, hw) in &products[..i] {
                squares += (dot(w, hv) - dot(v, hw)).powi(2);
                count += 2;
            }
        }
    }
    Ok((squares / f64::from(count.max(1))).sqrt())
}

/// A certified row starts again with a shorter step when the error that this step leaves in
/// `ln κ` is below this. The tables of the determinant see only a part of that error. All of 95
/// rows on model surfaces that noise had refused are certified with this limit.
const SMALL_STEP_ERROR: f64 = 1e-6;

/// A certified row looks for a shorter step where the first one makes its bar wider than this
/// share of the target. On 1,172 rows with exact rates that took 6 % more forces than a limit at
/// the target, and 6 bars in place of 215 were above 1e-5.
const WIDE_SHARE: f64 = 0.1;

/// Halve the step of the products until the error that `error` measures in `ln κ` is small. The
/// row was refused, or `certified` with a wide bar, with the step `refused`, and its last products
/// can have a shorter one already. The step stays as it is where no step certifies the row: the
/// error of the step falls by 16 each time and the noise of the forces doubles, so what differs
/// from a sixteenth is noise. A `certified` row takes the shortest step also where its error is not
/// small yet, because its bar is then narrower.
fn seek_step(
    handle: &EngineHandle,
    beta: f64,
    refused: Option<f64>,
    certified: bool,
    mut error: impl FnMut(usize) -> Result<f64, SiError>,
) -> Result<(), SiError> {
    let (first, refused) = {
        let mut engine = lock_engine(handle)?;
        if engine.jumped || (certified && engine.kept_a_kink) {
            return Ok(());
        }
        // An earlier row had room for the noise of its shorter step. This one can have none.
        if !certified {
            let before = engine.before_narrow.take();
            if let Some(step) = before.filter(|&step| step > engine.factor) {
                engine.change_step(step);
                return Ok(());
            }
        }
        // Noise that asked for a longer step grows with every shorter one.
        if engine.factor > 1.0 || !engine.can_be_shorter() {
            return Ok(());
        }
        // One search for each temperature. A second one ends them all, which only a row
        // without a certificate may do.
        if certified && engine.sought == Sought::For(beta) {
            return Ok(());
        }
        engine.sought = match engine.sought {
            Sought::No => Sought::For(beta),
            Sought::For(last) if last != beta => Sought::For(beta),
            _ => Sought::InVain,
        };
        if engine.sought == Sought::InVain {
            return Ok(());
        }
        (engine.factor, engine.changed_step() == refused)
    };
    let mut at = |share: f64| {
        lock_engine(handle)?.change_step(share);
        let measured = error(*STEP_ERROR_POINTS.start());
        // The products of the comparison can find the step too long, and shorten it.
        let too_long = measured.is_err() && lock_engine(handle)?.factor < share;
        if too_long {
            return Ok(f64::INFINITY);
        }
        measured
    };
    let mut seek = || {
        let (mut share, mut last) = (first, at(first)?);
        if last <= SMALL_STEP_ERROR && !refused {
            return Ok(first);
        }
        while share > SHORTEST_STEP {
            share *= 0.5;
            let next = at(share)?;
            let noise = (next - last / 16.0).abs();
            let small = next <= SMALL_STEP_ERROR || (certified && share <= SHORTEST_STEP);
            if small && noise <= crate::hill::action_tolerance() {
                return Ok(share);
            }
            if next.is_nan() || (next >= last && last.is_finite()) {
                break;
            }
            last = next;
        }
        Ok::<_, SiError>(first)
    };
    let found = seek();
    let step = *found.as_ref().unwrap_or(&first);
    let mut engine = lock_engine(handle)?;
    engine.untried = (beta, vec![step, first]);
    if certified && step < first {
        engine.before_narrow.get_or_insert(first);
    }
    engine.change_step(step);
    found.map(|_| ())
}

/// Take a shorter step in place of the first one, which leaves `error` in `ln κ` of a row that has
/// a rate. The first one stays where the shorter one leaves half of that or more: that is noise.
fn improve_step(
    handle: &EngineHandle,
    error: f64,
    mut measure: impl FnMut(usize) -> Result<f64, SiError>,
) -> Result<(), SiError> {
    {
        let mut engine = lock_engine(handle)?;
        let hopeless = engine.jumped || engine.kept_a_kink;
        if hopeless || engine.factor != 1.0 || !engine.can_be_shorter() {
            return Ok(());
        }
        engine.shorten();
    }
    let left = measure(*STEP_ERROR_POINTS.start());
    if !left.as_ref().is_ok_and(|left| 2.0 * left < error) {
        first_step(handle)?;
    }
    left.map(|_| ())
}

/// Back to the first step after [`improve_step`], which leaves a surface with a known jump alone.
fn first_step(handle: &EngineHandle) -> Result<(), SiError> {
    let mut engine = lock_engine(handle)?;
    engine.jumped = false;
    engine.change_step(1.0);
    Ok(())
}

fn engine_stats(gate: &mut EngineGate, handle: &EngineHandle) -> SurfaceSnapshot {
    let engine = lock_engine(handle).ok();
    let counts = engine.as_ref().map(|engine| {
        let forces = (engine.calls, engine.rounds);
        (forces.0, forces.1, engine.exact_products, engine.hessians)
    });
    let other_steps = engine.as_ref().map_or(0, |engine| engine.other_steps);
    let changed_step = engine.and_then(|engine| engine.changed_step());
    SurfaceSnapshot {
        changed_step,
        other_steps,
        force_calls: counts.map(|(calls, ..)| calls),
        engine_calls: counts.map(|(_, rounds, ..)| rounds),
        exact_hvps: counts.map(|(_, _, products, _)| products),
        hessians: counts.map(|(.., hessians)| hessians),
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
            Self::Rgpot(pes) => pes.settled(coordinates).map(|point| point.0),
        }
    }

    fn gradient(&mut self, coordinates: &[f64]) -> Result<Vec<f64>, SiError> {
        match self {
            Self::Cbe(pes) => pes
                .evaluate(coordinates, 1, coordinates.len(), 1)
                .gradient
                .ok_or_else(|| SiError::runtime("CBE returned no gradient")),
            Self::Rgpot(pes) => pes.one(coordinates).map(|point| point.1),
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

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        match self {
            Self::Cbe(pes) => pes.check_orbit(at),
            Self::Rgpot(pes) => pes.check_orbit(at),
        }
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        match self {
            Self::Cbe(pes) => pes.shorten_a_mixed_step(),
            Self::Rgpot(pes) => pes.shorten_a_mixed_step(),
        }
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        match self {
            Self::Cbe(pes) => pes.lengthen_steps(x, v),
            Self::Rgpot(pes) => pes.lengthen_steps(x, v),
        }
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        match self {
            Self::Cbe(pes) => pes.independent_product(x, v),
            Self::Rgpot(pes) => pes.independent_product(x, v),
        }
    }

    fn product_step(&self) -> Option<f64> {
        match self {
            Self::Cbe(pes) => pes.product_step(),
            Self::Rgpot(pes) => pes.product_step(),
        }
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        match self {
            Self::Cbe(pes) => pes.expect_products(pairs),
            Self::Rgpot(pes) => pes.expect_products(pairs),
        }
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        match self {
            Self::Cbe(pes) => pes.expect_independent_products(pairs),
            Self::Rgpot(pes) => pes.expect_independent_products(pairs),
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
) -> Result<(WorkflowOracle, Option<EngineHandle>, Option<HvpSource>), SiError> {
    match config {
        OracleConfig::Cbe { library } => {
            crate::cbe::check_atoms(&geometry.symbols, &geometry.coordinates_bohr)?;
            let pes = CbePes::open(library)?;
            Ok((WorkflowOracle::Cbe(pes), None, None))
        }
        OracleConfig::Rgpot {
            engine,
            config,
            hvp,
            hvp_step_bohr,
            check_periodic_images,
            batch,
        } => {
            let (pes, handle, source) = engine_gate(
                engine,
                config,
                *hvp,
                *hvp_step_bohr,
                0.0,
                *check_periodic_images,
                *batch,
                geometry,
            )?;
            Ok((WorkflowOracle::Rgpot(pes), Some(handle), Some(source)))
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
    let counts = handle
        .as_ref()
        .and_then(|engine| lock_engine(engine).ok())
        .map(|engine| {
            let forces = (engine.calls, engine.rounds);
            (forces.0, forces.1, engine.exact_products, engine.hessians)
        });
    SurfaceSnapshot {
        changed_step: None,
        other_steps: 0,
        force_calls: counts.map(|(calls, ..)| calls),
        engine_calls: counts.map(|(_, rounds, ..)| rounds),
        exact_hvps: counts.map(|(_, _, products, _)| products),
        hessians: counts.map(|(.., hessians)| hessians),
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

pub(crate) fn provenance() -> Provenance {
    Provenance {
        git_sha: option_env!("SPECTRAL_INSTANTON_GIT_SHA")
            .unwrap_or("unknown")
            .to_string(),
        crate_version: env!("CARGO_PKG_VERSION").to_string(),
        blas: blas_provenance(),
        thread_policy: crate::THREAD_POLICY.to_string(),
    }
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
    use crate::cold::noise::tests::NoisyForces as ColdNoise;

    /// The wrapper of the gpridge route hands on both ways to a product.
    #[cfg(feature = "gpridge")]
    #[test]
    fn the_gpridge_oracle_passes_on_the_independent_product() {
        let forces: EngineEval = Box::new(|x| Ok((0.0, vec![0.0; x.len()])));
        let mut gate = RgpotGate::new(forces);
        gate.set_product(|_, v| Ok(v.to_vec()));
        gate.set_independent_product(|_, v| Ok(v.iter().map(|value| 2.0 * value).collect()));
        let mut oracle = WorkflowOracle::Rgpot(gate);
        let (x, v) = ([0.0; 3], [1.0, 2.0, 3.0]);
        assert_eq!(oracle.product(&x, &v).unwrap(), v);
        let independent = oracle.independent_product(&x, &v).unwrap();
        assert_eq!(independent, Some(vec![2.0, 4.0, 6.0]));
    }

    #[test]
    fn a_refused_row_prints_no_counts() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [1000.0]
                uniform = false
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
                energies: 0.0,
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
            bent_orbit: None,
            straight_index: match orbit {
                GaussianOrbit::Straight => 1,
                GaussianOrbit::Bent => 3,
            },
            soft_eigenvalue: 1e-8,
            beads: [256, 512],
            forces: 1000,
            hvps: 5000,
            pair: Pair::default(),
            others: None,
            own: Err(SiError::runtime("no orbit")),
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

        // The bend found 8.0 for the straight orbit, and the row another value
        // within the bars.
        let mut row = gaussian_row(8.0 + 5e-7);
        row.stopping_bar.total = Some(1e-5);
        apply_bend(&mut row, Ok(bend_rate(GaussianOrbit::Straight)));
        let bend = row.bend.as_ref().expect("bend");
        assert_eq!(bend.gaussian.ln_kappa, row.ln_kappa);
        let moved = bend.integrated.ln_kappa.expect("rate") - 5.0;
        assert!((moved - 5e-7).abs() < 1e-12, "{moved:e}");
        let bar = &bend.integrated.bar;
        assert_eq!(bar.gaussian, Some(1e-5));
        let rest = bend_rate(GaussianOrbit::Straight).bar;
        assert_eq!(
            bar.total,
            Some(
                crate::BendBar {
                    gaussian: 1e-5,
                    ..rest
                }
                .total()
            )
        );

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
        let turned = (orbit == RotationOrbit::HalfPeriod).then(|| Box::new(any_cold_rate()));
        RotationRate {
            log_kappa: 5.0,
            bar: crate::RotationBar {
                gaussian: 0.25,
                beads: 0.5,
                angle: 0.0,
                coordinate: 1.0,
                winding: 0.0,
                energies: 0.0,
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
    fn a_surrogate_is_refused_beside_settings_it_does_not_read() {
        let cbe = "kind = \"cbe\"\nlibrary = \"libcbe.so\"";
        let table = "[surrogate]\nlibrary = \"libgpridge.so\"";
        for (top, pes, table, reason) in [
            ("", "kind = \"proton\"", table, "potlibc surface"),
            ("strictness = \"certified\"", cbe, table, "production"),
            ("route = \"uniform\"", cbe, table, "route"),
            ("orbit = \"direct\"", cbe, table, "orbit"),
            ("bend_integral = true", cbe, table, "bend_integral"),
            (
                "direction_integral = true",
                cbe,
                table,
                "direction_integral",
            ),
            ("uniform = true", cbe, table, "uniform"),
            (
                "",
                cbe,
                "[surrogate]\nlibrary = \"l\"\n[anharmonic]",
                "anharmonic",
            ),
        ] {
            let text = format!(
                "temperatures = [300.0]\n{top}\n[system]\nname = \"h\"\nmolecule = true\n\
                 [pes]\n{pes}\n{table}\n"
            );
            let config: WorkflowConfig = toml::from_str(&text).expect("config");
            let error = validate_surrogate(&config).expect_err("refused");
            assert!(error.to_string().contains(reason), "{top}: {error}");
        }
    }

    #[test]
    fn engine_calls_are_split_between_the_row_and_the_bend() {
        let counted = |force_calls| SurfaceSnapshot {
            changed_step: None,
            other_steps: 0,
            force_calls: Some(force_calls),
            engine_calls: Some(force_calls / 50),
            exact_hvps: Some(3 * force_calls),
            hessians: Some(force_calls / 100),
            failure: None,
            gp: None,
        };

        let mut row = gaussian_row(8.0);
        row.evaluations.forces = 77;
        apply_bend(&mut row, Ok(bend_rate(GaussianOrbit::Straight)));
        let asked = row.bend.as_ref().expect("bend").evaluations.forces;
        apply_integral_delta(&mut row, &counted(100), None, &counted(30_100));
        let bend = row.bend.as_ref().expect("bend");
        assert_eq!(bend.evaluations.forces, 30_000);
        assert_eq!(bend.evaluations.solver_force_requests, Some(asked));
        assert_eq!(row.evaluations.forces, 77);

        let mut row = index_refusal();
        apply_bend(&mut row, Ok(bend_rate(GaussianOrbit::Bent)));
        let gaussian = row.evaluations.forces;
        apply_integral_delta(
            &mut row,
            &counted(100),
            Some(&counted(30_100)),
            &counted(30_500),
        );
        let bend = row.bend.as_ref().expect("bend");
        assert_eq!(bend.evaluations.forces, 30_000);
        assert_eq!(bend.evaluations.engine_calls, Some(600));
        assert_eq!(bend.evaluations.exact_hvps, Some(90_000));
        assert_eq!(bend.evaluations.hessians, Some(300));
        assert_eq!(bend.evaluations.solver_force_requests, Some(900));
        assert_eq!(row.evaluations.forces, 400);
        assert_eq!(row.evaluations.engine_calls, Some(8));
        assert_eq!(row.evaluations.exact_hvps, Some(1_200));
        assert_eq!(row.evaluations.hessians, Some(4));
        assert_eq!(row.evaluations.solver_force_requests, Some(gaussian));

        let mut row = gaussian_row(8.0);
        apply_bend(&mut row, Err(SiError::runtime("no path")));
        apply_integral_delta(&mut row, &counted(100), None, &counted(30_100));
        let bend = row.bend.expect("bend");
        assert_eq!(bend.evaluations.forces, 0);
        assert!(bend.evaluations.solver_force_requests.is_none());
    }

    /// One atom with `E = y x² + z⁴` in eV and Å.
    mod quartic {
        use rgpot_core::engine::{
            CoordTransformFn, EnginePotential, EngineSymbols, RgpotEngineCaps,
            RgpotEngineDerivativeReport, RgpotEnginePot, ENGINE_ERR_UNSUPPORTED,
        };
        use std::cell::Cell;
        use std::ffi::{c_char, c_int, c_long, c_void};
        use std::ptr::NonNull;

        thread_local! {
            /// Which of the next calls come from another electronic state, one bit for each.
            pub static OTHER_STATE: Cell<u64> = const { Cell::new(0) };
            /// Whether every call fails.
            pub static NO_ANSWER: Cell<bool> = const { Cell::new(false) };
        }

        unsafe extern "C" fn version() -> c_int {
            1
        }
        unsafe extern "C" fn create(
            _: *const c_void,
            _: usize,
            _: *mut c_char,
            _: usize,
        ) -> *mut RgpotEnginePot {
            NonNull::dangling().as_ptr()
        }
        unsafe extern "C" fn destroy(_: *mut RgpotEnginePot) {}
        unsafe extern "C" fn force(
            _: *mut RgpotEnginePot,
            _: c_long,
            r: *const f64,
            _: *const c_int,
            forces: *mut f64,
            energy: *mut f64,
            _: *mut f64,
            _: *const f64,
            _: Option<CoordTransformFn>,
            _: *mut c_void,
        ) -> c_int {
            if NO_ANSWER.get() {
                return 1;
            }
            unsafe {
                let [x, y, z] = *r.cast::<[f64; 3]>();
                *energy = y * x * x + z.powi(4);
                *forces.cast::<[f64; 3]>() = [-2.0 * x * y, -x * x, -4.0 * z.powi(3)];
                let next = OTHER_STATE.get();
                OTHER_STATE.set(next >> 1);
                if next & 1 == 1 {
                    *energy += 4.5;
                    *forces = 3.0 - 2.0 * x * y;
                }
            }
            0
        }
        unsafe extern "C" fn hvp(
            _: *mut RgpotEnginePot,
            _: c_long,
            r: *const f64,
            _: *const c_int,
            v: *const f64,
            out: *mut f64,
            _: *const f64,
        ) -> c_int {
            unsafe {
                *out.cast::<[f64; 3]>() = product(*r.cast(), *v.cast());
            }
            0
        }
        unsafe extern "C" fn caps(_: *const RgpotEnginePot, out: *mut RgpotEngineCaps) -> c_int {
            unsafe { (*out).analytic_hvp = 1 };
            0
        }

        pub fn product([x, y, z]: [f64; 3], [a, b, c]: [f64; 3]) -> [f64; 3] {
            [2.0 * (y * a + x * b), 2.0 * x * a, 12.0 * z * z * c]
        }

        /// Barrier of [`narrow`] in eV, and its width in Angstrom.
        pub const NARROW: [f64; 2] = [1.4, 0.0085];
        thread_local! {
            /// Where [`narrow`] jumps, in Angstrom, by how much its slope does in eV/Angstrom,
            /// and by how much its energy in eV.
            pub static JUMP: Cell<[f64; 3]> = const { Cell::new([0.0; 3]) };
            /// Where the curvature of [`narrow`] jumps, in Angstrom, and by how much in
            /// eV/Angstrom^2.
            pub static CORNER: Cell<[f64; 2]> = const { Cell::new([0.0; 2]) };
            /// Mass of the atom that crosses it, in atomic mass units.
            pub static MASS: Cell<f64> = const { Cell::new(200.0) };
            /// How much wider the barrier is than [`NARROW`].
            pub static WIDER: Cell<f64> = const { Cell::new(1.0) };
            /// By which share the curvature along y grows for each Angstrom from the top of
            /// the barrier, to both sides. It has a corner there.
            pub static STIFFER: Cell<f64> = const { Cell::new(0.0) };
            /// Size of the noise of the slope in eV/Angstrom.
            pub static NOISE: Cell<f64> = const { Cell::new(0.0) };
            /// Curvature along z in eV/Angstrom^2, and by how much the slope grows with the
            /// fifth power of z in eV/Angstrom^6.
            pub static ALONG_Z: Cell<[f64; 2]> = const { Cell::new([40.0, 0.0]) };
        }

        /// A barrier along x that is narrower than the displacements of a four-call product,
        /// and two vibrations.
        unsafe extern "C" fn narrow(
            _: *mut RgpotEnginePot,
            _: c_long,
            r: *const f64,
            _: *const c_int,
            forces: *mut f64,
            energy: *mut f64,
            _: *mut f64,
            _: *const f64,
            _: Option<CoordTransformFn>,
            _: *mut c_void,
        ) -> c_int {
            unsafe {
                let [x, y, z] = *r.cast::<[f64; 3]>();
                let ([height, width], [place, slope_jump, energy_jump]) = (NARROW, JUMP.get());
                let width = width * WIDER.get();
                let top = height / (x / width).cosh().powi(2);
                let beyond = x > place;
                let [corner, bend] = CORNER.get();
                let past = (x - corner).max(0.0);
                let growth = STIFFER.get();
                let stiff = 20.0 * (1.0 + growth * x.abs());
                let [soft, wall] = ALONG_Z.get();
                *energy = top
                    + 0.5 * stiff * y * y
                    + 0.5 * soft * z * z
                    + wall / 6.0 * z.powi(6)
                    + 0.5 * bend * past * past
                    + if beyond {
                        slope_jump * (x - place) + energy_jump
                    } else {
                        0.0
                    };
                let slope = -2.0 / width * (x / width).tanh() * top;
                let step = if beyond { slope_jump } else { 0.0 };
                // The same at the same place, as in an engine.
                let bits = x.to_bits().wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let noise = (bits >> 32) as f64 / f64::from(u32::MAX) - 0.5;
                let step = step + bend * past + NOISE.get() * noise;
                let across = 10.0 * growth * x.signum() * y * y;
                let along_z = soft * z + wall * z.powi(5);
                *forces.cast::<[f64; 3]>() = [-slope - step - across, -stiff * y, -along_z];
            }
            0
        }

        thread_local! {
            /// Error of the forces of [`rough`] in hartree/bohr.
            pub static FORCE_ERROR: Cell<f64> = const { Cell::new(0.0) };
        }
        /// Height of [`rough`] in hartree. Its width is 1 bohr.
        pub const ROUGH_HEIGHT: f64 = 0.02;

        /// A smooth barrier along x and two vibrations. The forces have an error that changes
        /// from one geometry to the next.
        unsafe extern "C" fn rough(
            _: *mut RgpotEnginePot,
            _: c_long,
            r: *const f64,
            _: *const c_int,
            forces: *mut f64,
            energy: *mut f64,
            _: *mut f64,
            _: *const f64,
            _: Option<CoordTransformFn>,
            _: *mut c_void,
        ) -> c_int {
            use super::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};
            unsafe {
                let place = (*r.cast::<[f64; 3]>()).map(|x| x * ANGSTROM_TO_BOHR);
                let [x, y, z] = place;
                let top = ROUGH_HEIGHT / x.cosh().powi(2);
                *energy = (top + 0.05 * y * y + 0.08 * z * z) / EV_TO_HARTREE;
                let slopes = [-2.0 * x.tanh() * top, 0.1 * y, 0.16 * z];
                let phase = 1.0e6 * (x + 1.7 * y + 2.3 * z);
                *forces.cast::<[f64; 3]>() = [0, 1, 2].map(|i| {
                    let turn = (phase * f64::from(i + 2).sqrt() + f64::from(i)).sin();
                    let error = FORCE_ERROR.get() * 2.0_f64.sqrt() * turn;
                    -(slopes[i as usize] + error) * ANGSTROM_TO_BOHR / EV_TO_HARTREE
                });
            }
            0
        }

        /// Most geometries that [`batched`] answers in one call.
        pub const ROOM: usize = 5;

        /// Every geometry as [`force`] answers it. One below `x = -9` is refused.
        unsafe extern "C" fn force_batch(
            engine: *mut RgpotEnginePot,
            systems: c_long,
            atoms: c_long,
            r: *const f64,
            numbers: *const c_int,
            forces: *mut f64,
            energies: *mut f64,
            _: *mut f64,
            _: *const f64,
            _: Option<CoordTransformFn>,
            _: *mut c_void,
        ) -> c_int {
            let systems = systems as usize;
            unsafe {
                if systems > ROOM || (0..systems).any(|n| *r.add(3 * n) < -9.0) {
                    return 1;
                }
                (0..systems).fold(0, |code, n| {
                    let (at, forces) = (r.add(3 * n), forces.add(3 * n));
                    let (energy, null) = (energies.add(n), std::ptr::null_mut());
                    let cell = std::ptr::null();
                    code | force(
                        engine,
                        atoms,
                        at,
                        numbers,
                        forces,
                        energy,
                        null,
                        cell,
                        None,
                        null.cast(),
                    )
                })
            }
        }
        unsafe extern "C" fn no_batch(
            _: *mut RgpotEnginePot,
            _: c_long,
            _: c_long,
            _: *const f64,
            _: *const c_int,
            _: *mut f64,
            _: *mut f64,
            _: *mut f64,
            _: *const f64,
            _: Option<CoordTransformFn>,
            _: *mut c_void,
        ) -> c_int {
            ENGINE_ERR_UNSUPPORTED
        }
        unsafe extern "C" fn jets(
            _: *mut RgpotEnginePot,
            systems: c_long,
            _: c_long,
            r: *const f64,
            _: *const c_int,
            v: *const f64,
            _: c_long,
            out: *mut f64,
            _: *mut RgpotEngineDerivativeReport,
            _: *const f64,
        ) -> c_int {
            for n in 0..systems as usize {
                unsafe {
                    *out.add(3 * n).cast::<[f64; 3]>() =
                        product(*r.add(3 * n).cast(), *v.add(3 * n).cast());
                }
            }
            0
        }
        unsafe extern "C" fn batched_caps(
            _: *const RgpotEnginePot,
            out: *mut RgpotEngineCaps,
        ) -> c_int {
            unsafe {
                (*out).batched = 1;
                (*out).analytic_hvp = 1;
                (*out).jet_order = 1;
            }
            0
        }

        /// An engine that says it has batches. Those of forces are refused
        /// without `served`.
        pub fn batched(served: bool) -> super::EngineSurface {
            let forces = if served { force_batch } else { no_batch };
            let symbols = EngineSymbols::new(version, create, destroy, force)
                .with_force_batch(forces)
                .with_hvp(hvp)
                .with_taylor_jet(jets)
                .with_caps(batched_caps);
            let mut surface = open(symbols);
            surface.use_batches(usize::MAX);
            surface
        }

        pub fn narrow_barrier() -> super::EngineSurface {
            open(EngineSymbols::new(version, create, destroy, narrow))
        }

        pub fn rough_barrier() -> super::EngineSurface {
            open(EngineSymbols::new(version, create, destroy, rough))
        }

        pub fn surface(exact: bool) -> super::EngineSurface {
            let mut symbols = EngineSymbols::new(version, create, destroy, force);
            if exact {
                symbols = symbols.with_hvp(hvp).with_caps(caps);
            }
            open(symbols)
        }

        fn open(symbols: EngineSymbols) -> super::EngineSurface {
            super::EngineSurface {
                engine: unsafe { EnginePotential::from_symbols(symbols, &[]) }.expect("engine"),
                atomic_numbers: vec![1],
                cell: [0.0; 9],
                calls: 0,
                exact_products: 0,
                hessians: 0,
                largest_curvature: 0.0,
                known: None,
                rounds: 0,
                batch: 1,
                product_batch: 1,
                ready: std::collections::VecDeque::new(),
                alone: Vec::new(),
                own_step: false,
                factor: 1.0,
                noise: 0.0,
                measured: false,
                sought: super::Sought::No,
                untried: (0.0, Vec::new()),
                before_narrow: None,
                jumped: false,
                kept_a_kink: false,
                other_steps: 0,
                mixed: None,
                smooth_orbit: false,
                too_long: false,
                misfit: None,
                beside: Vec::new(),
            }
        }
    }

    /// `count` geometries with a direction each.
    fn rows_of_the_quartic(count: usize) -> Vec<Row> {
        let row = |n: usize| {
            let n = n as f64;
            (vec![0.7 + 0.1 * n, -0.4, 1.1], vec![0.3, 1.2 - n, -2.0])
        };
        (0..count).map(row).collect()
    }

    #[test]
    fn expected_products_come_from_few_calls_and_do_not_change() {
        let pairs = rows_of_the_quartic(6);
        let ask = |surface, method| {
            let source = HvpSource::new(method, None).expect("source");
            let (mut gate, handle) = surface_gate(surface, source);
            let expected = gate.expect_products(&mut pairs.iter().cloned());
            let answers = pairs.iter().map(|(x, v)| gate.product(x, v));
            let products = answers.collect::<Result<Vec<_>, _>>().expect("products");
            (expected, products, engine_stats(&mut gate, &handle))
        };
        // A batch of 24 geometries is halved until five fit: 24, 12, 6, 3 and
        // then the rest in threes.
        for (method, forces, exact, calls) in [
            (HvpMethod::FourCall, 24, 0, 11),
            (HvpMethod::Exact, 0, 6, 1),
        ] {
            let (expected, single, one_by_one) = ask(quartic::surface(true), method);
            assert!(!expected);
            assert_eq!(one_by_one.engine_calls, Some(forces + exact));
            let (expected, together, counts) = ask(quartic::batched(true), method);
            assert!(expected);
            assert_eq!(together, single, "{method:?}");
            assert_eq!(counts.force_calls, Some(forces));
            assert_eq!(counts.exact_hvps, Some(exact));
            assert_eq!(counts.engine_calls, Some(calls), "{method:?}");
        }
        // One call finds out that there are no batches.
        let (_, together, counts) = ask(quartic::batched(false), HvpMethod::FourCall);
        let (_, single, _) = ask(quartic::surface(true), HvpMethod::FourCall);
        assert_eq!(together, single);
        assert_eq!(counts.engine_calls, Some(25));
    }

    #[test]
    fn a_second_announcement_of_known_products_costs_nothing() {
        let pairs = rows_of_the_quartic(4);
        let mut engine = quartic::batched(true);
        let source = HvpSource::new(HvpMethod::Exact, None).expect("source");
        assert!(engine.expect(source, &mut pairs.iter().cloned()));
        for node in pairs.chunks(2) {
            assert!(engine.expect(source, &mut node.iter().cloned()));
            for (x, v) in node {
                engine.product(source, x, v).expect("product");
            }
        }
        assert_eq!((engine.rounds, engine.exact_products), (1, 4));
        // Others than the expected ones are answered as well.
        assert!(engine.expect(source, &mut pairs.iter().cloned()));
        let (x, v) = &pairs[2];
        let alone = quartic::surface(true).product(source, x, v);
        for _ in 0..2 {
            let again = engine.product(source, x, v);
            assert_eq!(again.ok().as_ref(), alone.as_ref().ok());
            assert_eq!(engine.rounds, 3);
        }
    }

    #[test]
    fn a_limit_of_the_batch_holds_and_one_turns_batches_off() {
        let points: Vec<_> = rows_of_the_quartic(6)
            .into_iter()
            .map(|row| row.0)
            .collect();
        for (most, calls) in [(4, 2), (2, 3), (1, 6)] {
            let mut engine = quartic::batched(true);
            engine.use_batches(most);
            engine.many(&points).expect("forces");
            assert_eq!((engine.rounds, engine.calls), (calls, 6));
        }
    }

    #[test]
    fn a_geometry_that_fails_only_in_a_batch_is_asked_for_alone() {
        for bad in 0..4 {
            let mut points: Vec<_> = rows_of_the_quartic(4)
                .into_iter()
                .map(|row| row.0)
                .collect();
            points[bad][0] = -20.0;
            let mut engine = quartic::batched(true);
            engine.use_batches(4);
            let together = engine.many(&points).expect("forces");
            let mut single = quartic::surface(true);
            for (point, answer) in points.iter().zip(&together) {
                assert_eq!(answer, &single.one(point).expect("force"));
            }
            // The call of four, both halves, and the half with it one by one.
            assert_eq!((engine.rounds, engine.batch), (5, 2), "{bad}");
        }
    }

    #[test]
    fn a_whole_hessian_is_one_call_of_an_engine_with_batches() {
        let x = [0.7, -0.4, 1.1];
        let mut engine = quartic::batched(true);
        let hessian = engine.whole_hessian(&x).expect("Hessian");
        let single = quartic::surface(true).whole_hessian(&x).expect("Hessian");
        assert_eq!(hessian, single);
        assert_eq!((engine.rounds, engine.hessians), (1, 1));
        assert_eq!(engine.exact_products, 0);
    }

    #[test]
    fn a_product_costs_and_errs_as_its_method_says() {
        let x = [0.7, -0.4, 1.1];
        let v = [0.3, 1.2, -2.0];
        let norm = v.iter().map(|value| value * value).sum::<f64>().sqrt();
        let to_atomic = EV_TO_HARTREE / (ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR);
        let exact = quartic::product(x.map(|value| value / ANGSTROM_TO_BOHR), v)
            .map(|value| value * to_atomic);

        for (method, step, calls, exact_products) in [
            (HvpMethod::FourCall, None, 4, 0),
            (HvpMethod::TwoCall, Some(1.0e-2), 2, 0),
            (HvpMethod::SixCall, Some(1.0e-2), 6, 0),
            (HvpMethod::Exact, None, 0, 1),
        ] {
            let source = HvpSource::new(method, step).expect("source");
            let (mut gate, handle) = surface_gate(quartic::surface(true), source);
            let product = gate.product(&x, &v).expect("product");
            // The quartic term leaves `4 h² v_z³` in a two-call product.
            let width = 1.0e-2 / ANGSTROM_TO_BOHR / norm;
            let left = [0.0, 0.0, 4.0 * width * width * v[2].powi(3) * to_atomic];
            for i in 0..3 {
                let miss = if method == HvpMethod::TwoCall {
                    left[i]
                } else {
                    0.0
                };
                assert!(
                    (product[i] - exact[i] - miss).abs() < 1e-12,
                    "{method:?} {i}: {} {}",
                    product[i],
                    exact[i]
                );
            }
            let counts = engine_stats(&mut gate, &handle);
            assert_eq!(counts.force_calls, Some(calls));
            assert_eq!(counts.exact_hvps, Some(exact_products));
        }
    }

    #[test]
    fn whole_hessians_come_from_exact_products_and_are_counted_apart() {
        let x = [0.7, -0.4, 1.1];
        let positions = x.map(|value| value / ANGSTROM_TO_BOHR);
        let to_atomic = EV_TO_HARTREE / (ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR);
        // Differenced products do not keep the engine from whole Hessians.
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");

        let (mut gate, handle) = surface_gate(quartic::surface(true), source);
        assert!(gate.whole_hessian(&x).expect("no Hessian").is_none());
        use_whole_hessians(&mut gate, &handle).expect("engine");
        let hessian = gate.whole_hessian(&x).expect("Hessian").expect("whole");
        for column in 0..3 {
            let mut unit = [0.0; 3];
            unit[column] = 1.0;
            let exact = quartic::product(positions, unit);
            for row in 0..3 {
                assert!((hessian[row * 3 + column] - exact[row] * to_atomic).abs() < 1e-15);
            }
        }
        let counts = engine_stats(&mut gate, &handle);
        assert_eq!(counts.hessians, Some(1));
        assert_eq!(counts.exact_hvps, Some(0));
        assert_eq!(counts.force_calls, Some(0));

        let (mut gate, handle) = surface_gate(quartic::surface(false), source);
        use_whole_hessians(&mut gate, &handle).expect("engine");
        assert!(gate.whole_hessian(&x).expect("no Hessian").is_none());
    }

    #[test]
    fn whole_hessians_leave_only_the_saddle_to_the_step_error() {
        let (_, handle) = surface_gate(
            quartic::surface(true),
            HvpSource::new(HvpMethod::FourCall, None).expect("source"),
        );
        let system = ColdSystem {
            masses: &[1836.0; 3],
            x_ts: &[1.0, -0.5, 1.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut coeff = vec![0.0; 3 * 8];
        coeff[..3].copy_from_slice(system.x_ts);
        coeff[3] = 0.1;
        let orbit = Orbit::new(&coeff, 8, crate::chirp::ChirpMap::plain(1.0).expect("map"));
        let error = |method| {
            let source = HvpSource::new(method, None).expect("source");
            let saddle = Differenced::Saddle {
                orbit: &orbit,
                noise: None,
                measured: None,
            };
            let calls = 1_000_000;
            let error = engine_step_error(
                &handle, source, &system, 1000.0, saddle, calls, 1e-3, None, 0.0,
            );
            size(error.expect("step error"))
        };
        // Six calls for each coordinate, however many the rate took.
        assert!(error(HvpMethod::FourCall) < 1e-6);
        assert_eq!(lock_engine(&handle).expect("engine").calls, 18);
        // Exact products are compared with the forces at the saddle and at six places of the
        // orbit: at each two looks of four forces, and the force between them.
        assert_eq!(error(HvpMethod::Exact), 0.0);
        assert_eq!(lock_engine(&handle).expect("engine").calls, 18 + 7 * 9);
    }

    fn size(error: ProductError) -> f64 {
        match error {
            ProductError::Estimate(Some(size)) => size,
            other => panic!("{other:?}"),
        }
    }

    /// The noise of an energy is taken from these, so they must not cost a call.
    #[test]
    fn a_differenced_product_keeps_its_energies() {
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let (mut gate, handle) = surface_gate(quartic::surface(false), source);
        let (x, v) = ([0.7, -0.4, 1.1], [0.0, 0.0, 2.0]);
        assert!(gate.energies_of_product().is_empty());
        gate.product(&x, &v).expect("product");
        let far = gate.energies_of_product();
        gate.independent_product(&x, &v).expect("product");
        let near = gate.energies_of_product();
        assert_eq!(force_calls(&handle).expect("calls"), 8);
        assert!(gate.energies_of_product().is_empty());
        assert_eq!((near.len(), far.len()), (2, 2));
        assert_eq!((near[0][0], near[1]), (0.5 * far[0][0], far[0]));
        assert_eq!(far[1][0], 2.0 * far[0][0]);
        for [step, sides @ ..] in near.into_iter().chain(far) {
            for (side, energy) in [step, -step].into_iter().zip(sides) {
                assert_eq!(gate.one(&[x[0], x[1], x[2] + side]).expect("one").0, energy);
            }
        }
    }

    /// The larger of what the samples along the orbit show and what the rate
    /// measured. The difference between a step and half of it is 15/16 of the
    /// error of the longer one, for a formula of fourth order.
    #[test]
    fn the_step_error_is_the_larger_of_two_estimates() {
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let (_, handle) = surface_gate(quartic::surface(false), source);
        let system = ColdSystem {
            masses: &[1836.0; 3],
            x_ts: &[1.0, -0.5, 1.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut coeff = vec![0.0; 3 * 8];
        coeff[..3].copy_from_slice(system.x_ts);
        coeff[3] = 0.1;
        let orbit = Orbit::new(&coeff, 8, crate::chirp::ChirpMap::plain(1.0).expect("map"));
        let ask = |change: Option<Result<f64, String>>| {
            let along = Differenced::Along {
                orbit: &orbit,
                change: change.as_ref(),
                noise: None,
                measured: None,
            };
            engine_step_error(
                &handle, source, &system, 1000.0, along, 1000, 1e-3, None, 0.0,
            )
        };
        let error = |change: Option<f64>| size(ask(change.map(Ok)).expect("step error"));
        let sampled = error(None);
        assert!(sampled > 0.0 && sampled.is_finite(), "{sampled}");
        assert_eq!(error(Some(0.5 * sampled)), sampled);
        let measured = error(Some(3.0 * sampled));
        assert!((measured / (3.2 * sampled) - 1.0).abs() < 1e-12);
        // The samples do not stand in for a measurement that failed.
        let calls = || lock_engine(&handle).expect("engine").calls;
        let before = calls();
        let ProductError::Unknown(unknown) = ask(Some(Err("no answer".into()))).expect("rate")
        else {
            panic!("the error is not known");
        };
        assert!(unknown.contains("no answer"), "{unknown}");
        assert_eq!(calls(), before);
        // What the measurement found about the surface does.
        let jump = lock_engine(&handle)
            .expect("engine")
            .surface_at_fault("a jump".into());
        let refused = ask(Some(Err(jump.to_string()))).expect_err("a jump");
        assert!(refused.to_string().contains("a jump"), "{refused}");
        // A jump at an earlier temperature does not make a failed call one.
        let later = ask(Some(Err("no answer".into()))).expect("rate");
        assert!(matches!(later, ProductError::Unknown(_)), "{later:?}");

        // After a shorter step the orbit is searched for a jump.
        lock_engine(&handle).expect("engine").factor = 0.25;
        quartic::NO_ANSWER.set(true);
        let failed = ask(None).expect("rate");
        quartic::NO_ANSWER.set(false);
        assert!(
            matches!(&failed, ProductError::Unknown(reason) if reason.contains("search for a jump")),
            "{failed:?}"
        );
        assert!(size(ask(None).expect("smooth")) > 0.0);
        quartic::OTHER_STATE.set(0x5555_5555_5555_5555);
        let refused = ask(None).expect_err("a jump on the orbit");
        quartic::OTHER_STATE.set(0);
        assert!(refused.to_string().contains("smooth surface"), "{refused}");
    }

    #[test]
    fn a_product_with_a_gradient_of_another_state_is_taken_again() {
        let (x, v) = ([0.7, -0.4, 1.1], [0.3, 1.2, -2.0]);
        for (method, calls) in [
            (HvpMethod::FourCall, 4),
            (HvpMethod::TwoCall, 2),
            (HvpMethod::SixCall, 6),
        ] {
            let source = HvpSource::new(method, None).expect("source");
            let (mut gate, handle) = surface_gate(quartic::surface(false), source);
            let clean = gate.product(&x, &v).expect("product");
            let mut before = lock_engine(&handle).expect("engine").calls;
            assert_eq!(before, calls);
            for wrong in 1..1 << calls {
                quartic::OTHER_STATE.set(wrong);
                let again = gate.product(&x, &v).expect("product");
                for (again, clean) in again.iter().zip(&clean) {
                    assert!((again - clean).abs() < 1e-7, "{method:?} {wrong}");
                }
                let after = lock_engine(&handle).expect("engine").calls;
                // Here the other state has the same curvature, so a pair of calls from it
                // gives the right difference.
                let mixed = [wrong & 3, wrong >> 2 & 3, wrong >> 4]
                    .into_iter()
                    .any(|pair| pair == 1 || pair == 2);
                assert_eq!(after - before, if mixed { 2 * calls } else { calls });
                before = after;
            }
            quartic::OTHER_STATE.set(0x5555_5555_5555_5555);
            let error = gate.product(&x, &v).expect_err("changing state");
            assert!(error.to_string().contains("electronic state"), "{error}");
            // Few more calls show that the gradients jump.
            let search = lock_engine(&handle).expect("engine").calls - before - 4 * calls;
            assert!((1..150).contains(&search), "{search}");
            quartic::OTHER_STATE.set(0);
        }
    }

    /// The two differences of a product disagree in the same way where the surface bends
    /// within the displacements and where its slope jumps there.
    #[test]
    fn a_step_too_long_for_the_surface_is_told_from_a_jump() {
        let [height, width] = quartic::NARROW;
        let exact = -2.0 * height / (width * width) * EV_TO_HARTREE / ANGSTROM_TO_BOHR.powi(2);
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let product =
            |engine: &mut EngineSurface| engine.product(source, &[0.0; 3], &[1.0, 0.0, 0.0]);

        let mut engine = quartic::narrow_barrier();
        for _ in 0..2 {
            let error = product(&mut engine).expect_err("a given step").to_string();
            assert!(error.ends_with("no jump"), "{error}");
        }

        engine.own_step = true;
        let error = product(&mut engine).expect_err("a long step").to_string();
        assert!(error.contains("no jump"), "{error}");
        assert!(engine.calls < 3 * 160, "{}", engine.calls);
        let shorter = product(&mut engine).expect("a shorter step");
        assert_eq!(engine.factor, 0.25);
        assert!((shorter[0] / exact - 1.0).abs() < 1e-2, "{shorter:?}");

        // Jumps of the slope or of the energy at random places and of random sizes, from the
        // smallest that counts to one as large as the slope of the barrier.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let reach = 0.01 / ANGSTROM_TO_BOHR;
        for case in 0..4000 {
            let place = reach * (2.0 * random() - 1.0);
            let size = 1.0e-4 * 3.0e4_f64.powf(random()) / EV_TO_HARTREE;
            let jump = if case % 2 == 0 {
                [place, size * ANGSTROM_TO_BOHR, 0.0]
            } else {
                [place, 0.0, size]
            };
            quartic::JUMP.set(jump);
            let mut engine = quartic::narrow_barrier();
            engine.own_step = true;
            // The differences can agree by chance with one of the four steps.
            if let Err(error) = product(&mut engine) {
                let error = error.to_string();
                assert!(error.contains("one smooth surface"), "{jump:?}: {error}");
            }
            assert_eq!(engine.factor, 1.0);
            let line = |share: f64| vec![0.01 * (2.0 * share - 1.0), 0.0, 0.0];
            let rough = engine.roughness(&LINE_INTERVALS, line).expect("line");
            assert!(rough.jumps(), "{jump:?}");
        }
        quartic::JUMP.set([0.0; 3]);
    }

    /// Noise is in every part of a path, a jump in one, and both together are a jump.
    #[test]
    fn noise_takes_longer_steps_and_is_told_from_a_jump() {
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let products = |engine: &mut EngineSurface| -> Vec<f64> {
            (0..12)
                .map(|n| {
                    let x = [0.03 * f64::from(n), 0.01, -0.02];
                    let product = engine
                        .product(source, &x, &[1.0, 0.4, -0.3])
                        .expect("product");
                    let top = 2.0 * quartic::ROUGH_HEIGHT / x[0].cosh().powi(2);
                    let bend = top * (2.0 - 3.0 / x[0].cosh().powi(2));
                    [bend, 0.04, -0.048]
                        .iter()
                        .zip(product)
                        .fold(0.0, |most: f64, (exact, got)| most.max((exact - got).abs()))
                })
                .collect()
        };
        for (noise, factor) in [
            (0.0, 1.0),
            (3.0e-8, 1.0),
            (6.0e-7, 4.0),
            (3.0e-6, 4.0),
            (3.0e-5, 8.0),
        ] {
            quartic::FORCE_ERROR.set(noise);
            let mut engine = quartic::rough_barrier();
            engine.own_step = true;
            let missed = products(&mut engine);
            assert_eq!(engine.factor, factor, "{noise:e}");
            // One measurement of 17 calls at most, and no product twice after it.
            assert!(engine.calls <= 12 * 4 + 17 + 4 * 4, "{}", engine.calls);
            let room = 4.0 * noise / (factor * FOUR_CALL_STEP_BOHR) + 1.0e-5;
            let (_, last) = missed.split_at(6);
            assert!(
                last.iter().all(|error| *error < room),
                "{noise:e}: {missed:?}"
            );
            if factor > 1.0 {
                assert!(
                    (0.5..2.0).contains(&(engine.noise / noise)),
                    "{}",
                    engine.noise
                );
            }

            // A step that was given stays, and noise does not refuse its products.
            let mut given = quartic::rough_barrier();
            products(&mut given);
            assert_eq!(given.factor, 1.0);
        }

        // Longer steps that do not fit the surface go back.
        quartic::FORCE_ERROR.set(0.0);
        let mut engine = quartic::narrow_barrier();
        (engine.own_step, engine.factor) = (true, 4.0);
        let mut ask = || {
            engine
                .product(source, &[0.0; 3], &[1.0, 0.0, 0.0])
                .map(|_| ())
        };
        let tries = (0..4).position(|_| ask().is_ok());
        assert_eq!((tries, engine.factor), (Some(1), 0.25));
    }

    /// The saddle alone leaves more than 0.05 of `ln κ` uncertain. The bar holds that.
    #[test]
    fn a_saddle_that_noise_hides_has_a_rate_with_a_larger_bar() {
        let rate = |noise: f64| {
            quartic::FORCE_ERROR.set(noise);
            let mut surface = quartic::rough_barrier();
            surface.own_step = true;
            let config = barrier_config(&[150.0], Strictness::Production);
            let mut rows = barrier_rows(&config, 1.0 * AMU, quartic::ROUGH_HEIGHT, surface, 0).0;
            quartic::FORCE_ERROR.set(0.0);
            let mut row = rows.remove(0);
            row.stopping_bar.compare(1.0e-4, row.formula, row.status);
            row
        };
        let clean = rate(0.0);
        assert_eq!(clean.stopping_bar.target_met, Some(true));
        let exact = clean.ln_kappa.expect("a rate");
        for noise in [1.0e-6, 1.0e-5, 3.0e-5] {
            let row = rate(noise);
            let bar = row.stopping_bar.total.expect("a bar");
            let value = row.ln_kappa.expect("a rate");
            assert_eq!(row.stopping_bar.target_met, Some(false));
            assert!(
                (value - exact).abs() <= bar,
                "{noise:e}: {value} {exact} {bar}"
            );
            assert!(row.evaluations.hvp_step_bohr > Some(FOUR_CALL_STEP_BOHR));
        }
    }

    /// A run on a barrier of three coordinates.
    fn barrier_config(temperatures: &[f64], strictness: Strictness) -> WorkflowConfig {
        let mut config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [900.0]
                [system]
                name = "narrow"
                [pes]
                kind = "rgpot"
                engine = "none"
                config = "none"
            "#,
        )
        .expect("config");
        config.temperatures = temperatures.to_vec();
        config.strictness = strictness;
        config
    }

    /// The logarithm of the rate over the narrow barrier in the limit of its orbit.
    fn known_narrow(beta: f64) -> f64 {
        let [height, width] = quartic::NARROW;
        let mass = 200.0 * AMU;
        let (height, width) = (height * EV_TO_HARTREE, width * ANGSTROM_TO_BOHR);
        // The orbit of period `beta` has the energy `(a / beta)²`.
        let a = std::f64::consts::PI * quartic::WIDER.get() * width * (2.0 * mass).sqrt();
        let energy = (a / beta).powi(2);
        let action = 2.0 * a * (height.sqrt() - energy.sqrt()) + beta * energy;
        let slope = 0.5 * a * energy.powf(-1.5);
        0.5 * (std::f64::consts::TAU / slope).ln() + beta.ln() - action + beta * height
    }

    /// The rows of a symmetric Eckart barrier that is narrower than the first displacements,
    /// and the calls of its engine. The engine fails at question `stops` of the monitor.
    fn narrow_rows(
        config: &WorkflowConfig,
        own_step: bool,
        stops: usize,
    ) -> (Vec<RateRecord>, u64) {
        let mut surface = quartic::narrow_barrier();
        surface.own_step = own_step;
        let height = quartic::NARROW[0] * EV_TO_HARTREE;
        barrier_rows(config, quartic::MASS.get() * AMU, height, surface, stops)
    }

    /// The same for a barrier of the given `height` in hartree.
    fn barrier_rows(
        config: &WorkflowConfig,
        mass: f64,
        height: f64,
        surface: EngineSurface,
        stops: usize,
    ) -> (Vec<RateRecord>, u64) {
        // Any run that makes a report to fill.
        let proton: WorkflowConfig = toml::from_str(
            "temperatures = [150.0]\n[system]\nname = \"p\"\n[pes]\nkind = \"proton\"\n",
        )
        .expect("config");
        let geometry = Geometry {
            symbols: vec!["Hg".to_string()],
            coordinates_bohr: vec![0.0; 3],
            masses_au: vec![mass; 3],
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 3],
        };
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let (mut gate, handle) = surface_gate(surface, source);
        let mut report = execute(&proton, WorkflowCommand::Rate).expect("report");
        report.results.clear();
        report.hvp = Some(source);
        let mut asked = 0;
        run_generic_monitored(
            config,
            WorkflowCommand::Rate,
            &geometry,
            height,
            &mut gate,
            &mut report,
            |gate| {
                asked += 1;
                let mut stats = engine_stats(gate, &handle);
                if asked == stops {
                    stats.failure = Some("the engine stopped".to_string());
                }
                stats
            },
            |system, beta, products, calls, free| {
                let target = target(config);
                engine_step_error(
                    &handle, source, system, beta, products, calls, target, free, 0.0,
                )
            },
        );
        let calls = lock_engine(&handle).expect("engine").calls;
        (report.results, calls)
    }

    #[test]
    fn a_row_starts_again_with_a_shorter_step() {
        let config = barrier_config(&[900.0, 700.0], Strictness::Production);
        let run = |own_step| narrow_rows(&config, own_step, 0);

        // A jump on the orbit, out of reach of the displacements at the saddle.
        for jump in [
            [0.0065, 0.0, 0.01],
            [-0.0065, 0.0, -1.0],
            [0.0065, 0.1, 0.0],
        ] {
            quartic::JUMP.set(jump);
            for row in run(true).0 {
                let reason = row.refusal.expect("a refusal").reason;
                assert!(reason.contains("one smooth surface"), "{jump:?}: {reason}");
                assert!(row.evaluations.hvp_step_bohr.is_none());
            }
        }
        quartic::JUMP.set([0.0; 3]);
        // On the wider one no product fails, but some need another step than the rest.
        for wider in [1.0, 1.5] {
            quartic::WIDER.set(wider);
            for row in run(false).0 {
                // The uniform rate can hold where the plain one is refused.
                if let Some(rate) = &row.recommended {
                    let known = known_narrow(1.0 / (KB_DEFAULT * row.temperature_k));
                    let bar = rate.bar.expect("a bar");
                    assert!((rate.ln_kappa - known).abs() <= bar, "{known}");
                }
                let refusal = row.plain_refusal.or(row.refusal).expect("a refusal");
                let reason = refusal.reason;
                assert!(reason.contains(STEP_TOO_LONG), "{reason}");
            }
            let (rows, calls) = run(true);
            assert_eq!(rows.len(), 2);
            assert!(rows.iter().map(|row| row.evaluations.forces).sum::<u64>() <= calls);
            for row in rows {
                let step = row.evaluations.hvp_step_bohr.expect("a shorter step");
                assert_eq!(step, 0.25 * FOUR_CALL_STEP_BOHR);
                let known = known_narrow(1.0 / (KB_DEFAULT * row.temperature_k));
                let (value, bar) = (
                    row.ln_kappa.expect("a rate"),
                    row.stopping_bar.total.expect("a bar"),
                );
                assert!((value - known).abs() <= bar, "{value} {known} {bar:e}");
                assert!(bar < 5.0e-2, "{bar:e}");
            }
        }
        quartic::JUMP.set([0.0065, 0.0, 0.01]);
        for row in run(true).0 {
            row.refusal.expect("a refusal");
            assert!(row.evaluations.hvp_step_bohr.is_none());
        }
        quartic::JUMP.set([0.0; 3]);
        quartic::WIDER.set(1.9);
        let colder = |own_step| {
            let row = run(own_step).0.pop().expect("the colder row");
            // A row whose own orbit is refused can still have the uniform rate.
            (row.ln_kappa, row.plain_refusal.or(row.refusal))
        };
        let reason = colder(false).1.expect("a refusal").reason;
        assert!(reason.contains(STEP_TOO_LONG), "{reason}");
        let value = colder(true).0.expect("a rate");
        let known = known_narrow(1.0 / (KB_DEFAULT * 700.0));
        assert!((value - known).abs() < 6.0e-5, "{value} {known}");
        quartic::WIDER.set(1.0);
    }

    /// Hessians between which the determinant interpolates are made of the same products.
    #[test]
    fn an_interpolated_row_starts_again_with_a_shorter_step() {
        // A corner beside the orbit, which displacements with the first step reach.
        quartic::JUMP.set([0.0187, 1.7e-4, 0.0]);
        quartic::WIDER.set(0.0134 / quartic::NARROW[1]);
        let row = |config: &WorkflowConfig| narrow_rows(config, true, 0).0.pop().expect("a row");
        let certified = row(&barrier_config(&[597.1], Strictness::Certified));
        let mut config = barrier_config(&[597.1], Strictness::Production);
        config.determinant = crate::DeterminantRoute::Interpolated;
        let found = row(&config);
        quartic::JUMP.set([0.0; 3]);
        quartic::WIDER.set(1.0);
        let step = found.evaluations.hvp_step_bohr;
        assert_eq!(step, Some(0.25 * FOUR_CALL_STEP_BOHR));
        let exact = certified.ln_kappa.expect("a certified rate");
        let value = found.ln_kappa.expect("a rate");
        let bar = found.stopping_bar.total.expect("a bar");
        assert!((value - exact).abs() <= bar, "{value} {exact} {bar:e}");
        assert!(bar < 2.0e-4, "{bar:e}");
        // The direct determinant with the first step would take as many again.
        let forces = found.evaluations.forces;
        assert!(forces < 20_000, "{forces}");
    }

    /// A shorter step fits the last product that needed another one, and would be refused for
    /// the kink on the orbit. The points gave a rate with the first step, and it stays.
    #[test]
    fn a_kink_on_the_orbit_costs_no_rate_from_points() {
        quartic::JUMP.set([0.0150, 1.02e-3, 0.0]);
        quartic::WIDER.set(0.0199 / quartic::NARROW[1]);
        let mut config = barrier_config(&[274.8], Strictness::Production);
        config.determinant = crate::DeterminantRoute::Interpolated;
        let row = narrow_rows(&config, true, 0).0.pop().expect("a row");
        quartic::JUMP.set([0.0; 3]);
        quartic::WIDER.set(1.0);
        let value = row.ln_kappa.expect("a rate");
        let bar = row.stopping_bar.total.expect("a bar");
        assert!((value - 24.568_244_2).abs() <= bar, "{value} {bar:e}");
        assert_eq!(row.evaluations.hvp_step_bohr, None);
    }

    /// Displacements meet a kink that the orbit does not reach. That is no jump for the other
    /// products, and points that give a rate with the first step keep it.
    #[test]
    fn a_kink_beside_the_orbit_costs_no_rate() {
        let rows = [
            (0.0136, 650.4, [0.0171, 4.37e-3, 0.0], Some(5.899162)),
            (0.0173, 452.7, [0.0208, 5.87e-3, 0.0], None),
        ];
        for (width, kelvin, kink, certified) in rows {
            quartic::JUMP.set(kink);
            quartic::WIDER.set(width / quartic::NARROW[1]);
            let mut config = barrier_config(&[kelvin], Strictness::Production);
            config.determinant = crate::DeterminantRoute::Interpolated;
            let row = narrow_rows(&config, true, 0).0.pop().expect("a row");
            quartic::JUMP.set([0.0; 3]);
            quartic::WIDER.set(1.0);
            let value = row.ln_kappa.expect("a rate");
            let shorter = row.evaluations.hvp_step_bohr.is_some();
            assert_eq!(shorter, certified.is_some(), "{kelvin}");
            if let Some(exact) = certified {
                let bar = row.stopping_bar.total.expect("a bar");
                assert!((value - exact).abs() <= bar, "{value} {exact} {bar:e}");
            }
        }
    }

    /// The exact values are integrals over the barrier, without a determinant. A shorter step is
    /// refused on an orbit with a kink, and helps where the kink is beside the orbit.
    #[test]
    fn a_kink_beside_a_sample_of_the_step_error_costs_no_rate() {
        for (width, kelvin, kink, exact, shorter) in [
            (0.0197, 260.1, [0.0065, 4.54e-3, 0.0], 27.688_898, false),
            (0.0137, 588.7, [0.0198, 1.48e-3, 0.0], 7.446_694, true),
        ] {
            quartic::JUMP.set(kink);
            quartic::WIDER.set(width / quartic::NARROW[1]);
            let mut config = barrier_config(&[kelvin], Strictness::Production);
            config.determinant = crate::DeterminantRoute::Interpolated;
            let row = narrow_rows(&config, true, 0).0.pop().expect("a row");
            quartic::JUMP.set([0.0; 3]);
            quartic::WIDER.set(1.0);
            let value = row.ln_kappa.expect("a rate");
            let bar = row.stopping_bar.total.expect("a bar");
            assert!((value - exact).abs() <= bar, "{value} {exact} {bar:e}");
            assert!(bar < 6.0e-3, "{bar:e}");
            assert_eq!(row.evaluations.hvp_step_bohr.is_some(), shorter, "{kelvin}");
            // No second try, which such a kink refuses.
            assert_eq!(row.stopping_bar.shorter_step, None);
        }
    }

    /// A kink passes for noise of the forces while the levels of the determinant are coarse. In
    /// the first row it does so in the fit of the Hessians, whose products are smooth. In the
    /// second one it does in the Hessians themselves, until finer levels show its place.
    #[test]
    fn a_kink_that_passes_for_noise_costs_no_rate() {
        // The exact values are integrals over the barrier, without a determinant.
        for (width, kelvin, kink, exact) in [
            (0.0199, 274.8, [0.0150, 1.02e-3, 0.0], 24.568_244),
            (0.0158, 453.3, [0.0211, 4.02e-3, 0.0], 11.089_543),
        ] {
            quartic::JUMP.set(kink);
            quartic::WIDER.set(width / quartic::NARROW[1]);
            let mut config = barrier_config(&[kelvin], Strictness::Production);
            config.determinant = crate::DeterminantRoute::Interpolated;
            let row = narrow_rows(&config, true, 0).0.pop().expect("a row");
            quartic::JUMP.set([0.0; 3]);
            quartic::WIDER.set(1.0);
            let value = row.ln_kappa.expect("a rate");
            let bar = row.stopping_bar.total.expect("a bar");
            assert!((value - exact).abs() <= bar, "{value} {exact} {bar:e}");
            // The time steps make the rest smaller, and this part is only told.
            let rest = bar - row.stopping_bar.unstable_mode.unwrap_or(0.0);
            assert!(rest < 3.0e-3 && bar < 6.0e-3, "{bar:e} {rest:e}");
        }
    }

    /// The energies fit with no step here, on either side of the barrier.
    #[test]
    fn only_a_kink_is_kept_where_no_step_fits() {
        let orbit = |angle: f64| vec![0.06 * angle.cos(), 0.0, 0.0];
        // The kink is on the line of the first place and on the orbit.
        let kink = [0.0065, 4.54e-3, 0.0];
        for (jump, x, path, kept) in [
            (kink, 0.0208, true, true),
            (kink, -0.0208, true, true),
            (kink, 0.0208, false, false),
            ([0.0065, 0.0, 0.01], 0.0208, true, false),
            // The central differences with the step and with twice of it do not agree.
            ([0.0065, 20.0, 0.0], 0.0208, true, false),
            // A shorter step helps without a kink on the orbit.
            ([0.0; 3], 0.0208, true, false),
        ] {
            quartic::JUMP.set(jump);
            quartic::WIDER.set(0.0197 / quartic::NARROW[1]);
            let mut engine = quartic::narrow_barrier();
            engine.own_step = true;
            engine.largest_curvature = 74.0;
            let row = [(vec![x, 0.0, 0.0], vec![1.0, 0.0, 0.0])];
            let path = path.then_some(&orbit as &dyn Fn(f64) -> Vec<f64>);
            let found = engine.step_pairs(&row, HvpMethod::FourCall, FOUR_CALL_STEP_BOHR, path);
            quartic::JUMP.set([0.0; 3]);
            quartic::WIDER.set(1.0);
            assert_eq!(found.is_ok(), kept, "{jump:?} {x}");
            if let Ok(found) = found {
                let (run, half) = &found[0];
                assert!((run[0] - half[0]).abs() > 1.0e-3, "{found:?}");
                assert!(!engine.jumped && engine.factor == 1.0);
            }
        }
    }

    /// The row starts again with a shorter step, and its points split where the curvature
    /// across the orbit has a corner.
    #[test]
    fn a_row_with_a_shorter_step_splits_its_points_at_a_corner() {
        quartic::JUMP.set([0.02, 1.0e-3, 0.0]);
        quartic::WIDER.set(1.6);
        quartic::STIFFER.set(100.0);
        let mut config = barrier_config(&[562.5], Strictness::Production);
        let mut row = |route| {
            config.determinant = route;
            narrow_rows(&config, true, 0).0.pop().expect("a row")
        };
        let direct = row(crate::DeterminantRoute::Direct);
        let found = row(crate::DeterminantRoute::Interpolated);
        quartic::JUMP.set([0.0; 3]);
        quartic::WIDER.set(1.0);
        quartic::STIFFER.set(0.0);
        let step = found.evaluations.hvp_step_bohr.expect("a shorter step");
        assert!(step <= 0.25 * FOUR_CALL_STEP_BOHR, "{step:e}");
        // 65 points show the corner, and the two sides take at least 17 each.
        let nodes = found.evaluations.interpolation_nodes.expect("points");
        assert!(nodes > 65 && found.evaluations.determinant_fallback.is_none());
        let [exact, value] = [&direct, &found].map(|row| row.ln_kappa.expect("a rate"));
        let bar = found.stopping_bar.total.expect("a bar");
        assert!((value - exact).abs() <= bar, "{value} {exact} {bar:e}");
        assert!(bar < 2.0e-4, "{bar:e}");
    }

    /// Hessians with the new step would stand in one table with those of the old one.
    #[test]
    fn no_more_points_are_measured_after_the_step_became_shorter() {
        quartic::JUMP.set([0.0187, 1.7e-4, 0.0]);
        quartic::WIDER.set(0.0134 / quartic::NARROW[1]);
        let mut surface = quartic::narrow_barrier();
        surface.own_step = true;
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let (mut gate, handle) = surface_gate(surface, source);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let (engine, at) = (Arc::clone(&handle), Arc::clone(&calls));
        gate.set_mixed_step(move || {
            let mut engine = lock_engine(&engine)?;
            let shorter = engine.shorten_a_mixed_step()?;
            if shorter {
                at.lock().expect("calls").push(engine.calls);
            }
            Ok(shorter)
        });
        let system = ColdSystem {
            masses: &[200.0 * AMU; 3],
            x_ts: &[0.0; 3],
            e_ts: quartic::NARROW[0] * EV_TO_HARTREE,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 597.1);
        let refused =
            crate::cold_ln_kappa_interpolated(&mut gate, &system, beta, ColdOptions::default());
        quartic::JUMP.set([0.0; 3]);
        quartic::WIDER.set(1.0);
        let error = refused.expect_err("a table with two steps");
        assert!(error.stays_on_a_tighter_orbit(), "{error}");
        let made = lock_engine(&handle).expect("engine").calls;
        assert_eq!(*calls.lock().expect("calls"), [made]);
    }

    /// The orbit is inside the barrier of the last case for so short a time that
    /// 20 samples find a fifth of the error of the step.
    #[test]
    fn enough_samples_tell_the_step_error_of_an_interpolated_row() {
        let products = |wider: f64, kelvin: f64| {
            quartic::WIDER.set(wider);
            let mut config = barrier_config(&[kelvin], Strictness::Production);
            config.determinant = crate::DeterminantRoute::Interpolated;
            let row = narrow_rows(&config, true, 0).0.pop().expect("a row");
            quartic::WIDER.set(1.0);
            assert!(row.evaluations.hvp_step_bohr.is_some());
            row.stopping_bar
                .products
                .expect("the error of the products")
        };
        // What 512 samples find.
        for (wider, kelvin, settled) in [(1.4, 900.0 / 1.4, 3.25e-5), (1.4, 500.0 / 1.4, 1.467e-4)]
        {
            let found = products(wider, kelvin);
            assert!(
                (found / settled - 1.0).abs() < 0.3,
                "{wider} {kelvin} {found:e}"
            );
        }
    }

    #[test]
    fn a_certified_row_starts_again_with_a_shorter_step() {
        quartic::WIDER.set(1.9);
        let certified = barrier_config(&[700.0], Strictness::Certified);
        // A failure that is found where a certified row is refused for noise. Three
        // questions come before the rows.
        let row = narrow_rows(&certified, false, 4).0.pop().expect("a row");
        let reason = row.plain_refusal.expect("a refusal").reason;
        assert!(reason.contains("the engine stopped"), "{reason}");
        // The monitor gives a failure once, and the engine answers the orbits at the
        // crossover after it. They have the rate of the row.
        let rate = row.recommended.expect("the uniform rate");
        let known = known_narrow(1.0 / (KB_DEFAULT * 700.0));
        assert_eq!(rate.formula, Formula::Uniform);
        assert!((rate.ln_kappa - known).abs() <= rate.bar.expect("a bar"));
        let row = narrow_rows(&certified, true, 0).0.pop().expect("a row");
        assert_eq!(row.status, "ok");
        assert!(row.evaluations.hvp_step_bohr.is_some());
        quartic::WIDER.set(1.0);
    }

    /// The target does not limit what the step leaves in a rate that settled.
    #[test]
    fn a_settled_row_starts_again_where_the_step_misses_the_target() {
        let rows = |kelvin: &[f64], width: f64, kink: [f64; 3], own_step: bool| {
            quartic::JUMP.set(kink);
            quartic::WIDER.set(width / quartic::NARROW[1]);
            let mut config = barrier_config(kelvin, Strictness::Production);
            config.determinant = crate::DeterminantRoute::Interpolated;
            let rows = narrow_rows(&config, own_step, 0).0;
            quartic::JUMP.set([0.0; 3]);
            quartic::WIDER.set(1.0);
            rows
        };
        let bar = |row: &RateRecord| row.stopping_bar.total.expect("a bar");
        let forces = |row: &RateRecord| row.evaluations.forces;
        let kink = [0.0511, 1.18e-4, 0.0];
        let [found, warmer] = &rows(&[267.6, 303.0], 0.0197, kink, true)[..] else {
            panic!("two rows");
        };
        let step = found.evaluations.hvp_step_bohr;
        assert_eq!(step, Some(0.25 * FOUR_CALL_STEP_BOHR));
        let miss = (found.ln_kappa.expect("a rate") - 26.191_175_8).abs();
        assert!(miss <= bar(found) && bar(found) <= 1.0e-4, "{miss:e}");
        // A step that the run did not choose stays.
        let fixed = &rows(&[267.6], 0.0197, kink, false)[0];
        assert!(bar(fixed) > 1.0e-3 && forces(fixed) < forces(found));
        assert_eq!(fixed.evaluations.hvp_step_bohr, None);
        // The next row begins with the first step again.
        let alone = &rows(&[303.0], 0.0197, kink, true)[0];
        assert_eq!(warmer.ln_kappa, alone.ln_kappa);
        assert_eq!(
            warmer.evaluations.hvp_step_bohr,
            alone.evaluations.hvp_step_bohr
        );

        // Products of the shorter step do not settle here, and the first rate stays.
        let kink = [0.0208, 5.87e-3, 0.0];
        let first = &rows(&[452.7], 0.0173, kink, false)[0];
        let kept = &rows(&[452.7], 0.0173, kink, true)[0];
        assert_eq!((kept.ln_kappa, bar(kept)), (first.ln_kappa, bar(first)));
        assert_eq!(kept.evaluations.hvp_step_bohr, None);
        assert!(forces(kept) > forces(first));
        let reason = kept.stopping_bar.shorter_step.as_ref().expect("a reason");
        assert!(reason.starts_with("is refused: "), "{reason}");

        // The part of the orbit's unstable mode decides nothing between the two.
        let with = |numerical: f64, unstable: f64| {
            let mut row = first.clone();
            row.stopping_bar.total = Some(numerical + unstable);
            row.stopping_bar.unstable_mode = Some(unstable);
            row
        };
        let before = FirstRate {
            record: with(1.0e-3, 0.0),
            solved: None,
            orbit: None,
            orbit_file: None,
        };
        assert!(before.is_improved_by(&with(1.0e-4, 1.0e-2)));
        assert!(!before.is_improved_by(&with(2.0e-3, 0.0)));

        // The step became shorter within the first try, and that is no second one.
        let row = &rows(&[424.1], 0.0116, [0.0226, 2.41e-4, 0.0], true)[0];
        assert!(row.stopping_bar.products.expect("an error") > 1.0e-4);
        let step = row.evaluations.hvp_step_bohr;
        assert_eq!(step, Some(0.25 * FOUR_CALL_STEP_BOHR));
        assert_eq!(row.stopping_bar.shorter_step, None);
    }

    #[test]
    fn a_shorter_step_has_to_leave_less_of_the_error() {
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        // What the step leaves at its first length, and what noise does.
        for (bend, noise, own_step, step) in [
            (1e-3, 0.0, true, 0.25),
            (1e-3, 1e-5, true, 0.25),
            (0.0, 1e-3, true, 1.0),
            (1e-3, 0.0, false, 1.0),
        ] {
            let mut surface = quartic::narrow_barrier();
            surface.own_step = own_step;
            let (_, handle) = surface_gate(surface, source);
            let share = || lock_engine(&handle).expect("engine").factor;
            let measure = |_| Ok(bend * share().powi(4) + noise / share());
            improve_step(&handle, bend + noise, measure).expect("a measurement");
            assert_eq!(share(), step, "{bend} {noise}");
            first_step(&handle).expect("engine");
            assert_eq!(share(), 1.0);
        }
        let mut surface = quartic::narrow_barrier();
        surface.own_step = true;
        let (_, handle) = surface_gate(surface, source);
        let failed = improve_step(&handle, 1.0, |_| Err(SiError::runtime("no answer")));
        assert!(failed.is_err());
        assert_eq!(lock_engine(&handle).expect("engine").factor, 1.0);
    }

    #[test]
    fn a_certified_row_takes_its_step_from_its_own_orbit() {
        let row = |wider: f64, noise: f64| {
            quartic::WIDER.set(wider);
            quartic::NOISE.set(noise);
            let config = barrier_config(&[700.0 / wider], Strictness::Certified);
            narrow_rows(&config, true, 0).0.pop().expect("a row")
        };
        // The narrower barrier needs the shorter step.
        for (wider, step) in [(1.6, 1.0 / 16.0), (2.2, 1.0 / 8.0), (3.2, 1.0 / 4.0)] {
            let row = row(wider, 0.0);
            assert_eq!(row.status, "ok");
            let taken = row.evaluations.hvp_step_bohr;
            assert_eq!(taken, Some(step * FOUR_CALL_STEP_BOHR), "{wider}");
        }
        // No step certifies a row whose forces are noisy.
        let noisy = row(4.0, 1e-4);
        assert_eq!(noisy.status, "noise-limited");
        assert_eq!(noisy.evaluations.hvp_step_bohr, None);
        quartic::WIDER.set(1.0);
        quartic::NOISE.set(0.0);
    }

    /// The light atom of a wide barrier whose third mode is softer than the products of the
    /// row can show. The longer steps of a second look meet its walls and leave its sign open.
    #[test]
    fn a_row_with_a_mode_whose_sign_noise_hides_is_uncertain() {
        let row = |walls: f64, noise: f64| {
            let atomic = EV_TO_HARTREE.recip() * ANGSTROM_TO_BOHR.powi(2);
            quartic::WIDER.set(40.0);
            quartic::MASS.set(1.0);
            quartic::NOISE.set(noise);
            quartic::ALONG_Z.set([3.0e-5 * atomic, walls * atomic * ANGSTROM_TO_BOHR.powi(4)]);
            let config: WorkflowConfig = toml::from_str(
                "temperatures = [250.0]\n[system]\nname = \"light\"\n[pes]\nkind = \"rgpot\"\n\
                 engine = \"none\"\nconfig = \"none\"\n",
            )
            .expect("config");
            let mut row = narrow_rows(&config, true, 0).0.pop().expect("a row");
            quartic::WIDER.set(1.0);
            quartic::MASS.set(200.0);
            quartic::NOISE.set(0.0);
            quartic::ALONG_Z.set([40.0, 0.0]);
            soft_mode::mark(std::slice::from_mut(&mut row));
            row
        };
        // From one end to the other in eV/Angstrom, so 2e-7 hartree/bohr to each side.
        let noise = 2.0e-5;
        let hidden = row(5.0, noise);
        assert!(hidden.stopping_bar.force_noise.is_some());
        assert_eq!(hidden.status, UNCERTAIN, "{hidden:?}");
        let warning = hidden.warning.expect("a warning");
        assert!(
            warning.contains("hides whether a mode across the path"),
            "{warning}"
        );
        assert!(hidden.ln_kappa.is_some());
        for (walls, noise) in [(0.0, noise), (5.0, 0.0)] {
            let row = row(walls, noise);
            assert!(row.ln_kappa.is_some(), "{walls} {noise}: {row:?}");
            let warning = row.warning.unwrap_or_default();
            assert!(
                !warning.contains("hides whether a mode across the path"),
                "{walls} {noise}: {warning}"
            );
        }
    }

    /// Differences of forces smear a jump of the curvature over their step.
    #[test]
    fn a_certified_row_on_a_jump_of_the_curvature_is_the_production_row() {
        let wider = 8.0;
        let [height, width] = quartic::NARROW;
        let width = wider * width;
        quartic::WIDER.set(wider);
        quartic::MASS.set(1.0);
        let row = |kelvin: f64, strictness: Strictness| {
            let config = barrier_config(&[kelvin], strictness);
            narrow_rows(&config, true, 0).0.pop().expect("a row")
        };
        assert_eq!(row(2300.0, Strictness::Certified).status, "ok");
        for (kelvin, jump) in [(2300.0, 1.0e-4), (1700.0, 1.0e-3)] {
            quartic::CORNER.set([0.6 * width, jump * height / width.powi(2)]);
            let certified = row(kelvin, Strictness::Certified);
            let production = row(kelvin, Strictness::Production);
            quartic::CORNER.set([0.0; 2]);
            assert_eq!(production.status, "ok");
            assert_eq!(certified.status, "noise-limited", "{:?}", certified.refusal);
            assert_eq!(certified.evaluations.hvp_step_bohr, None);
            let bar = certified.stopping_bar;
            assert_eq!(bar.target_met, Some(false));
            let reason = bar.above_target.expect("a reason");
            assert!(reason.contains("smear a jump"), "{reason}");
            let apart = certified.ln_kappa.expect("a rate") - production.ln_kappa.expect("a rate");
            let plain = production.stopping_bar.total.expect("a bar");
            assert!(apart.abs() < 0.1 * plain, "{apart:e}");
            let total = bar.total.expect("a bar");
            assert!(total < 1.5 * plain, "{total:e} {plain:e}");
        }
        quartic::WIDER.set(1.0);
        quartic::MASS.set(200.0);
    }

    #[test]
    fn a_certified_bar_is_not_wide_from_the_step_of_the_products() {
        let mut stepped = 0;
        for wider in [1.6, 2.2, 3.2, 4.0, 5.0, 6.0] {
            quartic::WIDER.set(wider);
            let config = barrier_config(&[700.0 / wider], Strictness::Certified);
            let row = narrow_rows(&config, true, 0).0.pop().expect("a row");
            let bar = &row.stopping_bar;
            assert_eq!(row.status, "ok");
            assert!(bar.total.expect("a bar") < 0.1 * crate::hill::LN_KAPPA_CERTIFICATION_BAR);
            stepped += usize::from(row.evaluations.hvp_step_bohr.is_some());
        }
        assert!(stepped > 0);
        quartic::WIDER.set(1.0);
    }

    #[test]
    fn a_certified_run_takes_the_default_orbits_at_the_crossover() {
        let run = |strictness: &str| {
            let config: WorkflowConfig = toml::from_str(&format!(
                "temperatures = [440.0]\nstrictness = \"{strictness}\"\n\
                 [system]\nname = \"p\"\n[pes]\nkind = \"proton\"\n"
            ))
            .expect("config");
            let mut report = execute(&config, WorkflowCommand::Rate).expect("a report");
            let row = report.results.pop().expect("a row");
            let calls = report.crossover.expect("a crossover").evaluations;
            (row, calls.forces, calls.hvps)
        };
        let (certified, default) = (run("certified"), run("production"));
        assert_eq!((certified.1, certified.2), (default.1, default.2));
        // The row itself keeps its own tolerances.
        assert_eq!(certified.0.status, "ok");
        let bar = |row: &RateRecord| row.stopping_bar.total.expect("a bar");
        assert!(bar(&certified.0) < 1e-6, "{:e}", bar(&certified.0));
        assert!(bar(&default.0) > 1e-5, "{:e}", bar(&default.0));
        assert!(certified.0.evaluations.forces > default.0.evaluations.forces);
    }

    #[test]
    fn only_a_bar_that_the_products_make_wide_asks_for_a_shorter_step() {
        let wide = |total: Option<f64>, products: ProductError| {
            let bar = StoppingBar {
                total,
                ..StoppingBar::default()
            };
            bar.is_wide_from(&products, 1e-5)
        };
        let size = |size| ProductError::Estimate(Some(size));
        assert!(wide(Some(1e-7), size(2e-5)));
        assert!(wide(Some(4e-6), size(7e-6)));
        assert!(!wide(Some(1e-7), size(9e-6)));
        assert!(!wide(Some(3e-5), size(2e-5)));
        assert!(!wide(
            Some(1e-4),
            ProductError::Unknown("no answer".to_string())
        ));
    }

    #[test]
    fn the_step_is_halved_until_its_error_is_small() {
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        // Rows whose step leaves the error `bend` and whose noise adds `noise`, both at the
        // first step.
        let run = |own_step: bool, rows: &[(f64, f64, f64)]| {
            let mut surface = quartic::narrow_barrier();
            surface.own_step = own_step;
            let (_, handle) = surface_gate(surface, source);
            let share = || lock_engine(&handle).expect("engine").factor;
            let mut steps = Vec::new();
            for &(beta, bend, noise) in rows {
                let error = |_| Ok(bend * share().powi(4) + noise / share());
                seek_step(&handle, beta, None, false, error).expect("a search");
                steps.push(share());
            }
            steps
        };
        for (bend, step) in [(4e-7, 0.5), (1e-4, 0.25), (1e-3, 0.125), (1e-2, 0.0625)] {
            assert_eq!(run(true, &[(1.0, bend, 0.0)]), [step], "{bend}");
            assert_eq!(run(false, &[(1.0, bend, 0.0)]), [1.0], "{bend}");
        }
        // No step leaves a small error, or noise makes the most of it.
        for (bend, noise) in [(1.0, 0.0), (4e-5, 1e-6), (4e-5, 5e-8), (0.0, 1e-5)] {
            assert_eq!(run(true, &[(1.0, bend, noise)]), [1.0], "{bend} {noise}");
        }
        // A colder row can need a shorter step. A row that is refused again with the step that
        // was found for it ends the search.
        let rows = [(1.0, 4e-5, 0.0), (2.0, 1e-3, 0.0)];
        assert_eq!(run(true, &rows), [0.25, 0.125]);
        let rows = [(1.0, 4e-5, 0.0), (1.0, 1e-3, 0.0), (2.0, 1e-3, 0.0)];
        assert_eq!(run(true, &rows), [0.25; 3]);

        // A certified row that keeps a wide bar with that step does not end it.
        let (_, handle) = surface_gate(quartic::narrow_barrier(), source);
        lock_engine(&handle).expect("engine").own_step = true;
        for (beta, bend, step) in [(1.0, 4e-5, 0.25), (1.0, 1e-3, 0.25), (2.0, 1e-3, 0.125)] {
            let share = || lock_engine(&handle).expect("engine").factor;
            let error = |_| Ok(bend * share().powi(4));
            seek_step(&handle, beta, None, true, error).expect("a search");
            assert_eq!(share(), step);
        }
        // It takes the shortest step where its error is still not small, unless noise makes the
        // most of it.
        for (noise, step) in [(0.0, 0.0625), (1e-6, 1.0)] {
            let (_, handle) = surface_gate(quartic::narrow_barrier(), source);
            lock_engine(&handle).expect("engine").own_step = true;
            let share = || lock_engine(&handle).expect("engine").factor;
            let error = |_| Ok(0.08 * share().powi(4) + noise / share());
            seek_step(&handle, 1.0, None, true, error).expect("a search");
            assert_eq!(share(), step, "{noise}");
        }

        let (_, handle) = surface_gate(quartic::narrow_barrier(), source);
        for (kink, step) in [(true, 1.0), (false, 0.25)] {
            let mut engine = lock_engine(&handle).expect("engine");
            (engine.own_step, engine.kept_a_kink) = (true, kink);
            drop(engine);
            let share = || lock_engine(&handle).expect("engine").factor;
            let error = |_| Ok(4e-5 * share().powi(4));
            seek_step(&handle, 1.0, None, true, error).expect("a search");
            assert_eq!(share(), step, "{kink}");
        }

        // A later row that is refused with that step takes the one before, and then seeks its own.
        let (_, handle) = surface_gate(quartic::narrow_barrier(), source);
        lock_engine(&handle).expect("engine").own_step = true;
        for (beta, bend, certified, step) in [
            (1.0, 1e-2, true, 0.0625),
            (2.0, 4e-5, false, 1.0),
            (2.0, 4e-5, false, 0.25),
            (2.0, 4e-5, false, 0.25),
        ] {
            let share = || lock_engine(&handle).expect("engine").factor;
            let refused = lock_engine(&handle).expect("engine").changed_step();
            let error = |_| Ok(bend * share().powi(4));
            seek_step(&handle, beta, refused, certified, error).expect("a search");
            assert_eq!(share(), step);
        }

        let (_, handle) = surface_gate(quartic::narrow_barrier(), source);
        lock_engine(&handle).expect("engine").own_step = true;
        let failed = seek_step(&handle, 1.0, None, false, |_| {
            Err(SiError::runtime("no answer"))
        });
        assert!(failed.is_err());
        // The first steps are too long for the products of the comparison.
        let (_, long) = surface_gate(quartic::narrow_barrier(), source);
        lock_engine(&long).expect("engine").own_step = true;
        let error = |_| {
            let mut engine = lock_engine(&long)?;
            let share = engine.factor;
            if share > 0.3 {
                return Err(engine.shorten_step(share));
            }
            Ok(1e-5 * share.powi(4))
        };
        seek_step(&long, 1.0, None, false, error).expect("a search");
        assert_eq!(lock_engine(&long).expect("engine").factor, 0.125);
        // The row has not been tried with the shorter step that it has by now.
        for (refused, share) in [(None, 0.25), (Some(0.25 * FOUR_CALL_STEP_BOHR), 0.125)] {
            let (_, handle) = surface_gate(quartic::narrow_barrier(), source);
            lock_engine(&handle).expect("engine").own_step = true;
            lock_engine(&handle).expect("engine").change_step(0.25);
            seek_step(&handle, 1.0, refused, false, |_| Ok(1e-9)).expect("a search");
            assert_eq!(lock_engine(&handle).expect("engine").factor, share);
        }
        assert_eq!(lock_engine(&handle).expect("engine").factor, 1.0);
    }

    #[test]
    fn a_wrong_state_inside_a_batch_of_products_is_taken_again() {
        let pairs = rows_of_the_quartic(3);
        for (method, each) in [(HvpMethod::FourCall, 4), (HvpMethod::TwoCall, 2)] {
            let source = HvpSource::new(method, None).expect("source");
            let ask = |wrong: u64| {
                let mut engine = quartic::batched(true);
                engine.use_batches(quartic::ROOM);
                quartic::OTHER_STATE.set(wrong);
                assert!(engine.expect(source, &mut pairs.iter().cloned()), "{wrong}");
                let calls = engine.calls;
                let answers = pairs.iter().map(|(x, v)| engine.product(source, x, v));
                let products: Vec<_> = answers.collect::<Result<_, _>>().expect("products");
                assert_eq!(engine.calls, calls, "a product was asked for alone");
                (products.concat(), calls)
            };
            let (clean, calls) = ask(0);
            assert_eq!(calls, 3 * each);
            for wrong in 0..calls {
                let (again, more) = ask(1 << wrong);
                // Only the pair that met it.
                assert_eq!(more, calls + each, "{method:?} {wrong}");
                for (again, clean) in again.iter().zip(&clean) {
                    assert!((again - clean).abs() < 1e-7, "{method:?} {wrong}");
                }
            }
        }
    }

    #[test]
    fn a_product_with_half_the_step_is_not_one_that_is_known() {
        let row = (vec![0.7, -0.4, 1.1], vec![0.0, 0.0, 1.0]);
        let whole = HvpSource::new(HvpMethod::TwoCall, Some(1.0e-2)).expect("source");
        let (mut alone, _) = surface_gate(quartic::surface(false), whole);
        let product = alone.product(&row.0, &row.1).expect("product");
        let half = alone.independent_product(&row.0, &row.1).expect("half");
        let half = half.expect("a second way");
        assert_ne!(product, half);
        for announced in [false, true] {
            let (mut gate, handle) = surface_gate(quartic::batched(true), whole);
            if announced {
                let twice = [row.clone(), row.clone()];
                assert!(gate.expect_products(&mut twice.into_iter()));
            }
            for _ in 0..2 {
                let again = gate.independent_product(&row.0, &row.1).expect("half");
                assert_eq!(again.as_ref(), Some(&half), "{announced}");
                let again = gate.product(&row.0, &row.1).expect("product");
                assert_eq!(again, product, "{announced}");
            }
            let calls = lock_engine(&handle).expect("engine").calls;
            assert_eq!(calls, if announced { 6 } else { 4 });
        }
    }

    #[test]
    fn independent_products_come_from_one_call_and_do_not_change() {
        let pairs = rows_of_the_quartic(2);
        let source = HvpSource::new(HvpMethod::TwoCall, Some(1.0e-2)).expect("source");
        let ask = |surface: EngineSurface| {
            let (mut gate, handle) = surface_gate(surface, source);
            let expected = gate.expect_independent_products(&mut pairs.iter().cloned());
            let mut products = Vec::new();
            for (x, v) in &pairs {
                let product = gate.independent_product(x, v).expect("product");
                products.push(product.expect("a second way"));
            }
            let rounds = lock_engine(&handle).expect("engine").rounds;
            (expected, products, rounds)
        };
        let (expected, alone, rounds) = ask(quartic::surface(false));
        assert_eq!((expected, rounds), (false, 4));
        assert_eq!(ask(quartic::batched(true)), (true, alone, 1));

        let exact = HvpSource::new(HvpMethod::Exact, None).expect("source");
        let (mut gate, handle) = surface_gate(quartic::batched(true), exact);
        assert!(!gate.expect_independent_products(&mut pairs.iter().cloned()));
        assert_eq!(lock_engine(&handle).expect("engine").rounds, 0);
    }

    #[test]
    fn a_stiff_direction_later_in_a_batch_does_not_hide_a_wrong_state() {
        let weak = (vec![0.7, -0.4, 1.1], vec![1.0, 0.0, 0.0]);
        let stiff = (vec![0.7, -0.4, 100.0], vec![0.0, 0.0, 1.0]);
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let ask = |wrong: u64| {
            let mut engine = quartic::batched(true);
            quartic::OTHER_STATE.set(wrong);
            let mut pairs = [weak.clone(), stiff.clone()].into_iter();
            assert!(engine.expect(source, &mut pairs));
            let product = engine.product(source, &weak.0, &weak.1).expect("product");
            (product, engine.calls)
        };
        let (clean, calls) = ask(0);
        assert_eq!(calls, 8);
        // The weak direction meets it in the batch and when it is taken again.
        let (again, calls) = ask(1 | 1 << 8);
        assert_eq!(calls, 16);
        for (again, clean) in again.iter().zip(&clean) {
            assert!((again - clean).abs() < 1e-7, "{again} {clean}");
        }
    }

    #[test]
    fn a_failed_batch_does_not_change_how_its_products_are_judged() {
        let weak = (vec![0.7, -0.4, 1.1], vec![1.0, 0.0, 0.0]);
        // Stiff enough to hide a wrong state at twice the step of the weak
        // direction, and not one at the step.
        let stiff = (vec![0.7, -0.4, 47.0], vec![0.0, 0.0, 1.0]);
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let ask = |wrong: u64| {
            let mut engine = quartic::batched(true);
            quartic::OTHER_STATE.set(wrong);
            let mut pairs = [weak.clone(), stiff.clone(), weak.clone()].into_iter();
            let expected = engine.expect(source, &mut pairs);
            let product = engine.product(source, &weak.0, &weak.1).expect("product");
            (expected, product, engine.calls)
        };
        let (expected, clean, calls) = ask(0);
        assert_eq!((expected, calls), (true, 12));
        // The last product fails with every step, and a search along it finds no
        // jump. Then the first one meets the wrong state when it is taken alone.
        let last = 1 << 8 | 1 << 12 | 1 << 16 | 1 << 20;
        let (expected, _, calls) = ask(last);
        let batch = calls - 4;
        assert!(!expected && (25..61).contains(&batch), "{batch}");
        let (expected, again, calls) = ask(last | 1 << (batch + 2));
        assert_eq!((expected, calls), (false, batch + 8));
        for (again, clean) in again.iter().zip(&clean) {
            assert!((again - clean).abs() < 1e-7, "{again} {clean}");
        }
    }

    #[test]
    fn a_wrong_state_inside_a_batch_of_the_path_is_taken_again() {
        let path: Vec<f64> = (0..5)
            .flat_map(|n| [0.7 + 0.1 * f64::from(n), -0.4, 1.1])
            .collect();
        let source = HvpSource::new(HvpMethod::FourCall, None).expect("source");
        let ask = |wrong: u64| {
            let (mut gate, handle) = surface_gate(quartic::batched(true), source);
            quartic::OTHER_STATE.set(wrong);
            let got = gate.evaluate(&path, 5, 3, 1);
            assert!(gate.take_failure().is_none(), "{wrong}");
            let first = gate.one(&path[..3]).expect("cached").0;
            assert_eq!(first, got.energy[0], "{wrong}");
            let rounds = lock_engine(&handle).expect("engine").rounds;
            (
                [got.energy, got.gradient.expect("gradient")].concat(),
                rounds,
            )
        };
        let (clean, rounds) = ask(0);
        assert_eq!(rounds, 1);
        for wrong in 0..5 {
            let (again, rounds) = ask(1 << wrong);
            assert!(rounds > 1, "{wrong}");
            for (again, clean) in again.iter().zip(&clean) {
                assert!((again - clean).abs() < 1e-8, "{wrong}: {again} {clean}");
            }
        }
    }

    #[test]
    fn a_known_force_is_not_asked_again() {
        let mut engine = quartic::surface(false);
        engine.known = Some(HashMap::new());
        let (x, v) = ([0.7, -0.4, 1.1], [0.0, 0.0, 1.0]);
        let mut calls = |method, step| {
            engine
                .difference_product(&x, &v, method, step)
                .expect("product");
            engine.calls
        };
        assert_eq!(calls(HvpMethod::FourCall, 1.0e-2), 4);
        assert_eq!(calls(HvpMethod::TwoCall, 2.0e-2), 4);
        assert_eq!(calls(HvpMethod::TwoCall, 5.0e-3), 6);
    }

    #[test]
    fn a_batch_asks_only_for_forces_that_are_not_known() {
        let rows = rows_of_the_quartic(4);
        let points: Vec<_> = rows.iter().map(|row| row.0.clone()).collect();
        let mut engine = quartic::batched(true);
        engine.use_batches(4);
        engine.known = Some(HashMap::new());
        let first = engine.one(&points[1]).expect("force");
        let twice = [points.clone(), points.clone()].concat();
        let answers = engine.many(&twice).expect("forces");
        assert_eq!((engine.calls, engine.rounds), (4, 2));
        assert_eq!(answers[1], first);
        assert_eq!(answers[..4], answers[4..]);
        let mut single = quartic::surface(false);
        for (point, answer) in points.iter().zip(&answers) {
            assert_eq!(answer, &single.one(point).expect("force"));
        }
    }

    #[test]
    fn half_a_step_shows_the_error_of_a_product() {
        let x = [0.7, -0.4, 1.1];
        let v = [0.0, 0.0, 2.0];
        let exact = quartic::product(x.map(|value| value / ANGSTROM_TO_BOHR), v)[2] * EV_TO_HARTREE
            / ANGSTROM_TO_BOHR.powi(2);
        let mut engine = quartic::surface(false);
        let pair = |engine: &mut EngineSurface, method| {
            let row = [(x.to_vec(), v.to_vec())];
            engine
                .step_pairs(&row, method, 1.0e-2, None)
                .expect("pair")
                .remove(0)
        };
        let (run, half) = pair(&mut engine, HvpMethod::TwoCall);
        assert_eq!(engine.calls, 4);
        let miss = run[2] - exact;
        assert!(miss > 1e-6, "{miss}");
        assert!((run[2] - half[2] - 0.75 * miss).abs() < 1e-12);

        let (run, half) = pair(&mut engine, HvpMethod::FourCall);
        assert_eq!(engine.calls, 10);
        assert!((run[2] - exact).abs() < 1e-12 && (half[2] - exact).abs() < 1e-12);

        let (run, half) = engine
            .step_pairs(
                &[(x.to_vec(), v.to_vec())],
                HvpMethod::SixCall,
                1.0e-2,
                None,
            )
            .expect("pair")
            .remove(0);
        assert_eq!(engine.calls, 20);
        assert!((run[2] - exact).abs() < 1e-12 && (half[2] - exact).abs() < 1e-12);
    }

    #[test]
    fn noisy_forces_get_six_calls_and_a_longer_step() {
        let choose = |method, step, exact, noise| {
            let source = HvpSource::choose(method, step, exact, noise).expect("source");
            (source.method, source.step_bohr.unwrap_or(0.0))
        };
        assert_eq!(choose(None, None, true, 1e-6), (HvpMethod::Exact, 0.0));
        let (method, step) = choose(None, None, false, 1e-6);
        assert_eq!(method, HvpMethod::SixCall);
        assert!((0.07..0.08).contains(&step), "{step}");
        // The noise in a product falls with the step, and its error rises.
        let sum = |step: f64| SIX_CALL_NOISE * 1e-6 / step + SIX_CALL_MISS * step.powi(6);
        assert!(sum(step) < sum(0.99 * step) && sum(step) < sum(1.01 * step));
        assert_eq!(choose(None, Some(0.05), false, 1e-6), (method, 0.05));
        let four = HvpMethod::FourCall;
        assert!(choose(Some(four), None, false, 1e-6).1 > FOUR_CALL_STEP_BOHR);
        assert_eq!(choose(None, None, false, 0.0), (four, FOUR_CALL_STEP_BOHR));
        // Quiet forces never get a shorter step than exact ones.
        assert_eq!(choose(None, None, false, 1e-20).1, FOUR_CALL_STEP_BOHR);
    }

    #[test]
    fn the_noise_of_a_product_adds_that_of_its_forces() {
        // Weights of the forces, by the reciprocal of the step.
        let sizes = |weights: &[f64]| 2.0 * weights.iter().map(|w| w * w).sum::<f64>();
        for (method, weights) in [
            (HvpMethod::TwoCall, vec![1.0 / 2.0]),
            (HvpMethod::FourCall, vec![8.0 / 12.0, 1.0 / 12.0]),
            (
                HvpMethod::SixCall,
                vec![45.0 / 60.0, 9.0 / 60.0, 1.0 / 60.0],
            ),
        ] {
            let source = HvpSource::new(method, Some(0.5)).expect("source");
            let expected = sizes(&weights).sqrt() / 0.5;
            assert!((source.noise_of_a_product() / expected - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn a_series_goes_on_by_its_last_factor() {
        assert!((next_in_series(1.0, 0.1) - 0.01).abs() < 1e-16);
        assert_eq!(next_in_series(0.0, 0.1), 0.1);
        assert_eq!(next_in_series(0.05, 0.1), 0.1);
        assert_eq!(next_in_series(0.0, 0.0), 0.0);
    }

    #[test]
    fn the_product_keys_and_the_engine_choose_the_products() {
        let read = |keys: &str, exact: bool| {
            let pes = toml::from_str::<PesConfig>(&format!(
                "kind = \"rgpot\"\nengine = \"e.so\"\nconfig = \"c.bin\"\n{keys}"
            ))
            .map_err(|error| error.to_string())?;
            let PesConfig::Rgpot {
                hvp, hvp_step_bohr, ..
            } = pes
            else {
                panic!("not rgpot");
            };
            let engine = quartic::surface(exact);
            HvpSource::choose(hvp, hvp_step_bohr, engine.has_exact_products(), 0.0)
                .map_err(|error| error.to_string())
        };
        let source = |method, step_bohr| Ok(HvpSource { method, step_bohr });
        let four_call = source(HvpMethod::FourCall, Some(5.0e-3));
        assert_eq!(read("", true), source(HvpMethod::Exact, None));
        assert_eq!(read("", false), four_call);
        assert_eq!(
            read("hvp = \"exact\"", true),
            source(HvpMethod::Exact, None)
        );
        let refusal = read("hvp = \"exact\"", false).expect_err("refusal");
        assert!(refusal.contains("exact Hessian-vector"), "{refusal}");
        for exact in [true, false] {
            assert_eq!(read("hvp = \"four-call\"", exact), four_call);
            assert_eq!(
                read("hvp_step_bohr = 0.01", exact),
                source(HvpMethod::FourCall, Some(0.01))
            );
            assert_eq!(
                read("hvp = \"two-call\"", exact),
                source(HvpMethod::TwoCall, Some(3.0e-4))
            );
            assert_eq!(
                read("hvp = \"two-call\"\nhvp_step_bohr = 0.01", exact),
                source(HvpMethod::TwoCall, Some(0.01))
            );
            for keys in [
                "hvp = \"exact\"\nhvp_step_bohr = 0.01",
                "hvp_step_bohr = 0.0",
                "hvp_step_bohr = -0.01",
                "hvp_step_bohr = inf",
                "hvp_step_bohr = nan",
                "hvp = \"three-call\"",
            ] {
                assert!(read(keys, exact).is_err(), "{keys}");
            }
        }

        let gpridge: PesConfig = toml::from_str(
            "kind = \"gpridge\"\ncapi = \"g.so\"\nsaddle_hessian = \"h.bin\"\n[oracle]\n\
             kind = \"rgpot\"\nengine = \"e.so\"\nconfig = \"c.bin\"\nhvp = \"two-call\"",
        )
        .expect("gpridge");
        assert!(matches!(
            gpridge,
            PesConfig::Gpridge { oracle, .. }
                if matches!(*oracle, OracleConfig::Rgpot { hvp: Some(HvpMethod::TwoCall), .. })
        ));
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
    fn a_differenced_product_is_counted_once_without_a_plain_rate() {
        let mut row = gaussian_row(8.0);
        row.evaluations = Evaluations::default();
        row.bend_estimate = Some(BendEstimate {
            evaluations: UniformCalls {
                forces: 300,
                hvps: 100,
                hessians: None,
            },
            ..BendEstimate::default()
        });
        for (force_calls, exact_hvps, equivalents) in [
            (None, None, 500),
            (Some(300), Some(0), 300),
            (Some(300), Some(100), 500),
        ] {
            let surface = SurfaceSnapshot {
                force_calls,
                exact_hvps,
                ..SurfaceSnapshot::default()
            };
            let total = TotalEvaluations::of_row(&row, 18, &surface).expect("a rate");
            assert_eq!(total.gradient_equivalents, Some(equivalents));
        }
    }

    #[test]
    fn a_refused_row_takes_no_surface_delta() {
        let before = SurfaceSnapshot {
            changed_step: None,
            other_steps: 0,
            force_calls: Some(10),
            engine_calls: Some(2),
            exact_hvps: Some(3),
            hessians: Some(1),
            failure: None,
            gp: Some(gp_stats([1, 2, 3, 4, 5, 6, 7])),
        };
        let after = SurfaceSnapshot {
            changed_step: None,
            other_steps: 0,
            force_calls: Some(18),
            engine_calls: Some(3),
            exact_hvps: Some(7),
            hessians: Some(3),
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
                hvp_step_bohr: None,
                forces: 4,
                engine_calls: None,
                hvps: 2,
                ..Evaluations::default()
            },
            components: RateComponents::default(),
            orbit: OrbitSummary::default(),
            bend: None,
            bend_estimate: None,
            soft_direction: None,
            straightening: None,
            bend_average: None,
            total_evaluations: None,
            internal_rotation: None,
            anharmonic: None,
            resonance: None,
            path_coupling: None,
            heavy_ends: None,
            refusal: None,
            recommended: None,
            unsettled: None,
            bend_left_out: None,
            warning: None,
            hidden_mode: None,
            uniform: None,
            plain_refusal: None,
            wall_seconds: 0.0,
            rate_constant: None,
            reactant_level: None,
            further_hill: None,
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
                uniform = false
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
        let noise = SiError::ForceNoise {
            noise: 3.1e-4,
            allowed: 2.4e-7,
            target: 0.13,
        };
        let noisy = refused(200.0, noise, Instant::now())
            .refusal
            .expect("refusal");
        assert_eq!(noisy.kind, "force-noise");
        for part in [
            "about 3e-4 hartree/bohr",
            "2000 times smaller",
            "below 1e-1",
        ] {
            assert!(noisy.reason.contains(part), "{}", noisy.reason);
        }
        let truncated = refused(200.0, SiError::cosine_limit(6144), Instant::now());
        let truncated = truncated.refusal.expect("typed refusal");
        assert_eq!(truncated.kind, "insufficient-resolution");
        assert_eq!(
            truncated.reason,
            "cosine_limit:count=6144: the orbit does not reach the tolerance with the largest basis that can be checked; the limit is 4096 cosines"
        );

        let before = SurfaceSnapshot {
            changed_step: None,
            other_steps: 0,
            force_calls: Some(10),
            engine_calls: Some(2),
            exact_hvps: Some(3),
            hessians: Some(1),
            failure: None,
            gp: Some(gp_stats([1, 2, 3, 4, 5, 6, 7])),
        };
        let after = SurfaceSnapshot {
            changed_step: None,
            other_steps: 0,
            force_calls: Some(18),
            engine_calls: Some(3),
            exact_hvps: Some(7),
            hessians: Some(3),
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
            "system,command,strictness,kb_convention,temperature_k,status,ln_kappa,bar_total,bar_continuum_estimate,bar_determinant,bar_orbit,bar_roundoff,bar_symmetry,forces,solver_force_requests,hvps,saddle_hvps,orbit_hvps,determinant_hvps,action,log_determinant,phase,rotation,stable_modes,cosines,gp_true_energy_calls,gp_true_gradient_calls,gp_true_hessian_calls,gp_hessians,gp_predictions,gp_fits,gp_observations,refusal_kind,refusal_reason,git_sha,blas,formula,bend_integrated_ln_kappa,bend_integrated_bar,bend_bar_gaussian,bend_bar_beads,bend_bar_radial,bend_bar_angular,bend_bar_cut,bend_bar_coordinate,gaussian_orbit,gaussian_ln_kappa,gaussian_bar,gaussian_morse_index,straight_orbit_morse_index,soft_eigenvalue,bend_refusal,exact_hvps,internal_rotation_ln_kappa,internal_rotation_bar,internal_rotation_bar_gaussian,internal_rotation_bar_beads,internal_rotation_bar_angle,internal_rotation_bar_coordinate,internal_rotation_bar_winding,internal_rotation_gaussian_orbit,internal_rotation_gaussian_ln_kappa,internal_rotation_gaussian_bar,internal_rotation_saddle_orbit_morse_index,internal_rotation_symmetry_number,internal_rotation_action_range,internal_rotation_exchange,internal_rotation_refusal,bar_products,hessians,target,target_met,bar_force_jump,recommended,recommended_ln_kappa,recommended_bar,recommended_reason,uniform_ln_kappa,uniform_bar,uniform_bar_next_order,uniform_bar_continuation,uniform_bar_orbits,uniform_bar_numerical,uniform_bar_zero_point_push,uniform_zero_point_push,uniform_refusal,temperature_ratio,plain_refusal_kind,plain_refusal_reason,bend_estimate_shift,bend_estimate_refusal,total_forces,total_hvps,total_hessians,total_gradient_equivalents,warning,reactant_level_hartree,reactant_level_bar_hartree,reactant_level_mean_energy_hartree,reactant_level_spread_hartree,reactant_level_shift,reactant_level_bar_threshold,reactant_level_bar_orbits,reactant_level_bar_level,reactant_level_bar_first_order,reactant_level_refusal,charge,charge_note,bar_energies,force_noise,force_noise_allowed,uniform_bar_soft_modes,reactant_level_bar_stiff_modes,soft_direction_ratio,soft_direction_shift,soft_direction_bar,soft_direction_refusal,bar_soft_direction,further_hill_recommended,further_hill_loss,further_hill_bar,further_hill_into_well_ln_kappa,further_hill_ln_kappa,further_hill_note,bar_force_error,bend_bar_energies,internal_rotation_bar_energies,bar_unstable_mode"
        );
        assert_eq!(
            lines.next().expect("ok row"),
            "toy,rate,production,codata2018,150,ok,1.25000000000000000e0,5.00000000000000000e-1,7.50000000000000000e-1,2.50000000000000000e-1,-1.50000000000000000e0,0.00000000000000000e0,1.25000000000000000e0,8,4,2,1,1,0,-1.50000000000000000e0,5.00000000000000000e-1,2.50000000000000000e-1,1.25000000000000000e0,5.00000000000000000e-1,12,3,4,5,5,6,7,8,,,0,test,gaussian,1.25000000000000000e0,,,,,,,,,,,,,,,2,,,,,,,,,,,,,,,,0.00000000000000000e0,5,0.0001,false,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,5.00000000000000000e-1,2.50000000000000000e-1,,,,,,,,,,,,,,,,,",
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

    #[test]
    fn the_text_explains_its_errors_beside_any_rate_also_with_a_warning() {
        let explained = |rows: Vec<RateRecord>| {
            let mut report = report_of(rows[0].clone());
            report.results = rows;
            let text = render(&report, OutputFormat::Text).expect("text");
            text.contains("the estimated error of the formula")
        };
        let mut warned = measurement_row("ok", None);
        warned.warning = Some("a soft bend would not show".to_string());
        let lost = measurement_row("refused", None);
        assert!(explained(vec![measurement_row("ok", None)]));
        assert!(explained(vec![warned.clone()]));
        assert!(explained(vec![warned.clone(), warned.clone()]));
        assert!(explained(vec![warned, lost.clone()]));
        assert!(!explained(vec![lost]));
    }

    #[test]
    fn a_plain_rate_is_recommended_when_the_crossover_is_not_found() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [150.0]
                [system]
                name = "eckart"
                [pes]
                kind = "eckart"
                opacity = 12.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let mut barrier = crate::Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let masses = [barrier.mass];
        // Far out on the flank the curvature is positive: no unstable mode.
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[3.0 * barrier.width],
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        let mut report = report_of(measurement_row("ok", None));
        report.results.push(measurement_row("refused", None));
        report.results[1].ln_kappa = None;
        crossover::add_uniform(
            &config,
            &mut barrier,
            &system,
            &saddle::Left::default(),
            || eckart_options(&config),
            vec![],
            &[],
            &mut None,
            &mut report,
            &mut |_| SurfaceSnapshot::default(),
        );
        let refusal = report
            .crossover
            .as_ref()
            .and_then(|crossover| crossover.refusal.clone())
            .expect("no crossover");
        let best = report.results[0].recommended.as_ref().expect("plain rate");
        assert_eq!(best.formula, Formula::Plain);
        assert_eq!(best.ln_kappa, 1.25);
        assert!(best.bar.is_none());
        assert!(best.reason.contains(&refusal), "{}", best.reason);
        assert!(report.results[1].recommended.is_none());
        assert_eq!(report.results[1].status, "refused");
    }

    /// Only the bars know of the error of the products. A formula chosen by it would
    /// change where the measurement of that error fails.
    #[test]
    fn the_error_of_the_products_chooses_no_formula() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [330.0, 285.0, 240.0, 200.0, 150.0, 100.0]
                [system]
                name = "eckart"
                [pes]
                kind = "eckart"
                opacity = 12.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let barrier = crate::Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let system = ColdSystem {
            masses: &[barrier.mass],
            x_ts: &[0.0],
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        let plain = execute(&config, WorkflowCommand::Rate).unwrap();
        let recommended = |products: Option<f64>| {
            let mut report = plain.clone();
            for row in &mut report.results {
                (row.uniform, row.recommended) = (None, None);
                row.stopping_bar.products = products;
                row.stopping_bar.products_failure =
                    products.is_none().then(|| "no answer".to_string());
            }
            crossover::add_uniform(
                &config,
                &mut barrier.clone(),
                &system,
                &saddle::Left::default(),
                || eckart_options(&config),
                vec![],
                &[],
                &mut None,
                &mut report,
                &mut |_| SurfaceSnapshot::default(),
            );
            let rows = report.results.iter_mut();
            let best = rows.map(|row| {
                crossover::settle(&config, row);
                row.recommended.take().expect("a rate")
            });
            best.collect::<Vec<_>>()
        };
        let known = recommended(Some(0.0));
        assert!(known.iter().any(|best| best.formula == Formula::Plain));
        assert!(known.iter().any(|best| best.formula == Formula::Uniform));
        for (products, bar) in [(Some(0.5), Some(0.5)), (None, None)] {
            for (best, known) in recommended(products).iter().zip(&known) {
                assert_eq!(best.formula, known.formula);
                assert_eq!(best.ln_kappa.to_bits(), known.ln_kappa.to_bits());
                let more = best.bar.map(|bar| bar - known.bar.expect("bar"));
                assert_eq!(more.is_some(), bar.is_some());
                assert!((more.unwrap_or(0.0) - bar.unwrap_or(0.0)).abs() < 1.0e-12);
            }
        }
    }

    /// The uniform rate of the first of `temperatures` on an Eckart barrier with its
    /// crossover at 300 K, whose plain orbit `spoil` can change. The search for the
    /// shared orbit `n`, counted from one, fails where `fails(n)`.
    fn uniform_with_shared_orbits(
        temperatures: &[f64],
        spoil: impl Fn(&mut ColdRate),
        fails: impl Fn(usize) -> bool,
    ) -> UniformSummary {
        let config: WorkflowConfig = toml::from_str(&format!(
            "schema_version = 1\ntemperatures = {temperatures:?}\nuniform = false\n\
             [system]\nname = \"eckart\"\n\
             [pes]\nkind = \"eckart\"\nopacity = 12.0\ncrossover_temperature = 300.0\n"
        ))
        .expect("config");
        let mut barrier = crate::Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let masses = [barrier.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0],
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        let mut report = execute(&config, WorkflowCommand::Rate).expect("report");
        let config = WorkflowConfig {
            uniform: Some(true),
            ..config
        };
        let beta = 1.0 / (KB_DEFAULT * temperatures[0]);
        let mut orbit =
            crate::cold_ln_kappa_with_options(&mut barrier, &system, beta, eckart_options(&config))
                .expect("orbit");
        spoil(&mut orbit);
        let asked = std::cell::Cell::new(0);
        let options = || {
            asked.set(asked.get() + 1);
            ColdOptions {
                ln_kappa_target: if fails(asked.get()) {
                    1.0e-300
                } else {
                    target(&config)
                },
                ..eckart_options(&config)
            }
        };
        crossover::add_uniform(
            &config,
            &mut barrier,
            &system,
            &saddle::Left::default(),
            options,
            vec![Some(orbit)],
            &[],
            &mut None,
            &mut report,
            &mut |_| SurfaceSnapshot::default(),
        );
        report.results.swap_remove(0).uniform.expect("uniform")
    }

    /// A row whose own orbit gives no uniform rate takes it from the shared orbits,
    /// also when no other row has asked for them.
    #[test]
    fn a_row_alone_has_the_uniform_rate_that_it_has_in_a_list() {
        let rate = |temperatures: &[f64]| {
            // The orbit lies above the barrier now, and is refused. The four usual
            // orbits are found, and no closer one.
            let above = |orbit: &mut ColdRate| orbit.b_int = orbit.action - 1.0;
            let found = uniform_with_shared_orbits(temperatures, above, |asked| asked > 4);
            (found.ln_kappa, found.bar.total)
        };
        assert_eq!(rate(&[240.0]), rate(&[240.0, 330.0]));
    }

    /// Where the usual orbits give no rate, a row next to the crossover takes it from
    /// the closer ones and not from its own orbit, which would start with a step.
    #[test]
    fn closer_orbits_go_before_the_own_one_next_to_the_crossover() {
        for (ratio, shared) in [(1.10, true), (1.20, true), (1.25, false)] {
            let found = uniform_with_shared_orbits(&[300.0 / ratio], |_| {}, |asked| asked <= 4);
            assert_eq!(found.own.is_none(), shared, "{ratio}: {found:?}");
        }
    }

    /// A rate from the orbits near the crossover leaves out what a jump of the force
    /// does, as the plain one does. A row without a plain rate, above the crossover
    /// or below it, has that in its bar, and where the part is unknown it stays
    /// refused.
    #[test]
    fn a_rate_without_an_orbit_of_its_own_has_the_jump_of_the_force() {
        use crate::force_jump::tests::{BentBarrier, MASSES};
        const KELVIN: [f64; 3] = [28.0, 40.0, 60.0];
        /// Coupled channels.
        const EXACT: [f64; 3] = [51.747, 12.233, 1.828];
        let config: WorkflowConfig = toml::from_str(
            "temperatures = [28.0]\n[system]\nname = \"crease\"\n[pes]\nkind = \"proton\"\n",
        )
        .expect("config");
        // The monitor is read before and after each step: the crossover, its
        // orbits, and then the first search for a jump.
        let rows = |jump: f64, answers: usize, curvature: ColdCurvature| {
            let mut pes = BentBarrier::new(jump, [0.7, 0.16], [0.0, 1.0]);
            let saddle = pes.saddle();
            let system = ColdSystem {
                masses: &MASSES,
                x_ts: &saddle,
                e_ts: pes.evaluate(&saddle, 1, 3, 0).energy[0],
                molecule: false,
                periodic: false,
            };
            let mut report = report_of(measurement_row("ok", None));
            report.results = (KELVIN.iter())
                .map(|kelvin| refused(*kelvin, SiError::runtime("too noisy"), Instant::now()))
                .collect();
            let mut read = 0;
            crossover::add_uniform(
                &config,
                &mut pes,
                &system,
                &saddle::Left::default(),
                || ColdOptions {
                    curvature,
                    ..ColdOptions::default()
                },
                vec![],
                &[],
                &mut None,
                &mut report,
                &mut |_| {
                    read += 1;
                    SurfaceSnapshot {
                        failure: (read > answers).then(|| "no answer".to_string()),
                        ..SurfaceSnapshot::default()
                    }
                },
            );
            report.results
        };
        // The interpolated Hessians let each orbit start from the one before it.
        for (curvature, limit) in [
            (ColdCurvature::Surface, 0.01),
            (ColdCurvature::Interpolated, 0.1),
        ] {
            let found = rows(-1.2e-3, usize::MAX, curvature);
            for (row, exact) in found.iter().zip(EXACT) {
                let kelvin = row.temperature_k;
                let uniform = row.uniform.as_ref().expect("uniform");
                let jump = uniform.force_jump.expect("a jump");
                let left = uniform.bar.numerical.expect("a bar") - jump;
                assert!(
                    jump > 0.05 && left > 0.0 && left < limit,
                    "{kelvin} K: {jump} {left}"
                );
                let best = row.recommended.as_ref().expect("a rate");
                assert_eq!(best.bar, uniform.bar.total);
                let off = (best.ln_kappa - exact).abs();
                assert!(off < best.bar.expect("a bar"), "{kelvin} K: {off}");
            }
            for row in rows(0.0, usize::MAX, curvature) {
                assert_eq!(row.uniform.expect("uniform").force_jump, None);
                assert_eq!(row.status, "ok");
            }
        }
        for row in rows(-1.2e-3, 4, ColdCurvature::Surface) {
            assert_eq!(row.status, "refused");
            assert!(row.recommended.is_none());
            let reason = row.uniform.and_then(|uniform| uniform.refusal);
            assert!(reason.expect("a reason").contains("a jump of the force"));
        }
    }

    /// The bar of the solver has the error of the energies already.
    #[test]
    fn every_error_of_a_bent_or_turned_orbit_is_in_its_bars_once() {
        let products = ProductError::Estimate(Some(0.5));
        let jump = || Jump {
            part: Some(0.25),
            ..Jump::default()
        };

        let mut bend = bend_rate(GaussianOrbit::Bent);
        (bend.gaussian.bar, bend.bar.gaussian) = (1.0, 1.0);
        bend.gaussian.energy_bar = Some(0.125);
        jump().add_to_bend(&products, &mut bend);
        let mut row = index_refusal();
        apply_bend(&mut row, Ok(bend));
        let bend = row.bend.expect("bend");
        assert_eq!(bend.gaussian.bar, Some(1.75));
        let bar = bend.integrated.bar;
        assert_eq!(bar.gaussian, Some(1.75));
        let parts = [
            bar.beads,
            bar.radial,
            bar.angular,
            bar.cut,
            bar.coordinate,
            bar.energies,
        ];
        let sum = 1.75 + parts.into_iter().flatten().sum::<f64>();
        assert!((bar.total.expect("a bar") - sum).abs() < 1.0e-15, "{bar:?}");
        assert_eq!(row.stopping_bar.total, bar.total);

        let mut turn = rotation_rate(RotationOrbit::HalfPeriod);
        (turn.gaussian_bar, turn.bar.gaussian) = (1.0, 1.0);
        turn.turned.as_mut().expect("turned").energy_bar = Some(0.125);
        jump().add_to_turn(&products, &mut turn);
        let mut row = index_refusal();
        apply_rotation(&mut row, Ok(turn));
        let turn = row.internal_rotation.expect("rotation");
        assert_eq!(turn.gaussian.bar, Some(1.75));
        let bar = turn.integrated.bar;
        assert_eq!(bar.gaussian, Some(1.75));
        assert_eq!(bar.total, Some(1.75 + 0.5 + 1.0));
        assert_eq!(row.stopping_bar.total, bar.total);
    }

    /// The path turns round beside a crease, the energies do not quite fit the
    /// gradients there, and the products have an error as well. Each is in every bar
    /// once, at half the crossover temperature and close below it. The uniform route
    /// keeps no orbit, so its row solves another one.
    #[test]
    fn every_error_of_a_rate_is_in_each_of_its_bars_once() {
        const PRODUCTS: f64 = 0.125;
        let mut pes = crate::force_jump::tests::BentBarrier::new(-1.2e-3, [0.7, 0.16], [0.0, 1.0]);
        let saddle = pes.saddle();
        let energy = pes.evaluate(&saddle, 1, 3, 0).energy[0];
        let geometry = Geometry {
            symbols: vec!["Ne".to_string()],
            coordinates_bohr: saddle.to_vec(),
            masses_au: crate::force_jump::tests::MASSES.to_vec(),
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 3],
        };
        let mut numericals = Vec::new();
        for route in ["chirped", "uniform"] {
            let config: WorkflowConfig = toml::from_str(&format!(
                "route = \"{route}\"\nuniform = true\ntemperatures = [46.0, 26.0]\n\
                 [system]\nname = \"crease\"\n[pes]\nkind = \"proton\"\n"
            ))
            .expect("config");
            let mut report = report_of(measurement_row("ok", None));
            report.results.clear();
            run_generic_monitored(
                &config,
                WorkflowCommand::Rate,
                &geometry,
                energy,
                &mut pes,
                &mut report,
                |_| SurfaceSnapshot::default(),
                |_, _, _, _, _| Ok(ProductError::Estimate(Some(PRODUCTS))),
            );
            for row in &report.results {
                let kelvin = row.temperature_k;
                let bar = &row.stopping_bar;
                let total = bar.total.expect("a bar");
                let jump = bar.force_jump.expect("a jump");
                assert!(jump > 0.1 && bar.products == Some(PRODUCTS), "{bar:?}");
                let own = [
                    bar.continuum_estimate,
                    bar.determinant,
                    bar.orbit,
                    bar.roundoff,
                    bar.symmetry,
                    bar.unstable_mode,
                    bar.energies,
                ];
                let own: f64 = own.into_iter().flatten().sum();
                let sum = own + PRODUCTS + jump;
                assert!((total - sum).abs() < 1.0e-12, "{route} {kelvin} K: {bar:?}");

                let uniform = &row.uniform.as_ref().expect("uniform").bar;
                let numerical = uniform.numerical.expect("a bar");
                if route == "chirped" && kelvin < 30.0 {
                    assert!(bar.energies.expect("energies") > 1.0e-3, "{bar:?}");
                    assert!((numerical - total).abs() < 1.0e-12, "{numerical} {total}");
                }
                numericals.push(numerical);
                let left = numerical - PRODUCTS - jump;
                // The orbits near the crossover are found with few Hessians, and next
                // to a crease that leaves 0.06. It is less than either part.
                let limit = if kelvin > 40.0 { 0.1 } else { 0.01 };
                assert!(left > 0.0 && left < limit, "{route} {kelvin} K: {left:.3e}");
                let sum: f64 = [
                    uniform.next_order,
                    uniform.continuation,
                    uniform.orbits,
                    uniform.zero_point_push,
                    uniform.numerical,
                    uniform.soft_modes,
                ]
                .into_iter()
                .flatten()
                .sum();
                assert!((uniform.total.expect("a bar") - sum).abs() < 1.0e-12);

                let best = row.recommended.as_ref().expect("a rate");
                let uniform = row.uniform.as_ref().and_then(|uniform| uniform.ln_kappa);
                let gap = (best.ln_kappa - uniform.expect("a rate")).abs();
                let bar = best.bar.expect("a bar");
                let bent = (row.path_coupling.as_ref()).and_then(|coupling| coupling.bar);
                let sum = sum + gap + bent.unwrap_or(0.0);
                assert!((bar - sum).abs() < 1.0e-12, "{bar} {sum}");
            }
            assert_eq!(report.results.len(), 2);
        }
        // The orbit that is solved again has the errors of the one that was kept.
        assert!(
            (numericals[3] - numericals[1]).abs() < 1.0e-3,
            "{numericals:?}"
        );
    }

    /// The barrier is a third of the quantum of its top, so the bar is about 2.5
    /// at every temperature. In the cold there is more tunnelling than that.
    #[test]
    fn a_rate_with_a_bar_wider_than_its_tunnelling_is_uncertain() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [270.0, 100.0]
                [system]
                name = "eckart"
                [pes]
                kind = "eckart"
                opacity = 2.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let report = execute(&config, WorkflowCommand::Rate).unwrap();
        let [warm, cold] = &report.results[..] else {
            panic!("two rows");
        };
        let bar = |row: &RateRecord| crossover::best(row).and_then(|best| best.bar);
        assert_eq!((warm.status, cold.status), (UNCERTAIN, "ok"));
        assert!(bar(warm) > Some(2.0) && bar(cold) > Some(2.0));
        let warning = warm.warning.as_ref().expect("a warning");
        assert!(warning.contains("without tunnelling"), "{warning}");
        let text = render(&report, OutputFormat::Text).unwrap();
        assert_eq!(text.matches(" (uncertain)").count(), 1, "{text}");
    }

    #[test]
    fn a_row_is_read_by_its_recommended_formula() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [330.0, 150.0]
                [system]
                name = "eckart"
                [pes]
                kind = "eckart"
                opacity = 12.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let mut report = execute(&config, WorkflowCommand::Rate).unwrap();
        let hot = &report.results[0];
        let uniform = hot.uniform.as_ref().unwrap();
        let best = crossover::best(hot).expect("a rate above the crossover");
        assert_eq!(Some(best.ln_kappa), uniform.ln_kappa);
        assert_eq!(best.bar, uniform.bar.total);
        assert_eq!(best.numerical, uniform.bar.numerical);
        let cold = &report.results[1];
        let best = crossover::best(cold).expect("a plain rate");
        assert_eq!(Some(best.ln_kappa), cold.ln_kappa);
        assert_eq!(best.numerical, cold.stopping_bar.total);
        assert_eq!(best.bar, cold.recommended.as_ref().unwrap().bar);
        assert!(best.bar > best.numerical);
        let text = render(&report, OutputFormat::Text).unwrap();
        assert!(!text.contains("refused"), "{text}");
        assert!(
            text.contains("uniform") && text.contains("gaussian"),
            "{text}"
        );
        let bar = hot.recommended.as_ref().unwrap().bar.unwrap();
        assert!(text.contains(&format!(" ± {bar:.2}")), "{text}");
        assert!(text.contains("numerical error"), "{text}");

        // The uniform formula is Gaussian in every mode, so an integrated rate
        // is recommended under its own name.
        let row = &mut report.results[1];
        row.formula = Some(RateFormula::BendIntegrated);
        row.uniform = None;
        row.recommended = None;
        let barrier = crate::Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let system = ColdSystem {
            masses: &[barrier.mass],
            x_ts: &[0.0],
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        crossover::add_uniform(
            &config,
            &mut barrier.clone(),
            &system,
            &saddle::Left::default(),
            || eckart_options(&config),
            vec![],
            &[],
            &mut None,
            &mut report,
            &mut |_| SurfaceSnapshot::default(),
        );
        let row = &report.results[1];
        assert!(row.uniform.as_ref().unwrap().refusal.is_some());
        let best = row.recommended.as_ref().unwrap();
        assert_eq!((best.formula, best.bar), (Formula::BendIntegrated, None));
        assert_eq!(Some(best.ln_kappa), row.ln_kappa);
    }

    pub(super) fn measurement_row(status: &'static str, refusal: Option<Refusal>) -> RateRecord {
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
                continuum_estimate: Some(0.75),
                determinant: Some(0.25),
                orbit: Some(-1.5),
                roundoff: Some(0.0),
                symmetry: Some(1.25),
                products: Some(0.0),
                products_failure: None,
                force_jump: None,
                force_jump_refusal: None,
                soft_direction: None,
                force_error: None,
                force_error_refusal: None,
                interpolation: None,
                unstable_mode: None,
                energies: None,
                target_met: Some(false),
                above_target: Some("the bar is above the target".to_string()),
                force_noise: Some(0.5),
                force_noise_allowed: Some(0.25),
                noise_of_neighbours: false,
                at_corner: false,
                shorter_step: None,
            },
            bend_estimate: None,
            soft_direction: None,
            straightening: None,
            bend_average: None,
            total_evaluations: None,
            evaluations: Evaluations {
                hvp_step_bohr: None,
                forces: 8,
                engine_calls: None,
                solver_force_requests: Some(4),
                hvps: 2,
                saddle_hvps: 1,
                orbit_hvps: 1,
                determinant_hvps: 0,
                exact_hvps: Some(2),
                hessians: Some(5),
                interpolation_nodes: None,
                surrogate_steps: Vec::new(),
                orbit_fallback: None,
                determinant_fallback: None,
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
                meeting: Some(0.25),
                turning_points: None,
                course: None,
            },
            bend: Some(BendSummary {
                integrated: BendIntegrated {
                    ln_kappa: Some(1.25),
                    ..BendIntegrated::default()
                },
                ..BendSummary::default()
            }),
            internal_rotation: Some(RotationSummary::default()),
            anharmonic: None,
            resonance: None,
            path_coupling: None,
            heavy_ends: None,
            refusal,
            recommended: None,
            unsettled: None,
            bend_left_out: None,
            warning: None,
            hidden_mode: None,
            uniform: None,
            plain_refusal: None,
            wall_seconds: 0.0,
            rate_constant: None,
            reactant_level: None,
            further_hill: None,
        }
    }

    /// Both parts of the determinant's bar. The continuum remainder is more
    /// than its rounding on these systems.
    fn determinant_bar(bar: &StoppingBar) -> f64 {
        let continuum = bar.continuum_estimate.expect("continuum estimate");
        let rounding = bar.determinant.expect("determinant bar");
        assert!(continuum > rounding && rounding >= 0.0, "{bar:?}");
        continuum + rounding
    }

    fn assert_measurements_withheld(report: &WorkflowReport, kind: &str, reason: &str) {
        let json = render(report, OutputFormat::Json).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let row = &parsed["results"][0];
        assert!(row["ln_kappa"].is_null(), "ln_kappa {}", row["ln_kappa"]);
        for key in [
            "total",
            "continuum_estimate",
            "determinant",
            "orbit",
            "roundoff",
            "symmetry",
            "products",
        ] {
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
            "exact_hvps",
            "hessians",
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
            "bar_continuum_estimate",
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
            "bar_products",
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

    pub(super) fn report_of(row: RateRecord) -> WorkflowReport {
        WorkflowReport {
            schema_version: 1,
            command: WorkflowCommand::Rate,
            system: "toy".to_string(),
            strictness: Strictness::Production,
            target: crate::hill::LN_KAPPA_CERTIFICATION_BAR,
            kb_convention: KbConvention::Codata2018,
            pes: "toy".to_string(),
            hvp: None,
            geometry: None,
            charge: None,
            saddle: None,
            provenance: Provenance {
                git_sha: "0".to_string(),
                crate_version: "0".to_string(),
                blas: "test".to_string(),
                thread_policy: "serial".to_string(),
            },
            crossover: None,
            results: vec![row],
            bar_leaves_out: None,
            rate_constant: None,
            orbit_file: None,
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
            "bar_products",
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
            periodic: false,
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
                "masses_amu values must be positive and finite"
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
    fn a_file_that_goes_on_after_its_atoms_is_refused() {
        let path = |suffix: &str| {
            std::env::temp_dir().join(format!(
                "spectral-instanton-longer-{}.{suffix}",
                std::process::id()
            ))
        };
        let xyz = path("xyz");
        let read = |text: &str| {
            fs::write(&xyz, text).expect("write XYZ");
            read_xyz(&xyz, Some(&[1.0]))
        };
        assert!(read("1\n\nH 0 0 0\n \n\n").is_ok());
        for more in ["H 0 0 1\n", "1\n\nH 0 0 1\n", "\nH 0 0 1\n"] {
            let error = read(&format!("1\n\nH 0 0 0\n{more}")).expect_err("more atoms");
            assert!(matches!(error, SiError::Value(_)), "{error}");
            for part in [
                "after atom 1,",
                "of its own. The first one is the first 3 lines",
            ] {
                assert!(error.to_string().contains(part), "{error}");
            }
        }
        fs::remove_file(&xyz).expect("remove temporary XYZ");

        let source = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/malonaldehyde_saddle.con"),
        )
        .expect("read CON fixture");
        let con = path("con");
        let read = |text: &str| {
            fs::write(&con, text).expect("write CON");
            read_con(&con)
        };
        assert!(read(&format!("{source}\n \n")).is_ok());
        for more in [source.as_str(), "0.0 0.0 0.0 0 9\n"] {
            let error = read(&format!("{source}{more}")).expect_err("more atoms");
            assert!(error.to_string().contains("after atom 9,"), "{error}");
        }
        fs::remove_file(&con).expect("remove temporary CON");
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
            "masses_amu values must be finite after conversion to atomic units"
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

    fn con_with_cell(
        name: &str,
        metadata: &str,
        lengths: &str,
        angles: &str,
    ) -> Result<Geometry, SiError> {
        let source = fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/malonaldehyde_saddle.con"),
        )
        .expect("read CON fixture")
        .replace(r#"{"con_spec_version":2}"#, metadata)
        .replace("100.0 100.0 100.0", lengths)
        .replace("90.0 90.0 90.0", angles);
        let path = std::env::temp_dir().join(format!(
            "spectral-instanton-cell-{name}-{}.con",
            std::process::id()
        ));
        fs::write(&path, source).expect("write CON");
        let geometry = read_con(&path);
        fs::remove_file(path).expect("remove temporary CON");
        geometry
    }

    #[test]
    fn a_con_cell_keeps_its_angles() {
        let version = r#"{"con_spec_version":2}"#;
        let cell = con_with_cell("hexagonal", version, "4.0 5.0 6.0", "90.0 90.0 120.0")
            .expect("hexagonal cell")
            .cell_angstrom;
        let expected = [
            4.0,
            0.0,
            0.0,
            -2.5,
            2.5 * 3.0_f64.sqrt(),
            0.0,
            0.0,
            0.0,
            6.0,
        ];
        for (entry, want) in cell.iter().zip(expected) {
            assert!((entry - want).abs() < 1e-14, "{cell:?}");
        }
        assert_eq!([cell[1], cell[2], cell[5], cell[6], cell[7]], [0.0; 5]);

        let (lengths, angles) = {
            let c = con_with_cell("triclinic", version, "4.0 5.0 6.0", "70.0 80.0 100.0")
                .expect("triclinic cell")
                .cell_angstrom;
            lengths_and_angles([[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]])
        };
        for (got, want) in lengths
            .iter()
            .chain(&angles)
            .zip([4.0, 5.0, 6.0, 70.0, 80.0, 100.0])
        {
            assert!((got - want).abs() < 1e-12, "{got} {want}");
        }

        for angles in ["90.0 90.0 90.0", "0.0 0.0 0.0"] {
            let cell = con_with_cell("rectangular", version, "4.0 0.0 6.0", angles)
                .expect("rectangular cell")
                .cell_angstrom;
            assert_eq!(cell, [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0]);
        }

        let vectors = r#"{"con_spec_version":2,"lattice_vectors":[[0,2,2],[2,0,2],[2,2,0]]}"#;
        let cell = con_with_cell("vectors", vectors, "4.0 5.0 6.0", "90.0 90.0 90.0")
            .expect("lattice vectors")
            .cell_angstrom;
        assert_eq!(cell, [0.0, 2.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 0.0]);
        assert!(skew_angles(&cell)
            .expect("skew")
            .contains("alpha = 60.0000"));
    }

    #[test]
    fn an_open_axis_of_a_con_file_is_kept_and_refused_by_name() {
        let read = |name: &str, pbc: &str, lengths: &str| {
            let metadata = format!(r#"{{"con_spec_version":2{pbc}}}"#);
            con_with_cell(name, &metadata, lengths, "90.0 90.0 90.0")
        };
        let slab = read("slab", r#","pbc":[true,true,false]"#, "4.0 5.0 6.0").expect("slab");
        assert_eq!(slab.periodic_axes, [true, true, false]);
        let message = refuse_open_axes(&slab).expect_err("slab").to_string();
        assert!(message.contains("leaves axis c open"), "{message}");

        let wire = read("wire", r#","pbc":[false,true,false]"#, "4.0 5.0 6.0").expect("wire");
        let message = refuse_open_axes(&wire).expect_err("wire").to_string();
        assert!(message.contains("leaves axes a, c open"), "{message}");

        // Nothing repeats along a vector of no length.
        let flat = read("flat", r#","pbc":[true,true,false]"#, "4.0 5.0 0.0").expect("flat");
        refuse_open_axes(&flat).expect("no length");
        let flat = read("unmarked", "", "4.0 5.0 0.0").expect("flat");
        assert_eq!(flat.periodic_axes, [true, true, false]);
        for pbc in ["", r#","pbc":[true,true,true]"#] {
            let crystal = read("crystal", pbc, "4.0 5.0 6.0").expect("crystal");
            assert_eq!(crystal.periodic_axes, [true; 3]);
            refuse_open_axes(&crystal).expect("crystal");
        }
        for pbc in [
            r#","pbc":[1,1,0]"#,
            r#","pbc":"TTF""#,
            r#","pbc":[true,false]"#,
        ] {
            assert!(read("malformed", pbc, "4.0 5.0 6.0").is_err(), "{pbc}");
        }
    }

    #[test]
    fn the_softest_hold_follows_the_lowest_temperature() {
        // Hydrogen: 2.9e-10 hartree/bohr^2 has its crossover at 0.02 K.
        let hold = softest_hold(&[300.0, 0.02], &[1837.15; 3]);
        assert!((hold / 2.9e-13 - 1.0).abs() < 0.01, "{hold:e}");
        assert_eq!(softest_hold(&[], &[1837.15; 3]), f64::INFINITY);
    }

    #[test]
    fn a_periodic_system_needs_a_surface_that_repeats_its_atoms() {
        let version = r#"{"con_spec_version":2}"#;
        let crystal = con_with_cell("repeats", version, "8.0 8.0 8.0", "90.0 90.0 90.0");
        let mut geometry = crystal.expect("crystal");
        geometry.coordinates_bohr = vec![0.1, 0.2, 0.3, 4.0, 5.0, 1.0];
        geometry.masses_au = vec![1.0; 6];
        geometry.symbols = vec!["H".to_string(); 2];
        let length = 8.0 * ANGSTROM_TO_BOHR;
        let pair = |repeats: bool| {
            move |x: &[f64]| {
                let force = |k: usize| {
                    let d = x[3 + k] - x[k];
                    if repeats {
                        (std::f64::consts::TAU * d / length).sin()
                    } else {
                        d
                    }
                };
                Ok((0..6)
                    .map(|dof| force(dof % 3) * if dof < 3 { -1.0 } else { 1.0 })
                    .collect())
            }
        };
        let system = SystemConfig {
            name: "pair".to_string(),
            geometry: None,
            molecule: false,
            periodic: true,
            masses_amu: None,
        };
        let held = [true, true, true, false, false, false];
        for fixed in [[false; 6], held] {
            geometry.fixed = fixed.to_vec();
            check_translation(&system, &geometry, 1.0, pair(true)).expect("a crystal");
            let error =
                check_translation(&system, &geometry, 1.0, pair(false)).expect_err("isolated");
            assert!(error.to_string().contains("does not repeat"), "{error}");
        }

        let spring = |x: &[f64]| {
            let mut forces = pair(true)(x)?;
            (forces.iter_mut().zip(x)).for_each(|(force, x)| *force += x);
            Ok(forces)
        };
        let error = check_translation(&system, &geometry, 1.0, spring).expect_err("a fixed point");
        assert!(error.to_string().contains("does not repeat"), "{error}");

        let layer = |x: &[f64]| {
            let mut forces = pair(true)(x)?;
            let height = x[5] - x[2];
            (forces[2], forces[5]) = (-height, height);
            Ok(forces)
        };
        geometry.periodic_axes = [true, true, false];
        check_translation(&system, &geometry, 1.0, layer).expect("a slab with an open axis");

        let home = geometry.coordinates_bohr.clone();
        let bounded = |x: &[f64]| {
            if (x.iter().zip(&home)).any(|(x, home)| (x - home).abs() > 5.0) {
                return Err(SiError::value("an atom is outside the cell"));
            }
            pair(true)(x)
        };
        let error = check_translation(&system, &geometry, 1.0, bounded).expect_err("not checked");
        assert!(error.to_string().contains("cannot be checked"), "{error}");
        assert!(error.to_string().contains("outside the cell"), "{error}");

        let one = |x: &[f64]| Ok(x.iter().map(|x| 1e-6 * x).collect());
        let cell = &geometry.cell_angstrom;
        assert!(!repeats_atoms(&home[..3], cell, [true; 3], one).expect("one atom"));
        let wave = |x: &[f64]| {
            let turn = std::f64::consts::TAU / length;
            Ok(x.iter().map(|x| 1e-3 * (turn * x).sin()).collect())
        };
        assert!(repeats_atoms(&home[..3], cell, [true; 3], wave).expect("one atom"));
    }

    #[test]
    fn angles_that_make_no_cell_are_refused_by_name() {
        let version = r#"{"con_spec_version":2}"#;
        for angles in [
            "90.0 90.0 270.0",
            "90.0 180.0 90.0",
            "90.0 -60.0 90.0",
            "10.0 20.0 90.0",
        ] {
            let error = con_with_cell("impossible", version, "4.0 5.0 6.0", angles)
                .expect_err("impossible angles");
            assert!(matches!(error, SiError::Value(_)), "{error}");
            for angle in angles.split(' ') {
                let angle = angle.trim_end_matches(".0");
                assert!(error.to_string().contains(angle), "{error}");
            }
        }
        for angles in [[90.0; 3], [0.0; 3], [90.0, 90.0, 60.0]] {
            for length in [-5.0, f64::NAN] {
                let error = crate::pbc::box_cell([4.0, length, 6.0], angles);
                assert!(error.is_err(), "{length} with {angles:?}");
            }
        }
        assert!(crate::pbc::box_cell([4.0, 0.0, 6.0], [90.0; 3]).is_ok());
    }

    #[test]
    fn an_engine_that_reads_only_the_diagonal_is_found() {
        let cell = [4.0, 0.0, 0.0, -2.0, 3.5, 0.0, 0.0, 0.0, 6.0];
        // The nearest images of an atom at a point off every symmetry axis.
        let image_sum = |cell: &[f64; 9], range: f64| {
            let mut energy = 0.0;
            for a in -2..=2 {
                for b in -2..=2 {
                    for c in -2..=2 {
                        let shift = |k: usize| {
                            f64::from(a) * cell[k]
                                + f64::from(b) * cell[3 + k]
                                + f64::from(c) * cell[6 + k]
                        };
                        let distance = (shift(0) - 0.3).hypot(shift(1) - 0.7).hypot(shift(2) - 0.2);
                        if distance < range {
                            energy += (-distance).exp();
                        }
                    }
                }
            }
            Ok((energy, vec![energy, 0.0, 0.0]))
        };
        let diagonal = |cell: &[f64; 9]| {
            let mut only = [0.0; 9];
            for entry in [0, 4, 8] {
                only[entry] = cell[entry];
            }
            only
        };
        assert!(!reads_only_the_diagonal(&cell, |c| image_sum(c, 9.0)).expect("full cell"));
        assert!(!reads_only_the_diagonal(&cell, |c| image_sum(c, 1.0)).expect("no image"));
        assert!(
            reads_only_the_diagonal(&cell, |c| image_sum(&diagonal(c), 9.0)).expect("diagonal")
        );
        assert!(reads_only_the_diagonal(&cell, |_| Err(SiError::runtime("no"))).is_err());
    }

    /// Pairs that attract with a range of 5 Angstrom: every image, or the
    /// nearest one of each partner. Numbers other than 1 feel nothing.
    fn image_pairs(nearest: bool, x: &[f64], numbers: &[i32], cell: &[f64; 9]) -> (f64, Vec<f64>) {
        let range = 5.0 * ANGSTROM_TO_BOHR;
        let mut energy = 0.0;
        let mut gradient = vec![0.0; x.len()];
        let atoms = numbers.len();
        for (i, j) in (0..atoms).flat_map(|i| (0..atoms).map(move |j| (i, j))) {
            let mut images: Vec<[f64; 3]> = Vec::new();
            for n in 0..7_i32.pow(3) {
                let n = [n % 7 - 3, n / 7 % 7 - 3, n / 49 - 3].map(f64::from);
                let d: [f64; 3] = std::array::from_fn(|k| {
                    let shift: f64 = (0..3).map(|axis| n[axis] * cell[3 * axis + k]).sum();
                    x[3 * j + k] - x[3 * i + k] + shift * ANGSTROM_TO_BOHR
                });
                images.push(d);
            }
            let length = |d: &[f64; 3]| d[0].hypot(d[1]).hypot(d[2]);
            images.retain(|d| length(d) > 1e-6 && numbers[i] == 1 && numbers[j] == 1);
            if nearest {
                images.sort_by(|a, b| length(a).total_cmp(&length(b)));
                images.truncate(usize::from(i != j));
            }
            for d in images {
                let gap = 1.0 - length(&d) / range;
                if gap > 0.0 {
                    energy -= 0.5 * gap.powi(3);
                    for k in 0..3 {
                        gradient[3 * i + k] -= 3.0 * gap * gap / range * d[k] / length(&d);
                    }
                }
            }
        }
        (energy, gradient)
    }

    #[test]
    fn a_surface_that_takes_only_the_nearest_image_is_found_in_a_short_cell() {
        use crate::pbc::{doubled_cell, short_axes, DoubledCell};
        let short = [6.0, 0.0, 0.0, 2.0, 7.0, 0.0, 0.0, 0.0, 40.0];
        assert_eq!(short_axes(&short), [true, true, false]);
        assert_eq!(short_axes(&[0.0; 9]), [false; 3]);
        let slab = [6.0, 0.0, 0.0, 2.0, 40.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(short_axes(&slab), [true, false, false]);
        let tilted = [31.0, 0.0, 0.0, 31.0, 5.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(short_axes(&tilted), [true, true, false]);
        let wire = [0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(short_axes(&wire), [false, true, false]);
        let long = [12.0, 0.0, 0.0, 3.0, 13.0, 0.0, 0.0, 0.0, 40.0];
        let x = [0.4, 0.1, 0.3, 5.0, 3.0, 1.0, 2.0, 7.0, -1.0];
        let numbers = [1, 1, 8];
        let check = |nearest: bool, cell: &[f64; 9]| {
            let mut largest = 0;
            let found = doubled_cell(&x, &numbers, cell, |x, numbers, cell| {
                // The copies of one element stay together.
                assert!(numbers.is_sorted());
                largest = largest.max(numbers.len());
                Ok(image_pairs(nearest, x, numbers, cell))
            });
            assert_eq!(largest, 12);
            found.expect("surface")
        };
        assert!(matches!(check(false, &short), DoubledCell::Same));
        let mut open = short;
        open[8] = 0.0;
        assert!(matches!(check(true, &open), DoubledCell::Differs(_)));
        assert!(matches!(check(true, &long), DoubledCell::Same));
        let DoubledCell::Differs(found) = check(true, &short) else {
            panic!("the nearest image alone must be found");
        };
        assert_eq!(found.axes, [true, true, false]);
        assert!((found.doubled - found.single).abs() > 1e-4);
        assert!(found.energy_noise < 1e-12 && found.gradient_noise < 1e-12);

        // Single precision answers with its own noise.
        let single_precision = doubled_cell(&x, &numbers, &short, |x, numbers, cell| {
            let x: Vec<f64> = x.iter().map(|v| f64::from(*v as f32)).collect();
            let (energy, gradient) = image_pairs(false, &x, numbers, cell);
            let round = |v: f64| f64::from((v + 0.25) as f32) - 0.25;
            Ok((round(energy), gradient.into_iter().map(round).collect()))
        });
        assert!(matches!(single_precision, Ok(DoubledCell::Same)));

        // A surface that ignores the cell is not asked for images, also when the
        // cell has a single atom.
        let wide = [1e3, 0.0, 0.0, 0.0, 1e3, 0.0, 0.0, 0.0, 1e3];
        let own_images = [4.0, 0.0, 0.0, 1.0, 4.5, 0.0, 0.0, 0.0, 40.0];
        for atoms in [1, 3] {
            let (x, numbers) = (&x[..3 * atoms], &numbers[..atoms]);
            let isolated = doubled_cell(x, numbers, &own_images, |x, numbers, _| {
                Ok(image_pairs(true, x, numbers, &wide))
            });
            assert!(matches!(isolated, Ok(DoubledCell::NotPeriodic)), "{atoms}");
            let nearest = doubled_cell(x, numbers, &own_images, |x, numbers, cell| {
                Ok(image_pairs(true, x, numbers, cell))
            });
            assert!(matches!(nearest, Ok(DoubledCell::Differs(_))), "{atoms}");
        }

        let of_three_atoms = doubled_cell(&x, &numbers, &short, |x, numbers, cell| {
            if numbers.len() != 3 {
                return Err(SiError::value("three atoms"));
            }
            Ok(image_pairs(false, x, numbers, cell))
        });
        assert!(matches!(of_three_atoms, Ok(DoubledCell::Refused(_))));
    }

    #[test]
    fn the_image_check_is_on_unless_the_file_turns_it_off() {
        let read = |extra: &str| {
            let text = format!(
                "schema_version = 1\ntemperatures = [100.0]\n[system]\nname = \"x\"\ngeometry = \"x.con\"\n[pes]\nkind = \"rgpot\"\nengine = \"./e.so\"\nconfig = \"c.bin\"\n{extra}"
            );
            match toml::from_str::<WorkflowConfig>(&text).expect("config").pes {
                PesConfig::Rgpot {
                    check_periodic_images,
                    ..
                } => check_periodic_images,
                _ => panic!("rgpot"),
            }
        };
        assert!(read(""));
        assert!(!read("check_periodic_images = false"));
    }

    #[test]
    fn the_parts_of_the_determinant_bar_add_up_to_it() {
        let mut inexact = 0;
        for k in 1..=2000_u32 {
            let whole = 1.791_657_268_537_793e-8 * (1.0 + f64::from(k) * 1.234_567_8e-3);
            for share in [1.0, 0.999_999_9, 0.7, 0.5, 0.3, 1e-3, 1e-9] {
                let part = whole * share;
                let sum = part + determinant_rest(whole, Some(part));
                assert!(
                    sum == whole || sum == whole.next_up(),
                    "{part:e} of {whole:e}"
                );
                inexact += u32::from(sum != whole);
            }
            assert_eq!(determinant_rest(whole, None), whole);
        }
        // Only a sum half way between two numbers has no exact answer.
        assert!(inexact < 2000 * 7 / 10, "{inexact}");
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
        let determinant = determinant_bar(&row.stopping_bar);
        let orbit = row.stopping_bar.orbit.expect("orbit bar");
        let roundoff = row.stopping_bar.roundoff.expect("roundoff bar");
        let symmetry = row.stopping_bar.symmetry.expect("symmetry bar");
        let unstable = row.stopping_bar.unstable_mode.unwrap_or(0.0);
        let limited = determinant + orbit + roundoff + symmetry;
        assert_eq!(total, crate::bound::add_bar(limited, unstable));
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
        let determinant = determinant_bar(&record.stopping_bar);
        let orbit = record.stopping_bar.orbit.expect("orbit bar");
        let roundoff = record.stopping_bar.roundoff.expect("roundoff bar");
        let symmetry = record.stopping_bar.symmetry.expect("symmetry bar");
        let unstable = record.stopping_bar.unstable_mode.unwrap_or(0.0);
        assert!(symmetry > 0.0);
        let limited = determinant + orbit + roundoff + symmetry;
        assert_eq!(total, crate::bound::add_bar(limited, unstable));
        assert_ne!(total, determinant + orbit + roundoff);
    }

    pub(super) fn proton(settings: &str) -> WorkflowConfig {
        toml::from_str(&format!(
            "temperatures = [150.0]\nkb_convention = \"pre_codata\"\nuniform = false\n{settings}\n\
             [system]\nname = \"toy\"\n[pes]\nkind = \"proton\"\n"
        ))
        .expect("config")
    }

    #[test]
    fn the_target_sets_every_tolerance_and_limits_the_bar() {
        let run = |settings: &str| {
            let report = execute(&proton(settings), WorkflowCommand::Rate).expect("proton rate");
            let row = report.results[0].clone();
            // The run recommends no rate, so only the numerical part is known.
            assert_eq!(row.status, UNCERTAIN, "{settings}");
            assert_eq!(row.stopping_bar.target_met, Some(true), "{settings}");
            assert_eq!(row.stopping_bar.above_target, None, "{settings}");
            (report.target, row)
        };
        let calls = |row: &RateRecord| row.evaluations.forces + 2 * row.evaluations.hvps;
        let (target, default) = run("");
        assert_eq!(target, 1e-4);
        let (_, same) = run("target = 1e-4");
        assert_eq!(same.ln_kappa, default.ln_kappa);
        assert_eq!(calls(&same), calls(&default));

        let (_, tight) = run("target = 1e-7\norbit = \"direct\"");
        let reference = tight.ln_kappa.expect("rate");
        for orbit in ["direct", "interpolated"] {
            for determinant in ["direct", "interpolated"] {
                for target in [1e-3, 1e-2, 1e-1] {
                    let (stated, loose) = run(&format!(
                        "target = {target:e}\norbit = \"{orbit}\"\ndeterminant = \"{determinant}\""
                    ));
                    assert_eq!(stated, target);
                    let bar = loose.stopping_bar.total.expect("bar");
                    assert_eq!(loose.stopping_bar.orbit, Some(0.5 * target));
                    assert!(bar <= target);
                    assert!((loose.ln_kappa.expect("rate") - reference).abs() <= bar);
                    assert!(calls(&loose) < calls(&tight));
                }
            }
        }
    }

    #[test]
    fn a_target_that_no_solve_can_follow_is_refused_by_name() {
        for settings in [
            "target = 0.0",
            "target = -1e-3",
            "target = nan",
            "target = 0.2",
            "target = 1e-3\nstrictness = \"certified\"",
        ] {
            let error = execute(&proton(settings), WorkflowCommand::Rate)
                .err()
                .unwrap_or_else(|| panic!("{settings} was accepted"));
            assert!(error.to_string().contains("target"), "{settings}: {error}");
        }
        // A bar that rounding keeps above the target is no rate. The opening
        // basis already rounds the action above the tighter one, so the orbit
        // search is not started for it.
        for target in ["1e-11", "1e-13"] {
            let settings = format!("target = {target}");
            let report = execute(&proton(&settings), WorkflowCommand::Rate).expect("report");
            let row = &report.results[0];
            assert_eq!(row.status, "refused", "{target}");
            assert_eq!(row.stopping_bar.target_met, None, "{target}");
            let reason = row.refusal.as_ref().map_or("", |refusal| &refusal.reason);
            assert_eq!(
                reason.contains("rounding of the action"),
                target == "1e-13",
                "{target}: {reason}"
            );
        }
    }

    /// The proton model with noise in its products, which repeats at the same
    /// geometry and direction. The independent products carry other noise. It
    /// changes fast from one grid point to the next, but rounding does not
    /// change it, so that every machine has the same noise.
    struct NoisyWell<P = crate::CoupledWell> {
        well: P,
        seed: u64,
        noise: f64,
        /// Distance from the saddle below which there is no noise.
        quiet: f64,
    }

    impl<P: Pes> NoisyWell<P> {
        /// A phase offset in `[0, 1)` from the seed, so that each seed is another sample.
        fn shift(seed: u64) -> f64 {
            (seed >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn noisy(&mut self, x: &[f64], v: &[f64], phase: f64) -> Result<Vec<f64>, SiError> {
            let length = v.iter().map(|value| value * value).sum::<f64>().sqrt();
            let at: f64 = (x.iter().copied())
                .chain(v.iter().map(|value| value / length))
                .zip(1_u32..)
                .map(|(value, i)| value * f64::from(i + 1).sqrt())
                .sum();
            let mut product = self.well.product(x, v)?;
            if x[0].hypot(x[1]) < self.quiet {
                return Ok(product);
            }
            for (value, i) in product.iter_mut().zip(1_u32..) {
                *value += self.noise * length * (1.0e4 * at + phase * f64::from(i)).sin();
            }
            Ok(product)
        }
    }

    impl<P: Pes> Pes for NoisyWell<P> {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> crate::PesDeriv {
            self.well.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.noisy(x, v, 1.0 + Self::shift(self.seed))
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.noisy(x, v, 2.0 + Self::shift(!self.seed)).map(Some)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Only the noise puts these bars above the target. The rate is kept, and
    /// the row does not count as inside the target.
    ///
    /// What one sample of the noise does to a bar follows from the last bits of
    /// the geometries, which are not the same on every machine: two grids can
    /// agree by accident, or the noise can exceed its limit. So each target gets
    /// several samples.
    #[test]
    fn noise_that_puts_the_bar_above_the_target_is_named_in_the_row() {
        /// Hartree/bohr^2. Its bars are 5.4e-3 and 3.4e-3 with these targets.
        const NOISE: f64 = 2.0e-5;
        const SAMPLES: u64 = 16;
        let masses = crate::coupled_masses();
        let x_ts = [0.0, 0.0];
        let e_ts = crate::CoupledWell::new(1.0).evaluate(&x_ts, 1, 2, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let row = |noise: f64, seed: u64, target: f64| {
            let mut pes = NoisyWell {
                well: crate::CoupledWell::new(1.0),
                seed: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                noise,
                quiet: 0.0,
            };
            let options = ColdOptions {
                ln_kappa_target: target,
                ..ColdOptions::default()
            };
            let beta = 1.0 / (KB_DEFAULT * 150.0);
            let rate = crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options)?;
            let mut row = record_from_cold(150.0, rate, Instant::now());
            row.stopping_bar.compare(target, row.formula, row.status);
            Ok::<_, SiError>(row)
        };
        let quiet = row(0.0, 1, 1e-4).expect("a rate without noise");
        assert_eq!(quiet.stopping_bar.target_met, Some(true));
        let exact = quiet.ln_kappa.expect("rate");
        for (target, has_room) in [(1e-4, false), (1e-3, false), (5e-2, true)] {
            let mut met = 0;
            let mut missed = 0;
            for seed in 1..=SAMPLES {
                let noisy = match row(NOISE, seed, target) {
                    Ok(noisy) => noisy,
                    Err(error) => {
                        let error = error.to_string();
                        assert!(error.contains("product_noise"), "{error}");
                        continue;
                    }
                };
                let bar = &noisy.stopping_bar;
                let total = bar.total.expect("bar");
                let limited = total - bar.unstable_mode.unwrap_or(0.0);
                assert!(
                    limited <= target + crate::sector_det::PRODUCT_NOISE_LIMIT,
                    "{limited}"
                );
                assert_eq!(bar.target_met, Some(total <= target));
                if total <= target {
                    assert_eq!(bar.above_target, None);
                    met += 1;
                    continue;
                }
                assert!((noisy.ln_kappa.expect("rate") - exact).abs() <= total);
                let reason = bar.above_target.as_ref().expect("a reason");
                let of_noise = reason.contains("noisy");
                assert!(of_noise || reason.contains("unstable mode"), "{reason}");
                missed += 1;
            }
            // A target that has room for the noise is met.
            let expected = if has_room { met } else { missed };
            assert!(
                expected > 0,
                "target {target:e}: {met} met, {missed} missed"
            );
        }
    }

    fn noisy_report(settings: &str, size: f64) -> WorkflowReport {
        report_on(&mut ColdNoise::new(size, 1), proton(settings))
    }

    fn report_on<P: Pes + Send>(pes: &mut P, config: WorkflowConfig) -> WorkflowReport {
        let masses_au = crate::coupled_masses();
        let geometry = Geometry {
            symbols: vec!["H".to_string()],
            coordinates_bohr: vec![0.0, 0.0],
            masses_au,
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 2],
        };
        let energy = pes.evaluate(&geometry.coordinates_bohr, 1, 2, 0).energy[0];
        let mut report = report_of(measurement_row("ok", None));
        report.results.clear();
        report.strictness = config.strictness;
        let command = WorkflowCommand::Rate;
        run_generic(&config, command, &geometry, energy, pes, &mut report);
        for row in &mut report.results {
            row.stopping_bar.compare(1e-4, row.formula, row.status);
        }
        report
    }

    /// The cell of the first row in the column `name`.
    fn csv_cell(csv: &str, name: &str) -> String {
        let mut reader = csv::Reader::from_reader(csv.as_bytes());
        let names = reader.headers().expect("names").clone();
        let at = names.iter().position(|n| n == name).expect("a column");
        let row = reader.records().next().expect("a row").expect("CSV");
        row[at].to_string()
    }

    /// The products are exact and the noise is far below what an orbit search
    /// notices. Only the last corrections of the certified orbit show it.
    #[test]
    fn a_certified_orbit_that_stops_at_the_error_of_its_forces_leaves_a_rate() {
        let row = |scatter: f64, salt: u64| {
            let mut config = proton("strictness = \"certified\"");
            config.temperatures = vec![80.0];
            let mut pes = crate::cold::tests::RoughWell::new(scatter, salt);
            report_on(&mut pes, config).results.remove(0)
        };
        let clean = row(0.0, 0);
        assert_eq!(clean.status, "ok");
        let exact = clean.ln_kappa.expect("rate");
        for salt in 0..4 {
            let row = row(1.0e-11, salt);
            let bar = &row.stopping_bar;
            assert_eq!(row.status, NOISE_LIMITED, "{salt}: {:?}", row.refusal);
            let off = (row.ln_kappa.expect("rate") - exact).abs();
            assert!(off <= bar.total.expect("bar"), "{salt}: {off:e}");
            assert_eq!((bar.target_met, bar.force_noise), (Some(false), None));
            let reason = bar.above_target.as_ref().expect("a reason");
            assert!(reason.contains("times smaller"), "{reason}");
        }
    }

    /// The report of a `certified` run at 150 K. `quiet` is the distance from
    /// the saddle within which the products have no noise.
    fn certified_run(noise: f64, quiet: f64) -> WorkflowReport {
        run_with_noise(&proton("strictness = \"certified\""), noise, quiet)
    }

    fn run_with_noise(config: &WorkflowConfig, noise: f64, quiet: f64) -> WorkflowReport {
        let mut pes = NoisyWell {
            well: crate::CoupledWell::new(1.0),
            seed: 0,
            noise,
            quiet,
        };
        let geometry = Geometry {
            symbols: vec!["H".to_string()],
            coordinates_bohr: vec![0.0, 0.0],
            masses_au: crate::coupled_masses(),
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 2],
        };
        let saddle_energy = pes.evaluate(&[0.0, 0.0], 1, 2, 0).energy[0];
        let mut report = report_of(measurement_row("ok", None));
        report.results.clear();
        report.strictness = config.strictness;
        run_generic(
            config,
            WorkflowCommand::Rate,
            &geometry,
            saddle_energy,
            &mut pes,
            &mut report,
        );
        report
    }

    /// The rows of an engine whose products have the error `WIDE` with their first step and
    /// none with a shorter one. `with_step` changes the surface for the step in use, and the
    /// count of the rates that were finished.
    fn rows_that_step<P: Pes + Send>(
        config: &WorkflowConfig,
        geometry: &Geometry,
        pes: &mut P,
        with_step: impl Fn(&mut P, Option<f64>, usize),
    ) -> (WorkflowReport, usize) {
        let energy = pes.evaluate(&geometry.coordinates_bohr, 1, geometry.masses_au.len(), 0);
        let mut report = report_of(measurement_row("ok", None));
        report.results.clear();
        report.strictness = config.strictness;
        report.hvp = Some(HvpSource::new(HvpMethod::FourCall, None).expect("source"));
        let step = std::cell::Cell::new(None);
        let (rates, searches) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        run_generic_monitored(
            config,
            WorkflowCommand::Rate,
            geometry,
            energy.energy[0],
            pes,
            &mut report,
            |pes| {
                with_step(pes, step.get(), rates.get());
                SurfaceSnapshot {
                    changed_step: step.get(),
                    ..SurfaceSnapshot::default()
                }
            },
            |_, _, products, _, _| {
                let mut error = None;
                match products {
                    Differenced::Along { .. } => {
                        rates.set(rates.get() + 1);
                        error = step.get().is_none().then_some(WIDE);
                    }
                    Differenced::Limiting { .. } => {
                        searches.set(searches.get() + 1);
                        step.set(Some(0.5 * FOUR_CALL_STEP_BOHR));
                    }
                    Differenced::Back(before) => step.set(before),
                    _ => {}
                }
                Ok(ProductError::Estimate(error))
            },
        );
        (report, searches.get())
    }

    const WIDE: f64 = 5.0e-3;

    fn atom(symbol: &str, coordinates_bohr: &[f64], masses_au: &[f64]) -> Geometry {
        Geometry {
            symbols: vec![symbol.to_string()],
            coordinates_bohr: coordinates_bohr.to_vec(),
            masses_au: masses_au.to_vec(),
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; masses_au.len()],
        }
    }

    /// The shorter step makes the products too noisy for `certified`, or gives no rate at all.
    #[test]
    fn a_certified_rate_stays_where_a_shorter_step_gives_none() {
        use crate::force_jump::tests::{BentBarrier, MASSES};
        let mut config = proton("strictness = \"certified\"");
        config.temperatures = vec![35.0];
        let row = |noise: f64, asked: usize| {
            let mut pes = NoisyWell {
                well: BentBarrier::new(-3.0e-4, [0.7, 0.16], [0.0, 1.0]),
                seed: 0,
                noise: 0.0,
                quiet: 0.0,
            };
            let ne = atom("Ne", &pes.well.saddle(), &MASSES);
            let (report, searches) = rows_that_step(&config, &ne, &mut pes, |pes, step, _| {
                pes.noise = if step.is_some() { noise } else { 0.0 };
            });
            assert_eq!((report.results.len(), searches), (1, asked));
            report.results.into_iter().next().expect("a row")
        };
        let narrow = row(0.0, 1);
        let kept = row(1.0e-6, 1);
        // A refusal that has nothing to do with noise.
        let other = row(f64::NAN, 1);
        assert_eq!(
            (&other.status, other.ln_kappa),
            (&kept.status, kept.ln_kappa)
        );
        let half = 0.5 * FOUR_CALL_STEP_BOHR;
        for (row, step, products) in [(&narrow, Some(half), None), (&kept, None, Some(WIDE))] {
            assert_eq!(row.status, "ok", "{:?}", row.refusal);
            assert_eq!(row.evaluations.hvp_step_bohr, step);
            assert_eq!(row.stopping_bar.products, products);
            assert_eq!(row.stopping_bar.above_target, None);
        }
        let off = kept.ln_kappa.expect("a rate") - narrow.ln_kappa.expect("a rate");
        assert!(off.abs() < 1.0e-9, "{off:e}");
        // The search for a jump was not made for the first rate.
        for row in [&kept, &narrow] {
            let bar = &row.stopping_bar;
            let jump = bar.force_jump.expect("a jump");
            assert!(jump > 0.1, "{jump}");
            let rest = bar.total.expect("a bar") - jump - bar.products.unwrap_or(0.0);
            assert!((0.0..1.0e-6).contains(&rest), "{rest:e}");
        }
    }

    /// Noise that ends the search of a row belongs to that row, also after another one
    /// started again.
    #[test]
    fn a_row_that_started_again_does_not_move_the_noise_of_the_next_one() {
        let mut config = proton("strictness = \"certified\"");
        config.uniform = Some(true);
        config.temperatures = vec![150.0, NEXT];
        const NEXT: f64 = 300.0;
        let mut pes = NoisyWell {
            well: crate::CoupledWell::new(1.0),
            seed: 0,
            noise: 0.0,
            quiet: 0.0,
        };
        let h = atom("H", &[0.0, 0.0], &crate::coupled_masses());
        let (report, _) = rows_that_step(&config, &h, &mut pes, |pes, _, rates| {
            pes.noise = if rates > 1 { 5.0e-2 } else { 0.0 };
        });
        let [first, second] = &report.results[..] else {
            panic!("two rows");
        };
        assert_eq!(first.status, "ok", "{:?}", first.refusal);
        assert_eq!(second.ln_kappa, None);
        let uniform = second.uniform.as_ref().expect("uniform");
        let reason = &uniform.refusal.as_ref().expect("a reason");
        assert!(reason.contains("noise of the forces"), "{reason}");
        let summary = report.crossover.expect("a summary");
        assert!(summary.orbits_at.is_empty() && summary.failed_orbits.is_empty());
        // The first row has an orbit, and its path is searched for a further hill.
        let hills = summary.further_hill.as_ref().expect("a look").evaluations;
        assert_eq!(
            (summary.evaluations.forces, summary.evaluations.hvps),
            (hills.forces, hills.hvps)
        );
    }

    /// The noise of the forces already keeps this bar above the target.
    #[test]
    fn no_shorter_step_is_looked_for_where_noise_limits_the_rate() {
        let mut config = proton("strictness = \"certified\"");
        config.temperatures = vec![80.0];
        let h = atom("H", &[0.0, 0.0], &crate::coupled_masses());
        for (scatter, status, asked) in [(0.0, "ok", 1), (1.0e-11, NOISE_LIMITED, 0)] {
            let mut pes = crate::cold::tests::RoughWell::new(scatter, 0);
            let (report, searches) = rows_that_step(&config, &h, &mut pes, |_, _, _| {});
            assert_eq!(report.results[0].status, status);
            assert_eq!(searches, asked, "{scatter:e}");
        }
    }

    /// The proton model with a step of the energy that its forces do not have.
    struct SteppedWell(crate::CoupledWell);

    impl Pes for SteppedWell {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> crate::PesDeriv {
            let mut out = self.0.evaluate(xs, n, d, deriv);
            for (energy, x) in out.energy.iter_mut().zip(xs.chunks(d)) {
                *energy += if x[0] > 0.3 { 2.0e-5 } else { 0.0 };
            }
            out
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::DirectionalProduct, SiError> {
            self.0.directional(x, v)
        }
    }

    #[test]
    fn the_uniform_rate_has_the_error_of_the_energies_once() {
        let mut pes = SteppedWell(crate::CoupledWell::new(1.0));
        let geometry = Geometry {
            symbols: vec!["H".to_string()],
            coordinates_bohr: vec![0.0, 0.0],
            masses_au: crate::coupled_masses(),
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 2],
        };
        let energy = pes.evaluate(&[0.0, 0.0], 1, 2, 0).energy[0];
        let mut config = proton("");
        config.uniform = Some(true);
        let mut report = report_of(measurement_row("ok", None));
        report.results.clear();
        let command = WorkflowCommand::Rate;
        run_generic(&config, command, &geometry, energy, &mut pes, &mut report);
        let row = &report.results[0];
        let energies = row.stopping_bar.energies.expect("the step of the energy");
        let orbit = row.stopping_bar.total.expect("bar");
        let uniform = row.uniform.as_ref().expect("uniform rate");
        let uniform = uniform.bar.numerical.expect("numerical bar");
        assert!(energies > 0.5 * orbit, "{energies:e} {orbit:e}");
        assert!(
            (uniform - orbit).abs() < 0.1 * energies,
            "{uniform:e} {orbit:e} {energies:e}"
        );
    }

    #[test]
    fn forces_that_are_too_noisy_for_the_target_are_named_in_the_row() {
        let clean = noisy_report("", 0.0);
        assert_eq!(clean.results[0].stopping_bar.force_noise, None);
        let exact = clean.results[0].ln_kappa.expect("rate");
        for strictness in ["production", "certified"] {
            let report = noisy_report(&format!("strictness = \"{strictness}\""), 1.0e-6);
            let certified = strictness == "certified";
            let row = &report.results[0];
            let bar = &row.stopping_bar;
            let total = bar.total.expect("bar");
            assert!((row.ln_kappa.expect("rate") - exact).abs() <= total);
            assert_eq!(row.status, if certified { "noise-limited" } else { "ok" });
            assert_eq!(bar.target_met, Some(false));
            assert!(bar.force_noise > bar.force_noise_allowed);
            assert!(bar.force_noise_allowed.is_some());
            let reason = bar.above_target.as_ref().expect("a reason");
            assert!(reason.contains("jumps from one geometry"), "{reason}");
            assert!(!reason.contains("self-consistent"), "{reason}");
            assert_eq!(
                reason.contains("strictness = \"production\" instead"),
                certified
            );

            let text = render(&report, OutputFormat::Text).expect("text");
            let mark = if certified {
                "(noise-limited)"
            } else {
                "(above the target)"
            };
            assert!(text.contains(mark), "{text}");
            assert!(text.contains(reason), "{text}");
            let csv = render(&report, OutputFormat::Csv).expect("csv");
            let line = csv.lines().nth(1).expect("row");
            assert!(line.starts_with("toy,rate,production,"), "{line}");
        }
    }

    /// The search measures the noise and still reaches the target.
    #[test]
    fn noise_that_leaves_room_for_the_target_is_shown_and_blamed_for_nothing() {
        for (noise, measured) in [(0.0, false), (3.0e-7, true), (3.0e-6, true)] {
            let report = noisy_report("target = 1e-2", noise);
            let row = &report.results[0];
            assert_eq!(row.status, "ok", "{noise:e}");
            let csv = render(&report, OutputFormat::Csv).expect("CSV");
            let shown = ["force_noise", "force_noise_allowed"].map(|name| csv_cell(&csv, name));
            let bar = &row.stopping_bar;
            assert_eq!(shown[0].parse().ok(), bar.force_noise, "{noise:e}");
            assert_eq!(shown[1].parse().ok(), bar.force_noise_allowed, "{noise:e}");
            assert_eq!(bar.force_noise.is_some(), measured, "{noise:e}");
            if let (Some(size), Some(allowed)) = (bar.force_noise, bar.force_noise_allowed) {
                assert!(
                    (0.5 * noise..2.0 * noise).contains(&size),
                    "{noise:e}: {size:e}"
                );
                assert!(size < allowed, "{size:e} {allowed:e}");
                let reason = bar.above_target.as_ref().expect("a reason");
                assert!(!reason.contains("jumps from one geometry"), "{reason}");
            }
        }
    }

    /// Above the crossover only the uniform rate is left. The orbits below it have
    /// measured the noise.
    #[test]
    fn a_row_with_the_uniform_rate_alone_has_the_noise_of_its_orbits() {
        let mut config = proton("target = 1e-2");
        config.uniform = Some(true);
        let quiet = report_on(&mut ColdNoise::new(0.0, 1), config.clone());
        let ratio = quiet.results[0].uniform.as_ref().unwrap().temperature_ratio;
        config.temperatures = vec![1.02 * 150.0 / ratio];
        for noise in [0.0, 1.0e-5] {
            let report = report_on(&mut ColdNoise::new(noise, 1), config.clone());
            let row = &report.results[0];
            assert_eq!((row.status, row.ln_kappa), ("ok", None), "{noise:e}");
            let size = row.stopping_bar.force_noise;
            assert_eq!(size.is_some(), noise > 0.0, "{noise:e}: {size:?}");
            assert!(size.is_none_or(|size| (0.5 * noise..2.0 * noise).contains(&size)));

            let csv = render(&report, OutputFormat::Csv).expect("CSV");
            assert_eq!(csv_cell(&csv, "force_noise").parse().ok(), size);
            let json = render(&report, OutputFormat::Json).expect("JSON");
            let json: serde_json::Value = serde_json::from_str(&json).expect("JSON");
            let bar = &json["results"][0]["stopping_bar"];
            assert_eq!(bar["force_noise"].as_f64(), size);
            assert_eq!(bar["force_noise_allowed"].is_null(), size.is_none());
            assert!(bar["total"].is_null() && bar["target_met"].is_null());
        }
    }

    #[test]
    fn noise_of_other_orbits_is_no_reason_of_a_plain_rate() {
        let noisy = StoppingBar {
            total: Some(1.5e-3),
            products: Some(1.45e-3),
            force_noise: Some(2.0e-6),
            force_noise_allowed: Some(1.0e-6),
            ..StoppingBar::default()
        };
        for (of_others, reason) in [
            (false, "jumps from one geometry"),
            (true, "not quite the derivatives"),
        ] {
            let mut bar = StoppingBar {
                noise_of_neighbours: of_others,
                ..noisy.clone()
            };
            bar.compare(1e-4, Some(RateFormula::Gaussian), "ok");
            let given = bar.above_target.expect("a reason");
            assert!(given.contains(reason), "{of_others}: {given}");
        }
    }

    #[test]
    fn a_target_far_below_the_bar_stays_missed_in_a_row_limited_by_noise() {
        let mut bar = StoppingBar {
            total: Some(5e-5),
            force_noise: Some(4.2e-10),
            force_noise_allowed: Some(1.3e-13),
            ..StoppingBar::default()
        };
        bar.compare(1e-4, Some(RateFormula::Gaussian), NOISE_LIMITED);
        assert_eq!(bar.target_met, Some(false));
        let reason = bar.above_target.clone().expect("a reason");
        assert!(reason.contains("about 4e-10 hartree/bohr"), "{reason}");
        assert!(reason.contains("needs 1e-13 or less"), "{reason}");
        assert!(reason.contains("at least 4000 times smaller"), "{reason}");
        bar.compare(1e-4, Some(RateFormula::Gaussian), "ok");
        assert_eq!((bar.target_met, bar.above_target), (Some(true), None));

        // The orbit needs a third of this noise, and the whole bar 85 times less.
        let mut bar = StoppingBar {
            total: Some(0.85),
            force_noise: Some(3e-6),
            force_noise_allowed: Some(1e-6),
            ..StoppingBar::default()
        };
        bar.compare(1e-2, Some(RateFormula::Gaussian), "ok");
        assert_eq!(bar.force_noise_allowed, Some(3e-6 * 1e-2 / 0.85));
        let reason = bar.above_target.expect("a reason");
        assert!(reason.contains("at least 90 times smaller"), "{reason}");
    }

    #[test]
    fn the_reason_of_a_row_marked_for_noise_stays() {
        let mut report = certified_run(1.0e-6, 0.0);
        let row = &mut report.results[0];
        let marked = row.stopping_bar.above_target.clone();
        assert!(marked.is_some());
        for target in [1.0e-4, 1.0] {
            row.stopping_bar.compare(target, row.formula, row.status);
            assert_eq!(row.stopping_bar.target_met, Some(false));
            assert_eq!(row.stopping_bar.above_target, marked);
        }
    }

    #[test]
    fn noise_that_forbids_certified_leaves_a_rate_that_says_so() {
        let quiet = certified_run(0.0, 0.0);
        let row = &quiet.results[0];
        assert_eq!(row.status, "ok");
        assert_eq!(row.stopping_bar.target_met, None);
        let exact = row.ln_kappa.expect("rate");

        // Seen at the saddle, and only on the orbit.
        for (quiet, place) in [(0.0, "at the saddle"), (1.0e-2, "on the orbit")] {
            let report = certified_run(1.0e-6, quiet);
            let row = &report.results[0];
            assert_eq!(row.status, NOISE_LIMITED, "{place}: {:?}", row.refusal);
            let bar = row.stopping_bar.total.expect("bar");
            assert!((1.0e-6..1.0e-2).contains(&bar), "{place}: {bar}");
            assert!(
                (row.ln_kappa.expect("rate") - exact).abs() <= bar,
                "{place}"
            );
            assert_eq!(row.stopping_bar.target_met, Some(false));
            let reason = row.stopping_bar.above_target.as_ref().expect("a reason");
            assert!(reason.contains("the forces carry an error"), "{reason}");

            let shown = |format| render(&report, format).expect("report");
            let json: serde_json::Value =
                serde_json::from_str(&shown(OutputFormat::Json)).expect("JSON");
            assert!(!json["results"][0].to_string().contains("certified"));
            assert!(!shown(OutputFormat::Csv).contains("certified"));
            let text = shown(OutputFormat::Text);
            assert!(text.contains("(noise-limited)"), "{text}");
            assert!(text.contains(reason), "{text}");
        }
    }

    #[test]
    fn two_forms_that_disagree_leave_a_rate_whose_bar_covers_the_difference() {
        let apart = SiError::sector(crate::SectorRefusal::FormsApart {
            apart: 5.2e-7,
            removed: 5.2e-8,
            expanded: 5.6e-9,
        });
        assert!(NoisyForces::met_in(&apart, false).is_none());
        assert!(NoisyForces::met_in(&SiError::runtime("another refusal"), true).is_none());

        let noisy = NoisyForces::met_in(&apart, true).expect("noise");
        let asked = proton("strictness = \"certified\"\n");
        let report = execute(&noisy.loosen(&asked), WorkflowCommand::Rate).expect("report");
        let mut row = report.results.into_iter().next().expect("a row");
        assert!(row.ln_kappa.is_some(), "{:?}", row.refusal);
        row.stopping_bar.total = Some(1.0e-8);
        row.stopping_bar
            .add_products(ProductError::Estimate(noisy.charge(Some(3.0e-8))));
        noisy.mark(&asked, &mut row);
        assert_eq!(row.status, NOISE_LIMITED);
        assert_eq!(row.stopping_bar.target_met, Some(false));
        assert!(row.stopping_bar.total.expect("a bar") >= 5.2e-7);
        assert_eq!(noisy.charge(None), Some(5.2e-7));
        assert_eq!(noisy.charge(Some(2.0e-6)), Some(2.0e-6));
    }

    /// A row with only the uniform rate, from orbits that a colder and noisier
    /// row made the run search for as `production`.
    #[test]
    fn a_rate_from_orbits_of_a_noisier_row_is_not_certified_either() {
        let noisy = NoisyForces {
            ln_kappa_error: 1.0e-6,
            force: Some(2.0e-9),
            forms_apart: None,
            unsettled: false,
        };
        let mut row = measurement_row("ok", None);
        assert!(!crossover::shares_orbits(&row));
        row.uniform = Some(crossover::UniformSummary {
            temperature_ratio: 0.95,
            ln_kappa: Some(1.0),
            ..Default::default()
        });
        assert!(!crossover::shares_orbits(&row), "it has its own orbit");
        row.uniform.as_mut().unwrap().shared = true;
        assert!(crossover::shares_orbits(&row));
        row.ln_kappa = None;
        row.plain_refusal = Some(Refusal {
            kind: "numerical-refusal".to_string(),
            reason: "no orbit".to_string(),
        });
        noisy.mark_shared(&mut row);
        assert_eq!(row.status, NOISE_LIMITED);

        row.uniform.as_mut().unwrap().bar.soft_modes = Some(0.25);
        let report = report_of(row);
        let csv = render(&report, OutputFormat::Csv).expect("CSV");
        let cell = |name| csv_cell(&csv, name);
        assert_eq!(cell("target_met"), "false");
        assert_eq!(cell("force_noise").parse(), Ok(2.0e-9));
        assert!(!cell("force_noise_allowed").is_empty());
        assert_eq!(cell("uniform_bar_soft_modes").parse(), Ok(0.25));
        assert_eq!(cell("ln_kappa"), "");

        let json = render(&report, OutputFormat::Json).expect("JSON");
        let json: serde_json::Value = serde_json::from_str(&json).expect("JSON");
        let bar = &json["results"][0]["stopping_bar"];
        assert_eq!(bar["target_met"], false);
        let missed = |total: f64| {
            let mut row = measurement_row("ok", None);
            row.stopping_bar.total = Some(total);
            noisy.mark(&proton(""), &mut row);
            row.stopping_bar.above_target.expect("a reason")
        };
        assert!(missed(2.0e-6).starts_with("the bar 2.0e-6 is above"));
        assert!(missed(6.0e-8).starts_with("the accuracy that was asked for is out of reach"));
        assert_eq!(bar["force_noise"], 2.0e-9);
        let allowed = bar["force_noise_allowed"].as_f64().expect("a number");
        assert!((allowed - 1.0e-10).abs() < 1.0e-20, "{allowed}");
        assert!(bar["total"].is_null());
        let reason = bar["above_target"].as_str().expect("a reason");
        assert!(reason.contains("orbits near the crossover"), "{reason}");
    }

    /// The colder row alone has noise in its products, and the warmer one takes
    /// its rate from orbits that the colder one made the run search for as
    /// `production`.
    #[test]
    fn a_run_marks_the_row_that_shares_the_orbits_of_a_noisy_one() {
        let mut config = proton("strictness = \"certified\"");
        config.uniform = Some(true);
        let quiet = run_with_noise(&config, 0.0, 0.0);
        let ratio = quiet.results[0].uniform.as_ref().unwrap().temperature_ratio;
        let warm = 1.02 * 150.0 / ratio;
        for temperatures in [vec![150.0, warm], vec![warm, 150.0]] {
            config.temperatures = temperatures;
            let quiet = run_with_noise(&config, 0.0, 0.0);
            assert!(quiet.results.iter().all(|row| row.status == "ok"));
            let mut exact = quiet.results;

            let noisy = run_with_noise(&config, 1.0e-6, 1.0e-2);
            for (row, exact) in noisy.results.iter().zip(&mut exact) {
                let kelvin = row.temperature_k;
                assert_eq!(row.status, NOISE_LIMITED, "{kelvin} K");
                assert_eq!(row.stopping_bar.target_met, Some(false), "{kelvin} K");
                let shown = row.uniform.as_ref().unwrap();
                let exact = exact.uniform.take().unwrap().ln_kappa.expect("a rate");
                let error = (shown.ln_kappa.expect("a rate") - exact).abs();
                assert!(error <= shown.bar.numerical.expect("a bar"), "{kelvin} K");
                let reason = row.stopping_bar.above_target.as_ref().expect("a reason");
                let shares = reason.contains("orbits near the crossover");
                assert_eq!(shares, kelvin == warm, "{kelvin} K: {reason}");
            }
        }
    }

    /// Noise that ended the search of a row ends that of its neighbours too, but
    /// not close to the crossover, where only they give a rate.
    #[test]
    fn no_neighbours_are_searched_for_after_noise_ended_the_search() {
        let run = |temperature: f64, lost: bool| {
            let mut config = proton("");
            config.uniform = Some(true);
            config.temperatures = vec![temperature];
            let mut pes = crate::CoupledWell::new(1.0);
            let masses = crate::coupled_masses();
            let system = ColdSystem {
                masses: &masses,
                x_ts: &[0.0, 0.0],
                e_ts: pes.evaluate(&[0.0, 0.0], 1, 2, 0).energy[0],
                molecule: false,
                periodic: false,
            };
            let refusal = Refusal {
                kind: "numerical-refusal".to_string(),
                reason: "no orbit".to_string(),
            };
            let mut row = measurement_row("refused", Some(refusal));
            row.ln_kappa = None;
            row.temperature_k = temperature;
            let mut report = report_of(row);
            let left = saddle::Left::default();
            crossover::add_uniform(
                &config,
                &mut pes,
                &system,
                &left,
                || cold_options(&config),
                vec![],
                &[lost],
                &mut None,
                &mut report,
                &mut |_| SurfaceSnapshot::default(),
            );
            report
        };
        let tc = run(1000.0, true).results[0]
            .uniform
            .as_ref()
            .map(|u| 1000.0 / u.temperature_ratio);
        let tc = tc.expect("a crossover");
        let ln_kappa = |report: &WorkflowReport| report.results[0].uniform.as_ref()?.ln_kappa;
        assert!(ln_kappa(&run(tc / 1.15, false)).is_some());
        assert!(ln_kappa(&run(tc / 1.03, true)).is_some());
        let lost = run(tc / 1.15, true);
        assert_eq!(ln_kappa(&lost), None);
        let summary = lost.crossover.expect("a summary");
        assert!(summary.orbits_at.is_empty() && summary.failed_orbits.is_empty());
        let reason = lost.results[0].uniform.as_ref().unwrap().refusal.as_ref();
        assert!(
            reason.expect("a reason").contains("noise of the forces"),
            "{reason:?}"
        );
    }

    #[test]
    fn an_error_added_after_the_check_is_named_in_the_row() {
        let shown = |formula, products| {
            let mut row = measurement_row("ok", None);
            row.formula = Some(formula);
            row.stopping_bar = StoppingBar {
                total: Some(5e-5),
                ..StoppingBar::default()
            };
            row.stopping_bar
                .add_products(ProductError::Estimate(Some(products)));
            row.stopping_bar.compare(1e-4, row.formula, row.status);
            let bar = row.stopping_bar.clone();
            let text = render(&report_of(row), OutputFormat::Text).expect("text");
            (bar, text)
        };
        let (bar, text) = shown(RateFormula::Gaussian, 2e-5);
        assert_eq!((bar.target_met, bar.above_target), (Some(true), None));
        assert!(!text.contains("above the target"), "{text}");

        let (bar, text) = shown(RateFormula::Gaussian, 3e-4);
        let reason = bar.above_target.expect("a reason");
        assert_eq!(bar.target_met, Some(false));
        assert!(
            reason.contains("not quite the derivatives of the forces"),
            "{reason}"
        );
        assert!(text.contains("3.5e-4 (above the target)"), "{text}");
        assert!(text.contains(&format!("150 K: {reason}")), "{text}");

        // The step leaves most of it, also where the rest is above the target.
        let mut bar = StoppingBar {
            total: Some(1.5e-3),
            products: Some(1.3e-3),
            shorter_step: Some("is refused: the points do not settle".to_string()),
            ..StoppingBar::default()
        };
        bar.compare(1e-4, Some(RateFormula::Gaussian), "ok");
        let reason = bar.above_target.expect("a reason");
        assert!(reason.contains("an estimated error of 1.3e-3"), "{reason}");
        assert!(
            reason.ends_with("shorter step of the products is refused: the points do not settle")
        );

        let mut bar = StoppingBar {
            total: Some(1.9e-4),
            energies: Some(1.3e-4),
            ..StoppingBar::default()
        };
        bar.compare(1e-4, Some(RateFormula::Gaussian), "ok");
        let reason = bar.above_target.expect("a reason");
        assert!(reason.contains("do not quite fit"), "{reason}");
        assert!(
            reason.contains("The bar of this row holds the error"),
            "{reason}"
        );

        let mut bar = StoppingBar {
            total: Some(4.1e-4),
            unstable_mode: Some(3.2e-4),
            energies: Some(1.0e-5),
            ..StoppingBar::default()
        };
        bar.compare(1e-4, Some(RateFormula::Gaussian), "ok");
        assert_eq!(bar.target_met, Some(false));
        let reason = bar.above_target.expect("a reason");
        assert!(reason.contains("unstable mode responds"), "{reason}");
        assert!(reason.contains("error of 3.2e-4"), "{reason}");

        let (bar, _) = shown(RateFormula::BendIntegrated, 3e-4);
        let reason = bar.above_target.expect("a reason");
        assert!(reason.contains("soft mode"), "{reason}");

        let mut row = measurement_row("ok", None);
        row.formula = Some(RateFormula::Gaussian);
        row.stopping_bar = StoppingBar {
            total: Some(1e-4),
            products: Some(5e-5),
            ..StoppingBar::default()
        };
        let mut bar = row.stopping_bar.clone();
        bar.add_force_jump(Jump {
            part: Some(1e-4),
            error: Some(2e-4),
            ..Jump::default()
        });
        bar.compare(1e-4, row.formula, row.status);
        assert_eq!((bar.total, bar.force_error), (Some(4e-4), Some(2e-4)));
        assert_eq!(bar.target_met, Some(false));
        let reason = bar.above_target.clone().expect("a reason");
        assert!(reason.contains("derivatives of the energy"), "{reason}");
        assert!(reason.contains("2.0e-4"), "{reason}");
        row.stopping_bar = bar;
        let csv = render(&report_of(row), OutputFormat::Csv).expect("CSV");
        let mut lines = csv.lines().map(|line| line.split(','));
        let (header, mut cells) = (
            lines.next().expect("a header"),
            lines.next().expect("a row"),
        );
        let at = header.clone().position(|name| name == "bar_force_error");
        assert_eq!(
            cells.nth(at.expect("a column")).expect("a cell").parse(),
            Ok(2e-4)
        );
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
            let determinant = determinant_bar(&row.stopping_bar);
            let orbit = row.stopping_bar.orbit.expect("orbit bar");
            let roundoff = row.stopping_bar.roundoff.expect("roundoff bar");
            let symmetry = row.stopping_bar.symmetry.expect("symmetry bar");
            let unstable = row.stopping_bar.unstable_mode.unwrap_or(0.0);
            let sum = determinant + orbit + roundoff + symmetry + unstable;
            assert!((total - sum).abs() < 1.0e-12 * sum, "{total:e} {sum:e}");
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

    /// Where both leave a large error, the row names the larger one.
    #[test]
    fn the_larger_of_the_force_error_and_the_unstable_mode_is_the_reason() {
        let reason = |force_error, unstable_mode| {
            let mut bar = StoppingBar {
                total: Some(6.7e-4),
                force_error: Some(force_error),
                unstable_mode: Some(unstable_mode),
                ..StoppingBar::default()
            };
            bar.compare(1e-4, Some(RateFormula::Gaussian), "ok");
            assert_eq!((bar.total, bar.target_met), (Some(6.7e-4), Some(false)));
            bar.above_target.expect("a reason")
        };

        let forces = reason(3.2e-4, 2.6e-4);
        assert!(forces.contains("derivatives of the energy"), "{forces}");
        assert!(forces.contains("error of 3.2e-4"), "{forces}");
        assert!(!forces.contains("unstable mode"), "{forces}");

        let mode = reason(2.6e-4, 3.2e-4);
        assert!(mode.contains("unstable mode responds"), "{mode}");
        assert!(mode.contains("error of 3.2e-4"), "{mode}");
        assert!(!mode.contains("derivatives of the energy"), "{mode}");
    }

    /// The part of the orbit's unstable mode is added after the target was checked. Where
    /// it takes the bar above the target, the row keeps its rate and says why.
    #[test]
    fn a_rate_above_the_target_for_the_unstable_mode_is_kept_and_says_so() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                schema_version = 1
                temperatures = [50.0]
                uniform = false
                [system]
                name = "Eckart"
                [pes]
                kind = "eckart"
                opacity = 12.0
                crossover_temperature = 300.0
            "#,
        )
        .expect("config");
        let report = execute(&config, WorkflowCommand::Rate).expect("Eckart rate");
        let row = &report.results[0];
        let bar = &row.stopping_bar;
        let (total, unstable) = (
            bar.total.expect("a bar"),
            bar.unstable_mode.expect("a part"),
        );
        assert!(row.status == UNCERTAIN && row.ln_kappa.is_some());
        assert!(total > 1.0e-4 && total - unstable <= 1.0e-4, "{bar:?}");
        assert_eq!(bar.target_met, Some(false));
        let reason = bar.above_target.as_deref().expect("a reason");
        assert!(reason.contains("unstable mode"), "{reason}");
    }
}
