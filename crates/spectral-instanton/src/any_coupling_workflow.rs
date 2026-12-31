//! The `any-coupling` command: rates of a one-coordinate model at any coupling.
//!
//! Every row has the rate of [`crate::nonadiabatic_generalized`] next to the exact rate of the
//! same model. For the biased model, whose wells have no end, that is the rate of an open product.
//! The solver reports how well its equations are solved, and not how far its theory is from
//! the exact rate, so the report always has a reference.

use std::fs;
use std::path::Path;
use std::time::Instant;

use rgsafemath_core::{exp_certified, expm1_certified, ln_certified};
use serde::{Deserialize, Serialize};

use crate::error::SiError;
use crate::nonadiabatic_generalized::{
    any_coupling_na_rate, biased_decay_width_rate, biased_golden_rule_rate_zr,
    exact_predissociation_rate, exact_two_channel_flux_side_rate,
    exact_two_channel_scattering_rate, golden_rule_analytic_rate_zr, low_barrier_rate,
    predissociation_width_rate, projected_two_channel_flux_side_rate, BiasedDoubleHarmonic,
    BoundCurve, ExactFluxSideOptions, ExactFluxSideRate, ExactScatteringOptions,
    GeneralizedLobattoOptions, GeneralizedNaModel, GeneralizedNaRate, GeneralizedNaRefusal,
    DecayWidthRate, LowBarrier, LowBarrierRate, Predissociation, ProjectedFluxSideRate, RateWay,
    RepulsiveCurve, ZarotiadisDoubleHarmonic, CLEAR_OF_CROSSOVER, LARGEST_DRIFT,
    LEAST_ENERGY_RATIO,
};
use crate::workflow::{
    optional, provenance, refusal_kind, resolve_path, write_text, OutputConfig, OutputFormat,
    Provenance, Refusal,
};

/// Statement of the range of the method that every report carries.
const VALIDITY: &str = "one coordinate, with a barrier left on the lower adiabatic surface; \
    close to the crossover temperature the rate is up to 30 % too large; over a barrier below \
    2 k_B T the levels of a reactant leave within a few vibrations, and the rate depends on how \
    they are counted, which is in rate_error except between two equal wells, whose rate is \
    that of a reactant in thermal equilibrium; rate_error estimates \
    the whole error and is no bound, so compare the rate with the exact or the projected rate \
    of the row, and with the golden rule where a biased model has neither";

/// What the two exact rates of a report are, and which one is the reference of the solver.
/// They differ in what the product does. An instanton rate has a reactant in thermal
/// equilibrium that decays and does not come back, as the open product has.
const CONVENTIONS: &str = "compare an instanton rate, such as rate_zr, with projected_rate_zr \
    where a row has it, and with exact_rate_zr elsewhere, where the two agree. exact_rate_zr \
    is the rate of the model as it is, where levels below the asymptotes tunnel back and \
    forth for ever, so at strong coupling and low temperature it depends on the time at which \
    it is read. projected_rate_zr is the rate of an open product, which never returns: both \
    diabatic potentials are constant beyond product_end, the product minimum of the lower \
    adiabatic surface, and the levels of the reactant below the asymptotes are part of the rate. \
    biased-harmonic has only this one, and for a negative bias it is the rate of the reverse \
    reaction times exp(beta bias), so product_end is on the side of the reactant. For \
    predissociation exact_rate_zr is the thermal sum over the decay widths of the levels, which \
    depends on no time, and flux_side_rate_zr is too small where the levels are wide";

/// Relative numerical error of the scattering rate. Its largest change with twice the
/// sectors was 2e-4, for wells at 2.3 to 6 and `beta` from 1.5 to 12 in units with
/// `hbar = m = omega = 1`.
const SCATTERING_ERROR: f64 = 2e-4;

/// Magnitude of [`GeneralizedNaRate::next_order`] above which a row has a warning.
const LARGE_NEXT_ORDER: f64 = 0.2;

/// Relative change of the rate to another dividing surface above which a row has a warning.
const LARGE_SURFACE_CHANGE: f64 = 0.1;

/// [`GeneralizedNaRate::growth_error`] above which a row has a warning.
const LARGE_GROWTH_ERROR: f64 = 0.2;

/// [`GeneralizedNaRate::return_excess`] above which a row has a warning.
const LARGE_RETURN_EXCESS: f64 = 0.05;

/// Logarithm of the growth from which a rate over a low barrier is that of the transmission.
const LEAST_GROWTH: f64 = 0.05;

/// Difference of the two counts of the wide levels, in the logarithm of the rate, up to which the
/// sum over the levels of a biased well can stand over a low barrier.
const LARGEST_COUNT_RANGE: f64 = 0.5;

/// Largest part of the error of the transmission that the sum over these levels can have then.
const CLEARLY_SMALLER: f64 = 0.8;

/// Factor to the transmission over a low barrier from which another rate has failed.
const FAILED: f64 = 3.0;

/// `rate_error` of a rate over a low barrier above which the row is only `approximate`.
const LARGE_ERROR: f64 = 0.5;

fn schema_version() -> u32 {
    1
}

fn one() -> f64 {
    1.0
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnyCouplingConfig {
    #[serde(default = "schema_version")]
    pub schema_version: u32,
    pub system: AnyCouplingSystem,
    pub model: OneCoordinateModel,
    /// Inverse temperatures `1 / (k_B T)` in the inverse energy unit of the model.
    pub betas: Vec<f64>,
    /// Diabatic couplings in the energy unit of the model.
    pub couplings: Vec<f64>,
    #[serde(default)]
    pub solver: SolverConfig,
    #[serde(default)]
    pub exact: ExactConfig,
    #[serde(default)]
    pub output: Option<OutputConfig>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnyCouplingSystem {
    pub name: String,
}

/// All numbers are in one consistent set of units, which the report keeps.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum OneCoordinateModel {
    /// Two harmonic wells at `-x0` and `x0`, flat behind their minima.
    DoubleHarmonic {
        x0: f64,
        #[serde(default = "one")]
        omega: f64,
        #[serde(default = "one")]
        mass: f64,
        #[serde(default = "one")]
        hbar: f64,
    },
    /// Two harmonic wells at `-x0` and `x0` without an end, the product lower by `bias`.
    BiasedHarmonic {
        x0: f64,
        bias: f64,
        #[serde(default = "one")]
        omega: f64,
        #[serde(default = "one")]
        mass: f64,
        #[serde(default = "one")]
        hbar: f64,
    },
    /// A bound state that crosses a repulsive one, along the length of a bond.
    Predissociation {
        mass: f64,
        #[serde(default = "one")]
        hbar: f64,
        bound: BoundState,
        repulsive: RepulsiveState,
    },
}

/// `D - D (1 + a y + b y^2) exp(-a y)` with `y = r - position`.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundState {
    /// `D`.
    pub depth: f64,
    pub position: f64,
    /// `a`.
    pub steepness: f64,
    /// `b`.
    #[serde(default)]
    pub quadratic: f64,
}

/// `asymptote + height exp(-a y + b y^2)` with `y = r - position`.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepulsiveState {
    pub asymptote: f64,
    pub height: f64,
    pub position: f64,
    /// `a`.
    pub steepness: f64,
    /// `b`.
    #[serde(default)]
    pub quadratic: f64,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    /// Fixed position of the dividing surface. The solver searches for the best one
    /// without it.
    pub surface_position: Option<f64>,
    /// Largest number of Newton steps for one path, the default of the solver without it.
    pub newton_steps: Option<usize>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExactConfig {
    /// Time at which the flux-side and the projected rate are read, `10 / omega` without it.
    pub time: Option<f64>,
}

impl ExactConfig {
    fn options(&self, omega: f64) -> ExactFluxSideOptions {
        self.time
            .map_or_else(ExactFluxSideOptions::default, |time| {
                ExactFluxSideOptions::at_time(time * omega)
            })
    }
}

/// The model at one inverse temperature.
enum Model {
    Wells(ZarotiadisDoubleHarmonic),
    Biased(BiasedDoubleHarmonic),
    Bond(Predissociation),
}

impl Model {
    fn states(&self) -> &dyn GeneralizedNaModel {
        match self {
            Self::Wells(model) => model,
            Self::Biased(model) => model,
            Self::Bond(model) => model,
        }
    }
}

impl OneCoordinateModel {
    fn kind(&self) -> &'static str {
        match self {
            Self::DoubleHarmonic { .. } => "double-harmonic",
            Self::BiasedHarmonic { .. } => "biased-harmonic",
            Self::Predissociation { .. } => "predissociation",
        }
    }

    fn at(&self, beta: f64) -> Result<Model, SiError> {
        match *self {
            Self::DoubleHarmonic {
                x0,
                omega,
                mass,
                hbar,
            } => {
                check_wells([x0, omega, mass, hbar])?;
                Ok(Model::Wells(ZarotiadisDoubleHarmonic {
                    hbar,
                    mass,
                    omega,
                    x0,
                    beta,
                }))
            }
            Self::BiasedHarmonic {
                x0,
                bias,
                omega,
                mass,
                hbar,
            } => {
                check_wells([x0, omega, mass, hbar])?;
                if !bias.is_finite() {
                    return Err(SiError::value("model.bias must be finite"));
                }
                Ok(Model::Biased(BiasedDoubleHarmonic {
                    hbar,
                    mass,
                    omega,
                    x0,
                    bias,
                }))
            }
            Self::Predissociation {
                mass,
                hbar,
                bound,
                repulsive,
            } => {
                let bound = BoundCurve {
                    depth: bound.depth,
                    position: bound.position,
                    steepness: bound.steepness,
                    quadratic: bound.quadratic,
                };
                let repulsive = RepulsiveCurve {
                    asymptote: repulsive.asymptote,
                    height: repulsive.height,
                    position: repulsive.position,
                    steepness: repulsive.steepness,
                    quadratic: repulsive.quadratic,
                };
                Predissociation::new(mass, hbar, bound, repulsive).map(Model::Bond)
            }
        }
    }
}

/// Check `x0`, `omega`, `mass` and `hbar` of a model with two wells.
fn check_wells(sizes: [f64; 4]) -> Result<(), SiError> {
    if sizes.into_iter().all(positive) {
        Ok(())
    } else {
        Err(SiError::value(
            "model.x0, model.omega, model.mass and model.hbar must be positive and finite",
        ))
    }
}

impl SolverConfig {
    fn options(&self) -> GeneralizedLobattoOptions {
        let default = GeneralizedLobattoOptions::default();
        GeneralizedLobattoOptions {
            xa_grid: self.surface_position.into_iter().collect(),
            refine_xa: self.surface_position.is_none(),
            max_newton_iters: self.newton_steps.unwrap_or(default.max_newton_iters),
            ..default
        }
    }
}

impl AnyCouplingConfig {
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
        for (name, values) in [("betas", &config.betas), ("couplings", &config.couplings)] {
            if values.is_empty() || !values.iter().copied().all(positive) {
                return Err(SiError::value(format!(
                    "{name} must contain positive finite values"
                )));
            }
        }
        config.model.at(1.0)?;
        let position = config.solver.surface_position;
        if position.is_some_and(|x| !(x.is_finite() && x >= 0.0)) {
            return Err(SiError::value(
                "solver.surface_position must be finite and not negative",
            ));
        }
        if !config.exact.time.is_none_or(positive) {
            return Err(SiError::value("exact.time must be positive and finite"));
        }
        if config.exact.time.is_some()
            && matches!(config.model, OneCoordinateModel::BiasedHarmonic { .. })
        {
            return Err(SiError::value(
                "exact.time has no use with the model biased-harmonic, whose exact rate has no time",
            ));
        }
        if config.solver.newton_steps == Some(0) {
            return Err(SiError::value("solver.newton_steps must be at least 1"));
        }
        let base = path.parent().unwrap_or_else(|| Path::new("."));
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
}

#[derive(Clone, Debug, Serialize)]
pub struct AnyCouplingReport {
    pub schema_version: u32,
    pub command: &'static str,
    pub validity: &'static str,
    pub conventions: &'static str,
    pub system: String,
    pub model: &'static str,
    pub provenance: Provenance,
    pub results: Vec<AnyCouplingRecord>,
}

/// One inverse temperature and one coupling. Every rate is `k Z_R`, the rate times the
/// reactant partition function, in the inverse time unit of the model. The numbers of the
/// solver are absent from a refused row; those of the exact rates stay.
#[derive(Clone, Debug, Serialize)]
pub struct AnyCouplingRecord {
    pub beta: f64,
    pub coupling: f64,
    /// `ok`, `refused`, or `approximate` for the best rate over a low barrier when its error is
    /// more than half of it. When the transmission and the other rate differ by more than both
    /// errors, the error reaches from one to the other.
    pub status: &'static str,
    pub rate_zr: Option<f64>,
    /// Where `rate_zr` is from: a `path`, the golden rule times its `growth`, the sum over the
    /// `levels` of the reactant, or the `transmission` through a barrier below `2 k_B T`. The
    /// fields about the surface and its path are absent for the last one.
    pub rate_method: Option<&'static str>,
    /// Growth of the rate beyond the second order in the coupling, when `rate_zr` is the golden
    /// rule times this. The fields about the surface and its path are those of the golden rule
    /// then. Absent for the rate of a surface at the coupling of the row.
    pub growth: Option<f64>,
    /// Number of levels of the reactant with an equal share that would give `rate_zr`, when it is
    /// the sum over their decays. The fields about the surface and its path are then those of the
    /// rate that this one replaces, and absent when no path has one.
    pub levels: Option<f64>,
    /// Relative change that is already in `rate_zr`, from the sum over the paths towards the
    /// golden rule with its next order. Absent unless the coupling is weak and no path with two
    /// nuclear flux operators matters.
    pub correction: Option<f64>,
    pub exact_rate_zr: Option<f64>,
    pub ratio_to_exact: Option<f64>,
    /// Estimated relative error of `rate_zr` against the exact rate: the sum of
    /// `surface_error`, `time_error`, `theory_error` and `numerical_error`. It is no bound.
    pub rate_error: Option<f64>,
    /// Part of the error from the choice of the dividing surface, and where `correction` is not
    /// zero the difference that this leaves. Close to the limits of the growth it is at
    /// least the difference to the rate without it, or with it. Absent without another surface to
    /// compare with.
    pub surface_error: Option<f64>,
    /// Part of the error from the integral over time: the size of `next_order` up to 0.2, or
    /// that of `return_excess` when it is larger. Where `correction` is not zero it is half of
    /// what this has for it.
    pub time_error: Option<f64>,
    /// Part of the error from the expansion around the paths.
    pub theory_error: Option<f64>,
    /// Only the numerical part of the error: the relative change of the rate at the last
    /// refinement of the mesh.
    pub numerical_error: Option<f64>,
    /// Largest relative change of the rate when a distant surface moves further out. Absent
    /// for a surface near the crossing.
    pub position_error: Option<f64>,
    /// Number of branches without a value at the surface: none for every rate, and the
    /// branches that are in the way for an `unresolved` row. Absent for other refusals.
    pub unresolved_branches: Option<usize>,
    /// Estimated relative error of `exact_rate_zr`.
    pub exact_error: Option<f64>,
    /// Which of the exact rates `exact_rate_zr` is.
    pub exact_method: Option<&'static str>,
    /// Exact rate of the model with an open product, in rows where the levels below the
    /// asymptotes can matter, and in all rows of the biased model.
    pub projected_rate_zr: Option<f64>,
    /// `rate_zr` over `projected_rate_zr`.
    pub ratio_to_projected: Option<f64>,
    /// Estimated relative error of `projected_rate_zr`.
    pub projected_error: Option<f64>,
    /// Position beyond which the potentials of the open product are constant.
    pub product_end: Option<f64>,
    pub scattering_rate_zr: Option<f64>,
    pub flux_side_rate_zr: Option<f64>,
    pub flux_side_plateau_error: Option<f64>,
    /// Certified bound of the relative rounding error of `flux_side_rate_zr`.
    pub flux_side_rounding_error: Option<f64>,
    /// Golden rule for harmonic wells without an end.
    pub golden_rule_rate_zr: Option<f64>,
    pub surface_position: Option<f64>,
    /// Share of the rate from paths with two nuclear flux operators.
    pub nuclear_share: Option<f64>,
    pub mixed_share: Option<f64>,
    pub electronic_share: Option<f64>,
    /// Absent also when no path with two nuclear flux operators matters.
    pub action_margin: Option<f64>,
    /// Estimated relative change of the rate by what the expansion around the paths leaves
    /// out. It is not in `rate_zr`. Absent also when it is unknown.
    pub expansion_change: Option<f64>,
    /// Energy of the main path above the reactant minimum over the zero-point energy there.
    pub energy_ratio: Option<f64>,
    /// The same energy above the lowest product potential behind the crossing.
    pub product_energy_ratio: Option<f64>,
    /// Next order of the integral over time, relative to the rate. It is not in `rate_zr`.
    pub next_order: Option<f64>,
    /// Part of the rate that its integral over one period of two closed wells does not have.
    /// Absent when a well is open.
    pub return_excess: Option<f64>,
    /// Why the rate may be wrong although it is not refused.
    pub warning: Option<String>,
    pub elements_per_panel: Option<usize>,
    pub potential_evaluations: Option<usize>,
    pub refusal: Option<Refusal>,
    /// Why there is no `exact_rate_zr`.
    pub exact_refusal: Option<Refusal>,
    /// Why there is no `projected_rate_zr` in a row where these levels can matter.
    pub projected_refusal: Option<Refusal>,
    pub scattering_refusal: Option<Refusal>,
    pub flux_side_refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

fn refusal(error: &SiError) -> Refusal {
    Refusal {
        kind: refusal_kind(error).to_string(),
        reason: error.to_string(),
    }
}

fn solver_refusal(refused: &GeneralizedNaRefusal) -> Refusal {
    let kind = match refused {
        GeneralizedNaRefusal::Invalid(error) => return refusal(error),
        GeneralizedNaRefusal::NoRate { .. } => "no-path",
        GeneralizedNaRefusal::NoMaximum { .. } => "no-maximum",
        GeneralizedNaRefusal::Anharmonic { .. } => "anharmonic",
        GeneralizedNaRefusal::ImaginaryTime { .. } => "imaginary-time",
        GeneralizedNaRefusal::NoDecay { .. } => "no-decay",
        GeneralizedNaRefusal::TimeIntegral { .. } => "time-integral",
        GeneralizedNaRefusal::TimeSpread { .. } => "time-spread",
        GeneralizedNaRefusal::StrongCoupling { .. } => "strong-coupling",
        GeneralizedNaRefusal::StrongLevels { .. } => "strong-levels",
        GeneralizedNaRefusal::Cancelled { .. } => "cancelled",
        GeneralizedNaRefusal::Mesh { .. } => "mesh",
        GeneralizedNaRefusal::Unresolved { .. } => "unresolved",
    };
    Refusal {
        kind: kind.to_string(),
        reason: refused.to_string(),
    }
}

/// The more certain one of the two exact rates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Exact {
    method: &'static str,
    rate_zr: f64,
    error: f64,
}

/// Exact rate of the model with an open product.
struct Projected {
    rate_zr: f64,
    error: f64,
    product_end: f64,
}

impl From<ProjectedFluxSideRate> for Projected {
    fn from(found: ProjectedFluxSideRate) -> Self {
        Self {
            rate_zr: found.rate_zr,
            error: found.error(),
            product_end: found.freeze,
        }
    }
}

impl From<DecayWidthRate> for Projected {
    fn from(found: DecayWidthRate) -> Self {
        Self {
            rate_zr: found.rate_zr,
            error: found.error(),
            product_end: found.end,
        }
    }
}

/// `beta` times the depth of the lower adiabatic surface below the asymptotes.
///
/// With `k = m omega^2`, its minimum lies between the wells and the crossing, at
/// `x^2 = x0^2 - (Delta / (k x0))^2`. From `Delta = k x0^2` on, it is at the crossing.
fn depth_below_asymptotes(model: &ZarotiadisDoubleHarmonic, delta: f64) -> f64 {
    let turn = model.mass * model.omega * model.omega * model.x0 * model.x0;
    let depth = if delta < turn {
        0.5 * delta * (delta / turn)
    } else {
        delta - 0.5 * turn
    };
    model.beta * depth
}

/// Choose between the two exact rates by their errors.
///
/// The scattering rate has no energies below the asymptotes. The reaction probability
/// falls towards low energies, so the missing part is at most about `exp(beta D) - 1` of
/// the rate, where `D` is the depth of the lower adiabatic surface. The flux-side rate
/// has all energies, but there is none below its rounding limit. It counts when it lies
/// between the scattering rate and the largest value that the missing energies allow.
///
/// The solver has a well in thermal equilibrium, with the energies below the asymptotes.
/// A scattering rate that may miss more than [`LARGEST_DRIFT`] of itself is therefore no
/// exact rate of the row, and there may be none.
fn exact(
    depth: f64,
    scattering: f64,
    flux_side: Result<&ExactFluxSideRate, &SiError>,
) -> Result<Exact, SiError> {
    let scattering_rate = Exact {
        method: "scattering",
        rate_zr: scattering,
        error: scattering_error(depth),
    };
    if let Ok(found) = flux_side {
        let ratio = found.rate_zr / scattering;
        let error = flux_side_error(found, scattering);
        if error < scattering_rate.error.min(LARGEST_DRIFT)
            && ratio <= exp_certified(depth) * (1.0 + error)
        {
            return Ok(Exact {
                method: "flux-side",
                rate_zr: found.rate_zr,
                error,
            });
        }
    }
    if scattering_rate.error <= LARGEST_DRIFT {
        return Ok(scattering_rate);
    }
    let reason = match flux_side {
        Ok(found) => {
            let error = flux_side_error(found, scattering);
            if error < LARGEST_DRIFT {
                format!(
                    "the flux-side rate {:.2e} is above {:.2e}, the largest one that the \
                     energies below the asymptotes allow",
                    found.rate_zr,
                    scattering * exp_certified(depth)
                )
            } else {
                format!(
                    "the flux-side rate {:.2e} has an error of {:.0} %, with the distance to \
                     the scattering rate {scattering:.2e}",
                    found.rate_zr,
                    100.0 * error
                )
            }
        }
        Err(error) => error.to_string(),
    };
    Err(SiError::runtime(format!(
        "{reason}; the scattering rate is no substitute, because the energies below the \
         asymptotes, which it does not have, may add {:.1e} times its value",
        scattering_rate.error
    )))
}

/// Error of the scattering rate as a rate with all energies.
fn scattering_error(depth: f64) -> f64 {
    expm1_certified(depth) + SCATTERING_ERROR
}

/// All the energies give at least the scattering rate. A smaller flux-side rate misses
/// slow particles that have not yet crossed, and the plateau alone does not show how many.
fn flux_side_error(found: &ExactFluxSideRate, scattering: f64) -> f64 {
    let missing = scattering / found.rate_zr - 1.0;
    found.plateau_error.max(missing) + found.rounding_error
}

/// The exact rates of a model.
struct References {
    exact: Option<Exact>,
    exact_refusal: Option<Refusal>,
    scattering: Option<Result<f64, SiError>>,
    flux_side: Result<ExactFluxSideRate, SiError>,
    golden_rule: Option<f64>,
    projected: Option<Result<Projected, SiError>>,
}

impl References {
    fn new(model: &Model, beta: f64, delta: f64, config: &ExactConfig) -> Self {
        match model {
            Model::Wells(model) => {
                let opts = config.options(model.omega);
                let scattering = exact_two_channel_scattering_rate(
                    model,
                    delta,
                    &ExactScatteringOptions::default(),
                );
                let flux_side = exact_two_channel_flux_side_rate(model, delta, &opts);
                let depth = depth_below_asymptotes(model, delta);
                let chosen = scattering
                    .as_ref()
                    .map(|&rate| exact(depth, rate, flux_side.as_ref()));
                let settled = matches!(chosen, Ok(Ok(_)));
                Self {
                    projected: (!settled || scattering_error(depth) > LARGEST_DRIFT)
                        .then(|| projected_two_channel_flux_side_rate(model, delta, &opts))
                        .map(|found| found.map(Projected::from)),
                    exact_refusal: match &chosen {
                        Ok(Ok(_)) => None,
                        Ok(Err(error)) => Some(refusal(error)),
                        Err(error) => Some(refusal(error)),
                    },
                    exact: chosen.ok().and_then(Result::ok),
                    scattering: Some(scattering),
                    flux_side,
                    golden_rule: Some(golden_rule_analytic_rate_zr(model, delta)),
                }
            }
            Model::Biased(model) => {
                let no_rate = SiError::value(
                    "the wells of biased-harmonic have no end, so its exact rate is that of an \
                     open product, projected_rate_zr",
                );
                Self {
                    exact: None,
                    exact_refusal: Some(refusal(&no_rate)),
                    scattering: None,
                    flux_side: Err(no_rate),
                    golden_rule: Some(biased_golden_rule_rate_zr(model, beta, delta)),
                    projected: Some(
                        biased_decay_width_rate(model, beta, delta).map(Projected::from),
                    ),
                }
            }
            Model::Bond(model) => {
                let curvature = model.v0_jet(model.x_reactant_guess()).2;
                let opts = ExactFluxSideOptions {
                    surface: ExactFluxSideOptions::for_a_bound_state().surface,
                    ..config.options((curvature / model.mass()).sqrt())
                };
                let flux_side = exact_predissociation_rate(model, beta, delta, &opts);
                let widths = predissociation_width_rate(model, beta, delta);
                Self {
                    exact: widths.as_ref().ok().map(|found| Exact {
                        method: "decay-widths",
                        rate_zr: found.rate_zr,
                        error: found.error(),
                    }),
                    exact_refusal: widths.as_ref().err().map(refusal),
                    scattering: None,
                    flux_side,
                    golden_rule: None,
                    projected: None,
                }
            }
        }
    }
}

/// The other models have a second exact rate, or say in `projected_refusal` why not.
const NO_EXACT_RATE: &str =
    "there is no exact rate to compare this rate with, for the reason in exact_refusal";

fn warning(rate: &GeneralizedNaRate, rate_error: f64, golden_rule: Option<f64>) -> Option<String> {
    let excess = rate.return_excess.filter(|&x| x > LARGE_RETURN_EXCESS);
    // A sum over levels has no error from the energy of a path.
    let energies = rate.energy_ratio.zip(rate.product_energy_ratio);
    let energies = energies.filter(|_| rate.levels.is_none());
    // With less energy the rate can be too small although the next order is negative.
    let clear = energies.is_some_and(|(r, p)| r.min(p) >= LEAST_ENERGY_RATIO);
    let surplus = rate.next_order.filter(|_| clear).map_or(0.0, |size| -size);
    let change = rate
        .surface_change
        .filter(|change| change.abs() > LARGE_SURFACE_CHANGE);
    let too_large = change.is_some_and(|change| change < 0.0);
    let low = |&(reactant, product): &(f64, f64)| {
        reactant.max(product) < LEAST_ENERGY_RATIO
            && rate.action_margin >= CLEAR_OF_CROSSOVER
            && !too_large
            && excess.is_none()
    };
    let low_energy = energies.filter(low).map(|(reactant, product)| {
        format!(
            "the energy of the path is {reactant:.2} times the zero-point energy above the \
             reactant and {product:.2} times above the product, and with both below \
             {LEAST_ENERGY_RATIO} the rate is 0.55 to 1.4 times the exact one"
        )
    });
    let large_order = rate.next_order.filter(|t| t.abs() > LARGE_NEXT_ORDER);
    let large_order = large_order.map(|size| {
        let too_large = if surplus > 0.0 {
            ", so it is too large by about this part"
        } else {
            ""
        };
        format!(
            "the next order of the integral over time is {:+.0} % of the rate{too_large}",
            100.0 * size
        )
    });
    let surface = change.map(|change| {
        format!(
            "the rate depends on the choice of the dividing surface: another one that holds \
             too gives a rate that is {:.0} % {}, so this rate may be too {}",
            100.0 * change.abs(),
            if too_large { "smaller" } else { "larger" },
            if too_large { "large" } else { "small" },
        )
    });
    // Beside a sum over levels the difference is the error of the path. It is in `rate_error`.
    let other = rate
        .other_change
        .filter(|change| rate.levels.is_none() && change.abs() > LARGE_SURFACE_CHANGE);
    let other = other.map(|change| {
        let way = match rate.other_way {
            Some(RateWay::Levels) => "the sum over the levels of the reactant",
            Some(RateWay::Growth) => "the golden rule times its growth with the coupling",
            _ => "a dividing surface at this coupling",
        };
        format!(
            "{way} gives a rate that is {:.0} % {}, and the row is close to where the two change \
             places",
            100.0 * change.abs(),
            if change < 0.0 { "smaller" } else { "larger" },
        )
    });
    let growth = rate
        .growth_error
        .filter(|&error| error > LARGE_GROWTH_ERROR);
    let counts = rate.other_counts.filter(|counts| {
        let largest = counts[0].abs().max(counts[1]);
        depends_on_the_count(rate, rate_error) || growth.is_some_and(|error| largest > 0.5 * error)
    });
    let counted = counts.map(|[fewer, more]| {
        format!(
            "the reactant leaves some of its levels within about one vibration, and the rate \
             depends on how these decays are counted: other ways to count give {:.0} % less to \
             {:.0} % more, {}",
            -100.0 * fewer.exp_m1(),
            100.0 * more.exp_m1(),
            if depends_on_the_count(rate, rate_error) {
                "a range wider than rate_error"
            } else {
                "a range that rate_error holds"
            }
        )
    });
    let growth = growth.filter(|_| counted.is_none()).map(|error| {
        format!(
            "the coupling leaves only a low barrier or makes the rate many times larger, and its \
             growth with the coupling is uncertain by about {:.0} %",
            100.0 * error
        )
    });
    // The golden rule has the same error where the two agree. Elsewhere it can be too small.
    let same = |excess: f64| {
        golden_rule.is_some_and(|golden| (golden / rate.rate_zr - 1.0).abs() < 0.5 * excess)
    };
    let excess = excess.filter(|_| surplus <= LARGE_NEXT_ORDER);
    let comes_back =
        excess.map(|excess| {
            format!(
            "about {:.0} % of the rate is not in its integral over one period of the two closed \
             wells, so it is too large{}",
            100.0 * excess,
            if same(excess) { ", and the golden rule with it" } else { "" }
        )
        });
    let warnings: Vec<_> = [
        other,
        counted,
        growth,
        surface,
        comes_back,
        low_energy,
        large_order,
    ]
    .into_iter()
    .flatten()
    .collect();
    (!warnings.is_empty()).then(|| warnings.join("; "))
}

/// Whether the ways to count the decays of wide levels differ by more than the error of the rate.
fn depends_on_the_count(rate: &GeneralizedNaRate, rate_error: f64) -> bool {
    (rate.other_counts).is_some_and(|[fewer, more]| more - fewer > rate_error)
}

fn rate_method(rate: &GeneralizedNaRate) -> &'static str {
    if rate.levels.is_some() {
        "levels"
    } else if rate.growth.is_some() {
        "growth"
    } else {
        "path"
    }
}

fn unresolved_branches(found: &Result<GeneralizedNaRate, GeneralizedNaRefusal>) -> Option<usize> {
    let refused = match found.as_ref().map_err(GeneralizedNaRefusal::of_the_path) {
        Ok(rate) if rate.path_refusal.is_some() => return None,
        Ok(rate) => &rate.refused,
        Err(GeneralizedNaRefusal::Unresolved { refused, .. }) => refused,
        Err(_) => return None,
    };
    Some(refused.iter().map(|branch| branch.multiplicity).sum())
}

/// What a barrier below `2 k_B T` changes in a row.
#[derive(Default)]
struct OverLowBarrier {
    /// The rate from the transmission where it takes the place of the other one.
    taken: Option<LowBarrierRate>,
    /// The rate that is not taken over the one that is, when they differ by more than both errors.
    other_ratio: Option<f64>,
    /// Least error of `ln(rate_zr)`, by the distance of the two rates.
    distance: Option<f64>,
    /// Why the row has no rate.
    refusal: Option<Refusal>,
}

/// The transmission has every order of the coupling, and the other rates start from the golden
/// rule and lose their precision without a sign of it. So a row takes the transmission where the
/// higher orders change the golden rule by more than [`LEAST_GROWTH`]. Elsewhere it takes the rate
/// with the smaller error, and this error is at least the distance of both rates. So it is where
/// the two differ by more than both errors, except for a rate more than [`FAILED`] times off the
/// transmission. No reactant behind so low a barrier has such a rate. A dividing
/// surface at a given place keeps its own rate.
///
/// The levels of a biased well have every order of the coupling too. Their sum has the row at any
/// growth where its error is at most [`CLEARLY_SMALLER`] of the other one and the ways to count its
/// wide levels differ by at most [`LARGEST_COUNT_RANGE`]. For bonds the sum was no better than the
/// transmission, and between equal wells no level is emptied.
///
/// Without a barrier a rate of the solver stays too: where the states cross close to the minimum
/// of the reactant, a coupling far below `k_B T` removes the barrier, and the golden rule holds.
fn over_a_low_barrier(
    model: &Model,
    beta: f64,
    delta: f64,
    options: &GeneralizedLobattoOptions,
    found: &Result<GeneralizedNaRate, GeneralizedNaRefusal>,
) -> OverLowBarrier {
    let refused = found.as_ref().err();
    let without = |refusal| OverLowBarrier {
        refusal,
        ..OverLowBarrier::default()
    };
    if !options.xa_grid.is_empty() || matches!(refused, Some(GeneralizedNaRefusal::Invalid(_))) {
        return without(refused.map(solver_refusal));
    }
    let low = match low_barrier_rate(model.states(), beta, delta) {
        Ok(LowBarrier::Rate(low)) => low,
        Ok(LowBarrier::High(_)) => return without(refused.map(solver_refusal)),
        Ok(LowBarrier::Absent) => {
            return without(refused.map(|_| {
                Refusal {
                    kind: "no-barrier".to_string(),
                    reason:
                        "the coupling leaves no barrier on the lower adiabatic surface, so the \
                         reactant is no state with a rate constant. A smaller coupling has one"
                            .to_string(),
                }
            }))
        }
        Err(error) => {
            return without(refused.map(|refused| {
                let refusal = solver_refusal(refused);
                let reason = format!(
                    "{}. No transmission over the low barrier: {error}",
                    refusal.reason
                );
                Refusal { reason, ..refusal }
            }))
        }
    };
    let Ok(rate) = found else {
        return OverLowBarrier {
            taken: Some(low),
            ..OverLowBarrier::default()
        };
    };
    let ratio = low.rate_zr / rate.rate_zr;
    let apart = ln_certified(ratio).abs() > low.error() + rate.relative_error();
    let strong = (rate.growth).is_some_and(|growth| ln_certified(growth).abs() > LEAST_GROWTH);
    let counted = matches!(model, Model::Biased(_))
        && !low.equal_wells
        && rate.levels.is_some()
        && rate.relative_error() <= CLEARLY_SMALLER * low.error()
        && (rate.other_counts).is_some_and(|[fewer, more]| more - fewer <= LARGEST_COUNT_RANGE);
    let better = (strong && !counted) || low.error() < rate.relative_error();
    let failed = better && apart && ln_certified(ratio).abs() > ln_certified(FAILED);
    OverLowBarrier {
        taken: better.then_some(low),
        other_ratio: apart.then_some(if better { 1.0 / ratio } else { ratio }),
        distance: ((apart || !strong) && !failed).then(|| ln_certified(ratio).abs()),
        refusal: None,
    }
}

fn row(
    model: &Model,
    beta: f64,
    delta: f64,
    options: &GeneralizedLobattoOptions,
    exact_config: &ExactConfig,
) -> AnyCouplingRecord {
    let started = Instant::now();
    let found = any_coupling_na_rate(model.states(), beta, delta, options);
    let OverLowBarrier {
        taken: low,
        other_ratio,
        distance,
        refusal: no_rate,
    } = over_a_low_barrier(model, beta, delta, options, &found);
    let References {
        exact,
        exact_refusal,
        scattering,
        flux_side,
        golden_rule,
        projected,
    } = References::new(model, beta, delta, exact_config);
    let scattering = scattering.as_ref().map(Result::as_ref);
    let projected_rate = projected.as_ref().and_then(|rate| rate.as_ref().ok());
    let solved = found.as_ref().ok().filter(|_| low.is_none());
    let rate_zr = solved
        .map(|rate| rate.rate_zr)
        .or(low.map(|low| low.rate_zr));
    let rate_error = solved.map(GeneralizedNaRate::relative_error);
    let rate_error = rate_error.or(low.map(|low| low.error()));
    let rate_error = rate_error.map(|error| error.max(distance.unwrap_or(0.0)));
    let doubtful = (low.is_some() || distance.is_some())
        && rate_error.is_some_and(|error| error > LARGE_ERROR);
    let doubtful = doubtful
        || (solved.zip(rate_error)).is_some_and(|(rate, error)| depends_on_the_count(rate, error));
    let with_path = solved.filter(|rate| rate.path_refusal.is_none());
    let of_path = |value: fn(&GeneralizedNaRate) -> f64| {
        with_path.map(value).filter(|value| value.is_finite())
    };
    // Its formula has the same Gaussian without an end.
    let refused = match &found {
        Ok(rate) => rate.path_refusal.as_deref(),
        Err(refused) => Some(refused.of_the_path()),
    };
    let undamped = matches!(refused, Some(GeneralizedNaRefusal::NoDecay { .. }));
    AnyCouplingRecord {
        beta,
        coupling: delta,
        status: match rate_zr {
            Some(_) if doubtful => "approximate",
            Some(_) => "ok",
            None => "refused",
        },
        rate_zr,
        rate_method: solved.map(rate_method).or(low.map(|_| "transmission")),
        growth: solved.and_then(|rate| rate.growth),
        levels: solved.and_then(|rate| rate.levels),
        correction: solved.and_then(|rate| rate.correction),
        exact_rate_zr: exact.map(|exact| exact.rate_zr),
        ratio_to_exact: rate_zr.zip(exact).map(|(rate, exact)| rate / exact.rate_zr),
        rate_error,
        surface_error: solved.and_then(GeneralizedNaRate::surface_error),
        time_error: solved.map(|rate| rate.time_error),
        theory_error: solved
            .map(|rate| rate.theory_error)
            .or(low.map(|low| low.level_error + low.end_error)),
        numerical_error: solved
            .and_then(|rate| rate.mesh_error)
            .or(low.map(|low| low.numerical_error)),
        position_error: solved.and_then(|rate| rate.position_error),
        unresolved_branches: unresolved_branches(&found).filter(|_| low.is_none()),
        exact_error: exact.map(|exact| exact.error),
        exact_method: exact.map(|exact| exact.method),
        projected_rate_zr: projected_rate.map(|rate| rate.rate_zr),
        ratio_to_projected: rate_zr
            .zip(projected_rate)
            .map(|(rate, projected)| rate / projected.rate_zr),
        projected_error: projected_rate.map(|rate| rate.error),
        product_end: projected_rate.map(|rate| rate.product_end),
        scattering_rate_zr: scattering.and_then(Result::ok).copied(),
        flux_side_rate_zr: flux_side.as_ref().ok().map(|rate| rate.rate_zr),
        flux_side_plateau_error: flux_side.as_ref().ok().map(|rate| rate.plateau_error),
        flux_side_rounding_error: flux_side.as_ref().ok().map(|rate| rate.rounding_error),
        golden_rule_rate_zr: golden_rule.filter(|_| !undamped),
        surface_position: of_path(|rate| rate.x_alpha_star),
        nuclear_share: of_path(|rate| rate.frac_nn),
        mixed_share: of_path(|rate| rate.frac_ne_en),
        electronic_share: of_path(|rate| rate.frac_ee),
        action_margin: of_path(|rate| rate.action_margin),
        expansion_change: solved.and_then(|rate| rate.expansion_change),
        energy_ratio: solved.and_then(|rate| rate.energy_ratio),
        product_energy_ratio: solved.and_then(|rate| rate.product_energy_ratio),
        next_order: solved.and_then(|rate| rate.next_order),
        return_excess: solved.and_then(|rate| rate.return_excess),
        warning: {
            let own = (solved.zip(rate_error))
                .and_then(|(rate, error)| warning(rate, error, golden_rule));
            let differ = other_ratio.map(|ratio| {
                let other = match found.as_ref().ok().filter(|_| low.is_some()) {
                    Some(rate) if rate.levels.is_some() => "the sum over the levels",
                    Some(_) => "the path",
                    None => "the transmission over the low barrier",
                };
                let ratio = if (0.01..1e3).contains(&ratio) {
                    format!("{ratio:.2}")
                } else {
                    format!("{ratio:.0e}")
                };
                format!("{other} gives {ratio} times this rate, which is more than both errors")
            });
            let alone = rate_zr.is_some() && matches!(model, Model::Bond(_)) && exact.is_none();
            let alone = alone.then(|| NO_EXACT_RATE.to_string());
            let all: Vec<_> = own.into_iter().chain(differ).chain(alone).collect();
            (!all.is_empty()).then(|| all.join("; "))
        },
        elements_per_panel: with_path.map(|rate| rate.elems_per_panel),
        potential_evaluations: with_path.map(|rate| rate.pot_evals),
        refusal: no_rate,
        exact_refusal,
        projected_refusal: projected
            .as_ref()
            .and_then(|rate| rate.as_ref().err())
            .map(refusal),
        scattering_refusal: scattering.and_then(Result::err).map(refusal),
        flux_side_refusal: flux_side.as_ref().err().map(refusal),
        wall_seconds: started.elapsed().as_secs_f64(),
    }
}

/// # Errors
///
/// Parameters of the model outside their range.
pub fn execute(config: &AnyCouplingConfig) -> Result<AnyCouplingReport, SiError> {
    let options = config.solver.options();
    let mut results = Vec::with_capacity(config.betas.len() * config.couplings.len());
    for &beta in &config.betas {
        let model = config.model.at(beta)?;
        let rows = config.couplings.iter();
        results.extend(rows.map(|&delta| row(&model, beta, delta, &options, &config.exact)));
    }
    Ok(AnyCouplingReport {
        schema_version: 1,
        command: "any-coupling",
        validity: VALIDITY,
        conventions: CONVENTIONS,
        system: config.system.name.clone(),
        model: config.model.kind(),
        provenance: provenance(),
        results,
    })
}

const CSV_COLUMNS: [&str; 51] = [
    "system",
    "command",
    "model",
    "beta",
    "coupling",
    "status",
    "rate_zr",
    "rate_method",
    "growth",
    "levels",
    "correction",
    "exact_rate_zr",
    "ratio_to_exact",
    "rate_error",
    "surface_error",
    "time_error",
    "theory_error",
    "numerical_error",
    "position_error",
    "unresolved_branches",
    "exact_error",
    "exact_method",
    "projected_rate_zr",
    "ratio_to_projected",
    "projected_error",
    "product_end",
    "scattering_rate_zr",
    "flux_side_rate_zr",
    "flux_side_plateau_error",
    "flux_side_rounding_error",
    "golden_rule_rate_zr",
    "surface_position",
    "nuclear_share",
    "mixed_share",
    "electronic_share",
    "action_margin",
    "expansion_change",
    "energy_ratio",
    "product_energy_ratio",
    "next_order",
    "return_excess",
    "warning",
    "elements_per_panel",
    "potential_evaluations",
    "refusal_kind",
    "refusal_reason",
    "exact_refusal_reason",
    "projected_refusal_reason",
    "scattering_refusal_reason",
    "flux_side_refusal_reason",
    "git_sha",
];

fn render_csv(report: &AnyCouplingReport) -> Result<String, SiError> {
    let failed = |error: csv::Error| SiError::runtime(format!("serialize CSV: {error}"));
    let count = |value: Option<usize>| value.map(|n| n.to_string()).unwrap_or_default();
    let reason =
        |item: &Option<Refusal>| item.as_ref().map(|r| r.reason.clone()).unwrap_or_default();
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer.write_record(CSV_COLUMNS).map_err(failed)?;
    for row in &report.results {
        let cells: [String; CSV_COLUMNS.len()] = [
            report.system.clone(),
            report.command.to_string(),
            report.model.to_string(),
            row.beta.to_string(),
            row.coupling.to_string(),
            row.status.to_string(),
            optional(row.rate_zr),
            row.rate_method.unwrap_or_default().to_string(),
            optional(row.growth),
            optional(row.levels),
            optional(row.correction),
            optional(row.exact_rate_zr),
            optional(row.ratio_to_exact),
            optional(row.rate_error),
            optional(row.surface_error),
            optional(row.time_error),
            optional(row.theory_error),
            optional(row.numerical_error),
            optional(row.position_error),
            count(row.unresolved_branches),
            optional(row.exact_error),
            row.exact_method.unwrap_or_default().to_string(),
            optional(row.projected_rate_zr),
            optional(row.ratio_to_projected),
            optional(row.projected_error),
            optional(row.product_end),
            optional(row.scattering_rate_zr),
            optional(row.flux_side_rate_zr),
            optional(row.flux_side_plateau_error),
            optional(row.flux_side_rounding_error),
            optional(row.golden_rule_rate_zr),
            optional(row.surface_position),
            optional(row.nuclear_share),
            optional(row.mixed_share),
            optional(row.electronic_share),
            optional(row.action_margin),
            optional(row.expansion_change),
            optional(row.energy_ratio),
            optional(row.product_energy_ratio),
            optional(row.next_order),
            optional(row.return_excess),
            row.warning.clone().unwrap_or_default(),
            count(row.elements_per_panel),
            count(row.potential_evaluations),
            row.refusal
                .as_ref()
                .map(|r| r.kind.clone())
                .unwrap_or_default(),
            reason(&row.refusal),
            reason(&row.exact_refusal),
            reason(&row.projected_refusal),
            reason(&row.scattering_refusal),
            reason(&row.flux_side_refusal),
            report.provenance.git_sha.clone(),
        ];
        writer.write_record(&cells).map_err(failed)?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("finish CSV: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

/// Write the report to `path`, or to standard output without one.
pub fn write_or_print(
    report: &AnyCouplingReport,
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
    use crate::nonadiabatic_generalized::GeneralizedNaModel;

    #[test]
    fn the_depth_is_the_minimum_of_the_lower_adiabatic_surface() {
        let model = ZarotiadisDoubleHarmonic {
            hbar: 0.7,
            mass: 1.3,
            omega: 0.9,
            x0: 2.5,
            beta: 3.0,
        };
        for delta in [0.1, 1.0, 5.0, 9.0] {
            let lowest = (0..=100_000)
                .map(|i| {
                    let x = model.x0 * (i as f64 / 1e5 - 1.0);
                    let (a, b) = (model.v0_jet(x).0, model.v1_jet(x).0);
                    0.5 * (a + b) - (0.5 * (a - b)).hypot(delta)
                })
                .fold(f64::INFINITY, f64::min);
            let depth = depth_below_asymptotes(&model, delta);
            assert!(
                (depth + model.beta * lowest).abs() < 1e-6 * depth,
                "Delta = {delta}: {depth} against {}",
                -model.beta * lowest
            );
        }
    }

    fn flux_side(rate_zr: f64, plateau_error: f64) -> ExactFluxSideRate {
        ExactFluxSideRate {
            rate_zr,
            plateau_error,
            rounding_error: 0.001,
        }
    }

    #[test]
    fn the_flux_side_rate_counts_only_where_the_missing_energies_allow_it() {
        let chosen = |depth, found| exact(depth, 1.0, Ok(&found)).unwrap();
        assert_eq!(chosen(1.0, flux_side(1.1, 0.01)).method, "flux-side");
        assert_eq!(chosen(1.0, flux_side(1.1, 0.01)).error, 0.011);
        for (depth, found) in [
            (1e-9, flux_side(1.0, 0.002)),
            (0.1, flux_side(1.5, 0.002)),
            (0.2, flux_side(0.8, 0.1)),
            (0.2, flux_side(1.5, 0.01)),
            (0.2, flux_side(1.0, 1.5)),
            (0.2, flux_side(f64::NAN, 0.01)),
        ] {
            let exact = chosen(depth, found);
            assert_eq!((exact.method, exact.rate_zr), ("scattering", 1.0));
        }
    }

    /// The scattering rate is exact only when hardly any energy is below the asymptotes.
    #[test]
    fn a_missing_flux_side_rate_leaves_an_exact_rate_only_at_weak_coupling() {
        let unsettled = SiError::runtime("it does not settle");
        let chosen = exact(1e-3, 1.0, Err(&unsettled)).unwrap();
        assert_eq!((chosen.method, chosen.rate_zr), ("scattering", 1.0));
        for depth in [0.3, 3.0, 13.5] {
            let error = exact(depth, 1.0, Err(&unsettled)).unwrap_err().to_string();
            assert!(
                error.contains("it does not settle; the scattering rate is no"),
                "{error}"
            );
        }
        for (rate, reason) in [(0.7, "has an error of 43 %"), (30.0, "is above 2.01e1")] {
            let found = flux_side(rate, 0.01);
            let error = exact(3.0, 1.0, Ok(&found)).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
    }

    /// Slow particles that have not crossed yet are part of the error.
    #[test]
    fn a_flux_side_rate_below_the_scattering_rate_has_the_gap_as_its_error() {
        let chosen = exact(0.3, 1.0, Ok(&flux_side(0.96, 0.007))).unwrap();
        assert_eq!(chosen.method, "flux-side");
        assert!((chosen.error - (1.0 / 0.96 - 1.0 + 0.001)).abs() < 1e-12);
    }
}
