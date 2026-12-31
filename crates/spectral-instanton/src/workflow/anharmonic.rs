//! The first-order anharmonic correction beside `ln κ`.
//!
//! The sum of the path is taken while its orbit is at hand, and the sums of
//! the reactants once every row is known. `ln_kappa` and `recommended` stay as
//! they are: no measure is known that tells where the first order is enough.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::rate_constant::{relaxed_reactants, Fragments, RateConstantConfig, ReactantConfig};
use super::{
    crossover, effective_temperature, optional, Formula, Geometry, PesConfig, RateRecord,
    WorkflowCommand, WorkflowConfig, WorkflowReport,
};
use crate::anharmonic::{
    coupling_sum, generators, noise_bar, path_sum, path_sum_with, Generator, Held, Path,
    PathSettings, PathSum, NOISE_DRAWS,
};
use crate::path_derivatives::PathDerivatives;
use crate::bend::Ring;
use crate::cbe::saddle_modes;
use crate::cold::cold_ln_kappa_with_orbit;
use crate::held::{FreeCoordinates, FreeSurface};
use crate::interpolated::interpolated_with_orbit;
use crate::orbit_hessians::Missed;
use crate::orbit_energy::{
    levels_off, Sample, Table, Terms, Top, CLOSER, COLDEST, LARGEST_FIRST, LAST_ABOVE_FOOT,
    LAST_NEEDED, LEAST_ORBITS, NEAR_TOP, ORBITS, TOPS,
};
use crate::rotation::Turn;
use crate::step_error::Orbit;
use crate::stiff_modes::{beyond_first_order, Beyond, Split};
use crate::vibrations::{Mirror, Vibrations};
use crate::{CertifyOptions, ColdOptions, ColdSystem, Pes, SiError, KB_DEFAULT};

/// Largest size of the correction, of the part of one soft mode in it and of
/// the push along the path with which `ln_kappa` is still given. It limits the
/// size and does not tell whether the first order is enough: on two models with an
/// exact rate all seven rows are below it, and four miss the exact rate by more
/// than `next_order`.
const LARGEST_PART: f64 = 0.5;
/// Largest size of `stiff_vibrations` with which `ln_kappa` is still given.
const LARGEST_STIFF: f64 = 0.5;
/// The part of `stiff_vibrations` that its own approximation can miss: a rounded guess on
/// the safe side. On models with an exact rate it missed at most 0.12 of a term above 0.02,
/// but for one of 0.03 with 0.30.
const MISSED_OF_STIFF: f64 = 0.25;
/// Largest numerical error with which `ln_kappa` is still given.
const LARGEST_NUMERICAL: f64 = 0.1;
/// Temperature over the crossover temperature below which the correction is not
/// reliable. It was chosen after seeing 69 exact rates of fourteen models, of which
/// eight lie above it.
const COLDEST_RATIO: f64 = 0.6;
/// Accepted change of the sum at the barrier top. The poles multiply it.
const SADDLE_SETTLED: f64 = 2e-4;
/// The same for the coupling along the path, of which only the bar of a rate is made.
const COUPLING_SETTLED: f64 = 5e-3;
/// What the finest ring may still change that coupling by. It is added to its size.
const COUPLING_AT_FINEST: f64 = 0.1;
/// What the bar of a corrected value has no part for.
const HIGHER_ORDERS: &str = "the orders after the first, which bar.next_order estimates";
/// Displacement in bohr off the line of a linear run that is still rounding.
const OFF_LINE: f64 = 1e-6;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnharmonicConfig {
    /// Default: the reactants of `[rate_constant]`.
    pub reactants: Option<Vec<ReactantConfig>>,
    /// Closest approach of two reactants, 20 Å by default.
    pub separation_angstrom: Option<f64>,
}

/// The first-order correction of one row.
///
/// `ln_kappa` is `formula_ln_kappa + integrated_mode + correction +
/// stiff_vibrations`, and each term counts once.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AnharmonicSummary {
    /// First-order change of `ln κ` by every mode that `integrated_mode` does
    /// not hold, less that of the reactants. Absent where a size is above its limit.
    /// `warning` has the number then.
    pub correction: Option<f64>,
    pub bar: AnharmonicBar,
    /// What the vibrations in which the path never moves do beyond first order. Their
    /// zero-point energy moves the path, and `correction` has only the first order of
    /// that, `stiff_first_order`. Absent below 0.01, next to the crossover, above it, and
    /// with an internal rotation.
    pub stiff_vibrations: Option<f64>,
    /// The part of `correction` in which these vibrations act on the path.
    pub stiff_first_order: Option<f64>,
    /// The formula that is corrected, and its `ln κ`. It is the rate before the
    /// integral over a soft mode, also where `recommended` holds that integral.
    pub formula: Option<&'static str>,
    pub formula_ln_kappa: Option<f64>,
    /// The mode that is integrated and not expanded, and the change of `ln κ`
    /// by its integral. Zero where `formula` is that integral. Absent where `vibrations`
    /// is not, which has the bend.
    pub integrates: Option<&'static str>,
    pub integrated_mode: Option<f64>,
    /// `Γ` of the orbit with all of its modes, or without the integrated one
    /// where the orbit is unstable against it. Next to the crossover and above
    /// it, the mean over the energy of the orbits, at a fixed energy.
    pub path: Option<f64>,
    /// The first order of what is integrated. It is not in `correction`. The
    /// integral at the saddle is classical in the bend and leaves out how the
    /// bend changes along the path, so both of these stay in `correction`.
    pub path_of_integrated_mode: Option<f64>,
    /// What the barrier top adds to `κ` to first order beyond the orbits below
    /// it. Absent far below the crossover.
    pub saddle: Option<f64>,
    pub reactants: Vec<ReactantTerm>,
    /// The part of `correction` next to the crossover that the vibrations add beyond first
    /// order, by their levels on the surface: those across the path at the saddle less
    /// those of the reactants. Absent elsewhere and with an internal rotation.
    pub vibrations: Option<f64>,
    /// The part of `correction` next to the crossover that is no anharmonicity:
    /// what the integral over the energy of the orbits gives without its first
    /// order, less the formula, which continues the shape of the orbits.
    pub crossover_shape: Option<f64>,
    /// Largest part of the path that comes from one soft mode. The integrated
    /// one is not looked at, nor motion along the path. Next to the crossover
    /// this and `zero_point_push` are those of the nearest orbit.
    pub largest_mode: Option<f64>,
    /// The corrected value. Absent where a size is above its limit.
    pub ln_kappa: Option<f64>,
    /// Numerical bar of `ln_kappa`. The error of the theory is in `bar`.
    pub ln_kappa_bar: Option<f64>,
    /// What `ln_kappa_bar` has no part for. Absent without that bar.
    pub ln_kappa_bar_leaves_out: Option<&'static str>,
    /// Which size is above its limit, or that the row is too cold for the first
    /// order. Its absence does not mean that the first order is enough.
    pub warning: Option<String>,
    /// Beads of the finest full ring.
    pub beads: Option<usize>,
    pub evaluations: AnharmonicCalls,
    /// Why there is no correction.
    pub refusal: Option<String>,
    /// The correction, also where a size is above its limit.
    #[serde(skip)]
    pub(super) size: Option<f64>,
    /// Next to the crossover the numerical error of `size`, which the bar of the
    /// recommended rate has as well.
    #[serde(skip)]
    margin: f64,
    /// First order of the path without the integrated mode, at the orbit nearest in
    /// temperature. It stands in for `size` where the orbits give no correction.
    #[serde(skip)]
    nearest: Option<f64>,
    #[serde(skip)]
    parts: Parts,
    /// `β/β_c` of the row. [`finish`] takes `parts`, and the warning comes after it.
    #[serde(skip)]
    ratio: Option<f64>,
}

/// Sums of which those of the reactants are not taken off.
#[derive(Clone, Debug, Default)]
struct Parts {
    orbit: Option<PathSum>,
    /// The sum without the integrated mode, where `orbit` has every mode.
    without_mode: Option<PathSum>,
    /// `β/β_c` of a row that needs the orbits of [`Crossing`].
    near: Option<f64>,
    crossing: Option<Shared>,
    /// Numerical error of `path_of_integrated_mode` at the saddle.
    of_mode_bar: f64,
    /// What the stiff vibrations do beyond first order in `without_mode`, or in `orbit`
    /// where that is absent.
    stiff: Option<Beyond>,
    /// What the vibrations add beyond first order at the temperature of the row. Absent
    /// where nothing is known to look for: far below the crossover and with an internal
    /// rotation.
    vibrations: Option<Levels>,
}

/// The vibrations across the path at the saddle, and those of each reactant.
#[derive(Clone, Debug)]
struct Levels {
    saddle: Result<Arc<AtSaddle>, String>,
    reactants: Result<Vec<(f64, [u64; 2])>, String>,
}

#[derive(Clone, Debug)]
struct AtSaddle {
    vibrations: Vibrations,
    mirror: Mirror,
}

impl Parts {
    fn is_empty(&self) -> bool {
        self.orbit.is_none() && self.crossing.is_none()
    }
}

/// The orbits that a row next to the crossover shares with others.
#[derive(Clone, Debug)]
struct Shared {
    crossing: Arc<Crossing>,
    /// `β/β_c` of the row, and the sum of the barrier top there where the poles
    /// are far.
    ratio: f64,
    own: Option<PathSum>,
}

/// One row of the integral over the energy of the orbits.
#[derive(Clone, Debug)]
struct Through {
    /// `ln κ` with `e^g`, with `g` to first order only, and without it.
    ln_kappa: [f64; 3],
    /// Before the reactants are taken off. The rate does not need it, and a
    /// vibration that cancels in the rate can spoil it.
    path: Option<Terms>,
    /// Largest change when one orbit is left out, or the energies below the
    /// coldest one.
    fewer: f64,
    /// Change by each draw of the noise. Infinite where that leaves no rate.
    noise: [f64; NOISE_DRAWS],
    /// Change with the shorter difference step alone.
    step: f64,
    /// Largest `beads_bar` of the reactants.
    beads: f64,
}

/// The sums of all reactants at one temperature.
#[derive(Clone, Copy, Debug, Default)]
struct Apart {
    gamma: f64,
    step: f64,
    noise: [f64; NOISE_DRAWS],
    beads: f64,
}

impl Apart {
    fn of(terms: &[(String, PathSum)]) -> Self {
        let mut out = Self::default();
        for (_, sum) in terms {
            out.gamma += sum.gamma;
            out.step += sum.step;
            out.beads += sum.beads_bar;
            for (all, one) in out.noise.iter_mut().zip(sum.noise) {
                *all += one;
            }
        }
        out
    }
}

/// The reactants where [`Crossing`] needs them.
struct Reactant {
    row: Apart,
    tops: Vec<Apart>,
    orbits: Vec<Apart>,
}

/// Estimates, not bounds.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AnharmonicBar {
    /// Numerical error of `correction`: `beads`, `step`, `noise` and `orbits`, and
    /// at the saddle that of `path_of_integrated_mode`.
    pub numerical: Option<f64>,
    /// Change at the last doubling of the beads.
    pub beads: Option<f64>,
    /// Change under a doubling of the difference step of the third and fourth
    /// derivatives. Zero where the surface gives them itself.
    pub step: Option<f64>,
    /// What noise in the forces leaves open through the products from which the
    /// third and fourth derivatives are taken. Zero where the surface gives those
    /// itself.
    pub noise: Option<f64>,
    /// The size of the last order that is kept, as the estimate of what the
    /// left ones add: `correction`, or `largest_mode`, `resummation` or
    /// `zero_point_push` where that is larger. On a curved path it also has what
    /// `resonance.curvature` says the orbit can miss. With
    /// `stiff_vibrations` the bar of that term is added.
    pub next_order: Option<f64>,
    /// Next to the crossover, the bar of the orbits and the largest change when
    /// one is left out of the integral over the energy, or the energies past
    /// the coldest one.
    pub orbits: Option<f64>,
    /// Next to the crossover, what `e^g` differs from `1 + g` in that integral.
    pub resummation: Option<f64>,
    /// How much of `Γ` is the push of the zero-point energy across the path along
    /// it. The first order takes this force once and at the harmonic path, so a
    /// large part means that the path is another one. Next to the crossover it is
    /// what is left at a fixed energy. Absent for a turn.
    pub zero_point_push: Option<f64>,
    /// What the first order adds to `recommended.bar`, which is at least as large as
    /// the correction and as the first order of the reactants.
    pub recommended: Option<f64>,
    /// A quarter of `stiff_vibrations`, for what that term leaves out. It is in
    /// `next_order`.
    pub stiff_vibrations: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReactantTerm {
    pub name: String,
    /// Its first order.
    pub value: f64,
    /// What its vibrations add beyond that. Only next to the crossover.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vibrations: Option<f64>,
}

/// Surface calls, which the `evaluations` of the row leave out. What rows share,
/// the orbits next to the crossover and the derivatives of the reactants, counts
/// in the first of them.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AnharmonicCalls {
    pub forces: u64,
    pub hvps: u64,
}

impl AnharmonicSummary {
    fn numerical(&self) -> f64 {
        let bar = &self.bar;
        [bar.beads, bar.step, bar.noise, bar.orbits]
            .into_iter()
            .flatten()
            .sum()
    }

    pub(super) fn refused(reason: impl Into<String>) -> Self {
        Self {
            refusal: Some(reason.into()),
            ..Self::default()
        }
    }

    fn add_bars(&mut self, sum: &PathSum) {
        let more = |slot: &mut Option<f64>, value: f64| *slot = Some(slot.unwrap_or(0.0) + value);
        more(&mut self.bar.beads, sum.beads_bar);
        more(&mut self.bar.step, sum.step.abs());
        more(&mut self.bar.noise, noise_bar(&sum.noise));
    }

    fn count(&mut self, sum: &PathSum) {
        self.evaluations.forces += sum.forces;
        self.evaluations.hvps += sum.hvps;
        self.beads = self.beads.max(Some(sum.beads));
    }
}

pub(super) fn validate(
    config: &WorkflowConfig,
    geometry: Option<&Geometry>,
) -> Result<(), SiError> {
    let Some(settings) = &config.anharmonic else {
        return Ok(());
    };
    let geometry =
        match (&config.pes, geometry) {
            (PesConfig::Eckart { .. }, _) => {
                return if settings.reactants.is_some() {
                    Err(SiError::value(
                    "anharmonic.reactants: the reactant of the Eckart barrier is a free particle",
                ))
                } else {
                    Ok(())
                }
            }
            (PesConfig::Proton, _) | (_, None) => {
                return Err(SiError::value(
                    "anharmonic needs the reactants of a molecule with a system.geometry",
                ))
            }
            (PesConfig::Gpridge { .. }, _) => return Err(SiError::value(
                "anharmonic is not available with gpridge: its curvature is fitted near the orbit \
                 and not at the reactants",
            )),
            (_, Some(geometry)) => geometry,
        };
    let reactants = reactant_settings(config).ok_or_else(|| {
        SiError::value(
            "anharmonic needs the reactants: the correction is that of the path less theirs. Give \
             [[anharmonic.reactants]] or a [rate_constant]",
        )
    })?;
    reactants.check_reactants(geometry)?;
    if geometry.has_fixed() {
        line_axis(geometry)?;
    } else if !config.system.molecule {
        return Err(SiError::value(
            "anharmonic needs a free molecule: set system.molecule = true",
        ));
    }
    Ok(())
}

/// The one axis along which the atoms move, when the others are fixed.
fn line_axis(geometry: &Geometry) -> Result<usize, SiError> {
    let open = FreeCoordinates::open_axes(&geometry.fixed);
    let fixed = |axis: usize| {
        geometry
            .fixed
            .iter()
            .skip(axis)
            .step_by(3)
            .all(|fixed| *fixed)
    };
    (0..3)
        .find(|&axis| open[axis] && fixed((axis + 1) % 3) && fixed((axis + 2) % 3))
        .ok_or_else(|| {
            SiError::value(
                "anharmonic needs a free molecule, or atoms that move along one axis with both \
                 other coordinates of every atom fixed",
            )
        })
}

fn reactant_settings(config: &WorkflowConfig) -> Option<RateConstantConfig> {
    let settings = config.anharmonic.as_ref()?;
    match (&settings.reactants, &config.rate_constant) {
        (Some(reactants), _) => Some(RateConstantConfig {
            saddle_symmetry_number: None,
            saddle_electronic_degeneracy: None,
            separation_angstrom: settings.separation_angstrom,
            reactants: reactants.clone(),
        }),
        (None, Some(constants)) => Some(RateConstantConfig {
            separation_angstrom: settings
                .separation_angstrom
                .or(constants.separation_angstrom),
            ..constants.clone()
        }),
        (None, None) => None,
    }
}

/// The sum of the path of one row. The reactants follow in [`attach`].
pub(super) fn of_path<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    row: &RateRecord,
    orbit: Option<&Orbit>,
) -> Option<AnharmonicSummary> {
    config.anharmonic.as_ref()?;
    let bend = (row.bend.as_ref()).and_then(|bend| bend.pair.as_ref());
    let turn = (row.internal_rotation.as_ref())
        .is_some_and(|turn| turn.integrated.ln_kappa.is_some())
        .then_some(config.internal_rotation.as_ref())
        .flatten();
    let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let mut sum = || -> Result<AnharmonicSummary, SiError> {
        let angle = turn
            .map(|turn| Turn::new(turn, pes, system, beta))
            .transpose()?;
        let rigid = Rigid::of(pes, system)?;
        let mut summary = AnharmonicSummary {
            ratio: Some(beta / rigid.beta_c),
            ..AnharmonicSummary::default()
        };
        let held = match (&angle, bend) {
            (Some(angle), _) => Some(Held::Turn(angle)),
            (None, bend) => bend.map(Held::Bend),
        };
        let ratio = beta / rigid.beta_c;
        let near = ratio <= COLDEST;
        if orbit.is_none() && !near {
            return Err(SiError::runtime(
                "there is no orbit at this temperature about which to expand",
            ));
        }
        let split = match orbit.filter(|_| !near && angle.is_none()) {
            Some(orbit) => Split::of(pes, system, beta, &rigid.motions, orbit)?,
            None => None,
        };
        let mut add = |held| -> Result<Option<PathSum>, SiError> {
            let Some(orbit) = orbit else {
                return Ok(None);
            };
            let sum = rigid.sum(pes, system, beta, &Path::Orbit { orbit, held })?;
            summary.count(&sum);
            Ok(Some(sum))
        };
        let rest = held.map(&mut add).transpose()?.flatten();
        // The orbit of an integrated row can be unstable against that mode.
        let gaussian = row.formula == Some(super::RateFormula::Gaussian);
        let whole = if (rest.is_none() && !near) || (rest.is_some() && gaussian) {
            add(Held::Nothing)?
        } else {
            None
        };
        summary.path_of_integrated_mode =
            (whole.zip(rest)).map(|(whole, rest)| whole.gamma - rest.gamma);
        let own = rest.or(whole);
        if near {
            // The sums above are here for their difference only.
            summary.parts.near = Some(ratio);
        } else {
            summary.parts.orbit = whole.or(rest);
            summary.parts.without_mode = whole.and(rest);
        }
        summary.nearest = own.map(|sum| sum.gamma);
        let gain = (row.bend.as_ref())
            .and_then(|bend| Some(bend.integrated.ln_kappa? - bend.gaussian.ln_kappa?));
        if let (Some(split), Some(orbit), true) = (&split, orbit, own.is_some()) {
            let found = beyond_first_order(
                pes,
                system,
                beta,
                rigid.stiffest,
                &rigid.motions,
                split,
                orbit,
                bend.zip(gain).filter(|_| rest.is_some()),
            );
            // The first order does not depend on this term, so it stays without it.
            let (found, [hvps, forces]) =
                found.unwrap_or_else(|error| (Beyond::Skipped(error.to_string()), [0, 0]));
            summary.evaluations.hvps += hvps;
            summary.evaluations.forces += forces;
            summary.parts.stiff = Some(found);
        }
        summary.largest_mode = own.map(|sum| sum.largest_mode);
        summary.bar.zero_point_push = own.and_then(|sum| sum.push);
        summary.integrates = match held {
            Some(Held::Turn(_)) => Some("internal-rotation"),
            Some(Held::Bend(_)) => Some("bend"),
            _ => None,
        };
        Ok(summary)
    };
    Some(match sum() {
        Ok(summary) => summary,
        Err(error) => AnharmonicSummary::refused(format!("the path: {error}")),
    })
}

/// What every sum of one system shares.
pub(super) struct Rigid {
    motions: Vec<Generator>,
    stiffest: f64,
    beta_c: f64,
}

impl Rigid {
    pub(super) fn of<P: Pes>(pes: &mut P, system: &ColdSystem<'_>) -> Result<Self, SiError> {
        let motion = crate::cold::system_motion(system)?;
        let modes = saddle_modes(pes, system.x_ts, system.masses, motion)?.values;
        let lowest = modes.iter().copied().fold(f64::INFINITY, f64::min);
        Ok(Self {
            motions: generators(system.x_ts, system.masses, motion)?,
            stiffest: (modes.iter())
                .fold(0.0_f64, |most, value| most.max(value.abs()))
                .sqrt(),
            beta_c: 2.0 * std::f64::consts::PI / (-lowest).max(0.0).sqrt(),
        })
    }

    /// [`coupling_sum`] of an orbit, or its [`path_sum`] for the `whole` first order.
    /// `None` where nothing lies across the path.
    pub(super) fn coupling<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &Orbit,
        whole: bool,
    ) -> Result<Option<PathSum>, SiError> {
        if system.masses.len() <= self.motions.len() + 1 {
            return Ok(None);
        }
        let settings = PathSettings {
            settled: COUPLING_SETTLED,
            at_finest: Some(COUPLING_AT_FINEST),
            ..PathSettings::default()
        };
        let (stiffest, motions) = (self.stiffest, &self.motions);
        if whole {
            let path = Path::Orbit {
                orbit,
                held: Held::Nothing,
            };
            path_sum(pes, system, beta, stiffest, motions, &path, &settings)
        } else {
            coupling_sum(pes, system, beta, stiffest, motions, orbit, &settings)
        }
        .map(Some)
    }

    /// What the rate through the crossover to first order has more than `plain`, with
    /// its numerical error. The sum about one orbit alone grows without limit towards
    /// the crossover. `None` where that is far. The rows share `crossing`.
    pub(super) fn beyond_plain<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        plain: f64,
        options: &impl Fn() -> ColdOptions<'static>,
        crossing: &mut Option<Result<Arc<Crossing>, SiError>>,
    ) -> Option<(f64, f64)> {
        let ratio = beta / self.beta_c;
        if ratio > COLDEST || Top::needs_own(ratio) {
            return None;
        }
        let crossing = crossing.get_or_insert_with(|| {
            let root = system.masses.iter().map(|m| m.sqrt()).collect();
            let mut at_top = PathDerivatives::at_rest(system.x_ts, root, &self.motions);
            Crossing::new(self, pes, system, options, &mut at_top).map(Arc::new)
        });
        let crossing = crossing.as_ref().ok()?;
        let row = Shared {
            crossing: Arc::clone(crossing),
            ratio,
            own: None,
        };
        let none = Reactant {
            row: Apart::default(),
            tops: vec![Apart::default(); crossing.tops.len()],
            orbits: vec![Apart::default(); crossing.orbits.len()],
        };
        let rate = crossing.through(&row, &none).ok()?;
        let error =
            crossing.beads_bar() + crossing.bar + rate.fewer + noise_bar(&rate.noise) + rate.step;
        error
            .is_finite()
            .then_some((rate.ln_kappa[0] - plain, error))
    }

    fn sum<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        path: &Path<'_>,
    ) -> Result<PathSum, SiError> {
        path_sum(
            pes,
            system,
            beta,
            self.stiffest,
            &self.motions,
            path,
            &PathSettings::default(),
        )
    }
}

/// The orbits and barrier tops that every row next to the crossover shares.
#[derive(Clone, Debug)]
pub(super) struct Crossing {
    beta_c: f64,
    orbits: Vec<(Sample, PathSum)>,
    /// At [`TOPS`].
    tops: Vec<PathSum>,
    /// Largest numerical bar of `ln κ` of an orbit.
    bar: f64,
}

/// Whether the first order of a cold orbit is too large to tell anything about the
/// energies above it. On a barrier with a foot the energy of the orbits levels off
/// there.
fn past_first_order(sample: &Sample) -> bool {
    sample.ratio > LAST_NEEDED && sample.gamma.abs() > LARGEST_FIRST
}

impl Crossing {
    fn new<P: Pes>(
        rigid: &Rigid,
        pes: &mut P,
        system: &ColdSystem<'_>,
        options: &impl Fn() -> ColdOptions<'static>,
        at_top: &mut PathDerivatives<'_>,
    ) -> Result<Self, SiError> {
        let mut tops = Vec::with_capacity(TOPS.len());
        for ratio in TOPS {
            tops.push(rigid.top(pes, system, ratio, at_top)?);
        }
        let mut orbits = Vec::with_capacity(ORBITS.len());
        let mut refused = Vec::new();
        let mut bar = 0.0_f64;
        let mut wanted = ORBITS.to_vec();
        while !wanted.is_empty() {
            let ratio = wanted.remove(0);
            let found = rigid.sample(pes, system, ratio, options);
            if let Ok((cold, ..)) = &found {
                let known: Vec<Sample> = orbits.iter().map(|(sample, _)| *sample).collect();
                if levels_off(&known, cold) {
                    refused.push(format!("an energy that levels off at β/β_c = {ratio}"));
                    orbits.retain(|(sample, _): &(Sample, _)| sample.ratio < LAST_ABOVE_FOOT);
                    wanted = NEAR_TOP.to_vec();
                    continue;
                }
            }
            match found {
                Ok((sample, ..)) if past_first_order(&sample) => {
                    let size = sample.gamma;
                    refused.push(format!("a first order of {size:+.2} at β/β_c = {ratio}"));
                    wanted = CLOSER.to_vec();
                }
                Ok((sample, sum, own)) => {
                    bar = bar.max(own);
                    orbits.push((sample, sum));
                }
                Err(error) => refused.push(format!("{error} at β/β_c = {ratio}")),
            }
        }
        orbits.sort_by(|(one, _), (other, _)| one.ratio.total_cmp(&other.ratio));
        if orbits.len() < LEAST_ORBITS {
            return Err(SiError::runtime(format!(
                "only {} of {} orbits below the crossover were found: {}",
                orbits.len(),
                ORBITS.len(),
                refused.join("; ")
            )));
        }
        Ok(Self {
            beta_c: rigid.beta_c,
            orbits,
            tops,
            bar,
        })
    }

    fn beads_bar(&self) -> f64 {
        (self.orbits.iter()).fold(0.0, |most, (_, sum)| most.max(sum.beads_bar))
    }

    /// The inverse temperatures of the barrier tops and of the orbits.
    fn betas(&self) -> [Vec<f64>; 2] {
        let of = |ratio: f64| ratio * self.beta_c;
        let orbits = self.orbits.iter().map(|(sample, _)| of(sample.ratio));
        [TOPS.map(of).to_vec(), orbits.collect()]
    }

    /// The integral at `row.ratio` with `gamma` of every orbit and barrier top,
    /// without the orbit `skip`.
    fn terms(
        &self,
        row: &Shared,
        reactants: &Reactant,
        gamma: &dyn Fn(&PathSum, &Apart) -> f64,
        skip: Option<usize>,
        short: bool,
    ) -> Result<Terms, SiError> {
        let tops = self.tops.iter().zip(&reactants.tops);
        let top = Top::new(&tops.map(|(sum, off)| gamma(sum, off)).collect::<Vec<_>>())?;
        let samples: Vec<Sample> = (self.orbits.iter().zip(&reactants.orbits).enumerate())
            .filter(|(at, _)| Some(*at) != skip)
            .map(|(_, ((sample, sum), off))| Sample {
                gamma: gamma(sum, off),
                ..*sample
            })
            .collect();
        let own = row.own.as_ref().map(|sum| gamma(sum, &reactants.row));
        Table::new(&samples, &top)?.terms(&top, row.ratio, own, short)
    }

    /// The first order of the reactants belongs to the temperature of each orbit
    /// and barrier top. Taken off there, a vibration that the path and the reactants
    /// share cancels at every energy.
    fn through(&self, row: &Shared, reactants: &Reactant) -> Result<Through, SiError> {
        let net = |sum: &PathSum, off: &Apart| sum.gamma - off.gamma;
        let ln_kappa = self.terms(row, reactants, &net, None, false)?.ln_kappa()?;
        let change = |terms: Result<Terms, SiError>| {
            (terms.and_then(|terms| terms.ln_kappa()))
                .map_or(f64::INFINITY, |[moved, ..]| moved - ln_kappa[0])
        };
        let mut fewer = change(self.terms(row, reactants, &net, None, true)).abs();
        for skip in 0..self.orbits.len() {
            let one = change(self.terms(row, reactants, &net, Some(skip), false));
            fewer = fewer.max(one.abs());
        }
        let shorter = |sum: &PathSum, off: &Apart| net(sum, off) + sum.step - off.step;
        let of_reactants = reactants.tops.iter().chain(&reactants.orbits);
        Ok(Through {
            ln_kappa,
            path: (self.terms(row, reactants, &|sum, _| sum.gamma, None, false)).ok(),
            fewer,
            noise: std::array::from_fn(|draw| {
                let noisy =
                    |sum: &PathSum, off: &Apart| net(sum, off) + sum.noise[draw] - off.noise[draw];
                change(self.terms(row, reactants, &noisy, None, false))
            }),
            step: change(self.terms(row, reactants, &shorter, None, false)).abs(),
            beads: of_reactants.fold(reactants.row.beads, |most, off| most.max(off.beads)),
        })
    }
}

impl Rigid {
    /// `along` has the derivatives at the barrier top, which every temperature
    /// shares.
    fn top<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        ratio: f64,
        along: &mut PathDerivatives<'_>,
    ) -> Result<PathSum, SiError> {
        let negative = if ratio > 1.0 { 3 } else { 1 };
        let path = Path::Saddle(system.x_ts, negative);
        let settings = PathSettings {
            settled: SADDLE_SETTLED,
            ..PathSettings::default()
        };
        path_sum_with(
            pes,
            system,
            ratio * self.beta_c,
            self.stiffest,
            &self.motions,
            &path,
            &settings,
            along,
        )
    }

    fn sample<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        ratio: f64,
        options: &impl Fn() -> ColdOptions<'static>,
    ) -> Result<(Sample, PathSum, f64), SiError> {
        let beta = ratio * self.beta_c;
        // The Hessians of the determinant are as smooth along the path as the
        // derivatives of the sum.
        let mut between = None;
        let interpolated = interpolated_with_orbit(
            pes,
            system,
            beta,
            options(),
            Missed::Searched,
            None,
            |coeff, k_count, map| {
                between = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        );
        let mut orbit = None;
        let mut solve = |options: ColdOptions<'_>| {
            cold_ln_kappa_with_orbit(pes, system, beta, options, |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            })
        };
        let rate = match interpolated {
            Ok(found) => Ok(found.rate),
            Err(_) => solve(options()),
        }
        .or_else(|_| {
            solve(ColdOptions {
                certify: CertifyOptions {
                    strict: true,
                    jacobi_flow: false,
                    feast_hill: false,
                },
                ..options()
            })
        })?;
        let orbit = orbit
            .or(between)
            .ok_or_else(|| SiError::runtime("the rate has no orbit"))?;
        let path = Path::Orbit {
            orbit: &orbit,
            held: Held::Nothing,
        };
        let sum = self.sum(pes, system, beta, &path)?;
        let sample = Sample {
            ratio,
            depth: (rate.b_int - rate.action) / ratio,
            ln_kappa: rate.log_kappa,
            gamma: sum.gamma,
        };
        Ok((sample, sum, rate.bar))
    }
}

impl AtSaddle {
    fn new<P: Pes>(
        rigid: &Rigid,
        pes: &mut P,
        system: &ColdSystem<'_>,
        at_top: &mut PathDerivatives<'_>,
    ) -> Result<Self, SiError> {
        let (_, mut modes) = at_top.modes_at_rest(&mut Ring::new(pes, system, rigid.beta_c, 1))?;
        Ok(Self {
            vibrations: Vibrations::new(pes, system, at_top, true, None)?,
            mirror: Mirror {
                at: (system.x_ts.iter().zip(system.masses))
                    .map(|(x, m)| x * m.sqrt())
                    .collect(),
                normal: modes.swap_remove(0),
            },
        })
    }
}

/// Give the rows next to the crossover the orbits that they share. The surface
/// is the one of the rows, and `failure` tells whether it failed since.
pub(super) fn near_crossover<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    options: impl Fn() -> ColdOptions<'static>,
    report: &mut WorkflowReport,
    mut failure: impl FnMut(&mut P) -> Option<String>,
) {
    let near = |row: &RateRecord| row.anharmonic.as_ref().and_then(|own| own.parts.near);
    if !report.results.iter().any(|row| near(row).is_some()) {
        return;
    }
    let rigid = Rigid::of(pes, system);
    let mut shared = (rigid.as_ref().map_err(Clone::clone)).and_then(|rigid| {
        let root = system.masses.iter().map(|m| m.sqrt()).collect();
        let mut at_top = PathDerivatives::at_rest(system.x_ts, root, &rigid.motions);
        let crossing = Crossing::new(rigid, pes, system, &options, &mut at_top)?;
        Ok((Arc::new(crossing), rigid, at_top))
    });
    let mut failed = failure(pes);
    let mut saddle = None;
    if let (Ok((crossing, rigid, at_top)), None) = (&mut shared, &failed) {
        // The turn is a vibration at the saddle, and its integral is in the rate.
        if config.internal_rotation.is_none() {
            let found = AtSaddle::new(rigid, pes, system, at_top);
            // A surface that refuses a point far from the saddle has the orbits still.
            saddle = Some(match failure(pes) {
                Some(reason) => Err(reason),
                None => found.map(Arc::new).map_err(|error| error.to_string()),
            });
        }
    }
    let mut first = true;
    for row in &mut report.results {
        let Some(ratio) = near(row) else { continue };
        let at_rest = crossover::shift_at_rest(row).is_some();
        let pair = (row.bend_estimate.as_ref()).and_then(|bend| bend.pair.clone());
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        let Some(summary) = &mut row.anharmonic else {
            continue;
        };
        let mut give = |summary: &mut AnharmonicSummary| -> Result<(), SiError> {
            let (crossing, rigid, at_top) = shared.as_mut().map_err(|error| error.clone())?;
            let nearest = (crossing.orbits.iter()).min_by(|a, b| {
                (a.0.ratio - ratio)
                    .abs()
                    .total_cmp(&(b.0.ratio - ratio).abs())
            });
            let gamma = nearest.map(|(_, sum)| sum.gamma);
            summary.nearest = summary.nearest.or(gamma);
            let own = Top::needs_own(ratio)
                .then(|| rigid.top(pes, system, beta / rigid.beta_c, at_top))
                .transpose()?;
            let sums = || crossing.orbits.iter().map(|(_, sum)| sum);
            if std::mem::take(&mut first) {
                for sum in sums().chain(&crossing.tops) {
                    summary.count(sum);
                }
                if let Some(Ok(saddle)) = &saddle {
                    summary.evaluations.forces += saddle.vibrations.energies;
                    summary.evaluations.hvps += saddle.vibrations.hvps;
                }
            }
            if let Some(own) = &own {
                summary.count(own);
            }
            summary.bar.beads = Some(crossing.beads_bar());
            // The integral takes the push to another energy at every energy.
            if let Some(sum) = summary.parts.orbit.as_ref().or(nearest.map(|(_, sum)| sum)) {
                summary.largest_mode = Some(sum.largest_mode);
                summary.bar.zero_point_push = sum.push_at_energy;
            }
            summary.parts.vibrations = saddle.clone().map(|saddle| Levels {
                saddle,
                reactants: Ok(Vec::new()),
            });
            summary.parts.crossing = Some(Shared {
                crossing: Arc::clone(crossing),
                ratio,
                own,
            });
            if at_rest && saddle.is_none() {
                let (first, bar, [hvps, forces]) =
                    crate::bend::first_order_at_rest(pes, system, beta, pair.as_ref())?;
                summary.integrates = Some("bend");
                summary.path_of_integrated_mode = Some(first);
                summary.nearest = gamma.map(|gamma| gamma - first);
                summary.parts.of_mode_bar = bar;
                summary.evaluations.hvps += hvps;
                summary.evaluations.forces += forces;
            }
            Ok(())
        };
        if let Err(error) = give(summary) {
            *summary = AnharmonicSummary {
                nearest: summary.nearest,
                ..AnharmonicSummary::refused(format!("the orbits: {error}"))
            };
        }
    }
    failed = failed.or_else(|| failure(pes));
    if let Some(reason) = failed {
        for row in report.results.iter_mut().filter(|row| near(row).is_some()) {
            row.anharmonic = Some(AnharmonicSummary::refused(reason.clone()));
        }
    }
}

/// Take the reactants off every row and correct its rate.
pub(super) fn attach<P: Pes + Send>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    pes: &mut P,
    report: &mut WorkflowReport,
    mut failure: impl FnMut(&mut P) -> Option<String>,
) {
    let Some(settings) = reactant_settings(config) else {
        return;
    };
    let ready = |row: &RateRecord| (row.anharmonic.as_ref()).is_some_and(|a| !a.parts.is_empty());
    if command == WorkflowCommand::Orbit || !report.results.iter().any(ready) {
        return;
    }
    let mut geometry = geometry.clone();
    if matches!(config.pes, PesConfig::Cbe { .. }) {
        // This surface never sees the box of a `.con` file.
        geometry.cell_angstrom = [0.0; 9];
    }
    let mut fragments = relaxed_reactants(&settings, &geometry, pes);
    if let Some(reason) = failure(pes) {
        fragments = Err(SiError::runtime(reason));
    }
    let beta_of =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    // Each temperature with the accepted change of the sum there.
    let mut wanted: Vec<(f64, f64)> = Vec::new();
    for row in report.results.iter().filter(|row| ready(row)) {
        let shared = (row.anharmonic.as_ref()).and_then(|own| own.parts.crossing.as_ref());
        let [tops, orbits] = shared.map_or_else(Default::default, |own| own.crossing.betas());
        let plain = PathSettings::default().settled;
        let tops = tops.into_iter().map(|beta| (beta, SADDLE_SETTLED));
        let others = orbits.into_iter().chain([beta_of(row)]);
        for (beta, settled) in tops.chain(others.map(|beta| (beta, plain))) {
            match wanted.iter_mut().find(|(known, _)| same(*known, beta)) {
                Some((_, known)) => *known = known.min(settled),
                None => wanted.push((beta, settled)),
            }
        }
    }
    let saddle = report.results.iter().find_map(|row| {
        let levels = row.anharmonic.as_ref()?.parts.vibrations.as_ref()?;
        Some(Arc::clone(levels.saddle.as_ref().ok()?))
    });
    let (mut sums, mut levels) = match &fragments {
        Ok(fragments) => {
            let mirror = saddle.as_ref().map(|saddle| &saddle.mirror);
            reactant_sums(&settings, &geometry, fragments, pes, &wanted, mirror)
        }
        Err(error) => (
            vec![Err(error.to_string()); wanted.len()],
            Err(error.to_string()),
        ),
    };
    if saddle.is_some() {
        if let Some(reason) = failure(pes) {
            levels = Err(reason);
        }
    }
    for row in report.results.iter_mut().filter(|row| ready(row)) {
        let beta = beta_of(row);
        let own = row.anharmonic.as_mut().map(|own| &mut own.parts.vibrations);
        if let Some(Some(own)) = own {
            own.reactants = (levels.as_mut().map_err(|reason| reason.clone())).map(|levels| {
                (levels.iter_mut())
                    .map(|one| {
                        let calls = [&mut one.energies, &mut one.hvps].map(std::mem::take);
                        (one.beyond_first_order(beta), calls)
                    })
                    .collect()
            });
        }
        finish(row, beta, &mut |beta| {
            let at = (wanted.iter().position(|(known, _)| same(*known, beta)))
                .ok_or_else(|| "their sum at this temperature is missing".to_string())?;
            let terms = sums[at].clone();
            // Each call counts in the first row that uses it.
            for (_, sum) in sums[at].iter_mut().flatten() {
                (sum.hvps, sum.forces) = (0, 0);
            }
            terms
        });
    }
}

fn same(one: f64, other: f64) -> bool {
    (one / other - 1.0).abs() < 1e-9
}

impl AnharmonicSummary {
    /// Take the corrected value out of a rate that keeps only energies above the
    /// lowest level of the reactants. Returns the sizes of the first order and of
    /// `stiff_vibrations`.
    pub(super) fn leave_out(&mut self) -> (Option<f64>, Option<f64>) {
        let Some(correction) = self.size else {
            return (None, None);
        };
        self.ln_kappa = None;
        self.ln_kappa_bar = None;
        self.ln_kappa_bar_leaves_out = None;
        let cut = "the recommended rate keeps only energies from the lowest level of the reactants \
                   up, and the first order belongs to a rate with the energies below it. So there is \
                   no corrected rate, and the bar of the recommended one contains the size of the \
                   correction";
        self.warning = Some(match self.warning.take() {
            Some(other) => format!("{other}. Also, {cut}"),
            None => cut.to_string(),
        });
        (Some(correction.abs()), self.stiff_vibrations.map(f64::abs))
    }
}

impl AnharmonicSummary {
    /// Whether the first order is known, also where it is too large for a corrected
    /// rate.
    pub(super) fn is_known(&self) -> bool {
        self.size.is_some()
    }

    /// The larger one of the correction, with its numerical error next to the crossover,
    /// and of what the reactants have beyond harmonic. The two cancel in part, and a rate
    /// over harmonic reactants can miss as much as either. Without a correction the first
    /// order of the path itself takes its place.
    fn floor(&self) -> Option<f64> {
        let whole = |term: &ReactantTerm| term.value + term.vibrations.unwrap_or(0.0);
        let reactants =
            (!self.reactants.is_empty()).then(|| self.reactants.iter().map(whole).sum::<f64>());
        let stiff = self.stiff_vibrations.unwrap_or(0.0);
        let size = (self.size.filter(|_| self.margin.is_finite()))
            .map(|first| (first + stiff).abs() + self.margin);
        (size.or(self.nearest.map(f64::abs)).into_iter())
            .chain(reactants.map(f64::abs))
            .reduce(f64::max)
    }
}

/// Make the bar of every recommended rate at least as large as the first order that it
/// leaves out. This comes after the other steps that widen it.
pub(super) fn charge(results: &mut [RateRecord]) {
    for row in results {
        let Some(own) = &mut row.anharmonic else {
            continue;
        };
        let bar = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut());
        if let Some((floor, bar)) = own.floor().zip(bar) {
            let more = (floor - *bar).max(0.0);
            *bar += more;
            own.bar.recommended = Some(more);
        }
    }
}

type Reactants = Result<Vec<(String, PathSum)>, String>;

/// Add to every corrected row far below the crossover that its correction is not
/// reliable. No size of the row shows this, so the value stays.
pub(super) fn warn_in_the_cold(results: &mut [RateRecord]) {
    for row in results {
        let Some(own) = &mut row.anharmonic else {
            continue;
        };
        // The uniform rate has this ratio too, but a run can leave that rate out.
        let Some(ratio) = own.ratio.map(|ratio| 1.0 / ratio) else {
            continue;
        };
        if own.size.is_none() || ratio >= COLDEST_RATIO {
            continue;
        }
        let cold = format!(
            "the correction is not reliable at {ratio:.2} of the crossover temperature. Below \
             {COLDEST_RATIO} of it the first order failed against exact rates of models with a soft \
             bend, by more than its bar, and the bar does not show it"
        );
        own.warning = Some(match own.warning.take() {
            Some(size) => format!("{size}. Also, {cold}"),
            None => cold,
        });
    }
}

/// The reactants at every inverse temperature of `wanted`, with the accepted change
/// of the sum. Their third and fourth derivatives are
/// the same at each of them and are calculated once.
fn reactant_sums<P: Pes>(
    settings: &RateConstantConfig,
    geometry: &Geometry,
    fragments: &Fragments,
    pes: &mut P,
    wanted: &[(f64, f64)],
    saddle: Option<&Mirror>,
) -> (Vec<Reactants>, Result<Vec<Vibrations>, String>) {
    let mut out: Vec<Reactants> = vec![Ok(Vec::new()); wanted.len()];
    let mut levels = Ok(Vec::new());
    for (i, reactant) in settings.reactants.iter().enumerate() {
        let sums = if reactant.atoms.len() == 1 {
            let none = saddle.map(|_| Ok(Vibrations::default()));
            Ok((
                wanted.iter().map(|_| Ok(PathSum::default())).collect(),
                none,
            ))
        } else {
            fragments.with_part(i, &reactant.atoms, pes, |mut part, body| {
                let system = |masses, x_ts| ColdSystem {
                    masses,
                    x_ts,
                    e_ts: body.energy,
                    molecule: true,
                    periodic: false,
                };
                // Several reactants are far apart, and a well of the whole system is not.
                let alone = |system: &ColdSystem<'_>| {
                    let mirror = saddle.filter(|_| reactant.atoms.len() == geometry.symbols.len());
                    mirror
                        .map(|own| own.onto(&reactant.atoms, system))
                        .transpose()
                };
                if !geometry.has_fixed() {
                    let motion = crate::spectral::ExternalMotion::Molecule {
                        linear: body.linear,
                    };
                    let motions = generators(body.x, body.masses, motion)?;
                    let system = system(body.masses, body.x);
                    let mirror = alone(&system)?;
                    let levels = saddle.map(|_| mirror.as_ref());
                    return Ok(at_rest(
                        &mut part,
                        &system,
                        body.stiffest,
                        &motions,
                        wanted,
                        levels,
                    ));
                }
                let axis = line_axis(geometry)?;
                let off = (body.x.iter().enumerate())
                    .filter(|(at, _)| at % 3 != axis)
                    .map(|(at, x)| (x - body.x[at % 3]).abs())
                    .fold(0.0_f64, f64::max);
                if off > OFF_LINE {
                    return Err(SiError::runtime(
                        "the relaxed geometry does not lie along the axis on which the atoms move",
                    ));
                }
                let fixed: Vec<bool> = (0..body.x.len()).map(|at| at % 3 != axis).collect();
                let free = FreeCoordinates::new(body.x, body.masses, &fixed, [false; 3]);
                let shift = free.masses().iter().map(|mass| mass.sqrt()).collect();
                let mirror = alone(&system(free.masses(), free.start()))?;
                Ok(at_rest(
                    &mut FreeSurface {
                        surface: &mut part,
                        free: &free,
                    },
                    &system(free.masses(), free.start()),
                    body.stiffest,
                    &[Generator::translation(shift)],
                    wanted,
                    saddle.map(|_| mirror.as_ref()),
                ))
            })
        };
        let (sums, own) = sums.unwrap_or_else(|error| {
            let sums = wanted.iter().map(|_| Err(error.clone())).collect();
            (sums, Some(Err(error)))
        });
        match (&mut levels, own) {
            (Ok(levels), Some(Ok(own))) => levels.push(own),
            (Ok(_), Some(Err(error))) => levels = Err(format!("{}: {error}", reactant.name)),
            _ => {}
        }
        for (all, sum) in out.iter_mut().zip(sums) {
            match (&mut *all, sum) {
                (Ok(terms), Ok(sum)) => terms.push((reactant.name.clone(), sum)),
                (Ok(_), Err(error)) => *all = Err(format!("{}: {error}", reactant.name)),
                (Err(_), _) => {}
            }
        }
    }
    (out, levels)
}

type AtRest = (
    Vec<Result<PathSum, SiError>>,
    Option<Result<Vibrations, SiError>>,
);

/// The sums of the molecule at rest at `system.x_ts`. With `levels` also its
/// vibrations, on the near side of a mirror where there is one.
fn at_rest<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    stiffest: f64,
    motions: &[Generator],
    wanted: &[(f64, f64)],
    levels: Option<Option<&Mirror>>,
) -> AtRest {
    let root = system.masses.iter().map(|m| m.sqrt()).collect();
    let mut along = PathDerivatives::at_rest(system.x_ts, root, motions);
    let path = Path::Rest(system.x_ts);
    let sums = (wanted.iter())
        .map(|&(beta, settled)| {
            let settings = PathSettings {
                settled,
                ..PathSettings::default()
            };
            path_sum_with(
                pes, system, beta, stiffest, motions, &path, &settings, &mut along,
            )
        })
        .collect();
    let levels = levels.map(|mirror| Vibrations::new(pes, system, &mut along, false, mirror));
    (sums, levels)
}

/// Combine the path of `row` with its reactants and with the formula that the
/// row recommends.
pub(super) fn finish(
    row: &mut RateRecord,
    beta: f64,
    reactants: &mut impl FnMut(f64) -> Reactants,
) {
    let base = Base::of(row);
    let straightens = crossover::straightening_shift(row);
    let Some(summary) = &mut row.anharmonic else {
        return;
    };
    if summary.parts.is_empty() {
        return;
    }
    let Some(base) = base else {
        summary.refusal = Some("this row has no rate to correct".to_string());
        return;
    };
    let parts = std::mem::take(&mut summary.parts);
    if base.holds_mode && parts.crossing.is_some() {
        summary.refusal = Some(
            "the orbit is unstable against the integrated mode, and the integral over the energy \
             next to the crossover needs stable ones"
                .to_string(),
        );
        return;
    }
    // A mode counts as integrated only where both its integral and the first order
    // of that integral are known. The levels of the vibrations hold it otherwise.
    let solved = parts.vibrations.is_some();
    let integral = base
        .integral
        .filter(|_| summary.path_of_integrated_mode.is_some() && !solved);
    if integral.is_none() && !base.holds_mode {
        if let Some((mode, nearest)) =
            (summary.path_of_integrated_mode.take()).zip(summary.nearest.as_mut())
        {
            *nearest += mode;
        }
        summary.integrates = None;
    }
    let (integral, integral_bar) = integral.unwrap_or((0.0, Some(0.0)));
    let terms = match reactants(beta) {
        Ok(terms) => terms,
        Err(reason) => {
            summary.refusal = Some(format!("the reactants: {reason}"));
            return;
        }
    };
    // Less what the integrated mode adds to it, the sum with every mode is the one
    // without that mode, and its own errors cancel.
    let of_path = (parts.without_mode.as_ref())
        .filter(|_| summary.path_of_integrated_mode.is_some())
        .or(parts.orbit.as_ref());
    if let Some(sum) = of_path {
        summary.add_bars(sum);
    }
    let apart = Apart::of(&terms).gamma;
    for (name, sum) in &terms {
        summary.count(sum);
        summary.reactants.push(ReactantTerm {
            name: name.clone(),
            value: sum.gamma,
            vibrations: None,
        });
    }
    let mut vibrations = 0.0;
    if let Some(levels) = &parts.vibrations {
        let known = (levels
            .saddle
            .as_ref()
            .map_err(|why| format!("the saddle: {why}")))
        .and_then(|saddle| {
            let reactants = levels.reactants.as_ref();
            Ok((
                saddle,
                reactants.map_err(|why| format!("the reactants: {why}"))?,
            ))
        });
        let (saddle, reactants) = match known {
            Ok(known) => known,
            Err(reason) => {
                summary.refusal = Some(format!("the vibrations at {reason}"));
                return;
            }
        };
        vibrations = saddle.vibrations.beyond_first_order(beta);
        for (term, (value, [energies, hvps])) in summary.reactants.iter_mut().zip(reactants) {
            term.vibrations = Some(*value);
            vibrations -= value;
            summary.evaluations.forces += energies;
            summary.evaluations.hvps += hvps;
        }
        summary.vibrations = Some(vibrations);
    }
    let integrated = summary.path_of_integrated_mode.unwrap_or(0.0);
    let (whole, resummation, leading);
    if let Some(row) = &parts.crossing {
        let mut at = |betas: &[f64]| -> Result<Vec<Apart>, String> {
            (betas.iter())
                .map(|beta| {
                    let terms = reactants(*beta).map_err(|why| format!("the reactants: {why}"))?;
                    terms.iter().for_each(|(_, sum)| summary.count(sum));
                    Ok(Apart::of(&terms))
                })
                .collect()
        };
        let [tops, orbits] = row.crossing.betas();
        let through = at(&tops)
            .and_then(|tops| Ok((tops, at(&orbits)?)))
            .and_then(|(tops, orbits)| {
                let row_of = Apart::of(&terms);
                let reactants = Reactant {
                    row: row_of,
                    tops,
                    orbits,
                };
                (row.crossing.through(row, &reactants)).map_err(|error| error.to_string())
            });
        let through = match through {
            Ok(through) => through,
            Err(reason) => {
                summary.refusal = Some(reason);
                return;
            }
        };
        let [with, linear, without] = through.ln_kappa;
        summary.bar.orbits = Some(row.crossing.bar + through.fewer);
        summary.bar.noise = Some(noise_bar(&through.noise));
        summary.bar.step = Some(through.step);
        summary.bar.beads = Some(summary.bar.beads.unwrap_or(0.0) + through.beads);
        (whole, leading) = (with - base.ln_kappa, without - base.ln_kappa);
        resummation = with - linear;
        summary.path = (through.path).map(|path| (path.orbits_whole / path.orbits).ln());
        summary.saddle = through.path.map(|path| path.top_first);
        summary.crossover_shape = Some(leading);
    } else {
        for (_, sum) in &terms {
            summary.add_bars(sum);
        }
        let gamma = parts.orbit.map_or(0.0, |sum| sum.gamma);
        (whole, leading, resummation) = (gamma - apart, 0.0, 0.0);
        summary.path = Some(gamma);
    }
    let mut numerical = summary.numerical() + parts.of_mode_bar;
    let correction = whole - integrated + vibrations;
    // The term belongs to the sum without the integrated mode, where there is one.
    let same_sum = parts.without_mode.is_none() || summary.path_of_integrated_mode.is_some();
    let mut stiff_bar = 0.0;
    // Why there is no corrected rate, and why the term is missing in one.
    let (mut stiff_warning, mut stiff_note) = (None, None);
    match parts.stiff.filter(|_| same_sum) {
        None | Some(Beyond::Nothing) => {}
        Some(Beyond::Found(found)) => {
            stiff_bar = MISSED_OF_STIFF * found.value.abs();
            numerical += found.beads_bar + found.step.abs();
            summary.stiff_vibrations = Some(found.value);
            summary.stiff_first_order = Some(found.share);
            summary.bar.stiff_vibrations = Some(stiff_bar);
            summary.beads = summary.beads.max(Some(found.beads));
            if found.value.abs() > LARGEST_STIFF {
                stiff_warning = Some(format!(
                    "the stiff vibrations across the path change the rate by {:+.2} beyond the \
                     first order, above the size limit {LARGEST_STIFF} of that term",
                    found.value
                ));
            }
        }
        Some(Beyond::Lost(share, reason)) => {
            summary.stiff_first_order = Some(share);
            stiff_warning = Some(format!(
                "the zero-point energy of the stiff vibrations across the path moves the path, and \
                 no path with this force was found: {reason}"
            ));
        }
        Some(Beyond::Skipped(reason)) => {
            stiff_note = Some(format!(
                "what the stiff vibrations across the path do beyond the first order was not \
                 calculated: {reason}"
            ));
        }
    }
    // Without the shape that the uniform formula continues to where there is no orbit.
    let next = correction - leading;
    let mode = summary.largest_mode.unwrap_or(0.0);
    let push = summary.bar.zero_point_push.unwrap_or(0.0);
    // The shared orbits are summed with every mode, and a mode that is large there
    // spoils that integral also where its own integral is known.
    let integrated_through = parts.crossing.is_some() && summary.integrates.is_some();
    let next_order = [correction, next, mode, resummation, push]
        .into_iter()
        .fold(0.0_f64, |most, part| most.max(part.abs()))
        + stiff_bar;
    summary.size = Some(correction);
    summary.margin = if solved { numerical } else { 0.0 };
    summary.bar.numerical = Some(numerical);
    summary.bar.next_order = Some(next_order);
    summary.bar.resummation = Some(resummation);
    let straight = straightens.map(|shift| {
        format!(
            "a bend of the orbit is soft, because the orbit is near the temperature where it \
             straightens. The integral over the bend moves the recommended rate by {shift:+.2}, and \
             this correction has the bend to first order only"
        )
    });
    let large = if mode.abs() > LARGEST_PART && solved {
        Some(format!(
            "one soft mode gives {mode:+.2} of the first order of the nearest orbit, above the size \
             limit {LARGEST_PART}"
        ))
    } else if correction.abs() > LARGEST_PART && solved {
        Some(format!(
            "the correction of {correction:+.2} is above the size limit {LARGEST_PART}"
        ))
    } else if solved {
        None
    } else if mode.abs() > LARGEST_PART && integrated_through {
        Some(format!(
            "next to the crossover the integral over the energy takes the integrated mode to first \
             order too, and there it gives {mode:+.2} of the correction of {correction:+.2}, above \
             the size limit {LARGEST_PART}"
        ))
    } else if mode.abs() > LARGEST_PART {
        Some(format!(
            "one soft mode of the path gives {mode:+.2} of the correction of {correction:+.2}, above \
             the size limit {LARGEST_PART}. Integrate that mode, with bend_integral where it is a \
             degenerate bend"
        ))
    } else if push.abs() > LARGEST_PART {
        Some(format!(
            "the zero-point energy across the path pushes the path along itself and gives {push:+.2} \
             of the correction of {correction:+.2}, above the size limit {LARGEST_PART}"
        ))
    } else if correction.abs().max(next.abs()) > LARGEST_PART {
        let of = if next.abs() > correction.abs() {
            format!("{next:+.2} in the correction of {correction:+.2}")
        } else {
            format!("{correction:+.2}")
        };
        Some(format!(
            "the first order of {of} is above the size limit {LARGEST_PART}"
        ))
    } else {
        None
    };
    // A number without a use has no place beside those that have one.
    summary.correction = Some(correction).filter(|_| large.is_none());
    let size = large.or(stiff_warning).or_else(|| {
        (!(numerical <= LARGEST_NUMERICAL))
            .then(|| format!("the numerical error of {numerical:.2} is above {LARGEST_NUMERICAL}"))
    });
    summary.warning = match (straight, size) {
        (Some(one), Some(other)) => Some(format!("{one}. Also, {other}")),
        (one, other) => one.or(other),
    };
    summary.formula = Some(base.formula);
    summary.formula_ln_kappa = Some(base.ln_kappa);
    summary.integrated_mode = summary.integrates.map(|_| integral);
    if summary.warning.is_some() {
        return;
    }
    let stiff = summary.stiff_vibrations.unwrap_or(0.0);
    summary.ln_kappa = Some(base.ln_kappa + integral + correction + stiff);
    // Next to the crossover the value of the formula cancels, and with it its bar.
    let formula_bar = parts.crossing.as_ref().map_or(base.bar, |_| Some(0.0));
    summary.ln_kappa_bar = (formula_bar.zip(integral_bar)).map(|(bar, own)| bar + own + numerical);
    summary.ln_kappa_bar_leaves_out = summary.ln_kappa_bar.map(|_| HIGHER_ORDERS);
    summary.warning = stiff_note;
}

/// The rate that the correction belongs to.
struct Base {
    formula: &'static str,
    ln_kappa: f64,
    /// Error of the calculation. The first order along the path, which the bar
    /// of the uniform formula estimates, is in the correction.
    bar: Option<f64>,
    /// `formula` is the rate integrated over a soft mode, about an orbit that is
    /// unstable against it.
    holds_mode: bool,
    /// Change of `ln κ` by the integral over a soft mode that `formula` keeps
    /// harmonic, and its own error where that is known. The recommended rate can
    /// hold it already.
    integral: Option<(f64, Option<f64>)>,
}

impl Base {
    fn of(row: &RateRecord) -> Option<Self> {
        let best = crossover::best(row)?;
        if let Some(formula) = crossover::integrated_formula(row) {
            return Some(Self {
                formula: formula.name(),
                // The recommended one can have the potential of the other soft modes,
                // which the first order has too.
                ln_kappa: row.ln_kappa?,
                bar: best.numerical,
                holds_mode: true,
                integral: None,
            });
        }
        // Where the row recommends the plain rate, the uniform one agrees with it
        // within a bar that is wider than the one here. What the continued shape
        // and the choice of orbits change is not in the correction. What the uniform
        // rate can have of the push of the zero-point energy is in it.
        let uniform = row.uniform.as_ref().and_then(|own| {
            let parts = [own.bar.continuation, own.bar.orbits, own.bar.numerical];
            let without_push = own.ln_kappa? - own.zero_point_push.unwrap_or(0.0);
            Some((without_push, parts.into_iter().sum()))
        });
        let (formula, ln_kappa, bar) = match uniform {
            Some((ln_kappa, bar)) => (Formula::Uniform, ln_kappa, bar),
            None => (Formula::Plain, row.ln_kappa?, row.stopping_bar.total),
        };
        let bend = (row.bend.as_ref()).map(|own| {
            let bar = &own.integrated.bar;
            (bar.total, bar.gaussian)
        });
        let turn = (row.internal_rotation.as_ref()).map(|own| {
            let bar = &own.integrated.bar;
            (bar.total, bar.gaussian)
        });
        // The integral over the mode of an orbit starts from its plain rate.
        let of_orbit = || {
            let shift = crossover::soft_shift(row).filter(|_| !crossover::plain_is_wrong(row))?;
            let (total, own) = bend.or(turn)?;
            Some((shift, total.zip(own).map(|(total, own)| total - own)))
        };
        Some(Self {
            formula: formula.name(),
            ln_kappa,
            bar,
            holds_mode: false,
            integral: (crossover::shift_at_rest(row).map(|(shift, bar)| (shift, Some(bar))))
                .or_else(of_orbit),
        })
    }
}

/// Append the correction to the CSV form of the report.
pub(super) fn add_columns(report: &WorkflowReport, text: String) -> Result<String, SiError> {
    if report.results.iter().all(|row| row.anharmonic.is_none()) {
        return Ok(text);
    }
    let failed = |error: csv::Error| SiError::runtime(format!("anharmonic columns: {error}"));
    let mut reader = csv::Reader::from_reader(text.as_bytes());
    let mut writer = csv::Writer::from_writer(Vec::new());
    let mut header = reader.headers().map_err(failed)?.clone();
    header.extend([
        "anharmonic_correction",
        "anharmonic_bar_numerical",
        "anharmonic_bar_next_order",
        "anharmonic_bar_orbits",
        "anharmonic_bar_resummation",
        "anharmonic_bar_zero_point_push",
        "anharmonic_bar_stiff_vibrations",
        "anharmonic_stiff_vibrations",
        "anharmonic_stiff_first_order",
        "anharmonic_formula",
        "anharmonic_formula_ln_kappa",
        "anharmonic_integrates",
        "anharmonic_integrated_mode",
        "anharmonic_crossover_shape",
        "anharmonic_vibrations",
        "anharmonic_path",
        "anharmonic_path_of_integrated_mode",
        "anharmonic_saddle",
        "anharmonic_reactants",
        "anharmonic_largest_mode",
        "anharmonic_ln_kappa",
        "anharmonic_ln_kappa_bar",
        "anharmonic_warning",
        "anharmonic_refusal",
    ]);
    writer.write_record(&header).map_err(failed)?;
    for (record, row) in reader.records().zip(&report.results) {
        let mut record = record.map_err(failed)?;
        let own = row.anharmonic.clone().unwrap_or_default();
        let reactants =
            (own.size).map(|_| own.reactants.iter().fold(0.0, |sum, term| sum + term.value));
        for cell in [
            optional(own.correction),
            optional(own.bar.numerical),
            optional(own.bar.next_order),
            optional(own.bar.orbits),
            optional(own.bar.resummation),
            optional(own.bar.zero_point_push),
            optional(own.bar.stiff_vibrations),
            optional(own.stiff_vibrations),
            optional(own.stiff_first_order),
            own.formula.unwrap_or_default().to_string(),
            optional(own.formula_ln_kappa),
            own.integrates.unwrap_or_default().to_string(),
            optional(own.integrated_mode),
            optional(own.crossover_shape),
            optional(own.vibrations),
            optional(own.path),
            optional(own.path_of_integrated_mode),
            optional(own.saddle),
            optional(reactants),
            optional(own.largest_mode),
            optional(own.ln_kappa),
            optional(own.ln_kappa_bar),
            own.warning.unwrap_or_default(),
            own.refusal.unwrap_or_default(),
        ] {
            record.push_field(&cell);
        }
        writer.write_record(&record).map_err(failed)?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("anharmonic columns: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::{execute, run_generic_monitored, SurfaceSnapshot};
    use crate::node_hessians::random_sign;
    use crate::pes::{DirectionalProduct, PesDeriv};
    use crate::AsymmetricEckart;
    use std::f64::consts::PI;

    const CROSSOVER: f64 = 300.0;

    #[test]
    fn a_correction_far_below_the_crossover_keeps_its_value_and_has_a_warning() {
        let settled = |ratio, correction, warning: Option<&str>| {
            let mut row = RateRecord {
                anharmonic: Some(AnharmonicSummary {
                    size: correction,
                    ratio: Some(1.0 / ratio),
                    ln_kappa: correction,
                    warning: warning.map(str::to_string),
                    ..AnharmonicSummary::default()
                }),
                ..RateRecord::default()
            };
            warn_in_the_cold(std::slice::from_mut(&mut row));
            let own = row.anharmonic.expect("correction");
            assert_eq!(own.ln_kappa, correction);
            own.warning
        };
        let cold = settled(0.587, Some(0.4), None).expect("a warning");
        assert!(cold.contains("not reliable at 0.59"), "{cold}");
        let both = settled(0.44, Some(0.6), Some("too large")).expect("a warning");
        assert!(
            both.starts_with("too large. Also, the correction is not reliable"),
            "{both}"
        );
        assert_eq!(settled(0.6, Some(0.4), None), None);
        assert_eq!(settled(0.44, None, None), None);
    }

    #[test]
    fn the_push_of_the_zero_point_energy_counts_once() {
        let mut row = crossover::tests::row(1.0, 0.8);
        row.uniform = Some(crossover::UniformSummary {
            ln_kappa: Some(2.0),
            zero_point_push: Some(0.3),
            ..Default::default()
        });
        assert_eq!(Base::of(&row).unwrap().ln_kappa, 1.7);
        row.uniform.as_mut().unwrap().zero_point_push = None;
        assert_eq!(Base::of(&row).unwrap().ln_kappa, 2.0);
    }

    /// Without an error bar the integral over the soft mode still belongs to the
    /// corrected rate.
    #[test]
    fn an_unknown_bar_keeps_the_integral_over_the_soft_mode() {
        let mut row = crossover::tests::row(1.0, 0.8);
        let bar = &mut row.bend.as_mut().unwrap().integrated.bar;
        (bar.total, bar.gaussian) = (Some(0.03), Some(0.01));
        let (shift, bar) = Base::of(&row).unwrap().integral.unwrap();
        assert!((bar.unwrap() - 0.02).abs() < 1.0e-15);
        row.stopping_bar.products_failure = Some("no answer".to_string());
        row.forget_bars();
        assert_eq!(Base::of(&row).unwrap().integral, Some((shift, None)));
    }

    /// The errors of the sum with every mode cancel only where the integral over the
    /// mode takes its first order off.
    #[test]
    fn the_numerical_error_is_that_of_the_sum_in_the_correction() {
        let of = |gamma, beads_bar| PathSum {
            gamma,
            beads_bar,
            ..PathSum::default()
        };
        let finished = |integrated: bool| {
            let mut row = crossover::tests::row(1.0, 0.8);
            if !integrated {
                row.bend = None;
            }
            row.anharmonic = Some(AnharmonicSummary {
                integrates: Some("bend"),
                path_of_integrated_mode: Some(0.1),
                parts: Parts {
                    orbit: Some(of(0.3, 0.04)),
                    without_mode: Some(of(0.2, 0.01)),
                    ..Parts::default()
                },
                ..AnharmonicSummary::default()
            });
            finish(&mut row, 1.0, &mut |_| Ok(Vec::new()));
            let own = row.anharmonic.expect("correction");
            (own.correction.unwrap(), own.bar.numerical.unwrap())
        };
        for (integrated, correction, bar) in [(true, 0.2, 0.01), (false, 0.3, 0.04)] {
            let found = finished(integrated);
            assert!((found.0 - correction).abs() < 1e-15, "{found:?}");
            assert!((found.1 - bar).abs() < 1e-15, "{found:?}");
        }
    }

    /// The correction has the bend to first order, and the recommended rate has the
    /// integral over it.
    #[test]
    fn a_bend_that_moves_the_recommended_rate_leaves_no_corrected_one() {
        let finished = |formula| {
            let mut row = crossover::tests::row(1.0, 0.8);
            row.bend = None;
            row.straightening = Some(crate::workflow::StraighteningSummary {
                same_shape: true,
                shift: Some(-0.2),
                ..Default::default()
            });
            row.recommended = Some(crossover::tests::best(formula, 0.8));
            row.anharmonic = Some(AnharmonicSummary {
                parts: Parts {
                    orbit: Some(PathSum {
                        gamma: 0.1,
                        ..PathSum::default()
                    }),
                    ..Parts::default()
                },
                ..AnharmonicSummary::default()
            });
            finish(&mut row, 1.0, &mut |_| Ok(Vec::new()));
            row.anharmonic.expect("correction")
        };
        let moved = finished(Formula::BendIntegrated);
        assert_eq!((moved.formula_ln_kappa, moved.ln_kappa), (Some(1.0), None));
        let warning = moved.warning.expect("the bend is soft");
        assert!(warning.contains("by -0.20"), "{warning}");
        let held = finished(Formula::Plain);
        assert_eq!((held.ln_kappa, held.warning), (Some(1.1), None));
    }

    /// The barrier `y/(1+y) V∞ + 4 V0 y/(1+y)²` with the given `V1/kTc` and
    /// `V∞/V1`, in atomic units.
    struct Asymmetric {
        surface: AsymmetricEckart,
        top: (f64, f64),
    }

    impl Asymmetric {
        fn new(height: f64, asymptote: f64) -> Self {
            Self::of_mass(height, asymptote, 1837.0)
        }

        /// The barrier of a heavier particle is narrower.
        fn of_mass(height: f64, asymptote: f64, mass: f64) -> Self {
            let beta_c = 1.0 / (KB_DEFAULT * CROSSOVER);
            // V1 = (A + B)²/4B with A = V∞ and B = 4 V0.
            let v1 = height / beta_c;
            let a = asymptote * v1;
            let b = v1 * (1.0 + (1.0 - asymptote).sqrt()).powi(2);
            let mut surface = AsymmetricEckart {
                barrier: 0.25 * b,
                asymptote: a,
                width: 1.0,
                mass,
            };
            // The curvature falls as the square of the width.
            let (x, _) = surface.top().unwrap();
            let curvature = -surface.directional(&[x], &[1.0]).unwrap().value[0];
            surface.width = (curvature / mass).sqrt() * beta_c / (2.0 * PI);
            let top = surface.top().unwrap();
            Self { surface, top }
        }

        /// `ln κ` from the closed form of the transmission.
        fn exact(&self, beta: f64) -> f64 {
            let AsymmetricEckart {
                barrier,
                asymptote,
                width,
                mass,
            } = self.surface;
            let wave = |energy: f64| PI * width * (2.0 * mass * energy).sqrt();
            let height = (wave(4.0 * barrier).powi(2) - PI * PI).sqrt();
            let floor = asymptote.max(0.0);
            let top = self.top.1;
            let steps = 200_000;
            let step = (top - floor + 45.0 / beta) / steps as f64;
            let flux = (0..steps).map(|i| {
                let energy = floor + (i as f64 + 0.5) * step;
                let (a, d) = (wave(energy), wave(energy - asymptote));
                let most = (a + d).max(height);
                let half = |x: f64| (x - most).exp() + (-x - most).exp();
                (half(a + d) - half(a - d)) / (half(a + d) + half(height))
                    * (-beta * (energy - top)).exp()
            });
            (beta * step * flux.sum::<f64>()).ln()
        }

        fn rows(&mut self, ratios: &[f64]) -> Vec<RateRecord> {
            self.monitored(ratios, |_| SurfaceSnapshot::default())
        }

        fn monitored(
            &mut self,
            ratios: &[f64],
            monitor: impl FnMut(&mut AsymmetricEckart) -> SurfaceSnapshot,
        ) -> Vec<RateRecord> {
            let mut surface = self.surface.clone();
            self.on(&mut surface, ratios, monitor)
        }

        fn on<P: Pes + Send>(
            &self,
            surface: &mut P,
            ratios: &[f64],
            monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
        ) -> Vec<RateRecord> {
            let mut rows = self.unfinished(surface, ratios, monitor);
            for row in &mut rows {
                finish(row, 1.0 / (KB_DEFAULT * row.temperature_k), &mut |_| {
                    Ok(Vec::new())
                });
            }
            rows
        }

        fn unfinished<P: Pes + Send>(
            &self,
            surface: &mut P,
            ratios: &[f64],
            monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
        ) -> Vec<RateRecord> {
            let temperatures: Vec<f64> = ratios.iter().map(|ratio| CROSSOVER / ratio).collect();
            let config: WorkflowConfig = toml::from_str(&format!(
                "schema_version = 1\ntemperatures = {temperatures:?}\nuniform = true\n\
                 [system]\nname = \"asymmetric\"\n[anharmonic]\n\
                 [pes]\nkind = \"eckart\"\nopacity = 12.0\ncrossover_temperature = {CROSSOVER:?}\n"
            ))
            .unwrap();
            let mut report = execute(
                &WorkflowConfig {
                    uniform: Some(false),
                    anharmonic: None,
                    temperatures: vec![200.0],
                    ..config.clone()
                },
                WorkflowCommand::Rate,
            )
            .unwrap();
            report.results.clear();
            let line = Geometry {
                symbols: vec!["H".to_string()],
                coordinates_bohr: vec![self.top.0],
                masses_au: vec![self.surface.mass],
                cell_angstrom: [0.0; 9],
                periodic_axes: [false; 3],
                fixed: vec![false],
            };
            run_generic_monitored(
                &config,
                WorkflowCommand::Rate,
                &line,
                self.top.1,
                surface,
                &mut report,
                monitor,
                |_, _, _, _, _| Ok(crate::workflow::ProductError::Estimate(Some(0.0))),
            );
            report.results
        }
    }

    /// The rate over a barrier without anything across it is known. The sum about the
    /// orbit is not what the plain rate misses next to the crossover, and the integral
    /// over the energy is.
    #[test]
    fn the_integral_through_the_crossover_is_what_the_plain_rate_misses() {
        let mut barrier = Asymmetric::new(12.0, 0.0);
        let masses = [barrier.surface.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[barrier.top.0],
            e_ts: barrier.top.1,
            molecule: false,
            periodic: false,
        };
        let rigid = Rigid::of(&mut barrier.surface, &system).expect("the modes");
        let mut shared = None;
        for ratio in [1.1, 1.2, 1.35] {
            let beta = ratio * rigid.beta_c;
            let (plain, orbit) =
                crate::anharmonic::tests::orbit_of(&mut barrier.surface, &system, beta);
            let miss = barrier.exact(beta) - plain;
            let path = Path::Orbit {
                orbit: &orbit,
                held: Held::Nothing,
            };
            let about = rigid.sum(&mut barrier.surface, &system, beta, &path);
            let mut beyond = |beta: f64| {
                let options = ColdOptions::default;
                rigid.beyond_plain(
                    &mut barrier.surface,
                    &system,
                    beta,
                    plain,
                    &options,
                    &mut shared,
                )
            };
            let (change, error) = beyond(beta).expect("next to the crossover");
            println!(
                "{ratio} {miss} {change} {error:.1e} {:?}",
                about.as_ref().map(|sum| sum.gamma)
            );
            assert!((change - miss).abs() < error, "{change} {miss}");
            assert!((about.expect("sum").gamma - miss).abs() > 0.1);
            assert_eq!(beyond(1.6 * rigid.beta_c), None);
        }
    }

    /// Products only, with an error of the size `noise` and a random sign for a
    /// vector of length one. As in a difference of forces along the unit vector, the
    /// error is as long as the vector.
    struct Noisy {
        surface: AsymmetricEckart,
        noise: f64,
        random: u64,
    }

    impl Pes for Noisy {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.surface.evaluate(xs, n, d, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let mut out = self.surface.directional(x, v)?;
            out.value[0] += random_sign(&mut self.random, self.noise * v[0].abs());
            (out.cubic, out.quartic) = (Vec::new(), Vec::new());
            Ok(out)
        }
    }

    /// The fit through the orbits and the barrier tops magnifies the noise. Next to
    /// the crossover the value of the uniform formula cancels in the corrected rate,
    /// so the bar is that of the corrected rate. The correction alone also has the
    /// noise of that formula, which was large with the last seed. The test fails
    /// when the noise part of the bar is a third too small.
    #[test]
    fn noise_in_the_products_is_in_the_bar_next_to_the_crossover() {
        let barrier = Asymmetric::new(22.0, -3.0);
        let ratios = [0.4, 0.8, 1.02, 1.22];
        let rows = |noise, random| -> Vec<(f64, AnharmonicBar)> {
            let mut surface = Noisy {
                surface: barrier.surface.clone(),
                noise,
                random,
            };
            (barrier.on(&mut surface, &ratios, |_| SurfaceSnapshot::default()))
                .into_iter()
                .map(|row| row.anharmonic.expect("a correction"))
                .map(|own| (own.ln_kappa.expect("a value"), own.bar))
                .collect()
        };
        let quiet = rows(0.0, 0);
        let draws: Vec<_> = (1000..1016)
            .chain([500_023])
            .map(|random| rows(1e-8, random))
            .collect();
        let count = draws.len() as f64;
        for (k, (value, still)) in quiet.iter().enumerate() {
            let (mut squares, mut bars) = (0.0, 0.0);
            for (noisy, bar) in draws.iter().map(|rows| rows[k]) {
                let numerical = bar.numerical.unwrap() + still.numerical.unwrap();
                assert!((noisy - value).abs() < numerical, "{noisy} {value} {bar:?}");
                squares += (noisy - value).powi(2);
                bars += bar.noise.unwrap() / count;
            }
            let typical = (squares / count).sqrt();
            // By its construction the part is four times the typical error.
            assert!(bars > 2.5 * typical, "{} {bars} {typical}", ratios[k]);
        }
    }

    /// The rows share the orbits, and each has them with weights of its own.
    #[test]
    fn every_row_next_to_the_crossover_has_its_own_error_of_the_difference_step() {
        let barrier = Asymmetric::of_mass(22.0, -3.0, 20.0 * 1837.0);
        let ratios = [0.4, 0.8, 1.02, 1.22];
        let rows = |records: Vec<RateRecord>| -> Vec<(f64, AnharmonicBar)> {
            (records.into_iter())
                .map(|row| row.anharmonic.expect("a correction"))
                .map(|own| (own.correction.expect("a value"), own.bar))
                .collect()
        };
        let mut products = Noisy {
            surface: barrier.surface.clone(),
            noise: 0.0,
            random: 0,
        };
        let differences = rows(barrier.on(&mut products, &ratios, |_| SurfaceSnapshot::default()));
        let mut surface = barrier.surface.clone();
        let exact = rows(barrier.on(&mut surface, &ratios, |_| SurfaceSnapshot::default()));
        let steps: Vec<f64> = (differences.iter())
            .map(|(_, bar)| bar.step.unwrap())
            .collect();
        for ((value, bar), (exact, own)) in differences.iter().zip(&exact) {
            assert_eq!(own.step, Some(0.0));
            let step = bar.step.unwrap();
            assert!(step > 1e-5, "{steps:?}");
            assert!((value - exact).abs() < step, "{value} {exact} {bar:?}");
        }
        let least = steps.iter().copied().fold(f64::INFINITY, f64::min);
        let largest = steps.iter().copied().fold(0.0, f64::max);
        assert!(largest > 1.5 * least, "{steps:?}");
    }

    /// The shape of this orbit changes with temperature, so that a rate that
    /// continues it past the crossover, or that joins two forms there, is seen
    /// to be wrong.
    #[test]
    fn the_corrected_rate_is_exact_through_the_crossover_of_an_asymmetric_barrier() {
        // From 2.5 to 0.7 T_c and on past the end of the energy integral.
        let ratios = [
            0.4, 0.667, 0.8, 0.88, 0.98, 1.0, 1.02, 1.05, 1.1, 1.22, 1.36, 1.499, 1.501, 1.65, 2.1,
        ];
        for (height, asymptote, limit) in [
            (12.0, -1.0, 0.012),
            (22.0, -3.0, 0.005),
            (12.0, 0.5, 0.03),
            (7.0, -1.0, 0.022),
            (30.0, 0.3, 0.006),
        ] {
            let mut barrier = Asymmetric::new(height, asymptote);
            let mut last: Option<f64> = None;
            for (ratio, row) in ratios.iter().zip(barrier.rows(&ratios)) {
                let exact = barrier.exact(1.0 / (KB_DEFAULT * row.temperature_k));
                let own = row.anharmonic.unwrap();
                let at = format!("V = {height}, {asymptote}, β/β_c = {ratio}: {own:?}");
                assert_eq!(own.warning, None, "{at}");
                let error = own.ln_kappa.unwrap() - exact;
                let before = own.formula_ln_kappa.unwrap() - exact;
                assert!(error.abs() < limit, "{error} {at}");
                assert!(error.abs() < 0.2 * before.abs(), "{error} {before} {at}");
                let bar = own.bar.numerical.unwrap() + own.bar.next_order.unwrap();
                assert!(error.abs() < bar, "{error} {bar} {at}");
                let step = last.map_or(0.0, |last| (error - last).abs());
                println!("{height} {asymptote} {ratio} {before:+.4} {error:+.4} {step:.4}");
                assert!(step < limit, "a step of {step} {at}");
                last = Some(error);
            }
        }
    }

    /// The bar is the largest of three, and a missing one stays missing.
    #[test]
    fn the_recommended_bar_is_at_least_as_large_as_the_first_order() {
        let charged = |bar, size, nearest, reactants: &[f64]| {
            let mut row = crossover::tests::row(1.0, 0.8);
            row.recommended = Some(crossover::Recommendation {
                bar,
                ..crossover::tests::best(crossover::Formula::Plain, 1.0)
            });
            let reactants = reactants.iter().map(|value| ReactantTerm {
                name: "well".to_string(),
                value: *value,
                vibrations: None,
            });
            row.anharmonic = Some(AnharmonicSummary {
                size,
                nearest,
                reactants: reactants.collect(),
                ..AnharmonicSummary::default()
            });
            charge(std::slice::from_mut(&mut row));
            let own = row.anharmonic.expect("first order");
            (row.recommended.expect("rate").bar, own.bar.recommended)
        };
        assert_eq!(
            charged(Some(0.5), Some(-0.25), Some(2.0), &[0.25]),
            (Some(0.5), Some(0.0))
        );
        assert_eq!(
            charged(Some(0.125), Some(-0.25), Some(2.0), &[0.125]),
            (Some(0.25), Some(0.125))
        );
        assert_eq!(
            charged(Some(0.125), Some(0.0), None, &[-0.25, -0.25]),
            (Some(0.5), Some(0.375))
        );
        assert_eq!(
            charged(Some(0.125), None, Some(-1.0), &[0.25]),
            (Some(1.0), Some(0.875))
        );
        assert_eq!(charged(Some(0.125), None, None, &[]), (Some(0.125), None));
        assert_eq!(charged(None, Some(0.25), None, &[]), (None, None));
    }

    /// Next to the crossover the numerical error of the correction and what the
    /// vibrations of the reactants add are in the bar as well.
    #[test]
    fn the_recommended_bar_has_the_error_of_the_correction_and_the_vibrations() {
        let own = |margin, nearest| AnharmonicSummary {
            size: Some(-0.25),
            margin,
            nearest,
            ..AnharmonicSummary::default()
        };
        assert_eq!(own(0.125, Some(1.0)).floor(), Some(0.375));
        // A correction with no known error says nothing.
        assert_eq!(own(f64::INFINITY, Some(1.0)).floor(), Some(1.0));
        assert_eq!(own(f64::INFINITY, None).floor(), None);
        let mut with = own(0.125, None);
        with.reactants = vec![ReactantTerm {
            name: "well".to_string(),
            value: 0.375,
            vibrations: Some(0.125),
        }];
        assert_eq!(with.floor(), Some(0.5));
    }

    /// A row whose orbits give no correction still knows the first order of the path.
    #[test]
    fn a_row_without_a_correction_has_the_first_order_of_the_nearest_orbit() {
        let barrier = Asymmetric::new(12.0, -1.0);
        let mut surface = barrier.surface.clone();
        let ratios = [0.8, 1.2, 1.65];
        let mut rows = barrier.unfinished(&mut surface, &ratios, |_| SurfaceSnapshot::default());
        for (row, nearest) in rows.iter_mut().zip([1.06, 1.22, 1.65]) {
            let parts = &row.anharmonic.as_ref().unwrap().parts;
            let gamma = parts.crossing.as_ref().map_or_else(
                || parts.orbit.unwrap().gamma,
                |own| {
                    let mut orbits = own.crossing.orbits.iter();
                    let one = orbits.find(|(sample, _)| sample.ratio == nearest);
                    one.unwrap().1.gamma
                },
            );
            finish(row, 1.0, &mut |_| Err("no minimum".to_string()));
            let own = row.anharmonic.as_ref().unwrap();
            assert!(own.refusal.is_some() && own.size.is_none(), "{own:?}");
            assert_eq!(own.floor(), Some(gamma.abs()));
        }
    }

    /// On a barrier with a foot the energy of the cold orbits levels off, and their
    /// first order grows without limit. The rows above them do not need it.
    #[test]
    fn a_low_barrier_with_a_foot_keeps_its_corrected_rate() {
        let ratios = [0.8, 0.95, 1.1, 1.3, 1.5];
        // From the transmission with a flat floor beyond each minimum, by Numerov's
        // method, for barriers of so many quanta.
        for (quanta, exact) in [
            (1.25, [1.294, 1.886, 2.588, 3.667, 4.866]),
            (2.0, [1.277, 1.973, 2.926, 4.580, 6.539]),
        ] {
            let mut barrier = Asymmetric::new(12.0, 0.0);
            let frequency = 2.0 * PI * KB_DEFAULT * CROSSOVER;
            // The frequency of the well's own top is 0.4 for the mass one.
            barrier.surface.mass = (0.4 / frequency).powi(2);
            barrier.top = (0.0, quanta * frequency);
            let mut well = crate::doublewell::DoubleWell::new(barrier.top.1);
            let rows = barrier.on(&mut well, &ratios, |_| SurfaceSnapshot::default());
            for ((ratio, exact), row) in ratios.iter().zip(exact).zip(rows) {
                let own = row.anharmonic.unwrap();
                let at = format!("{quanta} quanta, β/β_c = {ratio}: {own:?}");
                let size = own.size.unwrap_or_else(|| panic!("{at}"));
                let error = own.formula_ln_kappa.unwrap() + size - exact;
                let bar = own.bar.numerical.unwrap() + own.bar.next_order.unwrap();
                let before = own.formula_ln_kappa.unwrap() - exact;
                println!(
                    "{quanta} {ratio} {before:+.3} {error:+.3} {size:+.3} {:?}",
                    own.warning
                );
                assert!(
                    error.abs() < bar.min(0.26) && error.abs() < before.abs(),
                    "{error} {bar} {at}"
                );
                // Both limits are for the first order, and the coldest rows reach them.
                assert!(*ratio > 1.2 || own.warning.is_none(), "{at}");
                assert_eq!(own.warning.is_none(), own.ln_kappa.is_some(), "{at}");
            }
        }
    }

    /// A vibration that the path and the reactants share changes no rate. Its first
    /// order grows as the temperature falls, and each orbit has it at its own.
    #[test]
    fn a_vibration_that_takes_no_part_cancels_at_every_row_next_to_the_crossover() {
        let barrier = Asymmetric::new(22.0, -1.0);
        let ratios = [0.4, 0.7, 0.9, 1.0, 1.1, 1.43];
        let beta_c = 1.0 / (KB_DEFAULT * CROSSOVER);
        // Eight stretches of an O-H bond.
        let of = |beta: f64| PathSum {
            gamma: 0.55 * beta / beta_c,
            ..PathSum::default()
        };
        let mut rows = barrier.unfinished(&mut barrier.surface.clone(), &ratios, |_| {
            SurfaceSnapshot::default()
        });
        let value = |row: &RateRecord, reactants: &dyn Fn(f64) -> f64| {
            let mut row = row.clone();
            let beta = 1.0 / (KB_DEFAULT * row.temperature_k);
            finish(&mut row, beta, &mut |beta| {
                Ok(vec![("beside".to_string(), of(reactants(beta)))])
            });
            row.anharmonic.and_then(|own| own.ln_kappa)
        };
        for row in &mut rows {
            let alone = value(row, &|_| 0.0).expect("a corrected rate");
            let row_beta = 1.0 / (KB_DEFAULT * row.temperature_k);
            let own = row.anharmonic.as_mut().expect("a sum");
            let shared = own.parts.crossing.as_mut().expect("the orbits");
            if let Some(sum) = &mut shared.own {
                sum.gamma += of(row_beta).gamma;
            }
            let crossing = Arc::make_mut(&mut shared.crossing);
            for (sum, ratio) in crossing.tops.iter_mut().zip(TOPS) {
                sum.gamma += of(ratio * beta_c).gamma;
            }
            for (sample, sum) in &mut crossing.orbits {
                sum.gamma += of(sample.ratio * beta_c).gamma;
            }
            let beside = value(row, &|beta| beta).expect("a corrected rate");
            assert!((beside - alone).abs() < 1e-9, "{beside} {alone}");
            // Taken off at the temperature of the row it leaves a part, most of all in the
            // heat.
            if row_beta < 0.5 * beta_c {
                let once = value(row, &|_| row_beta).map_or(f64::INFINITY, |once| once - alone);
                assert!(once.abs() > 0.03, "{once}");
            }
        }
    }

    /// What the path and the reactants share can be so large that the fit through the
    /// path alone fails. The rate needs only the difference.
    #[test]
    fn a_path_without_a_fit_of_its_own_keeps_the_corrected_rate() {
        let barrier = Asymmetric::new(22.0, -1.0);
        let beta_c = 1.0 / (KB_DEFAULT * CROSSOVER);
        // Turns the sign of the double pole at the crossover.
        let shared = |ratio: f64| (1.0 - ratio).powi(-2);
        let mut rows = barrier.unfinished(&mut barrier.surface.clone(), &[0.7], |_| {
            SurfaceSnapshot::default()
        });
        let row = &mut rows[0];
        let finished = |row: &RateRecord, reactants: &dyn Fn(f64) -> f64| {
            let mut row = row.clone();
            let beta = 1.0 / (KB_DEFAULT * row.temperature_k);
            finish(&mut row, beta, &mut |beta| {
                let sum = PathSum {
                    gamma: reactants(beta / beta_c),
                    ..PathSum::default()
                };
                Ok(vec![("beside".to_string(), sum)])
            });
            row.anharmonic.expect("a correction")
        };
        let alone = finished(row, &|_| 0.0);
        assert!(alone.path.is_some() && alone.saddle.is_some());
        let own = row.anharmonic.as_mut().expect("a sum");
        let crossing = own.parts.crossing.as_mut().expect("the orbits");
        let crossing = Arc::make_mut(&mut crossing.crossing);
        for (sum, ratio) in crossing.tops.iter_mut().zip(TOPS) {
            sum.gamma += shared(ratio);
        }
        for (sample, sum) in &mut crossing.orbits {
            sum.gamma += shared(sample.ratio);
        }
        let beside = finished(row, &shared);
        assert_eq!(beside.refusal, None);
        assert_eq!((beside.path, beside.saddle), (None, None));
        let change = beside.ln_kappa.expect("a rate") - alone.ln_kappa.expect("a rate");
        assert!(change.abs() < 1e-8, "{change}");
    }

    #[test]
    fn a_finished_row_still_knows_how_far_below_the_crossover_it_is() {
        let mut rows = Asymmetric::new(12.0, -1.0).rows(&[1.6, 2.0]);
        warn_in_the_cold(&mut rows);
        let own = rows.into_iter().map(|row| row.anharmonic.unwrap());
        let warnings: Vec<_> = own.map(|own| own.warning).collect();
        assert_eq!(warnings[0], None);
        let cold = warnings[1].as_ref().expect("a warning");
        assert!(cold.contains("not reliable at 0.50"), "{cold}");
    }

    /// A surface can fail after any of its calls, also between the orbit of a row
    /// and the sums about it.
    #[test]
    fn a_surface_that_failed_leaves_a_reason_and_no_correction() {
        let mut barrier = Asymmetric::new(12.0, -1.0);
        let mut run = |good: usize| {
            let mut looks = 0;
            let rows = barrier.monitored(&[1.2, 1.65], |_| {
                looks += 1;
                SurfaceSnapshot {
                    failure: (looks > good).then(|| "the engine stopped".to_string()),
                    ..SurfaceSnapshot::default()
                }
            });
            (rows, looks)
        };
        let (_, looks) = run(usize::MAX);
        let mut refused = 0;
        for good in 0..looks {
            for own in run(good).0.into_iter().filter_map(|row| row.anharmonic) {
                assert_ne!(own.refusal.is_some(), own.correction.is_some(), "{own:?}");
                assert_eq!(own.refusal.is_some(), own.ln_kappa.is_none(), "{own:?}");
                refused += usize::from(own.refusal.is_some());
            }
        }
        assert!(refused > 1, "{refused} of {looks}");
    }
}
