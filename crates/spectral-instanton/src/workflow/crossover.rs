//! The rate that holds through the crossover temperature, beside the plain one.

use std::fmt::Write;
use std::time::Instant;

use serde::Serialize;

use super::further_hill::HillSearch;
use super::saddle::Left;
use super::{
    bend_may_apply, corner, effective_temperature, further_hill, integrates_bend, optional,
    reactant_level, row_is_refused, soft_direction, surface_takes_bend, BendAverageBar,
    BendAverageSummary, BendEstimate, RateFormula, RateRecord, RateRoute, Refusal, SurfaceSnapshot,
    SystemConfig, WorkflowCommand, WorkflowConfig, WorkflowReport, BEND_SKIPPED, BEND_UNFINISHED,
    FORCE_JUMP_SHARE, FORCE_NOISE, REFUSED_TOO, UNCERTAIN,
};
use crate::bend::{OtherPairs, NEAR_SPLIT, UNFINISHED};
use crate::bend_average::BendPath;
use crate::cbe::SaddleModes;
use crate::cold::{CountedPes, OTHER_ROTORS};
use crate::force_jump::ln_kappa_force_jump;
use crate::held::FreeCoordinates;
use crate::held_action::MISFIT;
use crate::loose_modes::LooseModes;
use crate::rotation::angle_slope;
use crate::uniform_rate::straight::{may_be_soft, OverBend, SoftBend, StraightFamily};
use crate::uniform_rate::{
    crossover_beta_of, growth_at_a_meeting, growth_beside_a_corner, known_saddle, RestBends,
    SolvedOrbit, Source, Threshold,
};
use crate::{
    cold_ln_kappa_with_options, ColdOptions, ColdRate, ColdSystem, CrossoverFamily, CrossoverRate,
    ForceNoise, OwnOrbit, Pes, SiError, KB_DEFAULT,
};

/// Part of the bar below which the plain and the uniform rate count as one, and the
/// distance in `ln κ` that this may be at most. A wide bar would else hide a step in
/// the temperature.
const SAME_RATE: f64 = 0.1;
const SAME_RATE_WITHIN: f64 = 0.05;
/// Widest bar of a rate that is `ok`, a factor of 150.
const WIDEST_BAR: f64 = 5.0;
/// Distance in `ln κ` between a plain rate next to the crossover and the one
/// its neighbours give that marks the plain one as wrong.
const NEIGHBOUR_TOLERANCE: f64 = 0.1;
/// Factor by which the estimate of the bend stays below what a rate allows that
/// goes without the integral. Its own error can ask for more.
const ESTIMATE_MARGIN: f64 = 1.5;
/// Largest estimate that a rate goes without the integral for, whatever its bar
/// is. A softer bend is close to the temperature where the orbit splits.
const ESTIMATE_LIMIT: f64 = 0.3;

/// Where the plain rate ends, and the orbits that carry the uniform one there.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CrossoverSummary {
    pub temperature_k: Option<f64>,
    /// `β/β_c` of the orbits solved below the crossover for the rows that
    /// need them. Empty when every row had an orbit of its own.
    pub orbits_at: Vec<f64>,
    pub failed_orbits: Vec<FailedOrbit>,
    /// Surface calls for the saddle and these orbits. The rows leave them out.
    pub evaluations: UniformCalls,
    /// Time for every uniform value of the report.
    pub wall_seconds: f64,
    /// Why the orbits gave no uniform rate.
    pub refusal: Option<String>,
    /// The path from the saddle out to the separate species. `null` where every
    /// row is too warm for it, or without a level of the reactants.
    pub path: Option<PathSummary>,
    /// The search for a hill behind the wells beside the barrier. Absent where
    /// there was none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub further_hill: Option<HillSearch>,
    /// The vibrations of the saddle.
    #[serde(skip)]
    pub(super) saddle: Option<SaddleModes>,
    #[serde(skip)]
    pub(super) families: Option<Families>,
    /// The vibrations of the saddle that are softer than the barrier.
    #[serde(skip)]
    pub(super) loose: Option<Result<LooseModes, String>>,
}

/// The orbits next to the crossover, kept for the energies behind the rates.
#[derive(Clone, Debug)]
pub(super) struct Families {
    modes: SaddleModes,
    usual: Option<Result<CrossoverFamily, String>>,
    closer: Option<Option<CrossoverFamily>>,
    straight: Option<Box<StraightFamily>>,
    /// The integral over the bend at fixed temperatures, for the bend that is harmonic
    /// in a family and for the one that is held straight.
    bends: [Option<Result<RestBends, String>>; 2],
    /// The bend that the rate next to the crossover is averaged over.
    average: Option<BendPath>,
}

impl Families {
    /// Mean energy above the level of `threshold` and its spread for the rate averaged
    /// over the bend. `ratio` is the `β/β_c` of the row.
    pub fn of_average(&self, threshold: &Threshold, ratio: f64) -> Result<[f64; 2], SiError> {
        let path = (self.average.as_ref())
            .ok_or_else(|| SiError::runtime("the row has no rate averaged over the bend"))?;
        // The warmest row is the end of the path, which rounding must not pass.
        threshold.of_colder(ratio, |at| {
            let beta = (at * threshold.beta_c).max(path.warmest());
            Ok(path.ln_kappa(beta)?.ln_kappa)
        })
    }

    /// The rate of `row` as a function of the temperature. `ratio` is its `β/β_c`. The
    /// orbits that no row has needed so far are solved here, so the other temperatures
    /// of the input change nothing.
    pub fn source<P: Pes>(
        &mut self,
        config: &WorkflowConfig,
        pes: &mut P,
        system: &ColdSystem<'_>,
        row: &RateRecord,
        ratio: f64,
    ) -> Result<(Source, Vec<f64>), SiError> {
        let of = |family: &CrossoverFamily| -> Result<(Source, Vec<f64>), SiError> {
            let orbits = family.orbits.iter().map(|orbit| orbit.ratio).collect();
            Ok((Source::of(family, ratio)?, orbits))
        };
        if let (Some(_), Some(family)) = (over_bend(row), &self.straight) {
            return of(family.family());
        }
        let options = || super::cold_options(config);
        let usual = self.usual.get_or_insert_with(|| {
            CrossoverFamily::of_saddle(pes, system, &self.modes, options, None)
                .map_err(|error| error.to_string())
        });
        let refusal = match usual.as_ref().map(of) {
            Ok(Ok(found)) => return Ok(found),
            Ok(Err(error)) => error,
            Err(reason) => SiError::runtime(reason.clone()),
        };
        let known = usual.as_ref().map_or(&[][..], |family| &family.orbits[..]);
        let closer = self.closer.get_or_insert_with(|| {
            CrossoverFamily::of_saddle(pes, system, &self.modes, options, Some(known)).ok()
        });
        closer.as_ref().map(of).unwrap_or(Err(refusal))
    }

    /// `source` with the integral over the bend that the rate of `row` has.
    pub fn over_bend<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        row: &RateRecord,
        source: Source,
    ) -> Result<Source, SiError> {
        let read = |bends: &Result<RestBends, String>| {
            bends
                .clone()
                .map_err(|reason| SiError::runtime(format!("the integral over the bend: {reason}")))
        };
        let [harmonic, straight] = &mut self.bends;
        if let (Some(_), Some(family)) = (over_bend(row), &self.straight) {
            let bends = straight.get_or_insert_with(|| {
                RestBends::of_straight(pes, system, family).map_err(|error| error.to_string())
            });
            return source.over_straight_bend(&read(bends)?, family);
        }
        let usual = self.usual.as_ref().and_then(|family| family.as_ref().ok());
        let family = usual
            .or_else(|| self.closer.as_ref()?.as_ref())
            .ok_or_else(|| SiError::runtime("no orbits near the crossover"))?;
        let bends = harmonic.get_or_insert_with(|| {
            RestBends::of_harmonic(pes, system, family).map_err(|error| error.to_string())
        });
        source.over_harmonic_bend(&read(bends)?)
    }
}

/// The path that gives the wave beside the barrier. Its calls are among
/// [`CrossoverSummary::evaluations`] too.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PathSummary {
    /// Points on either side, the saddle included.
    pub stations: [usize; 2],
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
}

impl CrossoverSummary {
    pub(super) fn count(&mut self, calls: UniformCalls) {
        self.evaluations.add(calls);
    }

    /// Counts and lists the four usual orbits.
    fn take(
        &mut self,
        family: &Result<CrossoverFamily, String>,
        calls: UniformCalls,
        neighbours: &mut Neighbours,
    ) {
        self.count(calls);
        match family {
            Ok(family) => {
                self.list(family);
                neighbours.add(family, false);
            }
            Err(reason) => self.refusal = Some(reason.clone()),
        }
    }

    /// Lists the orbits of `family` that are not listed yet.
    fn list(&mut self, family: &CrossoverFamily) {
        let orbits = family.orbits.iter().map(|orbit| orbit.ratio);
        self.orbits_at.extend(orbits);
        self.orbits_at.sort_by(f64::total_cmp);
        self.orbits_at.dedup();
        for (at, reason) in &family.refused {
            if self.failed_orbits.iter().all(|failed| failed.at != *at) {
                self.failed_orbits.push(FailedOrbit {
                    at: *at,
                    reason: reason.clone(),
                });
            }
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FailedOrbit {
    pub at: f64,
    pub reason: String,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct UniformCalls {
    pub forces: u64,
    pub hvps: u64,
    /// Whole Hessians of the rgpot engine, which are not among `hvps`.
    pub hessians: Option<u64>,
}

impl UniformCalls {
    pub(super) fn add(&mut self, calls: Self) {
        self.forces += calls.forces;
        self.hvps += calls.hvps;
        let hessians = self.hessians.zip(calls.hessians);
        self.hessians = hessians.map(|(before, more)| before + more);
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct UniformSummary {
    pub ln_kappa: Option<f64>,
    /// How much of `ln_kappa` is the second order of the zero-point energy
    /// across the path. A correction that holds that term has to take it off.
    pub zero_point_push: Option<f64>,
    pub bar: UniformBar,
    /// Part of `bar.numerical` for a jump of the force at the neighbouring orbits,
    /// where the row has no plain rate whose own orbit was searched for one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_jump: Option<f64>,
    /// How far `recommended` is moved for the potential of the modes softer than the
    /// barrier, beside the rotation that the configuration names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soft_mode_shift: Option<f64>,
    /// Temperature over the crossover temperature.
    pub temperature_ratio: f64,
    /// Surface calls of this row beyond `evaluations` and `crossover`.
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
    /// The plain rate of this row does not follow the orbits farther below the
    /// crossover.
    #[serde(skip)]
    pub plain_is_wrong: bool,
    /// The plain rate of this row less the one that these orbits give for it.
    /// `None` where the uniform rate has the orbit of the row itself.
    #[serde(skip)]
    pub above_neighbours: Option<f64>,
    /// The row would recommend its plain rate without the corner near its turning
    /// point. The checks of a plain rate still hold for it.
    #[serde(skip)]
    pub plain_without_corner: bool,
    /// The error of the products and of the saddle, until [`settle`] puts it into
    /// the bars. No formula is chosen by it: the row could not tell which one it
    /// would be where the measurement of that error fails.
    #[serde(skip)]
    pub products: f64,
    /// What [`settle`] has put into the bars of [`Self::products`].
    #[serde(skip)]
    pub charged: f64,
    /// The integral over a bend that is too soft for a harmonic one. `ln_kappa` is
    /// then the rate of the straight path.
    #[serde(skip)]
    pub(super) over_bend: Option<OverBend>,
    /// Why a bend that is too soft for a harmonic one has no `over_bend`.
    #[serde(skip)]
    pub(super) too_soft: Option<String>,
    /// Why it is not known whether the bend is too soft for a harmonic one.
    #[serde(skip)]
    pub(super) unknown_bend: Option<String>,
    /// The orbit of the row, where it has one.
    #[serde(skip)]
    pub own: Option<OwnOrbit>,
    /// That orbit, or the nearest one of the family.
    #[serde(skip)]
    pub near: Option<OwnOrbit>,
    /// [`CrossoverRate::orbit`] of the rate.
    #[serde(skip)]
    pub orbit: Option<[f64; 2]>,
    /// Whether the rate comes from the orbits of the crossover and not from the
    /// orbit of the row alone.
    #[serde(skip)]
    pub shared: bool,
    /// The part of the bar for the soft modes, until [`settle`] puts it into the
    /// bars. No formula is chosen by it either.
    #[serde(skip)]
    pub soft_modes: Option<Result<f64, String>>,
    /// The same without the mode of the internal rotation of the configuration.
    #[serde(skip)]
    pub beside_rotation: Option<Result<f64, String>>,
    /// How far the potential of the other soft modes moves a rate that has them
    /// harmonic, and its size, where the configuration names a rotation.
    #[serde(skip)]
    pub own_potential: Option<Result<[f64; 2], String>>,
    /// The part of [`Self::soft_modes`] that a rate without tunnelling has, where
    /// that rate is all there is to compare with.
    #[serde(skip)]
    pub at_saddle: Option<Result<f64, String>>,
}

/// An estimate, not a bound. Of the anharmonicity of the modes across the path
/// it has what their zero-point energy does to the path, and what those softer
/// than the barrier do at the saddle.
#[derive(Clone, Debug, Default, Serialize)]
pub struct UniformBar {
    pub total: Option<f64>,
    pub next_order: Option<f64>,
    pub continuation: Option<f64>,
    pub orbits: Option<f64>,
    pub zero_point_push: Option<f64>,
    pub numerical: Option<f64>,
    /// What the potential of the modes softer than the barrier does to `ln κ` at
    /// the saddle, see [`crate::loose_modes`]. `None` where it was refused.
    pub soft_modes: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Formula {
    Uniform,
    Plain,
    BendIntegrated,
    RotationIntegrated,
    /// The uniform rate with the shift that the integral over the bend gives.
    UniformBendIntegrated,
    UniformRotationIntegrated,
    /// The plain rate with the integral over the softest direction across the orbit.
    DirectionIntegrated,
    UniformDirectionIntegrated,
    /// The uniform rate of the barrier with the bend held, averaged over the bend and
    /// the turn about the axis of a saddle that can become straight.
    BendAveraged,
    /// The plain or the uniform rate without the energies below the lowest
    /// level of the reactants.
    FromReactantLevel,
    /// The same of a rate that is integrated over the bend.
    BendIntegratedFromReactantLevel,
    /// One of the others, less what a hill behind the well beside the barrier
    /// sends back.
    OverFurtherHill,
}

impl Formula {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Plain => "plain",
            Self::BendIntegrated => "bend-integrated",
            Self::RotationIntegrated => "rotation-integrated",
            Self::UniformBendIntegrated => "uniform-bend-integrated",
            Self::UniformRotationIntegrated => "uniform-rotation-integrated",
            Self::DirectionIntegrated => "direction-integrated",
            Self::UniformDirectionIntegrated => "uniform-direction-integrated",
            Self::BendAveraged => "bend-averaged",
            Self::FromReactantLevel => "from-reactant-level",
            Self::BendIntegratedFromReactantLevel => "bend-integrated-from-reactant-level",
            Self::OverFurtherHill => "over-further-hill",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Recommendation {
    pub formula: Formula,
    pub ln_kappa: f64,
    /// Estimated error of the approximation, not a bound. In an `uncertain` row
    /// it is the distance to the rate without tunnelling.
    pub bar: Option<f64>,
    pub reason: String,
    /// Part of `bar` that decides nothing. A mode that is integrated is a part
    /// of it as well, and it must not hide the shift by the integral.
    #[serde(skip)]
    pub zero_point_push: f64,
    /// Another such part of `bar`: the errors of the calculation, without those
    /// of the products. The integral over a mode starts from the same orbit and
    /// has them too, so they do not tell which of the two rates is better.
    #[serde(skip)]
    pub numerical: f64,
}

const CSV_COLUMNS: [&str; 23] = [
    "recommended",
    "recommended_ln_kappa",
    "recommended_bar",
    "recommended_reason",
    "uniform_ln_kappa",
    "uniform_bar",
    "uniform_bar_next_order",
    "uniform_bar_continuation",
    "uniform_bar_orbits",
    "uniform_bar_numerical",
    "uniform_bar_zero_point_push",
    "uniform_zero_point_push",
    "uniform_refusal",
    "temperature_ratio",
    "plain_refusal_kind",
    "plain_refusal_reason",
    "bend_estimate_shift",
    "bend_estimate_refusal",
    "total_forces",
    "total_hvps",
    "total_hessians",
    "total_gradient_equivalents",
    "warning",
];

/// The CSV header with the columns of this module after the `plain` ones.
pub(super) fn header(plain: impl IntoIterator<Item = &'static str>) -> Vec<&'static str> {
    let own = CSV_COLUMNS.into_iter().chain(reactant_level::CSV_COLUMNS);
    plain.into_iter().chain(own).collect()
}

/// The cells of one row, in the order of [`header`].
pub(super) fn cells(row: &RateRecord, plain: impl IntoIterator<Item = String>) -> Vec<String> {
    let best = row.recommended.as_ref();
    let uniform = row.uniform.as_ref();
    let bar = uniform.map(|u| u.bar.clone()).unwrap_or_default();
    let refusal = row.plain_refusal.as_ref();
    let bend = row.bend_estimate.as_ref();
    let calls = row.total_evaluations.as_ref();
    let count = |value: Option<u64>| value.map(|n| n.to_string()).unwrap_or_default();
    let own: [String; CSV_COLUMNS.len()] = [
        best.map(|b| b.formula.name().to_string())
            .unwrap_or_default(),
        optional(best.map(|b| b.ln_kappa)),
        optional(best.and_then(|b| b.bar)),
        best.map(|b| b.reason.clone()).unwrap_or_default(),
        optional(uniform.and_then(|u| u.ln_kappa)),
        optional(bar.total),
        optional(bar.next_order),
        optional(bar.continuation),
        optional(bar.orbits),
        optional(bar.numerical),
        optional(bar.zero_point_push),
        optional(uniform.and_then(|u| u.zero_point_push)),
        uniform.and_then(|u| u.refusal.clone()).unwrap_or_default(),
        optional(uniform.map(|u| u.temperature_ratio)),
        refusal.map(|r| r.kind.clone()).unwrap_or_default(),
        refusal.map(|r| r.reason.clone()).unwrap_or_default(),
        optional(bend.and_then(|bend| bend.shift)),
        bend.and_then(|bend| bend.refusal.clone())
            .unwrap_or_default(),
        count(calls.map(|calls| calls.forces)),
        count(calls.map(|calls| calls.hvps)),
        count(calls.and_then(|calls| calls.hessians)),
        count(calls.and_then(|calls| calls.gradient_equivalents)),
        row.warning.clone().unwrap_or_default(),
    ];
    let own = own.into_iter().chain(reactant_level::cells(row));
    plain.into_iter().chain(own).collect()
}

/// Run `work` and return its calls beside its result. A surface with its own
/// force counter reports that one, and a failure of the surface wins.
pub(super) fn counted<P: Pes, T>(
    pes: &mut P,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    work: impl FnOnce(&mut CountedPes<'_>) -> Result<T, SiError>,
) -> (Result<T, SiError>, UniformCalls) {
    let before = monitor(pes);
    let mut surface = CountedPes::new(pes);
    let mut result = work(&mut surface);
    let calls = surface.counter;
    let after = monitor(pes);
    if let Some(reason) = after.failure {
        result = Err(SiError::runtime(reason));
    }
    let forces = match (before.force_calls, after.force_calls) {
        (Some(before), Some(after)) => after - before,
        _ => calls.gradient,
    };
    (
        result,
        UniformCalls {
            forces,
            hvps: calls.hessian,
            hessians: (before.hessians.zip(after.hessians)).map(|(before, after)| after - before),
        },
    )
}

/// The uniform route returns no orbit that this rate could use, so each row
/// would solve the chirped one as well.
pub(super) fn is_asked(config: &WorkflowConfig) -> bool {
    config
        .uniform
        .unwrap_or(config.route == RateRoute::Chirped && config.surrogate.is_none())
}

/// The formula of a row whose `ln_kappa` is integrated over a soft mode. The
/// uniform one is Gaussian in every mode across the path and does not hold
/// there.
pub(super) fn integrated_formula(row: &RateRecord) -> Option<Formula> {
    match row.formula? {
        RateFormula::Gaussian => None,
        RateFormula::BendIntegrated => Some(Formula::BendIntegrated),
        RateFormula::RotationIntegrated => Some(Formula::RotationIntegrated),
    }
}

/// `ln κ` integrated over the soft mode of the row, with its formula and bar.
/// The bar is `None` where a part of it is unknown.
pub(super) fn over_soft_mode(row: &RateRecord) -> Option<(Formula, f64, Option<f64>)> {
    let bend = row.bend.as_ref().map(|bend| {
        let rate = &bend.integrated;
        (Formula::BendIntegrated, rate.ln_kappa, rate.bar.total)
    });
    let turn = row.internal_rotation.as_ref().map(|turn| {
        let rate = &turn.integrated;
        (Formula::RotationIntegrated, rate.ln_kappa, rate.bar.total)
    });
    let (formula, ln_kappa, bar) = bend.or(turn)?;
    Some((formula, ln_kappa?, bar))
}

/// The error of the plain orbit that the bar of the uniform rate and that of the
/// integral over the soft mode both hold. A sum of the two counts it once.
fn shared_error(row: &RateRecord) -> f64 {
    let bend = row.bend.as_ref().map(|bend| bend.integrated.bar.gaussian);
    let turn = (row.internal_rotation.as_ref()).map(|turn| turn.integrated.bar.gaussian);
    let of_orbit = bend.or(turn).flatten().unwrap_or(0.0);
    let of_uniform = (row.uniform.as_ref())
        .and_then(|uniform| Some(uniform.bar.numerical? + uniform.products))
        .unwrap_or(0.0);
    of_orbit.min(of_uniform)
}

/// One `ln κ` of a row with its two errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Estimate {
    pub ln_kappa: f64,
    /// Estimated error of the approximation and of the calculation. `None`
    /// where nothing measures the approximation.
    pub bar: Option<f64>,
    /// Error of the calculation alone.
    pub numerical: Option<f64>,
}

/// `ln κ` of the row to use. Without a recommendation it is the returned one.
pub(super) fn best(row: &RateRecord) -> Option<Estimate> {
    if row_is_refused(row.status, row.refusal.is_some()) {
        return None;
    }
    if let Some(into_well) = further_hill::into_well(row) {
        let over = row.recommended.as_ref()?;
        return Some(Estimate {
            ln_kappa: over.ln_kappa,
            bar: over.bar,
            numerical: best(&into_well)?.numerical,
        });
    }
    let formula = row.recommended.as_ref().map(|best| best.formula);
    if let (Some(best), Some(average)) = (&row.recommended, &row.bend_average) {
        if best.formula == Formula::BendAveraged {
            return Some(Estimate {
                ln_kappa: best.ln_kappa,
                bar: best.bar,
                numerical: average.bar.path,
            });
        }
    }
    let along = matches!(
        formula,
        Some(Formula::DirectionIntegrated | Formula::UniformDirectionIntegrated)
    );
    let moved = along || straightening_shift(row).is_some();
    if let Some(best) = row.recommended.as_ref().filter(|_| moved) {
        let numerical = match (best.formula, &row.uniform) {
            (
                Formula::Uniform
                | Formula::UniformBendIntegrated
                | Formula::UniformDirectionIntegrated,
                Some(uniform),
            ) => uniform.bar.numerical,
            _ => row.stopping_bar.total,
        };
        let numerical = numerical.map(|own| own + soft_direction::numerical(row));
        return Some(Estimate {
            ln_kappa: best.ln_kappa,
            bar: best.bar,
            numerical,
        });
    }
    // Without the energies below the reactant level it is the same calculation.
    let cut_from = (row.reactant_level.as_ref()).and_then(|level| level.cut_from);
    let formula = cut_from.or(formula);
    let (ln_kappa, numerical) = match (formula, &row.uniform, over_soft_mode(row)) {
        (Some(Formula::Uniform), Some(uniform), _) => (uniform.ln_kappa?, uniform.bar.numerical),
        (Some(Formula::FromReactantLevel), Some(uniform), _) => {
            (row.recommended.as_ref()?.ln_kappa, uniform.bar.numerical)
        }
        (Some(Formula::BendIntegratedFromReactantLevel), _, Some((_, _, bar))) => {
            (row.recommended.as_ref()?.ln_kappa, bar)
        }
        (
            Some(Formula::UniformBendIntegrated | Formula::UniformRotationIntegrated),
            Some(uniform),
            soft,
        ) => {
            let bar = match (shift_at_rest(row), soft) {
                // The bend held straight needs no orbit in the row, and with one it has
                // more than the error of the integral along it.
                _ if over_bend(row).is_some() => row.bend_estimate.as_ref()?.bar,
                (Some((_, bar)), _) => Some(bar),
                (None, Some((_, _, bar))) => bar.map(|bar| bar - shared_error(row)),
                (None, None) => None,
            };
            (
                row.recommended.as_ref()?.ln_kappa,
                uniform.bar.numerical.zip(bar).map(|(own, bar)| own + bar),
            )
        }
        (Some(formula), _, Some((integrated, ln_kappa, bar))) if formula == integrated => {
            (ln_kappa, bar)
        }
        _ => (row.ln_kappa?, row.stopping_bar.total),
    };
    // The potential of the soft modes beside a rotation and the energies below the
    // reactant level move the recommended rate alone.
    let best = row.recommended.as_ref();
    Some(Estimate {
        ln_kappa: best.map_or(ln_kappa, |best| best.ln_kappa),
        bar: best.and_then(|best| best.bar),
        numerical,
    })
}

/// [`best`] where the row recommends it, or where an integrated rate is the
/// only one that holds.
pub(super) fn recommended(row: &RateRecord) -> Option<Estimate> {
    best(row).filter(|_| row.recommended.is_some() || integrated_formula(row).is_some())
}

/// The rate of the single orbit, whatever the row recommends. Its error is its
/// distance from the recommended rate and the error of that one.
pub(super) fn plain(row: &RateRecord) -> Option<Estimate> {
    if row_is_refused(row.status, row.refusal.is_some()) || integrated_formula(row).is_some() {
        return None;
    }
    let ln_kappa = row.ln_kappa?;
    let best = row.recommended.as_ref();
    Some(Estimate {
        ln_kappa,
        bar: best.and_then(|best| Some((ln_kappa - best.ln_kappa).abs() + best.bar?)),
        numerical: row.stopping_bar.total,
    })
}

/// The orbits behind the rate of a family, and what a jump of the force does to
/// each. Their rates leave it out, and so does every rate read off them.
#[derive(Default)]
struct Neighbours {
    orbits: Vec<Neighbour>,
    saddle: Option<Vec<f64>>,
}

struct Neighbour {
    solved: SolvedOrbit,
    /// Of the closer family. Another row can have asked for it.
    closer: bool,
    jump: Option<Result<f64, String>>,
}

impl Neighbours {
    fn add(&mut self, family: &CrossoverFamily, closer: bool) {
        let solved = family.paths.iter().map(|solved| Neighbour {
            solved: solved.clone(),
            closer,
            jump: None,
        });
        self.orbits.extend(solved);
        self.orbits
            .sort_by(|a, b| a.solved.ratio.total_cmp(&b.solved.ratio));
    }

    /// The larger of the parts at the orbits on either side of `ratio`, that of
    /// the warmest orbit above it. Only these two orbits are searched, once each.
    /// The orbits of the closer family count for a rate that is read off them.
    fn jump<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta_c: f64,
        (ratio, closer): (f64, bool),
        monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
        mut count: impl FnMut(UniformCalls),
    ) -> Result<f64, String> {
        let mut orbits: Vec<&mut Neighbour> = self
            .orbits
            .iter_mut()
            .filter(|orbit| closer || !orbit.closer)
            .collect();
        let colder = orbits.partition_point(|orbit| orbit.solved.ratio < ratio);
        let end = orbits.len().min(colder + 1);
        let mut part = 0.0_f64;
        for orbit in &mut orbits[colder.saturating_sub(1)..end] {
            let at = &orbit.solved;
            let found = orbit.jump.get_or_insert_with(|| {
                let budget = (FORCE_JUMP_SHARE * at.hvps as f64) as u64;
                let saddle = &mut self.saddle;
                let (found, calls) = counted(pes, monitor, |pes| {
                    let beta = beta_c * at.ratio;
                    ln_kappa_force_jump(pes, system, beta, &at.orbit, budget, saddle).0
                });
                count(calls);
                found.map_err(|error| {
                    format!(
                        "what a jump of the force does to the rate of the orbit at β/β_c = {} is \
                         unknown: {error}",
                        at.ratio
                    )
                })
            });
            part = part.max(found.clone()?);
        }
        Ok(part)
    }
}

/// Put the uniform rate and the recommendation in every row, without the rate
/// integrated over a soft mode, which [`settle`] adds. The plain rows are
/// finished before the first call here, so their values do not depend on it,
/// also on a surface that learns from its calls.
///
/// `saddle` keeps the mass-weighted Hessian of the saddle.
///
/// `lost_to_noise` marks the rows whose own search ended in noise of the forces.
/// The orbits near the crossover are searched for on the same forces, and took
/// five times the calls to end the same way.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_uniform<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    left: &Left,
    options: impl Fn() -> ColdOptions<'static>,
    mut orbits: Vec<Option<ColdRate>>,
    lost_to_noise: &[bool],
    saddle: &mut Option<Vec<f64>>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    if !is_asked(config) || report.command == WorkflowCommand::Orbit {
        return;
    }
    let started = Instant::now();
    let mut summary = CrossoverSummary::default();
    let (found, calls) = counted(pes, monitor, |pes| known_saddle(pes, system, saddle));
    summary.evaluations = calls;
    let found = found.and_then(|modes| Ok((crossover_beta_of(&modes)?, modes)));
    let (beta_c, modes) = match found {
        Ok(found) => found,
        Err(error) => {
            let reason = error.to_string();
            for row in &mut report.results {
                row.recommended = plain_alone(row, &reason);
            }
            summary.refusal = Some(reason);
            summary.wall_seconds = started.elapsed().as_secs_f64();
            report.crossover = Some(summary);
            return;
        }
    };
    orbits.resize(report.results.len(), None);
    let beta_of =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let is_lost = |at: usize, ratio: f64| {
        lost_to_noise.get(at) == Some(&true) && ratio >= CrossoverFamily::OWN_ORBIT_CAN
    };
    let usual = |pes: &mut P, monitor: &mut _| {
        let (family, calls) = counted(pes, monitor, |pes| {
            CrossoverFamily::of_saddle(pes, system, &modes, &options, None)
        });
        let family = family.map_err(|error| {
            let mut reason = error.to_string();
            let unstable = SiError::index(1, 3);
            if reason.contains(&unstable.to_string())
                && !integrates_bend(config)
                && bend_may_apply(config, system, &unstable)
            {
                reason.push_str(BEND_SKIPPED);
            }
            reason
        });
        (family, calls)
    };
    let mut neighbours = Neighbours::default();
    let mut family = report
        .results
        .iter()
        .enumerate()
        .filter(|(_, row)| integrated_formula(row).is_none() && !has_noisy_forces(row))
        .any(|(at, row)| {
            let ratio = beta_of(row) / beta_c;
            if is_lost(at, ratio) {
                return false;
            }
            ratio < CrossoverFamily::OWN_ORBIT_FROM
                || (row.ln_kappa.is_none() && ratio <= CrossoverFamily::COLDEST)
        })
        .then(|| {
            let (family, calls) = usual(pes, monitor);
            summary.take(&family, calls, &mut neighbours);
            family
        });
    let allows_soft: Vec<bool> = (report.results.iter())
        .map(|row| may_have_soft_bend(row, beta_of(row) / beta_c))
        .collect();
    let (mut too_soft, mut unknown_bend) = (None, None);
    let mut straight = None;
    if looks_at_bends(config) && allows_soft.contains(&true) {
        let (bend, calls) = counted(pes, monitor, |pes| {
            StraightFamily::where_soft(pes, system, &modes, &options)
        });
        summary.count(calls);
        match bend {
            Ok(SoftBend::Harmonic) => {}
            Err(error) => unknown_bend = Some(error.to_string()),
            Ok(SoftBend::Refused(error)) => too_soft = Some(error.to_string()),
            Ok(SoftBend::Soft(family)) => {
                summary.list(family.family());
                summary.refusal = None;
                let mut orbits = Neighbours::default();
                orbits.add(family.family(), false);
                straight = Some((family, orbits));
            }
        }
    }
    let mut closer: Option<Option<CrossoverFamily>> = None;
    for (at, (row, mut orbit)) in report.results.iter_mut().zip(orbits).enumerate() {
        let beta = beta_of(row);
        let ratio = beta / beta_c;
        summary.temperature_k = Some(row.temperature_k * ratio);
        let mut calls = UniformCalls {
            hessians: summary.evaluations.hessians.map(|_| 0),
            ..UniformCalls::default()
        };
        let has_orbit = row.ln_kappa.is_some() && ratio >= CrossoverFamily::OWN_ORBIT_CAN;
        // The growth beside a corner, and what the search for that corner took.
        let (mut cornered, mut looked) = (None, None);
        let own_orbit = (orbit.as_ref())
            .filter(|_| has_orbit && integrated_formula(row).is_none() && !has_noisy_forces(row));
        if let Some(orbit) = own_orbit {
            if let Some(growth) = growth_beside_a_corner(orbit.meeting) {
                let (found, spent) =
                    counted(pes, monitor, |pes| corner::is_near(pes, system, orbit));
                // Without an answer the row stays what it is without a corner.
                cornered = Some(growth).filter(|_| matches!(found, Ok(true)));
                looked = Some(spent);
            }
        }
        // The uniform rate as it is without a corner.
        let mut without_corner = None;
        let mut left_soft = too_soft.clone().filter(|_| allows_soft[at]);
        if let Some((straight, neighbours)) = straight.as_mut().filter(|(straight, _)| {
            allows_soft[at]
                && ratio <= straight.coldest()
                && !is_lost(at, ratio)
                && !has_noisy_forces(row)
        }) {
            let started = Instant::now();
            let mut others = Ok(None);
            let (rate, calls) = counted(pes, monitor, |pes| {
                let rate = straight.rate(pes, system, beta)?;
                others = crate::bend::others_at_rest(pes, system, beta);
                Ok(rate)
            });
            let products = match &row.stopping_bar.products_failure {
                Some(_) => Ok(0.0),
                None => row
                    .stopping_bar
                    .products
                    .map_or_else(|| left.error(beta), Ok),
            };
            let with_errors = rate.and_then(|rate| Ok((rate, products?)));
            let with_errors = with_errors.map_err(|error| error.to_string());
            let count = |calls| summary.count(calls);
            let with_errors = with_errors.and_then(|(rate, products)| {
                let jump = match (row.ln_kappa, row.stopping_bar.force_jump) {
                    (None, _) => {
                        neighbours.jump(pes, system, beta_c, (ratio, false), monitor, count)?
                    }
                    (Some(_), jump) => jump.unwrap_or(0.0),
                };
                Ok((rate, products, jump))
            });
            match with_errors {
                Ok((mut rate, products, jump)) => {
                    rate.straight.bar.numerical += jump;
                    rate.straight.bar.next_order +=
                        growth_at_a_meeting(row.orbit.meeting) + cornered.map_or(0.0, f64::abs);
                    let of_path = CrossoverRate {
                        neighbours_plain: None,
                        ..rate.straight
                    };
                    let noise = straight.family().force_noise();
                    apply(
                        row,
                        Ok((of_path, products, noise)),
                        None,
                        ratio,
                        looked.unwrap_or_default(),
                    );
                    row.bend_estimate = Some(BendEstimate {
                        shift: Some(rate.shift.0),
                        bar: Some(rate.shift.1),
                        evaluations: calls,
                        refusal: None,
                        other_pairs: others.map_err(|error| error.to_string()).unwrap_or_else(
                            |error| {
                                Some(OtherPairs {
                                    shift: 0.0,
                                    refusal: Some(error),
                                })
                            },
                        ),
                        pair: None,
                    });
                    if let Some(uniform) = &mut row.uniform {
                        uniform.over_bend = Some(rate);
                        uniform.shared = true;
                        uniform.force_jump =
                            Some(jump).filter(|jump| row.ln_kappa.is_none() && *jump > 0.0);
                    }
                    row.wall_seconds += started.elapsed().as_secs_f64();
                    continue;
                }
                Err(error) => left_soft = Some(error),
            }
        }
        let mut own = None;
        let mut off_closer = false;
        let mut shared = true;
        let rate = if integrated_formula(row).is_some() {
            Err(
                "the plain orbit is unstable against the integrated mode at this temperature"
                    .to_string(),
            )
        } else if has_noisy_forces(row) {
            Err("the forces of the surface are too noisy for an orbit".to_string())
        } else {
            let is_near = ratio <= CrossoverFamily::COLDEST_CLOSER && !is_lost(at, ratio);
            // The errors of the products and of the saddle, together where the
            // row has an orbit.
            let jump = row.stopping_bar.force_jump.unwrap_or(0.0)
                + row.stopping_bar.force_error.unwrap_or(0.0);
            // A failed measurement is not an error of the products. It must not
            // choose the formula. The jump is already known and stays in the bar.
            let products = match &row.stopping_bar.products_failure {
                Some(_) => Some(0.0),
                None => row.stopping_bar.products,
            };
            let products = products.map_or_else(|| left.error(beta), Ok);
            let of_family = |family: &CrossoverFamily, bounded: bool| {
                let rate = if bounded {
                    family.bounded(beta)?
                } else {
                    family.uniform(beta)?
                };
                let mut rate = rate;
                let products = products.as_ref().map_err(|error| error.to_string());
                let products = *products.map_err(SiError::runtime)?;
                rate.bar.numerical += jump;
                // The orbits of the family do not have what that of the row has.
                rate.bar.next_order += growth_at_a_meeting(row.orbit.meeting);
                Ok::<_, SiError>((rate, products, family.force_noise()))
            };
            let mut rate = match &family {
                Some(Ok(family)) => of_family(family, false).map_err(|error| error.to_string()),
                Some(Err(reason)) => Err(reason.clone()),
                None if is_lost(at, ratio) => Err(
                    "noise of the forces ended the search for the orbit at this temperature, and \
                     its neighbours near the crossover were not searched for"
                        .to_string(),
                ),
                None => Err(format!(
                    "there is no plain orbit at this temperature, and T/Tc = {:.3} is too far \
                     below the crossover to take it from its neighbours",
                    1.0 / ratio
                )),
            };
            // Next to the crossover the orbits of a family go before the one of the
            // row: they meet it where it takes over, and nowhere before.
            let is_far = ratio >= CrossoverFamily::OWN_ORBIT_FROM;
            for takes_own in [is_far, !is_far] {
                if takes_own && has_orbit && (is_far || rate.is_err()) {
                    // Products stay off the orbit until the formula is chosen. The
                    // force jump is already known, and the bar of the orbit has the
                    // error of the energies.
                    let (alone, spent) = counted(pes, monitor, |pes| {
                        let mut orbit = match orbit.take() {
                            Some(orbit) => orbit,
                            None => cold_ln_kappa_with_options(pes, system, beta, options())?,
                        };
                        orbit.bar += jump;
                        // It moves ln κ and not the size of the orbit.
                        orbit.orbit_bar += jump;
                        let mut read = OwnOrbit::new(pes, system, beta, beta_c, &orbit)?;
                        let usual = read.uniform();
                        if let Some(growth) = cornered {
                            read = read.beside_a_corner(growth);
                        }
                        // The bar of a row without a uniform rate needs the orbit too.
                        let read = own.insert(read);
                        if cornered.is_none() {
                            return usual;
                        }
                        without_corner = Some(usual?);
                        read.uniform()
                    });
                    calls = spent;
                    let measured = row.stopping_bar.products.unwrap_or(0.0);
                    rate = (alone.map(|rate| (rate, measured, None)))
                        .map_err(|error| error.to_string());
                    shared = rate.is_err();
                }
                if !takes_own && rate.is_err() && is_near {
                    // The rate must not depend on whether another row needed them.
                    let family = &*family.get_or_insert_with(|| {
                        let (family, calls) = usual(pes, monitor);
                        summary.take(&family, calls, &mut neighbours);
                        family
                    });
                    let closer = closer.get_or_insert_with(|| {
                        let known = family.as_ref().map_or(&[][..], |family| &family.orbits);
                        let (closer, calls) = counted(pes, monitor, |pes| {
                            CrossoverFamily::of_saddle(pes, system, &modes, &options, Some(known))
                        });
                        summary.count(calls);
                        let closer = closer.ok();
                        if let Some(closer) = &closer {
                            summary.list(closer);
                            neighbours.add(closer, true);
                            summary.refusal = None;
                        }
                        closer
                    });
                    let tries = [
                        (closer.as_ref(), false, true),
                        (closer.as_ref(), true, true),
                        (family.as_ref().ok(), true, false),
                    ];
                    let read = tries.into_iter().find_map(|(family, bounded, is_closer)| {
                        Some((of_family(family?, bounded).ok()?, is_closer))
                    });
                    if let Some((read, is_closer)) = read {
                        rate = Ok(read);
                        off_closer = is_closer;
                    }
                }
            }
            if let (true, Some(growth), Ok((rate, ..))) = (shared, cornered, &mut rate) {
                without_corner = Some(*rate);
                rate.bar.next_order += growth.abs();
            }
            rate
        };
        if let Some(looked) = looked {
            calls.add(looked);
        }
        // A row without a plain rate had no orbit to search for a jump.
        let mut force_jump = None;
        let rate = match rate {
            Ok((mut rate, products, noise)) if row.ln_kappa.is_none() => {
                let count = |calls| summary.count(calls);
                let part =
                    neighbours.jump(pes, system, beta_c, (ratio, off_closer), monitor, count);
                part.map(|part| {
                    rate.bar.numerical += part;
                    force_jump = Some(part).filter(|part| *part > 0.0);
                    (rate, products, noise)
                })
            }
            rate => rate,
        };
        apply(row, rate, without_corner, ratio, calls);
        if let Some(uniform) = &mut row.uniform {
            let nearest = [family.as_ref().and_then(|family| family.as_ref().ok())]
                .into_iter()
                .chain([closer.as_ref().and_then(Option::as_ref)])
                .flatten()
                .flat_map(|family| &family.orbits)
                .min_by(|a, b| (a.ratio - ratio).abs().total_cmp(&(b.ratio - ratio).abs()));
            uniform.near = own.or(nearest.copied());
            uniform.own = own;
            uniform.shared = shared;
            uniform.force_jump = force_jump;
            uniform.too_soft = left_soft;
            uniform.unknown_bend = unknown_bend.clone().filter(|_| allows_soft[at]);
        }
    }
    // Behind every rate, so that none depends on it on a surface that learns.
    let wants = |row: &RateRecord| {
        let uniform = (row.uniform.as_ref()).is_some_and(|own| own.ln_kappa.is_some());
        uniform || lacks_uniform(row)
    };
    if report.results.iter().any(wants) {
        let (loose, calls) = counted(pes, monitor, |pes| LooseModes::new(pes, system, &modes));
        summary.count(calls);
        let turn = config.internal_rotation.as_ref();
        let slope = turn.and_then(|turn| angle_slope(turn, system.x_ts));
        for row in report.results.iter_mut().filter(|row| wants(row)) {
            let beta = beta_of(row);
            let integrated = over_bend(row).map(|rate| rate.curvature);
            let drop = row.components.action.map(|action| -action);
            let read = |size: &dyn Fn(&LooseModes) -> Result<f64, SiError>| {
                let loose = loose.as_ref().map_err(|error| error.to_string())?;
                loose.larger(size).map_err(|error| error.to_string())
            };
            if let Some(uniform) = &mut row.uniform {
                if uniform.ln_kappa.is_some() {
                    uniform.soft_modes = Some(read(&|loose| match integrated {
                        Some(bend) => loose.without_bend(bend).size(beta),
                        None => loose.size(beta),
                    }));
                }
                if !matches!(uniform.soft_modes, Some(Ok(_))) {
                    uniform.at_saddle = Some(read(&|loose| loose.at_saddle(beta)));
                }
                uniform.beside_rotation = (slope.as_ref())
                    .map(|slope| read(&|loose| loose.size_beside(beta, slope, drop)));
                uniform.own_potential = slope.as_ref().map(|slope| {
                    let loose = loose.as_ref().map_err(|error| error.to_string())?;
                    (loose.shift_beside(beta, slope)).map_err(|error| error.to_string())
                });
            }
        }
        summary.loose = Some(loose.map_err(|error| error.to_string()));
    }
    let (average, calls) = counted(pes, monitor, |pes| {
        Ok(average_bends(
            config,
            pes,
            system,
            &modes,
            beta_c,
            &mut report.results,
        ))
    });
    summary.count(calls);
    summary.saddle = Some(modes.clone());
    summary.families = Some(Families {
        modes,
        usual: family,
        closer,
        straight: straight.map(|(straight, _)| straight),
        bends: [None, None],
        average: average.ok().flatten(),
    });
    summary.wall_seconds = started.elapsed().as_secs_f64();
    report.crossover = Some(summary);
}

/// Average the rate over the bend in the rows next to the crossover where the soft
/// modes can move it. One path serves them all, and is returned.
fn average_bends<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    modes: &SaddleModes,
    beta_c: f64,
    rows: &mut [RateRecord],
) -> Option<BendPath> {
    if !system.molecule || config.internal_rotation.is_some() {
        return None;
    }
    let beta_of =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let mut rows: Vec<&mut RateRecord> = (rows.iter_mut())
        .filter(|row| {
            let ratio = beta_of(row) / beta_c;
            ratio > 1.0 && ratio < CrossoverFamily::OWN_ORBIT_FROM && has_soft_modes(row)
        })
        .collect();
    let warmest = (rows.iter()).fold(f64::INFINITY, |least, row| least.min(beta_of(row)));
    if rows.is_empty() {
        return None;
    }
    let path = match BendPath::new(pes, system, modes, warmest) {
        // Such a bend belongs to the other treatments of soft modes.
        Ok(Err(_)) => return None,
        Ok(Ok(path)) => Ok(path),
        Err(error) => Err(error.to_string()),
    };
    for row in &mut rows {
        let beta = beta_of(row);
        if path.as_ref().is_ok_and(|path| !path.straightens(beta)) {
            continue;
        }
        let rate = (path.as_ref().map_err(String::clone))
            .and_then(|path| path.ln_kappa(beta).map_err(|error| error.to_string()));
        let summary = match rate {
            Ok(rate) => BendAverageSummary {
                ln_kappa: Some(rate.ln_kappa),
                bar: BendAverageBar {
                    total: Some(rate.bar()),
                    next_order: Some(rate.next_order),
                    smearing: Some(rate.smearing),
                    path: Some(rate.path),
                    skew: Some(rate.skew),
                },
                refusal: None,
            },
            Err(reason) => BendAverageSummary {
                refusal: Some(reason),
                ..BendAverageSummary::default()
            },
        };
        if summary.ln_kappa.is_some() && row_is_refused(row.status, row.refusal.is_some()) {
            row.status = "ok";
            row.plain_refusal = row.refusal.take();
        }
        row.bend_average = Some(summary);
    }
    path.ok()
}

/// Whether modes across the path can move the rate of the row by more than
/// [`NEIGHBOUR_TOLERANCE`].
fn has_soft_modes(row: &RateRecord) -> bool {
    let small = |uniform: &UniformSummary| matches!(uniform.soft_modes, Some(Ok(size)) if size <= NEIGHBOUR_TOLERANCE);
    !has_noisy_forces(row)
        && (row.straightening.is_some() || !row.uniform.as_ref().is_some_and(small))
}

/// Whether the row has a rate, and no uniform one to compare it with.
fn lacks_uniform(row: &RateRecord) -> bool {
    let refused = |uniform: &UniformSummary| uniform.ln_kappa.is_none();
    row.ln_kappa.is_some() && row.uniform.as_ref().is_some_and(refused)
}

/// Whether a bend that is too soft for a harmonic one gets a rate of its own.
fn looks_at_bends(config: &WorkflowConfig) -> bool {
    config.system.molecule && config.internal_rotation.is_none() && integrates_bend(config)
}

/// Whether the row can take the rate with the bend held straight. This looks at the
/// row alone, so its value does not depend on the other temperatures of the input.
fn may_have_soft_bend(row: &RateRecord, ratio: f64) -> bool {
    if ratio > CrossoverFamily::COLDEST {
        return false;
    }
    if ratio < CrossoverFamily::OWN_ORBIT_FROM || integrated_formula(row).is_some() {
        return true;
    }
    match (row.ln_kappa, row.components.action) {
        (Some(ln_kappa), Some(action)) => may_be_soft(ratio, ln_kappa, -action),
        _ => true,
    }
}

/// A refusal for noise holds for the orbits of the crossover too.
fn has_noisy_forces(row: &RateRecord) -> bool {
    (row.refusal.as_ref()).is_some_and(|refusal| refusal.kind == FORCE_NOISE)
}

fn apply(
    row: &mut RateRecord,
    rate: Result<(CrossoverRate, f64, Option<ForceNoise>), String>,
    without_corner: Option<CrossoverRate>,
    ratio: f64,
    calls: UniformCalls,
) {
    let mut summary = UniformSummary {
        temperature_ratio: 1.0 / ratio,
        evaluations: calls,
        ..UniformSummary::default()
    };
    match rate {
        Ok((rate, products, noise)) => {
            summary.products = products;
            // A row whose own search measured the noise keeps that.
            if let (None, Some(noise)) = (row.stopping_bar.force_noise, noise) {
                row.stopping_bar.force_noise = Some(noise.size);
                row.stopping_bar.force_noise_allowed = Some(noise.allowed);
                row.stopping_bar.noise_of_neighbours = true;
            }
            summary.ln_kappa = Some(rate.ln_kappa);
            summary.zero_point_push = Some(rate.zero_point_push);
            summary.orbit = Some(rate.orbit);
            summary.bar = UniformBar {
                total: Some(rate.bar.total()),
                next_order: Some(rate.bar.next_order),
                continuation: Some(rate.bar.continuation),
                orbits: Some(rate.bar.orbits),
                zero_point_push: Some(rate.bar.zero_point_push),
                numerical: Some(rate.bar.numerical),
                soft_modes: None,
            };
            summary.plain_is_wrong = contradicted(row, &rate).is_some();
            summary.above_neighbours = above_neighbours(row, &rate);
            let usual = without_corner.filter(|_| row.ln_kappa.is_some());
            row.recommended = Some(match usual.map(|usual| recommend(row, &usual, ratio)) {
                Some(usual) => {
                    summary.plain_without_corner = usual.formula == Formula::Plain;
                    beside_a_corner(&rate)
                }
                None => recommend(row, &rate, ratio),
            });
            if row_is_refused(row.status, row.refusal.is_some()) {
                row.status = "ok";
                row.plain_refusal = row.refusal.take();
            }
        }
        Err(reason) => {
            row.recommended = plain_alone(row, &reason);
            summary.refusal = Some(reason);
        }
    }
    row.uniform = Some(summary);
}

/// Largest distance of the plain rate from the one over a soft mode at which the
/// row still recommends the plain one. An error that both rates have is no part of
/// it.
fn allowed(best: Option<&Recommendation>) -> f64 {
    best.and_then(|best| Some(best.bar? - best.zero_point_push - best.numerical))
        .unwrap_or(NEIGHBOUR_TOLERANCE)
}

/// Whether the recommendation can change with the rate integrated over the bend.
/// An estimate that was refused counts as a soft bend.
pub(super) fn needs_bend(row: &RateRecord) -> bool {
    let best = row.recommended.as_ref();
    let estimate = row.bend_estimate.as_ref();
    best.is_some()
        && estimate.is_some_and(|bend| !stays_within(bend, allowed(best), ESTIMATE_MARGIN))
}

/// Whether the bend moves the rate by no more than `allowed`, by its estimate
/// times `margin` and by its estimate with its error.
fn stays_within(bend: &BendEstimate, allowed: f64, margin: f64) -> bool {
    bend.shift.is_some_and(|shift| {
        let size = shift.abs();
        let most = (margin * size).max(size + bend.bar.unwrap_or(0.0));
        most <= allowed && size <= ESTIMATE_LIMIT
    })
}

/// Whether the uniform rate of a row comes from the orbits of the crossover.
pub(super) fn shares_orbits(row: &RateRecord) -> bool {
    (row.uniform.as_ref()).is_some_and(|uniform| uniform.shared && uniform.ln_kappa.is_some())
}

/// The integral over a soft bend in the row, with the uniform rate of the straight path.
pub(super) fn over_bend(row: &RateRecord) -> Option<&OverBend> {
    row.uniform.as_ref()?.over_bend.as_ref()
}

/// Whether the rate has the bend at the saddle in its own shape and no orbit moves the
/// path away from there.
pub(super) fn has_shape_of_bend(row: &RateRecord) -> bool {
    row.uniform
        .as_ref()
        .is_some_and(|uniform| uniform.over_bend.is_some() && uniform.temperature_ratio >= 1.0)
}

/// Whether the row needs the integral over the bend along its orbit whatever the
/// estimate of its size.
pub(super) fn needs_bend_along_orbit(row: &RateRecord) -> bool {
    let ratio = row
        .uniform
        .as_ref()
        .map(|uniform| 1.0 / uniform.temperature_ratio);
    over_bend(row).is_some_and(|rate| rate.beyond_orbit.is_some())
        && ratio.is_some_and(StraightFamily::has_orbit)
}

/// The rate of a row whose bend is too soft for a harmonic one. The integral along the
/// orbit takes the place of the one at the saddle where the row has it, and what the
/// uniform rate has beyond the orbit is added to it.
fn settled_over_bend(row: &mut RateRecord) -> Option<Recommendation> {
    let rate = over_bend(row)?;
    let along = over_soft_mode(row)
        .filter(|_| needs_bend_along_orbit(row))
        .and_then(|(_, integrated, bar)| Some((integrated, bar?, rate.beyond_orbit?)));
    let straight = rate.straight.ln_kappa;
    let ((shift, own), path) = match along {
        Some((integrated, bar, (beyond, error))) => (
            (integrated + beyond - straight, bar + error),
            "the bend is integrated along the orbit, and the uniform rate gives what the orbit \
             leaves out next to the crossover temperature",
        ),
        None => (
            rate.shift,
            "the bend is integrated at the saddle, with the barrier that every bent geometry has",
        ),
    };
    let best = Recommendation {
        formula: Formula::UniformBendIntegrated,
        ln_kappa: straight + shift,
        bar: Some(rate.straight.bar.total() + own),
        zero_point_push: rate.straight.bar.zero_point_push,
        numerical: rate.straight.bar.numerical,
        reason: format!(
            "the bend is so soft next to the crossover temperature that no harmonic one \
             describes it: {path}. That moves the uniform rate of the straight path by {shift:.2}"
        ),
    };
    if let Some(bend) = &mut row.bend_estimate {
        (bend.shift, bend.bar) = (Some(shift), Some(own));
    }
    Some(best)
}

/// Finish the recommendation of a row whose integrals are done, and its warning.
pub(super) fn settle(config: &WorkflowConfig, row: &mut RateRecord) {
    row.unsettled = row.recommended.take();
    settle_counts(config, row, 0.0);
    soft_direction::charge(row);
    if let Some(uniform) = &mut row.uniform {
        let bars = [&mut uniform.bar.total, &mut uniform.bar.numerical];
        uniform.charged = std::mem::take(&mut uniform.products);
        for bar in bars.into_iter().flatten() {
            *bar += uniform.charged;
        }
        if let Some(size) = &uniform.soft_modes {
            let part = size.as_ref().ok().copied();
            uniform.bar.soft_modes = part;
            uniform.bar.total = uniform.bar.total.zip(part).map(|(bar, part)| bar + part);
        }
        if let (Some(turn), Some(Ok(part))) = (&mut row.internal_rotation, &uniform.beside_rotation)
        {
            turn.other_soft_modes = turn.integrated.ln_kappa.map(|_| *part);
        }
    }
    row.forget_bars();
}

/// The recommendation and the warning of a settled row with `counts`, see
/// [`or_integrated`]. The comparison starts from the bar without the error of
/// the products, which must not choose the formula.
pub(super) fn settle_counts(config: &WorkflowConfig, row: &mut RateRecord, counts: f64) {
    // With other counts the row can rest on another rate, whose error is known.
    if row.status == UNCERTAIN {
        row.status = "ok";
    }
    let over_bend = settled_over_bend(row);
    let is_soft = over_bend.is_some();
    row.recommended = over_bend.or_else(|| {
        let best = row.unsettled.clone()?;
        let mut best = or_integrated(row, best, counts);
        let skipped = row.bend_estimate.as_ref().filter(|_| row.bend.is_none());
        let shift = skipped.and_then(|bend| bend.shift);
        if let (Formula::Plain, Some(shift)) = (best.formula, shift) {
            let _ = write!(
                best.reason,
                ". The bend is not integrated, because that changes ln kappa by only about \
                 {shift:.2} here; bend_integral = true gives that rate"
            );
        }
        Some(or_too_soft(row, or_straightened(row, best)))
    });
    row.recommended = or_averaged(row, row.recommended.clone());
    let of_soft_modes = (!is_soft)
        .then(|| soft_mode_warning(config, row, counts))
        .flatten();
    let warnings = [
        determinant_warning(row),
        of_soft_modes,
        unknown_bend_warning(row),
    ];
    let warnings: Vec<String> = warnings.into_iter().flatten().collect();
    row.warning = (!warnings.is_empty()).then(|| warnings.join(". "));
    charge_soft_modes(row);
    move_beside_rotation(row);
    let uniform = row.uniform.as_ref();
    let products = uniform.map_or(0.0, |uniform| uniform.products + uniform.charged);
    mark_uncertain(config, row, products);
    if let Some(bar) = row.recommended.as_mut().and_then(|best| best.bar.as_mut()) {
        *bar += products;
    }
    forget_bar(row);
    charge_harmonic_modes(row, counts);
    name_unknown_pairs(row);
    if row.status == "ok" {
        if unfinished(config, row).is_some() {
            row.status = BEND_UNFINISHED;
        } else if row.stopping_bar.products_failure.is_some() {
            row.status = UNCERTAIN;
        }
    }
    soft_direction::apply(row);
}

/// Why the integral over the soft mode of the row was begun and has no end. A rate
/// that is averaged over the bend does without it.
///
/// The bend held straight has its own integral, whatever the one of the orbit did. It
/// takes the energies of the same bends, though.
fn unfinished<'a>(config: &WorkflowConfig, row: &'a RateRecord) -> Option<&'a str> {
    if is_averaged(row) {
        return None;
    }
    let reasons: &[&str] = if over_bend(row).is_some() {
        &[MISFIT]
    } else {
        &[UNFINISHED, NEAR_SPLIT, MISFIT]
    };
    soft_refusal(config, row).filter(|why| reasons.iter().any(|part| why.contains(part)))
}

/// Why the integral over the soft mode of the row was refused.
fn soft_refusal<'a>(config: &WorkflowConfig, row: &'a RateRecord) -> Option<&'a str> {
    let refusal = if config.internal_rotation.is_some() {
        (row.internal_rotation.as_ref()).and_then(|turn| turn.refusal.as_deref())
    } else {
        (row.bend.as_ref()).and_then(|bend| bend.refusal.as_deref())
    };
    // The refusal of an integral in place of the plain rate stands behind that
    // of the plain rate.
    refusal.or_else(|| {
        let (_, reason) = row.plain_refusal.as_ref()?.reason.split_once(REFUSED_TOO)?;
        Some(reason)
    })
}

/// Whether the row recommends the integral over an internal rotation as it is, on
/// top of the plain rate.
fn rests_on_rotation(row: &RateRecord) -> bool {
    let best = row.recommended.as_ref();
    best.is_some_and(|best| best.formula == Formula::RotationIntegrated)
}

/// The average over the bend, unless `best` agrees with it or is known better. It
/// has the bend and the turn about the axis in one integral, which every other rate
/// of the row has apart, and it holds beside an orbit of any shape.
fn or_averaged(row: &RateRecord, best: Option<Recommendation>) -> Option<Recommendation> {
    let average = row.bend_average.as_ref();
    let Some((ln_kappa, bar)) = average.and_then(|own| own.ln_kappa.zip(own.bar.total)) else {
        return best;
    };
    let because = match &best {
        None => "the row has no other rate".to_string(),
        Some(best) => {
            let held = if rests_on(best) {
                soft_part(row)
            } else {
                Some(Ok(0.0))
            };
            let known = best.bar.zip(held.and_then(Result::ok));
            let gap = (best.ln_kappa - ln_kappa).abs();
            let name = best.formula.name();
            match known {
                None => format!("nothing measures the error of the {name} rate, {gap:.2} from it"),
                Some((own, held)) => {
                    if gap <= NEIGHBOUR_TOLERANCE || (gap <= own + held && bar >= own + held) {
                        return Some(best.clone());
                    }
                    format!(
                        "the {name} rate lies {gap:.2} from it and has the bar {:.2}",
                        own + held
                    )
                }
            }
        }
    };
    Some(Recommendation {
        formula: Formula::BendAveraged,
        ln_kappa,
        bar: Some(bar),
        reason: format!(
            "the saddle can become straight, so its bend and its turn about the axis are one \
             motion, and this rate is averaged over it: {because}"
        ),
        zero_point_push: 0.0,
        numerical: 0.0,
    })
}

/// What the soft modes at the saddle add to the bar of a uniform rate. The integral over
/// a direction across the orbit holds the share of that direction.
fn soft_part(row: &RateRecord) -> Option<Result<f64, &str>> {
    let whole = row.uniform.as_ref()?.soft_modes.as_ref().map(borrowed)?;
    Some(whole.map(|whole| soft_direction::part_of_others(row).unwrap_or(whole)))
}

fn borrowed(size: &Result<f64, String>) -> Result<f64, &str> {
    size.as_ref().map(|size| *size).map_err(String::as_str)
}

/// Whether the row recommends a rate whose bar has the part of the soft modes.
fn rests_on_uniform(row: &RateRecord) -> bool {
    row.recommended.as_ref().is_some_and(rests_on)
}

fn rests_on(best: &Recommendation) -> bool {
    matches!(
        best.formula,
        Formula::Uniform
            | Formula::UniformBendIntegrated
            | Formula::UniformRotationIntegrated
            | Formula::UniformDirectionIntegrated
    )
}

pub(super) fn is_averaged(row: &RateRecord) -> bool {
    (row.recommended.as_ref()).is_some_and(|best| best.formula == Formula::BendAveraged)
}

/// What the bar of the recommended rate needs for the soft modes. `None` where the
/// rate rests on neither the uniform one nor the integral over a rotation.
fn needed_part(row: &RateRecord) -> Option<Result<f64, &str>> {
    if rests_on_uniform(row) {
        soft_part(row)
    } else if rests_on_rotation(row) {
        row.uniform.as_ref()?.beside_rotation.as_ref().map(borrowed)
    } else {
        None
    }
}

/// Put what the soft modes do at the saddle into the bar of the recommended rate
/// where it rests on the uniform one. Where it is unknown [`mark_uncertain`] has the
/// bar and the warning. A rate with the integral over a bend or an internal
/// rotation gets it too: the orbits of the family have a part of what the integral
/// takes off, and with a bend it was up to 0.4 too low.
///
/// The integral over a rotation on top of the plain rate needs no orbit of the
/// family. It holds the potential of the rotated mode and the path that relaxes in
/// it, so the part of that mode would count twice. The other soft modes are as
/// harmonic in it as in any other rate, and their part is in its bar.
fn charge_soft_modes(row: &mut RateRecord) {
    let Some(size) = needed_part(row) else {
        return;
    };
    let part = size.ok();
    if let Some(best) = &mut row.recommended {
        best.bar = best.bar.zip(part).map(|(bar, part)| bar + part);
    }
}

/// How far the potential of the other soft modes moves the rate of a row with a named
/// rotation, and its size.
fn own_potential(row: &RateRecord) -> Option<Result<[f64; 2], &str>> {
    let found = row.uniform.as_ref()?.own_potential.as_ref()?;
    Some(found.as_ref().copied().map_err(String::as_str))
}

/// How far the recommended rate is moved for [`own_potential`].
pub(super) fn soft_mode_shift(row: &RateRecord) -> Option<f64> {
    row.uniform.as_ref()?.soft_mode_shift
}

/// Move the rate by what the potential of the soft modes beside a named rotation does,
/// which every rate of such a row has harmonic. On models with an exact rate it was up
/// to 8 too high without that. The bar gets the size: the potential is that of the
/// saddle to fourth order. The bar of the integral over the rotation on top of the plain
/// rate has it already, and that of a uniform rate the same at a lower order, so there
/// only the rest is new.
fn move_beside_rotation(row: &mut RateRecord) {
    let Some(Ok([shift, size])) = own_potential(row) else {
        return;
    };
    let held = soft_part(row).filter(|_| rests_on_uniform(row));
    let held = held.and_then(Result::ok).unwrap_or(0.0);
    let Some(best) = &mut row.recommended else {
        return;
    };
    let new = match best.formula {
        Formula::Plain => size,
        Formula::Uniform | Formula::UniformRotationIntegrated => (size - held).max(0.0),
        Formula::RotationIntegrated => 0.0,
        _ => return,
    };
    best.ln_kappa += shift;
    best.bar = best.bar.map(|bar| bar + new);
    if size > 0.0 {
        let _ = write!(
            best.reason,
            ". The potential of the modes softer than the barrier moves ln kappa by {shift:.2} \
             beside the internal rotation, which is in this rate. Where the row has a bar, the \
             size of that is in it"
        );
    }
    if let Some(uniform) = &mut row.uniform {
        uniform.soft_mode_shift = Some(shift);
    }
}

/// The pairs of modes that can be the bend and that the rate of the row has harmonic.
fn other_pairs(row: &RateRecord) -> Option<&OtherPairs> {
    let made = (row.bend.as_ref()).and_then(|bend| bend.other_pairs.as_ref());
    made.or_else(|| row.bend_estimate.as_ref()?.other_pairs.as_ref())
}

/// The pairs of modes among them whose effect nothing measures.
fn unknown_pairs(row: &RateRecord) -> Option<&str> {
    other_pairs(row)?.refusal.as_deref()
}

/// Put the shifts by the integrals over soft modes that the recommended rate does
/// without into its bar: that of the mode that was integrated or only estimated, and
/// those of the other pairs that can be the bend. The bar of a uniform rate gets what
/// the soft modes do at the saddle, a part of the same, so here it gets only the rest.
/// Where the plain rate is wrong the shifts are too, and the bar of an uncertain rate
/// is no estimate of its error. This comes after every step that can take the bar away,
/// because the reason says that the bar has the shift.
fn charge_harmonic_modes(row: &mut RateRecord, counts: f64) {
    row.bend_left_out = None;
    let formula = row.recommended.as_ref().map(|best| best.formula);
    let harmonic = matches!(formula, Some(Formula::Plain | Formula::Uniform));
    let bend = matches!(
        formula,
        Some(Formula::BendIntegrated | Formula::UniformBendIntegrated)
    );
    let known = (harmonic || bend) && !plain_is_wrong(row) && missing_error(row).is_none();
    if !known {
        return;
    }
    let made = soft_shift(row).filter(|_| harmonic);
    let made = made.map(|shift| (shift + counts).abs());
    // Beside a refused integral the warning says that the bar has no shift.
    let refused = (row.bend.as_ref()).is_some_and(|bend| bend.integrated.ln_kappa.is_none());
    let guessed = harmonic && made.is_none() && !refused;
    let guessed = row.bend_estimate.as_ref().filter(|_| guessed);
    let guessed = guessed.and_then(|bend| Some((bend.shift?, bend.bar.unwrap_or(0.0))));
    let gap = made.or(guessed.map(|(shift, error)| shift.abs() + error));
    let beside = other_pairs(row).map(|others| others.shift);
    let at_saddle = soft_part(row).filter(|_| formula == Some(Formula::Uniform));
    let held = at_saddle.and_then(Result::ok).unwrap_or(0.0);
    // What the other modes beside a rotation took of it is not there twice.
    let taken = own_potential(row).and_then(Result::ok);
    let held = (held - taken.map_or(0.0, |[_, size]| size)).max(0.0);
    let Some(best) = &mut row.recommended else {
        return;
    };
    let Some(bar) = &mut best.bar else {
        return;
    };
    *bar += (gap.unwrap_or(0.0) + beside.unwrap_or(0.0) - held).max(0.0);
    if let Some(gap) = made {
        let _ = write!(
            best.reason,
            ". The integral over the soft mode is not used, because it moves ln kappa by only \
             {gap:.2}{}, which the bar contains",
            with_counts(counts)
        );
    }
    if let Some((shift, error)) = guessed {
        let _ = write!(
            best.reason,
            ". The bar contains how far the integral over the bend would move ln kappa, {:.2} \
             with an error of {error:.2}",
            shift.abs()
        );
        row.bend_left_out = Some(shift);
    }
    if let Some(shift) = beside.filter(|shift| *shift > 0.0) {
        let _ = write!(
            best.reason,
            ". Other pairs of equal modes across the orbit stay harmonic. The integrals over them \
             would move ln kappa by up to about {shift:.2}, which the bar contains"
        );
    }
}

/// Name the pairs of modes that nothing measures. A few points along such a pair step
/// over the place where the integral ends, so an estimate does not count for them.
fn name_unknown_pairs(row: &mut RateRecord) {
    let Some(pairs) = unknown_pairs(row) else {
        return;
    };
    let bar = row.recommended.as_ref().and_then(|best| best.bar);
    let missed = bar.map_or("", |_| ", and the bar does not contain it");
    let unknown = format!(
        "nothing measures what other modes across the orbit do to this rate{missed}: {pairs}"
    );
    if let Some(best) = &mut row.recommended {
        let _ = write!(best.reason, ". But {unknown}");
    }
    row.warning = Some(match row.warning.take() {
        Some(other) => format!("{other}. {unknown}"),
        None => unknown,
    });
    if row.status == "ok" {
        row.status = BEND_UNFINISHED;
    }
}

/// A rate without a uniform one beside it, or with soft modes of unknown size, is
/// not `ok`: next to the crossover temperature it was up to 2.4 too high, for a
/// bend and a turn about the axis that it has harmonic. What the run did measure
/// is how much of the rate is tunnelling, and what the potential of the soft modes
/// and the rotations along them do at the saddle. The bar is the two together, so
/// it reaches down to the rate without tunnelling. An integral over the bend can
/// have taken off too much, and then it reaches back up to the rate without it.
/// Where the row has the orbit for it, the first correction in `ħ` along the path
/// is added: shallow wells make that the largest error.
///
/// Far below the crossover temperature most of the rate is tunnelling, and that range
/// says nothing. Above [`WIDEST_BAR`] the rate has no bar, and the warning says why.
/// `products` is what the bar gets on top.
///
/// Where the integral over a soft mode was begun and has no end, that is the cause.
/// The status then names it, and the warning has both.
fn mark_uncertain(config: &WorkflowConfig, row: &mut RateRecord, products: f64) {
    let Some(missing) = missing_error(row) else {
        return;
    };
    let unfinished = unfinished(config, row).map(str::to_string);
    let uniform = row.uniform.as_ref();
    let at_saddle = uniform.and_then(|own| own.at_saddle.clone().or(own.soft_modes.clone()));
    let harmonic = row.unsettled.as_ref().map(|best| best.ln_kappa);
    let shift = soft_mode_shift(row).unwrap_or(0.0);
    // `forget_bar` takes the bar away then, and says so.
    let forgotten = row.stopping_bar.products_failure.is_some();
    // The uniform rate of the own orbit has these two for its first bar.
    let along = (uniform.and_then(|own| own.own.as_ref()))
        .map(|orbit| orbit.left_out())
        .filter(|size| size.is_finite())
        .unwrap_or(0.0);
    // The other warnings of a plain rate say what its bar now contains.
    let kept = if rests_on_uniform(row) || config.internal_rotation.is_some() {
        row.warning.take()
    } else {
        determinant_warning(row)
    };
    let bar = match (&mut row.recommended, at_saddle) {
        // A run without the uniform rate recommends none.
        (None, _) => Some("The bar of this row does not contain that".to_string()),
        (Some(best), Some(Ok(part))) => {
            let moved = harmonic.map_or(0.0, |harmonic| (harmonic - best.ln_kappa).abs());
            let tunnelling = (best.ln_kappa - shift).abs();
            let reach = tunnelling.max(moved) + part + along;
            best.bar = Some(reach).filter(|reach| *reach + products <= WIDEST_BAR);
            let text = match best.bar {
                Some(_) => {
                    "The bar is no error estimate: it reaches to the rate without tunnelling, or \
                     past it"
                }
                None => {
                    "It has no error bar: all that is known is how far the rate without tunnelling \
                     is away, and that says nothing about this one"
                }
            };
            (!forgotten).then(|| text.to_string())
        }
        (_, Some(Err(reason))) => Some(format!("It has no bar either: {reason}")),
        (_, None) => Some("It has no bar either".to_string()),
    };
    let uncertain = format!("this rate is uncertain: {missing}");
    let mut warnings: Vec<String> = [uncertain].into_iter().chain(bar).chain(kept).collect();
    let named = |reason: &String| warnings.iter().any(|warning| warning.contains(reason));
    if let Some(reason) = unfinished.as_ref().filter(|reason| !named(reason)) {
        warnings.push(format!(
            "the integral over the soft mode was begun and refused: {reason}"
        ));
    }
    row.warning = Some(warnings.join(". "));
    if row.status == "ok" {
        row.status = if unfinished.is_some() {
            BEND_UNFINISHED
        } else {
            UNCERTAIN
        };
    }
}

/// A rate whose bar says nothing about it is not `ok`: a bar that reaches past the
/// rate without tunnelling, or over more than [`WIDEST_BAR`]. With a second hill
/// close behind the saddle a bar was 1028 and the rate 39 too low. Close to the
/// crossover temperature `ln κ` itself is small, so a bar up to 1 is no reason.
///
/// This comes after every step that widens the bar.
pub(super) fn mark_wide_bars(rows: &mut [RateRecord]) {
    for row in rows.iter_mut().filter(|row| row.status == "ok") {
        let Some(best) = &row.recommended else {
            continue;
        };
        let Some(bar) = best.bar else {
            continue;
        };
        // The other soft modes move the rate without tunnelling by the same.
        let moved = soft_mode_shift(row);
        let tunnelling = best.ln_kappa - moved.unwrap_or(0.0);
        let why = if bar > tunnelling.abs().max(1.0) {
            match moved {
                None => {
                    "is larger than ln kappa itself, so it reaches past the rate without tunnelling"
                }
                Some(_) => {
                    "is larger than what tunnelling adds to ln kappa, so it reaches past the rate \
                     without tunnelling"
                }
            }
        } else if bar > WIDEST_BAR {
            "leaves a factor of more than 100 in the rate open"
        } else {
            continue;
        };
        let text = format!("this rate is uncertain: its bar of {bar:.1} {why}");
        row.warning = Some(match row.warning.take() {
            Some(other) => format!("{text}. {other}"),
            None => text,
        });
        row.status = UNCERTAIN;
    }
}

/// A run without the uniform rate recommends none and has no error of the formula.
/// Its rows are not `ok`, however small their numerical error is. The uniform rate
/// does not help a row that is integrated over a soft mode, and one that is integrated
/// over a single soft direction has a recommendation all the same.
///
/// This comes after the rate constants and every other warning.
pub(super) fn mark_without_recommendation(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    rows: &mut [RateRecord],
) {
    if is_asked(config) || command == WorkflowCommand::Orbit {
        return;
    }
    // The uniform rate reads chirped orbits, so with the other route it takes both.
    let keys = if config.surrogate.is_some() {
        "uniform = true, which needs a run without [surrogate]"
    } else if config.uniform.is_none() {
        "route = \"chirped\", or with uniform = true, which solves the orbit a second time"
    } else {
        "uniform = true"
    };
    for row in rows {
        let has_rate = !row_is_refused(row.status, row.refusal.is_some());
        if !has_rate || integrated_formula(row).is_some() || row.recommended.is_some() {
            continue;
        }
        row.warn(&format!(
            "this rate is uncertain: how far the formula is from the exact rate is not known and \
             not in the error of this row, which is the numerical one alone; the command \
             estimates it with {keys}"
        ));
        if row.status == "ok" {
            row.status = UNCERTAIN;
        }
    }
}

/// Why the rate of a row that is integrated in place of the plain one has no error
/// for the path. The bar of the integral is `stopping_bar.total`.
const ONLY_INTEGRATED: &str = "the plain orbit is unstable against a soft mode, so only the rate \
                               integrated over that mode is left. Nothing here measures the rest \
                               of its error";

/// Which error of the recommended rate the run could not measure. That of the
/// products is the matter of [`forget_bar`].
fn missing_error(row: &RateRecord) -> Option<String> {
    if is_averaged(row) {
        return None;
    }
    let too_high = "it can be far too high, because the orbits near the crossover temperature are \
                    straight where the saddle is bent, or bent where it is straight. The bend and \
                    the turn about the axis belong together there, and this rate has them apart";
    let refused = (row.straightening.as_ref()).filter(|bend| bend.shift.is_none());
    if let Some(bend) = refused {
        let reason = bend.refusal.as_deref().unwrap_or("");
        let plain = (row.recommended.as_ref()).is_some_and(|best| best.formula == Formula::Plain);
        if !bend.same_shape {
            return Some(format!(
                "{too_high}. The integral over the bend was refused: {reason}"
            ));
        }
        if plain {
            return Some(format!(
                "the bend of the orbit is soft, and the integral over it was refused: {reason}. \
                 Close to the temperature where the orbit straightens or bends this rate is too \
                 high, without limit"
            ));
        }
    }
    if integrated_formula(row).is_some() {
        return Some(ONLY_INTEGRATED.to_string());
    }
    let too_soft = (row.uniform.as_ref()).and_then(|uniform| uniform.too_soft.as_ref());
    let too_soft = too_soft.filter(|_| over_bend(row).is_none()).map(|reason| {
        format!(
            "the bend is too soft for a harmonic one next to the crossover temperature, and the \
             rate with the bend held straight was refused: {reason}"
        )
    });
    let own = own_potential(row).and_then(Result::err);
    let of_soft_modes = needed_part(row).and_then(Result::err).or(own);
    let of_soft_modes = of_soft_modes.map(|reason| {
        format!(
            "it can be far too high, because what the soft modes across the path do to it is \
             unknown: {reason}"
        )
    });
    let unknown = match (too_soft, of_soft_modes) {
        (Some(one), Some(other)) => Some(format!("{one}. Also, {other}")),
        (one, other) => one.or(other),
    };
    if unknown.is_some() {
        return unknown;
    }
    let alone = (row.unsettled.as_ref()).filter(|_| over_bend(row).is_none())?;
    if alone.formula != Formula::Plain || alone.bar.is_some() {
        return None;
    }
    let uniform = row.uniform.as_ref();
    let reason = uniform.and_then(|uniform| uniform.refusal.as_deref());
    Some(match reason {
        Some(reason) if reason.contains(OTHER_ROTORS) => format!("{too_high}: {reason}"),
        _ => format!("nothing measures its error. {}", alone.reason),
    })
}

pub(super) fn soft_modes(row: &RateRecord) -> Option<f64> {
    row.uniform.as_ref()?.bar.soft_modes
}

/// The formula of the integral over the soft mode of the row, whatever the row
/// recommends.
pub(super) fn soft_formula(row: &RateRecord) -> Option<Formula> {
    over_soft_mode(row).map(|(formula, ..)| formula)
}

/// Without the size of one error there is no bar.
fn forget_bar(row: &mut RateRecord) {
    let Some(reason) = &row.stopping_bar.products_failure else {
        return;
    };
    if let Some(best) = &mut row.recommended {
        best.bar = None;
    }
    let unknown = format!(
        "the rate has no error bar, because the noise and the error of the Hessian-vector \
         products are unknown: {reason}"
    );
    row.warning = Some(match row.warning.take() {
        Some(other) => format!("{unknown}. {other}"),
        None => unknown,
    });
}

/// How far the integral over the bend has moved the recommended rate.
pub(super) fn straightening_shift(row: &RateRecord) -> Option<f64> {
    let bend = row.straightening.as_ref()?;
    let best = row.recommended.as_ref();
    let moved = best.is_some_and(|best| {
        matches!(
            best.formula,
            Formula::BendIntegrated | Formula::BendIntegratedFromReactantLevel
        )
    });
    bend.shift.filter(|_| moved || !bend.same_shape)
}

/// Part of [`allowed`] that a bend may move the rate by and stay in its bar.
const LEFT_IN_THE_BAR: f64 = 0.5;

/// The shift by a bend from which the recommended rate of the row moves, where the
/// orbit has the shape of its saddle. `None` where no shift moves it. A row
/// with the integral over a whole soft mode has that one in its place, and
/// [`or_integrated`] and [`settled_over_bend`] use it, so no rate has both.
pub(super) fn shift_that_moves(row: &RateRecord) -> Option<f64> {
    if over_soft_mode(row).is_some() || over_bend(row).is_some() {
        return None;
    }
    let best = (row.recommended.as_ref()).filter(|best| best.formula == Formula::Plain)?;
    best.bar?;
    Some(LEFT_IN_THE_BAR * allowed(Some(best)))
}

/// Whether the integral over a bend moves the recommended rate of a row with the
/// shape of its saddle.
pub(super) fn is_moved(row: &RateRecord) -> bool {
    let shift = row.straightening.as_ref().and_then(|own| own.shift);
    (shift.zip(shift_that_moves(row))).is_some_and(|(shift, enough)| shift.abs() > enough)
}

/// The part of `shift` that belongs into the uniform rate. That rate can come from
/// orbits farther below the crossover, and the harmonic rate of the row diverges
/// beside theirs by as much as it lies above them. Only the rest is in them too.
fn shift_of_uniform(row: &RateRecord, shift: f64) -> f64 {
    let above = (row.uniform.as_ref()).and_then(|uniform| uniform.above_neighbours);
    (shift + above.unwrap_or(0.0)).clamp(shift.min(0.0), shift.max(0.0))
}

/// The plain rate of an orbit with the shape of its saddle, moved by the integral
/// over a bend that its bar does not hold. The uniform rate has the bends of the
/// saddle in its own bar.
fn or_soft_bend(best: Recommendation, shift: f64) -> Recommendation {
    let Some(bar) = best.bar.filter(|_| best.formula == Formula::Plain) else {
        return best;
    };
    if shift.abs() <= LEFT_IN_THE_BAR * allowed(Some(&best)) {
        return best;
    }
    Recommendation {
        formula: Formula::BendIntegrated,
        ln_kappa: best.ln_kappa + shift,
        bar: Some(bar + shift.abs()),
        zero_point_push: best.zero_point_push,
        numerical: best.numerical,
        reason: format!(
            "the bend of the orbit is soft. The harmonic rate diverges at the temperature where \
             an orbit straightens, and the integral over the bend moves it by {shift:.2}, which \
             a bar contains. Without that, {}",
            best.reason
        ),
    }
}

/// Without the rate that holds a soft bend straight, nothing tells how wrong the
/// harmonic one is.
fn or_too_soft(row: &RateRecord, best: Recommendation) -> Recommendation {
    let Some(reason) = (row.uniform.as_ref()).and_then(|uniform| uniform.too_soft.as_ref()) else {
        return best;
    };
    Recommendation {
        bar: None,
        reason: format!(
            "{}. Next to the crossover temperature the bend is too soft for a harmonic one, and \
             nothing measures how far that moves this rate, because the one with the bend held \
             straight was refused: {reason}",
            best.reason
        ),
        ..best
    }
}

/// Beside a saddle of another shape both harmonic rates diverge where the orbit
/// straightens. The integral over the bend does not, and the size of what it
/// changes is taken for its error.
fn or_straightened(row: &RateRecord, best: Recommendation) -> Recommendation {
    let Some(straightening) = &row.straightening else {
        return best;
    };
    if straightening.same_shape {
        return match straightening.shift {
            Some(shift) => or_soft_bend(best, shift),
            // `mark_uncertain` finds the bar of a rate that is too high without limit.
            None if best.formula == Formula::Plain => Recommendation { bar: None, ..best },
            None => best,
        };
    }
    let Some(shift) = straightening.shift else {
        let reason = straightening.refusal.as_deref().unwrap_or("");
        return Recommendation {
            bar: None,
            reason: format!(
                "{}. The orbit and the saddle are not both straight or both bent, and nothing \
                 measures how far the bend moves this rate: {reason}",
                best.reason
            ),
            ..best
        };
    };
    let whole = shift;
    let shift = match best.formula {
        Formula::Uniform => shift_of_uniform(row, whole),
        _ => whole,
    };
    if shift == 0.0 && whole != 0.0 {
        return best;
    }
    let mut reason = format!(
        "the orbit and the saddle are not both straight or both bent. The harmonic rate \
         diverges at the temperature where the orbit straightens, and the integral over the \
         bend moves it by {shift:.2}, which a bar contains. "
    );
    if shift != whole {
        let _ = write!(
            reason,
            "It moves the plain rate by {whole:.2}, and the rest is not in the orbits that this \
             rate comes from. "
        );
    }
    let _ = write!(reason, "Without that, {}", best.reason);
    Recommendation {
        formula: match best.formula {
            Formula::Plain => Formula::BendIntegrated,
            Formula::Uniform => Formula::UniformBendIntegrated,
            other => other,
        },
        ln_kappa: best.ln_kappa + shift,
        bar: best.bar.map(|bar| bar + shift.abs()),
        zero_point_push: best.zero_point_push,
        numerical: best.numerical,
        reason,
    }
}

/// How far the integral over the soft mode of the row moves its plain rate.
pub(super) fn soft_shift(row: &RateRecord) -> Option<f64> {
    let (_, integrated, _) = over_soft_mode(row)?;
    Some(integrated - row.ln_kappa?)
}

/// What a shift was compared with, for the reason of a recommendation.
fn what_decides(best: &Recommendation) -> &'static str {
    if best.numerical > 0.0 {
        "the bar without the errors that both rates have"
    } else {
        "the bar"
    }
}

fn with_counts(counts: f64) -> &'static str {
    match counts {
        0.0 => "",
        _ => ", with the orbits for each saddle that either counts",
    }
}

/// Both the plain and the uniform rate diverge where a mode across the orbit
/// softens to zero. The integral over that mode moves the recommended one by
/// what it moves the plain rate, if that is more than the bar, or than
/// [`NEIGHBOUR_TOLERANCE`] where there is no bar. The integral itself is built on
/// the plain rate and breaks down with it towards the crossover, so the uniform
/// rate takes the shift alone.
///
/// The two can count different numbers of orbits for each saddle. `counts` is the
/// logarithm of that of the integral over that of the plain rate.
fn or_integrated(row: &RateRecord, best: Recommendation, counts: f64) -> Recommendation {
    if let Some((shift, own)) = shift_at_rest(row) {
        return or_integrated_at_rest(best, shift, own);
    }
    let (Some((integral, integrated, own)), Some(shift)) = (over_soft_mode(row), soft_shift(row))
    else {
        return best;
    };
    let gap = (shift + counts).abs();
    if gap <= allowed(Some(&best)) {
        return best;
    }
    let bar = (best.bar.zip(own)).map(|(bar, own)| bar + (own - shared_error(row)));
    let zero_point_push = best.zero_point_push;
    let pushed = (row.uniform.as_ref())
        .and_then(|uniform| uniform.zero_point_push)
        .unwrap_or(0.0);
    let counted = with_counts(counts);
    match best.formula {
        Formula::Plain => Recommendation {
            formula: integral,
            ln_kappa: integrated,
            bar,
            zero_point_push,
            numerical: best.numerical,
            reason: format!(
                "a mode across the orbit is soft here: the plain rate lies {gap:.2} from the one \
                 integrated over that mode{counted}{}",
                match best.bar {
                    Some(_) => format!(", more than {}", what_decides(&best)),
                    None => format!(". Nothing measures the rest of the error: {}", best.reason),
                }
            ),
        },
        Formula::Uniform if !plain_is_wrong(row) => Recommendation {
            formula: match integral {
                Formula::RotationIntegrated => Formula::UniformRotationIntegrated,
                _ => Formula::UniformBendIntegrated,
            },
            // The integral relaxes the path at every point of the mode, so it
            // holds this part of the push already.
            ln_kappa: best.ln_kappa - pushed + shift,
            bar: bar.map(|bar| bar + pushed),
            zero_point_push: zero_point_push + pushed,
            numerical: best.numerical,
            reason: format!(
                "a mode across the orbit is soft here: the integral over it moves the plain rate \
                 by {:.2}{counted}, more than {}, and this is the uniform rate moved by as much. \
                 The uniform one is used because {}",
                shift + counts,
                what_decides(&best),
                best.reason
            ),
        },
        _ => best,
    }
}

pub(super) fn plain_is_wrong(row: &RateRecord) -> bool {
    (row.uniform.as_ref()).is_some_and(|uniform| uniform.plain_is_wrong)
}

/// Whether the uniform rate of the row belongs to a path that rests at the
/// saddle.
pub(super) fn is_at_rest(row: &RateRecord) -> bool {
    let uniform = row.uniform.as_ref();
    uniform.is_some_and(|rate| rate.ln_kappa.is_some() && rate.temperature_ratio >= 1.0)
}

/// How far the integral over the bend at the saddle moves the uniform rate, and
/// its error, where the path rests there.
pub(super) fn shift_at_rest(row: &RateRecord) -> Option<(f64, f64)> {
    let bend = row.bend_estimate.as_ref().filter(|_| is_at_rest(row))?;
    Some((bend.shift?, bend.bar?))
}

/// The uniform rate has the harmonic partition function of the bend at the saddle,
/// and how the harmonic bend changes along the path. The shift replaces the first
/// by the one of the bend's own potential, so the second stays.
fn or_integrated_at_rest(best: Recommendation, shift: f64, own: f64) -> Recommendation {
    if best.formula != Formula::Uniform || shift.abs() <= allowed(Some(&best)) {
        return best;
    }
    Recommendation {
        formula: Formula::UniformBendIntegrated,
        ln_kappa: best.ln_kappa + shift,
        bar: best.bar.map(|bar| bar + own),
        zero_point_push: best.zero_point_push,
        numerical: best.numerical,
        reason: format!(
            "the bend at the saddle is soft: the integral over its potential there moves ln kappa \
             by {shift:.2}, more than {}, and this is the uniform rate moved by as much. The \
             uniform one is used because {}",
            what_decides(&best),
            best.reason
        ),
    }
}

/// Whether to look at the potential of the bend at the saddle.
pub(super) fn needs_bend_at_rest(config: &WorkflowConfig, row: &RateRecord) -> bool {
    is_at_rest(row)
        && over_bend(row).is_none()
        && config.system.molecule
        && config.internal_rotation.is_none()
        && integrates_bend(config)
}

/// The warning of a row at or above the crossover without an integral over the
/// soft mode.
fn warning_at_rest(config: &WorkflowConfig, row: &RateRecord) -> Option<String> {
    if config.internal_rotation.is_some() {
        return Some(
            "the internal rotation is harmonic in this rate, which can then be far too high. The \
             integral over it needs an orbit, so its rates below the crossover temperature show \
             by how much. A bar contains only what the potential next to the saddle shows of it, \
             and no setting corrects it at or above the crossover temperature"
                .to_string(),
        );
    }
    match soft_part(row) {
        Some(Err(_)) => return None,
        Some(Ok(size)) if size <= NEIGHBOUR_TOLERANCE => return None,
        _ => {}
    }
    if shift_at_rest(row).is_some() {
        return None;
    }
    let refusal = (row.bend_estimate.as_ref()).and_then(|bend| bend.refusal.as_deref());
    let missing = match refusal {
        Some(reason) => format!("was refused: {reason}"),
        None if surface_takes_bend(&config.pes) => {
            "is not computed (bend_integral = true gives it for a free nonlinear molecule whose \
             saddle has a threefold axis)"
                .to_string()
        }
        None => "is not available on this surface".to_string(),
    };
    Some(match soft_part(row) {
        Some(Ok(size)) => format!(
            "a mode across the path is soft at the saddle, and this rate has it harmonic. Its own \
             potential changes ln kappa by up to about {size:.2}, which a bar contains. The \
             integral over the potential of a bend at the saddle {missing}"
        ),
        _ => format!(
            "a soft bend would not show: the integral over its potential at the saddle {missing}. \
             Where the bend is soft this rate can be too high or too low by more than a bar says"
        ),
    })
}

/// The check for a soft bend next to the crossover failed, and the rate is not integrated
/// over the bend along its orbit.
fn unknown_bend_warning(row: &RateRecord) -> Option<String> {
    if is_averaged(row) {
        return None;
    }
    let recommended = row.recommended.as_ref()?;
    let along_orbit = matches!(
        recommended.formula,
        Formula::BendIntegrated | Formula::BendIntegratedFromReactantLevel
    );
    let reason = (row.uniform.as_ref()?.unknown_bend.as_ref()).filter(|_| !along_orbit)?;
    Some(format!(
        "whether the bend is too soft for a harmonic one next to the crossover temperature is \
         not known, and the bar has nothing for that: {reason}"
    ))
}

/// The row has a rate of another determinant than the one that was asked for.
fn determinant_warning(row: &RateRecord) -> Option<String> {
    let reason = row.evaluations.determinant_fallback.as_ref()?;
    Some(format!(
        "the determinant was taken directly from the surface, because the interpolated one gave \
         no rate ({reason}). The rate is that of determinant = \"direct\", and the points on the \
         orbit came on top of its cost"
    ))
}

/// What can make the rate of the row wrong by more than its bar. The plain and
/// the uniform rate diverge at a soft mode across the orbit, and without a rate
/// integrated over that mode nothing shows whether they do.
fn soft_mode_warning(config: &WorkflowConfig, row: &RateRecord, counts: f64) -> Option<String> {
    if config.system.molecule && is_at_rest(row) {
        return warning_at_rest(config, row);
    }
    let colder = |uniform: &UniformSummary| uniform.temperature_ratio < 1.0;
    let below = row.ln_kappa.is_some() || row.uniform.as_ref().is_some_and(colder);
    if !below || !config.system.molecule {
        return None;
    }
    let left = best(row)?;
    if is_averaged(row) {
        return None;
    }
    if over_soft_mode(row).is_some() {
        let shift = soft_shift(row).filter(|_| plain_is_wrong(row))? + counts;
        let counted = with_counts(counts);
        return (shift.abs() > left.bar.unwrap_or(NEIGHBOUR_TOLERANCE)).then(|| {
            format!(
                "a mode across the orbit is soft here: the integral over it moves the plain rate \
                 by {shift:.2}{counted}. That is not in this rate or a bar of it, because the \
                 plain rate that the integral starts from does not follow the orbits farther below \
                 the crossover temperature"
            )
        });
    }
    let part = soft_part(row).filter(|_| rests_on_uniform(row));
    if let Some(bend) = row.straightening.as_ref().filter(|bend| bend.same_shape) {
        let formula = row.recommended.as_ref().map(|best| best.formula);
        let rests = matches!(formula, Some(Formula::Plain | Formula::BendIntegrated));
        if rests && bend.shift.is_some() && left.bar.is_some() {
            return None;
        }
    }
    if let Some(straightening) = row.straightening.as_ref().filter(|bend| !bend.same_shape) {
        let reason = straightening.refusal.as_deref()?;
        return Some(format!(
            "the orbit and the saddle are not both straight or both bent, and the integral over \
             the bend was refused: {reason}. Close to the temperature where the orbit straightens \
             this rate is too high, without limit, and a bar does not contain that"
        ));
    }
    if let Some(bend) = row.bend_estimate.as_ref().filter(|_| row.bend.is_none()) {
        let held = part.and_then(Result::ok).unwrap_or(0.0);
        let charged = !plain_is_wrong(row) && missing_error(row).is_none();
        return left_out(bend, allowed(row.recommended.as_ref()), held, charged);
    }
    if let Some(Err(_)) = part {
        return None;
    }
    let (mode, wanted) = if config.internal_rotation.is_some() {
        ("internal rotation", true)
    } else {
        ("bend of the orbit", integrates_bend(config))
    };
    let refusal = soft_refusal(config, row);
    if let Some(reason) = refusal.filter(|reason| reason.contains(NEAR_SPLIT)) {
        let colder = if config.internal_rotation.is_some() && config.route == RateRoute::Uniform {
            ". Below that temperature use route = \"chirped\", which integrates over the rotation there"
        } else {
            ""
        };
        return Some(format!(
            "this rate is too high: it diverges where the orbit splits, and this temperature is \
             close to that. The rate integrated over the {mode} was refused: {reason}. A bar \
             does not contain this error. Use a temperature further away{colder}"
        ));
    }
    let missing = match refusal {
        Some(reason) => format!("was refused: {reason}"),
        None if wanted => "needs the plain orbit, which was refused".to_string(),
        None if config.surrogate.is_some() => {
            "is not computed with [surrogate] (bend_integral = true gives it without that table)"
                .to_string()
        }
        None if surface_takes_bend(&config.pes) => {
            "is not computed (bend_integral = true gives it for a free nonlinear molecule whose \
             straight orbit has a threefold axis)"
                .to_string()
        }
        None => "is not available on this surface".to_string(),
    };
    if let Some(Ok(size)) = part {
        return Some(format!(
            "a bar contains what the modes softer than the barrier do at the saddle, {size:.2}. A \
             {mode} that is softer than that would not show: the rate integrated over it {missing}. \
             This rate can then be too high or too low by more than a bar says. Towards the \
             temperature where the orbit splits it grows without limit"
        ));
    }
    Some(format!(
        "a soft {mode} would not show: the rate integrated over it {missing}. Where it is soft \
         this rate can be too high or too low by more than a bar says. Towards the temperature where \
         the orbit splits it grows without limit"
    ))
}

/// The warning of a row whose bend was not integrated because the recommended
/// rate would not change. `held` is what the bar has for it from the saddle, and
/// `charged` says that the bar gets the estimate too.
fn left_out(bend: &BendEstimate, allowed: f64, held: f64, charged: bool) -> Option<String> {
    if stays_within(bend, allowed + held, 1.0) {
        return None;
    }
    let what = match (bend.shift, &bend.refusal) {
        (Some(shift), _) => format!(
            "is soft and is not integrated. That would {} ln kappa by about {:.2}{}",
            if shift < 0.0 { "lower" } else { "raise" },
            shift.abs(),
            (bend.bar).map_or(String::new(), |bar| format!(", with an error of {bar:.2}"))
        ),
        (None, refusal) => format!(
            "may be soft and is not integrated, and the estimate of what that would change was \
             refused: {}",
            refusal.as_deref().unwrap_or("")
        ),
    };
    let bar = if bend.shift.is_some() && charged {
        "The bar contains this estimate with its error".to_string()
    } else if held > 0.0 {
        format!("A bar has only {held:.2} for this, from the saddle")
    } else {
        "A bar does not contain this".to_string()
    };
    Some(format!(
        "the bend of the orbit {what}. {bar}. bend_integral = true gives the rate integrated over \
         the bend"
    ))
}

/// Whether anything can move but the path itself.
pub(super) fn has_modes_across(
    system: &SystemConfig,
    coordinates: usize,
    free: Option<&FreeCoordinates>,
) -> bool {
    let (moving, rigid) = match free {
        Some(free) => (free.masses().len(), 0),
        None if system.molecule => (coordinates, 6),
        None if system.periodic => (coordinates, 3),
        None => (coordinates, 0),
    };
    moving > rigid + 1
}

/// The rate of a row whose uniform rate was refused for `reason`.
fn plain_alone(row: &RateRecord, reason: &str) -> Option<Recommendation> {
    if let Some(formula) = integrated_formula(row) {
        return row.ln_kappa.map(|ln_kappa| Recommendation {
            formula,
            ln_kappa,
            bar: None,
            zero_point_push: 0.0,
            numerical: 0.0,
            reason: ONLY_INTEGRATED.to_string(),
        });
    }
    row.ln_kappa.map(|ln_kappa| Recommendation {
        formula: Formula::Plain,
        ln_kappa,
        bar: None,
        zero_point_push: 0.0,
        numerical: 0.0,
        reason: format!(
            "the uniform rate was refused, and nothing here measures the error of the plain one: \
             {reason}"
        ),
    })
}

fn above_neighbours(row: &RateRecord, rate: &CrossoverRate) -> Option<f64> {
    Some(row.ln_kappa? - rate.neighbours_plain?)
}

/// The plain rate that the orbits farther below the crossover give for the row,
/// where its own does not follow them.
fn contradicted(row: &RateRecord, rate: &CrossoverRate) -> Option<f64> {
    let agrees = above_neighbours(row, rate)?.abs() <= NEIGHBOUR_TOLERANCE;
    rate.neighbours_plain.filter(|_| !agrees)
}

/// The uniform rate of a row with a corner near its turning point.
fn beside_a_corner(rate: &CrossoverRate) -> Recommendation {
    Recommendation {
        formula: Formula::Uniform,
        ln_kappa: rate.ln_kappa,
        bar: Some(rate.bar.total()),
        zero_point_push: rate.bar.zero_point_push,
        numerical: rate.bar.numerical,
        reason: "the surface has a corner near the turning point of the orbit, and only this rate \
                 has a bar for what that does"
            .to_string(),
    }
}

fn recommend(row: &RateRecord, rate: &CrossoverRate, ratio: f64) -> Recommendation {
    let total = rate.bar.total();
    let zero_point_push = rate.bar.zero_point_push;
    let numerical = rate.bar.numerical;
    let bar = total - zero_point_push;
    let uniform = |reason: String| Recommendation {
        formula: Formula::Uniform,
        ln_kappa: rate.ln_kappa,
        bar: Some(total),
        reason,
        zero_point_push,
        numerical,
    };
    let Some(plain) = row.ln_kappa else {
        return uniform(if ratio <= 1.0 {
            "the plain rate needs a tunnelling orbit, and there is none at or above the crossover \
             temperature"
                .to_string()
        } else {
            let why = row
                .refusal
                .as_ref()
                .map_or("", |Refusal { reason, .. }| reason);
            format!("the plain rate was refused at this temperature: {why}")
        });
    };
    let gap = (plain - rate.ln_kappa).abs();
    let differ = gap > (SAME_RATE * bar).min(SAME_RATE_WITHIN);
    if let Some(expected) = contradicted(row, rate) {
        return uniform(format!(
            "the plain rate does not follow the orbits farther below the crossover temperature, \
             which give ln kappa = {expected:.3} for it"
        ));
    }
    if differ && rate.zero_point_push > 0.5 * gap {
        return uniform(format!(
            "a mode across the path stiffens along the orbit, and its zero-point energy changes \
             the path. The plain rate leaves that out: it is {:.2} of this one",
            rate.zero_point_push
        ));
    }
    if gap > bar {
        return uniform(format!(
            "the plain rate breaks down towards the crossover temperature: it lies {gap:.2} from \
             the uniform one, more than the bar"
        ));
    }
    if differ {
        return uniform(format!(
            "it is one formula on both sides of the crossover temperature. The plain rate lies \
             {gap:.2} from it, within the bar"
        ));
    }
    Recommendation {
        formula: Formula::Plain,
        ln_kappa: plain,
        bar: Some(total + gap),
        zero_point_push,
        numerical,
        reason: format!(
            "far below the crossover temperature the two are the same rate: they differ by \
             {gap:.1e}, less than a tenth of the bar"
        ),
    }
}

#[cfg(test)]
pub(in crate::workflow) mod tests {
    use super::super::{refused, BendSummary, RotationSummary, StraighteningSummary, NOISE_LIMITED};
    use crate::CrossoverBar;
    use super::*;

    pub(in crate::workflow) fn row(plain: f64, integrated: f64) -> RateRecord {
        let mut row = refused(60.0, SiError::runtime("none"), Instant::now());
        row.status = "ok";
        row.refusal = None;
        row.formula = Some(RateFormula::Gaussian);
        row.ln_kappa = Some(plain);
        let mut bend = BendSummary::default();
        bend.integrated.ln_kappa = Some(integrated);
        bend.integrated.bar.total = Some(0.01);
        row.bend = Some(bend);
        row
    }

    pub(in crate::workflow) fn best(formula: Formula, ln_kappa: f64) -> Recommendation {
        Recommendation {
            formula,
            ln_kappa,
            bar: Some(0.1),
            reason: String::new(),
            zero_point_push: 0.0,
            numerical: 0.0,
        }
    }

    #[test]
    fn a_wide_bar_does_not_make_two_rates_the_same() {
        let recommended = |ln_kappa: f64, next_order: f64| {
            let bar = CrossoverBar {
                next_order,
                ..CrossoverBar::default()
            };
            let rate = CrossoverRate {
                ln_kappa,
                bar,
                zero_point_push: 0.0,
                neighbours_plain: None,
                orbit: [0.0, 8.0],
            };
            recommend(&row(-21.75, 0.0), &rate, 3.0)
        };
        let close = recommended(-21.71875, 4.0);
        assert_eq!((close.formula, close.bar), (Formula::Plain, Some(4.03125)));
        assert!(
            close.reason.contains("are the same rate"),
            "{}",
            close.reason
        );
        let far = recommended(1.0, 1000.0);
        assert_eq!((far.ln_kappa, far.bar), (1.0, Some(1000.0)));
        assert!(far.reason.contains("22.75 from it"), "{}", far.reason);
        assert!(!far.reason.contains("are the same rate"), "{}", far.reason);
    }

    #[test]
    fn a_bar_that_says_nothing_about_the_rate_makes_it_uncertain() {
        for (ln_kappa, bar, status) in [
            (-21.75, 1028.0, UNCERTAIN),
            (1.5, 1.75, UNCERTAIN),
            (-1.5, 1.75, UNCERTAIN),
            (22.0, 5.5, UNCERTAIN),
            (22.0, 5.0, "ok"),
            (1.75, 1.5, "ok"),
            // Little tunnelling is no fault of the bar.
            (0.25, 1.0, "ok"),
        ] {
            let mut wide = row(ln_kappa, 0.0);
            wide.warning = Some("another one".to_string());
            wide.recommended = Some(Recommendation {
                bar: Some(bar),
                ..best(Formula::Plain, ln_kappa)
            });
            let mut rows = [wide.clone(), wide];
            rows[1].status = NOISE_LIMITED;
            mark_wide_bars(&mut rows);
            assert_eq!(
                (rows[0].status, rows[1].status),
                (status, NOISE_LIMITED),
                "{ln_kappa} {bar}"
            );
            let kept = rows[0].recommended.as_ref().expect("a rate");
            assert_eq!((kept.ln_kappa, kept.bar), (ln_kappa, Some(bar)));
            let warning = rows[0].warning.as_ref().expect("a warning");
            assert!(warning.ends_with("another one"), "{warning}");
            let named = warning.contains(&format!("its bar of {bar:.1}"));
            assert_eq!(named, status == UNCERTAIN, "{warning}");
        }
        let mut without = row(22.0, 0.0);
        without.recommended = Some(Recommendation {
            bar: None,
            ..best(Formula::Plain, 22.0)
        });
        mark_wide_bars(std::slice::from_mut(&mut without));
        assert_eq!(without.status, "ok");
    }

    #[test]
    fn a_rate_without_a_recommendation_is_not_ok() {
        let marked = |keys: &str, command, row: &RateRecord| {
            let config: WorkflowConfig = toml::from_str(&format!(
                "temperatures = [150.0]\n{keys}\n[system]\nname = \"x\"\n\
                 [pes]\nkind = \"proton\"\n"
            ))
            .expect("config");
            let mut row = row.clone();
            mark_without_recommendation(&config, command, std::slice::from_mut(&mut row));
            (row.status, row.warning.unwrap_or_default())
        };
        let plain = row(80.0, 80.0);
        let off = "uniform = false";
        for (keys, named) in [
            (off, "with uniform = true"),
            (
                "uniform = false\nroute = \"uniform\"",
                "with uniform = true",
            ),
            (
                "route = \"uniform\"",
                "with route = \"chirped\", or with uniform = true",
            ),
            (
                "surrogate = { library = \"libgpridge.so\" }",
                "with uniform = true, which needs a run without [surrogate]",
            ),
        ] {
            for command in [WorkflowCommand::Rate, WorkflowCommand::Scan] {
                let (status, warning) = marked(keys, command, &plain);
                assert_eq!(status, UNCERTAIN, "{keys}");
                assert!(warning.contains(named), "{warning}");
            }
            let orbit = marked(keys, WorkflowCommand::Orbit, &plain);
            assert_eq!(orbit, ("ok", String::new()));
        }
        for keys in ["", "uniform = true\nroute = \"uniform\""] {
            let asked = marked(keys, WorkflowCommand::Rate, &plain);
            assert_eq!(asked, ("ok", String::new()));
        }

        let mut noisy = plain.clone();
        noisy.status = NOISE_LIMITED;
        let (status, warning) = marked(off, WorkflowCommand::Rate, &noisy);
        assert_eq!(status, NOISE_LIMITED);
        assert!(warning.contains("uniform = true"), "{warning}");
        let mut integrated = plain.clone();
        integrated.formula = Some(RateFormula::BendIntegrated);
        let kept = marked(off, WorkflowCommand::Rate, &integrated);
        assert_eq!(kept, ("ok", String::new()));
        let mut directed = plain.clone();
        assert!(directed.recommended.is_none());
        directed.recommended = Some(Recommendation {
            formula: Formula::DirectionIntegrated,
            ln_kappa: 80.0,
            bar: Some(0.5),
            reason: String::new(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        let kept = marked(off, WorkflowCommand::Rate, &directed);
        assert_eq!(kept, ("ok", String::new()));
    }

    #[test]
    fn only_a_refusal_for_noise_keeps_the_crossover_orbits_from_being_searched() {
        let noise = SiError::ForceNoise {
            noise: 1.0e-4,
            allowed: 1.0e-7,
            target: 0.2,
        };
        assert!(has_noisy_forces(&refused(60.0, noise, Instant::now())));
        let limit = SiError::cosine_limit(6144);
        assert!(!has_noisy_forces(&refused(60.0, limit, Instant::now())));
        assert!(!has_noisy_forces(&row(80.0, 80.0)));
    }

    #[test]
    fn a_soft_bend_replaces_the_plain_rate_it_leaves_behind() {
        let near = or_integrated(&row(80.0, 79.95), best(Formula::Plain, 80.0), 0.0);
        assert_eq!((near.formula, near.ln_kappa), (Formula::Plain, 80.0));
        let soft = or_integrated(&row(80.0, 78.0), best(Formula::Plain, 80.0), 0.0);
        assert_eq!(
            (soft.formula, soft.ln_kappa),
            (Formula::BendIntegrated, 78.0)
        );
        assert!((soft.bar.expect("bar") - 0.11).abs() < 1.0e-15);
        let alone = |integrated| {
            let row = row(80.0, integrated);
            or_integrated(&row, plain_alone(&row, "why").expect("rate"), 0.0)
        };
        assert_eq!(alone(79.95).formula, Formula::Plain);
        let soft = alone(78.0);
        assert_eq!((soft.formula, soft.bar), (Formula::BendIntegrated, None));
        assert!(soft.reason.contains("why"), "{}", soft.reason);
    }

    #[test]
    fn an_integral_that_is_not_used_widens_the_bar_by_its_shift() {
        let config = turning();
        let half = 0.5_f64.ln();
        let settled = |formula, integrated, soft: Option<f64>, wrong| {
            let mut row = row(80.0, integrated);
            row.uniform = Some(UniformSummary {
                soft_modes: soft.map(Ok),
                plain_is_wrong: wrong,
                ..UniformSummary::default()
            });
            row.recommended = Some(best(formula, 80.0));
            settle(&config, &mut row);
            // Settling again must not add it twice.
            settle_counts(&config, &mut row, 0.0);
            row
        };
        let bar = |row: &RateRecord| {
            let best = row.recommended.as_ref().expect("rate");
            assert_eq!(best.ln_kappa, 80.0);
            best.bar.expect("bar")
        };
        for (formula, soft, expected) in [
            (Formula::Plain, None, 0.1 + 0.0625),
            (Formula::Plain, Some(0.05), 0.1 + 0.0625),
            (Formula::Uniform, None, 0.1 + 0.0625),
            (Formula::Uniform, Some(0.05), 0.1 + 0.0625),
            (Formula::Uniform, Some(0.08), 0.1 + 0.08),
        ] {
            for integrated in [80.0625, 79.9375] {
                let row = settled(formula, integrated, soft, false);
                assert!(
                    (bar(&row) - expected).abs() < 1.0e-12,
                    "{formula:?} {soft:?}"
                );
                let reason = &row.recommended.as_ref().unwrap().reason;
                assert!(reason.contains("is not used"), "{reason}");
            }
        }
        let wrong = settled(Formula::Uniform, 80.0625, None, true);
        assert!((bar(&wrong) - 0.1).abs() < 1.0e-12);
        let mut counted = settled(Formula::Plain, 80.0, None, false);
        settle_counts(&config, &mut counted, half / 8.0);
        assert!((bar(&counted) - 0.1 + half / 8.0).abs() < 1.0e-12);

        let mut unknown = settled(Formula::Uniform, 80.0625, None, false);
        let mut noisy = unknown.clone();
        unknown.uniform.as_mut().unwrap().soft_modes = Some(Err("why".to_string()));
        noisy.stopping_bar.products_failure = Some("why".to_string());
        for row in [&mut unknown, &mut noisy] {
            settle_counts(&config, row, 0.0);
            let best = row.recommended.as_ref().unwrap();
            assert_eq!(best.bar, None);
            assert!(!best.reason.contains("the bar contains"), "{}", best.reason);
        }
    }

    #[test]
    fn a_row_says_that_the_check_for_a_soft_bend_failed() {
        let config = turning();
        let warning = |formula, unknown: Option<&str>| {
            let mut row = row(80.0, 78.0);
            if formula != Formula::BendIntegrated {
                row.bend = None;
            }
            row.uniform = Some(UniformSummary {
                unknown_bend: unknown.map(str::to_string),
                ..UniformSummary::default()
            });
            row.recommended = Some(best(formula, 80.0));
            settle(&config, &mut row);
            row.warning.unwrap_or_default()
        };
        for formula in [Formula::Uniform, Formula::Plain] {
            let found = warning(formula, Some("no orbits"));
            assert!(
                found.contains("is not known") && found.contains("no orbits"),
                "{found}"
            );
            assert!(!warning(formula, None).contains("is not known"));
        }
        let along = warning(Formula::BendIntegrated, Some("no orbits"));
        assert!(!along.contains("is not known"), "{along}");
    }

    #[test]
    fn a_bend_that_is_only_estimated_widens_the_bar_by_its_shift_and_error() {
        let config = turning();
        let settled = |formula, ratio, soft: Option<f64>, shift: Option<f64>| {
            let mut row = row(80.0, 80.0);
            row.bend = None;
            row.bend_estimate = Some(BendEstimate {
                shift,
                bar: shift.map(|_| 0.02),
                ..BendEstimate::default()
            });
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(80.0),
                temperature_ratio: ratio,
                soft_modes: soft.map(Ok),
                ..UniformSummary::default()
            });
            row.recommended = Some(Recommendation {
                bar: Some(0.25),
                ..best(formula, 80.0)
            });
            settle(&config, &mut row);
            // Settling again must not add it twice.
            settle_counts(&config, &mut row, 0.0);
            row
        };
        for (formula, ratio, soft, expected) in [
            (Formula::Plain, 0.5, None, 0.25 + 0.17),
            (Formula::Plain, 0.5, Some(0.05), 0.25 + 0.17),
            (Formula::Uniform, 0.8, None, 0.25 + 0.17),
            // The part of the soft modes at the saddle counts once.
            (Formula::Uniform, 0.8, Some(0.05), 0.25 + 0.17),
            (Formula::Uniform, 0.8, Some(0.2), 0.25 + 0.2),
            (Formula::Uniform, 1.2, None, 0.25 + 0.17),
            (Formula::Uniform, 1.2, Some(0.2), 0.25 + 0.2),
        ] {
            for shift in [0.15, -0.15] {
                let row = settled(formula, ratio, soft, Some(shift));
                let best = row.recommended.as_ref().expect("rate");
                let bar = best.bar.expect("bar");
                assert_eq!((best.formula, best.ln_kappa), (formula, 80.0));
                assert!(
                    (bar - expected).abs() < 1.0e-12,
                    "{formula:?} {soft:?} {bar}"
                );
                assert!(best.reason.contains("0.15 with an error of 0.02"));
                assert_eq!(row.status, "ok");
            }
        }
        // Too soft for the estimate: the row warns, and its bar still has the estimate.
        for shift in [-0.24, -0.5_f64] {
            let row = settled(Formula::Plain, 0.5, None, Some(shift));
            let bar = row.recommended.as_ref().and_then(|best| best.bar);
            assert!((bar.expect("bar") - 0.27 - shift.abs()).abs() < 1.0e-12);
            assert_eq!(row.bend_left_out, Some(shift));
            let warning = row.warning.expect("a soft bend");
            assert!(
                warning.contains("The bar contains this estimate"),
                "{warning}"
            );
        }
        let row = settled(Formula::Plain, 0.5, None, None);
        let best = row.recommended.as_ref().expect("rate");
        assert!((best.bar.expect("bar") - 0.25).abs() < 1.0e-12);
        assert_eq!(row.bend_left_out, None);
        assert!(!best.reason.contains("The bar contains"), "{}", best.reason);
        assert!(row.warning.expect("a soft bend").contains("not contain"));
    }

    #[test]
    fn only_a_system_with_another_mode_has_one_across_the_path() {
        let system = |rigid: &str| -> SystemConfig {
            toml::from_str(&format!("name = \"s\"\n{rigid}")).expect("system")
        };
        let has = |rigid, coordinates| has_modes_across(&system(rigid), coordinates, None);
        assert!(!has("", 1) && has("", 2));
        assert!(!has("molecule = true", 6) && has("molecule = true", 9));
        assert!(has("periodic = true", 6));
        let x = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let line = |atoms: usize| {
            let held: Vec<bool> = (0..3 * atoms).map(|dof| dof % 3 > 0).collect();
            let axes = FreeCoordinates::open_axes(&held);
            let free = FreeCoordinates::new(&x[..3 * atoms], &[1.0; 9][..3 * atoms], &held, axes);
            has_modes_across(&system("molecule = true"), 3 * atoms, Some(&free))
        };
        assert!(!line(2) && line(3));
    }

    #[test]
    fn a_soft_mode_moves_the_uniform_rate_by_what_it_moves_the_plain_one() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0]
                [system]
                name = "bend"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config");
        let settled = |integrated, plain_is_wrong| {
            let mut row = row(2.0, integrated);
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(1.5),
                bar: UniformBar {
                    numerical: Some(0.02),
                    ..UniformBar::default()
                },
                temperature_ratio: 0.9,
                plain_is_wrong,
                ..UniformSummary::default()
            });
            row.recommended = Some(best(Formula::Uniform, 1.5));
            settle(&config, &mut row);
            let rate = super::best(&row).expect("a rate");
            (row.recommended.expect("rate"), rate, row.warning)
        };
        for within in [1.95, 2.05] {
            let (stiff, rate, warning) = settled(within, false);
            assert_eq!((stiff.formula, rate.ln_kappa), (Formula::Uniform, 1.5));
            assert_eq!((rate.numerical, warning), (Some(0.02), None));
        }
        let (soft, rate, warning) = settled(1.0, false);
        assert_eq!(soft.formula, Formula::UniformBendIntegrated);
        assert_eq!((soft.ln_kappa, rate.ln_kappa), (0.5, 0.5));
        assert!((rate.bar.expect("bar") - 0.11).abs() < 1.0e-15);
        assert!((rate.numerical.expect("numerical") - 0.03).abs() < 1.0e-15);
        assert!(warning.is_none());

        // The integral starts from a plain rate that is wrong.
        let (kept, rate, warning) = settled(1.0, true);
        assert_eq!((kept.formula, rate.ln_kappa), (Formula::Uniform, 1.5));
        let warning = warning.expect("the shift is left out");
        assert!(warning.contains("by -1.00"), "{warning}");
        assert!(settled(1.95, true).2.is_none());
    }

    /// The integral and the uniform rate start from one orbit, whose error stays
    /// one error in their sum.
    #[test]
    fn the_error_of_the_orbit_is_in_the_bar_of_a_soft_mode_once() {
        const ORBIT: f64 = 0.5;
        let config = turning();
        for formula in [Formula::Plain, Formula::Uniform] {
            let mut row = row(8.0, 4.0);
            row.stopping_bar.total = Some(ORBIT);
            let bend = row.bend.as_mut().expect("bend");
            bend.integrated.bar.gaussian = Some(ORBIT);
            bend.integrated.bar.total = Some(ORBIT + 0.125);
            // A part of the error is that of the products, which come later.
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(8.0),
                bar: UniformBar {
                    next_order: Some(0.25),
                    numerical: Some(ORBIT - 0.0625),
                    total: Some(ORBIT - 0.0625 + 0.25),
                    ..UniformBar::default()
                },
                products: 0.0625,
                ..UniformSummary::default()
            });
            let start = Recommendation {
                bar: Some(ORBIT - 0.0625 + 0.25),
                ..best(formula, 8.0)
            };
            row.recommended = Some(start);
            settle(&config, &mut row);
            // The counts of the orbits choose again in the settled row.
            for _ in 0..2 {
                let rate = super::best(&row).expect("a rate");
                assert_eq!(rate.ln_kappa, 4.0);
                assert_eq!(rate.bar, Some(ORBIT + 0.125 + 0.25), "{formula:?}");
                assert_eq!(rate.numerical, Some(ORBIT + 0.125), "{formula:?}");
                settle_counts(&config, &mut row, 0.0);
            }
        }
    }

    /// The orbit errs by more than the uniform rate here. Else that error caps
    /// what the two share, and hides it when the products are taken off twice.
    #[test]
    fn the_error_of_the_products_is_in_the_bar_once_after_a_choice_with_other_counts() {
        const PRODUCTS: f64 = 0.5;
        const ORBIT: f64 = 0.25 + PRODUCTS;
        const INTEGRAL: f64 = ORBIT + 0.125;
        const NUMERICAL: f64 = 0.125;
        const START: f64 = NUMERICAL + 0.5;
        let config = turning();
        // The plain rate counts 1 and the turn 1/2, or 1/2 and the bend 1.
        let turn = (true, 0.5_f64.ln());
        let bend = (false, 2.0_f64.ln());
        for (turns, counts) in [turn, bend] {
            for start in [Formula::Plain, Formula::Uniform] {
                // The counts alone make the second one choose the integral.
                for (integrated, first) in [(4.0, INTEGRAL - NUMERICAL), (8.0, PRODUCTS)] {
                    let mut row = row(8.0, integrated);
                    row.stopping_bar.total = Some(ORBIT);
                    let bend = row.bend.as_mut().expect("bend");
                    bend.integrated.bar.gaussian = Some(ORBIT);
                    bend.integrated.bar.total = Some(INTEGRAL);
                    if turns {
                        let mut turn = RotationSummary::default();
                        turn.integrated.ln_kappa = Some(integrated);
                        turn.integrated.bar.gaussian = Some(ORBIT);
                        turn.integrated.bar.total = Some(INTEGRAL);
                        (row.bend, row.internal_rotation) = (None, Some(turn));
                    }
                    row.uniform = Some(UniformSummary {
                        ln_kappa: Some(8.0),
                        bar: UniformBar {
                            next_order: Some(START - NUMERICAL),
                            numerical: Some(NUMERICAL),
                            total: Some(START),
                            ..UniformBar::default()
                        },
                        products: PRODUCTS,
                        ..UniformSummary::default()
                    });
                    row.recommended = Some(Recommendation {
                        bar: Some(START),
                        ..best(start, 8.0)
                    });
                    settle(&config, &mut row);
                    let bar = |row: &RateRecord| row.recommended.as_ref().expect("rate").bar;
                    assert_eq!(bar(&row), Some(START + first), "{start:?}, {integrated}");

                    settle_counts(&config, &mut row, counts);
                    let formula = match (start, turns) {
                        (Formula::Plain, true) => Formula::RotationIntegrated,
                        (Formula::Plain, false) => Formula::BendIntegrated,
                        (_, true) => Formula::UniformRotationIntegrated,
                        (_, false) => Formula::UniformBendIntegrated,
                    };
                    assert_eq!(row.recommended.as_ref().expect("rate").formula, formula);
                    assert_eq!(bar(&row), Some(START + INTEGRAL - NUMERICAL), "{formula:?}");
                }
            }
        }
    }

    #[test]
    fn a_row_alone_says_whether_its_bend_may_be_soft() {
        let at = |share: f64| {
            let (ratio, gap) = (1.36, 1.2_f64);
            let mut row = row(0.0, 0.0);
            row.components.action = Some(-gap);
            let ln_a = (gap * ratio / 0.36_f64.powi(2)).ln();
            let one_dimensional = gap + 0.5 * ((4.0 * std::f64::consts::PI / ratio).ln() + ln_a);
            row.ln_kappa = Some(one_dimensional + share);
            row
        };
        assert!(!may_have_soft_bend(&at(0.3), 1.36));
        assert!(may_have_soft_bend(&at(0.4), 1.36));
        // Close to the crossover and above it the shared orbits decide.
        assert!(may_have_soft_bend(&at(0.3), 1.1));
        assert!(may_have_soft_bend(&at(0.3), 0.8));
        assert!(!may_have_soft_bend(&at(0.4), 2.1));
        let mut integrated = at(0.3);
        integrated.formula = Some(RateFormula::BendIntegrated);
        assert!(may_have_soft_bend(&integrated, 1.36));
        let mut none = at(0.3);
        none.ln_kappa = None;
        assert!(may_have_soft_bend(&none, 1.36));
    }

    #[test]
    fn a_soft_bend_without_its_rate_leaves_no_bar() {
        let mut row = row(2.0, 1.95);
        let kept = or_too_soft(&row, best(Formula::Uniform, 1.5));
        assert_eq!((kept.ln_kappa, kept.bar), (1.5, Some(0.1)));
        row.uniform = Some(UniformSummary {
            too_soft: Some("no orbits".to_string()),
            ..UniformSummary::default()
        });
        let left = or_too_soft(&row, best(Formula::Uniform, 1.5));
        assert_eq!((left.ln_kappa, left.bar), (1.5, None));
        assert!(left.reason.contains("no orbits"), "{}", left.reason);
    }

    #[test]
    fn a_rate_that_lost_its_bar_to_a_soft_bend_is_uncertain() {
        let config = turning();
        let settled = |too_soft: Option<&str>, own: Option<&str>| {
            let mut row = row(2.0, 1.95);
            row.recommended = Some(best(Formula::Uniform, 1.5));
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(1.5),
                temperature_ratio: 1.1,
                too_soft: too_soft.map(str::to_string),
                own_potential: own.map(|reason| Err(reason.to_string())),
                ..UniformSummary::default()
            });
            settle(&config, &mut row);
            row
        };
        let known = settled(None, None);
        assert_eq!(known.status, "ok");
        assert!(known.recommended.expect("a rate").bar.is_some());
        let left = settled(Some("no orbits"), None);
        assert_eq!(left.status, UNCERTAIN);
        assert_eq!(left.recommended.expect("a rate").ln_kappa, 1.5);
        let warning = left.warning.expect("a warning");
        assert!(warning.contains("no orbits"), "{warning}");

        let both = settled(Some("no orbits"), Some("no gradient"));
        assert_eq!(both.status, UNCERTAIN);
        let warning = both.warning.expect("a warning");
        for reason in ["no orbits", "no gradient"] {
            assert!(warning.contains(reason), "{warning}");
        }
    }

    /// A row at `T/T_c` with the bend held straight, and with the integral along the
    /// orbit at `ln κ = 1`.
    fn held_straight(temperature_ratio: f64, beyond_orbit: Option<(f64, f64)>) -> RateRecord {
        let mut row = row(2.0, 1.0);
        row.uniform = Some(UniformSummary {
            ln_kappa: Some(1.5),
            temperature_ratio,
            over_bend: Some(OverBend {
                straight: CrossoverRate {
                    ln_kappa: 1.5,
                    bar: CrossoverBar {
                        numerical: 0.1,
                        ..CrossoverBar::default()
                    },
                    zero_point_push: 0.0,
                    neighbours_plain: None,
                    orbit: [0.0, 8.0],
                },
                shift: (-0.3, 0.02),
                beyond_orbit,
                curvature: 1.0,
            }),
            ..UniformSummary::default()
        });
        row.bend_estimate = Some(BendEstimate {
            shift: Some(-0.3),
            bar: Some(0.02),
            ..BendEstimate::default()
        });
        row
    }

    #[test]
    fn a_rate_has_the_shape_of_the_bend_from_the_crossover_up() {
        for (ratio, has) in [(0.99, false), (1.0, true), (2.0, true)] {
            assert_eq!(has_shape_of_bend(&held_straight(ratio, None)), has);
        }
        let mut harmonic = held_straight(2.0, None);
        harmonic.uniform.as_mut().expect("uniform").over_bend = None;
        assert!(!has_shape_of_bend(&harmonic));
    }

    #[test]
    fn a_bend_held_straight_is_integrated_where_the_row_can() {
        let settled = |mut row: RateRecord| {
            let best = settled_over_bend(&mut row).expect("a rate");
            let bend = row.bend_estimate.expect("a shift");
            assert_eq!(best.formula, Formula::UniformBendIntegrated);
            (best.ln_kappa, best.bar.expect("a bar"), bend.shift)
        };
        let close = |found: (f64, f64, Option<f64>), wanted: (f64, f64, f64)| {
            let gaps = [
                found.0 - wanted.0,
                found.1 - wanted.1,
                found.2.unwrap_or(9.9) - wanted.2,
            ];
            assert!(
                gaps.iter().all(|gap| gap.abs() < 1.0e-12),
                "{found:?} {wanted:?}"
            );
        };
        // At the saddle: above the crossover, next to it, and where a bend has no orbit.
        close(settled(held_straight(1.2, None)), (1.2, 0.12, -0.3));
        close(
            settled(held_straight(0.97, Some((0.2, 0.03)))),
            (1.2, 0.12, -0.3),
        );
        close(settled(held_straight(0.8, None)), (1.2, 0.12, -0.3));
        // Along the orbit, with what the uniform rate has beyond it.
        close(
            settled(held_straight(0.8, Some((0.2, 0.03)))),
            (1.2, 0.14, -0.3),
        );
        assert!(needs_bend_along_orbit(&held_straight(
            0.8,
            Some((0.2, 0.03))
        )));
        assert!(!needs_bend_along_orbit(&held_straight(
            0.97,
            Some((0.2, 0.03))
        )));
        assert!(settled_over_bend(&mut row(2.0, 1.0)).is_none());
    }

    /// Next to the crossover the orbit of a row and its integral can both be refused.
    /// The rate with the bend held straight needs neither, and the same goes for what is
    /// left of it above the reactant level.
    #[test]
    fn a_bend_held_straight_has_a_rate_without_an_orbit() {
        for ratio in [1.2, 0.97, 0.8] {
            let mut row = held_straight(ratio, None);
            (row.ln_kappa, row.bend) = (None, None);
            let uniform = row.uniform.as_mut().expect("a uniform rate");
            uniform.bar.numerical = Some(0.1);
            row.recommended = Some(best(Formula::UniformBendIntegrated, 1.2));
            let whole = super::best(&row).expect("a rate");
            assert_eq!((whole.ln_kappa, whole.bar), (1.2, Some(0.1)));
            assert!((whole.numerical.expect("an error") - 0.12).abs() < 1.0e-12);

            row.recommended = Some(best(Formula::BendIntegratedFromReactantLevel, 0.9));
            row.reactant_level = Some(reactant_level::LevelSummary {
                cut_from: Some(Formula::UniformBendIntegrated),
                ..Default::default()
            });
            let left = super::best(&row).expect("a rate");
            assert_eq!((left.ln_kappa, left.numerical), (0.9, whole.numerical));
        }
    }

    /// The part that the uniform rate has beyond the orbit has an error of its own.
    #[test]
    fn the_numerical_error_of_a_bend_held_straight_has_all_its_parts() {
        let mut row = held_straight(0.8, Some((0.2, 0.03)));
        row.uniform.as_mut().expect("a uniform rate").bar.numerical = Some(0.1);
        row.recommended = settled_over_bend(&mut row);
        let own = row.bend_estimate.as_ref().and_then(|bend| bend.bar);
        let numerical = super::best(&row).and_then(|best| best.numerical);
        let along = over_soft_mode(&row).and_then(|(_, _, bar)| bar);
        let [own, numerical, along] = [own, numerical, along].map(|bar| bar.expect("a bar"));
        assert!((own - along - 0.03).abs() < 1.0e-12, "{own} {along}");
        assert!((numerical - 0.1 - own).abs() < 1.0e-12, "{numerical} {own}");
    }

    /// The soft bend itself is in no other part of the bar once the rate is integrated
    /// over it. The error of that integral stays, for a rough integrand too, and so do
    /// the other soft modes.
    #[test]
    fn the_error_of_an_integrated_bend_stays_in_the_bar() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0]
                bend_integral = true
                [system]
                name = "bend"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config");
        let bar = |ratio: f64, own: f64, others: f64| {
            let mut row = held_straight(ratio, None);
            let uniform = row.uniform.as_mut().expect("a uniform rate");
            uniform.over_bend.as_mut().expect("a bend").shift.1 = own;
            uniform.soft_modes = Some(Ok(others));
            uniform.products = 0.005;
            settle(&config, &mut row);
            let once = row.recommended.clone().and_then(|best| best.bar);
            settle_counts(&config, &mut row, 0.0);
            let again = row.recommended.and_then(|best| best.bar);
            assert_eq!(once, again);
            assert_eq!(row.bend_estimate.expect("a bend").bar, Some(own));
            once.expect("a bar")
        };
        for ratio in [1.2, 0.97, 0.8] {
            for (own, others) in [(0.02, 0.0), (0.4, 0.0), (0.4, 0.07)] {
                let found = bar(ratio, own, others);
                assert!((found - 0.105 - own - others).abs() < 1.0e-12, "{found}");
            }
        }

        // The orbit of the row has no uniform rate and an integral without an end. Neither
        // is behind this rate, so it is uncertain only where its own bar lacks a part.
        for (others, status) in [
            (Ok(0.07), "ok"),
            (Err("no gradient".to_string()), UNCERTAIN),
        ] {
            let mut row = held_straight(0.97, None);
            row.bend = Some(BendSummary::refused(format!("{UNFINISHED}: lost")));
            row.recommended = plain_alone(&row, "no orbits");
            assert!(row.recommended.is_some());
            row.uniform.as_mut().expect("a uniform rate").soft_modes = Some(others);
            settle(&config, &mut row);
            assert_eq!(row.status, status);
            assert_eq!(row.warning.is_some(), status == UNCERTAIN);
        }
    }

    #[test]
    fn a_bend_beside_a_saddle_of_another_shape_moves_the_rate_and_widens_its_bar() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0]
                bend_integral = false
                [system]
                name = "bend"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config");
        let settled = |formula, shift: Option<f64>| {
            let mut row = row(2.0, 2.0);
            row.bend = None;
            row.straightening = Some(StraighteningSummary {
                same_shape: false,
                shift,
                refusal: shift.is_none().then(|| "no bend".to_string()),
                ..StraighteningSummary::default()
            });
            row.recommended = Some(best(formula, 2.0));
            settle(&config, &mut row);
            let rate = super::best(&row).expect("a rate");
            let recommended = row.recommended.expect("rate");
            assert_eq!(rate.ln_kappa, recommended.ln_kappa);
            assert_eq!(rate.bar, recommended.bar);
            (recommended, row.warning)
        };
        for (from, to) in [
            (Formula::Plain, Formula::BendIntegrated),
            (Formula::Uniform, Formula::UniformBendIntegrated),
        ] {
            let (moved, warning) = settled(from, Some(-0.5));
            assert_eq!((moved.formula, moved.ln_kappa), (to, 1.5));
            assert!((moved.bar.expect("bar") - 0.6).abs() < 1.0e-15);
            assert!(warning.is_none());
            let (left, warning) = settled(from, None);
            assert_eq!((left.formula, left.ln_kappa), (from, 2.0));
            assert_eq!(left.bar, None);
            let warning = warning.expect("nothing measures the bend");
            assert!(warning.contains("no bend"), "{warning}");
        }
    }

    /// The orbits below the crossover give 3.0 for the plain rate, and the bend moves
    /// it by -2. The uniform rate moves by what is left of that in these orbits.
    #[test]
    fn a_uniform_rate_moves_by_what_its_own_orbits_have_of_the_bend() {
        let moved = |plain: f64, own_orbit: bool| {
            let mut row = row(plain, plain);
            row.bend = None;
            row.straightening = Some(StraighteningSummary {
                same_shape: false,
                shift: Some(-2.0),
                ..StraighteningSummary::default()
            });
            row.uniform = Some(UniformSummary {
                above_neighbours: (!own_orbit).then_some(plain - 3.0),
                ..UniformSummary::default()
            });
            or_straightened(&row, best(Formula::Uniform, 2.5))
        };
        for (plain, own_orbit, shift) in [
            (2.9, false, -2.0),
            (3.0, false, -2.0),
            (3.0, true, -2.0),
            (4.2, false, -0.8),
            (4.2, true, -2.0),
        ] {
            let rate = moved(plain, own_orbit);
            assert_eq!(rate.formula, Formula::UniformBendIntegrated);
            assert!((rate.ln_kappa - 2.5 - shift).abs() < 1.0e-12, "{plain}");
            assert!((rate.bar.expect("bar") - 0.1 + shift).abs() < 1.0e-12);
        }
        let none = moved(5.5, false);
        assert_eq!((none.formula, none.ln_kappa), (Formula::Uniform, 2.5));
        assert_eq!(none.bar, Some(0.1));

        // On both sides of the distance at which the plain rate counts as wrong.
        let sides = [-1.0e-6, 1.0e-6].map(|by| moved(3.0 + NEIGHBOUR_TOLERANCE + by, false));
        assert!((sides[1].ln_kappa - sides[0].ln_kappa).abs() < 3.0e-6);
    }

    /// The bar of the plain rate is 0.1 here. A shift within half of it stays there,
    /// and the uniform rate has the bends in its own bar.
    #[test]
    fn a_soft_bend_of_the_same_shape_moves_the_plain_rate_that_does_not_hold_it() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [60.0]
                [system]
                name = "bend"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config");
        let settled = |from: Recommendation, shift: Option<f64>| {
            let mut row = row(2.0, 2.0);
            row.bend = None;
            row.straightening = Some(StraighteningSummary {
                same_shape: true,
                shift,
                refusal: shift.is_none().then(|| "no common form".to_string()),
                ..StraighteningSummary::default()
            });
            row.recommended = Some(from);
            settle(&config, &mut row);
            assert_eq!(row.ln_kappa, Some(2.0));
            let known = (row.straightening.as_ref()).is_some_and(|bend| bend.shift.is_some());
            assert_eq!(row.status == UNCERTAIN, !known);
            let rate = super::best(&row).expect("a rate");
            let recommended = row.recommended.expect("rate");
            assert_eq!(rate.ln_kappa, recommended.ln_kappa);
            assert_eq!(rate.bar, recommended.bar);
            (recommended, row.warning)
        };
        for (shift, moves) in [(Some(-0.5), true), (Some(-0.04), false), (None, false)] {
            let mut row = row(2.0, 2.0);
            row.bend = None;
            row.straightening = Some(StraighteningSummary {
                same_shape: true,
                shift,
                ..StraighteningSummary::default()
            });
            row.recommended = Some(best(Formula::Plain, 2.0));
            assert_eq!(is_moved(&row), moves, "{shift:?}");
        }
        let (moved, warning) = settled(best(Formula::Plain, 2.0), Some(-0.5));
        assert_eq!(
            (moved.formula, moved.ln_kappa),
            (Formula::BendIntegrated, 1.5)
        );
        assert!((moved.bar.expect("bar") - 0.6).abs() < 1.0e-15);
        assert!(warning.is_none(), "{warning:?}");

        let (held, warning) = settled(best(Formula::Plain, 2.0), Some(-0.04));
        assert_eq!(
            (held.formula, held.ln_kappa, held.bar),
            (Formula::Plain, 2.0, Some(0.1))
        );
        assert!(warning.is_none(), "{warning:?}");

        let (uniform, _) = settled(best(Formula::Uniform, 2.0), Some(-0.5));
        assert_eq!(
            (uniform.formula, uniform.ln_kappa, uniform.bar),
            (Formula::Uniform, 2.0, Some(0.1))
        );

        let mut integrated = row(2.0, 1.0);
        integrated.recommended = Some(best(Formula::Plain, 2.0));
        assert_eq!(shift_that_moves(&integrated), None);
        integrated.bend = None;
        assert_eq!(shift_that_moves(&integrated), Some(0.05));

        let mut straight = held_straight(0.97, None);
        straight.bend = None;
        straight.recommended = Some(best(Formula::Plain, 2.0));
        assert_eq!(shift_that_moves(&straight), None);
        straight.uniform = None;
        assert_eq!(shift_that_moves(&straight), Some(0.05));

        let (refused, warning) = settled(best(Formula::Plain, 2.0), None);
        assert_eq!((refused.formula, refused.ln_kappa), (Formula::Plain, 2.0));
        assert!(refused.bar.is_none_or(|bar| bar >= 2.0));
        let warning = warning.expect("nothing measures the bend");
        assert!(warning.contains("this rate is uncertain"), "{warning}");
        assert!(warning.contains("no common form"), "{warning}");
    }

    #[test]
    fn a_soft_mode_takes_the_push_of_the_zero_point_energy_to_the_bar() {
        let mut row = row(2.0, 1.0);
        row.uniform = Some(UniformSummary {
            zero_point_push: Some(0.3),
            ..UniformSummary::default()
        });
        let uniform = Recommendation {
            zero_point_push: 0.04,
            ..best(Formula::Uniform, 1.8)
        };
        let soft = or_integrated(&row, uniform, 0.0);
        assert_eq!(soft.formula, Formula::UniformBendIntegrated);
        assert!((soft.ln_kappa - 0.5).abs() < 1.0e-15);
        assert!((soft.bar.expect("bar") - 0.41).abs() < 1.0e-15);
        assert!((soft.zero_point_push - 0.34).abs() < 1.0e-15);
    }

    fn turning() -> WorkflowConfig {
        toml::from_str(
            r#"
                temperatures = [300.0]
                [system]
                name = "turn"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config")
    }

    #[test]
    fn the_plain_and_the_integrated_rate_are_compared_with_their_counts() {
        let half = 0.5_f64.ln();
        let config = turning();
        let mut row = row(80.0, 80.0);
        row.recommended = Some(best(Formula::Plain, 80.0));
        settle(&config, &mut row);
        assert_eq!(row.recommended.as_ref().unwrap().formula, Formula::Plain);
        settle_counts(&config, &mut row, half);
        let soft = row.recommended.as_ref().unwrap();
        assert_eq!(soft.formula, Formula::BendIntegrated);
        assert!(soft.reason.contains("either counts"), "{}", soft.reason);
    }

    #[test]
    fn an_integral_over_both_images_does_not_replace_the_rate_it_agrees_with() {
        let config = turning();
        let both = 2.0_f64.ln();
        for formula in [Formula::Plain, Formula::Uniform] {
            let settled = |integrated| {
                let mut row = row(80.0, integrated);
                row.recommended = Some(best(formula, 80.0));
                settle(&config, &mut row);
                let first = row.recommended.as_ref().unwrap().formula;
                assert_ne!(first, formula);
                settle_counts(&config, &mut row, -both);
                (first, row.recommended.unwrap())
            };
            let (_, alike) = settled(80.0 + both);
            assert_eq!((alike.formula, alike.ln_kappa), (formula, 80.0));
            assert!((alike.bar.expect("bar") - 0.1).abs() < 1.0e-12);
            let (first, apart) = settled(82.0);
            assert_eq!((apart.formula, apart.ln_kappa), (first, 82.0));
        }
    }

    #[test]
    fn the_error_of_the_products_does_not_choose_the_formula_with_the_counts_either() {
        let config = turning();
        let half = 0.5_f64.ln();
        for (products, failure) in [(5.0, None), (0.0, Some("no answer".to_string()))] {
            let settled = |integrated: f64| {
                let mut row = row(80.0, integrated);
                row.uniform = Some(UniformSummary {
                    products,
                    ..UniformSummary::default()
                });
                row.stopping_bar.products_failure = failure.clone();
                row.recommended = Some(Recommendation {
                    bar: Some(0.5),
                    ..best(Formula::Plain, 80.0)
                });
                settle(&config, &mut row);
                settle_counts(&config, &mut row, half);
                row.recommended.expect("rate")
            };
            let (near, far) = (settled(80.0 - half - 0.4), settled(80.0 - half - 0.6));
            assert_eq!(near.formula, Formula::Plain);
            assert_eq!(far.formula, Formula::BendIntegrated);
            match failure {
                None => assert!((near.bar.expect("bar") - 0.9 - products).abs() < 1.0e-12),
                Some(_) => assert_eq!(near.bar, None),
            }
        }
    }

    #[test]
    fn a_wrong_plain_rate_warns_of_the_shift_with_the_counts() {
        let config = turning();
        let both = 2.0_f64.ln();
        let mut row = row(80.0, 80.0 + both);
        row.uniform = Some(UniformSummary {
            ln_kappa: Some(79.0),
            temperature_ratio: 0.9,
            plain_is_wrong: true,
            ..UniformSummary::default()
        });
        row.recommended = Some(best(Formula::Uniform, 79.0));
        settle(&config, &mut row);
        assert!(row.warning.as_ref().expect("a shift").contains("by 0.69"));
        settle_counts(&config, &mut row, -both);
        assert_eq!(row.warning, None);
    }

    /// The integral starts from the same orbit, so what a jump of the force does to
    /// its rate is in both and hides no soft mode. It stays in the bar.
    #[test]
    fn an_error_that_both_rates_have_does_not_choose_between_them() {
        const SHARED: f64 = 5.0;
        let config = turning();
        for (formula, integral) in [
            (Formula::Plain, Formula::BendIntegrated),
            (Formula::Uniform, Formula::UniformBendIntegrated),
        ] {
            let settled = |integrated: f64| {
                let mut row = row(80.0, integrated);
                let bar = &mut row.bend.as_mut().expect("a bend").integrated.bar;
                (bar.gaussian, bar.total) = (Some(SHARED), Some(SHARED + 0.01));
                row.stopping_bar.total = Some(SHARED);
                row.uniform = Some(UniformSummary {
                    bar: UniformBar {
                        numerical: Some(SHARED),
                        ..UniformBar::default()
                    },
                    ..UniformSummary::default()
                });
                row.recommended = Some(Recommendation {
                    bar: Some(SHARED + 0.25),
                    numerical: SHARED,
                    ..best(formula, 80.0)
                });
                settle(&config, &mut row);
                let first = row.recommended.clone();
                settle_counts(&config, &mut row, 0.0);
                let last = row.recommended.expect("a rate");
                assert_eq!(first.expect("a rate").bar, last.bar);
                last
            };
            let (near, far) = (settled(79.8), settled(79.7));
            assert_eq!(near.formula, formula);
            assert!((near.bar.expect("a bar") - (SHARED + 0.25 + 0.2)).abs() < 1.0e-12);
            assert_eq!((far.formula, far.ln_kappa), (integral, 79.7));
            assert!((far.bar.expect("a bar") - (SHARED + 0.26)).abs() < 1.0e-12);
            assert!(
                far.reason.contains("that both rates have"),
                "{}",
                far.reason
            );

            let mut before = row(80.0, 80.0);
            before.bend = None;
            before.bend_estimate = Some(BendEstimate {
                shift: Some(-0.2),
                ..BendEstimate::default()
            });
            before.recommended = Some(Recommendation {
                bar: Some(SHARED + 0.25),
                numerical: SHARED,
                ..best(formula, 80.0)
            });
            assert!(needs_bend(&before), "{formula:?}");
        }
        let start = Recommendation {
            bar: Some(SHARED + 0.25),
            numerical: SHARED,
            ..best(Formula::Uniform, 1.0)
        };
        let at_rest = |shift| or_integrated_at_rest(start.clone(), shift, 0.01);
        assert_eq!(at_rest(-0.2).formula, Formula::Uniform);
        let soft = at_rest(-0.3);
        assert_eq!(soft.formula, Formula::UniformBendIntegrated);
        assert!((soft.bar.expect("a bar") - (SHARED + 0.26)).abs() < 1.0e-12);
    }

    #[test]
    fn a_rate_of_unknown_error_is_uncertain_and_reaches_to_no_tunnelling() {
        let config = turning();
        let alone = |plain: f64, refusal: &str, at_saddle: Result<f64, String>| {
            let mut row = row(plain, plain);
            row.bend = None;
            row.uniform = Some(UniformSummary {
                refusal: Some(refusal.to_string()),
                at_saddle: Some(at_saddle),
                ..UniformSummary::default()
            });
            row.recommended = plain_alone(&row, refusal);
            row
        };
        let seen = |row: &RateRecord| {
            let best = row.recommended.as_ref().expect("a rate");
            (row.status, best.ln_kappa, best.bar)
        };
        let shape = format!("only 0 of 4 orbits were found: {OTHER_ROTORS}");
        let mut plain = alone(4.5, &shape, Ok(0.25));
        settle(&config, &mut plain);
        assert_eq!(seen(&plain), (UNCERTAIN, 4.5, Some(4.75)));
        let warning = plain.warning.clone().expect("a warning");
        assert!(warning.contains("uncertain") && warning.contains("straight"));
        // The counts of the orbits come later and settle the row again.
        settle_counts(&config, &mut plain, 0.0);
        assert_eq!(seen(&plain), (UNCERTAIN, 4.5, Some(4.75)));

        // Moved by more than what is left of it.
        let mut moved = alone(5.0, &shape, Ok(0.25));
        moved.straightening = Some(StraighteningSummary {
            shift: Some(-4.0),
            ..StraighteningSummary::default()
        });
        settle(&config, &mut moved);
        assert_eq!(seen(&moved), (UNCERTAIN, 1.0, Some(4.25)));

        // The same without a bar, which no text then speaks of.
        let mut moved = alone(9.0, &shape, Ok(0.25));
        moved.straightening = Some(StraighteningSummary {
            shift: Some(-4.0),
            ..StraighteningSummary::default()
        });
        settle(&config, &mut moved);
        assert_eq!(seen(&moved), (UNCERTAIN, 5.0, None));
        let reason = moved.recommended.expect("a rate").reason;
        assert!(
            reason.contains("-4.00") && !reason.contains("the bar"),
            "{reason}"
        );

        // A range over a factor of more than 100 is no bar.
        for (ln_kappa, bar) in [(4.75, Some(5.0)), (4.875, None), (88.75, None)] {
            let mut cold = alone(ln_kappa, &shape, Ok(0.25));
            settle(&config, &mut cold);
            assert_eq!(seen(&cold), (UNCERTAIN, ln_kappa, bar));
            let warning = cold.warning.expect("a warning");
            assert_eq!(warning.contains("no error bar"), bar.is_none(), "{warning}");
            assert_eq!(warning.contains("reaches to"), bar.is_some(), "{warning}");
        }

        // What the bar gets on top counts, and no text speaks of a bar that is gone.
        for (products, bar) in [(0.125, Some(4.875)), (0.5, None)] {
            let mut cold = alone(4.5, &shape, Ok(0.25));
            cold.uniform.as_mut().expect("a summary").products = products;
            cold.bend_estimate = Some(BendEstimate {
                shift: Some(0.05),
                other_pairs: Some(OtherPairs {
                    shift: 0.2,
                    refusal: Some("Morse index 6".to_string()),
                }),
                ..BendEstimate::default()
            });
            settle(&config, &mut cold);
            assert_eq!(seen(&cold), (UNCERTAIN, 4.5, bar));
            let reason = cold.recommended.expect("a rate").reason;
            for text in [reason, cold.warning.expect("a warning")] {
                assert!(text.contains("Morse index 6"), "{text}");
                assert_eq!(text.contains("the bar"), bar.is_some(), "{text}");
            }
        }

        let mut blind = alone(4.5, "no orbits", Err("not finite".to_string()));
        settle(&config, &mut blind);
        assert_eq!(seen(&blind), (UNCERTAIN, 4.5, None));
        assert!(blind.warning.expect("a warning").contains("not finite"));

        let mut lost = alone(4.5, &shape, Ok(0.25));
        lost.stopping_bar.products_failure = Some("no products".to_string());
        settle(&config, &mut lost);
        assert_eq!(seen(&lost), (UNCERTAIN, 4.5, None));
        let warning = lost.warning.expect("a warning");
        assert!(warning.contains("no products") && !warning.contains("reaches"));

        let mut noisy = alone(4.5, &shape, Ok(0.25));
        noisy.status = NOISE_LIMITED;
        settle(&config, &mut noisy);
        assert_eq!(seen(&noisy), (NOISE_LIMITED, 4.5, Some(4.75)));

        let mut refused = alone(4.5, "", Ok(0.25));
        refused.uniform = Some(UniformSummary {
            ln_kappa: Some(4.0),
            soft_modes: Some(Ok(0.5)),
            ..UniformSummary::default()
        });
        refused.recommended = Some(best(Formula::Uniform, 4.0));
        refused.straightening = Some(StraighteningSummary {
            refusal: Some("two paths".to_string()),
            ..StraighteningSummary::default()
        });
        settle(&config, &mut refused);
        assert_eq!(seen(&refused), (UNCERTAIN, 4.0, Some(4.5)));
        assert!(refused.warning.expect("a warning").contains("two paths"));

        // A run without the uniform rate recommends none.
        let mut unasked = row(4.5, 4.5);
        unasked.bend = None;
        unasked.straightening = refused.straightening;
        settle(&config, &mut unasked);
        assert_eq!((unasked.status, unasked.ln_kappa), (UNCERTAIN, Some(4.5)));
        assert!(unasked.recommended.is_none());
        let warning = unasked.warning.expect("a warning");
        assert!(warning.contains("two paths") && warning.contains("does not contain"));

        // The status names the cause, and the warning says what each would have said.
        for (soft_modes, formula) in [
            (None, Formula::Plain),
            (Some(Err("too soft".to_string())), Formula::Uniform),
        ] {
            let reason = format!("{UNFINISHED}: the ring was lost");
            let mut both = alone(4.5, "no orbits", Ok(0.25));
            both.bend = Some(BendSummary::refused(reason.clone()));
            if let (Some(uniform), Some(_)) = (&mut both.uniform, &soft_modes) {
                uniform.ln_kappa = Some(4.5);
                both.recommended = Some(best(formula, 4.5));
                uniform.soft_modes = soft_modes;
            }
            settle(&config, &mut both);
            settle_counts(&config, &mut both, 0.0);
            assert_eq!(seen(&both), (BEND_UNFINISHED, 4.5, Some(4.75)));
            let warning = both.warning.expect("a warning");
            assert!(warning.contains("this rate is uncertain"), "{warning}");
            assert_eq!(warning.matches(&reason).count(), 1, "{warning}");
        }

        // Only the integral over a soft mode is left. Asked or not, nothing measures
        // the error of the path.
        for recommended in [true, false] {
            let mut integral = alone(4.5, "unstable", Ok(0.25));
            integral.formula = Some(RateFormula::BendIntegrated);
            integral.recommended = plain_alone(&integral, "unstable").filter(|_| recommended);
            settle(&config, &mut integral);
            settle_counts(&config, &mut integral, 0.0);
            assert_eq!(integral.status, UNCERTAIN);
            let bar = integral.recommended.as_ref().map(|best| best.bar);
            assert_eq!(bar, recommended.then_some(Some(4.75)));
            let warning = integral.warning.expect("a warning");
            assert!(warning.contains(ONLY_INTEGRATED), "{warning}");
        }

        // A rate with a bar until the products of the surface failed, and again after.
        let mut failed = alone(4.5, "", Ok(0.25));
        failed.recommended = Some(best(Formula::Plain, 4.5));
        failed.stopping_bar.products_failure = Some("no products".to_string());
        settle(&config, &mut failed);
        assert_eq!(seen(&failed), (UNCERTAIN, 4.5, None));
        assert!(failed
            .warning
            .as_ref()
            .expect("a warning")
            .contains("no products"));
        failed.stopping_bar.products_failure = None;
        settle_counts(&config, &mut failed, 0.0);
        assert_eq!(seen(&failed), ("ok", 4.5, Some(0.1)));

        for (soft_modes, status, bar) in [
            (Ok(0.5), "ok", 0.6),
            (Err("too soft".to_string()), UNCERTAIN, 2.25),
        ] {
            let mut uniform = alone(3.0, "", Ok(0.25));
            uniform.uniform = Some(UniformSummary {
                ln_kappa: Some(2.0),
                soft_modes: Some(soft_modes),
                at_saddle: Some(Ok(0.25)),
                ..UniformSummary::default()
            });
            uniform.recommended = Some(best(Formula::Uniform, 2.0));
            settle(&config, &mut uniform);
            assert_eq!(seen(&uniform), (status, 2.0, Some(bar)));
        }
    }

    #[test]
    fn the_push_of_the_zero_point_energy_hides_no_soft_mode() {
        let row = row(2.0, 1.8);
        let narrow = or_integrated(&row, best(Formula::Uniform, 1.5), 0.0);
        let wide = or_integrated(
            &row,
            Recommendation {
                bar: Some(0.6),
                zero_point_push: 0.5,
                ..best(Formula::Uniform, 1.5)
            },
            0.0,
        );
        for soft in [&narrow, &wide] {
            assert_eq!(soft.formula, Formula::UniformBendIntegrated);
            assert!((soft.ln_kappa - 1.3).abs() < 1.0e-15);
        }
        assert!((wide.bar.expect("bar") - 0.61).abs() < 1.0e-15);
    }

    #[test]
    fn the_bend_is_integrated_only_where_the_estimate_says_it_matters() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [60.0]
                [system]
                name = "bend"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config");
        let estimated = |shift: Option<f64>, formula, bar| {
            let mut row = row(80.0, 78.0);
            row.bend = None;
            row.bend_estimate = Some(BendEstimate {
                shift,
                refusal: shift.is_none().then(|| "lost".to_string()),
                ..BendEstimate::default()
            });
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(80.0),
                temperature_ratio: 0.5,
                ..UniformSummary::default()
            });
            row.recommended = Some(Recommendation {
                bar,
                ..best(formula, 80.0)
            });
            row
        };
        let plain = |shift, bar| needs_bend(&estimated(shift, Formula::Plain, bar));
        assert!(!plain(Some(-0.19), Some(0.3)));
        assert!(plain(Some(-0.21), Some(0.3)));
        assert!(plain(Some(0.21), Some(0.3)));
        assert!(plain(None, Some(0.3)));
        // The estimate is not trusted there, whatever the bar.
        assert!(plain(Some(-0.31), Some(9.0)));
        // Without a bar the plain rate may be off by the tolerance.
        assert!(!plain(Some(-0.06), None) && plain(Some(-0.07), None));
        let uniform = |shift| needs_bend(&estimated(shift, Formula::Uniform, Some(0.3)));
        assert!(!uniform(Some(-0.19)) && uniform(Some(-0.21)) && uniform(None));
        // Without a recommendation the integral changes nothing.
        let mut none = estimated(None, Formula::Plain, Some(0.3));
        none.recommended = None;
        assert!(!needs_bend(&none));

        let settled = |shift, formula| {
            let mut row = estimated(shift, formula, Some(0.3));
            settle(&config, &mut row);
            (row.recommended.expect("rate").reason, row.warning)
        };
        let (reason, warning) = settled(Some(-0.1), Formula::Plain);
        assert!(reason.contains("bend_integral = true"), "{reason}");
        assert!(warning.is_none());
        let (reason, warning) = settled(Some(-0.1), Formula::Uniform);
        assert!(reason.contains("The bar contains"), "{reason}");
        assert!(warning.is_none());
        for shift in [Some(-0.31), None] {
            let warning = settled(shift, Formula::Uniform).1.expect("a soft bend");
            assert!(warning.contains("not integrated"), "{warning}");
            assert!(warning.contains("bend_integral = true gives"), "{warning}");
        }
    }

    /// Each pair that a rate has harmonic is in its bar once, whichever rate that is.
    #[test]
    fn the_other_pairs_of_modes_are_in_the_bar_or_in_the_status() {
        let config = turning();
        let others = |refusal: Option<&str>| OtherPairs {
            shift: 0.2,
            refusal: refusal.map(str::to_string),
        };
        let settled = |integrated: Option<f64>, refusal, formula| {
            let mut row = row(80.0, integrated.unwrap_or(80.0));
            row.bend_estimate = Some(BendEstimate {
                shift: Some(0.05),
                other_pairs: Some(others(refusal)),
                ..BendEstimate::default()
            });
            match integrated {
                Some(_) => row.bend.as_mut().unwrap().other_pairs = Some(others(refusal)),
                None => row.bend = None,
            }
            row.uniform = Some(UniformSummary {
                soft_modes: Some(Ok(0.04)),
                ..UniformSummary::default()
            });
            row.recommended = Some(best(formula, 80.0));
            settle(&config, &mut row);
            settle_counts(&config, &mut row, 0.0);
            row
        };
        for (integrated, formula, last, bar) in [
            (None, Formula::Plain, Formula::Plain, 0.1 + 0.05 + 0.2),
            (None, Formula::Uniform, Formula::Uniform, 0.1 + 0.05 + 0.2),
            (
                Some(80.06),
                Formula::Plain,
                Formula::Plain,
                0.1 + 0.06 + 0.2,
            ),
            (
                Some(81.0),
                Formula::Plain,
                Formula::BendIntegrated,
                0.11 + 0.2,
            ),
        ] {
            let known = settled(integrated, None, formula);
            let rate = known.recommended.expect("a rate");
            assert_eq!((rate.formula, known.status), (last, "ok"));
            assert!((rate.bar.expect("a bar") - bar).abs() < 1.0e-12, "{rate:?}");
            assert!(rate.reason.contains("about 0.20, which the bar contains"));
            assert!(known.warning.is_none());

            let why = "the pair at 821 cm-1: Morse index 6";
            let unknown = settled(integrated, Some(why), formula);
            assert_eq!(unknown.status, BEND_UNFINISHED);
            let rate = unknown.recommended.expect("a rate");
            assert!((rate.bar.expect("a bar") - bar).abs() < 1.0e-12, "{rate:?}");
            for text in [rate.reason, unknown.warning.expect("a warning")] {
                assert!(text.contains(why), "{text}");
                assert!(text.contains("the bar does not contain it"), "{text}");
                assert_eq!(text.matches(why).count(), 1, "{text}");
            }
        }

        // The bar keeps the other pairs beside a refused integral, and nothing for it.
        let mut row = settled(None, None, Formula::Plain);
        row.bend = Some(BendSummary::refused("no path".to_string()));
        settle_counts(&config, &mut row, 0.0);
        let rate = row.recommended.expect("a rate");
        assert!((rate.bar.expect("a bar") - 0.3).abs() < 1.0e-12, "{rate:?}");
        assert!(row.warning.expect("a warning").contains("no path"));
    }

    #[test]
    fn a_missing_integral_is_named_beside_the_rate() {
        let config = |settings: &str| -> WorkflowConfig {
            toml::from_str(&format!(
                r#"
                    temperatures = [60.0]
                    {settings}
                    [system]
                    name = "bend"
                    molecule = true
                    [pes]
                    kind = "cbe"
                    library = "libcbe.so"
                "#
            ))
            .expect("config")
        };
        let with = |bend: Option<BendSummary>, turn: Option<RotationSummary>| {
            let mut row = row(80.0, 78.0);
            row.bend = bend;
            row.internal_rotation = turn;
            row
        };
        let warning =
            |settings: &str, row: &RateRecord| soft_mode_warning(&config(settings), row, 0.0);
        for off in ["bend_integral = false", "route = \"uniform\""] {
            let text = warning(off, &with(None, None)).expect("off");
            assert!(
                text.contains("bend_integral = true gives it for a free nonlinear molecule"),
                "{text}"
            );
        }
        let process = "[surrogate]\nlibrary = \"libgpridge.so\"";
        let text = warning(process, &with(None, None)).expect("off");
        assert!(text.contains("is not computed with [surrogate]"), "{text}");
        let refused = with(Some(BendSummary::refused("no path".to_string())), None);
        let text = warning("", &refused).expect("refused");
        assert!(text.contains("was refused: no path"), "{text}");
        assert!(text.contains("too high or too low"), "{text}");
        assert!(warning("", &row(80.0, 78.0)).is_none());

        // A row is not ok where the integral was begun and has no end. One that
        // does not apply to the molecule says nothing about the bend.
        let unfinished = format!("{UNFINISHED}: the ring was lost");
        let misfit = format!("the energies {MISFIT}");
        for (reason, status) in [
            (&unfinished[..], BEND_UNFINISHED),
            (&misfit[..], BEND_UNFINISHED),
            ("no path", "ok"),
        ] {
            let mut row = with(Some(BendSummary::refused(reason.to_string())), None);
            row.recommended = Some(best(Formula::Plain, 78.0));
            settle(&config(""), &mut row);
            assert_eq!(row.status, status);
            assert!(row.warning.expect("a warning").contains(reason));
        }

        // No plain orbit: the uniform rate tells the side of the crossover.
        let mut lost = with(None, None);
        lost.ln_kappa = None;
        let ratio = |temperature_ratio| UniformSummary {
            ln_kappa: Some(1.0),
            temperature_ratio,
            ..UniformSummary::default()
        };
        lost.recommended = Some(best(Formula::Uniform, 1.0));
        lost.uniform = Some(ratio(0.9));
        let text = warning("", &lost).expect("no orbit");
        assert!(text.contains("needs the plain orbit"), "{text}");

        // At and above the crossover the potential at the saddle tells.
        lost.uniform = Some(ratio(1.0));
        let text = warning("bend_integral = false", &lost).expect("no estimate");
        assert!(
            text.contains("is not computed (bend_integral = true"),
            "{text}"
        );
        let mut at_rest = |shift: Option<f64>| {
            lost.recommended = Some(best(Formula::Uniform, 1.0));
            lost.bend_estimate = Some(BendEstimate {
                shift,
                bar: shift.map(|_| 0.01),
                refusal: shift.is_none().then(|| "no pair".to_string()),
                ..BendEstimate::default()
            });
            settle(&config(""), &mut lost);
            (
                lost.recommended.clone().expect("a rate"),
                lost.warning.clone(),
            )
        };
        let (stiff, warning_of) = at_rest(Some(-0.09));
        assert_eq!((stiff.formula, stiff.ln_kappa), (Formula::Uniform, 1.0));
        assert!(warning_of.is_none());
        for shift in [-0.5, 0.5] {
            let (soft, warning_of) = at_rest(Some(shift));
            assert_eq!(soft.formula, Formula::UniformBendIntegrated);
            assert!((soft.ln_kappa - 1.0 - shift).abs() < 1.0e-15);
            assert!((soft.bar.expect("bar") - 0.11).abs() < 1.0e-15);
            assert!(warning_of.is_none());
        }
        let (refused, warning_of) = at_rest(None);
        assert_eq!(refused.formula, Formula::Uniform);
        let text = warning_of.expect("a warning");
        assert!(text.contains("was refused: no pair"), "{text}");
        lost.bend_estimate = None;
        let turn = "[internal_rotation]\naxis = [0, 1]\nrotor = [2]\nframe = [3]";
        let text = warning(turn, &lost).expect("rotation");
        assert!(text.contains("internal rotation is harmonic"), "{text}");

        // The integral of a row that the uniform rate rescued was refused too.
        lost.uniform = Some(ratio(0.9));
        lost.plain_refusal = Some(Refusal {
            kind: "morse-index".to_string(),
            reason: format!("index 3; the rate{REFUSED_TOO}{NEAR_SPLIT} the split"),
        });
        let text = warning("", &lost).expect("a refused integral");
        assert!(text.contains("diverges"), "{text}");
        assert!(!text.contains("index 3"), "{text}");

        let turn = |route: &str| {
            format!(
                "route = \"{route}\"\nbend_integral = false\n[internal_rotation]\n\
                 axis = [0, 1]\nrotor = [2]\nframe = [3]\n"
            )
        };
        let refused = with(None, Some(RotationSummary::refused("no turn")));
        let text = warning(&turn("uniform"), &refused).expect("refused");
        assert!(text.contains("soft internal rotation"), "{text}");
        assert!(!text.contains("chirped"), "{text}");
        let split = format!("{NEAR_SPLIT} the split");
        let split = with(None, Some(RotationSummary::refused(split)));
        let text = warning(&turn("uniform"), &split).expect("near the split");
        assert!(text.contains("diverges"), "{text}");
        assert!(text.contains("use route = \"chirped\""), "{text}");
        let text = warning(&turn("chirped"), &split).expect("near the split");
        assert!(
            text.contains("diverges") && !text.contains("chirped"),
            "{text}"
        );
        let mut integrated = RotationSummary::default();
        integrated.integrated.ln_kappa = Some(78.0);
        integrated.integrated.bar.total = Some(0.02);
        assert!(warning(&turn("uniform"), &with(None, Some(integrated))).is_none());
    }

    #[test]
    fn the_soft_modes_at_the_saddle_widen_the_bar_and_keep_the_rate() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0]
                [system]
                name = "bend"
                molecule = true
                [pes]
                kind = "rgpot"
                engine = "libengine.so"
                config = "none"
            "#,
        )
        .expect("config");
        let settled = |sizes: Result<f64, String>, formula, ratio, shift: Option<f64>| {
            let mut row = row(2.0, 2.0);
            row.bend = None;
            row.bend_estimate = shift.map(|shift| BendEstimate {
                shift: Some(shift),
                bar: Some(0.01),
                ..BendEstimate::default()
            });
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(1.5),
                bar: UniformBar {
                    total: Some(0.1),
                    ..UniformBar::default()
                },
                temperature_ratio: ratio,
                soft_modes: Some(sizes),
                ..UniformSummary::default()
            });
            row.recommended = Some(best(formula, 1.5));
            settle(&config, &mut row);
            let own = row.recommended.expect("a rate");
            let bar = row.uniform.expect("the uniform rate").bar;
            assert_eq!(own.formula, formula);
            assert_eq!(own.ln_kappa.to_bits(), 1.5_f64.to_bits());
            (own.bar, bar.total, bar.soft_modes, row.warning)
        };
        let near = |value: Option<f64>, expected: f64| {
            assert!(
                (value.expect("a bar") - expected).abs() < 1.0e-12,
                "{value:?}"
            );
        };
        for ratio in [0.9, 1.0, 2.0] {
            let (own, total, part, warning) = settled(Ok(0.7), Formula::Uniform, ratio, None);
            near(own, 0.8);
            near(total, 0.8);
            near(part, 0.7);
            let warning = warning.expect("a soft mode");
            assert!(warning.contains("0.70"), "{warning}");
            assert!(!warning.contains("not contain"), "{warning}");
        }
        let (own, total, _, warning) = settled(Ok(0.7), Formula::Plain, 0.7, None);
        near(own, 0.1);
        near(total, 0.8);
        assert!((warning.expect("a bend"))
            .contains("can be too high or too low by more than a bar says"));
        // A rate with the integral over the bend keeps it.
        for formula in [Formula::Uniform, Formula::UniformBendIntegrated] {
            // It holds more than the shift at the saddle already.
            let (own, total, _, _) = settled(Ok(0.7), formula, 1.2, Some(0.05));
            near(own, 0.8);
            near(total, 0.8);
        }
        assert!(settled(Ok(0.01), Formula::Uniform, 1.2, None).3.is_none());
        for ratio in [0.9, 1.2] {
            let lost = Err("no gradient".to_string());
            let (own, total, part, warning) = settled(lost, Formula::Uniform, ratio, None);
            assert_eq!((own, total, part), (None, None, None));
            let warning = warning.expect("no bar");
            assert!(warning.contains("no bar either"), "{warning}");
            assert!(warning.contains("no gradient"), "{warning}");
        }
        let lost = Err("no gradient".to_string());
        let (own, _, _, warning) = settled(lost, Formula::Uniform, 0.9, Some(0.05));
        assert_eq!(own, None);
        let warning = warning.expect("no bar beside an estimate of the bend");
        assert!(warning.starts_with("this rate is uncertain"), "{warning}");
        let (own, ..) = settled(Ok(0.7), Formula::UniformRotationIntegrated, 0.9, None);
        near(own, 0.8);
    }

    /// The integral on top of the plain rate holds the rotated mode, and has the
    /// others harmonic. On top of the uniform rate the part of every mode counts.
    #[test]
    fn a_rate_over_a_rotation_has_the_part_of_the_other_soft_modes() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0]
                [system]
                name = "turn"
                molecule = true
                [internal_rotation]
                axis = [0, 1]
                rotor = [2]
                frame = [3]
                [pes]
                kind = "rgpot"
                engine = "libengine.so"
                config = "none"
            "#,
        )
        .expect("config");
        let settled = |formula, other: Result<f64, String>| {
            let mut row = row(2.0, 2.0);
            row.bend = None;
            let mut turn = RotationSummary::default();
            turn.integrated.ln_kappa = Some(2.0);
            turn.integrated.bar.total = Some(0.01);
            row.internal_rotation = Some(turn);
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(1.5),
                temperature_ratio: 0.5,
                soft_modes: Some(Ok(0.7)),
                beside_rotation: Some(other),
                ..UniformSummary::default()
            });
            row.recommended = Some(best(formula, 1.5));
            settle(&config, &mut row);
            let turn = row.internal_rotation.expect("the integral");
            let best = row.recommended.expect("a rate");
            let of_soft = best.bar.map(|bar| bar - best.ln_kappa.abs());
            (
                best.bar,
                turn.other_soft_modes,
                row.warning,
                row.status,
                of_soft,
            )
        };
        let own = settled(Formula::Plain, Ok(0.2)).0.expect("a bar");
        for (formula, part) in [
            (Formula::RotationIntegrated, 0.2),
            (Formula::UniformRotationIntegrated, 0.7),
        ] {
            let (bar, other, _, status, _) = settled(formula, Ok(0.2));
            assert_eq!(status, "ok");
            assert!((bar.expect("a bar") - own - part).abs() < 1e-12, "{bar:?}");
            assert_eq!(other, Some(0.2));
        }
        let (_, other, warning, status, of_soft) =
            settled(Formula::RotationIntegrated, Err("no gradient".to_string()));
        assert_eq!((other, status), (None, UNCERTAIN));
        assert!((of_soft.expect("a bar") - 0.7).abs() < 1e-12, "{of_soft:?}");
        assert!(warning.expect("a reason").contains("no gradient"));

        // The plain rate that the counts bring close to the integral has a bar.
        let mut row = row(4.0, 2.0);
        row.bend = None;
        let mut turn = RotationSummary::default();
        turn.integrated.ln_kappa = Some(2.0);
        turn.integrated.bar.total = Some(0.01);
        row.internal_rotation = Some(turn);
        row.uniform = Some(UniformSummary {
            ln_kappa: Some(4.0),
            temperature_ratio: 0.5,
            beside_rotation: Some(Err("no gradient".to_string())),
            ..UniformSummary::default()
        });
        row.recommended = Some(best(Formula::Plain, 4.0));
        settle(&config, &mut row);
        for (counts, formula, status) in [
            (0.0, Formula::RotationIntegrated, UNCERTAIN),
            (2.0, Formula::Plain, "ok"),
            (0.0, Formula::RotationIntegrated, UNCERTAIN),
        ] {
            settle_counts(&config, &mut row, counts);
            let best = row.recommended.as_ref().expect("a rate");
            assert_eq!((best.formula, row.status), (formula, status));
            assert_eq!(best.bar.is_some(), status == "ok", "{best:?}");
        }
    }

    /// Every rate of the row has the other soft modes harmonic. The shift is in the
    /// recommended one alone, and the bar has its size once.
    #[test]
    fn a_rate_beside_a_rotation_moves_with_the_other_soft_modes() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0]
                [system]
                name = "turn"
                molecule = true
                [internal_rotation]
                axis = [0, 1]
                rotor = [2]
                frame = [3]
                [pes]
                kind = "rgpot"
                engine = "libengine.so"
                config = "none"
            "#,
        )
        .expect("config");
        let settled = |formula, turned: f64, own: Option<Result<[f64; 2], String>>| {
            let mut row = row(2.0, 2.0);
            row.bend = None;
            let mut turn = RotationSummary::default();
            turn.integrated.ln_kappa = Some(turned);
            turn.integrated.bar.total = Some(0.01);
            row.internal_rotation = Some(turn);
            row.uniform = Some(UniformSummary {
                ln_kappa: Some(2.0),
                temperature_ratio: 0.5,
                soft_modes: Some(Ok(0.7)),
                beside_rotation: Some(Ok(1.1)),
                own_potential: own,
                ..UniformSummary::default()
            });
            row.recommended = Some(best(formula, 2.0));
            settle(&config, &mut row);
            row
        };
        let bar = |row: &RateRecord| super::best(row).and_then(|best| best.bar).expect("a bar");
        for (formula, turned, size, more) in [
            (Formula::Plain, 2.0, 0.9, 0.9),
            (Formula::RotationIntegrated, 2.0, 0.9, 0.0),
            // The bar for the modes at the saddle has 0.7 already.
            (Formula::UniformRotationIntegrated, 2.0, 0.9, 0.2),
            (Formula::Uniform, 2.0, 0.9, 0.2),
            (Formula::Uniform, 2.0, 0.5, 0.0),
            // A turn that moves the plain rate by 0.05 takes what is left of that.
            (Formula::Plain, 2.05, 0.9, 0.9),
            (Formula::Uniform, 2.05, 0.68, 0.03),
            (Formula::Uniform, 2.05, 0.9, 0.25),
        ] {
            let without = settled(formula, turned, None);
            let mut row = settled(formula, turned, Some(Ok([-0.8, size])));
            for _ in 0..2 {
                let found = super::best(&row).expect("a rate");
                assert!((found.ln_kappa - 1.2).abs() < 1e-12, "{found:?}");
                let gap = bar(&row) - bar(&without);
                assert!((gap - more).abs() < 1e-12, "{formula:?} {size}: {gap}");
                assert_eq!((soft_mode_shift(&row), row.status), (Some(-0.8), "ok"));
                assert_eq!((row.ln_kappa, without.status), (Some(2.0), "ok"));
                let plain = plain(&row).expect("the plain rate");
                assert!((plain.bar.expect("a bar") - 0.8 - bar(&row)).abs() < 1e-12);
                settle_counts(&config, &mut row, 0.0);
            }
        }

        // The rate without tunnelling has the shift too.
        for (shift, status) in [(-1.9, "ok"), (1.9, "ok")] {
            let mut rows = [settled(Formula::Plain, 2.0, Some(Ok([shift, 1.9])))];
            rows[0].recommended.as_mut().expect("a rate").bar = Some(1.95);
            mark_wide_bars(&mut rows);
            assert_eq!(rows[0].status, status);
            rows[0].recommended.as_mut().expect("a rate").bar = Some(2.05);
            mark_wide_bars(&mut rows);
            assert_eq!(rows[0].status, UNCERTAIN);
        }

        for formula in [Formula::Plain, Formula::Uniform] {
            let row = settled(formula, 2.0, Some(Err("no gradient".to_string())));
            assert_eq!((row.status, soft_mode_shift(&row)), (UNCERTAIN, None));
            assert_eq!(super::best(&row).expect("a rate").ln_kappa, 2.0);
            assert!(row.warning.expect("a reason").contains("no gradient"));
        }
    }

    #[test]
    fn a_lost_bar_is_explained_beside_the_warning_of_an_internal_rotation() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0]
                [system]
                name = "turn"
                molecule = true
                [pes]
                kind = "rgpot"
                engine = "libengine.so"
                config = "none"
                [internal_rotation]
                axis = [0, 1]
                rotor = [2]
                frame = [3]
            "#,
        )
        .expect("config");
        let mut row = row(2.0, 2.0);
        row.bend = None;
        row.uniform = Some(UniformSummary {
            ln_kappa: Some(1.5),
            temperature_ratio: 1.2,
            soft_modes: Some(Err("no gradient".to_string())),
            ..UniformSummary::default()
        });
        row.recommended = Some(best(Formula::Uniform, 1.5));
        settle(&config, &mut row);
        assert_eq!(row.recommended.expect("a rate").bar, None);
        let warning = row.warning.expect("both reasons");
        assert!(warning.starts_with("this rate is uncertain"), "{warning}");
        assert!(warning.contains("no gradient"), "{warning}");
        assert!(
            warning.contains("internal rotation is harmonic"),
            "{warning}"
        );
    }

    #[test]
    fn a_bend_integrated_row_is_recommended_under_its_own_name() {
        let mut row = row(88.0, 88.0);
        row.formula = Some(RateFormula::BendIntegrated);
        row.stopping_bar.total = Some(0.01);
        let best = plain_alone(&row, "unused").expect("rate");
        assert_eq!(best.formula, Formula::BendIntegrated);
        assert_eq!((best.ln_kappa, best.bar), (88.0, None));
        assert!(best.reason.contains("Nothing here measures"));
        for recommendation in [Some(best), None] {
            row.recommended = recommendation;
            let integral = Estimate {
                ln_kappa: 88.0,
                bar: None,
                numerical: Some(0.01),
            };
            assert_eq!(recommended(&row), Some(integral));
            assert_eq!(plain(&row), None);
        }
    }

    #[test]
    fn the_plain_rate_carries_its_distance_from_the_recommended_one() {
        let mut row = row(2.0, 2.0);
        row.stopping_bar.total = Some(1.0e-5);
        let bar = |row: &RateRecord| {
            let plain = plain(row).expect("a plain rate");
            assert_eq!((plain.ln_kappa, plain.numerical), (2.0, Some(1.0e-5)));
            plain.bar
        };
        assert_eq!(bar(&row), None);
        assert_eq!(recommended(&row), None);
        row.recommended = Some(best(Formula::Uniform, 1.5));
        assert!((bar(&row).expect("bar") - 0.6).abs() < 1.0e-15);
        row.recommended = Some(best(Formula::Plain, 2.0));
        assert_eq!(bar(&row), Some(0.1));
        assert_eq!(recommended(&row), plain(&row));
        row.recommended.as_mut().expect("plain").bar = None;
        assert_eq!(bar(&row), None);
        row.ln_kappa = None;
        assert_eq!(plain(&row), None);
    }

    #[test]
    fn a_soft_rotation_is_read_from_its_own_integral() {
        let mut row = row(80.0, 80.0);
        row.bend = None;
        let mut turn = RotationSummary::default();
        turn.integrated.ln_kappa = Some(78.0);
        turn.integrated.bar.total = Some(0.02);
        row.internal_rotation = Some(turn);
        let hot = or_integrated(&row, best(Formula::Uniform, 79.0), 0.0);
        let expected = (Formula::UniformRotationIntegrated, 77.0);
        assert_eq!((hot.formula, hot.ln_kappa), expected);
        row.stopping_bar.total = Some(1.0e-5);
        row.recommended = Some(or_integrated(&row, best(Formula::Plain, 80.0), 0.0));
        let formula = row.recommended.as_ref().map(|best| best.formula);
        assert_eq!(formula, Some(Formula::RotationIntegrated));
        let read = super::best(&row).expect("a rate");
        assert_eq!((read.ln_kappa, read.numerical), (78.0, Some(0.02)));
        assert!((read.bar.expect("bar") - 0.12).abs() < 1.0e-15);
        let left = plain(&row).and_then(|plain| plain.bar).expect("bar");
        assert!((left - 2.12).abs() < 1.0e-12);

        row.recommended = Some(best(Formula::Plain, 80.0));
        let read = super::best(&row).expect("a rate");
        assert_eq!((read.ln_kappa, read.numerical), (80.0, Some(1.0e-5)));
    }
}
