//! What the vibrations of the saddle and of the reactants do beyond their parabolas.
//!
//! The rate takes the ratio of the two partition functions with harmonic vibrations,
//! apart from the modes softer than the barrier, which have an integral of their own.
//! A stretch that is far from a parabola at the saddle and not in the reactant moves
//! the rate by several units of `ln κ`, and what both have in common cancels.
//!
//! The saddle and each reactant get the first order of all their vibrations together,
//! and each vibration that is stiff enough gets the exact levels on its own straight
//! line in place of its own part of that order ([`crate::vibration_shift`]). The change
//! by the levels is all that says something about the orders after the first, so its size
//! is the error. Where it is large, neither is known.
//!
//! Everything goes over smoothly, so that no rate jumps with the temperature or with a
//! frequency: from the integral of a soft mode to the levels near the barrier frequency,
//! to no levels where the straight line stays low, and back to the rate without all this
//! where the levels move it by several units.

use std::fmt::Write;
use std::time::Instant;

use serde::Serialize;

use super::crossover::{self, counted, Formula, UniformCalls};
use super::rate_constant::Reaction;
use super::{
    effective_temperature, RateRecord, SurfaceSnapshot, WorkflowCommand, WorkflowConfig,
    WorkflowReport, UNCERTAIN,
};
use crate::bend::Pair;
use crate::loose_modes::{Held, LooseModes};
use crate::vibration_shift::{noise_of_products, Sampling, Vibrations};
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// Frequencies over that of the barrier between which a vibration joins the first order
/// of all of them. A softer one has only its integral.
const JOINS: [f64; 2] = [0.15, 0.3];
/// The same between which the levels take the place of the integral.
const STIFF: [f64; 2] = [0.7, 1.0];
/// Frequency from which the levels are calculated.
const SOFTEST_LINE: f64 = 0.5;
/// Quanta that the potential has to rise to on both sides for the levels to count. The
/// line of a turn, or of a bond that breaks, ends in no wall.
const RISES: [f64; 2] = [2.0, 4.0];
/// Change by the levels between which the rate goes back to the one without them.
const LOST: [f64; 2] = [4.0, 8.0];
/// Largest change by the levels in a rate that is `ok`.
const LARGEST: f64 = 1.0;
/// Largest shift of the saddle in an `ok` rate without reactants to compare with.
const LARGEST_ALONE: f64 = 2.0;
/// Smallest one that a warning names.
const NAMED: f64 = 0.1;
/// Most vibrations of a saddle without reactants. The number of products grows with the
/// square, and they serve only a warning.
const MOST_ALONE: usize = 30;

/// See the text of this module.
#[derive(Clone, Debug, Default, Serialize)]
pub struct VibrationShift {
    /// How far the recommended `ln κ` was moved. `None` without the reactants, where the
    /// rate stays as it was.
    pub shift: Option<f64>,
    /// `ln` of the partition function of the vibrations at the saddle over the harmonic
    /// one, with the integrals over the soft modes that a rate has in any case.
    pub saddle: Option<f64>,
    /// The same of the reactants.
    pub reactants: Option<f64>,
    pub bar: VibrationBar,
    pub evaluations: UniformCalls,
    /// Why it is not known.
    pub refusal: Option<String>,
    /// First order of the saddle that the rate has now.
    #[serde(skip)]
    held: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VibrationBar {
    /// What the bar of the recommended rate gained. It is below zero where the levels
    /// take the place of an integral that was in it.
    pub total: Option<f64>,
    /// Sum of the sizes of what the levels change.
    pub levels: Option<f64>,
    /// Part of the shift that was left out because `levels` is large.
    pub left_out: Option<f64>,
    /// Noise of the products.
    pub numerical: Option<f64>,
}

/// How far the recommended rate was moved.
pub(super) fn shift(row: &RateRecord) -> Option<f64> {
    row.vibration_shift.as_ref()?.shift
}

pub(super) fn numerical(row: &RateRecord) -> f64 {
    (row.vibration_shift.as_ref())
        .filter(|own| own.shift.is_some())
        .and_then(|own| own.bar.numerical)
        .unwrap_or(0.0)
}

/// Part of the first order of the path that the vibrations of the saddle put into the
/// recommended rate. `None` where they were not looked at.
pub(super) fn first_order_held(row: &RateRecord) -> Option<f64> {
    let own = row.vibration_shift.as_ref()?;
    own.held.filter(|_| own.shift.is_some())
}

/// Goes from 0 to 1 between the `ends`, with no slope at either.
fn smooth(x: f64, ends: [f64; 2]) -> f64 {
    let t = ((x - ends[0]) / (ends[1] - ends[0])).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The vibrations of the saddle with those of [`LooseModes`] among them.
struct Saddle<'a> {
    loose: &'a LooseModes,
    own: Vibrations,
    /// Place of each vibration among all modes.
    places: Vec<usize>,
}

/// What one row has of a mode softer than the barrier.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Has {
    /// Its integral is in the rate, and the size of that in the bar.
    Moved,
    /// The size of its integral is in the bar, and the rate has it harmonic.
    InBar,
    /// Another integral, with a bar of its own.
    Integrated,
    Nothing,
}

/// The saddle at one temperature.
struct AtSaddle {
    held: Vec<Held>,
    /// Weight of the integral of each of these against its levels.
    integral: Vec<f64>,
    /// `ln` of the partition function over the harmonic one.
    whole: f64,
    /// Without what the levels do.
    first_order: f64,
    levels: f64,
    numerical: f64,
}

impl<'a> Saddle<'a> {
    fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        loose: &'a LooseModes,
        coldest: f64,
    ) -> Result<(Self, Option<f64>), SiError> {
        let all = loose.vibrations();
        let places: Vec<usize> = (0..all.values.len())
            .filter(|&k| all.values[k] > 0.0)
            .collect();
        let modes: Vec<(f64, &[f64])> = (places.iter())
            .map(|&k| (all.values[k], &all.vectors[k][..]))
            .collect();
        let noise = noise_of_products(pes, system.x_ts, system.masses, &modes)?;
        let how = Sampling {
            softest_line: SOFTEST_LINE * loose.barrier_frequency(),
            coldest,
            noise,
        };
        let own = Vibrations::new(pes, system.x_ts, system.masses, &modes, how)?;
        Ok((Self { loose, own, places }, noise))
    }

    fn at(&self, beta: f64) -> Result<AtSaddle, SiError> {
        let barrier = self.loose.barrier_frequency();
        let ratio = |i: usize| self.own.omega[i] / barrier;
        let rises =
            |i: usize| (self.own.lines[i].as_ref()).map_or(1.0, |line| smooth(line.top, RISES));
        let weights: Vec<f64> = (0..self.places.len())
            .map(|i| smooth(ratio(i), JOINS))
            .collect();
        let first = self.own.first_order(beta, &weights);
        let (mut whole, mut first_order, mut levels) = (first, first, 0.0);
        let held = self.loose.held(beta)?;
        let mut open = vec![true; self.places.len()];
        let mut integral = Vec::with_capacity(held.len());
        for mode in &held {
            let places = mode
                .at
                .iter()
                .filter_map(|at| self.places.iter().position(|k| k == at));
            let n = mode.at.len() as f64;
            for (nth, i) in places.enumerate() {
                open[i] = false;
                let (stiff, rises, v) = (smooth(ratio(i), STIFF), rises(i), weights[i]);
                if nth == 0 {
                    integral.push((1.0 - stiff) * rises);
                }
                let by_levels = self.own.beyond(i, beta);
                let beyond = v * v * (mode.shift - mode.first_order) / n;
                let own = (1.0 - stiff) * (mode.shift - v * v * mode.first_order) / n;
                whole += rises * (stiff * by_levels + own);
                first_order += rises * own;
                let size = rises * (stiff * by_levels + (1.0 - stiff) * beyond)
                    + (1.0 - rises) * by_levels;
                levels += size.abs();
            }
        }
        for i in (0..self.places.len()).filter(|&i| open[i]) {
            let by_levels = self.own.beyond(i, beta);
            whole += rises(i) * by_levels;
            levels += by_levels.abs();
        }
        let found = AtSaddle {
            held,
            integral,
            whole,
            first_order,
            levels,
            numerical: self.own.numerical(beta, &weights),
        };
        finite(&[
            found.whole,
            found.first_order,
            found.levels,
            found.numerical,
        ])?;
        Ok(found)
    }
}

/// The reactants at one temperature: the shift, its first order, what the levels change
/// and the error of the products.
struct AtRest {
    whole: f64,
    first_order: f64,
    levels: f64,
    numerical: f64,
}

impl AtRest {
    fn of(reactants: &[Vibrations], beta: f64) -> Result<Self, SiError> {
        let mut found = Self {
            whole: 0.0,
            first_order: 0.0,
            levels: 0.0,
            numerical: 0.0,
        };
        for own in reactants {
            let weights = vec![1.0; own.omega.len()];
            let first = own.first_order(beta, &weights);
            found.first_order += first;
            found.whole += first;
            found.numerical += own.numerical(beta, &weights);
            for (i, line) in own.lines.iter().enumerate() {
                let by_levels = own.beyond(i, beta);
                found.levels += by_levels.abs();
                found.whole += line
                    .as_ref()
                    .map_or(0.0, |line| smooth(line.top, RISES) * by_levels);
            }
        }
        finite(&[found.whole, found.levels, found.numerical])?;
        Ok(found)
    }
}

fn finite(values: &[f64]) -> Result<(), SiError> {
    if values.iter().all(|value| value.is_finite()) {
        return Ok(());
    }
    Err(SiError::runtime(
        "what the vibrations do beyond their parabolas is not a number",
    ))
}

/// What the rate of the row has of each mode softer than the barrier.
fn what_the_row_has(row: &RateRecord, held: &[Held], loose: &LooseModes) -> Vec<Has> {
    let formula = (row.recommended.as_ref()).map(|best| best.formula);
    let over_bend = matches!(
        formula,
        Some(
            Formula::BendIntegrated
                | Formula::UniformBendIntegrated
                | Formula::BendIntegratedFromReactantLevel
        )
    );
    let moved = crossover::soft_mode_shift(row).is_some();
    let pairs = held.iter().any(|mode| mode.at.len() > 1);
    let estimate = row.bend_estimate.as_ref();
    // The mode of the integral over the bend: its pair, and without pairs the softest.
    let of_row = (row.bend.as_ref().and_then(|bend| bend.pair.as_ref()))
        .or_else(|| estimate.and_then(|bend| bend.pair.as_ref()));
    let vectors = &loose.vibrations().vectors;
    let is_bend = |mode: &&Held| match (&mode.at[..], of_row) {
        (&[a, b], Some(pair)) => pair.is(&Pair::at_rest([&vectors[a], &vectors[b]])),
        _ => false,
    };
    let softest = |among: &dyn Fn(&&Held) -> bool| {
        (held.iter().filter(|mode| among(mode)))
            .min_by(|a, b| a.curvature.total_cmp(&b.curvature))
            .map(|mode| mode.at[0])
    };
    let bend = held.iter().find(is_bend).map(|mode| mode.at[0]);
    let bend = bend.or_else(|| softest(&|mode| (mode.at.len() > 1) == pairs));
    let estimated = row.bend_left_out.is_some() || crossover::soft_shift(row).is_some();
    let others = crossover::other_pairs(row).is_some_and(|pairs| pairs.refusal.is_none());
    let looked = crossover::has_looked_for_bend(row);
    let in_bar = crossover::bar_has_soft_modes(row);
    (held.iter())
        .map(|mode| {
            let (pair, bend) = (mode.at.len() > 1, bend == Some(mode.at[0]));
            if moved && !(pair && looked) {
                Has::Moved
            } else if bend && over_bend {
                Has::Integrated
            } else if (bend && estimated) || (pair && !bend && others) || in_bar {
                Has::InBar
            } else {
                Has::Nothing
            }
        })
        .collect()
}

/// Move the recommended rates of `report`, or say what they leave out where the
/// `reactants` are not known.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply<P: Pes>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    pes: &mut P,
    system: &ColdSystem<'_>,
    reactants: Option<Result<&Reaction, String>>,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let Some(loose) = (report.crossover.as_mut()).and_then(|crossing| crossing.loose.take()) else {
        return;
    };
    let has_rate = |row: &RateRecord| {
        row.recommended
            .as_ref()
            .is_some_and(|best| best.bar.is_some())
            && crossover::best(row).is_some()
    };
    if command == WorkflowCommand::Orbit || pes.curvature_without_surface_calls() {
        return;
    }
    let alone = reactants.is_none();
    let beta_of =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let coldest = (report.results.iter().filter(|row| has_rate(row)))
        .map(beta_of)
        .fold(0.0, f64::max);
    if coldest == 0.0 {
        return;
    }
    let started = Instant::now();
    let (found, calls) = counted(pes, &mut monitor, |pes| {
        let loose = (loose.as_ref()).map_err(|reason| SiError::runtime(reason.clone()))?;
        let modes = loose.vibrations().values.iter();
        let modes = modes.filter(|value| **value > 0.0).count();
        if modes == 0 {
            return Ok(None);
        }
        if config.internal_rotation.is_some() {
            return Err(SiError::runtime(
                "it is not made beside a named internal rotation",
            ));
        }
        if alone && modes > MOST_ALONE {
            return Err(SiError::runtime(format!(
                "without the reactants of [rate_constant] it is made for at most {MOST_ALONE} \
                 vibrations"
            )));
        }
        let (saddle, noise) = Saddle::new(pes, system, loose, coldest)?;
        let how = Sampling {
            softest_line: 0.0,
            coldest,
            noise,
        };
        let reactants = match (&reactants, &config.rate_constant) {
            (Some(Ok(reaction)), Some(settings)) => Some(reaction.vibrations(settings, pes, how)?),
            _ => None,
        };
        Ok(Some((saddle, reactants)))
    });
    // A limit of this step is no fault of the rate, and a failure of the surface is.
    let unknown = config.internal_rotation.is_none() && !(alone && found.is_err());
    let found = match found {
        Ok(None) => return,
        Ok(Some(found)) => Ok(found),
        Err(error) => Err(error.to_string()),
    };
    let mut calls = Some(calls);
    for row in report.results.iter_mut().filter(|row| has_rate(row)) {
        let beta = beta_of(row);
        let own = match &found {
            Err(reason) => Err(reason.clone()),
            Ok((saddle, reactants)) => {
                one_row(row, saddle, reactants.as_deref(), beta).map_err(|error| error.to_string())
            }
        };
        let mut own = own.unwrap_or_else(|reason| {
            if unknown {
                take_ok(
                    row,
                    &format!(
                        "what the vibrations of the saddle and of the reactants do beyond their \
                         parabolas is unknown, and the bar does not contain it: {reason}"
                    ),
                );
            }
            VibrationShift {
                refusal: Some(reason),
                ..VibrationShift::default()
            }
        });
        if let Some(calls) = calls.take() {
            own.evaluations = calls;
            row.wall_seconds += started.elapsed().as_secs_f64();
        }
        row.vibration_shift = Some(own);
    }
}

fn take_ok(row: &mut RateRecord, why: &str) {
    row.warn(&format!("this rate is uncertain: {why}"));
    if row.status == "ok" {
        row.status = UNCERTAIN;
    }
}

/// Move one row and widen its bar.
fn one_row(
    row: &mut RateRecord,
    saddle: &Saddle<'_>,
    reactants: Option<&[Vibrations]>,
    beta: f64,
) -> Result<VibrationShift, SiError> {
    let at = saddle.at(beta)?;
    let has = what_the_row_has(row, &at.held, saddle.loose);
    let moved = crossover::soft_mode_shift(row).unwrap_or(0.0);
    let mut held = moved;
    // What stays of the integrals over the soft modes where the levels are lost.
    let (mut stays, mut bar) = (-moved, 0.0);
    for ((mode, part), has) in at.held.iter().zip(&at.integral).zip(has) {
        let size = mode.shift.abs();
        match has {
            Has::Integrated => held += mode.shift,
            Has::Moved | Has::InBar => {
                bar -= (1.0 - part) * size;
                stays += part * mode.shift;
            }
            Has::Nothing => {
                bar += part * size;
                stays += part * mode.shift;
            }
        }
    }
    let Some(reactants) = reactants else {
        let left_out = at.whole - held;
        name_alone(row, left_out, at.levels);
        return Ok(VibrationShift {
            saddle: Some(at.whole),
            bar: VibrationBar {
                levels: Some(at.levels),
                numerical: Some(at.numerical),
                ..VibrationBar::default()
            },
            ..VibrationShift::default()
        });
    };
    let rest = AtRest::of(reactants, beta)?;
    let whole = at.whole - rest.whole - held;
    let levels = at.levels + rest.levels;
    let known = 1.0 - smooth(levels, LOST);
    let shift = stays + known * (whole - stays);
    let left_out = (whole - shift).abs();
    let numerical = at.numerical + rest.numerical;
    bar += levels + left_out + numerical;
    let first_order = known * at.first_order + (1.0 - known) * (moved + stays);
    if let Some(best) = &mut row.recommended {
        best.ln_kappa += shift;
        best.bar = best.bar.map(|before| (before + bar).max(0.0));
        let _ = write!(
            best.reason,
            ". The vibrations of the saddle and of the reactants beyond their parabolas move ln \
             kappa by {shift:.2}, which is in this rate"
        );
    }
    keep_the_rest(row, first_order - moved - known * rest.first_order);
    if levels > LARGEST {
        take_ok(
            row,
            &format!(
                "vibrations of the saddle or of the reactants are so far from parabolas that \
                 their levels move ln kappa by {levels:.1} beyond the first order, and nothing \
                 measures what they do together"
            ),
        );
    }
    Ok(VibrationShift {
        shift: Some(shift),
        saddle: Some(at.whole),
        reactants: Some(rest.whole),
        bar: VibrationBar {
            total: Some(bar),
            levels: Some(levels),
            left_out: Some(left_out),
            numerical: Some(numerical),
        },
        held: Some(first_order),
        ..VibrationShift::default()
    })
}

/// The bar of a rate over the energies above the lowest level of the reactants has the size
/// of the whole first order. The part of it that is in the rate now goes out.
fn keep_the_rest(row: &mut RateRecord, taken: f64) {
    let correction = row.anharmonic.as_ref().and_then(|own| own.correction);
    let Some(part) = (row.reactant_level.as_mut()).and_then(|level| level.bar.first_order.as_mut())
    else {
        return;
    };
    let Some(rest) = correction
        .map(|whole| (whole - taken).abs())
        .filter(|rest| rest < part)
    else {
        return;
    };
    let less = *part - rest;
    *part = rest;
    if let Some(bar) = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut()) {
        *bar -= less;
    }
}

/// Say what the saddle does alone. The reactants take most of it back where the same bonds
/// are in them, so this is no error of the rate.
fn name_alone(row: &mut RateRecord, left_out: f64, levels: f64) {
    if left_out.abs() < NAMED && levels <= LARGEST_ALONE {
        return;
    }
    let text = format!(
        "the vibrations of the saddle beyond their parabolas would move ln kappa by \
         {left_out:+.1}. The reactants take back what they have in common with it, and without \
         them this rate leaves it out. [rate_constant] with the reactants puts the difference \
         into the rate"
    );
    if left_out.abs() > LARGEST_ALONE || levels > LARGEST_ALONE {
        take_ok(row, &text);
    } else {
        row.warn(&text);
    }
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::super::crossover::{Recommendation, UniformSummary};
    use super::super::reactant_level::LevelSummary;
    use super::super::tests::report_of;
    use super::super::coupling::{self, CouplingSummary};
    use super::super::AnharmonicSummary;
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::spectral::ExternalMotion;
    use crate::PesDeriv;

    /// Potential of one coordinate of mass one.
    #[derive(Clone, Copy)]
    enum Side {
        /// `k x²/2 + c x⁴/24`.
        Quartic(f64, f64),
        /// Depth and exponent.
        Bond(f64, f64),
        /// `h tanh²(a x)`, which has the height `h` far out.
        Shelf(f64, f64),
    }

    impl Side {
        fn all(self, x: f64) -> [f64; 3] {
            match self {
                Self::Quartic(k, c) => [
                    x * x * (0.5 * k + c * x * x / 24.0),
                    x * (k + c * x * x / 6.0),
                    k + 0.5 * c * x * x,
                ],
                Self::Bond(d, a) => {
                    let e = (-a * x).exp();
                    let slope = 2.0 * d * a * (1.0 - e) * e;
                    [
                        d * (1.0 - e).powi(2),
                        slope,
                        2.0 * d * a * a * e * (2.0 * e - 1.0),
                    ]
                }
                Self::Shelf(h, a) => {
                    let t = (a * x).tanh();
                    let s = 1.0 - t * t;
                    [
                        h * t * t,
                        2.0 * h * a * t * s,
                        2.0 * h * a * a * s * (s - 2.0 * t * t),
                    ]
                }
            }
        }
    }

    /// Coordinates that do not know each other.
    struct Sides(Vec<Side>);

    impl Pes for Sides {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let parts: Vec<[f64; 3]> = self.0.iter().zip(xs).map(|(s, x)| s.all(*x)).collect();
            PesDeriv {
                energy: vec![parts.iter().map(|part| part[0]).sum()],
                gradient: Some(parts.iter().map(|part| part[1]).collect()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok((self.0.iter().zip(x).zip(v))
                .map(|((side, x), v)| side.all(*x)[2] * v)
                .collect())
        }

        fn independent_product(
            &mut self,
            _: &[f64],
            _: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            Ok(None)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    const BARRIER: f64 = 5e-3;
    const TOP: Side = Side::Quartic(-BARRIER * BARRIER, 2e-9);
    /// 1.6 times the frequency of the barrier, and five quanta deep.
    const BOND: Side = Side::Bond(0.04, 0.028_284_271);
    const COLD: f64 = 3000.0;

    fn system<'a>(masses: &'a [f64], x_ts: &'a [f64]) -> ColdSystem<'a> {
        ColdSystem {
            masses,
            x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        }
    }

    /// `row` after the step with these vibrations across the barrier.
    fn moved(
        row: RateRecord,
        across: &[Side],
        reactant: Option<&[Side]>,
        beta: f64,
    ) -> (RateRecord, VibrationShift) {
        let mut row = row;
        let mut pes = Sides(std::iter::once(TOP).chain(across.iter().copied()).collect());
        let (masses, x) = (vec![1.0; pes.0.len()], vec![0.0; pes.0.len()]);
        let system = system(&masses, &x);
        let modes = saddle_modes(&mut pes, &x, &masses, ExternalMotion::None).expect("modes");
        let loose = LooseModes::new(&mut pes, &system, &modes).expect("soft modes");
        let (saddle, noise) = Saddle::new(&mut pes, &system, &loose, beta).expect("a saddle");
        let reactant = reactant.map(|sides| {
            let vectors: Vec<Vec<f64>> = (0..sides.len())
                .map(|i| {
                    (0..sides.len())
                        .map(|j| f64::from(u8::from(i == j)))
                        .collect()
                })
                .collect();
            let modes: Vec<(f64, &[f64])> = (sides.iter().zip(&vectors))
                .map(|(side, vector)| (side.all(0.0)[2], &vector[..]))
                .collect();
            let how = Sampling {
                softest_line: 0.0,
                coldest: beta,
                noise,
            };
            let rest = vec![0.0; sides.len()];
            let masses = vec![1.0; sides.len()];
            [
                Vibrations::new(&mut Sides(sides.to_vec()), &rest, &masses, &modes, how)
                    .expect("a reactant"),
            ]
        });
        let shift = one_row(
            &mut row,
            &saddle,
            reactant.as_ref().map(|all| &all[..]),
            beta,
        );
        (row, shift.expect("a shift"))
    }

    fn plain() -> RateRecord {
        let mut row = row(5.0, 5.0);
        row.bend = None;
        row.recommended = Some(Recommendation {
            formula: Formula::Plain,
            ln_kappa: 5.0,
            bar: Some(0.1),
            reason: String::new(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        row.uniform = Some(UniformSummary::default());
        row
    }

    fn best(row: &RateRecord) -> (f64, f64) {
        let best = row.recommended.as_ref().expect("a rate");
        (best.ln_kappa, best.bar.expect("a bar"))
    }

    /// `ln` of the partition function over the harmonic one.
    fn exact(side: Side, beta: f64) -> f64 {
        let Side::Bond(d, a) = side else {
            panic!("only a bond has a formula");
        };
        let omega = a * (2.0 * d).sqrt();
        let level = |n: f64| omega * n - omega * omega * n * n / (4.0 * d);
        let bound = (2.0 * d / omega - 0.5).ceil();
        let sum: f64 = (0..)
            .map(|n| f64::from(n) + 0.5)
            .take_while(|n| n - 0.5 < bound)
            .map(|n| (-beta * level(n)).exp())
            .sum();
        sum.ln() + (2.0 * (0.5 * beta * omega).sinh()).ln()
    }

    #[test]
    fn a_bond_that_only_the_saddle_has_moves_the_rate_by_its_levels() {
        let harmonic = Side::Quartic(BOND.all(0.0)[2], 0.0);
        let (found, shift) = moved(plain(), &[BOND], Some(&[harmonic]), COLD);
        let (rate, bar) = best(&found);
        let miss = exact(BOND, COLD);
        assert!(miss > 0.25, "{miss}");
        assert!((rate - 5.0 - miss).abs() < 2e-3, "{rate} {miss}");
        assert!((bar - 0.1 - shift.bar.total.unwrap()).abs() < 1e-12);
        assert!((rate - 5.0 - miss).abs() < bar);

        // What both have cancels, and the sizes of the changes by the levels stay.
        let (found, shift) = moved(plain(), &[BOND], Some(&[BOND]), COLD);
        let (rate, bar) = best(&found);
        assert!((rate - 5.0).abs() < 1e-9, "{rate}");
        assert!((bar - 0.1 - shift.bar.levels.unwrap()).abs() < 1e-9);
    }

    /// A rate comes with the integral over a soft mode in it, with an integral of its own
    /// or without either, and ends in the same place.
    #[test]
    fn the_integral_over_a_soft_mode_counts_once() {
        let soft = Side::Quartic(0.36 * BARRIER * BARRIER, 3e-8);
        let far = Side::Quartic(soft.all(0.0)[2], 0.0);
        let across = [soft, BOND];
        let reactant = [far, Side::Quartic(BOND.all(0.0)[2], 0.0)];
        let (without, shift) = moved(plain(), &across, Some(&reactant), COLD);
        let of_all = best(&without).0 - 5.0;
        let alone = moved(plain(), &[soft], Some(&[far]), COLD).1.shift.unwrap();
        assert!(alone < -0.1, "{alone}");
        assert!((of_all - alone - exact(BOND, COLD)).abs() < 3e-3);
        assert!(shift.bar.total.unwrap() > alone.abs());

        let mut with = plain();
        let own = with.recommended.as_mut().unwrap();
        own.ln_kappa += alone;
        own.bar = own.bar.map(|bar| bar + alone.abs());
        with.uniform.as_mut().unwrap().soft_mode_shift = Some(alone);
        let (with, _) = moved(with, &across, Some(&reactant), COLD);
        for (a, b) in [best(&with).0, best(&with).1]
            .into_iter()
            .zip([best(&without).0, best(&without).1])
        {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }

    /// The fourth-order potential of a mode with a low shelf falls for good, and the
    /// integral over it has a jump.
    #[test]
    fn a_vibration_without_walls_gives_no_jump_with_the_temperature() {
        let betas = || (0..48).map(|i| 1000.0 * 1.02_f64.powi(i));
        let step = |all: &[f64]| {
            let steps = all.windows(2).map(|pair| (pair[1] - pair[0]).abs());
            steps.fold(0.0, f64::max)
        };
        for (softer, quanta) in [(0.8, 1.6), (1.2, 0.9)] {
            let omega = softer * BARRIER;
            let height = quanta * omega;
            let shelf = Side::Shelf(height, omega / (2.0 * height).sqrt());
            let harmonic = [Side::Quartic(omega * omega, 0.0)];
            let shifts: Vec<f64> = betas()
                .map(|beta| {
                    moved(plain(), &[shelf], Some(&harmonic), beta)
                        .1
                        .shift
                        .unwrap()
                })
                .collect();
            assert!(step(&shifts) < 0.06, "{shifts:?}");
            if softer > 1.0 {
                continue;
            }
            let mut pes = Sides(vec![TOP, shelf]);
            let system = system(&[1.0; 2], &[0.0; 2]);
            let modes = saddle_modes(&mut pes, system.x_ts, system.masses, ExternalMotion::None);
            let loose = LooseModes::new(&mut pes, &system, &modes.expect("modes")).unwrap();
            let alone: Vec<f64> = betas()
                .map(|beta| loose.held(beta).unwrap()[0].shift)
                .collect();
            assert!(step(&alone) > 0.2, "{alone:?}");
        }
    }

    /// The first order of the whole path has the vibrations of the saddle in it.
    #[test]
    fn what_the_rate_has_of_the_first_order_is_no_part_of_the_coupling() {
        let harmonic = [Side::Quartic(BOND.all(0.0)[2], 0.0)];
        let (without, shift) = moved(plain(), &[BOND], Some(&harmonic), COLD);
        let held = shift.held.unwrap();
        for (shift, rest, status) in [(Some(shift), 0.04, "ok"), (None, held + 0.04, UNCERTAIN)] {
            let mut row = without.clone();
            row.vibration_shift = shift;
            row.path_coupling = Some(CouplingSummary {
                first_order: Some(0.5),
                numerical: Some(0.0),
                whole: Some(held + 0.04),
                whole_numerical: Some(0.0),
                ..CouplingSummary::default()
            });
            let mut report = report_of(row);
            coupling::charge(&mut report);
            let row = &report.results[0];
            let part = row.path_coupling.as_ref().unwrap().bar.unwrap();
            assert!((part - rest).abs() < 1e-9, "{part} {rest}");
            assert!((best(row).1 - best(&without).1 - rest).abs() < 1e-9);
            assert_eq!(row.status, status);
        }
    }

    #[test]
    fn levels_far_from_the_first_order_take_the_ok_and_then_the_shift() {
        let bent = |c: f64| Side::Quartic(4.0 * BARRIER * BARRIER, c);
        let harmonic = [bent(0.0)];
        let mut last = f64::INFINITY;
        for (c, status, whole) in [(1e-8, "ok", true), (4e-5, UNCERTAIN, false)] {
            let (row, shift) = moved(plain(), &[bent(c)], Some(&harmonic), COLD);
            let levels = shift.bar.levels.unwrap();
            assert_eq!(row.status, status, "{levels}");
            assert_eq!(levels > LARGEST, status != "ok");
            let left_out = shift.bar.left_out.unwrap();
            assert_eq!(left_out < 1e-12, whole, "{levels} {left_out}");
            // Nothing is lost between the two.
            assert!(shift.bar.total.unwrap() >= levels + left_out - 1e-12);
            assert!(shift.saddle.unwrap() < last);
            last = shift.saddle.unwrap();
        }
    }

    #[test]
    fn without_reactants_the_rate_stays_and_a_large_shift_takes_the_ok() {
        for (sides, status, warned) in [
            (
                vec![Side::Quartic(4.0 * BARRIER * BARRIER, 1e-10)],
                "ok",
                false,
            ),
            (vec![BOND], "ok", true),
            (vec![BOND; 8], UNCERTAIN, true),
        ] {
            let (row, shift) = moved(plain(), &sides, None, COLD);
            assert_eq!(best(&row), (5.0, 0.1));
            assert_eq!((row.status, shift.shift), (status, None));
            assert_eq!(row.warning.is_some(), warned, "{:?}", row.warning);
        }
    }

    /// The bar of a rate over the energies above the level of the reactants has the size of
    /// the whole first order.
    #[test]
    fn what_the_rate_has_of_the_first_order_leaves_the_bar_of_the_reactant_level() {
        let harmonic = [Side::Quartic(BOND.all(0.0)[2], 0.0)];
        let with_level = |correction: f64| {
            let mut row = plain();
            let mut level = LevelSummary::default();
            level.bar.first_order = Some(correction.abs());
            row.reactant_level = Some(level);
            let mut own = AnharmonicSummary::default();
            own.correction = Some(correction);
            row.anharmonic = Some(own);
            row.recommended.as_mut().unwrap().bar = Some(0.1 + correction.abs());
            row
        };
        let (_, alone) = moved(plain(), &[BOND], Some(&harmonic), COLD);
        let first_order = alone.held.unwrap();
        assert!(first_order > 0.25, "{first_order}");
        for (correction, rest) in [
            (first_order + 0.05, 0.05),
            // It says something else than the vibrations at the saddle.
            (-0.2, 0.2),
        ] {
            let (row, _) = moved(with_level(correction), &[BOND], Some(&harmonic), COLD);
            let part = row
                .reactant_level
                .as_ref()
                .unwrap()
                .bar
                .first_order
                .unwrap();
            assert!((part - rest).abs() < 1e-9, "{part} {rest}");
            let expected = 0.1 + rest + alone.bar.total.unwrap();
            assert!((best(&row).1 - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn beside_a_named_rotation_the_rate_stays() {
        let config = |more: &str| {
            toml::from_str::<WorkflowConfig>(&format!(
                r#"
                temperatures = [105.0]
                [system]
                name = "model"
                geometry = "model.xyz"
                [pes]
                kind = "rgpot"
                engine = "engine.so"
                config = "engine.capnp"
                {more}
                "#
            ))
            .expect("test configuration")
        };
        let rotation = "[internal_rotation]\n axis = [0, 1]\n rotor = [2]\n frame = [3]";
        let mut pes = Sides(vec![TOP, BOND]);
        let (masses, x) = ([1.0; 2], [0.0; 2]);
        let system = system(&masses, &x);
        let modes = saddle_modes(&mut pes, &x, &masses, ExternalMotion::None).expect("modes");
        for (more, named) in [("", false), (rotation, true)] {
            let loose = LooseModes::new(&mut pes, &system, &modes).expect("soft modes");
            let mut report = report_of(plain());
            report.crossover = Some(crossover::CrossoverSummary {
                loose: Some(Ok(loose)),
                ..crossover::CrossoverSummary::default()
            });
            apply(
                &config(more),
                WorkflowCommand::Rate,
                &mut pes,
                &system,
                None,
                &mut report,
                |_| SurfaceSnapshot::default(),
            );
            let row = &report.results[0];
            let own = row.vibration_shift.as_ref().expect("a summary");
            assert_eq!((best(row), row.status), ((5.0, 0.1), "ok"));
            assert_eq!(
                (own.refusal.is_some(), own.saddle.is_none()),
                (named, named)
            );
        }
    }
}
