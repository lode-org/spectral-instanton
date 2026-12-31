//! What the motion along the path and across it do to each other.
//!
//! The rate over an orbit takes the vibrations across the path as harmonic, at the
//! curvature that the surface has on the path. Where the path bends or their
//! frequencies change along it, the two motions push each other. To first order in
//! `ħ` this moves `ln κ` by the part of `Γ` with a leg along the path
//! ([`crate::anharmonic::coupling_sum`]). The recommended rate keeps its value, and
//! its bar holds the change.
//!
//! The vibrations across the path have an anharmonicity of their own, which can take
//! most of that part back. Where the part is large, the whole first order of the path
//! is taken as well, and the smaller of the two counts. Neither says much about the
//! orders after it once it is large, so such a rate is not `ok`.
//!
//! A first order that changes fast with temperature says no more, also where it is
//! small. On models with an exact rate its two parts cancelled there, and the rate missed
//! by much more than the first order.
//!
//! A soft mode that is a turn ([`super::turn`]) is not harmonic at all, and the part
//! along the path does not see what that does. Where the rate is integrated over the turn,
//! the turn is held as an angle here. Where it is not, the whole first order counts.

use std::time::Instant;

use serde::Serialize;

use super::anharmonic::Rigid;
use super::crossover::{self, counted, Formula, UniformCalls};
use super::turn;
use super::{
    effective_temperature, row_is_refused, RateRecord, SurfaceSnapshot, WorkflowCommand,
    WorkflowConfig, WorkflowReport, UNCERTAIN,
};
use crate::anharmonic::{noise_bar, Held, PathSum};
use crate::rotation::Turn;
use crate::step_error::Orbit;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// Largest size of the first order with which a rate is `ok`. On models with an exact
/// rate, what is left after a larger one can be as large as the first order itself.
const LARGEST: f64 = 0.25;
/// Largest change of the first order along the path with `ln T` with which a rate is `ok`.
const FASTEST: f64 = 0.75;
/// Share of [`PathDerivatives::change_across`] up to which nothing across a straight path
/// changes. The products of an engine by differences have reached 2e-4.
///
/// [`PathDerivatives::change_across`]: crate::path_derivatives::PathDerivatives::change_across
const UNCHANGED: f64 = 1e-3;
/// Part of the bar that the coupling may add before the whole first order is looked at.
const ADDED: f64 = 1.0 / 3.0;
const ORBIT: &str = "orbit";
const CROSSOVER: &str = "crossover";

/// The first order of the coupling between the motion along the path and across it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CouplingSummary {
    /// Change of `ln κ` by it, with the first correction along the path in it. It is
    /// not in any rate. What an integral over a soft mode holds is not in it.
    pub first_order: Option<f64>,
    /// Numerical error of `first_order`.
    pub numerical: Option<f64>,
    /// `d first_order / d ln T`. Only on a row that would be `ok` by its first order, and
    /// not next to the crossover.
    pub change_with_temperature: Option<f64>,
    /// Error of `change_with_temperature` by the noise of the forces and by too few times.
    pub change_numerical: Option<f64>,
    /// Whether the path is straight and nothing across it changes. `first_order` is then
    /// that of a barrier in one dimension, and the row can be `ok` with a large one.
    pub path_only: bool,
    /// Change of `ln κ` by the whole first order of the path, with what the vibrations
    /// across it do by themselves. Only where `first_order` is large. Next to the
    /// crossover it is what the rate through it has more to first order. The reactants
    /// have a part of it too, which is not taken off.
    pub whole: Option<f64>,
    /// Numerical error of `whole`.
    pub whole_numerical: Option<f64>,
    /// `"orbit"`, or `"crossover"` next to the crossover.
    pub whole_from: Option<&'static str>,
    /// The turn that the rate has as a harmonic vibration, and why. The whole first order
    /// counts then, also where it is the larger one.
    pub harmonic_turn: Option<String>,
    /// First order of the reactants, taken off `whole` for such a turn. Only with
    /// `[anharmonic]`.
    pub reactants: Option<f64>,
    /// What it adds to the bar of `recommended`. `None` on a refused row.
    pub bar: Option<f64>,
    pub evaluations: UniformCalls,
    /// Why `first_order` or `change_with_temperature` is not known. The row is then not
    /// `ok`, and without the first the bar leaves it out.
    pub refusal: Option<String>,
}

impl CouplingSummary {
    /// The first order that counts, with its numerical error: the smaller of the two, or
    /// the whole with a turn that is harmonic.
    fn first(&self) -> Option<(f64, f64)> {
        let along = (self.first_order?, self.numerical.unwrap_or(0.0));
        match self.harmonic_turn {
            Some(_) => self.counted_whole(),
            None => Some(self.counted_whole().unwrap_or(along)),
        }
    }

    /// The whole first order where it is the one that counts.
    fn counted_whole(&self) -> Option<(f64, f64)> {
        let along = (self.first_order?, self.numerical.unwrap_or(0.0));
        let whole = self.whole.zip(self.whole_numerical);
        if self.harmonic_turn.is_some() {
            let apart = self.reactants.unwrap_or(0.0);
            return whole.map(|(whole, numerical)| (whole - apart, numerical));
        }
        whole.filter(|whole| size(*whole) < size(along))
    }
}

/// What the whole first order took. It can be more than the rate itself.
pub(super) fn cost(summary: &CouplingSummary) -> Option<String> {
    let from = summary.whole_from?;
    let calls = &summary.evaluations;
    let parts: Vec<_> = [
        (calls.forces, "forces"),
        (calls.hvps, "Hessian-vector products"),
        (calls.hessians.unwrap_or(0), "Hessians"),
    ]
    .iter()
    .filter(|(count, _)| *count > 0)
    .map(|(count, what)| format!("{count} {what}"))
    .collect();
    let shared = if from == CROSSOVER {
        ". The orbits next to the crossover are in the first such row, and the others share them"
    } else {
        ""
    };
    Some(format!(
        "the bar needed the whole first order of the path (path_coupling), which took {}{shared}",
        parts.join(", ")
    ))
}

/// The numerical error of the plain rate, which a difference from that rate has too.
fn of_plain(row: &RateRecord) -> f64 {
    row.stopping_bar.total.unwrap_or(0.0)
}

fn size((change, numerical): (f64, f64)) -> f64 {
    change.abs() + numerical
}

/// The bar holds the first correction along the path twice, once for itself and once
/// for what comes after it. Only what the coupling is larger than it is new.
fn new_part(row: &RateRecord, size: f64) -> f64 {
    let along = (row.uniform.as_ref()).and_then(|uniform| uniform.bar.next_order);
    (size - 0.5 * along.unwrap_or(0.0)).max(0.0)
}

/// Whether the part along the path is large enough to look at the whole.
fn is_large(row: &RateRecord, size: f64) -> bool {
    let bar = crossover::best(row).and_then(|best| best.bar);
    size > LARGEST || bar.is_some_and(|bar| new_part(row, size) > ADDED * bar)
}

/// Whether the row recommends the plain rate or the one integrated over a turn, which have
/// nothing in their bar for the coupling. The bar of the uniform rate has held on every model
/// with an exact rate. A rate over the channels of the bend already puts the curvature of the
/// path into the bar.
pub(super) fn is_open(row: &RateRecord) -> bool {
    let checked = (row.resonance.as_ref()).is_some_and(|check| check.ln_kappa.is_some());
    !checked
        && !row_is_refused(row.status, row.refusal.is_some())
        && (row.recommended.as_ref()).is_some_and(|best| {
            matches!(best.formula, Formula::Plain | Formula::RotationIntegrated)
                && best.bar.is_some()
        })
}

fn has_bar(row: &RateRecord) -> bool {
    !row_is_refused(row.status, row.refusal.is_some())
        && (row.recommended.as_ref()).is_some_and(|best| best.bar.is_some())
}

/// The turn that the recommended rate has as a harmonic vibration, and why.
fn harmonic_turn(config: &WorkflowConfig, row: &RateRecord) -> Option<String> {
    let turn = config.any_turn()?;
    let formula = row.recommended.as_ref()?.formula;
    if !matches!(formula, Formula::Plain | Formula::BendIntegrated) {
        return None;
    }
    let why = if config.turn().is_none() {
        "the configuration turns the integral over it off".to_string()
    } else {
        let refusal = row
            .internal_rotation
            .as_ref()
            .and_then(|own| own.refusal.as_deref());
        format!(
            "the integral over it was refused: {}. It used {}",
            refusal.unwrap_or("there is no reason"),
            turn::table(turn)
        )
    };
    Some(format!("{}, because {why}", turn::name(turn)))
}

/// Whether the row can end as `ok`. The symmetry numbers of a rate constant can still
/// choose between the plain rate and the one over a soft mode, and give the `ok` back.
fn can_be_ok(config: &WorkflowConfig, row: &RateRecord) -> bool {
    let chosen_again = config.rate_constant.is_some() && crossover::soft_formula(row).is_some();
    row.status == "ok" || (chosen_again && row.status == UNCERTAIN)
}

/// Take the coupling of the open rows from their orbits.
pub(super) fn measure<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    orbits: &[Option<Orbit>],
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let mut rigid: Option<Rigid> = None;
    // The rows next to the crossover share these orbits.
    let mut crossing = None;
    for (row, orbit) in report.results.iter_mut().zip(orbits) {
        let harmonic_turn = harmonic_turn(config, row);
        let open = is_open(row) || (harmonic_turn.is_some() && has_bar(row));
        let Some(orbit) = orbit.as_ref().filter(|_| open) else {
            continue;
        };
        let started = Instant::now();
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        let (sums, evaluations) = counted(pes, monitor, |pes| {
            let rigid = match &mut rigid {
                Some(rigid) => rigid,
                none => none.insert(Rigid::of(pes, system)?),
            };
            let formula = row.recommended.as_ref().map(|best| best.formula);
            let turn = (config.turn())
                .filter(|_| formula == Some(Formula::RotationIntegrated))
                .map(|turn| Turn::new(turn, pes, system, beta))
                .transpose()?;
            let bend = (row.bend.as_ref())
                .filter(|_| formula == Some(Formula::BendIntegrated))
                .and_then(|bend| bend.pair.as_ref());
            let held = match (&turn, bend) {
                (Some(turn), _) => Held::Turn(turn),
                (None, Some(bend)) => Held::Bend(bend),
                (None, None) => Held::Nothing,
            };
            // Nothing lies across a path of one coordinate.
            let Some((sum, mut along)) = rigid.coupling(pes, system, beta, orbit, held)? else {
                return Ok(None);
            };
            let mut out = CouplingSummary {
                first_order: Some(sum.gamma),
                numerical: Some(sum.beads_bar),
                harmonic_turn,
                ..CouplingSummary::default()
            };
            if out.harmonic_turn.is_none() && along.change_across()? <= UNCHANGED {
                out.path_only = true;
                return Ok(Some(out));
            }
            let part = size((sum.gamma, sum.beads_bar));
            if out.harmonic_turn.is_some() {
                match rigid.whole(pes, system, beta, orbit, held) {
                    Ok(sum) => {
                        out.whole = Some(sum.gamma);
                        out.whole_numerical = Some(numerical(&sum));
                        out.whole_from = Some(ORBIT);
                    }
                    Err(error) => out.refusal = Some(error.to_string()),
                }
            // The whole needs at least as many times, and has the same noise.
            } else if !sum.limited && is_large(row, part) {
                // Without the whole the part along the path counts.
                let sum = rigid.whole(pes, system, beta, orbit, held).ok();
                let mut whole = sum.map(|sum| ((sum.gamma, numerical(&sum)), ORBIT));
                let large = whole.is_none_or(|(whole, _)| size(whole) > LARGEST);
                let crosses = matches!(held, Held::Nothing) && large && part > LARGEST;
                if let Some(plain) = row.ln_kappa.filter(|_| crosses) {
                    let options = || super::cold_options(config);
                    whole = rigid
                        .beyond_plain(pes, system, beta, plain, &options, &mut crossing)
                        .map(|(change, error)| ((change, error + of_plain(row)), CROSSOVER))
                        .or(whole);
                }
                out.whole = whole.map(|(whole, _)| whole.0);
                out.whole_numerical = whole.map(|(whole, _)| whole.1);
                out.whole_from = whole.map(|(_, from)| from);
            }
            // The part of the reactants comes later and can still make a large one small.
            let open = out.harmonic_turn.is_some() && config.anharmonic.is_some();
            let small = open || out.first().is_some_and(|first| size(first) <= LARGEST);
            if can_be_ok(config, row) && small && out.whole_from != Some(CROSSOVER) {
                let known = (&sum, &mut along);
                match rigid.coupling_with_temperature(pes, system, beta, orbit, held, known) {
                    Ok((change, error)) => {
                        out.change_with_temperature = Some(change);
                        out.change_numerical = Some(error);
                    }
                    Err(error) => out.refusal = Some(error.to_string()),
                }
            }
            Ok(Some(out))
        });
        row.path_coupling = match sums {
            Ok(summary) => summary.map(|summary| CouplingSummary {
                evaluations,
                ..summary
            }),
            Err(error) => Some(refused(&error, evaluations)),
        };
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
}

fn numerical(sum: &PathSum) -> f64 {
    sum.beads_bar + sum.step.abs() + noise_bar(&sum.noise)
}

fn refused(error: &SiError, evaluations: UniformCalls) -> CouplingSummary {
    let refusal = match error {
        SiError::Coarse(_) | SiError::Index { .. } => {
            format!("to first order its sum does not settle ({error})")
        }
        _ => error.to_string(),
    };
    CouplingSummary {
        refusal: Some(refusal),
        evaluations,
        ..CouplingSummary::default()
    }
}

/// Widen the bars. A rate that is still moved after this has the wrong bar.
pub(super) fn charge(report: &mut WorkflowReport) {
    for row in &mut report.results {
        if report.command == WorkflowCommand::Rate {
            name_unmeasured(row);
        }
        take_off_the_reactants(row);
        widen(row);
        mark(row);
    }
}

/// A row that got the plain rate only from the symmetry numbers has no first order.
fn name_unmeasured(row: &mut RateRecord) {
    let turned_plain = row.path_coupling.is_none() && crossover::soft_formula(row).is_some();
    if turned_plain && is_open(row) {
        row.path_coupling = Some(CouplingSummary {
            refusal: Some("it was not calculated".to_string()),
            ..CouplingSummary::default()
        });
    }
}

fn take_off_the_reactants(row: &mut RateRecord) {
    let terms = (row.anharmonic.as_ref()).map(|own| &own.reactants);
    let known = terms.filter(|terms| !terms.is_empty());
    let sum = known.map(|terms| terms.iter().map(|term| term.value).sum());
    if let Some(summary) = &mut row.path_coupling {
        summary.reactants = sum.filter(|_| summary.harmonic_turn.is_some());
    }
}

fn widen(row: &mut RateRecord) {
    if crossover::best(row).is_none() {
        return;
    }
    let Some(summary) = &row.path_coupling else {
        return;
    };
    let Some(first) = summary.first() else {
        return;
    };
    // The whole has the bend with its own potential, and the estimate of that is in the
    // bar already.
    let bend = (summary.counted_whole()).and(row.bend_left_out);
    // The bar of the plain rate has its own numerical error already.
    let crossing = (summary.counted_whole()).filter(|_| summary.whole_from == Some(CROSSOVER));
    let own = crossing.map_or(0.0, |_| of_plain(row));
    let known = bend.map_or(0.0, f64::abs) + own;
    let part = (new_part(row, size(first)) - known).max(0.0);
    if let Some(summary) = &mut row.path_coupling {
        summary.bar = Some(part);
    }
    let held = (row.reactant_level.as_ref()).and_then(|level| level.bar.first_order);
    if let Some(whole) = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut()) {
        *whole += (part - held.unwrap_or(0.0)).max(0.0);
    }
}

/// Say what the rate leaves out where that is unknown or large, and take the `ok`.
fn mark(row: &mut RateRecord) {
    let Some(summary) = row.path_coupling.as_ref() else {
        return;
    };
    // The bar has the first order of a barrier in one dimension. All smooth ones with an
    // exact rate were inside it, however large that order was.
    if summary.path_only {
        return;
    }
    let what = match &summary.harmonic_turn {
        Some(turn) => format!(
            "what the vibrations across the path do beyond the harmonic order. It has {turn}. As a \
             harmonic vibration a turn is wrong by an unknown amount"
        ),
        None => "what the motion along the path and the one across it do to each other".to_string(),
    };
    let why = summary.refusal.as_deref();
    let text = match summary.first() {
        Some(change) if size(change) <= LARGEST => match (summary.change_with_temperature, why) {
            (Some(change), _)
                if change.abs() <= FASTEST
                    && change.abs() + summary.change_numerical.unwrap_or(0.0) > FASTEST =>
            {
                format!(
                    "this rate is uncertain: it leaves out {what}, and the noise of the forces \
                     hides how fast that changes with temperature ({change:+.2} ± {:.2} for one \
                     unit of ln T)",
                    summary.change_numerical.unwrap_or(0.0)
                )
            }
            (Some(change), _) if change.abs() > FASTEST => format!(
                "this rate is uncertain: it leaves out {what}. That changes fast with \
                     temperature, to first order by {:+.2} in ln kappa for 10 % in temperature \
                     ({change:+.2} for one unit of ln T, and above {FASTEST} the first order is no \
                     measure of the rest)",
                change * 1.1_f64.ln()
            ),
            (None, Some(why)) => format!(
                "this rate is uncertain: it leaves out {what}, and how fast that changes with \
                     temperature is unknown: {why}"
            ),
            (None, None) if summary.whole_from != Some(CROSSOVER) && row.status == "ok" => format!(
                "this rate is uncertain: it leaves out {what}, and how fast that changes with \
                     temperature was not calculated"
            ),
            _ => return,
        },
        Some((change, error)) if change.abs() <= LARGEST => format!(
            "this rate is uncertain: it leaves out {what}. To first order that changes ln kappa by \
             {change:+.2} ± {error:.2}, so it can be above {LARGEST}, where the first order is no \
             measure of the rest"
        ),
        Some((change, _)) => format!(
            "this rate is uncertain: it leaves out {what}. To first order that changes ln kappa by \
             {change:+.2}, and above {LARGEST} the first order is no measure of the rest"
        ),
        None => {
            let why = why.unwrap_or("it was not calculated");
            format!(
                "this rate is uncertain: it leaves out {what}, and the size of that is unknown, \
                 so the bar does not contain it: {why}"
            )
        }
    };
    row.warn(&text);
    if row.status == "ok" {
        row.status = UNCERTAIN;
    }
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::super::crossover::Recommendation;
    use super::super::reactant_level::LevelSummary;
    use super::super::{ResonanceSummary, FOUR_CALL_STEP_BOHR};
    use super::*;
    use crate::anharmonic::tests::{orbit_of, BentTube};
    use crate::node_hessians::random_sign;
    use crate::{DirectionalProduct, PesDeriv};

    /// The first order is nearly all that the rate lacks. The exact rates come from
    /// coupled channels in the coordinates of the tube.
    #[test]
    fn the_first_order_is_what_the_rate_in_a_bent_tube_misses() {
        let mut tube = BentTube {
            barrier: 0.02,
            width: 0.9,
            radius: 1.7,
            spring: 0.05,
            swell: 0.0,
        };
        let masses = [20.0 * 1_822.888_486_209; 3];
        let x_ts = tube.top();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: tube.barrier,
            molecule: false,
            periodic: false,
        };
        let rigid = Rigid::of(&mut tube, &system).expect("the modes of the saddle");
        for (kelvin, exact) in [(41.78, 18.806), (32.5, 47.636), (25.43, 91.031)] {
            let beta = 1.0 / (KB_DEFAULT * kelvin);
            let (rate, orbit) = orbit_of(&mut tube, &system, beta);
            let sum = rigid.coupling(&mut tube, &system, beta, &orbit, Held::Nothing);
            let (sum, _) = sum.expect("a sum").expect("modes across the path");
            let miss = exact - rate;
            println!("{kelvin} {miss} {}", sum.gamma);
            assert!(miss > 0.03);
            assert!((0.8 * miss..1.1 * miss).contains(&sum.gamma));
        }
    }

    /// A tube whose spring along the axis `z` grows by `kink` for each bohr away from the top, so
    /// the third derivatives jump there. The products come from four gradients with an error of
    /// the size `noise` in each component.
    struct Rough {
        tube: BentTube,
        kink: f64,
        /// The distance from the top is `√(y² + round²)`, without a jump where it is not zero.
        round: f64,
        /// `None` for exact products, which the search for the orbit needs.
        noise: Option<f64>,
    }

    impl Rough {
        fn gradient(&self, x: &[f64], noise: f64) -> (f64, Vec<f64>) {
            let mut tube = BentTube { ..self.tube };
            let found = tube.evaluate(x, 1, 3, 1);
            let mut gradient = found.gradient.expect("a gradient");
            let [_, y, z] = x else { unreachable!() };
            let away = self.away(*y);
            gradient[1] += 0.5 * self.kink * y / away * z * z;
            gradient[2] += self.kink * away * z;
            let mut state = (x.iter()).fold(7, |state: u64, x| {
                state.rotate_left(17).wrapping_mul(0x9e37_79b9) ^ x.to_bits()
            });
            for value in &mut gradient {
                *value += random_sign(&mut state, noise);
            }
            (found.energy[0] + 0.5 * self.kink * away * z * z, gradient)
        }

        fn away(&self, y: f64) -> f64 {
            y.hypot(self.round).max(1e-90)
        }
    }

    impl Pes for Rough {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let (energy, gradient): (Vec<f64>, Vec<Vec<f64>>) =
                xs.chunks_exact(d).map(|x| self.gradient(x, 0.0)).unzip();
            PesDeriv {
                energy,
                gradient: Some(gradient.concat()),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            const STEP: f64 = FOUR_CALL_STEP_BOHR;
            let Some(noise) = self.noise else {
                let away = self.away(x[1]);
                let (first, second) = (x[1] / away, self.round.powi(2) / away.powi(3));
                let mut product = self.tube.directional(x, v)?;
                product.value[1] += self.kink * x[2] * (first * v[2] + 0.5 * x[2] * second * v[1]);
                product.value[2] += self.kink * (first * x[2] * v[1] + away * v[2]);
                return Ok(product);
            };
            let size = v.iter().map(|v| v * v).sum::<f64>().sqrt();
            let [near, back, far, behind] = [1.0, -1.0, 2.0, -2.0].map(|share: f64| {
                let moved = x.iter().zip(v).map(|(x, v)| x + share * STEP * v / size);
                self.gradient(&moved.collect::<Vec<_>>(), noise).1
            });
            Ok(DirectionalProduct {
                value: (0..x.len())
                    .map(|i| {
                        let four = 8.0 * (near[i] - back[i]) - (far[i] - behind[i]);
                        size * four / (12.0 * STEP)
                    })
                    .collect(),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 64,
                scale: 1.0,
            })
        }

        fn product_step(&self) -> Option<f64> {
            Some(FOUR_CALL_STEP_BOHR)
        }
    }

    /// The first order and its change with temperature on a [`Rough`] tube. The orbit is the one
    /// without noise.
    fn of_rough(kelvin: f64, kink: f64, round: f64, noise: f64) -> (PathSum, (f64, f64)) {
        let mut surface = Rough {
            tube: BentTube {
                barrier: 0.02,
                width: 0.9,
                radius: 1.7,
                spring: 0.05,
                swell: 0.0,
            },
            kink,
            round,
            noise: None,
        };
        let masses = [20.0 * 1_822.888_486_209; 3];
        let x_ts = surface.tube.top();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.02,
            molecule: false,
            periodic: false,
        };
        let rigid = Rigid::of(&mut surface, &system).expect("the modes of the saddle");
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let orbit = orbit_of(&mut surface, &system, beta).1;
        surface.noise = Some(noise);
        let sum = rigid.coupling(&mut surface, &system, beta, &orbit, Held::Nothing);
        let (sum, mut along) = sum.expect("a sum").expect("modes across the path");
        let known = (&sum, &mut along);
        let change = rigid
            .coupling_with_temperature(&mut surface, &system, beta, &orbit, Held::Nothing, known)
            .expect("a change");
        (sum, change)
    }

    #[test]
    fn noise_of_the_forces_is_an_error_of_the_first_order_and_no_refusal() {
        let (quiet, (slope, _)) = of_rough(32.5, 0.0, 0.0, 0.0);
        assert!(!quiet.limited);
        for noise in [2e-9, 6e-9, 2e-8, 6e-8, 2e-7, 2e-6] {
            let (sum, (change, error)) = of_rough(32.5, 0.0, 0.0, noise);
            assert!(sum.limited);
            assert!((sum.gamma - quiet.gamma).abs() <= sum.beads_bar + quiet.beads_bar);
            // An estimate and no bound, and the slope without noise has an error too.
            assert!((change - slope).abs() <= 1.5 * error + 0.015);
        }
    }

    /// With all cosines of the Hessians the sum settles at 0.110, 0.189 and 0.87.
    #[test]
    fn a_jump_of_the_third_derivatives_does_not_settle_at_a_wrong_first_order() {
        for (kelvin, kink, round) in [(32.5, 0.1, 0.025), (24.0, 0.1, 0.025), (24.0, 1.0, 0.05)] {
            let (sharp, (change, error)) = of_rough(kelvin, kink, 0.0, 0.0);
            let (smooth, (slope, _)) = of_rough(kelvin, kink, round, 0.0);
            assert!((sharp.gamma - smooth.gamma).abs() <= sharp.beads_bar + smooth.beads_bar);
            assert!((change - slope).abs() <= error + 0.03);
            // The last one has too few times. That is an error and no refusal.
            assert_eq!(sharp.limited, kink == 1.0);
            assert!(sharp.beads_bar < 0.03);
        }
    }

    /// Barrier of Eckart along a straight line that is turned out of every coordinate, and
    /// harmonic vibrations across it. The whole first order is that of the line alone.
    struct Turned {
        /// `[v1, v2, l]`: the heights from both sides and the length, in mass-weighted
        /// coordinates.
        barrier: [f64; 3],
        /// Squares of the frequencies across.
        squares: Vec<f64>,
        root: Vec<f64>,
        /// Unit vectors along the line and across it.
        axes: Vec<Vec<f64>>,
        /// The displacement of a product from four gradients. `None` for an exact one.
        displacement: Option<f64>,
    }

    impl Turned {
        fn new(barrier: [f64; 3], line: &[f64], squares: &[f64], masses: &[f64]) -> Self {
            let d = line.len();
            let size = line.iter().map(|v| v * v).sum::<f64>().sqrt();
            // The mirror that takes the first axis to the line, up to its sign.
            let mut normal: Vec<f64> = line.iter().map(|v| v / size).collect();
            normal[0] += normal[0].signum();
            let square: f64 = normal.iter().map(|v| v * v).sum();
            let axes = (0..d)
                .map(|k| {
                    (0..d)
                        .map(|i| f64::from(u8::from(i == k)) - 2.0 * normal[i] * normal[k] / square)
                        .collect()
                })
                .collect();
            Self {
                barrier,
                squares: squares.to_vec(),
                root: masses.iter().map(|m| m.sqrt()).collect(),
                axes,
                displacement: None,
            }
        }

        /// Along the axis `k`, `v` as a mass-weighted vector.
        fn part(&self, k: usize, v: &[f64]) -> f64 {
            let weighted = v.iter().zip(&self.root).map(|(v, r)| v * r);
            weighted.zip(&self.axes[k]).map(|(v, a)| v * a).sum()
        }

        /// Energy, slope and curvature along the line from its top.
        fn along(&self, s: f64) -> [f64; 3] {
            let [v1, v2, l] = self.barrier;
            let (a, b) = (v1 - v2, (v1.sqrt() + v2.sqrt()).powi(2));
            let u = s / l + ((b + a) / (b - a)).ln();
            let (w, v) = (1.0 / (1.0 + (-u).exp()), 1.0 / (1.0 + u.exp()));
            let first = w * v / l;
            let second = first * (v - w) / l;
            [
                a * w + b * w * v,
                (a + b * (v - w)) * first,
                (a + b * (v - w)) * second - 2.0 * b * first * first,
            ]
        }

        /// Sum of the axes with `weights` as a gradient.
        fn joined(&self, weights: &[f64]) -> Vec<f64> {
            let along =
                |i: usize| -> f64 { weights.iter().zip(&self.axes).map(|(w, a)| w * a[i]).sum() };
            (0..self.root.len())
                .map(|i| self.root[i] * along(i))
                .collect()
        }

        fn energy_and_gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let [mut energy, slope, _] = self.along(self.part(0, x));
            let mut weights = vec![slope];
            for (k, square) in self.squares.iter().enumerate() {
                let q = self.part(k + 1, x);
                energy += 0.5 * square * q * q;
                weights.push(square * q);
            }
            (energy, self.joined(&weights))
        }
    }

    impl Pes for Turned {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let (energy, gradient): (Vec<f64>, Vec<Vec<f64>>) = xs
                .chunks_exact(d)
                .map(|x| self.energy_and_gradient(x))
                .unzip();
            PesDeriv {
                energy,
                gradient: Some(gradient.concat()),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let value = if let Some(step) = self.displacement {
                let size = v.iter().map(|v| v * v).sum::<f64>().sqrt();
                let at = |share: f64| -> Vec<f64> {
                    let moved = x.iter().zip(v).map(|(x, v)| x + share * step * v / size);
                    self.energy_and_gradient(&moved.collect::<Vec<_>>()).1
                };
                let [near, back, far, behind] = [1.0, -1.0, 2.0, -2.0].map(at);
                (0..x.len())
                    .map(|i| {
                        let four = 8.0 * (near[i] - back[i]) - (far[i] - behind[i]);
                        size * four / (12.0 * step)
                    })
                    .collect()
            } else {
                let mut weights = vec![self.along(self.part(0, x))[2] * self.part(0, v)];
                let across = self.squares.iter().enumerate();
                weights.extend(across.map(|(k, square)| square * self.part(k + 1, v)));
                self.joined(&weights)
            };
            Ok(DirectionalProduct {
                value,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 64,
                scale: 1.0,
            })
        }

        fn product_step(&self) -> Option<f64> {
            self.displacement
        }
    }

    /// `first_order` and `whole` of [`Turned`], each with its numerical error. The orbit has
    /// exact products, and the sums have those with `displacement`.
    fn both_orders(
        surface: &mut Turned,
        masses: &[f64],
        kelvin: f64,
        displacement: Option<f64>,
    ) -> [(f64, f64); 2] {
        let x_ts = vec![0.0; masses.len()];
        let system = ColdSystem {
            masses,
            x_ts: &x_ts,
            e_ts: surface.along(0.0)[0],
            molecule: false,
            periodic: false,
        };
        let rigid = Rigid::of(surface, &system).expect("the modes of the saddle");
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let orbit = orbit_of(surface, &system, beta).1;
        surface.displacement = displacement;
        let part = rigid.coupling(surface, &system, beta, &orbit, Held::Nothing);
        let part = part.expect("a sum").expect("modes across the path").0;
        let whole = rigid
            .whole(surface, &system, beta, &orbit, Held::Nothing)
            .expect("a sum");
        [part, whole].map(|sum| (sum.gamma, numerical(&sum)))
    }

    /// The barrier is 0.010 bohr wide. A step of 0.02 bohr goes over it, and gives -0.36.
    #[test]
    fn the_whole_first_order_takes_a_step_inside_a_thin_barrier() {
        let masses = [355_609.0; 3];
        let mut surface = Turned::new(
            [0.018_277, 0.026_938, 6.0141],
            &[-0.5598, -0.7790, -0.2826],
            &[5.0092e-6, 3.3842e-5],
            &masses,
        );
        let [first, whole] = both_orders(&mut surface, &masses, 328.4, None);
        println!("{first:?} {whole:?}");
        assert!((first.0 - 0.277).abs() < 0.002, "{first:?}");
        assert!((whole.0 - first.0).abs() <= whole.1 + first.1, "{whole:?}");
        assert!(whole.1 < 0.01, "{whole:?}");
    }

    /// Products from gradients at 0.005 bohr cannot take a much shorter step, so the step
    /// stays too long here and the error has to say so.
    #[test]
    fn the_whole_first_order_knows_that_its_step_is_too_long() {
        let heavy = [5_262_965.0, 54_337.4, 431_518.4].map(|m| [m; 3]).concat();
        let masses = [heavy, vec![323_742.0]].concat();
        let mut surface = Turned::new(
            [0.013_195_7, 0.010_222_2, 6.7595],
            &[
                -0.0041, 0.2356, -0.3781, 0.2719, -0.1803, 0.4103, -0.1333, 0.7099, 0.0677, 0.0232,
            ],
            &[
                4.5416e-5, 2.6308e-5, 1.4650e-5, 1.7513e-4, 6.5862e-5, 1.4696e-4, 6.1673e-7,
                7.0530e-7, 7.5068e-5,
            ],
            &masses,
        );
        let [first, whole] = both_orders(&mut surface, &masses, 282.05, Some(FOUR_CALL_STEP_BOHR));
        println!("{first:?} {whole:?}");
        assert!((first.0 - 0.347).abs() < 0.003, "{first:?}");
        assert!((whole.0 - first.0).abs() <= whole.1 + first.1, "{whole:?}");
    }

    /// [`PathDerivatives::change_across`] of the orbit at 32.5 K for atoms of 20 amu.
    ///
    /// [`PathDerivatives::change_across`]: crate::path_derivatives::PathDerivatives::change_across
    fn change_across(surface: &mut impl Pes, x_ts: &[f64], e_ts: f64) -> f64 {
        let masses = [20.0 * 1_822.888_486_209; 3];
        let system = ColdSystem {
            masses: &masses,
            x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let rigid = Rigid::of(surface, &system).expect("the modes of the saddle");
        let beta = 1.0 / (KB_DEFAULT * 32.5);
        let orbit = orbit_of(surface, &system, beta).1;
        let sum = rigid.coupling(surface, &system, beta, &orbit, Held::Nothing);
        let (_, along) = sum.expect("a sum").expect("modes across the path");
        along.change_across().expect("tangents")
    }

    /// The last tube turns by 0.003 from the middle of the orbit to its end. That is enough.
    #[test]
    fn only_on_a_straight_path_with_constant_vibrations_is_nothing_across_it() {
        let mut straight = Turned::new(
            [0.02, 0.02, 40.0],
            &[-0.56, -0.78, -0.28],
            &[1.4e-6, 1.4e-5],
            &[20.0 * 1_822.888_486_209; 3],
        );
        let top = straight.along(0.0)[0];
        let change = change_across(&mut straight, &[0.0; 3], top);
        assert!(change < 1e-6, "{change}");
        for (radius, swell) in [(1.7, 0.0), (1.0e6, 0.3), (300.0, 0.0)] {
            let mut tube = BentTube {
                barrier: 0.02,
                width: 0.9,
                radius,
                spring: 0.05,
                swell,
            };
            let (x_ts, e_ts) = (tube.top(), tube.barrier);
            let change = change_across(&mut tube, &x_ts, e_ts);
            println!("{radius} {swell} {change}");
            assert!(change > UNCHANGED, "{radius} {swell}: {change}");
        }
    }

    fn plain(change: Option<f64>) -> RateRecord {
        let mut row = row(5.0, 5.0);
        row.recommended = Some(Recommendation {
            formula: Formula::Plain,
            ln_kappa: 5.0,
            bar: Some(0.04),
            reason: String::new(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        let mut uniform = row.uniform.take().unwrap_or_default();
        uniform.bar.next_order = Some(0.03);
        row.uniform = Some(uniform);
        row.path_coupling = Some(CouplingSummary {
            first_order: change,
            numerical: change.map(|_| 0.001),
            ..CouplingSummary::default()
        });
        row
    }

    fn widened(mut row: RateRecord) -> (Option<f64>, Option<f64>) {
        widen(&mut row);
        let best = row.recommended.expect("a rate");
        assert_eq!(best.ln_kappa, 5.0);
        (best.bar, row.path_coupling.expect("a coupling").bar)
    }

    #[test]
    fn the_bar_grows_by_what_the_first_order_is_larger_than_that_along_the_path() {
        for change in [0.055, -0.055] {
            let (bar, part) = widened(plain(Some(change)));
            assert!((part.expect("a part") - 0.041).abs() < 1e-12);
            assert!((bar.expect("a bar") - 0.081).abs() < 1e-12);
        }
        assert_eq!(widened(plain(Some(0.01))), (Some(0.04), Some(0.0)));
        assert_eq!(widened(plain(None)), (Some(0.04), None));
    }

    #[test]
    fn the_part_of_the_reactant_level_counts_once() {
        let mut row = plain(Some(0.055));
        let mut level = LevelSummary::default();
        level.bar.first_order = Some(0.03);
        row.reactant_level = Some(level);
        let bar = widened(row).0.expect("a bar");
        assert!((bar - 0.051).abs() < 1e-12, "{bar}");
    }

    #[test]
    fn the_smaller_first_order_counts() {
        let with = |whole: f64| {
            let mut row = plain(Some(0.4));
            let summary = row.path_coupling.as_mut().expect("a coupling");
            summary.change_with_temperature = Some(0.0);
            (summary.whole, summary.whole_numerical) = (Some(whole), Some(0.004));
            row
        };
        for (whole, part) in [(-0.1, 0.089), (0.9, 0.386)] {
            let (bar, found) = widened(with(whole));
            assert!((found.expect("a part") - part).abs() < 1e-12);
            assert!((bar.expect("a bar") - 0.04 - part).abs() < 1e-12);
        }
        // The whole has the estimate of the bend in it, and the part along the path not.
        for (whole, part) in [(-0.1, 0.059), (-0.02, 0.0), (0.9, 0.386)] {
            let mut row = with(whole);
            row.bend_left_out = Some(-0.03);
            assert!((widened(row).1.expect("a part") - part).abs() < 1e-12);
        }
        // Next to the crossover `whole_numerical` has the error of the plain rate, which
        // the bar has too.
        for (from, part) in [(ORBIT, 0.089), (CROSSOVER, 0.086)] {
            let mut row = with(-0.1);
            row.stopping_bar.total = Some(0.003);
            row.path_coupling.as_mut().expect("a coupling").whole_from = Some(from);
            assert!((widened(row).1.expect("a part") - part).abs() < 1e-12);
        }
        let status = |mut row: RateRecord| {
            mark(&mut row);
            row.status
        };
        assert_eq!((status(with(-0.1)), status(with(0.9))), ("ok", UNCERTAIN));
    }

    #[test]
    fn a_rate_whose_first_order_changes_fast_with_temperature_is_not_ok() {
        let marked = |change: Option<f64>, refusal: Option<&str>| {
            let mut row = plain(Some(0.01));
            let summary = row.path_coupling.as_mut().expect("a coupling");
            summary.change_with_temperature = change;
            summary.refusal = refusal.map(str::to_string);
            mark(&mut row);
            (row.status, row.warning)
        };
        assert_eq!(marked(Some(-0.74), None), ("ok", None));
        let (status, warning) = marked(None, None);
        assert_eq!(status, UNCERTAIN);
        assert!(warning.expect("a warning").contains("was not calculated"));
        let mut crossing = plain(Some(0.01));
        let summary = crossing.path_coupling.as_mut().expect("a coupling");
        summary.whole_from = Some(CROSSOVER);
        mark(&mut crossing);
        assert_eq!((crossing.status, crossing.warning), ("ok", None));
        let (status, warning) = marked(Some(1.25), None);
        assert_eq!(status, UNCERTAIN);
        let warning = warning.expect("a warning");
        assert!(
            warning.contains("by +0.12 in ln kappa for 10 %"),
            "{warning}"
        );
        assert!(warning.contains("+1.25"), "{warning}");
        let (status, warning) = marked(None, Some("no ring"));
        assert_eq!(status, UNCERTAIN);
        assert!(warning.expect("a warning").contains("no ring"));
    }

    /// The symmetry numbers of the rate constant come after the first order.
    #[test]
    fn a_row_that_the_symmetry_numbers_give_its_ok_back_has_the_first_order_and_its_change() {
        let mut row = plain(None);
        (row.path_coupling, row.bend) = (None, None);
        name_unmeasured(&mut row);
        assert!(row.path_coupling.is_none());
        let mut bend = super::super::BendSummary::default();
        bend.integrated.ln_kappa = Some(5.2);
        row.bend = Some(bend);
        name_unmeasured(&mut row);
        mark(&mut row);
        assert_eq!(row.status, UNCERTAIN);
        let warning = row.warning.clone().expect("a warning");
        assert!(warning.contains("was not calculated"), "{warning}");

        let config = |table: &str| -> WorkflowConfig {
            toml::from_str(&format!(
                "temperatures = [60.0]\n[system]\nname = \"bend\"\nmolecule = true\n[pes]\n\
                 kind = \"cbe\"\nlibrary = \"libcbe.so\"\n{table}"
            ))
            .expect("a configuration")
        };
        let (bare, with) = (config(""), config("[rate_constant]\nreactants = []\n"));
        assert!(!can_be_ok(&bare, &row));
        assert!(can_be_ok(&with, &row));
        row.bend = None;
        assert!(!can_be_ok(&with, &row));
        row.status = "ok";
        assert!(can_be_ok(&bare, &row));
    }

    #[test]
    fn a_rate_with_a_large_or_unknown_first_order_is_not_ok() {
        let marked = |mut row: RateRecord| {
            mark(&mut row);
            (row.status, row.warning)
        };
        let mut small = plain(Some(0.249));
        let summary = small.path_coupling.as_mut().expect("a coupling");
        summary.change_with_temperature = Some(0.0);
        assert_eq!(marked(small), ("ok", None));
        let (status, warning) = marked(plain(Some(-3.87)));
        assert_eq!(status, UNCERTAIN);
        assert!(warning.expect("a warning").contains("by -3.87"));

        let mut straight = plain(Some(-3.87));
        let summary = straight.path_coupling.as_mut().expect("a coupling");
        summary.path_only = true;
        assert_eq!(marked(straight), ("ok", None));

        let mut unknown = plain(None);
        unknown.path_coupling.as_mut().expect("a coupling").refusal = Some("no ring".to_string());
        let (status, warning) = marked(unknown);
        assert_eq!(status, UNCERTAIN);
        let warning = warning.expect("a warning");
        assert!(warning.contains("is unknown") && warning.contains("no ring"));

        let mut other = plain(None);
        other.path_coupling = None;
        assert_eq!(marked(other), ("ok", None));
        let mut noisy = plain(Some(0.5));
        noisy.status = super::super::NOISE_LIMITED;
        assert_eq!(marked(noisy).0, super::super::NOISE_LIMITED);
    }

    fn with_harmonic_turn(whole: Option<f64>) -> RateRecord {
        let mut row = plain(Some(0.01));
        let summary = row.path_coupling.as_mut().expect("a coupling");
        summary.harmonic_turn = Some("the turn of atom 6".to_string());
        summary.change_with_temperature = Some(0.0);
        (summary.whole, summary.whole_numerical) = (whole, whole.map(|_| 0.004));
        row
    }

    #[test]
    fn a_turn_that_is_harmonic_has_the_whole_first_order_in_the_bar() {
        let (bar, part) = widened(with_harmonic_turn(Some(-0.2)));
        assert!((part.expect("a part") - 0.189).abs() < 1e-12);
        assert!((bar.expect("a bar") - 0.229).abs() < 1e-12);
        let marked = |mut row: RateRecord| {
            take_off_the_reactants(&mut row);
            mark(&mut row);
            (row.status, row.warning)
        };
        assert_eq!(marked(with_harmonic_turn(Some(-0.2))), ("ok", None));
        let (status, warning) = marked(with_harmonic_turn(Some(0.52)));
        assert_eq!(status, UNCERTAIN);
        let warning = warning.expect("a warning");
        assert!(warning.contains("the turn of atom 6") && warning.contains("+0.52"));
        assert_eq!(marked(with_harmonic_turn(None)).0, UNCERTAIN);

        let mut known = with_harmonic_turn(Some(0.52));
        let mut own = super::super::AnharmonicSummary::default();
        own.reactants.push(super::super::ReactantTerm {
            name: "HCOH".to_string(),
            value: 0.4,
        });
        known.anharmonic = Some(own);
        assert_eq!(marked(known), ("ok", None));
    }

    #[test]
    fn a_turn_is_harmonic_in_a_recommended_plain_rate() {
        let config: WorkflowConfig = toml::from_str(
            "temperatures = [100.0]\n[system]\nname = \"turn\"\nmolecule = true\n[pes]\nkind = \
             \"cbe\"\nlibrary = \"libcbe.so\"\n[internal_rotation]\naxis = [0, 1]\nrotor = \
             [2]\nframe = [3]\n",
        )
        .expect("a configuration");
        let mut row = plain(None);
        assert!(harmonic_turn(&config, &row).is_some());
        row.recommended.as_mut().expect("a rate").formula = Formula::RotationIntegrated;
        assert_eq!(harmonic_turn(&config, &row), None);
        row.recommended.as_mut().expect("a rate").formula = Formula::Plain;
        row.internal_rotation = Some(super::super::RotationSummary {
            refusal: Some("no ring".to_string()),
            ..super::super::RotationSummary::default()
        });
        let turn = harmonic_turn(&config, &row).expect("a turn");
        assert!(turn.contains("no ring"), "{turn}");
        row.recommended = None;
        assert_eq!(harmonic_turn(&config, &row), None);
    }

    #[test]
    fn the_rate_over_a_turn_has_its_first_order_too() {
        let mut row = plain(None);
        row.recommended.as_mut().expect("a rate").formula = Formula::RotationIntegrated;
        assert!(is_open(&row));
        row.recommended.as_mut().expect("a rate").formula = Formula::BendIntegrated;
        assert!(!is_open(&row));
    }

    #[test]
    fn the_whole_is_asked_for_where_the_part_is_large_beside_the_bar() {
        let row = plain(None);
        assert!(!is_large(&row, 0.028));
        assert!(is_large(&row, 0.029));
        let mut wide = plain(None);
        wide.recommended.as_mut().expect("a rate").bar = Some(2.0);
        assert!(!is_large(&wide, 0.25));
        assert!(is_large(&wide, 0.251));
    }

    #[test]
    fn the_report_says_what_the_whole_first_order_took() {
        let mut summary = CouplingSummary::default();
        assert_eq!(cost(&summary), None);
        (summary.evaluations.forces, summary.evaluations.hvps) = (8103, 13288);
        summary.whole_from = Some(ORBIT);
        let text = cost(&summary).expect("a note");
        assert!(text.ends_with("8103 forces, 13288 Hessian-vector products"));
        summary.whole_from = Some(CROSSOVER);
        assert!(cost(&summary).expect("a note").contains("share them"));
        (summary.evaluations.forces, summary.evaluations.hessians) = (0, Some(0));
        assert!(cost(&summary)
            .expect("a note")
            .contains("took 13288 Hessian-vector products. "));
    }

    #[test]
    fn only_a_plain_rate_with_a_bar_is_looked_at() {
        assert!(is_open(&plain(None)));
        let mut other = plain(None);
        other.recommended.as_mut().expect("a rate").formula = Formula::Uniform;
        assert!(!is_open(&other));
        let mut open = plain(None);
        open.recommended.as_mut().expect("a rate").bar = None;
        assert!(!is_open(&open));
    }

    #[test]
    fn a_row_is_left_alone_only_where_the_channels_of_the_bend_have_a_rate() {
        let mut row = plain(None);
        row.resonance = Some(ResonanceSummary {
            refusal: Some("no channels".to_string()),
            ..ResonanceSummary::default()
        });
        assert!(is_open(&row));
        row.resonance = Some(ResonanceSummary {
            ln_kappa: Some(4.0),
            ..ResonanceSummary::default()
        });
        assert!(!is_open(&row));
    }
}
