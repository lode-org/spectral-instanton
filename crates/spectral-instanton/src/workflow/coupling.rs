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

use std::f64::consts::PI;
use std::time::Instant;

use serde::Serialize;

use super::anharmonic::Rigid;
use super::crossover::{self, counted, Formula, UniformCalls};
use super::{
    effective_temperature, row_is_refused, RateRecord, SurfaceSnapshot, WorkflowConfig,
    WorkflowReport, UNCERTAIN,
};
use crate::anharmonic::{noise_bar, PathSum};
use crate::step_error::Orbit;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// Largest size of the first order with which a rate is `ok`. On models with an exact
/// rate, what is left after a larger one can be as large as the first order itself.
const LARGEST: f64 = 0.25;
/// Part of the bar that the coupling may add before the whole first order is looked at.
const ADDED: f64 = 1.0 / 3.0;
/// Places along the path at which [`is_apart`] looks, and how closely they agree.
const PLACES: usize = 7;
const SAME: f64 = 1.0e-6;
/// Its multiples have no period.
const GOLDEN: f64 = 0.618_033_988_749_894_8;
const ORBIT: &str = "orbit";
const CROSSOVER: &str = "crossover";

/// The first order of the coupling between the motion along the path and across it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CouplingSummary {
    /// Change of `ln κ` by it, with the first correction along the path in it. It is
    /// not in any rate.
    pub first_order: Option<f64>,
    /// Numerical error of `first_order`.
    pub numerical: Option<f64>,
    /// Change of `ln κ` by the whole first order of the path, with what the vibrations
    /// across it do by themselves. Only where `first_order` is large. Next to the
    /// crossover it is what the rate through it has more to first order. The reactants
    /// have a part of it too, which is not taken off.
    pub whole: Option<f64>,
    /// Numerical error of `whole`.
    pub whole_numerical: Option<f64>,
    /// `"orbit"`, or `"crossover"` next to the crossover.
    pub whole_from: Option<&'static str>,
    /// What it adds to the bar of `recommended`. `None` on a refused row.
    pub bar: Option<f64>,
    pub evaluations: UniformCalls,
    /// Why it is not known. The bar then leaves it out, and the row is not `ok`.
    pub refusal: Option<String>,
}

impl CouplingSummary {
    /// The smaller of the two first orders, with its numerical error.
    fn smaller(&self) -> Option<(f64, f64)> {
        let along = (self.first_order?, self.numerical.unwrap_or(0.0));
        Some(self.smaller_whole().unwrap_or(along))
    }

    /// The whole first order where it is the smaller one.
    fn smaller_whole(&self) -> Option<(f64, f64)> {
        let along = (self.first_order?, self.numerical.unwrap_or(0.0));
        let whole = self.whole.zip(self.whole_numerical);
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

/// Whether the row recommends the plain rate, which has nothing in its bar for the
/// coupling. The bar of the uniform rate has held on every model with an exact rate.
/// Only a corner near the turning point takes a plain rate from the row without that.
/// A rate over the channels of the bend already puts the curvature of the path into
/// the bar.
pub(super) fn is_open(row: &RateRecord) -> bool {
    let checked = (row.resonance.as_ref()).is_some_and(|check| check.ln_kappa.is_some());
    !checked
        && !row_is_refused(row.status, row.refusal.is_some())
        && (row.recommended.as_ref()).is_some_and(|best| {
            let plain = match best.formula {
                Formula::Plain => true,
                Formula::Uniform => plain_without_corner(row),
                _ => false,
            };
            plain && best.bar.is_some()
        })
}

fn plain_without_corner(row: &RateRecord) -> bool {
    (row.uniform.as_ref()).is_some_and(|uniform| uniform.plain_without_corner)
}

/// Whether the path is straight and the surface across it is the same all along, so
/// that the two motions do nothing to each other. The sum over the orbit does not
/// settle beside a corner, where this is still known. It takes [`PLACES`] products.
fn is_apart<P: Pes>(pes: &mut P, system: &ColdSystem<'_>, orbit: &Orbit) -> bool {
    let place = |at: usize| orbit.at_mapped(PI * at as f64 / (PLACES - 1) as f64);
    let (first, last) = (place(0), place(PLACES - 1));
    let less = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
    let weighted = |a: &[f64], b: &[f64]| -> f64 {
        let masses = system.masses.iter();
        masses
            .zip(a.iter().zip(b))
            .map(|(m, (a, b))| m * a * b)
            .sum()
    };
    let line = less(&last, &first);
    let square = weighted(&line, &line);
    let beside = |x: &[f64]| -> Vec<f64> {
        let part = weighted(x, &line) / square;
        x.iter()
            .zip(&line)
            .map(|(x, line)| x - part * line)
            .collect()
    };
    // Any direction across the path that no symmetry of the surface picks.
    let across: Vec<f64> = (1..=line.len())
        .map(|at| (at as f64 * GOLDEN).fract() - 0.5)
        .collect();
    let across = beside(&across);
    let mut known: Option<Vec<f64>> = None;
    (0..PLACES).all(|at| {
        let x = place(at);
        let off = beside(&less(&x, &first));
        if weighted(&off, &off) > (SAME * SAME) * square {
            return false;
        }
        let Ok(pull) = pes.product(&x, &across) else {
            return false;
        };
        let size = pull.iter().fold(0.0_f64, |most, pull| most.max(pull.abs()));
        let largest = line.iter().fold(0.0_f64, |most, line| most.max(line.abs()));
        let along: f64 = pull.iter().zip(&line).map(|(pull, line)| pull * line).sum();
        let known = known.get_or_insert_with(|| pull.clone());
        along.abs() <= SAME * size * largest
            && pull
                .iter()
                .zip(known)
                .all(|(pull, known)| (pull - *known).abs() <= SAME * size)
    })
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
        let Some(orbit) = orbit.as_ref().filter(|_| is_open(row)) else {
            continue;
        };
        let started = Instant::now();
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        let cornered = plain_without_corner(row);
        let (sums, evaluations) = counted(pes, monitor, |pes| {
            if cornered && is_apart(pes, system, orbit) {
                return Ok(None);
            }
            let rigid = match &mut rigid {
                Some(rigid) => rigid,
                none => none.insert(Rigid::of(pes, system)?),
            };
            // Nothing lies across a path of one coordinate.
            let Some(along) = rigid.coupling(pes, system, beta, orbit, false)? else {
                return Ok(None);
            };
            let along = (along.gamma, along.beads_bar);
            if !is_large(row, size(along)) {
                return Ok(Some((along, None)));
            }
            // Without the whole the part along the path counts.
            let sum = rigid
                .coupling(pes, system, beta, orbit, true)
                .ok()
                .flatten();
            let mut whole = sum.map(|sum| ((sum.gamma, numerical(&sum)), ORBIT));
            let large = whole.is_none_or(|(whole, _)| size(whole) > LARGEST);
            if let Some(plain) = row.ln_kappa.filter(|_| large && size(along) > LARGEST) {
                let options = || super::cold_options(config);
                whole = rigid
                    .beyond_plain(pes, system, beta, plain, &options, &mut crossing)
                    .map(|whole| (whole, CROSSOVER))
                    .or(whole);
            }
            Ok(Some((along, whole)))
        });
        row.path_coupling = match sums {
            Ok(None) => None,
            Ok(Some((along, whole))) => Some(CouplingSummary {
                first_order: Some(along.0),
                numerical: Some(along.1),
                whole: whole.map(|(whole, _)| whole.0),
                whole_numerical: whole.map(|(whole, _)| whole.1),
                whole_from: whole.map(|(_, from)| from),
                evaluations,
                ..CouplingSummary::default()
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
    CouplingSummary {
        refusal: Some(error.to_string()),
        evaluations,
        ..CouplingSummary::default()
    }
}

/// Widen the bars. A rate that is still moved after this has the wrong bar.
pub(super) fn charge(report: &mut WorkflowReport) {
    for row in &mut report.results {
        widen(row);
        mark(row);
    }
}

fn widen(row: &mut RateRecord) {
    if crossover::best(row).is_none() {
        return;
    }
    let Some(summary) = &row.path_coupling else {
        return;
    };
    let Some(smaller) = summary.smaller() else {
        return;
    };
    // The whole has the bend with its own potential, and the estimate of that is in the
    // bar already.
    let bend = (summary.smaller_whole()).and(row.bend_left_out);
    let part = (new_part(row, size(smaller)) - bend.map_or(0.0, f64::abs)).max(0.0);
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
    let what = "what the motion along the path and the one across it do to each other";
    let text = match summary.smaller() {
        Some(change) if size(change) <= LARGEST => return,
        Some((change, _)) => format!(
            "this rate is uncertain: it leaves out {what}. To first order that changes ln kappa by \
             {change:+.2}, and above {LARGEST} the first order is no measure of the rest"
        ),
        None => {
            let why = summary
                .refusal
                .as_deref()
                .unwrap_or("it was not calculated");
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
    use super::super::ResonanceSummary;
    use super::*;
    use crate::anharmonic::tests::{orbit_of, BentTube};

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
            let sum = rigid.coupling(&mut tube, &system, beta, &orbit, false);
            let sum = sum.expect("a sum").expect("modes across the path");
            let miss = exact - rate;
            println!("{kelvin} {miss} {}", sum.gamma);
            assert!(miss > 0.03);
            assert!((0.8 * miss..1.1 * miss).contains(&sum.gamma));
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
        let status = |mut row: RateRecord| {
            mark(&mut row);
            row.status
        };
        assert_eq!((status(with(-0.1)), status(with(0.9))), ("ok", UNCERTAIN));
    }

    #[test]
    fn a_rate_with_a_large_or_unknown_first_order_is_not_ok() {
        let marked = |mut row: RateRecord| {
            mark(&mut row);
            (row.status, row.warning)
        };
        assert_eq!(marked(plain(Some(0.249))), ("ok", None));
        let (status, warning) = marked(plain(Some(-3.87)));
        assert_eq!(status, UNCERTAIN);
        assert!(warning.expect("a warning").contains("by -3.87"));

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
