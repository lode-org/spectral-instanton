//! What the motion along the path and across it do to each other.
//!
//! The rate over an orbit takes the vibrations across the path as harmonic, at the
//! curvature that the surface has on the path. Where the path bends or their
//! frequencies change along it, the two motions push each other. To first order in
//! `ħ` this moves `ln κ` by the part of `Γ` with a leg along the path
//! ([`crate::anharmonic::coupling_sum`]). The recommended rate keeps its value, and
//! its bar holds the change.

use std::time::Instant;

use serde::Serialize;

use super::anharmonic::Rigid;
use super::crossover::{self, counted, Formula, UniformCalls};
use super::{
    effective_temperature, row_is_refused, RateRecord, SurfaceSnapshot, WorkflowConfig,
    WorkflowReport,
};
use crate::step_error::Orbit;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// The first order of the coupling between the motion along the path and across it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CouplingSummary {
    /// Change of `ln κ` by it, with the first correction along the path in it. It is
    /// not in any rate.
    pub first_order: Option<f64>,
    /// Numerical error of `first_order`.
    pub numerical: Option<f64>,
    /// What it adds to the bar of `recommended`. `None` on a refused row.
    pub bar: Option<f64>,
    pub evaluations: UniformCalls,
    /// Why it is not known. The bar then leaves it out.
    pub refusal: Option<String>,
}

/// Whether the row recommends the plain rate, which has nothing in its bar for the
/// coupling. The bar of the uniform rate has held on every model with an exact rate.
/// A rate over the channels of the bend already puts the curvature of the path into
/// the bar.
pub(super) fn is_open(row: &RateRecord) -> bool {
    let checked = (row.resonance.as_ref()).is_some_and(|check| check.ln_kappa.is_some());
    !checked
        && !row_is_refused(row.status, row.refusal.is_some())
        && (row.recommended.as_ref())
            .is_some_and(|best| best.formula == Formula::Plain && best.bar.is_some())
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
    for (row, orbit) in report.results.iter_mut().zip(orbits) {
        let Some(orbit) = orbit.as_ref().filter(|_| is_open(row)) else {
            continue;
        };
        let started = Instant::now();
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        let (sum, evaluations) = counted(pes, monitor, |pes| {
            let rigid = match &mut rigid {
                Some(rigid) => rigid,
                none => none.insert(Rigid::of(pes, system)?),
            };
            rigid.coupling(pes, system, beta, orbit)
        });
        row.path_coupling = match sum {
            // Nothing lies across a path of one coordinate.
            Ok(None) => None,
            Ok(Some(sum)) => Some(CouplingSummary {
                first_order: Some(sum.gamma),
                numerical: Some(sum.beads_bar),
                evaluations,
                ..CouplingSummary::default()
            }),
            Err(error) => Some(refused(&error, evaluations)),
        };
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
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
    report.results.iter_mut().for_each(widen);
}

/// The bar holds the first correction along the path twice, once for itself and once
/// for what comes after it. Only what the coupling is larger than it is new.
fn widen(row: &mut RateRecord) {
    if crossover::best(row).is_none() {
        return;
    }
    let Some(summary) = &mut row.path_coupling else {
        return;
    };
    let Some(change) = summary.first_order else {
        return;
    };
    let along = (row.uniform.as_ref()).and_then(|uniform| uniform.bar.next_order);
    let size = change.abs() + summary.numerical.unwrap_or(0.0);
    let part = (size - 0.5 * along.unwrap_or(0.0)).max(0.0);
    summary.bar = Some(part);
    let held = (row.reactant_level.as_ref()).and_then(|level| level.bar.first_order);
    if let Some(whole) = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut()) {
        *whole += (part - held.unwrap_or(0.0)).max(0.0);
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
            let sum = rigid.coupling(&mut tube, &system, beta, &orbit);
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
