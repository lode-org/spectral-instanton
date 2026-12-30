//! The recommended rate with what the plain one misses along a path that is nearly
//! straight, see [`crate::along_path`].

use std::time::Instant;

use serde::Serialize;

use super::crossover::{self, counted, Formula, UniformCalls};
use super::{
    effective_temperature, RateRecord, SurfaceSnapshot, WorkflowConfig, WorkflowReport, UNCERTAIN,
};
use crate::along_path::{missed, Missed};
use crate::bend_channels::level_path;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// Largest distance between the first order over the orbit and the one along the path
/// with which the path counts as nearly straight. On 21 straight models with an exact rate
/// and 40 curved valleys it was at most 0.10 where the correction was right, and 0.16 to
/// 0.62 where a soft bend made it wrong.
const NEARLY_STRAIGHT: f64 = 0.10;
/// Largest numerical error of a first order.
const KNOWN: f64 = 0.10;
/// Largest change of either by leaving out every second point of the path.
const SETTLED: f64 = 0.05;
/// Largest size of the change with which a row is `ok`.
const SMALL: f64 = 0.25;
/// How many times closer the points of the path lie, one try after the other.
const FINER: [f64; 3] = [1.0, 2.0, 4.0];

/// The rate in the one coordinate of the path, on the potential with the zero-point energy
/// across it, against the plain rate there.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AlongPathSummary {
    /// What the plain rate misses in `ln κ`.
    pub change: Option<f64>,
    /// Change of it when every second point of the path is left out.
    pub change_bar: Option<f64>,
    /// Its first order in `ħ`.
    pub first_order: Option<f64>,
    /// Numerical error of `first_order`: what is left open in the limit of a small `ħ`, or
    /// its change when every second point of the path is left out, where that is larger.
    pub first_order_bar: Option<f64>,
    /// What the bend of the path does to first order: `path_coupling.first_order` less
    /// `first_order`.
    pub bend_of_path: Option<f64>,
    /// Whether `recommended` holds `change`.
    pub in_rate: bool,
    #[serde(skip)]
    first_order_step: f64,
    /// Points on the path.
    pub points: Option<usize>,
    /// The surface calls for the path, on the first row that uses it.
    pub evaluations: UniformCalls,
    /// Why `change` is not known.
    pub refusal: Option<String>,
}

impl AlongPathSummary {
    fn new(found: Missed, coarse: Missed, points: usize) -> Self {
        let first_order_step = (found.first_order - coarse.first_order).abs();
        Self {
            change: Some(found.change),
            change_bar: Some((found.change - coarse.change).abs()),
            first_order: Some(found.first_order),
            first_order_bar: Some(found.first_order_bar.max(first_order_step)),
            first_order_step,
            points: Some(points),
            ..Self::default()
        }
    }

    /// Whether the path has enough points.
    fn is_fine(&self) -> bool {
        self.change_bar
            .is_some_and(|bar| bar.max(self.first_order_step) <= SETTLED)
    }

    fn is_settled(&self) -> bool {
        self.is_fine() && self.first_order_bar.is_some_and(|bar| bar <= KNOWN)
    }
}

/// Follow the path once for all rows whose bar holds their `path_coupling`.
pub(super) fn measure<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let mut open: Vec<usize> = (0..report.results.len())
        .filter(|&i| report.results[i].path_coupling.is_some())
        .collect();
    let Some(&first) = open.first() else {
        return;
    };
    let started = Instant::now();
    let mut calls = UniformCalls::default();
    for finer in FINER {
        let (path, more) = counted(pes, monitor, |pes| level_path(pes, system, finer));
        calls.forces += more.forces;
        calls.hvps += more.hvps;
        calls.hessians = match (calls.hessians, more.hessians) {
            (None, None) => None,
            (before, more) => Some(before.unwrap_or(0) + more.unwrap_or(0)),
        };
        let coarse = path.as_ref().ok().map(|path| path.every_second());
        open.retain(|&i| {
            let row = &mut report.results[i];
            let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
            let found = match (&path, &coarse) {
                (Ok(path), Some(coarse)) => missed(path, beta).and_then(|found| {
                    let points = path.places().len();
                    Ok(AlongPathSummary::new(found, missed(coarse, beta)?, points))
                }),
                (Err(error), _) => Err(error.clone()),
                (Ok(_), None) => Err(SiError::runtime("the path has no points")),
            };
            match found {
                Ok(found) => {
                    let fine = found.is_fine();
                    row.along_path = Some(found);
                    !fine
                }
                Err(error) => {
                    // What the coarser path gave stays, with its error.
                    row.along_path.get_or_insert_with(|| AlongPathSummary {
                        refusal: Some(error.to_string()),
                        ..AlongPathSummary::default()
                    });
                    false
                }
            }
        });
        if open.is_empty() {
            break;
        }
    }
    let row = &mut report.results[first];
    row.wall_seconds += started.elapsed().as_secs_f64();
    if let Some(summary) = &mut row.along_path {
        summary.evaluations = calls;
    }
}

/// Put the change into the recommended rates that it belongs to, and call the others
/// uncertain where it is large or unknown.
pub(super) fn correct(report: &mut WorkflowReport) {
    for row in &mut report.results {
        correct_row(row);
        check(row);
    }
}

fn correct_row(row: &mut RateRecord) {
    if crossover::best(row).is_none() {
        return;
    }
    let (Some(along), Some(coupling)) = (&mut row.along_path, &mut row.path_coupling) else {
        return;
    };
    let bend = coupling.first_order.zip(along.first_order);
    along.bend_of_path = bend.map(|(whole, own)| whole - own);
    let settled = along.is_settled() && coupling.numerical.is_some_and(|bar| bar <= KNOWN);
    let next = (row.uniform.as_ref()).and_then(|uniform| uniform.bar.next_order);
    let (Some(change), Some(bend), Some(next), Some(best)) =
        (along.change, along.bend_of_path, next, &mut row.recommended)
    else {
        return;
    };
    let Some(bar) = best.bar.filter(|_| best.formula == Formula::Plain) else {
        return;
    };
    if !settled || !(bend.abs() <= NEARLY_STRAIGHT) {
        return;
    }
    let numerical: f64 = [along.change_bar, along.first_order_bar, coupling.numerical]
        .into_iter()
        .flatten()
        .sum();
    // `next_order` has the first correction along the path twice, once for itself and once
    // for what comes after it. The rate holds the first now.
    best.bar = Some(bar - 0.5 * next + bend.abs() + numerical);
    best.ln_kappa += change;
    best.formula = Formula::AlongPath;
    best.reason = format!(
        "the path is nearly straight, and along it the motion on the potential with the \
         zero-point energy across the path changes the plain rate by {change:+.2}. That one was \
         the choice because {}",
        best.reason
    );
    along.in_rate = true;
    coupling.bar = Some(0.0);
}

fn check(row: &mut RateRecord) {
    let Some(along) = &row.along_path else {
        return;
    };
    let about = "how much the zero-point energy across the path changes the rate along it";
    let reason = match (along.change, &along.refusal) {
        (_, Some(refusal)) => format!("{about} is not known: {refusal}"),
        (Some(change), _) if !along.is_settled() => format!(
            "{about} is only known roughly: {change:+.2}, with a numerical error of {:.2}",
            along.change_bar.unwrap_or(0.0) + along.first_order_bar.unwrap_or(0.0)
        ),
        (Some(change), _) if change.abs() > SMALL => {
            let held = if along.in_rate {
                "This rate contains it, but nothing measures what the vibrations across the path \
                 do beyond that"
            } else {
                "This rate does not contain it, because the path is not nearly straight or the \
                 rate is not the plain one"
            };
            format!(
                "the zero-point energy across the path changes the rate along it by {change:+.2} \
                 in ln kappa, and only up to {SMALL} is a row called ok. {held}"
            )
        }
        _ => return,
    };
    if row.status == "ok" {
        row.status = UNCERTAIN;
    }
    row.warn(&reason);
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::super::crossover::Recommendation;
    use super::super::CouplingSummary;
    use super::*;

    /// A row with the plain rate 5 and the bar 0.30, of which 0.20 is the next order.
    fn plain(change: f64, first_order: f64, whole: Option<f64>) -> RateRecord {
        let mut row = row(5.0, 5.0);
        row.status = "ok";
        row.warning = None;
        row.recommended = Some(Recommendation {
            formula: Formula::Plain,
            ln_kappa: 5.0,
            bar: Some(0.30),
            reason: "it is lower".into(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        let mut uniform = row.uniform.take().unwrap_or_default();
        uniform.bar.next_order = Some(0.20);
        row.uniform = Some(uniform);
        row.path_coupling = Some(CouplingSummary {
            first_order: whole,
            numerical: whole.map(|_| 0.01),
            ..CouplingSummary::default()
        });
        row.along_path = Some(AlongPathSummary {
            change: Some(change),
            change_bar: Some(0.02),
            first_order: Some(first_order),
            first_order_bar: Some(0.03),
            ..AlongPathSummary::default()
        });
        row
    }

    fn corrected(mut row: RateRecord) -> RateRecord {
        correct_row(&mut row);
        check(&mut row);
        row
    }

    fn rate(row: &RateRecord) -> (Formula, f64, f64) {
        let best = row.recommended.as_ref().expect("a rate");
        (best.formula, best.ln_kappa, best.bar.expect("a bar"))
    }

    #[test]
    fn a_nearly_straight_path_gets_the_whole_change_and_no_first_order() {
        let row = corrected(plain(-0.2, 0.10, Some(0.15)));
        let (formula, ln_kappa, bar) = rate(&row);
        assert_eq!(formula, Formula::AlongPath);
        assert!((ln_kappa - 4.8).abs() < 1e-12);
        // Half of the next order goes, the bend of the path and three errors come.
        assert!((bar - (0.30 - 0.10 + 0.05 + 0.06)).abs() < 1e-12, "{bar}");
        let along = row.along_path.as_ref().expect("the path");
        assert!(along.in_rate);
        assert!((along.bend_of_path.expect("a bend") - 0.05).abs() < 1e-12);
        assert_eq!((row.status, row.warning), ("ok", None));
    }

    #[test]
    fn a_bent_path_keeps_the_plain_rate() {
        let row = corrected(plain(-0.2, 0.10, Some(0.21)));
        assert_eq!(rate(&row), (Formula::Plain, 5.0, 0.30));
        assert!(!row.along_path.as_ref().expect("the path").in_rate);
        assert_eq!(row.status, "ok");
    }

    #[test]
    fn a_change_that_is_not_settled_is_not_used() {
        let unsettled: [fn(&mut RateRecord); 5] = [
            |row| row.along_path.as_mut().expect("a path").change_bar = Some(0.06),
            |row| row.along_path.as_mut().expect("a path").first_order_bar = Some(0.11),
            |row| row.along_path.as_mut().expect("a path").first_order_step = 0.06,
            |row| row.path_coupling.as_mut().expect("a coupling").numerical = Some(0.11),
            |row| row.path_coupling.as_mut().expect("a coupling").first_order = None,
        ];
        for (i, unsettle) in unsettled.into_iter().enumerate() {
            let mut row = plain(-0.2, 0.10, Some(0.15));
            unsettle(&mut row);
            let row = corrected(row);
            assert_eq!(rate(&row), (Formula::Plain, 5.0, 0.30), "{i}");
            let rough = i < 3;
            assert_eq!(row.status == UNCERTAIN, rough, "{i}");
            let said = |text: &str| text.contains("only known roughly");
            assert_eq!(row.warning.as_deref().is_some_and(said), rough, "{i}");
        }
    }

    #[test]
    fn only_the_plain_rate_is_corrected() {
        let mut row = plain(-0.2, 0.10, Some(0.15));
        row.recommended.as_mut().expect("a rate").formula = Formula::Uniform;
        assert_eq!(rate(&corrected(row)), (Formula::Uniform, 5.0, 0.30));
    }

    #[test]
    fn a_large_change_makes_a_row_uncertain_with_and_without_it() {
        for (whole, held) in [
            (0.15, "This rate contains it"),
            (0.90, "does not contain it"),
        ] {
            let row = corrected(plain(-0.26, 0.10, Some(whole)));
            assert_eq!(row.status, UNCERTAIN);
            let warning = row.warning.expect("a warning");
            assert!(warning.contains(held), "{warning}");
            assert!(warning.contains("-0.26"), "{warning}");
        }
    }

    #[test]
    fn an_unknown_change_is_named() {
        let mut row = plain(-0.2, 0.10, Some(0.15));
        row.along_path = Some(AlongPathSummary {
            refusal: Some("the path has no barrier".into()),
            ..AlongPathSummary::default()
        });
        let row = corrected(row);
        assert_eq!(rate(&row), (Formula::Plain, 5.0, 0.30));
        assert_eq!(row.status, UNCERTAIN);
        let warning = row.warning.expect("a warning");
        assert!(warning.contains("is not known: the path has no barrier"));
    }
}
