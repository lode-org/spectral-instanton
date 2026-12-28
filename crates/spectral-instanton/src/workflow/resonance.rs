//! Whether a resonance carries the rate of a row, which no orbit shows.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{self, counted, UniformCalls};
use super::{
    effective_temperature, integrates_bend, RateRecord, SurfaceSnapshot, WorkflowConfig,
    WorkflowReport,
};
use crate::bend_channels::{bend_path, channel_rates, ChannelRate, WINDOW};
use crate::{ColdSystem, Pes, KB_DEFAULT};

/// Part of the rate in [`WINDOW`] above which the row is approximate.
const CARRIED: f64 = 0.1;

/// The rate over the coupled channels of the bend, which holds the resonances and
/// leaves out the curvature of the path.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ResonanceSummary {
    /// Whether one resonance carries more than a tenth of the rate. The bar of
    /// `recommended` then has `bar` in it.
    pub approximate: bool,
    /// Largest part of the rate in a window of 2 cm⁻¹.
    pub share: Option<f64>,
    /// Middle of that window above the lowest open channel.
    pub energy_cm1: Option<f64>,
    /// `ln κ` over the channels. It measures and is not recommended.
    pub ln_kappa: Option<f64>,
    /// Bend channels of each angular momentum.
    pub channels: Option<usize>,
    /// Change of `ln_kappa` by the last channel.
    pub channel_step: Option<f64>,
    /// What a resonance adds to the bar. `None` where none carries the rate and on
    /// a refused row.
    pub bar: Option<f64>,
    /// The path is the same for all rows, and the first one counts it.
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
}

/// Check the rows below the crossover temperature of a molecule whose bend is
/// integrated.
pub(super) fn check<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    if !system.molecule || config.internal_rotation.is_some() || !integrates_bend(config) {
        return;
    }
    if report.results.is_empty() || monitor(pes).failure.is_some() {
        return;
    }
    let started = Instant::now();
    let beta =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let coldest = report.results.iter().map(beta).fold(0.0, f64::max);
    let (path, evaluations) = counted(pes, monitor, |pes| bend_path(pes, system, coldest));
    let mut summaries: Vec<(usize, ResonanceSummary)> = Vec::new();
    match path {
        Ok(None) => return,
        Ok(Some(path)) => {
            let below: Vec<usize> = (0..report.results.len())
                .filter(|&i| beta(&report.results[i]) > path.crossover())
                .collect();
            let betas: Vec<f64> = below.iter().map(|&i| beta(&report.results[i])).collect();
            match channel_rates(&path, &betas) {
                Ok(rates) => summaries.extend(below.into_iter().zip(rates.iter().map(of_rate))),
                Err(error) => summaries.extend(below.into_iter().map(|i| (i, refused(&error)))),
            }
        }
        Err(error) => summaries.extend((0..report.results.len()).map(|i| (i, refused(&error)))),
    }
    if let Some((_, first)) = summaries.first_mut() {
        first.evaluations = evaluations;
    }
    let seconds = started.elapsed().as_secs_f64();
    let mut first = true;
    for (i, summary) in summaries {
        let row = &mut report.results[i];
        if std::mem::take(&mut first) {
            row.wall_seconds += seconds;
        }
        row.resonance = Some(summary);
    }
}

fn refused(error: &crate::SiError) -> ResonanceSummary {
    ResonanceSummary {
        refusal: Some(error.to_string()),
        ..Default::default()
    }
}

fn of_rate(rate: &ChannelRate) -> ResonanceSummary {
    ResonanceSummary {
        approximate: rate.share > CARRIED,
        share: Some(rate.share),
        energy_cm1: Some(rate.energy),
        ln_kappa: Some(rate.ln_kappa),
        channels: Some(rate.channels),
        channel_step: Some(rate.step),
        ..Default::default()
    }
}

/// Put the resonances into the bars of the recommended rates. A rate that is still
/// moved after this has the wrong bar.
pub(super) fn charge(report: &mut WorkflowReport) {
    report.results.iter_mut().for_each(mark);
}

/// The channels have the resonance and the rate over the orbit does not, so their
/// distance holds all of it.
fn mark(row: &mut RateRecord) {
    let Some(best) = crossover::best(row) else {
        return;
    };
    let Some(summary) = row.resonance.as_mut().filter(|check| check.approximate) else {
        return;
    };
    let (Some(channels), Some(step)) = (summary.ln_kappa, summary.channel_step) else {
        return;
    };
    let bar = (best.ln_kappa - channels).abs() + step;
    summary.bar = Some(bar);
    let whole = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut());
    let end = match whole {
        Some(whole) => {
            *whole += bar;
            "The bar holds the change of ln kappa by it".to_string()
        }
        None => format!("This rate has no bar, and the resonance moves ln kappa by about {bar:.1}"),
    };
    row.warn(&format!(
        "this rate is approximate, because one resonance carries more than a tenth of it: \
         {WINDOW:.0} cm^-1 hold that much of the rate over the channels of the bend. No orbit \
         shows a resonance. {end}",
    ));
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::super::{Formula, Recommendation};
    use super::*;

    fn recommended(ln_kappa: f64) -> RateRecord {
        let mut row = row(ln_kappa, ln_kappa);
        row.recommended = Some(Recommendation {
            formula: Formula::Plain,
            ln_kappa,
            bar: Some(0.4),
            reason: String::new(),
            zero_point_push: 0.0,
        });
        row
    }

    fn rate(share: f64) -> ResonanceSummary {
        of_rate(&ChannelRate {
            ln_kappa: 14.5,
            step: 0.1,
            share,
            energy: 350.0,
            channels: 5,
        })
    }

    #[test]
    fn a_resonance_widens_the_bar_and_leaves_the_rate() {
        let mut row = recommended(10.0);
        row.resonance = Some(rate(0.9));
        mark(&mut row);
        let best = row.recommended.as_ref().expect("a rate");
        assert_eq!(best.ln_kappa, 10.0);
        assert!((best.bar.expect("a bar") - 5.0).abs() < 1e-12);
        assert!(row.warning.expect("a warning").contains("approximate"));
        assert!(row.resonance.expect("a check").approximate);
    }

    #[test]
    fn a_rate_without_a_resonance_stays_as_it_was() {
        let mut row = recommended(10.0);
        row.resonance = Some(rate(0.02));
        mark(&mut row);
        assert_eq!(row.recommended.expect("a rate").bar, Some(0.4));
        assert_eq!(row.warning, None);
        let check = row.resonance.expect("a check");
        assert_eq!((check.approximate, check.bar), (false, None));
    }

    #[test]
    fn a_rate_without_a_bar_gets_none_from_a_resonance() {
        let mut row = recommended(10.0);
        row.recommended.as_mut().expect("a rate").bar = None;
        row.resonance = Some(rate(0.9));
        mark(&mut row);
        assert_eq!(row.recommended.expect("a rate").bar, None);
        assert!(row.warning.expect("a warning").contains("has no bar"));
    }
}
