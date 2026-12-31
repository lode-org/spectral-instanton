//! Whether a resonance carries the rate of a row, which no orbit shows, and how
//! much of the rate comes from cutting the corners of a curved path.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{self, counted, UniformCalls};
use super::rate_constant::apart::{level_apart, ApartCalls, FreeLevel};
use super::reactant_level::{choice, Level};
use super::{
    effective_temperature, integrates_bend, row_is_refused, Geometry, RateRecord, SurfaceSnapshot,
    WorkflowConfig, WorkflowReport,
};
use crate::bend_channels::{
    bend_path, channel_rates, path_ends, ChannelRate, PathEnd, PathEnds, Saddle, WINDOW,
};
use crate::golden_workflow::valence::pieces;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// Part of the rate in [`WINDOW`] above which the row is approximate.
const CARRIED: f64 = 0.1;
/// How much farther apart two reactants are on their own side than on the other. Below
/// that the sides cannot be told apart.
const SIDES_DIFFER: f64 = 1.2;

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
    /// `ln_kappa` less that of the same channels as separate semiclassical barriers. A
    /// rate that is cut at the level of an end of the path has it in the bar.
    pub wave: Option<f64>,
    /// The lowest level on both sides of the barrier. The higher one is the lowest
    /// energy at which anything can react.
    pub ends: Option<[PathEnd; 2]>,
    /// Which of the two `ends` is on the side of the reactants, 0 or 1. `None` where
    /// the input does not name two reactants or both ends have them equally far apart.
    pub reactant_end: Option<usize>,
    /// What a resonance adds to the bar. `None` where none carries the rate and on
    /// a refused row.
    pub bar: Option<f64>,
    /// What the curvature of the path adds to the bar. `None` where `ln_kappa` is not
    /// known, where `bar` holds it, and on a refused row.
    pub curvature: Option<f64>,
    /// The path is the same for all rows, and the first one with a rate counts it.
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
}

/// The lowest level on both sides of the barrier. That of a complex is replaced by the
/// one of the separate molecules where these count.
#[derive(Clone, Debug)]
pub(super) struct Sides {
    pub ends: [Level; 2],
    pub reactant_end: Option<usize>,
}

/// What the path over the barrier says of both sides.
#[derive(Clone, Debug, Default)]
pub(super) struct Walk {
    pub sides: Option<Sides>,
    /// Whether the potential of a bend was followed along it too.
    pub over_bend: bool,
    /// Whether an end is a well that the path leaves for no level below the saddle, in a
    /// system that is not a free molecule.
    pub in_well: bool,
    /// Why there are no sides.
    pub refusal: Option<String>,
}

/// Follow the path over the barrier to both sides, once for all rows, and check the rows
/// below the crossover temperature of a molecule whose bend is integrated. A uniform rate
/// needs the levels at both sides above it too, and must not depend on whether the input
/// has a colder row.
pub(super) fn check<P: Pes + Send>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    geometry: &Geometry,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) -> Walk {
    let over_bend =
        system.molecule && config.internal_rotation.is_none() && integrates_bend(config);
    // Both sides of that barrier lie at zero.
    let is_known = config.pes.kind() == "eckart";
    let asks = |row: &RateRecord| crossover::best(row).is_some() || over_bend && !is_above(row);
    if is_known || !report.results.iter().any(asks) || monitor(pes).failure.is_some() {
        return Walk::default();
    }
    let started = Instant::now();
    let beta =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let mut walk = Walk::default();
    let mut summaries: Vec<(usize, ResonanceSummary)> = Vec::new();
    let mut refusal = None;
    let mut path = None;
    let (ends, mut evaluations) = counted(pes, monitor, |pes| {
        let saddle = Saddle::of(pes, system)?;
        if over_bend {
            match bend_path(pes, system, &saddle) {
                Ok(found) => path = found,
                Err(error) => refusal = Some(error.to_string()),
            }
        }
        match &path {
            Some(path) => Ok(path.both_ends()),
            None => path_ends(pes, system, &saddle),
        }
    });
    match ends {
        Ok(found) => {
            // The numbers of the atoms are those of the file.
            let is_whole = found.shapes[0].len() == geometry.coordinates_bohr.len();
            let reactant_end = is_whole
                .then(|| reactant_end(config, &found.shapes))
                .flatten();
            let coldest = (report.results.iter())
                .map(|row| effective_temperature(config, row.temperature_k))
                .fold(f64::INFINITY, f64::min);
            let accuracy = report.target * KB_DEFAULT * coldest;
            let mut ends = found.ends;
            let levels = [0, 1].map(|side| {
                let parts = if system.molecule && is_whole {
                    pieces(&geometry.symbols, &found.shapes[side])
                } else {
                    vec![Vec::new()]
                };
                let (level, calls) = level_of_end(
                    config,
                    pes,
                    geometry,
                    &found,
                    system.e_ts,
                    (side, &parts),
                    reactant_end,
                    accuracy,
                    monitor,
                );
                add(&mut evaluations, calls);
                let taken = level.choice.as_ref().map(|choice| choice.taken);
                if [choice::REACTANTS, choice::PRODUCTS]
                    .map(Some)
                    .contains(&taken)
                {
                    if let Some(path) = &mut path {
                        path.open_from(level.energy - system.e_ts);
                    }
                }
                if taken != Some(choice::COMPLEX) {
                    ends[side] = ends[side].of_parts(parts.len());
                }
                level
            });
            if let Some(path) = &path {
                let below: Vec<usize> = (0..report.results.len())
                    .filter(|&i| beta(&report.results[i]) > path.crossover())
                    .collect();
                let betas: Vec<f64> = below.iter().map(|&i| beta(&report.results[i])).collect();
                if !below.is_empty() {
                    summaries = match channel_rates(path, &betas) {
                        Ok(rates) => below.into_iter().zip(rates.iter().map(of_rate)).collect(),
                        Err(error) => {
                            let reason = error.to_string();
                            below.into_iter().map(|i| (i, refused(&reason))).collect()
                        }
                    };
                }
            } else {
                let below = (0..report.results.len()).filter(|&i| !is_above(&report.results[i]));
                summaries.extend(below.map(|i| {
                    let summary = ResonanceSummary {
                        refusal: refusal.clone(),
                        ..Default::default()
                    };
                    (i, summary)
                }));
            }
            for (_, summary) in &mut summaries {
                summary.ends = Some(ends);
                summary.reactant_end = reactant_end;
            }
            walk.sides = Some(Sides {
                ends: levels,
                reactant_end,
            });
            walk.over_bend = path.is_some();
            walk.in_well = !system.molecule && found.ends.iter().any(|end| end.well);
        }
        Err(error) => {
            let reason = refusal.unwrap_or_else(|| error.to_string());
            let below = (0..report.results.len()).filter(|&i| !is_above(&report.results[i]));
            summaries.extend(below.map(|i| {
                let summary = if over_bend {
                    refused(&reason)
                } else {
                    ResonanceSummary::default()
                };
                (i, summary)
            }));
            walk.refusal = Some(reason);
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let left = attach(&mut report.results, summaries, evaluations, seconds);
    if let (Some(calls), Some(crossover)) = (left, &mut report.crossover) {
        crossover.count(calls);
        crossover.wall_seconds += seconds;
    }
    walk
}

fn add(calls: &mut UniformCalls, more: UniformCalls) {
    calls.forces += more.forces;
    calls.hvps += more.hvps;
    calls.hessians = calls.hessians.zip(more.hessians).map(|(a, b)| a + b);
}

/// The level at an end of the path. Where that is a complex of two molecules, they are
/// taken apart, unless it is known to be on the side of known reactants or nobody can say
/// on which side it is.
#[allow(clippy::too_many_arguments)]
fn level_of_end<P: Pes + Send>(
    config: &WorkflowConfig,
    pes: &mut P,
    geometry: &Geometry,
    path: &PathEnds,
    e_ts: f64,
    (side, parts): (usize, &[Vec<usize>]),
    reactant_end: Option<usize>,
    accuracy: f64,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) -> (Level, UniformCalls) {
    let shape = &path.shapes[side];
    let end = path.ends[side];
    let reactants_known = config.rate_constant.is_some() || config.reactant_level_hartree.is_some();
    let is_asked = match reactant_end {
        Some(of_reactants) => side != of_reactants,
        None => !reactants_known,
    };
    let mut calls = UniformCalls {
        forces: 0,
        hvps: 0,
        hessians: Some(0),
    };
    if end.separate || parts.len() < 2 || !is_asked {
        let mut level = Level::of_end(&end.of_parts(parts.len()));
        if parts.len() < 2 && level.bar.is_none() {
            level.doubt = Some(choice::of_ridge(reactants_known));
        }
        return (level, calls);
    }
    let free = if let [one, other] = parts {
        let mut complex = geometry.clone();
        complex.coordinates_bohr.clone_from(shape);
        if config.pes.kind() == "cbe" {
            // This surface never sees the box of a `.con` file.
            complex.cell_angstrom = [0.0; 9];
        }
        let separation = (config.rate_constant.as_ref()).and_then(|own| own.separation_angstrom);
        free_level(pes, monitor, &mut calls, |pes| {
            level_apart(&complex, [one, other], separation, accuracy, pes)
        })
    } else {
        Err(SiError::runtime(format!(
            "the end of the path has {} molecules, and only two are taken apart",
            parts.len()
        )))
    };
    let top = choice::Top {
        energy: e_ts + path.zero_point,
        rotations: path.rotations,
    };
    (choice::of_complex(&end, free, top, reactants_known), calls)
}

/// Run `solve` until all of its products have one step.
fn free_level<P: Pes>(
    pes: &mut P,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
    calls: &mut UniformCalls,
    mut solve: impl FnMut(&mut P) -> (Result<FreeLevel, SiError>, ApartCalls),
) -> Result<FreeLevel, SiError> {
    loop {
        let before = monitor(pes);
        let (found, own) = solve(pes);
        let after = monitor(pes);
        let forces = (before.force_calls.zip(after.force_calls)).map(|(from, to)| to - from);
        add(
            calls,
            UniformCalls {
                forces: forces.unwrap_or(own.forces),
                hvps: own.hvps,
                hessians: (before.hessians.zip(after.hessians)).map(|(from, to)| to - from),
            },
        );
        if let Some(reason) = after.failure {
            return Err(SiError::runtime(reason));
        }
        if before.changed_step == after.changed_step {
            return found;
        }
    }
}

/// The end where the two reactants are farther apart. A reaction makes a bond between
/// them, so their closest atoms are near each other on the side of the products.
pub(super) fn reactant_end(config: &WorkflowConfig, shapes: &[Vec<f64>; 2]) -> Option<usize> {
    let [one, other] = config.rate_constant.as_ref()?.reactants.as_slice() else {
        return None;
    };
    let gaps = shapes.each_ref().map(|x| {
        let place = |atom: &usize| x.chunks_exact(3).nth(*atom);
        let from = |a: &[f64]| {
            let others = other.atoms.iter().filter_map(place);
            others
                .map(|b| a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
                .fold(f64::INFINITY, f64::min)
        };
        (one.atoms.iter().filter_map(place).map(from))
            .fold(f64::INFINITY, f64::min)
            .sqrt()
    });
    let far = usize::from(gaps[1] > gaps[0]);
    (gaps[far] > SIDES_DIFFER * gaps[1 - far]).then_some(far)
}

/// Whether the row is known to lie above the crossover, where nothing is checked.
fn is_above(row: &RateRecord) -> bool {
    (row.uniform.as_ref()).is_some_and(|uniform| uniform.temperature_ratio >= 1.0)
}

/// The calls of the path go to the first row that has a rate, because a refused row
/// has no sum of its calls. Without such a row they are returned.
fn attach(
    rows: &mut [RateRecord],
    summaries: Vec<(usize, ResonanceSummary)>,
    evaluations: UniformCalls,
    seconds: f64,
) -> Option<UniformCalls> {
    let has_rate = |row: &RateRecord| !row_is_refused(row.status, row.refusal.is_some());
    let mut left = Some(evaluations);
    for (i, summary) in summaries {
        let row = &mut rows[i];
        row.resonance = Some(summary);
        if !has_rate(row) {
            continue;
        }
        if let (Some(calls), Some(check)) = (left.take(), &mut row.resonance) {
            check.evaluations = calls;
            row.wall_seconds += seconds;
        }
    }
    left
}

fn refused(reason: &str) -> ResonanceSummary {
    ResonanceSummary {
        refusal: Some(reason.to_string()),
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
        wave: Some(rate.wave),
        ..Default::default()
    }
}

/// Put the resonances and the curvature of the path into the bars of the recommended
/// rates. A rate that is still moved after this has the wrong bar.
pub(super) fn charge(report: &mut WorkflowReport) {
    for row in &mut report.results {
        widen(row);
        mark(row);
    }
}

/// Part of the bar from which on a row has a warning about its curved path.
const STRONG: f64 = 0.25;
/// Largest gain of a model with an exact rate.
const TESTED: f64 = 12.0;

/// What a rate that is larger by `gain` in `ln κ` than that of the channels along the
/// path may miss. The channels do not know that the path is curved, so `gain` is what
/// cutting its corners brings. Steepest descent finds too little of it. On models with
/// an exact rate that is up to 0.02 of the square, and from a gain of 6 on about a tenth
/// of the gain at most.
fn missed(gain: f64) -> f64 {
    let gain = gain.max(0.0);
    (0.02 * gain * gain).min(0.12 * gain)
}

/// The bar of a row that a resonance carries holds the whole distance already. The first
/// order of the vibrations contains what the curvature does, so of the two only the
/// larger one is in the bar.
fn widen(row: &mut RateRecord) {
    let Some(best) = crossover::best(row) else {
        return;
    };
    let Some(summary) = row.resonance.as_mut().filter(|check| !check.approximate) else {
        return;
    };
    let Some(channels) = summary.ln_kappa else {
        return;
    };
    let gain = best.ln_kappa - channels;
    let part = missed(gain);
    summary.curvature = Some(part);
    if let Some(own) = &mut row.anharmonic {
        own.bar.next_order = own.bar.next_order.map(|bar| bar + part);
    }
    let held = (row.reactant_level.as_ref()).and_then(|level| level.bar.first_order);
    // The channels have the bend with its own potential and the rate has it harmonic.
    // What that changes in `gain` is in the bar as the estimate of the bend.
    let bend = row.bend_left_out.unwrap_or(0.0);
    let twice = (part - missed(gain + bend)).max(0.0);
    let whole = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut());
    let end = match whole {
        Some(whole) => {
            *whole += (part - twice - held.unwrap_or(0.0)).max(0.0);
            format!("The bar holds {part:.2} for it")
        }
        None => format!("This rate has no bar, and may miss about {part:.1} in ln kappa"),
    };
    let end = if gain > TESTED {
        format!("{end}, which is not tested: no model with an exact rate has more than {TESTED}")
    } else {
        end
    };
    if part > STRONG {
        row.warn(&format!(
            "the path over the barrier is strongly curved, and this rate can be too low. Cutting \
             the corners raises ln kappa by {gain:.1}, and on models with an exact rate the orbit \
             did not find all of that. {end}"
        ));
    }
}

/// The channels have the resonance and the rate over the orbit does not, so their
/// distance holds all of it. It also holds what the wave does at the level of the
/// higher side and what the bend does to a rate that has it harmonic. Where these are
/// in the bar already, they are left out here.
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
    let level = row.reactant_level.as_ref();
    let held = level.filter(|level| level.from_path);
    let held = held.and_then(|level| level.bar.threshold).unwrap_or(0.0);
    let bend = row.bend_left_out.map_or(0.0, f64::abs);
    let bar = (best.ln_kappa - channels).abs() + step;
    summary.bar = Some(bar);
    let whole = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut());
    let end = match whole {
        Some(whole) => {
            *whole += (bar - held - bend).max(0.0);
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
    use super::super::anharmonic::AnharmonicSummary;
    use super::super::crossover::tests::row;
    use super::super::reactant_level::LevelSummary;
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
            numerical: 0.0,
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
            wave: 0.2,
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
    fn the_wave_at_the_higher_side_counts_once() {
        let bar = |from_path: bool| {
            let mut row = recommended(10.0);
            row.resonance = Some(rate(0.9));
            let mut level = super::super::LevelSummary {
                from_path,
                ..Default::default()
            };
            level.bar.threshold = Some(0.6);
            row.reactant_level = Some(level);
            mark(&mut row);
            assert_eq!(row.resonance.and_then(|check| check.bar), Some(4.6));
            row.recommended.and_then(|best| best.bar).expect("a bar")
        };
        assert!((bar(true) - 4.4).abs() < 1e-12);
        assert!((bar(false) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn a_strongly_curved_path_widens_the_bar_and_leaves_the_rate() {
        let after = |ln_kappa: f64, share: f64| {
            let mut row = recommended(ln_kappa);
            row.resonance = Some(rate(share));
            widen(&mut row);
            row
        };
        let row = after(18.5, 0.02);
        let best = row.recommended.as_ref().expect("a rate");
        assert_eq!(best.ln_kappa, 18.5);
        assert!((best.bar.expect("a bar") - 0.72).abs() < 1e-12);
        assert!(row.warning.expect("a warning").contains("too low"));
        let part = |row: RateRecord| row.resonance.and_then(|check| check.curvature);
        assert!((part(after(24.5, 0.02)).expect("a part") - 1.2).abs() < 1e-12);
        let untested = |ln_kappa| {
            let warning = after(ln_kappa, 0.02).warning.expect("a warning");
            warning.contains("is not tested")
        };
        assert!(!untested(24.5) && untested(28.5));
        // A little curved, not at all, and with the whole distance in the bar.
        let little = after(16.5, 0.02);
        assert_eq!(little.warning, None);
        assert!((part(little).expect("a part") - 0.08).abs() < 1e-12);
        assert_eq!(part(after(13.0, 0.02)), Some(0.0));
        assert_eq!(part(after(18.5, 0.9)), None);
    }

    #[test]
    fn the_first_order_and_the_curvature_are_in_the_bar_once() {
        let mut row = recommended(18.5);
        row.resonance = Some(rate(0.02));
        let mut first = AnharmonicSummary::default();
        first.bar.next_order = Some(0.5);
        row.anharmonic = Some(first);
        let mut level = LevelSummary::default();
        level.bar.first_order = Some(0.1);
        row.reactant_level = Some(level);
        widen(&mut row);
        let bar = row.recommended.and_then(|best| best.bar).expect("a bar");
        assert!((bar - 0.4 - 0.22).abs() < 1e-12, "{bar}");
        let next = row.anharmonic.and_then(|own| own.bar.next_order);
        assert!((next.expect("a size") - 0.82).abs() < 1e-12);
    }

    #[test]
    fn the_estimate_of_the_bend_is_in_the_bar_once() {
        // The bar has the estimate from the row before, 0.4 in all.
        let widened = |share: f64, shift: Option<f64>| {
            let mut row = recommended(18.5);
            row.resonance = Some(rate(share));
            row.bend_left_out = shift;
            widen(&mut row);
            mark(&mut row);
            row.recommended.and_then(|best| best.bar).expect("a bar")
        };
        // The rate over the channels is 14.5.
        let curved = |gain: f64| 0.4 + 0.02 * gain * gain;
        for (shift, gain) in [(None, 4.0), (Some(-0.5), 3.5), (Some(0.5), 4.0)] {
            let bar = widened(0.02, shift);
            assert!((bar - curved(gain)).abs() < 1.0e-12, "{shift:?} {bar}");
        }
        for shift in [-0.5, 0.5] {
            let less = widened(0.9, None) - widened(0.9, Some(shift));
            assert!((less - 0.5).abs() < 1.0e-12, "{less}");
        }
        // The bar still reaches at least as far as without the bend.
        assert!(widened(0.9, Some(-9.0)) >= 0.4);
    }

    #[test]
    fn a_strongly_curved_path_without_a_bar_has_the_warning() {
        let mut row = recommended(18.5);
        row.recommended.as_mut().expect("a rate").bar = None;
        row.resonance = Some(rate(0.02));
        widen(&mut row);
        assert_eq!(row.recommended.expect("a rate").bar, None);
        assert!(row.warning.expect("a warning").contains("has no bar"));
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

    /// A refused row has no sum of its calls.
    #[test]
    fn the_calls_of_the_path_go_to_the_first_row_with_a_rate() {
        let calls = UniformCalls {
            forces: 100,
            hvps: 1800,
            hessians: None,
        };
        let mut lost = recommended(10.0);
        lost.status = "refused";
        let mut rows = vec![lost, recommended(10.0), recommended(10.0)];
        let summaries = (0..3).map(|i| (i, rate(0.02))).collect();
        assert!(attach(&mut rows, summaries, calls, 1.0).is_none());
        let of = |row: &RateRecord| row.resonance.as_ref().map(|check| check.evaluations.forces);
        let forces: Vec<_> = rows.iter().map(of).collect();
        assert_eq!(forces, [Some(0), Some(100), Some(0)]);
        assert!(attach(&mut rows, Vec::new(), calls, 1.0).is_some());
    }
}
