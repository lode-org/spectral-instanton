//! Whether a resonance carries the rate of a row, which no orbit shows, and how
//! much of the rate comes from cutting the corners of a curved path.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{self, counted, UniformCalls};
use super::{
    effective_temperature, integrates_bend, row_is_refused, surface_takes_bend, Formula,
    RateRecord, RateRoute, SurfaceSnapshot, WorkflowCommand, WorkflowConfig, WorkflowReport,
    UNCERTAIN,
};
use crate::bend_parts::{bend_parts, Bends};
use crate::bend_channels::{
    bend_pair, bend_path, channel_rates, ChannelRate, NoPath, PathEnd, StatesLeftOut, WINDOW,
};
use crate::cold::system_motion;
use crate::spectral::ExternalMotion;
use crate::split_pair::is_split_pair;
use crate::step_error::Orbit;
use crate::uniform_rate::{crossover_beta_of, known_saddle};
use crate::{ColdSystem, Pes, KB_DEFAULT};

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
    /// How much higher `ln κ` is with the integral over the amplitude of the bend than
    /// with its exact states, along the orbit on the path. The bar of a rate with that
    /// integral is at least this wide. `None` where the states are not known.
    pub bend_states: Option<f64>,
    /// What the change of all other modes along the bend adds to `bend_states`. It is
    /// negative where they become softer. `None` where it is not known.
    pub bend_coupling: Option<f64>,
    /// The path is the same for all rows, and the first one with a rate counts it.
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
}

impl ResonanceSummary {
    fn leaves_out(&mut self, part: Option<StatesLeftOut>) {
        self.bend_states = part.map(|part| part.own);
        self.bend_coupling = part.and_then(|part| part.beside);
    }
}

/// Why the effect of the states of two equal bends at the saddle is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnknownBend {
    /// The run does not follow the path from a bent saddle.
    NotFollowed,
    /// The integral over the bend is not defined for a linear molecule.
    Linear,
    /// The two bends would be equal if all isotopes of hydrogen had one mass.
    SplitByMasses,
}

/// What the states of two bends that nothing follows can change in `ln κ`, from the orbit
/// of the row alone. See [`crate::bend_parts`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct BendPartsSummary {
    /// Size of what the quartic part of the bends changes. `None` where it was refused.
    pub anharmonic: Option<f64>,
    /// Size of what the change of all other modes along the bends does.
    pub other_modes: Option<f64>,
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
}

/// [`is_split_pair`] at the saddle with the mass-weighted `hessian`.
fn is_split(system: &ColdSystem<'_>, hessian: &[f64]) -> bool {
    let d = system.masses.len();
    let cartesian: Vec<f64> = (hessian.iter().enumerate())
        .map(|(i, value)| value * (system.masses[i / d] * system.masses[i % d]).sqrt())
        .collect();
    system_motion(system)
        .and_then(|motion| is_split_pair(&cartesian, system.x_ts, system.masses, motion))
        .unwrap_or(false)
}

fn is_linear(system: &ColdSystem<'_>) -> bool {
    matches!(
        system_motion(system),
        Ok(ExternalMotion::Molecule { linear: true })
    )
}

fn follows_path(config: &WorkflowConfig) -> bool {
    config.internal_rotation.is_none() && integrates_bend(config)
}

/// Mark the rows below the crossover temperature of a molecule with two equal bends at
/// the saddle, where [`check`] does not follow the path or the molecule is linear, and of one
/// whose bends only the isotopes of hydrogen set apart. `orbits` are those of the rows, from
/// which these get the parts of the bends for their bars.
pub(super) fn look_for_bend<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    saddle: &mut Option<Vec<f64>>,
    orbits: &[Option<Orbit>],
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let has_rate = |row: &RateRecord| !row_is_refused(row.status, row.refusal.is_some());
    // The command "orbit" recommends no rate.
    let asks = report.command == WorkflowCommand::Rate && report.results.iter().any(has_rate);
    let linear = is_linear(system);
    let known = !linear && follows_path(config);
    if !system.molecule || !asks {
        return;
    }
    let started = Instant::now();
    let (modes, calls) = counted(pes, monitor, |pes| known_saddle(pes, system, saddle));
    if let Some(row) = report.results.iter_mut().find(|row| has_rate(row)) {
        row.evaluations.forces += calls.forces;
        row.evaluations.hvps += calls.hvps;
        if let Some(hessians) = calls.hessians.filter(|count| *count > 0) {
            *row.evaluations.hessians.get_or_insert(0) += hessians;
        }
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
    let Ok(modes) = modes else {
        return;
    };
    let Ok(crossover) = crossover_beta_of(&modes) else {
        return;
    };
    let mut order: Vec<usize> = (0..modes.values.len()).collect();
    order.sort_by(|&a, &b| modes.values[a].total_cmp(&modes.values[b]));
    let values: Vec<f64> = order.iter().map(|&k| modes.values[k]).collect();
    let mode = |k: usize| &modes.vectors[order[k]][..];
    let pair = bend_pair(system, two_reactants(config), &values, mode);
    let (reason, first) = if let Some(pair) = pair {
        if known {
            return;
        }
        let reason = if linear {
            UnknownBend::Linear
        } else {
            UnknownBend::NotFollowed
        };
        (reason, pair)
    } else if saddle
        .as_ref()
        .is_some_and(|hessian| is_split(system, hessian))
    {
        let softest = values.iter().take_while(|value| **value <= 0.0).count();
        (UnknownBend::SplitByMasses, softest)
    } else {
        return;
    };
    let bends = Bends {
        modes: [order[first], order[first + 1]],
        equal: reason != UnknownBend::SplitByMasses,
    };
    for (row, orbit) in (report.results.iter_mut().zip(orbits)).filter(|(row, _)| has_rate(row)) {
        let kelvin = effective_temperature(config, row.temperature_k);
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        row.unknown_bend = (beta > crossover).then_some(reason);
        // The rate of a rotation has other modes across the path.
        let asked = row.unknown_bend.is_some() && config.internal_rotation.is_none();
        let Some(orbit) = orbit.as_ref().filter(|_| asked) else {
            continue;
        };
        let started = Instant::now();
        let (parts, evaluations) = counted(pes, monitor, |pes| {
            bend_parts(pes, system, beta, orbit, &modes, &bends)
        });
        row.bend_parts = Some(match parts {
            Ok(parts) => BendPartsSummary {
                anharmonic: Some(parts.quartic),
                other_modes: Some(parts.beside),
                evaluations,
                refusal: None,
            },
            Err(error) => BendPartsSummary {
                evaluations,
                refusal: Some(error.to_string()),
                ..BendPartsSummary::default()
            },
        });
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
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
    if !system.molecule || !follows_path(config) {
        return;
    }
    if report.results.is_empty() || monitor(pes).failure.is_some() {
        return;
    }
    let started = Instant::now();
    let beta =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let coldest = report.results.iter().map(beta).fold(0.0, f64::max);
    let mut saddle = None;
    let (path, evaluations) = counted(pes, monitor, |pes| {
        bend_path(pes, system, two_reactants(config), coldest).map_err(|lost: NoPath| {
            saddle = lost.saddle;
            lost.error
        })
    });
    // Both parts are errors of the integral over the bend, which a linear molecule lacks.
    let linear = is_linear(system);
    let mut summaries: Vec<(usize, ResonanceSummary)> = Vec::new();
    match path {
        Ok(None) => {}
        Ok(Some(path)) => {
            let below: Vec<usize> = (0..report.results.len())
                .filter(|&i| beta(&report.results[i]) > path.crossover())
                .collect();
            let betas: Vec<f64> = below.iter().map(|&i| beta(&report.results[i])).collect();
            match channel_rates(&path, &betas) {
                Ok(rates) => summaries.extend(below.into_iter().zip(rates.iter().map(of_rate))),
                Err(error) => summaries.extend(below.into_iter().map(|i| (i, refused(&error)))),
            }
            let reactant_end = reactant_end(config, path.shapes());
            for (i, summary) in &mut summaries {
                if !linear {
                    summary.leaves_out(path.states_left_out(beta(&report.results[*i])));
                }
                summary.ends = Some(path.ends());
                summary.reactant_end = reactant_end;
            }
        }
        Err(error) => {
            let below = (0..report.results.len()).filter(|&i| !is_above(&report.results[i]));
            summaries.extend(below.map(|i| (i, refused(&error))));
            for (i, summary) in &mut summaries {
                let beta = beta(&report.results[*i]);
                let known = (saddle.as_ref()).filter(|saddle| !linear && beta > saddle.crossover);
                summary.leaves_out(known.and_then(|saddle| saddle.states_left_out(beta)));
            }
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let left = attach(&mut report.results, summaries, evaluations, seconds);
    if let (Some(calls), Some(crossover)) = (left, &mut report.crossover) {
        crossover.count(calls);
        crossover.wall_seconds += seconds;
    }
}

/// The atoms of the two reactants, where the input names two.
fn two_reactants(config: &WorkflowConfig) -> Option<[&[usize]; 2]> {
    match config.rate_constant.as_ref()?.reactants.as_slice() {
        [one, other] => Some([&one.atoms, &other.atoms]),
        _ => None,
    }
}

/// The end where the two reactants are farther apart. A reaction makes a bond between
/// them, so their closest atoms are near each other on the side of the products.
pub(super) fn reactant_end(config: &WorkflowConfig, shapes: &[Vec<f64>; 2]) -> Option<usize> {
    let [one, other] = two_reactants(config)?;
    let gaps = shapes.each_ref().map(|x| {
        let place = |atom: &usize| x.chunks_exact(3).nth(*atom);
        let from = |a: &[f64]| {
            let others = other.iter().filter_map(place);
            others
                .map(|b| a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
                .fold(f64::INFINITY, f64::min)
        };
        (one.iter().filter_map(place).map(from))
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

/// The integral over the amplitude of a bend misses a part of the energy of its lowest
/// state, so a cold rate with that integral is too high. The other errors of such a rate
/// mostly go the other way, so the bar has the larger one of the two and not their sum.
/// Where the other modes become softer along the bend, the integral misses energy that
/// they lose, and the rate is too low like the other errors make it. That is added.
/// The two are never set against each other, because their errors do not cancel.
///
/// A rate with the harmonic bend has the shift of the integral in its bar, or the estimate
/// of it, and lacks what the integral lacks too. This needs the final bars.
///
/// Where nothing follows the path, [`hold_parts`] takes the place of this.
pub(super) fn hold_bend_states(config: &WorkflowConfig, rows: &mut [RateRecord]) {
    for row in rows {
        if row_is_refused(row.status, row.refusal.is_some()) || is_above(row) {
            continue;
        }
        if let Some(unknown) = row.unknown_bend {
            hold_parts(config, row, unknown);
            continue;
        }
        let shift = beside_states(row);
        let followed = row.resonance.is_some();
        // A refused integral or estimate has its own warning and status.
        let tried = row.bend.is_some() || row.bend_estimate.is_some();
        let open = row.recommended.is_none() || !tried;
        if followed && shift.is_none() && open {
            let way = way_to_the_bend(config);
            leave_uncertain(row, bend_left_open(UnknownBend::NotFollowed, &way));
        }
        if shift.is_none() && !followed {
            continue;
        }
        let shift = shift.unwrap_or(0.0);
        let check = row.resonance.as_ref();
        let known = check.and_then(|check| check.bend_states.zip(check.bend_coupling));
        let Some((own, beside)) = known else {
            if row.status == "ok" {
                row.status = UNCERTAIN;
            }
            row.warn(
                "the integral over the bend misses a part of the energy of its states, and how \
                 much that is could not be calculated, so the bar does not contain it",
            );
            continue;
        };
        let Some(best) = row.recommended.as_mut() else {
            continue;
        };
        let (high, low) = (own + beside.max(0.0), (-beside).max(0.0));
        best.bar = best.bar.map(|bar| (bar + low).max(high + shift));
        if high >= NAMED {
            best.reason.push_str(&format!(
                ". The integral over the bend leaves out a part of the energy of its states. \
                 This rate can be too high by up to {:.2} in ln kappa for that, and the bar \
                 is at least that wide",
                high + shift
            ));
        }
        if low >= NAMED {
            best.reason.push_str(&format!(
                ". The other modes become softer along the bend, and the integral over it leaves \
                 out a part of that too. This rate can be too low by {low:.2} for it, which the \
                 bar contains"
            ));
        }
    }
}

/// Put the parts of two bends that nothing follows into the bar of `row`. On 291 rows of
/// models with an exact rate, 209 bars did not hold it without them and one with them, by
/// 0.14 on a row that is `uncertain`. The rate stays, because the parts have no sign: which
/// way a bend moves the rate does not show in their sizes. The row stays `ok` as long as its
/// bar says something.
///
/// Without the parts the row is `uncertain`, and so is a rate that is not that of harmonic
/// bends.
fn hold_parts(config: &WorkflowConfig, row: &mut RateRecord, unknown: UnknownBend) {
    let way = match unknown {
        UnknownBend::NotFollowed => way_to_the_bend(config),
        UnknownBend::Linear => "; no setting calculates it for a linear molecule".to_string(),
        UnknownBend::SplitByMasses => "; no setting calculates it".to_string(),
    };
    let found = row.bend_parts.as_ref();
    let parts = found.and_then(|parts| parts.anharmonic.zip(parts.other_modes));
    let harmonic = (row.recommended.as_mut()).filter(|best| {
        matches!(
            best.formula,
            Formula::Plain | Formula::Uniform | Formula::FromReactantLevel
        )
    });
    let (Some((own, beside)), Some(best)) = (parts, harmonic) else {
        let mut text = bend_left_open(unknown, &way);
        if let Some(reason) = found.and_then(|parts| parts.refusal.as_ref()) {
            text.push_str(&format!(
                ". The estimate from the orbit was refused: {reason}"
            ));
        }
        leave_uncertain(row, text);
        return;
    };
    best.bar = best.bar.map(|bar| bar + own + beside);
    best.reason.push_str(&format!(
        ". {}, and nothing follows the path to calculate how far their quantum states move the \
         rate{way}. The bar contains an estimate of it from the orbit alone: {own:.2} for the \
         bends themselves and {beside:.2} for the other modes, which change along them",
        capitalized(bends_of(unknown))
    ));
}

fn bends_of(unknown: UnknownBend) -> &'static str {
    match unknown {
        UnknownBend::NotFollowed => "the saddle has two equal bends",
        UnknownBend::Linear => "the saddle is linear and has two equal bends",
        UnknownBend::SplitByMasses => {
            "the saddle has two bends that only the isotopes of hydrogen set apart"
        }
    }
}

fn capitalized(text: &str) -> String {
    text.replacen('t', "T", 1)
}

/// Take `ok` from `row` and put `text` before its warning.
fn leave_uncertain(row: &mut RateRecord, text: String) {
    if row.status == "ok" {
        row.status = UNCERTAIN;
    }
    row.warning = Some(match row.warning.take() {
        Some(other) => format!("{text}. {other}"),
        None => text,
    });
}

/// What the bar of a cold rate with two soft bends at the saddle lacks, and the `way` to it.
fn bend_left_open(unknown: UnknownBend, way: &str) -> String {
    format!(
        "this rate is uncertain: {}, and how far their quantum states move the rate is not known \
         and not in the bar{way}",
        bends_of(unknown)
    )
}

/// The keys that calculate what two equal bends do. The route "uniform" does not do that
/// with `bend_integral = true` alone: a row can have no recommended rate, or no plain orbit
/// to integrate from.
fn way_to_the_bend(config: &WorkflowConfig) -> String {
    let mut keys = Vec::new();
    let follows = integrates_bend(config);
    if !follows {
        keys.push("bend_integral = true");
    }
    if config.route == RateRoute::Uniform {
        keys.push("route = \"chirped\"");
    }
    if config.uniform == Some(false) {
        keys.push("uniform = true");
    }
    let place = match &config.internal_rotation {
        Some(_) => " in place of [internal_rotation]",
        None => "",
    };
    let cost = if follows {
        ""
    } else {
        ", for roughly 1 to 3 million forces at each temperature"
    };
    if !surface_takes_bend(&config.pes) {
        "; no setting calculates it on this surface".to_string()
    } else if keys.is_empty() {
        String::new()
    } else {
        let keys = keys.join(" and ");
        format!("; the command calculates it with {keys}{place}{cost}")
    }
}

/// How far the integral over the bend is from the recommended rate, or can be where it is
/// only estimated. `None` where that is not known.
fn beside_states(row: &RateRecord) -> Option<f64> {
    // The rate is moved already.
    if crossover::straightening_shift(row).is_some() {
        return Some(0.0);
    }
    match row.recommended.as_ref()?.formula {
        Formula::BendIntegrated
        | Formula::BendIntegratedFromReactantLevel
        | Formula::UniformBendIntegrated => Some(0.0),
        Formula::Plain | Formula::Uniform | Formula::FromReactantLevel => match &row.bend {
            Some(_) => crossover::soft_shift(row).map(f64::abs),
            None => (row.bend_estimate.as_ref())
                .and_then(|bend| Some(bend.shift?.abs() + bend.bar.unwrap_or(0.0))),
        },
        Formula::RotationIntegrated | Formula::UniformRotationIntegrated => None,
    }
}

/// Least part of the states of the bend that the reason of a row has.
const NAMED: f64 = 0.01;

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
    use super::super::{BendEstimate, Recommendation};
    use super::*;

    fn config(settings: &str, kind: &str) -> WorkflowConfig {
        let surface = match kind {
            "rgpot" => "engine = \"e.so\"\nconfig = \"c\"",
            "gpridge" => {
                "capi = \"g.so\"\nsaddle_hessian = \"h.bin\"\n[pes.oracle]\nkind = \"cbe\"\n\
                 library = \"libcbe.so\""
            }
            _ => "library = \"libcbe.so\"",
        };
        toml::from_str(&format!(
            "temperatures = [150.0]\n{settings}\n[system]\nname = \"bend\"\nmolecule = true\n\
             [pes]\nkind = \"{kind}\"\n{surface}\n"
        ))
        .expect("config")
    }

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

    #[test]
    fn the_bar_is_at_least_what_the_states_of_the_bend_change() {
        let held = |formula, part: Option<f64>, bar: Option<f64>| {
            let mut row = recommended(10.0);
            row.bend = None;
            let best = row.recommended.as_mut().expect("a rate");
            (best.formula, best.bar) = (formula, bar);
            row.resonance = Some(ResonanceSummary {
                bend_states: part,
                bend_coupling: part.map(|_| 0.0),
                ..rate(0.02)
            });
            hold_bend_states(&config("", "cbe"), std::slice::from_mut(&mut row));
            assert_eq!(row.recommended.as_ref().expect("a rate").ln_kappa, 10.0);
            row
        };
        let bar = |row: &RateRecord| row.recommended.as_ref().and_then(|best| best.bar);
        for formula in [
            Formula::BendIntegrated,
            Formula::BendIntegratedFromReactantLevel,
            Formula::UniformBendIntegrated,
        ] {
            let wide = held(formula, Some(0.6), Some(0.4));
            assert_eq!((bar(&wide), wide.status), (Some(0.6), "ok"));
            assert!(wide.recommended.expect("a rate").reason.contains("0.60"));
            assert_eq!(bar(&held(formula, Some(0.3), Some(0.4))), Some(0.4));
            assert_eq!(bar(&held(formula, Some(0.3), None)), None);
            let unknown = held(formula, None, Some(0.4));
            assert_eq!((bar(&unknown), unknown.status), (Some(0.4), UNCERTAIN));
            assert!(unknown.warning.is_some());
        }
        for formula in [Formula::Plain, Formula::Uniform, Formula::FromReactantLevel] {
            // Nothing shows how far the integral over the bend moves this rate.
            let wide = held(formula, Some(0.6), Some(0.4));
            assert_eq!((bar(&wide), wide.status), (Some(0.6), UNCERTAIN));
            assert!(wide.warning.expect("a warning").contains("two equal bends"));
        }
        // Without a pair at the saddle there is no summary.
        let mut alone = recommended(10.0);
        alone.bend = None;
        hold_bend_states(&config("", "cbe"), std::slice::from_mut(&mut alone));
        assert_eq!(
            (bar(&alone), alone.status, alone.warning),
            (Some(0.4), "ok", None)
        );
    }

    /// The states of the bend, what the other modes add, and the bar.
    fn beside_a_bond(formula: Formula, own: f64, beside: Option<f64>, shift: f64) -> RateRecord {
        let mut row = recommended(10.0);
        row.bend = None;
        let best = row.recommended.as_mut().expect("a rate");
        (best.formula, best.bar) = (formula, Some(0.4));
        row.bend_estimate = Some(BendEstimate {
            shift: Some(shift),
            bar: Some(0.05),
            ..Default::default()
        });
        row.resonance = Some(ResonanceSummary {
            bend_states: Some(own),
            bend_coupling: beside,
            ..rate(0.02)
        });
        hold_bend_states(&config("", "cbe"), std::slice::from_mut(&mut row));
        row
    }

    #[test]
    fn the_bar_has_what_the_other_modes_do_along_the_bend() {
        let bar = |own, beside, formula, shift| {
            let row = beside_a_bond(formula, own, Some(beside), shift);
            assert_eq!(row.status, "ok");
            row.recommended.and_then(|best| best.bar).expect("a bar")
        };
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} for {b}");
        let integral = Formula::BendIntegratedFromReactantLevel;
        near(bar(0.1, 0.9, integral, -0.4), 1.0);
        near(bar(0.1, 0.2, integral, -0.4), 0.4);
        // A mode that softens is never set against the states.
        near(bar(0.6, -0.3, integral, -0.4), 0.7);
        near(bar(0.9, -0.3, integral, -0.4), 0.9);
        for harmonic in [Formula::Plain, Formula::Uniform, Formula::FromReactantLevel] {
            near(bar(0.1, 0.9, harmonic, -0.1), 1.15);
            near(bar(0.6, -0.3, harmonic, 0.1), 0.75);
            near(bar(0.1, -0.3, harmonic, 0.1), 0.7);
        }
    }

    #[test]
    fn a_soft_pair_without_its_states_is_not_left_with_its_bar() {
        for formula in [Formula::Plain, Formula::BendIntegrated] {
            let row = beside_a_bond(formula, 0.1, None, 0.1);
            assert_eq!(row.status, UNCERTAIN);
            assert!(row.warning.expect("a warning").contains("its states"));
        }
        let mut row = recommended(10.0);
        row.bend = None;
        row.recommended.as_mut().expect("a rate").formula = Formula::Plain;
        row.bend_estimate = Some(BendEstimate {
            shift: Some(0.1),
            ..Default::default()
        });
        hold_bend_states(&config("", "cbe"), std::slice::from_mut(&mut row));
        assert_eq!(row.status, UNCERTAIN);
    }

    #[test]
    fn a_bend_whose_path_is_not_followed_leaves_no_rate_ok() {
        let marked = |config: &WorkflowConfig, change: &dyn Fn(&mut RateRecord)| {
            let mut row = recommended(10.0);
            row.bend = None;
            row.unknown_bend = Some(UnknownBend::NotFollowed);
            change(&mut row);
            hold_bend_states(config, std::slice::from_mut(&mut row));
            row
        };
        let text = |config: &WorkflowConfig| marked(config, &|_| ()).warning.expect("a warning");
        let rgpot = config("", "rgpot");
        let row = marked(&rgpot, &|_| ());
        assert_eq!(row.status, UNCERTAIN);
        let bar = row.recommended.as_ref().and_then(|best| best.bar);
        assert_eq!(bar, Some(0.4));
        let warning = text(&rgpot);
        assert!(
            warning.contains("with bend_integral = true, for roughly"),
            "{warning}"
        );
        // The route "uniform" recommends no rate without `uniform = true`.
        let uniform = config("route = \"uniform\"", "rgpot");
        let alone = marked(&uniform, &|row| row.recommended = None);
        assert_eq!(alone.status, UNCERTAIN);
        let warning = alone.warning.expect("a warning");
        assert!(
            warning.contains("bend_integral = true and route = \"chirped\", for"),
            "{warning}"
        );
        let noisy = marked(&rgpot, &|row| row.status = "noise-limited");
        assert_eq!(noisy.status, "noise-limited");
        assert!(noisy.warning.is_some());
        let lost = marked(&rgpot, &|row| row.status = "refused");
        assert_eq!((lost.status, lost.warning), ("refused", None));
        let learned = text(&config("", "gpridge"));
        assert!(!learned.contains("bend_integral"), "{learned}");
        let turn =
            "bend_integral = false\n[internal_rotation]\naxis = [0, 1]\nrotor = [2]\nframe = [3]";
        let turned = marked(&config(turn, "rgpot"), &|row| {
            row.recommended.as_mut().expect("a rate").formula = Formula::RotationIntegrated;
        });
        assert_eq!(turned.status, UNCERTAIN);
        let warning = turned.warning.expect("a warning");
        assert!(
            warning.contains("in place of [internal_rotation]"),
            "{warning}"
        );
    }

    #[test]
    fn the_parts_of_a_bend_that_nothing_follows_widen_the_bar() {
        let found = BendPartsSummary {
            anharmonic: Some(0.3),
            other_modes: Some(0.2),
            ..Default::default()
        };
        let charged = |unknown, formula, parts: &BendPartsSummary| {
            let mut row = recommended(10.0);
            row.bend = None;
            row.unknown_bend = Some(unknown);
            row.bend_parts = Some(parts.clone());
            row.recommended.as_mut().expect("a rate").formula = formula;
            hold_bend_states(&config("", "rgpot"), std::slice::from_mut(&mut row));
            row
        };
        let bar = |row: &RateRecord| row.recommended.as_ref().and_then(|best| best.bar);
        for (unknown, way) in [
            (UnknownBend::Linear, "no setting calculates it"),
            (UnknownBend::SplitByMasses, "no setting calculates it"),
            (UnknownBend::NotFollowed, "with bend_integral = true"),
        ] {
            for formula in [Formula::Plain, Formula::Uniform, Formula::FromReactantLevel] {
                let row = charged(unknown, formula, &found);
                assert_eq!(row.status, "ok");
                assert!((bar(&row).expect("a bar") - 0.9).abs() < 1e-12);
                let reason = row.recommended.expect("a rate").reason;
                assert!(reason.contains("0.30 for the bends"), "{reason}");
                assert!(reason.contains(way), "{reason}");
                assert_eq!(row.warning, None);
            }
        }
        let refused = BendPartsSummary {
            refusal: Some("the bends are lost".to_string()),
            ..Default::default()
        };
        for (formula, parts) in [
            (Formula::Plain, &refused),
            (Formula::BendIntegrated, &found),
        ] {
            let row = charged(UnknownBend::Linear, formula, parts);
            assert_eq!((row.status, bar(&row)), (UNCERTAIN, Some(0.4)));
            let warning = row.warning.expect("a warning");
            assert!(warning.contains("not in the bar"), "{warning}");
            assert_eq!(
                warning.contains("the bends are lost"),
                parts.refusal.is_some()
            );
        }
    }

    #[test]
    fn a_bend_that_no_setting_integrates_leaves_no_rate_ok() {
        for unknown in [UnknownBend::Linear, UnknownBend::SplitByMasses] {
            for (followed, status) in [(false, "ok"), (true, "ok"), (false, "noise-limited")] {
                let mut row = recommended(10.0);
                row.bend = None;
                row.status = status;
                row.unknown_bend = Some(unknown);
                row.resonance = followed.then(|| rate(0.02));
                hold_bend_states(&config("", "cbe"), std::slice::from_mut(&mut row));
                let left = if status == "ok" { UNCERTAIN } else { status };
                assert_eq!(row.status, left);
                assert_eq!(row.recommended.and_then(|best| best.bar), Some(0.4));
                let warning = row.warning.expect("a warning");
                assert!(warning.contains("not in the bar"), "{warning}");
                assert!(!warning.contains("bend_integral"), "{warning}");
            }
        }
    }

    /// The path is followed, and the row still has no rate with a bar for the bend.
    #[test]
    fn a_followed_path_beside_no_recommended_rate_leaves_no_rate_ok() {
        for settings in [
            "route = \"uniform\"\nbend_integral = true",
            "uniform = false",
        ] {
            let mut row = recommended(10.0);
            row.recommended = None;
            row.resonance = Some(rate(0.02));
            hold_bend_states(&config(settings, "cbe"), std::slice::from_mut(&mut row));
            assert_eq!(row.status, UNCERTAIN);
            let warning = row.warning.expect("a warning");
            let key = if settings.contains("route") {
                "with route = \"chirped\""
            } else {
                "with uniform = true"
            };
            assert!(
                warning.contains(key) && !warning.contains("forces"),
                "{warning}"
            );
        }
    }

    #[test]
    fn above_the_crossover_the_states_of_the_bend_are_not_asked_for() {
        let mut row = row(1.0, 1.0);
        row.recommended = recommended(1.0).recommended;
        row.recommended.as_mut().expect("a rate").formula = Formula::UniformBendIntegrated;
        row.uniform = Some(crossover::UniformSummary {
            temperature_ratio: 1.1,
            ..Default::default()
        });
        hold_bend_states(&config("", "cbe"), std::slice::from_mut(&mut row));
        assert_eq!((row.status, row.warning), ("ok", None));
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
