//! The energies of every row against the lowest level of the separate
//! reactants, and the rate without the ones below it.

use std::time::Instant;

use serde::Serialize;

use super::anharmonic;
use super::crossover::{self, counted, PathSummary};
use super::rate_constant::HARTREE_TO_WAVENUMBER;
use super::{
    cold_options, Formula, RateFormula, RateRecord, SurfaceSnapshot, WorkflowConfig, WorkflowReport,
};
use crate::bend::{straight_orbit_over_bend, BendSettings};
use crate::cbe::saddle_modes;
use crate::cold::system_motion;
use crate::outer_path::{walk, Scale};
use crate::spectral::PI;
use crate::uniform_rate::{Energies, Outside, Reach, Threshold, UNTOUCHED};
use crate::{cold_ln_kappa_with_options, ColdSystem, OwnOrbit, Pes, SiError};

/// Smallest change of `ln κ` that is worth a sentence.
const VISIBLE: f64 = 0.005;

/// The lowest level of the separate reactants, in hartree on the scale of the
/// surface, and the most that it is known to.
#[derive(Clone, Copy, Debug)]
pub(super) struct Level {
    pub energy: f64,
    pub bar: f64,
}

/// Energies in hartree above `level_hartree`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LevelSummary {
    /// The lowest level of the separate reactants on the scale of the surface.
    pub level_hartree: f64,
    /// What two reactants still have between them where the surface was asked.
    pub level_bar_hartree: f64,
    /// Mean energy of the plain rate, that of its orbit with the vibrations and
    /// rotations. Below zero the rate counts energies that no reactants have.
    pub mean_energy_hartree: Option<f64>,
    pub spread_hartree: Option<f64>,
    /// What `recommended` holds for them on top of the rate it started from.
    pub shift: Option<f64>,
    /// Parts of `recommended.bar`.
    pub bar: LevelBar,
    /// `β/β_c` of the orbits behind `shift`, without the one of the row.
    pub orbits_at: Vec<f64>,
    pub refusal: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LevelBar {
    /// What the potential beside the barrier leaves open. Without a path there,
    /// what a level of a well next to the reactant level can change.
    pub threshold: Option<f64>,
    pub orbits: Option<f64>,
    /// What the bar of the level itself changes.
    pub level: Option<f64>,
    /// Size of the first order of `[anharmonic]`, which this rate leaves out.
    pub first_order: Option<f64>,
}

pub(super) const CSV_COLUMNS: [&str; 10] = [
    "reactant_level_hartree",
    "reactant_level_bar_hartree",
    "reactant_level_mean_energy_hartree",
    "reactant_level_spread_hartree",
    "reactant_level_shift",
    "reactant_level_bar_threshold",
    "reactant_level_bar_orbits",
    "reactant_level_bar_level",
    "reactant_level_bar_first_order",
    "reactant_level_refusal",
];

pub(super) fn cells(row: &RateRecord) -> [String; CSV_COLUMNS.len()] {
    let level = row.reactant_level.as_ref();
    let of = |read: fn(&LevelSummary) -> Option<f64>| super::optional(level.and_then(read));
    [
        of(|level| Some(level.level_hartree)),
        of(|level| Some(level.level_bar_hartree)),
        of(|level| level.mean_energy_hartree),
        of(|level| level.spread_hartree),
        of(|level| level.shift),
        of(|level| level.bar.threshold),
        of(|level| level.bar.orbits),
        of(|level| level.bar.level),
        of(|level| level.bar.first_order),
        level
            .and_then(|level| level.refusal.clone())
            .unwrap_or_default(),
    ]
}

pub(super) fn validate(config: &WorkflowConfig) -> Result<(), SiError> {
    let Some(level) = config.reactant_level_hartree else {
        return Ok(());
    };
    let refusal = if !level.is_finite() {
        "reactant_level_hartree must be a finite energy in hartree"
    } else if config.rate_constant.is_some() {
        "rate_constant finds the level of the reactants: leave reactant_level_hartree out"
    } else if config.pes.kind() == "eckart" {
        "the reactants of the eckart surface lie at zero and it has no wells: leave \
         reactant_level_hartree out"
    } else if !crossover::is_asked(config) {
        "reactant_level_hartree needs uniform = true: without it no rate is recommended"
    } else {
        return Ok(());
    };
    Err(SiError::value(refusal))
}

/// Take the energies below `level` out of the recommended rates.
pub(super) fn cut<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    level: Level,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    if report.crossover.is_none() {
        // The orbit command has no recommended rate, whatever the key says.
        if crossover::is_asked(config) {
            return;
        }
        for row in report
            .results
            .iter_mut()
            .filter(|row| row.ln_kappa.is_some())
        {
            let mut summary = LevelSummary {
                level_hartree: level.energy,
                level_bar_hartree: level.bar,
                ..LevelSummary::default()
            };
            leave(row, &mut summary, None, "it needs uniform = true");
            row.reactant_level = Some(summary);
        }
        return;
    }
    let started = Instant::now();
    let mut saddle: Option<Result<(Threshold, Vec<f64>), String>> = None;
    let mut outside: Option<Option<Outside>> = None;
    let mut solved: Vec<((Reach, f64), Result<OwnOrbit, String>)> = Vec::new();
    for row in &mut report.results {
        if row.recommended.is_none() {
            continue;
        }
        let mut summary = LevelSummary {
            level_hartree: level.energy,
            level_bar_hartree: level.bar,
            ..LevelSummary::default()
        };
        let kelvin = super::effective_temperature(config, row.temperature_k);
        let (own, whole) = orbit_of(row);
        let energies = match (known(level, kelvin), own) {
            (Err(reason), _) => Err(reason),
            (Ok(()), None) => match whole {
                Ok(_) => {
                    summary.refusal = Some("this temperature has no orbit of its own".to_string());
                    row.reactant_level = Some(summary);
                    continue;
                }
                Err(reason) => Err(reason.to_string()),
            },
            (Ok(()), Some(own)) => {
                let (close, calls) = counted(pes, &mut monitor, |pes| {
                    let saddle = saddle.get_or_insert_with(|| {
                        against(pes, system, level.energy, &own, row.temperature_k, config)
                            .map_err(|error| error.to_string())
                    });
                    let (threshold, _) = saddle
                        .as_ref()
                        .map_err(|reason| SiError::runtime(reason.clone()))?;
                    whole.map_or(Ok(false), |reach| threshold.is_close(&own, reach))
                });
                if let Some(crossover) = &mut report.crossover {
                    crossover.count(calls);
                }
                if let (Ok(true), None, Some(Ok((threshold, along)))) = (close, &outside, &saddle) {
                    let mut path = PathSummary::default();
                    let (found, calls) = counted(pes, &mut monitor, |pes| {
                        beside(pes, system, level.energy, threshold, along, &mut path)
                    });
                    path.evaluations = calls;
                    outside = Some(
                        found
                            .map_err(|error| path.refusal = Some(error.to_string()))
                            .ok(),
                    );
                    if let Some(crossover) = &mut report.crossover {
                        crossover.count(calls);
                        crossover.path = Some(path);
                    }
                }
                let beside = outside.as_ref().and_then(Option::as_ref);
                let (energies, calls) = counted(pes, &mut monitor, |pes| {
                    let (threshold, _) = saddle
                        .as_ref()
                        .ok_or_else(|| SiError::runtime("the saddle was not read"))?
                        .as_ref()
                        .map_err(|reason| SiError::runtime(reason.clone()))?;
                    let reach = match whole {
                        Ok(reach) => reach,
                        Err(reason) => {
                            let plain = threshold.of_one_orbit(&own)?;
                            return Ok(Found::Plain(plain, reason));
                        }
                    };
                    let energies = threshold.energies(&own, reach, beside, |ratio| {
                        let known = solved.iter().find(|(at, _)| *at == (reach, ratio));
                        let orbit = match known {
                            Some((_, orbit)) => orbit.clone(),
                            None => {
                                let beta_c = threshold.beta_c;
                                let orbit = orbit_at(config, pes, system, reach, [beta_c, ratio])
                                    .map_err(|error| error.to_string());
                                solved.push(((reach, ratio), orbit.clone()));
                                orbit
                            }
                        };
                        orbit.map_err(SiError::runtime)
                    })?;
                    let moved = energies.if_level_moves(level.bar)?;
                    Ok(Found::Cut(energies, moved, beside.is_some()))
                });
                if let Some(crossover) = &mut report.crossover {
                    crossover.count(calls);
                }
                energies.map_err(|error| error.to_string())
            }
        };
        match energies {
            Ok(Found::Cut(energies, moved, path)) => {
                apply(row, &mut summary, energies, moved, path);
            }
            Ok(Found::Plain(plain, reason)) => leave(row, &mut summary, Some(plain), reason),
            Err(reason) => leave(row, &mut summary, None, &reason),
        }
        row.reactant_level = Some(summary);
    }
    if let Some(crossover) = &mut report.crossover {
        crossover.wall_seconds += started.elapsed().as_secs_f64();
    }
}

enum Found {
    /// With what the bar of the level changes, and whether the potential beside
    /// the barrier is known.
    Cut(Energies, f64, bool),
    /// Mean and spread of the plain rate, and why the recommended one is not cut.
    Plain([f64; 2], &'static str),
}

/// An uncertainty of `kT` in the level is one of a factor e in every rate from
/// the reactants, and the energies near the level mean nothing then.
fn known(level: Level, kelvin: f64) -> Result<(), String> {
    if level.bar < super::KB_DEFAULT * kelvin {
        return Ok(());
    }
    Err(format!(
        "the lowest level of the reactants is only known to {:.0} cm^-1, because the energy of \
         the surface still changes that much when the reactants move farther apart. A surface may \
         not hold as far out as rate_constant.separation_angstrom puts them",
        level.bar * HARTREE_TO_WAVENUMBER
    ))
}

/// The orbit with the energies of the recommended rate, or the plain orbit of the
/// row and why the energies of the recommended rate are not known.
fn orbit_of(row: &RateRecord) -> (Option<OwnOrbit>, Result<Reach, &'static str>) {
    let formula = row.recommended.as_ref().map(|best| best.formula);
    let bent = matches!(
        formula,
        Some(Formula::BendIntegrated | Formula::UniformBendIntegrated)
    );
    let own = row.bend.as_ref().and_then(|bend| bend.own);
    if bent && own.is_some() {
        return (own, Ok(Reach::SoftMode));
    }
    let own = row.uniform.as_ref().and_then(|uniform| uniform.own);
    let gaussian = row.formula == Some(RateFormula::Gaussian);
    // The bar of that rate has the whole of what the bend moves it by.
    let same_shape = (row.straightening.as_ref()).is_some_and(|bend| bend.same_shape);
    let whole = match formula {
        Some(Formula::Plain | Formula::Uniform) if gaussian => Ok(Reach::Gaussian),
        Some(Formula::BendIntegrated) if gaussian && same_shape => Ok(Reach::Gaussian),
        Some(Formula::Plain | Formula::Uniform) => Err("the plain rate was refused"),
        _ => Err(
            "the rate is integrated over a mode across the orbit, and the energies of the \
             harmonic mode are not those of that rate",
        ),
    };
    (own, whole)
}

fn orbit_at<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    reach: Reach,
    [beta_c, ratio]: [f64; 2],
) -> Result<OwnOrbit, SiError> {
    let beta = beta_c * ratio;
    if reach == Reach::SoftMode {
        return straight_orbit_over_bend(pes, system, beta, &BendSettings::default());
    }
    let rate = cold_ln_kappa_with_options(pes, system, beta, cold_options(config))?;
    OwnOrbit::new(pes, system, beta, beta_c, &rate)
}

fn against<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    level: f64,
    own: &OwnOrbit,
    temperature: f64,
    config: &WorkflowConfig,
) -> Result<(Threshold, Vec<f64>), SiError> {
    let modes = saddle_modes(pes, system.x_ts, system.masses, system_motion(system)?)?;
    let kelvin = super::effective_temperature(config, temperature);
    let rotations = if system.molecule && !system.periodic {
        system.x_ts.len().saturating_sub(modes.values.len() + 3)
    } else {
        0
    };
    let threshold = Threshold {
        beta_c: 1.0 / (super::KB_DEFAULT * kelvin * own.ratio),
        barrier: system.e_ts - level,
        frequencies: (modes.values.iter())
            .filter(|curvature| **curvature > 0.0)
            .map(|curvature| curvature.sqrt())
            .collect(),
        half_rotations: 0.5 * rotations as f64,
    };
    let top = threshold.barrier + 0.5 * threshold.frequencies.iter().sum::<f64>();
    if top > 2.0 * PI / threshold.beta_c {
        let along = modes
            .mode
            .iter()
            .zip(system.masses)
            .map(|(v, m)| v * m.sqrt());
        Ok((threshold, along.collect()))
    } else {
        Err(SiError::runtime(
            "the saddle does not lie one quantum of the crossover above the lowest level of the \
             reactants",
        ))
    }
}

/// The wave beside the barrier, from the path on both sides of the saddle.
fn beside<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    level: f64,
    threshold: &Threshold,
    along: &[f64],
    summary: &mut PathSummary,
) -> Result<Outside, SiError> {
    let motion = system_motion(system)?;
    let scale = Scale {
        level,
        quantum: threshold.quantum(),
        width: threshold.width(),
    };
    let size = along.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut sides = Vec::with_capacity(2);
    for sign in [1.0, -1.0] {
        let along: Vec<f64> = along.iter().map(|v| sign * v / size).collect();
        let side = walk(pes, system, motion, &along, scale)?;
        summary.stations[sides.len()] = side.stations.len();
        sides.push(side);
    }
    Outside::new([&sides[0], &sides[1]], level, scale.quantum)
}

/// A rate that keeps the energies below the level, for `reason`. `plain` is the
/// mean energy and the spread of the plain rate.
fn leave(row: &mut RateRecord, summary: &mut LevelSummary, plain: Option<[f64; 2]>, reason: &str) {
    summary.refusal = Some(reason.to_string());
    if let Some([mean, spread]) = plain {
        summary.mean_energy_hartree = Some(mean);
        summary.spread_hartree = Some(spread);
    }
    let warm = plain.is_some_and(|[mean, spread]| spread > 0.0 && mean >= UNTOUCHED * spread);
    let ratio = row.uniform.as_ref().map(|own| own.temperature_ratio);
    if warm || ratio.is_none_or(|ratio| ratio >= 1.0) {
        return;
    }
    let of_plain = plain.map_or(String::new(), |[mean, _]| {
        format!(
            ". The mean energy of the plain rate lies {:.0} cm^-1 {} that level",
            mean.abs() * HARTREE_TO_WAVENUMBER,
            if mean < 0.0 { "below" } else { "above" }
        )
    });
    warn(
        row,
        format!(
            "energies below the lowest level of the reactants were not taken out of this rate: \
             {reason}. It can be too high for that, and the bar does not contain it{of_plain}"
        ),
    );
}

fn warn(row: &mut RateRecord, warning: String) {
    row.warning = Some(match row.warning.take() {
        Some(other) => format!("{other}. Also, {warning}"),
        None => warning,
    });
}

/// `moved` is what the bar of the level changes. `path` says whether `energies`
/// know the potential beside the barrier.
fn apply(
    row: &mut RateRecord,
    summary: &mut LevelSummary,
    energies: Energies,
    moved: f64,
    path: bool,
) {
    summary.mean_energy_hartree = Some(energies.mean);
    summary.spread_hartree = Some(energies.spread);
    summary.shift = Some(energies.shift);
    summary.bar = LevelBar {
        threshold: Some(energies.rest.threshold),
        orbits: Some(energies.rest.orbits),
        level: Some(moved),
        first_order: None,
    };
    if energies.shift != 0.0 {
        summary.bar.first_order = row
            .anharmonic
            .as_mut()
            .and_then(anharmonic::AnharmonicSummary::leave_out);
    }
    summary.orbits_at = energies.orbits_at;
    summary.refusal = energies.refusal;
    let Some(best) = &mut row.recommended else {
        return;
    };
    best.bar = best
        .bar
        .map(|bar| bar + energies.rest.total() + moved + summary.bar.first_order.unwrap_or(0.0));
    if energies.shift != 0.0 {
        best.ln_kappa += energies.shift;
        if energies.shift.abs() >= VISIBLE {
            best.reason = format!(
                "only energies from the lowest level of the reactants up count here, which moves \
                 the {} rate by {:.2}. That one was the choice because {}",
                best.formula.name(),
                energies.shift,
                best.reason
            );
        }
        best.formula = match best.formula {
            Formula::BendIntegrated | Formula::UniformBendIntegrated => {
                Formula::BendIntegratedFromReactantLevel
            }
            _ => Formula::FromReactantLevel,
        };
    }
    let part = energies.rest.threshold;
    let wide = best.bar.is_some_and(|bar| part > 0.5 * bar);
    let below = "orbits lie below the lowest level of the reactants, so there is a well on both \
                 sides of the barrier, or a mode across the orbit is soft. The energies below that \
                 level are left out";
    let soft = energies.soft;
    let in_bar = if best.bar.is_some() {
        format!(". The bar has {soft:.2} for it, from models with an exact rate")
    } else {
        String::new()
    };
    let warning = match (energies.below, path) {
        (_, true) if soft > 0.0 => Some(format!(
            "a mode across the path turns soft beside the barrier, as a bend that becomes a \
             rotation does. That reflects a part of the wave, which this rate leaves out, so it can \
             be too high{in_bar}"
        )),
        (true, false) => Some(format!(
            "{below}. A level of a well close to it can still raise or lower ln kappa by up to \
             {part:.2}, which the bar contains"
        )),
        (false, false) if wide => Some(format!(
            "much of this rate comes from energies close to the lowest level of the reactants. The \
             orbits do not see the potential beside the barrier there. A level of a well close to \
             that energy, or the reflection of slow reactants, can raise or lower ln kappa by up \
             to {part:.2}, most of the bar"
        )),
        (_, true) if wide => Some(format!(
            "much of this rate comes from energies close to the lowest level of the reactants, \
             where it depends on the potential beside the barrier. A mode across the path is soft \
             there, or its zero-point energy is not well known, which leaves {part:.2} open in ln \
             kappa, most of the bar"
        )),
        (true, true) => Some(format!(
            "{below}, and the wells are taken from the path to the separate species"
        )),
        (false, _) => None,
    };
    if let Some(warning) = warning {
        warn(row, warning);
    }
}

#[cfg(test)]
mod tests;
