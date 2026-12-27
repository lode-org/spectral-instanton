//! The energies of every row against the lowest level of the separate
//! reactants, and the rate without the ones below it.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{self, counted};
use super::{
    cold_options, Formula, RateFormula, RateRecord, SurfaceSnapshot, WorkflowConfig, WorkflowReport,
};
use crate::cbe::saddle_modes;
use crate::cold::system_motion;
use crate::spectral::PI;
use crate::uniform_rate::{Energies, Threshold};
use crate::{cold_ln_kappa_with_options, ColdSystem, OwnOrbit, Pes, SiError};

/// Smallest change of `ln κ` that is worth a sentence.
const VISIBLE: f64 = 0.005;

/// Energies in hartree above `level_hartree`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LevelSummary {
    /// The lowest level of the separate reactants on the scale of the surface.
    pub level_hartree: f64,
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
    /// What a level of a well beside the barrier next to the reactant level can
    /// change.
    pub threshold: Option<f64>,
    pub orbits: Option<f64>,
}

pub(super) const CSV_COLUMNS: [&str; 7] = [
    "reactant_level_hartree",
    "reactant_level_mean_energy_hartree",
    "reactant_level_spread_hartree",
    "reactant_level_shift",
    "reactant_level_bar_threshold",
    "reactant_level_bar_orbits",
    "reactant_level_refusal",
];

pub(super) fn cells(row: &RateRecord) -> [String; CSV_COLUMNS.len()] {
    let level = row.reactant_level.as_ref();
    let of = |read: fn(&LevelSummary) -> Option<f64>| super::optional(level.and_then(read));
    [
        of(|level| Some(level.level_hartree)),
        of(|level| level.mean_energy_hartree),
        of(|level| level.spread_hartree),
        of(|level| level.shift),
        of(|level| level.bar.threshold),
        of(|level| level.bar.orbits),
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
    level: f64,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    if report.crossover.is_none() {
        return;
    }
    let started = Instant::now();
    let mut threshold: Option<Result<Threshold, String>> = None;
    let mut solved: Vec<(f64, Result<OwnOrbit, String>)> = Vec::new();
    for row in &mut report.results {
        if row.recommended.is_none() {
            continue;
        }
        let mut summary = LevelSummary {
            level_hartree: level,
            ..LevelSummary::default()
        };
        let own = row.uniform.as_ref().and_then(|uniform| uniform.own);
        let energies = match (whole_rate(row), own) {
            (Err(reason), _) => Err(reason.to_string()),
            (Ok(()), None) => Err("this temperature has no orbit of its own".to_string()),
            (Ok(()), Some(own)) => {
                let (energies, calls) = counted(pes, &mut monitor, |pes| {
                    let threshold = threshold.get_or_insert_with(|| {
                        against(pes, system, level, &own, row.temperature_k, config)
                            .map_err(|error| error.to_string())
                    });
                    let threshold = threshold
                        .as_ref()
                        .map_err(|reason| SiError::runtime(reason.clone()))?;
                    threshold.energies(&own, |ratio| {
                        let known = solved.iter().find(|(at, _)| *at == ratio);
                        let orbit = match known {
                            Some((_, orbit)) => orbit.clone(),
                            None => {
                                let orbit = orbit_at(config, pes, system, threshold.beta_c, ratio)
                                    .map_err(|error| error.to_string());
                                solved.push((ratio, orbit.clone()));
                                orbit
                            }
                        };
                        orbit.map_err(SiError::runtime)
                    })
                });
                if let Some(crossover) = &mut report.crossover {
                    crossover.count(calls);
                }
                energies.map_err(|error| error.to_string())
            }
        };
        match energies {
            Ok(energies) => apply(row, &mut summary, energies),
            Err(reason) => summary.refusal = Some(reason),
        }
        row.reactant_level = Some(summary);
    }
    if let Some(crossover) = &mut report.crossover {
        crossover.wall_seconds += started.elapsed().as_secs_f64();
    }
}

/// Whether the recommended rate is the one whose energies the orbit has.
fn whole_rate(row: &RateRecord) -> Result<(), &'static str> {
    let gaussian = row.formula == Some(RateFormula::Gaussian);
    match row.recommended.as_ref().map(|best| best.formula) {
        Some(Formula::Plain | Formula::Uniform) if gaussian => Ok(()),
        Some(Formula::Plain | Formula::Uniform) => Err("the plain rate was refused"),
        _ => Err(
            "the rate is integrated over a mode across the orbit, and the energies of the \
             harmonic mode are not those of that rate",
        ),
    }
}

fn orbit_at<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta_c: f64,
    ratio: f64,
) -> Result<OwnOrbit, SiError> {
    let beta = beta_c * ratio;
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
) -> Result<Threshold, SiError> {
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
        Ok(threshold)
    } else {
        Err(SiError::runtime(
            "the saddle does not lie one quantum of the crossover above the lowest level of the \
             reactants",
        ))
    }
}

fn apply(row: &mut RateRecord, summary: &mut LevelSummary, energies: Energies) {
    summary.mean_energy_hartree = Some(energies.mean);
    summary.spread_hartree = Some(energies.spread);
    summary.shift = Some(energies.shift);
    summary.bar = LevelBar {
        threshold: Some(energies.rest.threshold),
        orbits: Some(energies.rest.orbits),
    };
    summary.orbits_at = energies.orbits_at;
    summary.refusal = energies.refusal;
    let Some(best) = &mut row.recommended else {
        return;
    };
    best.bar = best.bar.map(|bar| bar + energies.rest.total());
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
        best.formula = Formula::FromReactantLevel;
    }
    let part = energies.rest.threshold;
    let warning = if energies.below {
        Some(format!(
            "orbits lie below the lowest level of the reactants, so there is a well on both sides \
             of the barrier, or a mode across the orbit is soft. The energies below that level are \
             left out. A level of a well close to it can still raise or lower ln kappa by up to \
             {part:.2}, which the bar contains"
        ))
    } else if best.bar.is_some_and(|bar| part > 0.5 * bar) {
        Some(format!(
            "much of this rate comes from energies close to the lowest level of the reactants. The \
             orbits do not see the potential beside the barrier there. A level of a well close to \
             that energy, or the reflection of slow reactants, can raise or lower ln kappa by up \
             to {part:.2}, most of the bar"
        ))
    } else {
        None
    };
    if let Some(warning) = warning {
        row.warning = Some(match row.warning.take() {
            Some(other) => format!("{other}. Also, {warning}"),
            None => warning,
        });
    }
}

#[cfg(test)]
mod tests;
