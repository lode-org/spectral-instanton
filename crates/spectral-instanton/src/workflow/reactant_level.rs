//! The energies of every row against the lowest level at which anything can
//! react, and the rate without the ones below it. That is the level of the
//! separate reactants, or that of the higher end of the path over the barrier.

use std::time::Instant;

use serde::Serialize;

use super::anharmonic;
use super::crossover::{self, counted, PathSummary};
use super::rate_constant::HARTREE_TO_WAVENUMBER;
use super::{
    cold_options, integrates_bend, Formula, RateFormula, RateRecord, SurfaceSnapshot,
    WorkflowConfig, WorkflowReport,
};
use crate::bend::{straight_orbit_over_bend, BendSettings, Pair};
use crate::bend_channels::PathEnd;
use crate::cbe::saddle_modes;
use crate::cold::system_motion;
use crate::outer_path::{walk, Scale};
use crate::spectral::PI;
use crate::uniform_rate::{ln_share, Energies, Outside, Reach, Threshold, SOFT_LOSS, UNTOUCHED};
use crate::{cold_ln_kappa_with_options, ColdSystem, OwnOrbit, Pes, SiError};

/// Smallest change of `ln κ` that is worth a sentence.
const VISIBLE: f64 = 0.005;
/// Least that a level at an end of the path leaves open in `ln κ`. In 112 rows of
/// models with a known exact rate and no resonance, a rate that was cut there was
/// 0.11 from it in the middle and at most 0.61, and its bar held all of them.
const LEAST_WAVE: f64 = 0.45;
/// Change of `ln κ` by the level from which on all of that is in the bar.
const WHOLE_WAVE: f64 = 0.05;
/// Share of [`missed_of_bend`] that stays in the bar. With it all 29 rows of the models
/// with a known exact rate lie inside.
const MISSED_IN_BAR: f64 = 0.5;

/// The lowest level at which anything can react, in hartree on the scale of the
/// surface, and the most that it is known to.
#[derive(Clone, Copy, Debug)]
pub(super) struct Level {
    pub energy: f64,
    pub bar: f64,
    /// The rotations of the saddle whose energy counts, where the level is that of an
    /// end of the path. Between separate reactants all of it does.
    pub free_rotations: Option<f64>,
    /// Whether it may be the level of a bound reactant. That one reacts from single
    /// levels and not from every energy above the lowest one.
    pub bound: bool,
}

impl Level {
    /// Of two separate reactants.
    pub fn of_reactants(energy: f64, bar: f64) -> Self {
        Self {
            energy,
            bar,
            free_rotations: None,
            bound: false,
        }
    }

    fn of_end(end: &PathEnd) -> Self {
        Self {
            energy: end.level_hartree,
            bar: end.level_bar_hartree,
            free_rotations: Some(end.free_rotations),
            bound: end.well,
        }
    }
}

/// The highest of the known level of the reactants and of both ends of the path. An
/// end counts against a known level only from what the two are known to. Between two
/// ends that are closer than that, the level is that of both: a rotation then gives only
/// what it loses at either end, and only two wells make it the level of a well. `None`
/// where a reactant that is known to be bound is the highest. The path can stop above the
/// level of the separate reactants, so an end that is known to be on their side does not
/// count against that level.
pub(super) fn highest(known: Option<Level>, rows: &[RateRecord]) -> Option<Level> {
    let mut checks = rows.iter().filter_map(|row| {
        let check = row.resonance.as_ref()?;
        Some((check.ends?, check.reactant_end))
    });
    let Some((ends, reactant_end)) = checks.next() else {
        return known.filter(|known| !known.bound);
    };
    let [one, other] = match reactant_end {
        Some(side) if known.is_some() => [ends[1 - side]; 2],
        _ => ends,
    };
    let (upper, lower) = if one.level_hartree > other.level_hartree {
        (one, other)
    } else {
        (other, one)
    };
    let mut end = Level::of_end(&upper);
    let open = upper.level_bar_hartree + lower.level_bar_hartree;
    if upper.level_hartree - lower.level_hartree <= open {
        end.bar = end.bar.max(lower.level_bar_hartree);
        end.free_rotations = Some(upper.free_rotations.min(lower.free_rotations));
        end.bound = upper.well && lower.well;
    }
    match known {
        Some(known) if end.energy <= known.energy + known.bar + end.bar => {
            (!known.bound).then_some(known)
        }
        // This is the end of the products.
        Some(_) => Some(Level {
            bound: false,
            ..end
        }),
        None => Some(end),
    }
}

/// Say on every row below the crossover that nobody looked at the other side of the
/// barrier or at the curvature of the path, which both take the same walk. A row with
/// `path_coupling` has the curvature in its bar. `known` is whether the level of the
/// reactants is.
pub(super) fn name_unknown_side(config: &WorkflowConfig, known: bool, rows: &mut [RateRecord]) {
    // Both sides of that barrier lie at zero.
    if config.pes.kind() == "eckart" {
        return;
    }
    let how = if config.internal_rotation.is_some() || !config.system.molecule {
        "The command follows the path to both sides only for a molecule without \
         [internal_rotation]"
    } else if integrates_bend(config) {
        "The command follows the path to both sides only from a saddle with a degenerate bend"
    } else {
        "bend_integral = true follows the path to both sides where the saddle has a degenerate bend"
    };
    let than = if known {
        "the products lie higher than the reactants"
    } else {
        "one side lies higher than the other"
    };
    for row in rows {
        let ratio = row.uniform.as_ref().map(|own| own.temperature_ratio);
        if row.recommended.is_none() || ratio.is_some_and(|ratio| ratio >= 1.0) {
            continue;
        }
        let check = row.resonance.as_ref();
        let refusal = check.and_then(|check| check.refusal.clone());
        // Where it was refused the row says so itself.
        let curved = row.path_coupling.is_some();
        if check.is_some_and(|check| check.ends.is_some()) {
            if let Some(refusal) = refusal.filter(|_| !curved) {
                row.warn(&format!(
                    "how strongly the path over the barrier is curved was not looked at. Where it \
                     is, this rate can be too low, and the bar does not contain that. The rate \
                     over the states of the bend was refused: {refusal}"
                ));
            }
            continue;
        }
        let how = refusal.map_or(how.to_string(), |refusal| {
            format!("The path to both sides was refused: {refusal}")
        });
        let curvature = if curved {
            ""
        } else {
            "How strongly the path is curved was not looked at either. Where it is, this rate can \
             be too low, and the bar does not contain that. "
        };
        row.warn(&format!(
            "the lowest level on both sides of the barrier was not looked at. Where {than}, this \
             rate has energies at which nothing can react and is too high, and the bar does not \
             contain that. {curvature}{how}"
        ));
    }
}

/// Energies in hartree above `level_hartree`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LevelSummary {
    /// The lowest level at which anything can react, on the scale of the surface.
    pub level_hartree: f64,
    /// What two reactants still have between them where the surface was asked, or what
    /// the end of the path is known to.
    pub level_bar_hartree: f64,
    /// Whether the level is that of the higher end of the path, see
    /// `resonance.ends`. Otherwise it is that of the separate reactants.
    pub from_path: bool,
    /// Mean energy of the plain rate, that of its orbit with the vibrations and
    /// rotations. Below zero the rate counts energies that no reactants have.
    pub mean_energy_hartree: Option<f64>,
    pub spread_hartree: Option<f64>,
    /// What `recommended` holds for them on top of the rate it started from.
    pub shift: Option<f64>,
    /// What `recommended` holds beside `shift` for a bend that is far from harmonic on the
    /// barrier, an empirical correction.
    pub bend_shift: Option<f64>,
    /// Parts of `recommended.bar`.
    pub bar: LevelBar,
    /// `β/β_c` of the orbits behind `shift`, without the one of the row.
    pub orbits_at: Vec<f64>,
    pub refusal: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LevelBar {
    /// What the potential beside the barrier leaves open. Without a path there,
    /// what a level of a well next to the reactant level can change. At an end of
    /// the path, what the wave does there.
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
                from_path: level.free_rotations.is_some(),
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
    let mut solved: Vec<((Reach, f64), Option<Pair>, Result<OwnOrbit, String>)> = Vec::new();
    for row in &mut report.results {
        if row.recommended.is_none() {
            continue;
        }
        let mut summary = LevelSummary {
            level_hartree: level.energy,
            level_bar_hartree: level.bar,
            from_path: level.free_rotations.is_some(),
            ..LevelSummary::default()
        };
        let kelvin = super::effective_temperature(config, row.temperature_k);
        let (own, mut whole) = orbit_of(row);
        // The pair of modes that the integrals at the other temperatures run over.
        let pair = (row.bend.as_ref())
            .filter(|_| whole == Ok(Reach::SoftMode))
            .and_then(|bend| bend.pair.clone());
        if level.bound {
            whole = Err(
                "that side is a well. A reactant that is bound in it reacts from single levels, \
                 and then no energy has to be left out. Give the reactants in [rate_constant] or \
                 as reactant_level_hartree",
            );
        }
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
                        against(pes, system, level, &own, row.temperature_k, config)
                            .map_err(|error| error.to_string())
                    });
                    let (threshold, _) = saddle
                        .as_ref()
                        .map_err(|reason| SiError::runtime(reason.clone()))?;
                    if level.free_rotations.is_some() {
                        return Ok(false);
                    }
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
                        let known = solved.iter().find(|(at, over, _)| {
                            let same = match (over, &pair) {
                                (Some(over), Some(pair)) => over.is(pair),
                                (over, pair) => over.is_none() && pair.is_none(),
                            };
                            *at == (reach, ratio) && same
                        });
                        let orbit = match known {
                            Some((.., orbit)) => orbit.clone(),
                            None => {
                                let beta_c = threshold.beta_c;
                                let over = pair.as_ref();
                                let at = [beta_c, ratio];
                                let orbit = orbit_at(config, pes, system, reach, over, at)
                                    .map_err(|error| error.to_string());
                                solved.push(((reach, ratio), pair.clone(), orbit.clone()));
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
    if level.free_rotations.is_some() {
        return Err(format!(
            "that level is only known to {:.0} cm^-1 where the parts are separate, which is more \
             than kT",
            level.bar * HARTREE_TO_WAVENUMBER
        ));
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
    let whole = match formula {
        Some(Formula::Plain | Formula::Uniform) if gaussian => Ok(Reach::Gaussian),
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
    pair: Option<&Pair>,
    [beta_c, ratio]: [f64; 2],
) -> Result<OwnOrbit, SiError> {
    let beta = beta_c * ratio;
    if reach == Reach::SoftMode {
        return straight_orbit_over_bend(pes, system, beta, &BendSettings::default(), pair);
    }
    let rate = cold_ln_kappa_with_options(pes, system, beta, cold_options(config))?;
    OwnOrbit::new(pes, system, beta, beta_c, &rate)
}

fn against<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    level: Level,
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
        barrier: system.e_ts - level.energy,
        frequencies: (modes.values.iter())
            .filter(|curvature| **curvature > 0.0)
            .map(|curvature| curvature.sqrt())
            .collect(),
        half_rotations: 0.5 * level.free_rotations.unwrap_or(rotations as f64),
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
            "the saddle does not lie one quantum of the crossover above the lowest level at which \
             anything can react",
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
    let from_path = summary.from_path;
    let ratio = row.uniform.as_ref().map(|own| own.temperature_ratio);
    if warm || ratio.is_none_or(|ratio| ratio >= 1.0) {
        return;
    }
    // An estimate for a normal distribution of the energies.
    let too_high = plain
        .filter(|[_, spread]| from_path && *spread > 0.0)
        .and_then(|[mean, spread]| ln_share(mean / spread).ok());
    let bar = row.recommended.as_mut().and_then(|best| best.bar.as_mut());
    let bar = match (too_high, bar) {
        (Some(share), Some(bar)) => {
            *bar += share.abs();
            summary.bar.orbits = Some(share.abs());
            format!("the bar has {:.2} for it, an estimate", share.abs())
        }
        _ => "the bar does not contain it".to_string(),
    };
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
            "energies below {} were not taken out of this rate: {reason}. It can be too high for \
             that, and {bar}{of_plain}",
            name(from_path)
        ),
    );
}

fn name(from_path: bool) -> &'static str {
    if from_path {
        "the lowest level of the higher side of the barrier"
    } else {
        "the lowest level of the reactants"
    }
}

fn warn(row: &mut RateRecord, warning: String) {
    row.warning = Some(match row.warning.take() {
        Some(other) => format!("{other}. Also, {warning}"),
        None => warning,
    });
}

/// What is added to `ln κ` for a bend that stays stiff beside the barrier and is far from
/// harmonic on it, where the reactants are slow. It is an empirical correction: the share
/// that the factor of the wave has, times what the integral over the bend moves the plain
/// rate by. Close coupling on models of an atom and a rotor chose the form and the limit,
/// and nothing shows that this distance is the cause of the error. In every one of them the
/// integral moved the rate down. The harmonic rate diverges where the orbit splits, and the
/// distance with it, so the limit is that of a mode that turns soft, which has its own part.
fn missed_of_bend(row: &RateRecord, energies: &Energies) -> f64 {
    let bent = row.recommended.as_ref().is_some_and(|best| {
        matches!(
            best.formula,
            Formula::BendIntegrated | Formula::UniformBendIntegrated
        )
    });
    // The integral beside a saddle of another shape is not the one that was tested.
    let straightened = (row.straightening.as_ref()).is_some_and(|bend| bend.shift.is_some());
    if !bent || straightened || energies.soft > 0.0 {
        return 0.0;
    }
    let moved = crossover::soft_shift(row).unwrap_or(0.0);
    (energies.wave * moved).clamp(-SOFT_LOSS, SOFT_LOSS)
}

/// `moved` is what the bar of the level changes. `path` says whether `energies`
/// know the potential beside the barrier.
fn apply(
    row: &mut RateRecord,
    summary: &mut LevelSummary,
    mut energies: Energies,
    moved: f64,
    path: bool,
) {
    if summary.from_path {
        // The wave at that level is known from the channels, or else from the estimate
        // for an unknown potential.
        let wave = row.resonance.as_ref().and_then(|check| check.wave);
        let open = wave.unwrap_or(energies.rest.threshold).abs();
        let part = (energies.shift.abs() / WHOLE_WAVE).min(1.0);
        energies.rest.threshold = part * open.max(LEAST_WAVE);
    }
    let missed = missed_of_bend(row, &energies);
    let left = MISSED_IN_BAR * missed.abs();
    energies.rest.threshold += left;
    let moves = energies.shift != 0.0 || missed != 0.0;
    summary.mean_energy_hartree = Some(energies.mean);
    summary.spread_hartree = Some(energies.spread);
    summary.shift = Some(energies.shift);
    summary.bend_shift = Some(missed);
    summary.bar = LevelBar {
        threshold: Some(energies.rest.threshold),
        orbits: Some(energies.rest.orbits),
        level: Some(moved),
        first_order: None,
    };
    if moves {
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
    if moves {
        best.ln_kappa += energies.shift + missed;
        if energies.shift.abs() >= VISIBLE {
            best.reason = format!(
                "only energies from {} up count here, each with the factor that its wave has \
                 beside the barrier. Together this moves the {} rate by {:.2}. That one was the \
                 choice because {}",
                name(summary.from_path),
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
    if summary.from_path {
        if energies.shift.abs() >= VISIBLE {
            warn(
                row,
                format!(
                    "part of this rate came from energies below the lowest level of the higher \
                     side of the barrier, where nothing can react. They are left out, which moves \
                     ln kappa by {:.2}. The wave at that level can raise or lower it by up to \
                     {part:.2}, which the bar contains",
                    energies.shift
                ),
            );
        }
        return;
    }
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
             rotation does. Such a mode is far from harmonic on the barrier too, and this rate has \
             only a part of that{in_bar}"
        )),
        (_, true) if missed.abs() >= VISIBLE => Some(format!(
            "much of this rate comes from energies close to the lowest level of the reactants. A \
             bend that is far from harmonic takes energy from the motion along the path there, and \
             the orbits have only a part of that. An empirical correction from models with an exact \
             rate moves ln kappa by {missed:.2} for it{}",
            if best.bar.is_some() {
                format!(", and the bar has {left:.2}")
            } else {
                String::new()
            }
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
