//! The energies of every row against the lowest level at which anything can
//! react, and the rate without the ones below it. That is the level of the
//! separate reactants, or that of the higher end of the path over the barrier.

use std::time::Instant;

use serde::Serialize;

use choice::Choice;

use super::anharmonic;
use super::crossover::{self, counted, Families, PathSummary};
use super::rate_constant::HARTREE_TO_WAVENUMBER;
use super::resonance::{Sides, Walk};
use super::{
    cold_options, Formula, RateFormula, RateRecord, SurfaceSnapshot, WorkflowConfig,
    WorkflowReport, UNCERTAIN,
};
use crate::bend::{straight_orbit_over_bend, BendSettings, Pair};
use crate::bend_channels::PathEnd;
use crate::cbe::saddle_modes;
use crate::cold::{system_motion, CountedPes};
use crate::outer_path::{walk, Scale};
use crate::spectral::PI;
use crate::uniform_rate::{ln_share, Energies, Outside, Reach, Threshold, UNTOUCHED};
use crate::{cold_ln_kappa_with_options, CrossoverFamily, ColdSystem, OwnOrbit, Pes, SiError};

pub(super) mod choice;

/// Smallest change of `ln κ` that is worth a sentence.
const VISIBLE: f64 = 0.005;
/// Least that a level at an end of the path leaves open in `ln κ`. In 112 rows of
/// models with a known exact rate and no resonance, a rate that was cut there was
/// 0.11 from it in the middle and at most 0.61, and its bar held all of them.
const LEAST_WAVE: f64 = 0.45;
/// Change of `ln κ` by the level from which on all of that is in the bar.
const WHOLE_WAVE: f64 = 0.05;

/// `T/T_c` from which a rate whose energies are not known gets no warning. At 1.4 the
/// part below the level was at most 0.05 in barriers of 16 to 60 `kT_c`.
const WARM: f64 = 1.5;
/// Part of a rate below a level next to the saddle that is not worth a word.
const UNSEEN: f64 = 1.0e-3;

/// The lowest level at which anything can react, in hartree on the scale of the
/// surface, and the most that it is known to.
#[derive(Clone, Debug)]
pub(super) struct Level {
    pub energy: f64,
    /// `None` where free reactants or products lie higher by an unknown amount.
    pub bar: Option<f64>,
    /// The rotations of the saddle whose energy counts, where the level is that of an
    /// end of the path. Between separate reactants all of it does.
    pub free_rotations: Option<f64>,
    /// Whether it may be the level of a bound reactant. That one reacts from single
    /// levels and not from every energy above the lowest one.
    pub bound: bool,
    /// Whether it is the level of the products, above that of known reactants.
    pub of_products: bool,
    /// Why it has no bar, where more is known than the end of the path.
    pub doubt: Option<String>,
    pub choice: Option<Choice>,
    /// What every row that uses the level has to say about the other side.
    pub aside: Option<String>,
}

impl Level {
    /// Of two separate reactants.
    pub fn of_reactants(energy: f64, bar: f64) -> Self {
        Self {
            energy,
            bar: Some(bar),
            free_rotations: None,
            bound: false,
            of_products: false,
            doubt: None,
            choice: None,
            aside: None,
        }
    }

    /// Why a level has no bar.
    fn unknown(&self) -> String {
        if let Some(doubt) = &self.doubt {
            return doubt.clone();
        }
        let why = if self.of_products {
            "the path ends on the side of the products neither at two separate molecules nor at \
             the minimum of a single one. Free products lie higher than that by an amount that is \
             not known"
        } else {
            "the path over the barrier ends neither at two separate molecules nor at the minimum \
             of a single one. Free reactants lie higher than that by an amount that is not known. \
             Give the reactants in [rate_constant] or their level as reactant_level_hartree"
        };
        why.to_string()
    }

    pub fn of_end(end: &PathEnd) -> Self {
        Self {
            energy: end.level_hartree,
            bar: end.level_bar_hartree,
            free_rotations: Some(end.free_rotations),
            bound: end.well,
            of_products: false,
            doubt: None,
            choice: None,
            aside: None,
        }
    }
}

/// The highest of the known level of the reactants and of both ends of the path. An
/// end counts against a known level only from what the two are known to. Between two
/// ends that are closer than that, the level is that of both: a rotation then gives only
/// what it loses at either end, and only two wells make it the level of a well. Without a
/// known level, an end of an unknown one leaves that of both sides unknown. `None` where a
/// reactant that is known to be bound is the highest. The path can stop above the
/// level of the separate reactants, so an end that is known to be on their side does not
/// count against that level.
pub(super) fn highest(known: Option<Level>, sides: Option<Sides>) -> Option<Level> {
    let Some(Sides { ends, reactant_end }) = sides else {
        return known.filter(|known| !known.bound);
    };
    let [one, other] = match reactant_end {
        Some(side) if known.is_some() => {
            let [first, second] = ends;
            let of_products = if side == 0 { second } else { first };
            [of_products.clone(), of_products]
        }
        _ => ends,
    };
    let (upper, lower) = if one.energy > other.energy {
        (one, other)
    } else {
        (other, one)
    };
    let nowhere_known = upper.bar.is_none() || lower.bar.is_none();
    let mut end = upper;
    match (end.bar, lower.bar) {
        (Some(one), Some(other)) if end.energy - lower.energy <= one + other => {
            end.bar = Some(one.max(other));
            end.free_rotations = end
                .free_rotations
                .zip(lower.free_rotations)
                .map(|(a, b)| a.min(b));
            end.bound &= lower.bound;
        }
        (_, None) if known.is_none() => {
            if end.bar.take().is_some() || end.doubt.is_none() {
                end.doubt = lower.doubt;
                end.choice = lower.choice.or(end.choice);
            }
        }
        _ => {
            // The other choice at the lower end would make it the higher one.
            let matters = |choice: &Choice| choice.separate_level_hartree > end.energy;
            let of_lower = lower.choice.filter(matters);
            end.choice = end.choice.or(of_lower);
        }
    }
    match known {
        Some(known)
            if end.energy <= known.energy + known.bar.unwrap_or(0.0) + end.bar.unwrap_or(0.0) =>
        {
            let aside = nowhere_known.then(|| {
                let which = match (reactant_end, &end.doubt) {
                    (_, Some(doubt)) => doubt.clone(),
                    (Some(_), None) => end_of_products(&end).unknown(),
                    (None, _) => "an end of the path over the barrier is a complex, and it is not \
                                  known whether it is on the side of the products. Two reactants in \
                                  [rate_constant] tell"
                        .to_string(),
                };
                format!(
                    "{which}. Where the separate products lie higher than the reactants, this rate \
                     has energies at which nothing can react and is too high, and the bar does not \
                     contain that"
                )
            });
            (!known.bound).then_some(Level { aside, ..known })
        }
        Some(_) => Some(end_of_products(&end)),
        None => Some(end),
    }
}

/// An end above known reactants is that of the products.
fn end_of_products(end: &Level) -> Level {
    Level {
        bound: false,
        of_products: true,
        ..end.clone()
    }
}

/// The level that the rows are held against, or why the path gives none. A path without a
/// bend that ends at no known level leaves the rows as they are. Two wells of the same depth
/// have no higher side.
pub(super) fn of_walk(known: Option<Level>, walk: &Walk) -> (Option<Level>, Option<String>) {
    let level = highest(known, walk.sides.clone());
    if walk.over_bend {
        return (level, None);
    }
    let same = walk.sides.as_ref().is_some_and(|sides| {
        let [one, other] = &sides.ends;
        let open = one.bar.zip(other.bar).map_or(0.0, |(a, b)| a + b);
        (one.energy - other.energy).abs() <= open
    });
    match level {
        // Only a choice that nobody made is a doubt of its own.
        Some(level)
            if level.bar.is_none()
                && (level.choice.as_ref())
                    .is_none_or(|choice| choice.taken != choice::UNDECIDED) =>
        {
            (None, Some(level.unknown()))
        }
        Some(level) if level.bound && same && level.choice.is_none() => (None, None),
        level => (level, walk.refusal.clone()),
    }
}

/// Say on every row below the crossover what nobody looked at: the other side of the
/// barrier, for the reason `lost`, or the curvature of the path. `known` is whether the
/// level of the reactants is.
pub(super) fn name_unknown_side(
    config: &WorkflowConfig,
    known: bool,
    walk: &Walk,
    lost: Option<&str>,
    rows: &mut [RateRecord],
) {
    // Both sides of that barrier lie at zero.
    if config.pes.kind() == "eckart" {
        return;
    }
    let than = if known {
        "the products lie higher than the reactants"
    } else {
        "one side lies higher than the other"
    };
    for row in rows {
        let ratio = row.uniform.as_ref().map(|own| own.temperature_ratio);
        if row.recommended.is_none() {
            continue;
        }
        if walk.in_well && !walk.over_bend && !known {
            row.warn(
                "the path over the barrier ends in a well. The reactants of this rate are the ones \
                 that are bound in it. Free ones that come from outside the well have another rate, \
                 from their own level",
            );
        }
        if ratio.is_some_and(|ratio| ratio >= 1.0) {
            continue;
        }
        let refusal = (row.resonance.as_ref()).and_then(|check| check.refusal.clone());
        if let Some(lost) = lost {
            row.warn(&format!(
                "the lowest level on both sides of the barrier is not known. Where {than}, this \
                 rate has energies at which nothing can react and is too high, and the bar does \
                 not contain that. {lost}"
            ));
        }
        let how = match refusal {
            Some(refusal) => format!("The rate over the states of the bend was refused: {refusal}"),
            None if walk.over_bend => continue,
            None => "The command looks at it only along a degenerate bend of a molecule without \
                     [internal_rotation], where bend_integral = true"
                .to_string(),
        };
        row.warn(&format!(
            "how strongly the path over the barrier is curved was not looked at. Where it is, \
             this rate can be too low, and the bar does not contain that. {how}"
        ));
    }
}

/// Energies in hartree above `level_hartree`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LevelSummary {
    /// The lowest level at which anything can react, on the scale of the surface.
    pub level_hartree: f64,
    /// What two reactants still have between them where the surface was asked, or what
    /// the end of the path is known to. `None` where free reactants lie higher by an
    /// unknown amount, and then no row that needs the level is `ok`.
    pub level_bar_hartree: Option<f64>,
    /// Whether the level is that of the higher end of the path, see
    /// `resonance.ends`. Otherwise it is that of the separate reactants.
    pub from_path: bool,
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
    /// What an end of the path was taken for, where it can be two separate molecules or
    /// their complex and the level hangs on that.
    pub choice: Option<Choice>,
    /// The formula of the rate that `shift` was added to.
    #[serde(skip)]
    pub(super) cut_from: Option<Formula>,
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
        of(|level| level.level_bar_hartree),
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
    level: &Level,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let summary_of_level = || LevelSummary {
        level_hartree: level.energy,
        level_bar_hartree: level.bar,
        from_path: level.free_rotations.is_some(),
        choice: level.choice.clone(),
        ..LevelSummary::default()
    };
    for row in &mut report.results {
        let ratio = row.uniform.as_ref().map(|own| own.temperature_ratio);
        if let Some(aside) = level.aside.as_ref().filter(|_| row.recommended.is_some()) {
            if ratio.is_none_or(|ratio| ratio < WARM) {
                row.warn(aside);
            }
        }
    }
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
            let mut summary = summary_of_level();
            let reason = if level.bar.is_some() {
                "it needs uniform = true".to_string()
            } else {
                level.unknown()
            };
            leave(row, &mut summary, None, None, &reason);
            row.reactant_level = Some(summary);
        }
        return;
    }
    let started = Instant::now();
    let mut families = (report.crossover.as_mut()).and_then(|crossover| crossover.families.take());
    let mut saddle: Option<Result<(Threshold, Vec<f64>), Unread>> = None;
    let mut outside: Option<Option<Outside>> = None;
    let mut solved: Vec<((Reach, f64), Option<Pair>, Result<OwnOrbit, String>)> = Vec::new();
    for row in &mut report.results {
        if row.recommended.is_none() {
            continue;
        }
        let mut summary = summary_of_level();
        let kelvin = super::effective_temperature(config, row.temperature_k);
        let at = Behind::of(row, level.bound);
        // The pair of modes that the integrals at the other temperatures run over.
        let pair = (row.bend.as_ref())
            .filter(|_| at.reach == Ok(Reach::SoftMode))
            .and_then(|bend| bend.pair.clone());
        let beta_c = known(level, kelvin).and_then(|()| at.beta_c(kelvin));
        let is_read = beta_c.is_ok();
        let energies = match beta_c {
            Err(reason) => Err(reason),
            Ok(beta_c) => {
                let (close, calls) = counted(pes, &mut monitor, |pes| {
                    let saddle = saddle.get_or_insert_with(|| against(pes, system, level, beta_c));
                    let (threshold, _) = saddle
                        .as_ref()
                        .map_err(|unread| SiError::runtime(unread.reason.clone()))?;
                    at.is_close(config, pes, system, threshold, row, families.as_mut())
                });
                if let Some(crossover) = &mut report.crossover {
                    crossover.count(calls);
                }
                // The wave at an end of the path comes from its channels.
                let close = matches!(close, Ok(true)) && level.free_rotations.is_none();
                if let (true, None, Some(Ok((threshold, along)))) = (close, &outside, &saddle) {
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
                        .map_err(|unread| SiError::runtime(unread.reason.clone()))?;
                    let along_orbits = |reach: Reach, own: &OwnOrbit, pes: &mut CountedPes<'_>| {
                        threshold.energies(own, reach, beside, |ratio| {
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
                        })
                    };
                    let energies = at.energies(
                        config,
                        pes,
                        system,
                        (threshold, beside),
                        row,
                        families.as_mut(),
                        along_orbits,
                    )?;
                    let energies = match energies {
                        Ok(energies) => energies,
                        Err((plain, reason)) => return Ok(Found::Plain(plain, reason)),
                    };
                    let moved = energies.if_level_moves(level.bar.unwrap_or(0.0))?;
                    Ok(Found::Cut(energies, moved, beside.is_some()))
                });
                if let Some(crossover) = &mut report.crossover {
                    crossover.count(calls);
                }
                energies.map_err(|error| error.to_string())
            }
        };
        // A reactant that is bound has no energies to leave out.
        let close = (saddle.as_ref())
            .and_then(|saddle| saddle.as_ref().err()?.close.as_ref())
            .filter(|_| is_read && !level.bound);
        let near_top = close.map(|threshold| {
            let (plain, calls) = counted(pes, &mut monitor, |pes| {
                Ok(at.plain(config, pes, system, threshold, row, families.as_mut()))
            });
            if let Some(crossover) = &mut report.crossover {
                crossover.count(calls);
            }
            NearTop {
                plain: plain.ok().flatten(),
                depth: threshold.top() * threshold.beta_c,
            }
        });
        match energies {
            Ok(Found::Cut(energies, moved, path)) => {
                apply(row, &mut summary, energies, moved, path);
            }
            Ok(Found::Plain(plain, reason)) => leave(row, &mut summary, plain, near_top, &reason),
            Err(reason) => leave(row, &mut summary, None, near_top, &reason),
        }
        row.reactant_level = Some(summary);
    }
    if let Some(crossover) = &mut report.crossover {
        crossover.families = families;
        crossover.wall_seconds += started.elapsed().as_secs_f64();
    }
}

/// `β/β_c` up to which the energies of a row come from the uniform rate alone, and from
/// which they come from the orbits alone. Closer to the crossover than the first one an
/// orbit shows too little of them, and from the second one on it has a rate of its own.
const HANDS_OVER: [f64; 2] = [
    CrossoverFamily::OWN_ORBIT_CAN,
    CrossoverFamily::OWN_ORBIT_FROM,
];

/// Spreads by which the integral over a bend can lower the mean energy. It was up to 0.8
/// for the soft bend of NH3+ + H2.
const BEND_LOWERS: f64 = 1.0;

/// What the energies of the recommended rate of a row can come from.
struct Behind {
    /// `β/β_c`.
    ratio: Option<f64>,
    own: Option<OwnOrbit>,
    /// What `own` holds, or why its energies are not those of the rate.
    reach: Result<Reach, &'static str>,
    /// Whether the uniform rate has an integral over a bend. `Err` says why there is no
    /// uniform rate with the energies of this one.
    uniform: Result<bool, &'static str>,
}

type Energetic = Result<Energies, (Option<[f64; 2]>, String)>;

impl Behind {
    fn of(row: &RateRecord, bound: bool) -> Self {
        let (own, mut reach) = orbit_of(row);
        let formula = row.recommended.as_ref().map(|best| best.formula);
        let mut uniform = match formula {
            Some(Formula::Plain | Formula::Uniform) => Ok(false),
            Some(Formula::BendIntegrated | Formula::UniformBendIntegrated) => Ok(true),
            _ => Err(OTHER_MODE),
        };
        if bound {
            reach = Err(BOUND);
            uniform = Err(BOUND);
        }
        Self {
            ratio: (row.uniform.as_ref()).map(|uniform| 1.0 / uniform.temperature_ratio),
            own,
            reach,
            uniform,
        }
    }

    fn beta_c(&self, kelvin: f64) -> Result<f64, String> {
        let ratio = (self.own.as_ref().map(|own| own.ratio))
            .or(self.ratio)
            .ok_or("no orbit and no crossover temperature is known for this temperature")?;
        Ok(1.0 / (super::KB_DEFAULT * kelvin * ratio))
    }

    /// How much of the energies comes from the uniform rate where an orbit has them too.
    fn part(&self) -> f64 {
        let [near, far] = HANDS_OVER;
        self.ratio
            .map_or(0.0, |ratio| ((far - ratio) / (far - near)).clamp(0.0, 1.0))
    }

    /// Whether the wave beside the barrier matters for the row.
    fn is_close<P: Pes>(
        &self,
        config: &WorkflowConfig,
        pes: &mut P,
        system: &ColdSystem<'_>,
        threshold: &Threshold,
        row: &RateRecord,
        families: Option<&mut Families>,
    ) -> Result<bool, SiError> {
        if let (Some(own), Ok(reach)) = (&self.own, self.reach) {
            return threshold.is_close(own, reach);
        }
        let (Some(ratio), Some(families), Ok(_)) = (self.ratio, families, self.uniform) else {
            return Ok(false);
        };
        let (source, _) = families.source(config, pes, system, row, ratio)?;
        Ok(self.may_be_close(threshold.of_source(&source, ratio)?))
    }

    /// Whether the energies of the rate can come close to the level, from the mean and
    /// the spread without the integral over the bend.
    fn may_be_close(&self, [mean, spread]: [f64; 2]) -> bool {
        let of_bend = if self.uniform == Ok(true) {
            BEND_LOWERS
        } else {
            0.0
        };
        mean < (UNTOUCHED + 1.0 + of_bend) * spread
    }

    /// The mean energy and the spread of the rate without its integral over a bend. `None`
    /// where neither its orbit nor the family near the crossover shows them.
    fn plain<P: Pes>(
        &self,
        config: &WorkflowConfig,
        pes: &mut P,
        system: &ColdSystem<'_>,
        threshold: &Threshold,
        row: &RateRecord,
        families: Option<&mut Families>,
    ) -> Option<[f64; 2]> {
        let is_known = |plain: &[f64; 2]| plain[1] > 0.0 && plain[0].is_finite();
        let of_orbit = (self.own.as_ref())
            .and_then(|own| threshold.of_one_orbit(own).ok())
            .filter(is_known);
        if of_orbit.is_some() && self.part() == 0.0 {
            return of_orbit;
        }
        let (ratio, families) = self.ratio.zip(families)?;
        let near = families.source(config, pes, system, row, ratio).ok();
        near.filter(|(source, _)| ratio <= source.coldest())
            .and_then(|(source, _)| threshold.of_source(&source, ratio).ok())
            .filter(is_known)
            .or(of_orbit)
    }

    /// The energies of the rate, or what is known of them and why it keeps them all.
    #[allow(clippy::too_many_arguments)]
    fn energies<P: Pes>(
        &self,
        config: &WorkflowConfig,
        pes: &mut P,
        system: &ColdSystem<'_>,
        (threshold, beside): (&Threshold, Option<&Outside>),
        row: &RateRecord,
        families: Option<&mut Families>,
        along_orbits: impl FnOnce(Reach, &OwnOrbit, &mut P) -> Result<Energies, SiError>,
    ) -> Result<Energetic, SiError> {
        let orbits = match (&self.own, self.reach) {
            (Some(own), Ok(reach)) => Some(along_orbits(reach, own, pes)?),
            _ => None,
        };
        // Where too few orbits have energies, one normal distribution stands for them.
        let part = match &orbits {
            Some(orbits) if orbits.refusal.is_none() => self.part(),
            _ => 1.0,
        };
        let warm = if part > 0.0 {
            self.of_uniform(config, pes, system, (threshold, beside), row, families)
        } else {
            Err((None, String::new()))
        };
        Ok(match (warm, orbits) {
            (Ok(warm), Some(orbits)) if part < 1.0 => Ok(warm.joined(orbits, part)),
            (Ok(warm), _) => Ok(warm),
            (Err((plain, reason)), Some(orbits)) => {
                let mut energies = orbits.no_better_known_than(plain)?;
                energies.refusal.get_or_insert(reason);
                Ok(energies)
            }
            (Err((plain, reason)), None) => {
                let of_orbit = (self.own.as_ref())
                    .map(|own| threshold.of_one_orbit(own))
                    .transpose()?;
                Err((plain.or(of_orbit), reason))
            }
        })
    }

    fn of_uniform<P: Pes>(
        &self,
        config: &WorkflowConfig,
        pes: &mut P,
        system: &ColdSystem<'_>,
        (threshold, beside): (&Threshold, Option<&Outside>),
        row: &RateRecord,
        families: Option<&mut Families>,
    ) -> Energetic {
        let over_bend = self.uniform.map_err(|reason| (None, reason.to_string()))?;
        let (Some(ratio), Some(families)) = (self.ratio, families) else {
            return Err((None, "there are no orbits near the crossover".to_string()));
        };
        let (mut source, orbits_at) = families
            .source(config, pes, system, row, ratio)
            .map_err(|error| (None, error.to_string()))?;
        if ratio > source.coldest() {
            return Err((
                None,
                "the orbits near the crossover end above it".to_string(),
            ));
        }
        let plain = threshold.of_source(&source, ratio).ok();
        if over_bend && plain.is_none_or(|energies| self.may_be_close(energies)) {
            source = families
                .over_bend(pes, system, row, source)
                .map_err(|error| (plain, error.to_string()))?;
        }
        let mut energies = threshold
            .energies_of_source(&source, ratio, beside)
            .map_err(|error| (plain, error.to_string()))?;
        if let Some(reason) = energies.refusal.take() {
            return Err((Some([energies.mean, energies.spread]), reason));
        }
        energies.orbits_at = orbits_at;
        Ok(if crossover::has_shape_of_bend(row) {
            energies.with_shape_of_soft_mode()
        } else {
            energies
        })
    }
}

const BOUND: &str = "that side is a well. A reactant that is bound in it reacts from single \
                     levels, and then no energy has to be left out. Give the reactants in \
                     [rate_constant] or as reactant_level_hartree";
const OTHER_MODE: &str =
    "the rate is integrated over a mode across the orbit, and the energies of \
                          the harmonic mode are not those of that rate";

enum Found {
    /// With what the bar of the level changes, and whether the potential beside
    /// the barrier is known.
    Cut(Energies, f64, bool),
    /// Mean and spread of the rate where they are known, and why it is not cut.
    Plain(Option<[f64; 2]>, String),
}

/// An uncertainty of `kT` in the level is one of a factor e in every rate from
/// the reactants, and the energies near the level mean nothing then.
fn known(level: &Level, kelvin: f64) -> Result<(), String> {
    let bar = level.bar.ok_or_else(|| level.unknown())?;
    if bar < super::KB_DEFAULT * kelvin {
        return Ok(());
    }
    if level.free_rotations.is_some() {
        return Err(format!(
            "that level is only known to {:.0} cm^-1 where the parts are separate, which is more \
             than kT",
            bar * HARTREE_TO_WAVENUMBER
        ));
    }
    Err(format!(
        "the lowest level of the reactants is only known to {:.0} cm^-1, because the energy of \
         the surface still changes that much when the reactants move farther apart. A surface may \
         not hold as far out as rate_constant.separation_angstrom puts them",
        bar * HARTREE_TO_WAVENUMBER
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
        _ => Err(OTHER_MODE),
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

/// Why no energies are read against a level.
struct Unread {
    reason: String,
    /// The barrier on a level that lies too little below its top, or above it.
    close: Option<Threshold>,
}

impl From<SiError> for Unread {
    fn from(error: SiError) -> Self {
        Self {
            reason: error.to_string(),
            close: None,
        }
    }
}

fn against<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    level: &Level,
    beta_c: f64,
) -> Result<(Threshold, Vec<f64>), Unread> {
    let modes = saddle_modes(pes, system.x_ts, system.masses, system_motion(system)?)?;
    let rotations = if system.molecule && !system.periodic {
        system.x_ts.len().saturating_sub(modes.values.len() + 3)
    } else {
        0
    };
    let threshold = Threshold {
        beta_c,
        barrier: system.e_ts - level.energy,
        frequencies: (modes.values.iter())
            .filter(|curvature| **curvature > 0.0)
            .map(|curvature| curvature.sqrt())
            .collect(),
        half_rotations: 0.5 * level.free_rotations.unwrap_or(rotations as f64),
    };
    let depth = threshold.top() * beta_c;
    if depth > 2.0 * PI {
        let along = modes
            .mode
            .iter()
            .zip(system.masses)
            .map(|(v, m)| v * m.sqrt());
        Ok((threshold, along.collect()))
    } else {
        let cm = |energy: f64| energy / beta_c * HARTREE_TO_WAVENUMBER;
        Err(Unread {
            reason: format!(
                "the saddle does not lie one quantum of the crossover, {:.0} cm^-1, above the \
                 lowest level at which anything can react. It lies {:.0} cm^-1 {} it",
                cm(2.0 * PI),
                cm(depth.abs()),
                if depth < 0.0 { "below" } else { "above" }
            ),
            close: Some(threshold),
        })
    }
}

/// The part of the rate over a parabola from energies more than `depth` in `kT_c` below its
/// top, at `ratio` times the crossover temperature. Below the top the transmission counts as
/// `e^(E/kT_c)`, so the part is a little too large.
fn part_below(depth: f64, ratio: f64) -> f64 {
    let rest = 1.0 - 1.0 / ratio;
    (-rest * depth).exp() * (PI / ratio).sin() / (PI * rest)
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

/// A rate against a level less than a quantum of the crossover below the top of the barrier,
/// or above it.
struct NearTop {
    /// Mean energy and spread of the rate, where they are known.
    plain: Option<[f64; 2]>,
    /// How far the level lies below the top, over `kT_c`.
    depth: f64,
}

impl NearTop {
    /// The part of the rate from below the level, for a normal distribution of the energies.
    /// `None` where that is most of it or not known.
    fn part_below(&self, ratio: f64, over_bend: bool) -> Option<f64> {
        let [mean, spread] = self.plain?;
        let of_bend = if over_bend { BEND_LOWERS } else { 0.0 };
        let mut part = -ln_share(mean / spread - of_bend).ok()?.exp_m1();
        if ratio >= WARM {
            // Most of a warm rate is from above the top, and what lies below falls slowly.
            let of_parabola = if self.depth > 0.0 {
                part_below(self.depth, ratio)
            } else {
                1.0
            };
            part = part.max(of_parabola);
        }
        (part < 0.5).then_some(part)
    }
}

/// A rate that keeps the energies below the level, for `reason`. `plain` is the
/// mean energy and the spread of the plain rate. How much too high it is cannot be
/// said for a level without a bar, nor `near_top` where most of the rate lies below the
/// level or nobody knows how much, and the row is uncertain then.
fn leave(
    row: &mut RateRecord,
    summary: &mut LevelSummary,
    plain: Option<[f64; 2]>,
    near_top: Option<NearTop>,
    reason: &str,
) {
    summary.refusal = Some(reason.to_string());
    let plain = plain.or(near_top.as_ref().and_then(|near| near.plain));
    if let Some([mean, spread]) = plain {
        summary.mean_energy_hartree = Some(mean);
        summary.spread_hartree = Some(spread);
    }
    let warm = plain.is_some_and(|[mean, spread]| spread > 0.0 && mean >= UNTOUCHED * spread);
    let from_path = summary.from_path;
    let ratio = (row.uniform.as_ref().map(|own| own.temperature_ratio))
        .or_else(|| orbit_of(row).0.map(|own| 1.0 / own.ratio));
    let nothing_known = plain.is_none() && ratio.is_some_and(|ratio| ratio >= WARM);
    let over_bend = matches!(
        row.recommended.as_ref().map(|best| best.formula),
        Some(Formula::BendIntegrated | Formula::UniformBendIntegrated)
    );
    let below = near_top
        .zip(ratio)
        .map(|(near, ratio)| near.part_below(ratio, over_bend));
    let unknown = below == Some(None);
    let quiet = match below {
        Some(part) => part.is_some_and(|part| part < UNSEEN),
        None => warm || nothing_known || ratio.is_none(),
    };
    if quiet {
        return;
    }
    // An estimate for a normal distribution of the energies.
    let too_high = match below {
        Some(part) => part.map(|part| -(-part).ln_1p()),
        None => plain
            .filter(|[_, spread]| from_path && *spread > 0.0)
            .and_then(|[mean, spread]| ln_share(mean / spread).ok())
            .map(f64::abs),
    };
    let bar = row.recommended.as_mut().and_then(|best| best.bar.as_mut());
    let bar = match (too_high, bar) {
        (Some(share), Some(bar)) => {
            *bar += share;
            summary.bar.orbits = Some(share);
            format!("the bar has {share:.2} for it, an estimate")
        }
        _ => "the bar does not contain it".to_string(),
    };
    let of_plain = plain.map_or(String::new(), |[mean, _]| {
        let kind = if ratio.is_some_and(|ratio| ratio >= 1.0) {
            "uniform"
        } else {
            "plain"
        };
        format!(
            ". The mean energy of the {kind} rate lies {:.0} cm^-1 {} that level",
            mean.abs() * HARTREE_TO_WAVENUMBER,
            if mean < 0.0 { "below" } else { "above" }
        )
    });
    let mut warning = format!(
        "energies below {} were not taken out of this rate: {reason}. It can be too high for \
         that, and {bar}{of_plain}",
        name(from_path)
    );
    if summary.level_bar_hartree.is_none() || unknown {
        warning = format!("this rate is uncertain: {warning}");
        if row.status == "ok" {
            row.status = UNCERTAIN;
        }
    }
    warn(row, warning);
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
                "only energies from {} up count here, each with the factor that its wave has \
                 beside the barrier. Together this moves the {} rate by {:.2}. That one was the \
                 choice because {}",
                name(summary.from_path),
                best.formula.name(),
                energies.shift,
                best.reason
            );
        }
        summary.cut_from = Some(best.formula);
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
