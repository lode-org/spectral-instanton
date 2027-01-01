//! What the softest direction across the orbit does to the rate of a row, see
//! [`crate::bend::single`].

use super::crossover::{self, Formula, Recommendation, UniformCalls};
use super::{surface_takes_bend, RateRecord, RateRoute, WorkflowConfig, UNCERTAIN};
use crate::bend::single::{along_softest, Along, Look, Own, CLOSE};
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::loose_modes::{LooseModes, Missing};
use crate::step_error::Orbit;
use crate::Pes;

use serde::Serialize;
use std::f64::consts::PI;
use std::fmt::Write as _;

/// Part of the change that the bar of an integrated rate gets. On models with an
/// exact rate the integral was off by less than that.
const OF_INTEGRATED: f64 = 0.25;
/// Size of the change from which it gets all of that part. The error of the integral falls
/// faster than the size.
const ALL_FROM: f64 = 4.0;
/// Multiple of the change that the bar gets where the rate goes without it.
const OF_LEFT_OUT: f64 = 1.5;
/// Largest change that a rate without the integral is `ok` with.
const LARGEST_LEFT_OUT: f64 = 0.5;

/// The softest direction across the orbit. Only the calls are set where it is one of a
/// pair of equal modes.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SoftDirection {
    /// Its eigenvalue over that of the softest vibration of the saddle.
    pub ratio: Option<f64>,
    /// The same for the next motion that goes across the path in another direction. With
    /// `integrates_second` it is the one that is integrated.
    pub second_ratio: Option<f64>,
    /// How far the other directions that were looked at move `ln κ` together. It is not in
    /// the rate.
    pub other_shift: Option<f64>,
    /// Whether the integral is over the direction of `second_ratio`, because the softer ones
    /// do not need it.
    pub integrates_second: bool,
    /// How far the integral over the direction moves `ln κ`. Without
    /// `integrated` it is an estimate from a few places. With `integrates_second` the
    /// direction is the one of `second_ratio`.
    pub shift: Option<f64>,
    /// Part of `shift` that the action along the direction has. The rest is that of
    /// the determinant of the other motions.
    pub shift_of_action: Option<f64>,
    /// Whether the direction of `shift` turns like an internal rotation. It has no
    /// integral then, and `shift` is the largest change that the full turn can make.
    pub turns: bool,
    /// The same for one of the directions of `other_shift`.
    pub other_turns: bool,
    /// What the bar of the row has for the direction.
    pub bar: Option<f64>,
    /// Part of `bar` for what the motion along the direction does to the size of the
    /// orbit. The bar of the uniform rate has that of a harmonic motion already. Beside
    /// it this is only what the integral adds beyond a quarter of the shift.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub back_action: Option<f64>,
    /// What the other soft vibrations of the saddle do. It is a part of `bar` beside a plain
    /// rate. Beside the uniform rate `recommended.bar` has it in place of
    /// `uniform.bar.soft_modes`. `null` also where they have no size.
    pub other_vibrations: Option<f64>,
    /// Part of `bar` for energies along the direction that do not fit the gradients.
    pub energies: Option<f64>,
    /// Whether `recommended` holds the integral.
    pub integrated: bool,
    pub evaluations: UniformCalls,
    /// Why there is no integral although the direction may need one.
    pub refusal: Option<String>,
    /// Gradient at the saddle of the coordinate that the integral is over, Cartesian, in
    /// the order and the frame of the saddle and of any length. Only with `integrated`. A
    /// rule for the vibrations of the saddle leaves this one out, or it counts twice.
    #[serde(skip)]
    pub integrated_along: Option<Vec<f64>>,
    #[serde(skip)]
    found: Option<Along>,
    /// The size of the other soft vibrations of the saddle beside the integral.
    #[serde(skip)]
    others: Option<Result<f64, String>>,
    /// One of them has no size.
    #[serde(skip)]
    unheld: bool,
    /// The key of the input keeps the direction from being integrated.
    #[serde(skip)]
    switched_off: bool,
}

/// `None` where the direction is not looked at, and else whether it may be
/// integrated. With `[surrogate]` the look would ask the true surface.
pub(super) fn asked(config: &WorkflowConfig) -> Option<bool> {
    let default = config.route == RateRoute::Chirped
        && config.internal_rotation.is_none()
        && config.surrogate.is_none()
        && config.anharmonic.is_none();
    let asked = config.direction_integral;
    let looks = surface_takes_bend(&config.pes) && (default || asked == Some(true));
    looks.then(|| asked.unwrap_or(true))
}

pub(super) fn validate(config: &WorkflowConfig) -> Result<(), SiError> {
    if config.direction_integral != Some(true) {
        return Ok(());
    }
    let reason = if !surface_takes_bend(&config.pes) {
        "direction_integral needs a cbe, rgpot or potlibc surface"
    } else if config.internal_rotation.is_some() {
        "internal_rotation and direction_integral cannot be combined"
    } else if config.anharmonic.is_some() {
        "[anharmonic] and direction_integral cannot be combined: the first order has the direction \
         already"
    } else {
        return Ok(());
    };
    Err(SiError::value(reason))
}

/// A row that is not `ok` for another reason keeps that status with the integral, and
/// the places cost more than the rest of the row.
pub(super) fn is_settled_without(config: &WorkflowConfig, row: &RateRecord) -> bool {
    let mut other = row.clone();
    crossover::settle(config, &mut other);
    other.status != "ok"
}

/// Say why no place along the direction was taken.
pub(super) fn withhold(found: &mut Along) {
    let reason = "the row is uncertain for another reason that the integral does not remove";
    found.refusal = Some(reason.to_string());
}

/// Whether the row has the uniform rate and no plain one, below the crossover. It is
/// `ok` only where the direction was measured.
pub(super) fn is_uniform_alone(row: &RateRecord) -> bool {
    let formula = row.recommended.as_ref().map(|best| best.formula);
    formula == Some(Formula::Uniform) && uniform_was_alone(row)
}

/// The same with a direction in the rate or without.
fn uniform_was_alone(row: &RateRecord) -> bool {
    row.ln_kappa.is_none()
        && (row.uniform.as_ref()).is_some_and(|uniform| uniform.temperature_ratio < 1.0)
}

/// The direction of a row on the orbit that the search of its temperature found.
pub(super) fn of_row<P: Pes>(
    (config, row): (&WorkflowConfig, &RateRecord),
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: Option<&(Orbit, f64)>,
    saddle: &mut Option<Vec<f64>>,
) -> Result<Option<Along>, SiError> {
    let (orbit, from_saddle) =
        orbit.ok_or_else(|| SiError::runtime("the search found no orbit at this temperature"))?;
    // The bar of a uniform rate alone is not known to have that jump.
    let (own, from_saddle) = if is_uniform_alone(row) {
        (Own::Refused, 0.0)
    } else {
        (Own::Rated, *from_saddle)
    };
    let measures = asked(config) == Some(true);
    let withheld = measures && is_settled_without(config, row);
    let look = if measures && !withheld {
        Look::Places
    } else {
        Look::Ratio
    };
    let mut found = along_softest(pes, system, beta, (orbit, from_saddle), saddle, (own, look))?;
    if let Some(found) = found.as_mut().filter(|_| withheld) {
        withhold(found);
    }
    Ok(found)
}

impl SoftDirection {
    /// `None` where nothing was asked of the surface.
    pub(super) fn new(
        found: Result<Option<Along>, SiError>,
        evaluations: UniformCalls,
        measures: bool,
    ) -> Option<Self> {
        let found = match found {
            Ok(Some(found)) => found,
            Ok(None) => {
                let asked = evaluations.forces + evaluations.hvps > 0
                    || evaluations.hessians.is_some_and(|count| count > 0);
                return asked.then(|| Self {
                    evaluations,
                    ..Self::default()
                });
            }
            Err(error) => {
                return Some(Self {
                    evaluations,
                    refusal: Some(error.to_string()),
                    ..Self::default()
                })
            }
        };
        Some(Self {
            ratio: Some(found.ratio),
            second_ratio: found.second,
            integrates_second: found.of_next,
            other_shift: found.beside.as_ref().and_then(|beside| beside.shift),
            shift: found.shift.map(|shift| shift.whole),
            shift_of_action: found.shift.map(|shift| shift.action),
            turns: found.turns,
            other_turns: found.beside.as_ref().is_some_and(|beside| beside.turns),
            energies: (found.shift).map(|_| {
                let beside = found.beside.as_ref().map_or(0.0, |beside| beside.energies);
                found.energies + beside
            }),
            evaluations,
            refusal: found.refusal.clone(),
            found: Some(found),
            switched_off: !measures,
            ..Self::default()
        })
    }

    /// Add the `calls` of [`measure_others`], and take its result back where the surface
    /// has failed in them.
    pub(super) fn count_others(&mut self, measured: Result<(), SiError>, calls: UniformCalls) {
        self.evaluations.add(calls);
        if let (Err(error), Some(others)) = (measured, &mut self.others) {
            *others = Err(error.to_string());
            self.unheld = true;
        }
    }
}

/// Numerical error of the integral that the recommended rate holds.
pub(super) fn numerical(row: &RateRecord) -> f64 {
    let own = row.soft_direction.as_ref().filter(|own| own.integrated);
    let found = own.and_then(|own| own.found.as_ref());
    found.map_or(0.0, |found| found.error.unwrap_or(0.0) + found.energies)
}

/// Whether another direction across the path is softer than the integrated one or nearly as
/// soft. The integral says nothing of it, so the row keeps the checks that it had without.
pub(super) fn is_beside_another(row: &RateRecord) -> bool {
    let own = row.soft_direction.as_ref().filter(|own| own.integrated);
    own.is_some_and(|own| {
        let ratios = own.ratio.zip(own.second_ratio);
        own.integrates_second || ratios.is_some_and(|(ratio, second)| second < CLOSE * ratio)
    })
}

/// Whether the rate of the row is one that the direction is harmonic in.
fn is_harmonic(row: &RateRecord) -> bool {
    let formula = row.recommended.as_ref().map(|best| best.formula);
    let plain =
        row.ln_kappa.is_some() && matches!(formula, None | Some(Formula::Plain | Formula::Uniform));
    crossover::over_soft_mode(row).is_none() && (plain || is_uniform_alone(row))
}

/// Whether the integral over the direction goes into the rate of the row.
fn takes_integral(row: &RateRecord, found: &Along) -> bool {
    found.integrated && !crossover::plain_is_wrong(row)
}

/// What the soft vibrations of the saddle do beside the direction that is or will be
/// integrated on top of the uniform rate. `None` where nothing says so.
pub(super) fn part_of_others(row: &RateRecord) -> Option<f64> {
    let own = row.soft_direction.as_ref()?;
    let formula = row.recommended.as_ref()?.formula;
    let found = own.found.as_ref()?;
    let taken = match formula {
        Formula::Uniform => is_harmonic(row) && takes_integral(row, found),
        Formula::UniformDirectionIntegrated => true,
        _ => false,
    };
    own.others
        .as_ref()?
        .as_ref()
        .ok()
        .filter(|_| taken)
        .copied()
}

/// Measure what the vibrations of the saddle beside an integrated direction do, for the
/// bar of the rate.
pub(super) fn measure_others<P: Pes>(
    row: &mut RateRecord,
    loose: Option<&Result<LooseModes, String>>,
    (pes, system): (&mut P, &ColdSystem<'_>),
    beta: f64,
) {
    let drop = row.components.action.map(|action| -action);
    let Some(own) = &mut row.soft_direction else {
        return;
    };
    let found = own.found.as_ref().filter(|found| found.integrated);
    let slope = found.and_then(|found| found.gradient.as_ref());
    own.others = loose.zip(slope).map(|(loose, slope)| {
        let loose = loose.as_ref().map_err(String::clone)?;
        let found = loose.measured_beside(pes, system, beta, slope, drop);
        own.unheld = matches!(found, Err(Missing::Size(_)));
        found.map_err(|(Missing::Size(why) | Missing::Other(why))| why)
    });
}

/// Put the direction into the recommendation of a row that is settled otherwise.
/// A plain rate alone has its bar in `stopping_bar`, see [`charge`].
pub(super) fn apply(row: &mut RateRecord) {
    let Some(mut own) = row.soft_direction.take() else {
        return;
    };
    (own.integrated, own.integrated_along) = (false, None);
    (own.bar, own.back_action, own.other_vibrations) = (None, None, None);
    if let Some(found) = own.found.clone().filter(|_| is_harmonic(row)) {
        if takes_integral(row, &found) {
            integrate(row, &mut own, &found);
        } else {
            leave_out(row, &mut own, &found);
        }
        put_beside(row, &mut own, &found);
    }
    if let (None, Some(reason), true) = (&own.found, &own.refusal, is_harmonic(row)) {
        let text = format!(
            "this rate is uncertain: it takes every motion across the path as harmonic, and the \
             softest one could not be looked at: {reason}"
        );
        warn(row, text, true);
    }
    row.soft_direction = Some(own);
}

/// `h²/4A` of the uniform rate for this orbit alone, with the direction integrated.
/// The rate rises with the energy that the motions across the path take from the
/// orbit, and the orbit gives way to that. Neither the plain rate nor the integral
/// has it.
fn back_action(row: &RateRecord, over: f64, shift: f64) -> Option<f64> {
    let drop = row.components.action.map(|action| -action)?;
    let across = row.ln_kappa? + shift - drop - 0.5 * (4.0 * PI * drop / (over - 1.0).powi(2)).ln();
    Some(across * across / (4.0 * drop * over)).filter(|size| size.is_finite())
}

/// What the integral adds to `h²/4A` beside a uniform rate, beyond the `covered` part of
/// the bar. Beside a steep wall a shift of 15 in `ln κ` adds 11. The size of the push for
/// a harmonic motion is in the bar of the uniform rate.
fn grown_push(row: &RateRecord, over: f64, shift: f64, covered: f64) -> Option<f64> {
    let grown = match row.uniform.as_ref().and_then(|uniform| uniform.orbit) {
        Some([across, a]) => {
            // `ln κ` has `h` times `β/β_c - 1`.
            let more = shift / (over - 1.0);
            more * (2.0 * across + more) / (4.0 * a)
        }
        None => back_action(row, over, shift)?,
    };
    Some(grown - covered).filter(|beyond| *beyond > 0.0)
}

fn which(found: &Along) -> &'static str {
    if found.of_next {
        "a direction across the orbit that is stiffer than the softest one"
    } else {
        "the softest direction across the orbit"
    }
}

fn integrate(row: &mut RateRecord, own: &mut SoftDirection, found: &Along) {
    let Some(shift) = found.shift else {
        return;
    };
    let error = found.error.unwrap_or(0.0) + found.energies;
    let quarter = OF_INTEGRATED * shift.size();
    // Without the size of the other vibrations the whole quarter stands for them too.
    let knows_others = row.recommended.is_some() && matches!(own.others, Some(Ok(_)));
    let share = if knows_others {
        (shift.size() / ALL_FROM).min(1.0)
    } else {
        1.0
    };
    let mut bar = share * quarter + shift.spread + error;
    let mut reason = format!(
        "{} is integrated, because its motion is not harmonic. \
         That moves ln kappa by {:.2}: {:.2} for the action along it and {:.2} for the other \
         motions beside it",
        which(found),
        shift.whole,
        shift.action,
        shift.whole - shift.action
    );
    let best = match row.recommended.take() {
        Some(best) => {
            own.back_action = grown_push(row, found.over, shift.whole, quarter);
            bar += own.back_action.unwrap_or(0.0);
            let _ = write!(reason, ". The bar has {bar:.2} for that");
            if let Some(back) = own.back_action {
                let _ = write!(
                    reason,
                    ". Of this, {back:.2} is for what the motion does to the size of the orbit"
                );
            }
            match (&own.others, best.formula) {
                (Some(Ok(part)), Formula::Uniform) => {
                    own.other_vibrations = Some(*part);
                    let _ = write!(
                        reason,
                        ". For the soft vibrations of the saddle it has {part:.2}, without the \
                         share of the integrated direction"
                    );
                }
                (Some(Ok(part)), _) => {
                    own.other_vibrations = Some(*part);
                    bar += part;
                    let _ = write!(
                        reason,
                        ". It has {part:.2} more for the other soft vibrations of the saddle"
                    );
                }
                (Some(Err(why)), _) if own.unheld => {
                    let text = format!(
                        "this rate is uncertain: its bar does not contain what another soft \
                         vibration beside the integrated direction does, because {why}"
                    );
                    warn(row, text, true);
                }
                (Some(Err(why)), formula) if formula != Formula::Uniform => {
                    let text = format!(
                        "another soft vibration beside the integrated direction is too \
                         anharmonic for its part of the bar, and the bar does not contain it: \
                         {why}"
                    );
                    warn(row, text, false);
                }
                _ => {}
            }
            let _ = write!(reason, ". The rate that it moves: {}", best.reason);
            Recommendation {
                formula: match best.formula {
                    Formula::Uniform => Formula::UniformDirectionIntegrated,
                    _ => Formula::DirectionIntegrated,
                },
                ln_kappa: best.ln_kappa + shift.whole,
                bar: best.bar.map(|own| own + bar),
                reason,
                numerical: best.numerical + error,
                ..best
            }
        }
        None => {
            let Some(ln_kappa) = row.ln_kappa else {
                return;
            };
            own.back_action = back_action(row, found.over, shift.whole);
            let back = own.back_action.unwrap_or(0.0);
            bar += back;
            let _ = write!(
                reason,
                ". The bar has {bar:.2} for that. Of this, {back:.2} is for what the motion does to \
                 the size of the orbit, which is in the error and not in the rate"
            );
            let known = row.stopping_bar.products_failure.is_none();
            Recommendation {
                formula: Formula::DirectionIntegrated,
                ln_kappa: ln_kappa + shift.whole,
                bar: row
                    .stopping_bar
                    .total
                    .filter(|_| known)
                    .map(|own| own + bar),
                reason,
                zero_point_push: 0.0,
                numerical: row.stopping_bar.total.unwrap_or(0.0) + error,
            }
        }
    };
    own.bar = Some(bar);
    own.integrated = true;
    own.integrated_along.clone_from(&found.gradient);
    row.recommended = Some(best);
}

fn leave_out(row: &mut RateRecord, own: &mut SoftDirection, found: &Along) {
    let size = found.shift.map(|shift| shift.size());
    own.bar = size.map(|size| OF_LEFT_OUT * size + found.energies);
    let mut allowed = LARGEST_LEFT_OUT;
    if let Some(best) = &mut row.recommended {
        allowed = allowed.max(best.bar.unwrap_or(0.0));
        if let Some((bar, part)) = best.bar.as_mut().zip(own.bar) {
            *bar += part;
        }
    }
    let why = if own.switched_off {
        "direction_integral = false keeps it from being integrated, and nothing measures what it \
         does"
            .to_string()
    } else if let Some(reason) = &found.refusal {
        format!("it is not integrated: {reason}")
    } else if found.integrated {
        "it is not integrated, because the plain rate that the integral starts from does not follow \
         the orbits farther below the crossover temperature"
            .to_string()
    } else {
        String::new()
    };
    let ratio = found
        .second
        .filter(|_| found.of_next)
        .unwrap_or(found.ratio);
    let stiffness = if ratio > 0.0 {
        format!("{ratio:.2} of that of the softest vibration of the saddle")
    } else {
        "not above zero".to_string()
    };
    let what = format!(
        "{} is taken as harmonic. Its eigenvalue is {stiffness}",
        which(found)
    );
    let part = own.bar.map_or(String::new(), |bar| {
        format!(". The bar has {bar:.2} for what it does to ln kappa")
    });
    let unfinished = is_uniform_alone(row) && found.refusal.is_some();
    let uncertain = found.ridge || unfinished || size.is_none_or(|size| size > allowed);
    let text = match (uncertain, why.is_empty()) {
        (true, _) => format!("this rate is uncertain: {what}, and {why}{part}"),
        (false, false) => format!("{what}, and {why}{part}"),
        (false, true) => {
            if let Some(best) = &mut row.recommended {
                let _ = write!(best.reason, ". Also, {what}{part}");
            }
            return;
        }
    };
    warn(row, text, uncertain);
}

/// The directions beside the one of the integral that were looked at, which stay harmonic.
fn put_beside(row: &mut RateRecord, own: &mut SoftDirection, found: &Along) {
    let Some(beside) = &found.beside else {
        return;
    };
    let size = beside.size;
    let part = size.map(|size| OF_LEFT_OUT * size + beside.energies);
    let mut allowed = LARGEST_LEFT_OUT;
    if let Some(bar) = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut()) {
        allowed = allowed.max(*bar);
        *bar += part.unwrap_or(0.0);
    }
    if let Some(part) = part {
        own.bar = Some(own.bar.unwrap_or(0.0) + part);
    }
    let unfinished = uniform_was_alone(row) && beside.refusal.is_some();
    let uncertain =
        beside.both || beside.ridge || unfinished || size.is_none_or(|size| size > allowed);
    let what = match (found.of_next, beside.count) {
        (true, 1) => "the softest direction across the orbit is taken as harmonic, beside the \
                      integrated one, which is stiffer"
            .to_string(),
        (true, count) => format!(
            "the {count} softest directions across the orbit are taken as harmonic, beside the \
             integrated one, which is stiffer"
        ),
        (false, 1) => "the next direction across the orbit is taken as harmonic".to_string(),
        (false, count) => {
            format!("the next {count} directions across the orbit are taken as harmonic")
        }
    };
    let why = if beside.both {
        ", and both need an integral".to_string()
    } else {
        let reason = beside.refusal.as_ref();
        reason.map_or(String::new(), |reason| {
            format!(", and it is not integrated: {reason}")
        })
    };
    let part = part.map_or(String::new(), |part| {
        format!(". The bar has {part:.2} for what that does to ln kappa")
    });
    if uncertain {
        let text = format!("this rate is uncertain: {what}{why}{part}");
        warn(row, text, true);
    } else if !why.is_empty() {
        warn(row, format!("{what}{why}{part}"), false);
    } else if let Some(best) = &mut row.recommended {
        let _ = write!(best.reason, ". Also, {what}{part}");
    }
}

fn warn(row: &mut RateRecord, text: String, uncertain: bool) {
    row.warning = Some(match row.warning.take() {
        Some(other) => format!("{text}. {other}"),
        None => text,
    });
    if uncertain && row.status == "ok" {
        row.status = UNCERTAIN;
    }
}

/// The part of a direction that is left out in the bar of a plain rate without a
/// recommendation. Only once for a row.
pub(super) fn charge(row: &mut RateRecord) {
    let own = row.soft_direction.as_ref().filter(|own| !own.integrated);
    let part = own.and_then(|own| own.bar);
    if let (None, Some(part)) = (&row.recommended, part) {
        row.stopping_bar.soft_direction = Some(part);
        row.stopping_bar.total = row.stopping_bar.total.map(|total| total + part);
    }
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::*;
    use crate::bend::single::{Beside, Change};

    const PLAIN: f64 = 12.0;
    const OWN: f64 = 0.01;

    fn found(integrated: bool, whole: f64, action: f64) -> Along {
        Along {
            ratio: 0.1,
            second: None,
            over: 2.0,
            shift: Some(Change {
                whole,
                action,
                spread: 0.02,
            }),
            error: integrated.then_some(0.03),
            energies: 0.0,
            integrated,
            refusal: None,
            ridge: false,
            turns: false,
            beside: None,
            of_next: false,
            gradient: integrated.then(|| vec![1.0, 0.0, 0.0]),
        }
    }

    #[test]
    fn a_learned_run_does_not_look_at_the_direction() {
        let config = |table: &str| -> WorkflowConfig {
            toml::from_str(&format!(
                "temperatures = [300.0]\n[system]\nname = \"h\"\nmolecule = true\n\
                 [pes]\nkind = \"cbe\"\nlibrary = \"libcbe.so\"\n{table}"
            ))
            .expect("config")
        };
        assert_eq!(asked(&config("")), Some(true));
        let learned = config("[surrogate]\nlibrary = \"libgpridge.so\"");
        assert_eq!(asked(&learned), None);
    }

    fn with(found: Along, recommended: Option<f64>) -> RateRecord {
        let mut row = row(PLAIN, 0.0);
        row.bend = None;
        row.stopping_bar.total = Some(OWN);
        row.components.action = Some(-8.0);
        row.recommended = recommended.map(|bar| Recommendation {
            formula: Formula::Uniform,
            ln_kappa: 11.5,
            bar: Some(bar),
            reason: "near the crossover".to_string(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        row.soft_direction = SoftDirection::new(Ok(Some(found)), UniformCalls::default(), true);
        apply(&mut row);
        charge(&mut row);
        row
    }

    fn near(value: Option<f64>, right: f64) -> bool {
        value.is_some_and(|value| (value - right).abs() < 1e-12)
    }

    #[test]
    fn an_integral_moves_the_rate_and_both_of_its_parts_are_in_the_bar() {
        // The parts have opposite signs, and a quarter of their sizes is 0.2.
        let part = 0.25 * (0.5 + 0.3) + 0.02 + 0.03;
        let beside = with(found(true, -0.2, -0.5), Some(0.4));
        let best = beside.recommended.as_ref().expect("a rate");
        assert_eq!(best.formula, Formula::UniformDirectionIntegrated);
        assert!(near(Some(best.ln_kappa), 11.3));
        assert!(near(best.bar, 0.4 + part), "{:?}", best.bar);
        assert!(best.reason.contains("near the crossover"));
        assert_eq!(beside.stopping_bar.soft_direction, None);

        let alone = with(found(true, -0.2, -0.5), None);
        let own = alone.soft_direction.as_ref().expect("the direction");
        let across = 12.0 - 0.2 - 8.0 - 0.5 * (4.0 * PI * 8.0_f64).ln();
        let back = across * across / (4.0 * 8.0 * 2.0);
        assert!(near(own.back_action, back), "{:?} {back}", own.back_action);
        let best = alone.recommended.as_ref().expect("a rate");
        assert_eq!(best.formula, Formula::DirectionIntegrated);
        assert!(near(Some(best.ln_kappa), PLAIN - 0.2));
        assert!(near(best.bar, OWN + part + back), "{:?}", best.bar);
        assert_eq!((alone.status, alone.ln_kappa), ("ok", Some(PLAIN)));
        assert_eq!(own.integrated_along, Some(vec![1.0, 0.0, 0.0]));
        assert!(near(alone.stopping_bar.total, OWN));
        let given = crossover::best(&alone).expect("a rate");
        assert!(near(Some(given.ln_kappa), PLAIN - 0.2) && near(given.numerical, OWN + 0.03));
    }

    #[test]
    fn beside_a_uniform_rate_the_bar_has_what_a_large_shift_adds_to_the_size_of_the_orbit() {
        // With `h = 1`, `A = 6` and `β` half above that of the crossover, shifts of -2
        // and -6 make `h` -3 and -11. That adds 1/3 and 5 to `h²/4A`.
        for (shift, added, status) in [(-2.0, None, "ok"), (-6.0, Some(5.0 - 1.5), UNCERTAIN)] {
            let mut row = with(found(false, 0.0, 0.0), Some(0.4));
            row.uniform = Some(crossover::UniformSummary {
                temperature_ratio: 0.5,
                ln_kappa: Some(11.5),
                orbit: Some([1.0, 6.0]),
                ..Default::default()
            });
            let found = Along {
                error: Some(0.0),
                over: 1.5,
                ..self::found(true, shift, shift)
            };
            row.soft_direction = SoftDirection::new(Ok(Some(found)), UniformCalls::default(), true);
            apply(&mut row);
            crossover::mark_wide_bars(std::slice::from_mut(&mut row));
            let own = row.soft_direction.as_ref().expect("the direction");
            assert_eq!(own.back_action, added, "{shift}");
            let best = row.recommended.as_ref().expect("a rate");
            let part = 0.25 * f64::abs(shift) + 0.02 + added.unwrap_or(0.0);
            assert!(near(best.bar, 0.4 + part), "{:?}", best.bar);
            assert_eq!(best.reason.contains("size of the orbit"), added.is_some());
            assert_eq!(row.status, status, "{shift}");
        }
    }

    #[test]
    fn a_plain_rate_with_the_integral_has_the_other_soft_vibrations_in_its_bar() {
        // The size of 0.8 is a fifth of the one that gets the whole quarter.
        let (all, less) = (0.25 * 0.8 + 0.02 + 0.03, 0.05 * 0.8 + 0.02 + 0.03);
        let none = || Some(Err("a mode falls without end".to_string()));
        for (formula, others, unheld, own_bar, known) in [
            (Formula::Plain, Some(Ok(0.7)), false, less + 0.7, Some(0.7)),
            (Formula::Plain, none(), false, all, None),
            (Formula::Plain, none(), true, all, None),
            (Formula::Plain, None, false, all, None),
            (Formula::Uniform, Some(Ok(0.7)), false, less, Some(0.7)),
            (Formula::Uniform, none(), false, all, None),
            (Formula::Uniform, none(), true, all, None),
        ] {
            let mut row = with(found(false, 0.0, 0.0), Some(0.4));
            row.recommended.as_mut().expect("a rate").formula = formula;
            let found = found(true, -0.2, -0.5);
            row.soft_direction = SoftDirection::new(Ok(Some(found)), UniformCalls::default(), true);
            let own = row.soft_direction.as_mut().expect("the direction");
            (own.others, own.unheld) = (others.clone(), unheld);
            apply(&mut row);
            let own = row.soft_direction.as_ref().expect("the direction");
            assert_eq!(own.other_vibrations, known);
            assert!(near(own.bar, own_bar), "{:?} {own_bar}", own.bar);
            let best = row.recommended.as_ref().expect("a rate");
            assert!(near(best.bar, 0.4 + own_bar));
            let says = |text: &String| text.contains("falls without end");
            let silent = others != none() || (formula == Formula::Uniform && !unheld);
            assert_eq!(row.warning.as_ref().is_some_and(says), !silent);
            assert_eq!(row.status, if unheld { UNCERTAIN } else { "ok" });
        }
    }

    #[test]
    fn a_uniform_rate_with_the_integral_has_the_soft_vibrations_without_the_direction() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [200.0]
                [system]
                name = "one direction"
                [pes]
                kind = "potlibc"
                surface = "any-size"
                library = "none.so"
            "#,
        )
        .expect("config");
        let lost = || Some(Err("a mode falls without end".to_string()));
        for (whole, others, bar) in [
            (-0.8, Some(Ok(0.1)), 0.1 + 0.05 * 0.8),
            (-0.8, lost(), 0.7 + 0.25 * 0.8),
            (-0.8, None, 0.7 + 0.25 * 0.8),
            (-2.0, Some(Ok(0.1)), 0.1 + 0.125 * 2.0),
            (-6.0, Some(Ok(0.1)), 0.1 + 0.25 * 6.0),
        ] {
            let mut row = with(found(false, 0.0, 0.0), Some(0.4));
            row.uniform = Some(crossover::UniformSummary {
                temperature_ratio: 0.5,
                ln_kappa: Some(11.5),
                bar: crossover::UniformBar {
                    total: Some(0.4),
                    ..Default::default()
                },
                soft_modes: Some(Ok(0.7)),
                // An orbit so large that the shift does not change its size.
                orbit: Some([1.0, 1e9]),
                ..Default::default()
            });
            let found = found(true, whole, whole);
            row.soft_direction = SoftDirection::new(Ok(Some(found)), UniformCalls::default(), true);
            row.soft_direction.as_mut().expect("the direction").others = others;
            crossover::settle(&config, &mut row);
            let best = row.recommended.as_ref().expect("a rate");
            assert_eq!(best.formula, Formula::UniformDirectionIntegrated);
            assert!(near(best.bar, 0.4 + 0.02 + 0.03 + bar), "{:?}", best.bar);
            // The uniform rate alone has the direction harmonic, so its own bar keeps it.
            let uniform = &row.uniform.as_ref().expect("the uniform rate").bar;
            assert!(near(uniform.soft_modes, 0.7) && near(uniform.total, 1.1));
        }
    }

    #[test]
    fn a_direction_that_is_left_out_is_in_the_bar_and_can_make_the_rate_uncertain() {
        // The third number is the bar without the direction.
        for (whole, action, bar, status) in [
            (-0.1, -0.25, None, "ok"),
            (-0.1, -0.3, Some(0.4), "ok"),
            (0.1, -0.4, None, UNCERTAIN),
            (0.1, -0.4, Some(0.4), UNCERTAIN),
            (0.1, -0.4, Some(1.0), "ok"),
        ] {
            let size = f64::abs(action) + f64::abs(whole - action);
            let row = with(found(false, whole, action), bar);
            assert_eq!(row.status, status, "{size} {bar:?}");
            assert_eq!(row.warning.is_some(), status == UNCERTAIN);
            let own = row.soft_direction.as_ref().expect("the direction");
            assert_eq!((own.integrated, &own.integrated_along), (false, &None));
            let part = 1.5 * size;
            match (&row.recommended, bar) {
                (Some(best), Some(bar)) => {
                    assert_eq!((best.ln_kappa, best.formula), (11.5, Formula::Uniform));
                    assert!(near(best.bar, bar + part));
                    assert!(near(row.stopping_bar.total, OWN));
                }
                (None, None) => assert!(near(row.stopping_bar.total, OWN + part)),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn energies_that_do_not_fit_are_in_the_bar_with_and_without_the_integral() {
        for integrated in [true, false] {
            let rate = |energies: f64| {
                let found = Along {
                    energies,
                    ..found(integrated, -0.1, -0.2)
                };
                let row = with(found, Some(0.4));
                let own = row.soft_direction.as_ref().expect("the direction");
                assert_eq!((own.energies, own.integrated), (Some(energies), integrated));
                let best = row.recommended.as_ref().expect("a rate");
                (own.bar, best.bar.expect("a bar"), numerical(&row))
            };
            let (own, bar, size) = rate(0.0);
            let (own_with, bar_with, size_with) = rate(0.07);
            assert!(near(own_with, own.expect("a bar") + 0.07));
            assert!(near(Some(bar_with), bar + 0.07));
            let counts = if integrated { 0.07 } else { 0.0 };
            assert!(near(Some(size_with), size + counts));
        }
    }

    #[test]
    fn a_row_that_is_uncertain_anyway_gets_no_places() {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [200.0]
                [system]
                name = "one direction"
                [pes]
                kind = "potlibc"
                surface = "any-size"
                library = "none.so"
            "#,
        )
        .expect("config");
        let mut row = row(PLAIN, 0.0);
        row.bend = None;
        assert!(!is_settled_without(&config, &row));
        row.stopping_bar.products_failure = Some("no products".to_string());
        assert!(is_settled_without(&config, &row));
        let mut found = found(false, 0.0, 0.0);
        withhold(&mut found);
        assert!(found.refusal.is_some());
    }

    #[test]
    fn a_ridge_beside_the_orbit_makes_every_rate_uncertain() {
        let small = found(false, -0.05, -0.1);
        for (ridge, status) in [(false, "ok"), (true, UNCERTAIN)] {
            let refusal = Some("the action goes over a ridge".to_string());
            let row = with(
                Along {
                    ridge,
                    refusal,
                    ..small.clone()
                },
                Some(0.4),
            );
            assert_eq!(row.status, status);
            assert!(near(row.recommended.and_then(|best| best.bar), 0.4 + 0.225));
        }
    }

    #[test]
    fn a_direction_of_unknown_size_makes_the_rate_uncertain_at_every_stiffness() {
        for ratio in [0.1, 0.9, 3.0] {
            let row = with(
                Along {
                    ratio,
                    shift: None,
                    refusal: Some("the ring was lost".to_string()),
                    ..found(false, 0.0, 0.0)
                },
                Some(0.4),
            );
            assert_eq!(row.status, UNCERTAIN);
            assert!(row
                .warning
                .is_some_and(|text| text.contains("the ring was lost")));
        }
    }

    /// The rate of [`with`], where the plain one was refused.
    fn alone(of_crossover: f64, found: Result<Option<Along>, SiError>) -> RateRecord {
        let mut row = with(self::found(false, 0.0, 0.0), Some(0.4));
        row.ln_kappa = None;
        row.uniform = Some(crossover::UniformSummary {
            temperature_ratio: of_crossover,
            ln_kappa: Some(11.5),
            ..Default::default()
        });
        assert_eq!(is_uniform_alone(&row), of_crossover < 1.0);
        row.soft_direction = SoftDirection::new(found, UniformCalls::default(), true);
        apply(&mut row);
        row
    }

    #[test]
    fn a_uniform_rate_alone_is_ok_only_where_its_direction_was_measured() {
        let lost = |integrated: bool| Along {
            refusal: Some("the ring ends".to_string()),
            ..found(integrated, 0.02, 0.01)
        };
        let error = || SiError::runtime("the search found no orbit");
        for (of_crossover, found, says) in [
            (0.6, Ok(Some(found(false, 0.02, 0.01))), None),
            (0.6, Ok(Some(lost(false))), Some("the ring ends")),
            (0.6, Err(error()), Some("the search found no orbit")),
            (0.6, Ok(None), None),
            (1.1, Err(error()), None),
        ] {
            let row = alone(of_crossover, found);
            assert_eq!(row.status, if says.is_some() { UNCERTAIN } else { "ok" });
            let warning = row.warning.unwrap_or_default();
            assert!(warning.contains(says.unwrap_or("")) && warning.is_empty() == says.is_none());
        }
        let row = alone(0.6, Ok(Some(found(true, -0.2, -0.5))));
        let best = row.recommended.expect("a rate");
        assert_eq!(
            (row.status, best.formula),
            ("ok", Formula::UniformDirectionIntegrated)
        );
        assert!(near(Some(best.ln_kappa), 11.3));
        assert!(
            near(best.bar, 0.4 + 0.25 * 0.8 + 0.02 + 0.03),
            "{:?}",
            best.bar
        );
    }

    #[test]
    fn a_second_direction_that_is_nearly_as_soft_is_in_the_bar_or_makes_the_rate_uncertain() {
        let small = Change {
            whole: 0.05,
            action: 0.1,
            spread: 0.0,
        };
        let large = Change {
            whole: 0.6,
            ..small
        };
        let ended = Some("the ring ends");
        for (shift, refusal, ridge, both, more, status) in [
            (Some(small), None, false, false, 1.5 * 0.15, "ok"),
            (Some(small), ended, false, false, 1.5 * 0.15, "ok"),
            (Some(small), None, true, false, 1.5 * 0.15, UNCERTAIN),
            (Some(small), None, false, true, 1.5 * 0.15, UNCERTAIN),
            (Some(large), ended, false, false, 1.5 * 0.6, "ok"),
            (None, ended, false, false, 0.0, UNCERTAIN),
        ] {
            let row = with(
                Along {
                    second: Some(0.12),
                    beside: Some(Beside {
                        count: 1,
                        shift: shift.map(|shift| shift.whole),
                        size: shift.map(Change::size),
                        refusal: refusal.map(str::to_string),
                        energies: 0.0,
                        ridge,
                        turns: refusal.is_some(),
                        both,
                    }),
                    ..found(true, -0.2, -0.5)
                },
                Some(0.4),
            );
            assert_eq!(row.status, status);
            assert!(is_beside_another(&row));
            let bar = 0.4 + 0.25 * 0.8 + 0.02 + 0.03 + more;
            assert!(near(row.recommended.and_then(|best| best.bar), bar));
            let own = row.soft_direction.expect("the direction");
            assert_eq!((own.turns, own.other_turns), (false, refusal.is_some()));
            assert_eq!(own.other_shift, shift.map(|shift| shift.whole));
        }
    }

    #[test]
    fn a_stiffer_direction_that_is_integrated_leaves_the_softer_ones_and_the_checks() {
        let row = with(
            Along {
                second: Some(0.5),
                beside: Some(Beside {
                    count: 2,
                    shift: Some(0.02),
                    size: Some(0.1),
                    refusal: None,
                    energies: 0.07,
                    ridge: false,
                    turns: false,
                    both: false,
                }),
                of_next: true,
                ..found(true, -0.2, -0.5)
            },
            Some(0.4),
        );
        assert_eq!((row.status, &row.warning), ("ok", &None));
        assert!(is_beside_another(&row));
        let best = row.recommended.expect("a rate");
        assert!(near(
            best.bar,
            0.4 + 0.25 * 0.8 + 0.02 + 0.03 + 1.5 * 0.1 + 0.07
        ));
        for text in ["stiffer than the softest one", "the 2 softest directions"] {
            assert!(best.reason.contains(text), "{}", best.reason);
        }
        let own = row.soft_direction.expect("it");
        assert_eq!((own.other_shift, own.energies), (Some(0.02), Some(0.07)));
    }

    #[test]
    fn a_plain_rate_whose_look_failed_is_uncertain() {
        for (found, status) in [
            (Err(SiError::runtime("the ring was lost")), UNCERTAIN),
            (Ok(None), "ok"),
        ] {
            let mut row = with(self::found(false, 0.0, 0.0), None);
            row.soft_direction = SoftDirection::new(found, UniformCalls::default(), true);
            apply(&mut row);
            assert_eq!(row.status, status);
            let warned = row
                .warning
                .is_some_and(|text| text.contains("the ring was lost"));
            assert_eq!(warned, status == UNCERTAIN);
        }
    }
}
