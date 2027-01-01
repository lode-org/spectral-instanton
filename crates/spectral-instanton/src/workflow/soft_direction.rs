//! What the softest direction across the orbit does to the rate of a row, see
//! [`crate::bend::single`].

use super::crossover::{self, Formula, Recommendation, UniformCalls};
use super::{surface_takes_bend, RateRecord, RateRoute, WorkflowConfig, UNCERTAIN};
use crate::bend::single::{along_softest, Along, Look, SOFT};
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::step_error::Orbit;
use crate::Pes;

use serde::Serialize;
use std::f64::consts::PI;
use std::fmt::Write as _;

/// Part of the change that the bar of an integrated rate gets. On models with an
/// exact rate the integral was off by less than that.
const OF_INTEGRATED: f64 = 0.25;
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
    /// How far the integral over the direction moves `ln κ`. Without
    /// `integrated` it is an estimate from a few places.
    pub shift: Option<f64>,
    /// Part of `shift` that the action along the direction has. The rest is that of
    /// the determinant of the other motions.
    pub shift_of_action: Option<f64>,
    /// What the bar of the row has for the direction.
    pub bar: Option<f64>,
    /// Part of `bar` for what the motion along the direction does to the size of the
    /// orbit. Only without the uniform rate, whose bar has it already.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub back_action: Option<f64>,
    /// Part of `bar` for energies along the direction that do not fit the gradients.
    pub energies: Option<f64>,
    /// Whether `recommended` holds the integral.
    pub integrated: bool,
    pub evaluations: UniformCalls,
    /// Why there is no integral although the direction may need one.
    pub refusal: Option<String>,
    #[serde(skip)]
    found: Option<Along>,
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

/// Say of a direction that is soft why no place along it was taken.
pub(super) fn withhold(found: &mut Along) {
    if found.ratio < SOFT {
        let reason = "the row is uncertain for another reason that the integral does not remove";
        found.refusal = Some(reason.to_string());
    }
}

/// Whether the row has the uniform rate and no plain one, below the crossover. The
/// integral starts from the plain rate, so such a row can only be told that it needs one.
pub(super) fn is_uniform_alone(row: &RateRecord) -> bool {
    let formula = row.recommended.as_ref().map(|best| best.formula);
    row.ln_kappa.is_none()
        && formula == Some(Formula::Uniform)
        && (row.uniform.as_ref()).is_some_and(|uniform| uniform.temperature_ratio < 1.0)
}

/// The direction of a row of [`is_uniform_alone`] on the orbit that its own search found.
pub(super) fn of_uniform_alone<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: Option<&Orbit>,
    saddle: &mut Option<Vec<f64>>,
) -> Result<Option<Along>, SiError> {
    let orbit =
        orbit.ok_or_else(|| SiError::runtime("the search found no orbit at this temperature"))?;
    let mut found = along_softest(
        pes,
        system,
        beta,
        (orbit, 0.0),
        saddle,
        Look::RatioOfRefused,
    )?;
    if let Some(found) = found.as_mut().filter(|found| found.ratio < SOFT) {
        let reason = "the plain rate that the integral starts from was refused";
        found.refusal = Some(reason.to_string());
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
            shift: found.shift.map(|shift| shift.whole),
            shift_of_action: found.shift.map(|shift| shift.action),
            energies: found.shift.map(|_| found.energies),
            evaluations,
            refusal: found.refusal.clone(),
            found: Some(found),
            switched_off: !measures,
            ..Self::default()
        })
    }
}

/// Numerical error of the integral that the recommended rate holds.
pub(super) fn numerical(row: &RateRecord) -> f64 {
    let own = row.soft_direction.as_ref().filter(|own| own.integrated);
    let found = own.and_then(|own| own.found.as_ref());
    found.map_or(0.0, |found| found.error.unwrap_or(0.0) + found.energies)
}

/// Whether the rate of the row is one that the direction is harmonic in.
fn is_harmonic(row: &RateRecord) -> bool {
    let formula = row.recommended.as_ref().map(|best| best.formula);
    let plain =
        row.ln_kappa.is_some() && matches!(formula, None | Some(Formula::Plain | Formula::Uniform));
    crossover::over_soft_mode(row).is_none() && (plain || is_uniform_alone(row))
}

/// Put the direction into the recommendation of a row that is settled otherwise.
/// A plain rate alone has its bar in `stopping_bar`, see [`charge`].
pub(super) fn apply(row: &mut RateRecord) {
    let Some(mut own) = row.soft_direction.take() else {
        return;
    };
    own.integrated = false;
    (own.bar, own.back_action) = (None, None);
    let soft = own.found.clone().filter(|found| found.ratio < SOFT);
    if let Some(found) = soft.filter(|_| is_harmonic(row)) {
        if found.integrated && !crossover::plain_is_wrong(row) {
            integrate(row, &mut own, &found);
        } else {
            leave_out(row, &mut own, &found);
        }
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
    let across = row.ln_kappa? + shift
        - drop
        - 0.5 * rgsafemath_core::ln_certified(4.0 * PI * drop / (over - 1.0).powi(2));
    Some(across * across / (4.0 * drop * over)).filter(|size| size.is_finite())
}

fn integrate(row: &mut RateRecord, own: &mut SoftDirection, found: &Along) {
    let (Some(shift), Some(ln_kappa)) = (found.shift, row.ln_kappa) else {
        return;
    };
    let error = found.error.unwrap_or(0.0) + found.energies;
    let mut bar = OF_INTEGRATED * shift.size() + shift.spread + error;
    let mut reason = format!(
        "the softest direction across the orbit is integrated, because its motion is not harmonic. \
         That moves ln kappa by {:.2}: {:.2} for the action along it and {:.2} for the other \
         motions beside it",
        shift.whole,
        shift.action,
        shift.whole - shift.action
    );
    let best = match row.recommended.take() {
        Some(best) => {
            let _ = write!(
                reason,
                ". The bar has {bar:.2} for that. The rate that it moves: {}",
                best.reason
            );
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
    let what = if found.ratio > 0.0 {
        format!(
            "one direction across the orbit is soft: its eigenvalue is {:.2} of that of the \
             softest vibration of the saddle",
            found.ratio
        )
    } else {
        "one direction across the orbit is soft: its eigenvalue is not above zero".to_string()
    };
    let part = own.bar.map_or(String::new(), |bar| {
        format!(". The bar has {bar:.2} for what it does to ln kappa")
    });
    let uncertain = found.ridge || size.is_none_or(|size| size > allowed);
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
    use crate::bend::single::Change;

    const PLAIN: f64 = 12.0;
    const OWN: f64 = 0.01;

    fn found(integrated: bool, whole: f64, action: f64) -> Along {
        Along {
            ratio: 0.1,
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
        assert!(near(alone.stopping_bar.total, OWN));
        let given = crossover::best(&alone).expect("a rate");
        assert!(near(Some(given.ln_kappa), PLAIN - 0.2) && near(given.numerical, OWN + 0.03));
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
        for (ratio, says) in [(0.29, true), (0.31, false)] {
            let mut found = Along {
                ratio,
                ..found(false, 0.0, 0.0)
            };
            withhold(&mut found);
            assert_eq!(found.refusal.is_some(), says);
        }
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
    fn a_direction_of_unknown_size_makes_the_rate_uncertain_only_where_it_is_soft() {
        for (ratio, status) in [(0.29, UNCERTAIN), (0.31, "ok")] {
            let row = with(
                Along {
                    ratio,
                    shift: None,
                    refusal: Some("the ring was lost".to_string()),
                    ..found(false, 0.0, 0.0)
                },
                Some(0.4),
            );
            assert_eq!(row.status, status);
            let warned = row
                .warning
                .is_some_and(|text| text.contains("the ring was lost"));
            assert_eq!(warned, status == UNCERTAIN);
        }
    }

    #[test]
    fn a_uniform_rate_alone_is_uncertain_where_its_direction_is_soft_or_not_known() {
        let lost = || SiError::runtime("the search found no orbit");
        let soft = |ratio| {
            Ok(Some(Along {
                ratio,
                shift: None,
                refusal: Some("the plain rate was refused".to_string()),
                ..found(false, 0.0, 0.0)
            }))
        };
        for (of_crossover, found, says) in [
            (0.6, soft(0.29), Some("the plain rate was refused")),
            (0.6, soft(0.31), None),
            (0.6, Err(lost()), Some("the search found no orbit")),
            (0.6, Ok(None), None),
            (1.1, Err(lost()), None),
        ] {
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
            assert_eq!(row.status, if says.is_some() { UNCERTAIN } else { "ok" });
            let warning = row.warning.unwrap_or_default();
            assert!(warning.contains(says.unwrap_or("")) && warning.is_empty() == says.is_none());
            assert!(near(row.recommended.and_then(|best| best.bar), 0.4));
        }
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
