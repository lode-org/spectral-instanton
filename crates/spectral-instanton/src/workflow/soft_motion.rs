//! The plain rate where one motion of the saddle is much softer than the others.
//!
//! The recommended rate is then the plain one with the change that
//! [`crate::soft_valley`] finds. What the other vibrations do by themselves is not in
//! it. Their first order at the saddle, less that of the reactants, goes to the bar.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{counted, Formula, UniformCalls};
use super::rate_constant::{relaxed_reactants, HARTREE_TO_WAVENUMBER};
use super::{
    anharmonic, effective_temperature, row_is_refused, Geometry, PesConfig, RateRecord,
    SurfaceSnapshot, TotalEvaluations, WorkflowConfig, WorkflowReport, UNCERTAIN,
};
use crate::cold::system_motion;
use crate::soft_valley::{Change, Modes, Quartic, Softest, Valley, Weighted};
use crate::spectral::ExternalMotion;
use crate::step_error::Orbit;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// Part of the change that the bar takes.
const PART: f64 = 0.1;
/// Largest first order of the other vibrations with which a rate is `ok`.
const LARGEST: f64 = 0.25;

/// The integral over the softest motion of the saddle.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SoftMotionSummary {
    /// Frequency of the motion at the saddle, and of the next vibration.
    pub frequency_cm1: f64,
    pub next_frequency_cm1: Option<f64>,
    /// Change of `ln κ` by it, which the recommended rate has and the plain one not.
    pub change: Option<f64>,
    /// Half the difference that free and fixed ends of the way make to it.
    pub ends: Option<f64>,
    /// First order of the other vibrations at the saddle, less that of the reactants.
    /// No rate contains it.
    pub other_vibrations: Option<f64>,
    /// The part of the reactants in it. `None` where the configuration names none.
    pub reactants: Option<f64>,
    /// What the change and the other vibrations add to the bar of `recommended`.
    pub bar: Option<f64>,
    /// Places of the orbit over which the change is averaged.
    pub places: Option<usize>,
    /// The softest vibrations where they are too close to each other for one of them to
    /// move the rate. The bar then has the sizes of their changes.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub close: Vec<CloseMotion>,
    pub evaluations: UniformCalls,
    /// Why there is no change. The recommended rate is then the plain one, and not `ok`.
    pub refusal: Option<String>,
}

/// One of several soft vibrations, with the others harmonic.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CloseMotion {
    pub frequency_cm1: f64,
    /// Change of `ln κ` by it alone. No rate contains it.
    pub change: Option<f64>,
    /// Whether the other soft vibrations were held at rest for it, because its way could
    /// not be followed with them relaxed.
    pub others_held: bool,
    /// Why it is not known.
    pub refusal: Option<String>,
}

/// What the rows of a run share.
enum Shared {
    Alone { valley: Valley, others: Quartic },
    Close(Vec<Ways>),
}

/// The ways of one of several soft vibrations.
struct Ways {
    relaxed: Result<Valley, SiError>,
    /// With the other soft ones at rest, made where a row needs it.
    held: Option<Result<Valley, SiError>>,
}

/// What a row gets from it.
enum Found {
    Alone(Change, f64),
    /// Each with whether the other soft ones were held.
    Close(Vec<(Result<Change, SiError>, bool)>),
}

/// Whether the recommended rate has the change.
pub(super) fn moved(row: &RateRecord) -> bool {
    (row.soft_motion.as_ref()).is_some_and(|soft| soft.bar.is_some() && soft.close.is_empty())
}

fn is_open(row: &RateRecord) -> bool {
    // The integral over a turn about a bond has the soft motion already.
    let turn = (row.internal_rotation.as_ref()).and_then(|turn| turn.integrated.ln_kappa);
    !row_is_refused(row.status, row.refusal.is_some())
        && turn.is_none()
        && (row.recommended.as_ref())
            .is_some_and(|best| best.formula == Formula::Plain && best.bar.is_some())
}

fn beta_of(config: &WorkflowConfig, row: &RateRecord) -> f64 {
    1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k))
}

/// Follow the soft motion of the saddle for every row that recommends the plain rate of
/// its orbit. `curvatures` are those of the saddle where they are known.
pub(super) fn measure<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    orbits: &[Option<Orbit>],
    curvatures: Option<&[f64]>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let Ok(motion @ ExternalMotion::Molecule { linear: false }) = system_motion(system) else {
        return;
    };
    if curvatures.is_some_and(|values| Softest::of(values).is_none()) {
        return;
    }
    let warmest = (report.results.iter().zip(orbits))
        .filter(|(row, orbit)| orbit.is_some() && is_open(row))
        .map(|(row, _)| beta_of(config, row))
        .fold(f64::INFINITY, f64::min);
    let mut saddle: Option<(Modes, Softest)> = None;
    let mut shared: Option<Result<Shared, SiError>> = None;
    for (row, orbit) in report.results.iter_mut().zip(orbits) {
        let Some(orbit) = orbit.as_ref().filter(|_| is_open(row)) else {
            continue;
        };
        let started = Instant::now();
        let beta = beta_of(config, row);
        let (found, evaluations) = counted(pes, monitor, |pes| {
            let mut surface = Weighted::new(pes, system.masses, motion);
            let rest = surface.place(system.x_ts);
            if saddle.is_none() {
                let modes = surface.modes(&rest)?;
                let Some(soft) = Softest::of(&modes.values) else {
                    return Ok(None);
                };
                // The integral over a bend has the pair, also where isotopes split it.
                if matches!(soft, Softest::Close(_)) && surface.is_split_pair(&rest)? {
                    return Ok(None);
                }
                saddle = Some((modes, soft));
            }
            let Some((modes, soft)) = &saddle else {
                return Ok(None);
            };
            let own = shared.get_or_insert_with(|| {
                if matches!(config.pes, PesConfig::Gpridge { .. }) {
                    return Err(SiError::runtime(
                        "the surface is a fit that holds next to the path only",
                    ));
                }
                Ok(match soft {
                    Softest::Alone(soft) => Shared::Alone {
                        valley: Valley::follow(&mut surface, &rest, modes, *soft, &[], warmest)?,
                        others: Quartic::of(&mut surface, &rest, modes, Some(*soft))?,
                    },
                    Softest::Close(motions) => Shared::Close(
                        (motions.iter())
                            .map(|soft| Ways {
                                relaxed: Valley::follow(
                                    &mut surface,
                                    &rest,
                                    modes,
                                    *soft,
                                    &[],
                                    warmest,
                                ),
                                held: None,
                            })
                            .collect(),
                    ),
                })
            });
            let own = own.as_mut().map_err(|error| error.clone())?;
            Ok(Some(match own {
                Shared::Alone { valley, others } => Found::Alone(
                    valley.change(&mut surface, beta, orbit)?,
                    others.first_order(beta),
                ),
                Shared::Close(ways) => Found::Close(
                    (ways.iter_mut().zip(soft.motions()))
                        .map(|(ways, own)| {
                            let relaxed = match &ways.relaxed {
                                Ok(valley) => valley.change(&mut surface, beta, orbit),
                                Err(error) => Err(error.clone()),
                            };
                            if relaxed.is_ok() {
                                return (relaxed, false);
                            }
                            let held = ways.held.get_or_insert_with(|| {
                                let all = soft.motions();
                                Valley::follow(&mut surface, &rest, modes, *own, all, warmest)
                            });
                            let held = match held {
                                Ok(valley) => valley.change(&mut surface, beta, orbit),
                                Err(error) => Err(error.clone()),
                            };
                            (held, true)
                        })
                        .collect(),
                ),
            }))
        });
        row.wall_seconds += started.elapsed().as_secs_f64();
        let soft = match (&found, &saddle) {
            (Ok(None), _) => return,
            (_, Some((_, soft))) => soft,
            // Without the modes nobody knows whether there is such a motion.
            (_, None) => continue,
        };
        let first = soft.motions()[0];
        let motions = match soft {
            Softest::Alone(_) => &[],
            Softest::Close(motions) => &motions[..],
        };
        let mut summary = SoftMotionSummary {
            frequency_cm1: first.frequency * HARTREE_TO_WAVENUMBER,
            next_frequency_cm1: first.next.map(|next| next * HARTREE_TO_WAVENUMBER),
            close: (motions.iter())
                .map(|soft| CloseMotion {
                    frequency_cm1: soft.frequency * HARTREE_TO_WAVENUMBER,
                    ..CloseMotion::default()
                })
                .collect(),
            evaluations,
            ..SoftMotionSummary::default()
        };
        match found {
            Ok(Some(Found::Close(changes))) => {
                for (motion, (change, held)) in summary.close.iter_mut().zip(changes) {
                    motion.others_held = held;
                    match change {
                        Ok(change) => motion.change = Some(change.ln_kappa),
                        Err(error) => motion.refusal = Some(error.to_string()),
                    }
                }
            }
            Ok(Some(Found::Alone(change, others))) if others.is_finite() => {
                summary.change = Some(change.ln_kappa);
                summary.ends = Some(change.ends);
                summary.places = Some(change.places);
                summary.other_vibrations = Some(others);
            }
            Ok(_) => {
                summary.refusal =
                    Some("the first order of the other vibrations is not finite".to_string());
            }
            Err(error) => summary.refusal = Some(error.to_string()),
        }
        row.soft_motion = Some(summary);
    }
}

/// The first order of the reactants at every inverse temperature of `betas`, and the
/// calls after the reactants were relaxed. `None` where the configuration names no
/// reactants, or they have no such sum.
fn of_reactants<P: Pes + Send>(
    config: &WorkflowConfig,
    geometry: &Geometry,
    pes: &mut P,
    betas: &[f64],
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) -> Option<(Vec<f64>, UniformCalls)> {
    let settings =
        anharmonic::reactant_settings(config).or_else(|| config.rate_constant.clone())?;
    let mut geometry = geometry.clone();
    if matches!(config.pes, PesConfig::Cbe { .. }) {
        // This surface never sees the box of a `.con` file.
        geometry.cell_angstrom = [0.0; 9];
    }
    let fragments = relaxed_reactants(&settings, &geometry, pes).ok()?;
    let (sums, calls) = counted(pes, monitor, |pes| {
        let mut sums = vec![0.0; betas.len()];
        for (i, reactant) in settings.reactants.iter().enumerate() {
            if reactant.atoms.len() == 1 {
                continue;
            }
            let own = fragments.with_part(i, &reactant.atoms, pes, |mut part, body| {
                let motion = ExternalMotion::Molecule {
                    linear: body.linear,
                };
                let mut surface = Weighted::new(&mut part, body.masses, motion);
                let rest = surface.place(body.x);
                let modes = surface.modes(&rest)?;
                Quartic::of(&mut surface, &rest, &modes, None)
            })?;
            for (sum, beta) in sums.iter_mut().zip(betas) {
                *sum += own.first_order(*beta);
            }
        }
        Ok(sums)
    });
    let sums = sums.ok()?;
    sums.iter()
        .all(|sum| sum.is_finite())
        .then_some((sums, calls))
}

/// Take the reactants off the other vibrations, and move the recommended rates. It comes
/// after the steps that choose a rate by its bar.
pub(super) fn settle<P: Pes + Send>(
    config: &WorkflowConfig,
    geometry: &Geometry,
    pes: &mut P,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let changed = |row: &RateRecord| {
        takes(row) && (row.soft_motion.as_ref()).is_some_and(|soft| soft.change.is_some())
    };
    let betas: Vec<f64> = (report.results.iter())
        .filter(|row| changed(row))
        .map(|row| beta_of(config, row))
        .collect();
    if betas.is_empty() {
        report.results.iter_mut().for_each(apply);
        return;
    }
    if let Some((sums, calls)) = of_reactants(config, geometry, pes, &betas, monitor) {
        let coordinates = geometry.coordinates_bohr.len();
        let after = monitor(pes);
        // The first row counts the calls that all of them share.
        let mut calls = Some(calls);
        let rows = report.results.iter_mut().filter(|row| changed(row));
        for (row, sum) in rows.zip(sums) {
            if let Some(summary) = &mut row.soft_motion {
                summary.reactants = Some(sum);
                summary.other_vibrations = summary.other_vibrations.map(|own| own - sum);
                if let Some(calls) = calls.take() {
                    summary.evaluations.add(calls);
                }
            }
            row.total_evaluations = TotalEvaluations::of_row(row, coordinates, &after);
        }
    }
    report.results.iter_mut().for_each(apply);
}

/// Whether the recommended rate is still that of the plain orbit. The symmetry numbers of
/// a rate constant can choose another one after [`measure`].
fn takes(row: &RateRecord) -> bool {
    (row.recommended.as_ref())
        .is_some_and(|best| matches!(best.formula, Formula::Plain | Formula::FromReactantLevel))
}

/// The sizes of the changes of several soft vibrations go to the bar, with the part that
/// the change of a single one has there. A large sum, or one that is not known, takes the
/// `ok`. So does the softest one where its way is known only with the others held: there is
/// no softer motion for it to slide into, so the others move strongly along it, and what
/// that does is not in its change.
fn widen(row: &mut RateRecord) {
    let Some(summary) = &mut row.soft_motion else {
        return;
    };
    let names: Vec<String> = (summary.close.iter())
        .map(|motion| format!("{:.0}", motion.frequency_cm1))
        .collect();
    let names = names.join(" and ");
    let sum: f64 = (summary.close.iter())
        .filter_map(|motion| motion.change)
        .map(f64::abs)
        .sum();
    let part = (1.0 + PART) * sum;
    summary.bar = Some(part);
    if let Some(best) = &mut row.recommended {
        best.bar = best.bar.map(|bar| bar + part);
        if part >= 0.005 {
            best.reason.push_str(&format!(
                ". The bar contains {part:.2} for the soft vibrations at {names} cm^-1, which this \
                 rate has as harmonic"
            ));
        }
    }
    let refusal = (summary.refusal.as_ref())
        .or_else(|| (summary.close.iter()).find_map(|motion| motion.refusal.as_ref()));
    let held = (summary.close.first()).is_some_and(|softest| softest.others_held);
    if refusal.is_none() && !held && sum <= LARGEST {
        return;
    }
    let rest = match refusal {
        Some(refusal) => {
            format!(". The bar does not contain all of it, because one is not known: {refusal}")
        }
        None if held => String::from(
            ". The bar may not contain all of it, because the softest one could be followed only \
             with the others held at rest",
        ),
        None => String::from(". Together they can move it further"),
    };
    let why = format!(
        "this rate is uncertain: it takes the soft vibrations of the saddle at {names} cm^-1 as \
         harmonic, but the other vibrations change along them. What each does alone moves ln \
         kappa by {sum:.2} in sum, which the bar contains. No better rate is made of it, because \
         they are too close to each other or to a pair of equal ones{rest}"
    );
    row.warn(&why);
    if row.status == "ok" {
        row.status = UNCERTAIN;
    }
}

fn apply(row: &mut RateRecord) {
    if !takes(row) {
        return;
    }
    if (row.soft_motion.as_ref()).is_some_and(|soft| !soft.close.is_empty()) {
        widen(row);
        return;
    }
    let Some(summary) = &mut row.soft_motion else {
        return;
    };
    let name = match summary.next_frequency_cm1 {
        Some(next) => format!(
            "the motion at {:.0} cm^-1, which is much softer than the next one at {next:.0} cm^-1",
            summary.frequency_cm1
        ),
        None => format!("the motion at {:.0} cm^-1", summary.frequency_cm1),
    };
    let why =
        match (summary.change, summary.other_vibrations) {
            (Some(change), Some(others)) => {
                let part = PART * change.abs() + others.abs();
                summary.bar = Some(part);
                if let Some(best) = &mut row.recommended {
                    best.ln_kappa += change;
                    best.bar = best.bar.map(|bar| bar + part);
                    if best.formula == Formula::Plain {
                        best.formula = Formula::SoftMotionIntegrated;
                    }
                    let plain = Formula::Plain.name();
                    best.reason = format!(
                        "the integral over {name}, moves the {plain} rate by {change:+.2}, \
                         because the other vibrations change along it. The {plain} rate was the \
                         choice because {}",
                        best.reason
                    );
                }
                if others.abs() <= LARGEST {
                    return;
                }
                let apart = if summary.reactants.is_some() {
                    ""
                } else {
                    ". That is without the reactants, which can take much of it back: name them in \
                 rate_constant"
                };
                format!(
                "this rate is uncertain: it takes the vibrations beside {name}, as harmonic. To \
                 first order that changes ln kappa by {others:+.2}, and above {LARGEST} the first \
                 order is no measure of the rest{apart}"
            )
            }
            _ => format!(
            "this rate is uncertain: it takes {name}, as harmonic, and what that leaves out is \
             unknown: {}",
            summary.refusal.as_deref().unwrap_or("it was not calculated")
        ),
        };
    row.warn(&why);
    if row.status == "ok" {
        row.status = UNCERTAIN;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::crossover::{best, Recommendation};

    fn settled(formula: Formula, soft: SoftMotionSummary) -> RateRecord {
        let mut row = crate::workflow::crossover::tests::row(5.0, 5.0);
        row.status = "ok";
        row.recommended = Some(Recommendation {
            formula,
            ln_kappa: 5.0,
            bar: Some(0.2),
            reason: String::from("it is colder"),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        row.soft_motion = Some(SoftMotionSummary {
            frequency_cm1: 60.0,
            next_frequency_cm1: Some(900.0),
            ..soft
        });
        apply(&mut row);
        row
    }

    fn found(change: f64, others: f64) -> SoftMotionSummary {
        SoftMotionSummary {
            change: Some(change),
            other_vibrations: Some(others),
            reactants: Some(0.0),
            ..SoftMotionSummary::default()
        }
    }

    #[test]
    fn the_rate_moves_by_the_change_and_the_bar_has_the_other_vibrations() {
        for (own, name) in [
            (Formula::Plain, Formula::SoftMotionIntegrated),
            (Formula::FromReactantLevel, Formula::FromReactantLevel),
        ] {
            let row = settled(own, found(-3.0, 0.1));
            let rate = best(&row).expect("a rate");
            assert_eq!((rate.ln_kappa, row.ln_kappa), (2.0, Some(5.0)));
            assert!((rate.bar.expect("a bar") - 0.6).abs() < 1e-12);
            assert_eq!(row.recommended.expect("a rate").formula, name);
            assert_eq!((row.status, row.warning), ("ok", None));
        }
    }

    #[test]
    fn a_rate_over_another_mode_does_not_move() {
        let row = settled(Formula::BendIntegrated, found(-3.0, 0.4));
        let rate = row.recommended.expect("a rate");
        assert_eq!((rate.ln_kappa, rate.bar), (5.0, Some(0.2)));
        assert_eq!((row.status, row.warning), ("ok", None));
    }

    fn close(changes: [Option<f64>; 2]) -> RateRecord {
        let motion = |change: Option<f64>| CloseMotion {
            frequency_cm1: 60.0,
            change,
            refusal: change.is_none().then(|| "the way breaks off".to_string()),
            ..CloseMotion::default()
        };
        settled(
            Formula::Plain,
            SoftMotionSummary {
                close: changes.map(motion).to_vec(),
                ..SoftMotionSummary::default()
            },
        )
    }

    #[test]
    fn two_close_soft_vibrations_widen_the_bar_and_leave_the_rate() {
        for (changes, part, status) in [
            ([Some(0.1), Some(-0.1)], 0.22, "ok"),
            ([Some(-2.0), Some(0.5)], 2.75, UNCERTAIN),
            ([Some(0.1), None], 0.11, UNCERTAIN),
        ] {
            let row = close(changes);
            assert_eq!(
                (row.status, row.warning.is_some()),
                (status, status != "ok")
            );
            let rate = row.recommended.as_ref().expect("a rate");
            assert_eq!((rate.formula, rate.ln_kappa), (Formula::Plain, 5.0));
            assert!((rate.bar.expect("a bar") - 0.2 - part).abs() < 1e-12);
            assert!(!moved(&row));
        }
    }

    #[test]
    fn a_softest_vibration_followed_with_the_others_held_takes_the_ok() {
        for (held, status) in [([false, true], "ok"), ([true, false], UNCERTAIN)] {
            let motion = |others_held| CloseMotion {
                change: Some(0.05),
                others_held,
                ..CloseMotion::default()
            };
            let soft = SoftMotionSummary {
                close: held.map(motion).to_vec(),
                ..SoftMotionSummary::default()
            };
            assert_eq!(settled(Formula::Plain, soft).status, status);
        }
    }

    #[test]
    fn a_large_first_order_of_the_other_vibrations_takes_the_ok() {
        let row = settled(Formula::Plain, found(1.0, -0.3));
        assert_eq!(best(&row).expect("a rate").ln_kappa, 6.0);
        assert_eq!(row.status, UNCERTAIN);
        assert!(row.warning.expect("a warning").contains("60 cm^-1"));
    }

    #[test]
    fn without_the_change_the_plain_rate_stays_and_is_uncertain() {
        let refused = SoftMotionSummary {
            refusal: Some("the way breaks off".to_string()),
            ..SoftMotionSummary::default()
        };
        let row = settled(Formula::Plain, refused);
        let rate = best(&row).expect("a rate");
        assert_eq!((rate.ln_kappa, rate.bar), (5.0, Some(0.2)));
        assert_eq!(row.recommended.expect("a rate").formula, Formula::Plain);
        assert_eq!(row.status, UNCERTAIN);
        assert!(row.warning.expect("a warning").contains("breaks off"));
    }
}
