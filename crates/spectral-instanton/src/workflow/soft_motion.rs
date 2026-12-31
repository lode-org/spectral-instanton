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
    anharmonic, effective_temperature, row_is_refused, Geometry, PesConfig, RateFormula,
    RateRecord, SurfaceSnapshot, TotalEvaluations, WorkflowConfig, WorkflowReport, UNCERTAIN,
};
use crate::cold::system_motion;
use crate::soft_valley::{Modes, Quartic, Soft, Valley, Weighted};
use crate::spectral::ExternalMotion;
use crate::step_error::Orbit;
use crate::{ColdSystem, Pes, SiError, KB_DEFAULT};

/// Part of the change that the bar takes.
const PART: f64 = 0.1;
/// Largest first order of the other vibrations with which a rate is `ok`.
const LARGEST: f64 = 0.25;
/// Quantum over `kT` from which a third vibration beside a pair, too close to the next one
/// to be followed, leaves a rate `ok`, and what the bar then has for it. On models such
/// rates were off by up to 0.11 more than their bars.
const STIFF: f64 = 4.0;
const UNMEASURED: f64 = 0.15;

/// The integral over the softest motion of the saddle.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SoftMotionSummary {
    /// Frequency of the motion at the saddle, and of the next vibration.
    pub frequency_cm1: f64,
    pub next_frequency_cm1: Option<f64>,
    /// Frequency of the two softest vibrations, where they are equal and this is the third.
    pub pair_frequency_cm1: Option<f64>,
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
    pub evaluations: UniformCalls,
    /// Why there is no change. The recommended rate is then the plain one, and not `ok`.
    pub refusal: Option<String>,
}

/// What the rows of a run share.
struct Shared {
    valley: Valley,
    others: Quartic,
}

/// Whether the recommended rate has the change.
pub(super) fn moved(row: &RateRecord) -> bool {
    (row.soft_motion.as_ref()).is_some_and(|soft| soft.change.is_some() && soft.bar.is_some())
}

fn is_open(row: &RateRecord) -> bool {
    // The integral over a turn about a bond has the soft motion already.
    let turn = (row.internal_rotation.as_ref()).and_then(|turn| turn.integrated.ln_kappa);
    !row_is_refused(row.status, row.refusal.is_some())
        && turn.is_none()
        && row.formula == Some(RateFormula::Gaussian)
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
    let softest = |values: &[f64]| Soft::of(values).or_else(|| Soft::beside_pair(values));
    if curvatures.is_some_and(|values| softest(values).is_none()) {
        return;
    }
    let warmest = (report.results.iter().zip(orbits))
        .filter(|(row, orbit)| orbit.is_some() && is_open(row))
        .map(|(row, _)| beta_of(config, row))
        .fold(f64::INFINITY, f64::min);
    let mut soft = curvatures.and_then(softest).filter(Soft::is_crowded_third);
    let mut modes: Option<Modes> = None;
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
            if soft.is_none() {
                let found = surface.modes(&rest)?;
                let Some(softest) = softest(&found.values) else {
                    return Ok(None);
                };
                // The integral over a bend has the pair, also where isotopes split it.
                if softest.pair.is_none() && !softest.is_alone() && surface.is_split_pair(&rest)? {
                    return Ok(None);
                }
                (soft, modes) = (Some(softest), Some(found));
            }
            if soft.is_some_and(|soft| soft.is_crowded_third()) {
                return Err(SiError::runtime(
                    "the next vibration is so close to it that the two move the rate together, and \
                     by how much is not calculated",
                ));
            }
            let (Some(modes), Some(soft)) = (&modes, &soft) else {
                return Ok(None);
            };
            if !soft.is_alone() {
                return Err(SiError::runtime(
                    "two soft vibrations so close to each other move the rate together, and by how \
                     much is not calculated",
                ));
            }
            let own = shared.get_or_insert_with(|| {
                if matches!(config.pes, PesConfig::Gpridge { .. }) {
                    return Err(SiError::runtime(
                        "the surface is a fit that holds next to the path only",
                    ));
                }
                Ok(Shared {
                    valley: Valley::follow(&mut surface, &rest, modes, *soft, warmest)?,
                    others: Quartic::of(&mut surface, &rest, modes, Some(*soft))?,
                })
            });
            let own = own.as_ref().map_err(Clone::clone)?;
            let change = own.valley.change(&mut surface, beta, orbit)?;
            Ok(Some((change, own.others.first_order(beta))))
        });
        row.wall_seconds += started.elapsed().as_secs_f64();
        let soft = match (&found, soft) {
            (Ok(None), _) => return,
            (_, Some(soft)) => soft,
            // Without the modes nobody knows whether there is such a motion.
            (_, None) => continue,
        };
        let mut summary = SoftMotionSummary {
            frequency_cm1: soft.frequency * HARTREE_TO_WAVENUMBER,
            next_frequency_cm1: soft.next.map(|next| next * HARTREE_TO_WAVENUMBER),
            pair_frequency_cm1: soft.pair.map(|pair| pair * HARTREE_TO_WAVENUMBER),
            evaluations,
            ..SoftMotionSummary::default()
        };
        match found {
            Ok(Some((change, others))) if others.is_finite() => {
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
        if soft.is_crowded_third() && beta * soft.frequency >= STIFF {
            summary.bar = Some(UNMEASURED);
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

pub(super) fn apply(row: &mut RateRecord) {
    if !takes(row) {
        return;
    }
    let Some(summary) = &mut row.soft_motion else {
        return;
    };
    let name = match summary.next_frequency_cm1 {
        _ if summary.pair_frequency_cm1.is_some() => format!(
            "the motion at {:.0} cm^-1, the third beside two equal ones at {:.0} cm^-1",
            summary.frequency_cm1,
            summary.pair_frequency_cm1.unwrap_or_default()
        ),
        Some(next) if summary.change.is_some() => format!(
            "the motion at {:.0} cm^-1, which is much softer than the next one at {next:.0} cm^-1",
            summary.frequency_cm1
        ),
        Some(next) => format!(
            "the motion at {:.0} cm^-1, beside the next one at {next:.0} cm^-1",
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
            _ if summary.bar.is_some() => {
                if let (Some(best), Some(part)) = (&mut row.recommended, summary.bar) {
                    best.bar = best.bar.map(|bar| bar + part);
                    best.reason = format!(
                        "{}. Its bar has {part} for {name}, whose effect is not measured",
                        best.reason
                    );
                }
                return;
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
    fn a_third_vibration_beside_a_pair_moves_the_rate_too() {
        let third = SoftMotionSummary {
            pair_frequency_cm1: Some(40.0),
            ..found(2.0, 0.0)
        };
        let row = settled(Formula::Plain, third);
        let rate = row.recommended.expect("a rate");
        assert_eq!(
            (rate.ln_kappa, rate.bar, row.status),
            (7.0, Some(0.4), "ok")
        );
        assert!(rate
            .reason
            .contains("the third beside two equal ones at 40 cm^-1"));
    }

    #[test]
    fn a_stiff_third_vibration_that_is_not_measured_is_in_the_bar() {
        let third = |bar: Option<f64>| SoftMotionSummary {
            pair_frequency_cm1: Some(40.0),
            bar,
            refusal: Some("the next vibration is close".to_string()),
            ..SoftMotionSummary::default()
        };
        let row = settled(Formula::Plain, third(Some(UNMEASURED)));
        let rate = row.recommended.as_ref().expect("a rate");
        assert_eq!((rate.ln_kappa, rate.bar), (5.0, Some(0.2 + UNMEASURED)));
        assert_eq!((rate.formula, row.status), (Formula::Plain, "ok"));
        assert!(rate.reason.contains("not measured") && !moved(&row));
        let row = settled(Formula::Plain, third(None));
        assert_eq!(row.recommended.expect("a rate").bar, Some(0.2));
        assert_eq!(row.status, UNCERTAIN);
    }

    #[test]
    fn a_rate_over_another_mode_does_not_move() {
        let row = settled(Formula::BendIntegrated, found(-3.0, 0.4));
        let rate = row.recommended.expect("a rate");
        assert_eq!((rate.ln_kappa, rate.bar), (5.0, Some(0.2)));
        assert_eq!((row.status, row.warning), ("ok", None));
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
