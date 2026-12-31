//! The rate below the crossover where a mode across the path softens.
//!
//! The plain rate takes the zero-point energy across the path along the orbit of the
//! bare barrier. Where a mode is softer away from the saddle, that energy lowers the
//! barrier there, and the rate can be several units of `ln κ` larger. The rate over
//! the energies near the crossover knows this shape
//! ([`CrossoverFamily::over_colder_energies`]). It needs orbits colder than the row,
//! and what the modes do across the path by themselves comes from the first order of
//! the path about the orbit of the row, see [`super::coupling`].

use std::time::Instant;

use serde::Serialize;

use super::anharmonic::Rigid;
use super::crossover::{self, counted, Formula, Recommendation, UniformCalls};
use super::{
    coupling, effective_temperature, RateRecord, SurfaceSnapshot, WorkflowConfig, WorkflowReport,
    UNCERTAIN,
};
use crate::step_error::Orbit;
use crate::uniform_rate::{ColderRate, CrossoverFamily, NoColderRate, OwnOrbit};
use crate::{ColdOptions, ColdSystem, Pes, SiError, KB_DEFAULT};

/// Largest bar of such a rate that is `ok`.
const LARGEST_BAR: f64 = 1.0;
/// Largest first order along the path that is compared with the rate. The orders after a
/// larger one are not small, so it says nothing about the error.
const LARGEST_FIRST_ORDER: f64 = 1.0;

/// The rate over the energies of the lowered barrier.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SofteningSummary {
    /// `recommended` has it, except with a `refusal`.
    pub ln_kappa: Option<f64>,
    pub bar: SofteningBar,
    /// Part of `ln_kappa` that the modes do across the path by themselves, to first
    /// order about the orbit of the row.
    pub across: Option<f64>,
    /// `β/β_c` of every orbit behind it.
    pub orbits_at: Vec<f64>,
    /// Part of the rate from energies below the coldest of them.
    pub below_orbits: Option<f64>,
    /// Surface calls of this row for it. The rows share the orbits, and the first one
    /// that needs an orbit has its calls.
    pub evaluations: UniformCalls,
    /// Why there is no such rate, or why it is not known whether a mode softens.
    pub refusal: Option<String>,
    #[serde(skip)]
    state: State,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum State {
    /// Whether a mode softens is not known.
    #[default]
    Unknown,
    /// A mode softens, and there is no rate that has it.
    Refused,
    /// The same, because an orbit is missing.
    Missing,
    Found,
}

/// Parts of the error estimate of [`SofteningSummary::ln_kappa`]. None is a bound.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SofteningBar {
    pub total: Option<f64>,
    /// Size of `across`.
    pub across: Option<f64>,
    /// Largest change when one orbit is left out.
    pub orbits: Option<f64>,
    /// The first correction along the path at the top of the barrier, twice.
    pub next_order: Option<f64>,
    /// Next to the crossover the rate goes over from the one of the four orbits there.
    /// This is what it still leaves out of the difference.
    pub join: Option<f64>,
    /// How far the change of the plain rate is from its first order along the path, where
    /// that is below 1. The orbits leave the top of some barriers much sooner than the
    /// energies near the crossover say, and the rate then holds only a part of the change.
    pub first_order: Option<f64>,
    /// Numerical errors of the orbits and of `across`, and a jump of the force.
    pub numerical: Option<f64>,
}

impl SofteningSummary {
    /// `plain` is the rate over the orbit of the row alone, `jump` that of the force.
    fn new(rate: ColderRate, parts: coupling::Parts, plain: Option<f64>, jump: f64) -> Self {
        let mut bar = rate.bar;
        bar.numerical += parts.numerical + jump;
        let first_order = (plain.filter(|_| parts.along < LARGEST_FIRST_ORDER))
            .map(|plain| (rate.ln_kappa - plain - parts.along).abs());
        Self {
            ln_kappa: Some(rate.ln_kappa),
            bar: SofteningBar {
                total: Some(bar.total() + first_order.unwrap_or(0.0)),
                across: Some(bar.across),
                orbits: Some(bar.orbits),
                next_order: Some(bar.next_order),
                join: Some(bar.join),
                first_order,
                numerical: Some(bar.numerical),
            },
            across: Some(parts.across),
            orbits_at: rate.orbits_at,
            below_orbits: Some(rate.below),
            state: State::Found,
            ..Self::default()
        }
    }

    fn without(state: State, reason: impl Into<String>) -> Self {
        Self {
            refusal: Some(reason.into()),
            state,
            ..Self::default()
        }
    }
}

/// What the rates before this one have already.
pub(super) struct Known<'a> {
    /// The four usual orbits below the crossover.
    pub family: Option<Result<CrossoverFamily, String>>,
    pub rigid: Option<Rigid>,
    /// The mass-weighted Hessian of the saddle.
    pub saddle: &'a mut Option<Vec<f64>>,
}

/// Take the rate of every row that is cold enough and has nothing else than its
/// harmonic modes across the path against it. `orbits` are those of the rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn measure<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    orbits: &[Option<Orbit>],
    mut known: Known<'_>,
    options: &impl Fn() -> ColdOptions<'static>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let Some(crossing) = &mut report.crossover else {
        return;
    };
    let mut colder: Vec<(f64, Result<OwnOrbit, String>)> = Vec::new();
    for (row, orbit) in report.results.iter_mut().zip(orbits) {
        let Some(orbit) = orbit.as_ref().filter(|_| is_open(config, row)) else {
            continue;
        };
        let started = Instant::now();
        let family = known.family.get_or_insert_with(|| {
            let (family, calls) = counted(pes, monitor, |pes| {
                let modes = crossover::known_saddle(pes, system, known.saddle)?;
                CrossoverFamily::of_saddle(pes, system, &modes, options, None)
            });
            crossing.count(calls);
            if let Ok(family) = &family {
                crossing.list(family);
            }
            family.map_err(|error| error.to_string())
        });
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        let coupled = row.path_coupling.as_ref();
        let (found, calls) = counted(pes, monitor, |pes| {
            let across =
                |pes: &mut _| coupling::across(&mut known.rigid, pes, system, beta, orbit, coupled);
            let ratio = ratio_of(row).unwrap_or(1.0);
            let found = look(pes, system, family, ratio, across, &mut colder, options);
            Ok(found.map(|found| match found {
                Ok((rate, parts)) => {
                    let jump = row.stopping_bar.force_jump.unwrap_or(0.0);
                    SofteningSummary::new(rate, parts, row.ln_kappa, jump)
                }
                Err((state, reason)) => SofteningSummary::without(state, reason),
            }))
        });
        let mut found = match found {
            Ok(Some(found)) => found,
            Ok(None) => continue,
            Err(error) => SofteningSummary::without(State::Missing, error.to_string()),
        };
        found.evaluations = calls;
        let taken = found.state == State::Found;
        row.softening = Some(found);
        if taken {
            crossover::settle_counts(config, row, 0.0);
        }
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
}

/// `β/β_c` of a row below the crossover temperature or above it.
fn ratio_of(row: &RateRecord) -> Option<f64> {
    (row.uniform.as_ref()).map(|uniform| uniform.temperature_ratio.recip())
}

fn is_open(config: &WorkflowConfig, row: &RateRecord) -> bool {
    let cold = CrossoverFamily::OWN_ORBIT_FROM..=CrossoverFamily::COLDEST_LOWERED * (1.0 + 1.0e-9);
    let resonant = (row.resonance.as_ref()).is_some_and(|check| check.ln_kappa.is_some());
    (row.status == "ok" || row.status == UNCERTAIN)
        && row.refusal.is_none()
        && row.ln_kappa.is_some()
        && ratio_of(row).is_some_and(|ratio| cold.contains(&ratio))
        && !resonant
        && crossover::is_harmonic(config, row)
}

/// The rate at `β/β_c = ratio` with what `across` gives, `None` where no mode softens.
#[allow(clippy::type_complexity)]
fn look<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    family: &Result<CrossoverFamily, String>,
    ratio: f64,
    across: impl FnOnce(&mut P) -> Result<coupling::Parts, SiError>,
    colder: &mut Vec<(f64, Result<OwnOrbit, String>)>,
    options: &impl Fn() -> ColdOptions<'static>,
) -> Option<Result<(ColderRate, coupling::Parts), (State, String)>> {
    let unknown = |reason: &str| {
        let what = "whether a mode across the path softens is unknown";
        Some(Err((State::Unknown, format!("{what}: {reason}"))))
    };
    let family = match family {
        Ok(family) => family,
        Err(reason) => return unknown(reason),
    };
    match family.softens() {
        Ok(true) => {}
        Ok(false) => {
            let (at, reason) = family.refused.first()?;
            return unknown(&format!(
                "the orbit at β/β_c = {at} was not found: {reason}"
            ));
        }
        Err(error) => return unknown(&error.to_string()),
    }
    let parts = match across(pes) {
        Ok(parts) => parts,
        Err(error) => {
            return Some(Err((
                State::Refused,
                format!("what the modes do across the path by themselves is unknown: {error}"),
            )))
        }
    };
    let found = family.over_colder_energies(ratio, parts.across, |at| {
        // The orbits of two rows are the same up to rounding.
        let known = colder.iter().find(|(other, _)| (other - at).abs() < 1.0e-9);
        let orbit = match known {
            Some((_, orbit)) => orbit.clone(),
            None => {
                let orbit = family.colder_orbit(pes, system, at, options);
                let orbit = orbit.map_err(|error| error.to_string());
                colder.push((at, orbit.clone()));
                orbit
            }
        };
        orbit.map_err(SiError::runtime)
    });
    Some(match found {
        Ok(rate) => Ok((rate, parts)),
        Err(NoColderRate { reason, missing }) => {
            let state = if missing {
                State::Missing
            } else {
                State::Refused
            };
            Err((state, reason))
        }
    })
}

/// The recommendation of the row where it has this rate and `recommended` is one that
/// takes the modes across the path as harmonic.
pub(super) fn in_place_of(row: &RateRecord) -> Option<Recommendation> {
    let summary = (row.softening.as_ref()).filter(|own| own.state == State::Found)?;
    let best = (row.recommended.as_ref())
        .filter(|best| matches!(best.formula, Formula::Plain | Formula::Uniform))?;
    let ln_kappa = summary.ln_kappa?;
    Some(Recommendation {
        formula: Formula::LoweredBarrier,
        ln_kappa,
        bar: summary.bar.total,
        reason: format!(
            "a mode across the path is softer away from the saddle, which lowers the barrier \
             there. The {} rate, {:.2}, does not follow that. This one is the integral over the \
             energies below the top of the lowered barrier",
            best.formula.name(),
            best.ln_kappa
        ),
        zero_point_push: 0.0,
        numerical: summary.bar.numerical.unwrap_or(0.0),
    })
}

/// Whether the row recommends this rate.
pub(super) fn is_taken(row: &RateRecord) -> bool {
    (row.recommended.as_ref()).is_some_and(|best| best.formula == Formula::LoweredBarrier)
}

/// Take the `ok` from a rate with a wide bar and from one that lacks an orbit. This
/// comes after every step that widens the bar.
pub(super) fn mark(rows: &mut [RateRecord]) {
    for row in rows {
        let bar = row.recommended.as_ref().and_then(|best| best.bar);
        let text = match &row.softening {
            Some(_) if is_taken(row) => match bar {
                Some(bar) if bar <= LARGEST_BAR => continue,
                _ => format!(
                    "this rate is uncertain: a mode across the path softens, and its bar is above \
                     {LARGEST_BAR}"
                ),
            },
            Some(SofteningSummary {
                refusal: Some(reason),
                state: state @ (State::Refused | State::Missing),
                ..
            }) => {
                let uncertain = if *state == State::Missing {
                    "this rate is uncertain: "
                } else {
                    ""
                };
                let text = format!(
                    "{uncertain}a mode across the path softens, and this rate does not follow how \
                     that lowers the barrier. The one that does was refused: {reason}"
                );
                if *state == State::Refused {
                    row.warn(&text);
                    continue;
                }
                text
            }
            _ => continue,
        };
        row.warn(&text);
        if row.status == "ok" {
            row.status = UNCERTAIN;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::super::{execute, run_generic, Geometry, WorkflowCommand};
    use super::*;
    use crate::uniform_rate::{Across, ColderBar, COLD, HEIGHT};

    /// The rows of [`Across`] at these `β/β_c`.
    fn rows(modes: [[f64; 3]; 2], ratios: &[f64]) -> (Vec<RateRecord>, u64) {
        let kelvin = 1.0 / (KB_DEFAULT * COLD);
        let temperatures: Vec<f64> = ratios.iter().map(|ratio| kelvin / ratio).collect();
        let config = |system: &str| -> WorkflowConfig {
            toml::from_str(&format!("temperatures = {temperatures:?}\n{system}")).expect("config")
        };
        let proton = config("[system]\nname = \"proton\"\n[pes]\nkind = \"proton\"");
        let mut report = execute(&proton, WorkflowCommand::Rate).expect("report");
        report.results.clear();
        let geometry = Geometry {
            symbols: vec!["H".to_string()],
            coordinates_bohr: vec![0.0; 3],
            masses_au: vec![1.0; 3],
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 3],
        };
        run_generic(
            &config(
                "[system]\nname = \"soft\"\nmolecule = false\n[pes]\nkind = \"cbe\"\nlibrary = \
                 \"not opened\"",
            ),
            WorkflowCommand::Rate,
            &geometry,
            HEIGHT,
            &mut Across::new(modes),
            &mut report,
        );
        let shared = report.crossover.map_or(0, |own| own.evaluations.hvps);
        (report.results, shared)
    }

    /// Two modes that soften, with `ln κ` from three-dimensional scattering.
    #[test]
    fn a_softening_mode_gets_the_rate_of_the_lowered_barrier() {
        let modes = [[2900.0, 1100.0, 0.8], [3000.0, 1300.0, 0.7]];
        let exact = [(1.25, 8.088), (1.4, 11.311), (1.6, 16.211), (2.0, 27.305)];
        let (rows, _) = rows(modes, &exact.map(|(ratio, _)| ratio));
        for (row, (ratio, exact)) in rows.iter().zip(exact) {
            let best = row.recommended.as_ref().expect("a rate");
            let place = format!("{ratio}: {best:?}, exact {exact}");
            assert_eq!(
                (best.formula, row.status),
                (Formula::LoweredBarrier, "ok"),
                "{place}"
            );
            let bar = best.bar.expect("a bar");
            assert!((best.ln_kappa - exact).abs() < bar.min(0.3), "{place}");
            let own = row.softening.as_ref().expect("the rate");
            let parts = [
                own.bar.across,
                own.bar.orbits,
                own.bar.next_order,
                own.bar.join,
                own.bar.first_order,
                own.bar.numerical,
            ];
            let sum: f64 = parts.into_iter().flatten().sum();
            assert!((sum - own.bar.total.expect("a bar")).abs() < 1e-12);
            assert!(own.evaluations.hvps > 0 && own.refusal.is_none());
            assert!(own.orbits_at.len() >= 4 && own.orbits_at.is_sorted());
            let coupling = row.path_coupling.as_ref();
            assert!(coupling.is_none_or(|coupling| coupling.bar.is_none()));
        }
    }

    /// The integral holds 0.31 of the change that is 0.74 on this barrier. The first order
    /// along the path says 0.59.
    #[test]
    fn what_the_first_order_sees_beyond_the_rate_is_in_the_bar() {
        let bar = |along: f64, plain: Option<f64>| {
            let rate = ColderRate {
                ln_kappa: 15.82,
                bar: ColderBar {
                    across: 0.07,
                    orbits: 0.05,
                    next_order: 0.1,
                    join: 0.0,
                    numerical: 0.01,
                },
                orbits_at: vec![1.22, 1.36, 1.6, 2.0],
                below: 0.0,
            };
            let parts = coupling::Parts {
                along,
                across: 0.07,
                numerical: 0.02,
            };
            SofteningSummary::new(rate, parts, plain, 0.0).bar
        };
        let own = bar(0.59, Some(15.51));
        assert!((own.first_order.expect("a part") - 0.28).abs() < 1e-12);
        assert!((own.total.expect("a bar") - 0.53).abs() < 1e-12);
        assert!(own.total > Some(16.24 - 15.82));
        for own in [bar(1.0, Some(15.51)), bar(0.59, None)] {
            assert_eq!(own.first_order, None);
            assert!((own.total.expect("a bar") - 0.25).abs() < 1e-12);
        }
    }

    #[test]
    fn a_row_without_a_softening_mode_or_too_cold_has_no_such_rate() {
        let stiff = [[1500.0, 2200.0, 1.2], [1000.0, 1300.0, 0.9]];
        let (found, shared) = rows(stiff, &[1.5, 2.5]);
        assert!(found.iter().all(|row| row.softening.is_none()));
        assert!(
            found.iter().all(|row| row.status == "ok"),
            "{:?}",
            found[0].warning
        );
        // The row between these two needs the four usual orbits for that.
        assert!(rows(stiff, &[2.5]).1 == shared);

        let soft = [[2900.0, 1100.0, 0.8], [3000.0, 1300.0, 0.7]];
        let (found, _) = rows(soft, &[1.0, 1.15, 3.1]);
        for row in &found {
            assert!(row.softening.is_none(), "{:?}", row.softening);
            assert!(!is_taken(row));
        }
    }

    fn with(state: State, bar: f64) -> RateRecord {
        let mut row = row(5.0, 5.0);
        row.bend = None;
        row.recommended = Some(Recommendation {
            formula: Formula::Plain,
            ln_kappa: 5.0,
            bar: Some(0.1),
            reason: String::new(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        row.softening = Some(match state {
            State::Found => SofteningSummary {
                ln_kappa: Some(7.0),
                bar: SofteningBar {
                    total: Some(bar),
                    ..SofteningBar::default()
                },
                state,
                ..SofteningSummary::default()
            },
            state => SofteningSummary::without(state, "the orbit at 2.5 was not found"),
        });
        if let Some(lowered) = in_place_of(&row) {
            row.recommended = Some(lowered);
        }
        mark(std::slice::from_mut(&mut row));
        row
    }

    #[test]
    fn a_row_that_lacks_an_orbit_says_so_and_is_not_ok() {
        let row = with(State::Missing, 0.0);
        assert_eq!((row.status, is_taken(&row)), (UNCERTAIN, false));
        assert_eq!(row.recommended.expect("the plain rate").ln_kappa, 5.0);
        let warning = row.warning.expect("a warning");
        assert!(
            warning.contains("the orbit at 2.5 was not found"),
            "{warning}"
        );
        assert!(warning.starts_with("this rate is uncertain"), "{warning}");

        // Too few orbits or no part across: the row keeps what it had.
        let row = with(State::Refused, 0.0);
        assert_eq!((row.status, is_taken(&row)), ("ok", false));
        assert!(row.warning.expect("a warning").contains("does not follow"));
        let row = with(State::Unknown, 0.0);
        assert_eq!((row.status, row.warning), ("ok", None));
    }

    #[test]
    fn a_wide_bar_takes_the_ok() {
        let row = with(State::Found, 0.99);
        assert_eq!((row.status, is_taken(&row)), ("ok", true));
        assert_eq!(row.recommended.expect("a rate").ln_kappa, 7.0);
        let row = with(State::Found, 1.01);
        assert_eq!((row.status, is_taken(&row)), (UNCERTAIN, true));
        assert!(row.warning.expect("a warning").contains("above 1"));
    }
}
