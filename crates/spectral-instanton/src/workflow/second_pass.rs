//! A second pass or a shoulder beside the saddle of the input, and the rate over both.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{counted, integrated_formula, is_asked, take_over, waits, UniformCalls};
use super::rate_constant::HARTREE_TO_KCAL_MOL;
use super::saddle::{locate_within, Target};
use super::{
    effective_temperature, row_is_refused, AnharmonicSummary, RateRecord, SurfaceSnapshot,
    WorkflowCommand, WorkflowConfig, WorkflowReport,
};
use crate::two_passes::{
    compare, pointer, second_valley, shared_rate, straightens, Anchor, Kind, Other, Pass, Pointer,
    Probe, Valley,
};
use crate::units::BOHR_TO_ANGSTROM;
use crate::{ColdSystem, CrossoverFamily, Pes, SiError, KB_DEFAULT};

/// The second pass or the shoulder, or why the one that the orbits point to was not found. Absent
/// where nothing points to one.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SecondPassReport {
    /// Whether the potential only gets flat there and has no saddle of its own.
    pub shoulder: bool,
    /// Energy of its saddle above that of the rates.
    pub energy_kcal_mol: Option<f64>,
    /// Farthest that an atom moves from one saddle to the other.
    pub distance_angstrom: Option<f64>,
    pub coordinates_angstrom: Option<Vec<[f64; 3]>>,
    /// Surface calls of the search. The rows leave them out.
    pub evaluations: UniformCalls,
    pub wall_seconds: f64,
    pub refusal: Option<String>,
}

/// The rate over both passes at the temperature of a row.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SecondPassSummary {
    /// Share of this rate in the recommended one, the rest is that of the orbit. It is
    /// 1 where the potential has a second pass or a shoulder, and goes to 0 where it is
    /// not flat for the temperature of the row.
    pub share: f64,
    pub ln_kappa: Option<f64>,
    pub bar: SecondPassBar,
    /// Weight of the side of the second pass where the path crosses the barrier.
    pub weight: Option<f64>,
    /// Highest energy between the passes there, above the saddle of the rates.
    pub ridge_kcal_mol: Option<f64>,
    /// Second derivatives measured on the strip between the passes.
    pub hessians: u64,
    pub evaluations: UniformCalls,
    pub refusal: Option<String>,
}

/// An estimate, not a bound.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SecondPassBar {
    pub total: Option<f64>,
    /// What the steepest descent in every other coordinate leaves out.
    pub model: Option<f64>,
    pub numerical: Option<f64>,
}

/// Follows the pointers of the rows to a second pass, and puts the rate over both
/// passes into every row that has a rate, and into one next to or above the crossover whose
/// orbits do not fix one. A row without an orbit takes those of the `family`. A run whose rows point to none asks the
/// surface for nothing here and reports nothing.
pub(super) fn add<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    probes: &[Option<Probe>],
    family: Option<&CrossoverFamily>,
    saddle: &Option<Vec<f64>>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let Some(hessian) = saddle else {
        return;
    };
    if !is_asked(config)
        || report.command == WorkflowCommand::Orbit
        || config.internal_rotation.is_some()
    {
        return;
    }
    let beta_of = |kelvin: f64| 1.0 / (KB_DEFAULT * effective_temperature(config, kelvin));
    let betas: Vec<f64> = (report.results.iter())
        .map(|row| beta_of(row.temperature_k))
        .collect();
    // The coldest one points best, and the warmest one is next to the path of a warm row.
    let [coldest, warmest] = family.map_or([None, None], |family| {
        [family.paths.last(), family.paths.first()].map(|solved| {
            let solved = solved?;
            let own = family
                .orbits
                .iter()
                .find(|own| (own.ratio / solved.ratio - 1.0).abs() < 1.0e-9)?;
            let beta = family.beta_c * solved.ratio;
            Some(Probe {
                orbit: solved.orbit.clone(),
                beta,
                depth: own.depth(family.beta_c),
            })
        })
    });
    let has_rate = |row: &RateRecord| {
        row.recommended.is_some() && !row_is_refused(row.status, row.refusal.is_some())
    };
    let pointers: Vec<Option<(f64, Pointer)>> = (probes.iter().zip(&betas).zip(&report.results))
        .map(|((probe, beta), row)| {
            let probe =
                (probe.as_ref()).or(coldest.as_ref().filter(|_| has_rate(row) || waits(row)))?;
            // The pointer is a look at numbers that are there. Where they do not allow
            // it, the row stays as it is.
            let found = pointer(system, hessian, *beta, probe).ok()??;
            let bend = straightens(system, &found.start).unwrap_or(false);
            (!bend).then_some((probe.depth, found))
        })
        .collect();
    // The orbit that leads farthest away from the saddle knows most of the rest.
    let Some((_, first)) = (pointers.iter().flatten()).max_by(|(a, _), (b, _)| a.total_cmp(b))
    else {
        return;
    };
    let points: Vec<bool> = pointers.iter().map(Option::is_some).collect();
    let started = Instant::now();
    let slowest = betas.iter().fold(0.0_f64, |most, beta| most.max(*beta));
    let hottest = betas
        .iter()
        .fold(f64::INFINITY, |least, beta| least.min(*beta));
    let slowest = 2.0 * std::f64::consts::PI / slowest;
    let (found, evaluations) = counted(pes, monitor, |pes| {
        search(pes, system, hessian, first, [slowest, hottest])
    });
    let mut summary = SecondPassReport {
        evaluations,
        ..SecondPassReport::default()
    };
    let second = match found {
        Ok(Some(second)) => second,
        Ok(None) => {
            summary.refusal = Some(
                "the orbits pointed to a second pass or a shoulder, and the surface has none"
                    .to_string(),
            );
            summary.wall_seconds = started.elapsed().as_secs_f64();
            report.second_pass = Some(summary);
            return;
        }
        Err(error) => {
            let reason = error.to_string();
            for (row, points) in report.results.iter_mut().zip(&points) {
                if *points && has_rate(row) {
                    row.second_pass = Some(SecondPassSummary {
                        share: 1.0,
                        refusal: Some(reason.clone()),
                        ..SecondPassSummary::default()
                    });
                }
            }
            summary.refusal = Some(reason);
            summary.wall_seconds = started.elapsed().as_secs_f64();
            report.second_pass = Some(summary);
            return;
        }
    };
    summary.shoulder = second.kind != Kind::Saddle;
    summary.energy_kcal_mol = Some(second.energy * HARTREE_TO_KCAL_MOL);
    summary.distance_angstrom = Some(second.distance * BOHR_TO_ANGSTROM);
    summary.coordinates_angstrom = system.molecule.then(|| {
        (second.x.chunks_exact(3))
            .map(|atom| [0, 1, 2].map(|i| atom[i] * BOHR_TO_ANGSTROM))
            .collect()
    });
    summary.wall_seconds = started.elapsed().as_secs_f64();
    report.second_pass = Some(summary);
    // The path close to the crossover starts from the same orbit in every run, and is
    // the same for all rows that need it.
    let mut close: Option<Result<Anchor, String>> = None;
    let rows = report.results.iter_mut().zip(probes).zip(points);
    for (((row, probe), points), beta) in rows.zip(betas) {
        let share = second.share(beta);
        let alone = !has_rate(row);
        // The rest of a share below one is that of a rate which such a row does not have.
        let served = if alone {
            waits(row) && share == 1.0
        } else {
            share > 0.0
        };
        if !points || !served || integrated_formula(row).is_some() {
            continue;
        }
        let start = probe.as_ref().or(warmest.as_ref()).filter(|_| !alone);
        let started = Instant::now();
        let (rate, evaluations) = counted(pes, monitor, |pes| {
            let mut anchor = |pes: &mut _| {
                let known = close.get_or_insert_with(|| {
                    let mut known =
                        Err("no orbit leads to the path that serves both passes".to_string());
                    for start in warmest.iter().chain(&coldest) {
                        known =
                            Anchor::new(pes, system, hessian, start.beta, &start.orbit, &second)
                                .map_err(|error| error.to_string());
                        if known.is_ok() {
                            break;
                        }
                    }
                    known
                });
                known.clone().map_err(SiError::runtime)
            };
            let orbit = start.map(|start| &start.orbit);
            shared_rate(
                pes,
                system,
                hessian,
                beta,
                orbit,
                &second,
                share,
                &mut anchor,
            )
        });
        row.second_pass = Some(match rate {
            Ok(rate) => {
                if row.anharmonic.is_some() {
                    row.anharmonic = Some(AnharmonicSummary::refused(
                        "the correction is that of one orbit, and the rate is over two passes"
                            .to_string(),
                    ));
                }
                if alone {
                    take_over(
                        row,
                        rate.ln_kappa,
                        rate.model + rate.numerical,
                        rate.numerical,
                    );
                }
                SecondPassSummary {
                    share,
                    ln_kappa: Some(rate.ln_kappa),
                    bar: SecondPassBar {
                        total: Some(rate.model + rate.numerical),
                        model: Some(rate.model),
                        numerical: Some(rate.numerical),
                    },
                    weight: Some(rate.second_side),
                    ridge_kcal_mol: Some(rate.ridge * HARTREE_TO_KCAL_MOL),
                    hessians: rate.hessians,
                    evaluations,
                    refusal: None,
                }
            }
            Err(error) => SecondPassSummary {
                share,
                evaluations,
                refusal: Some(error.to_string()),
                ..SecondPassSummary::default()
            },
        });
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
}

/// The second pass or the shoulder, or `None` where the surface has neither. An error says
/// that there is one and that no search found its place.
fn search<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    hessian: &[f64],
    pointer: &Pointer,
    [slowest, hottest]: [f64; 2],
) -> Result<Option<Pass>, SiError> {
    let start = match second_valley(pes, system, hessian, pointer, hottest)? {
        Valley::Second(start) => start,
        Valley::Shoulder(pass) => return Ok((!straightens(system, &pass.x)?).then_some(pass)),
        Valley::Rises => return Ok(None),
    };
    let found = locate_within(
        pointer.distance.max(0.5),
        Target::Saddle,
        pes,
        &start,
        system.masses,
        system.molecule,
        system.periodic,
        None,
        slowest,
    );
    let why = match found {
        Ok(search) => {
            let (x, energy) = match search.found {
                Some(found) => (found.x, found.energy),
                None => (start.clone(), pes.settled(&start)?.0),
            };
            match compare(system, hessian, &x, energy, pointer)? {
                Other::Second(pass) => {
                    return Ok((!straightens(system, &pass.x)?).then_some(pass));
                }
                Other::Same => "the search led back to the first one".to_string(),
            }
        }
        Err(error) => error.to_string(),
    };
    let distance =
        (start.iter().zip(system.x_ts)).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
    Err(SiError::runtime(format!(
        "the potential has a second valley beside the saddle, about {:.2} angstrom away, and no \
         saddle was found there: {why}",
        distance * BOHR_TO_ANGSTROM
    )))
}
