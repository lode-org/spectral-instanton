//! A second pass or a shoulder beside the saddle of the input, and the rate over both.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{
    counted, integrated_formula, is_asked, take_over, waits, UniformCalls, WIDEST_BAR,
};
use super::rate_constant::HARTREE_TO_KCAL_MOL;
use super::saddle::{locate_within, Target};
use super::{
    effective_temperature, row_is_refused, AnharmonicSummary, RateRecord, SurfaceSnapshot,
    WorkflowCommand, WorkflowConfig, WorkflowReport,
};
use crate::loose_modes::LooseModes;
use crate::ridge_line::{self, RidgeLine};
use crate::two_passes::{
    between, compare, holds_both, image, pointer, second_valley, shared_rate, straightens, Anchor,
    Kind, Other, Pass, Pointer, Probe, Shared, Valley,
};
use crate::uniform_rate::known_saddle;
use crate::units::BOHR_TO_ANGSTROM;
use crate::{ColdSystem, CrossoverFamily, Pes, SiError, KB_DEFAULT};

/// The second pass or the shoulder, or why the one that the orbits point to was not found. Absent
/// where nothing points to one.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SecondPassReport {
    /// Whether the potential only gets flat there and has no saddle of its own.
    pub shoulder: bool,
    /// Whether it is the saddle of a free molecule again in another place, such as its mirror
    /// image. The symmetry number of the saddle counts both, so `ln_kappa` is for each of them.
    pub image: bool,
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
    /// See [`SecondPassReport::image`].
    #[serde(skip)]
    pub image: bool,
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
    /// Whether the orbit of the row is one for both images, and its own rate has both.
    #[serde(skip)]
    pub in_orbit: bool,
    /// Behind `bar.soft_modes`, or why it is not known.
    #[serde(skip)]
    pub soft_modes: Option<Result<f64, String>>,
}

/// An estimate, not a bound.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SecondPassBar {
    pub total: Option<f64>,
    /// What the steepest descent in every other coordinate leaves out.
    pub model: Option<f64>,
    pub numerical: Option<f64>,
    /// What the modes softer than the barrier do at the saddle, without the motion between
    /// the passes. It is not in `total`. The bar of `recommended` has it where that of the
    /// rate without the second pass has such a part.
    pub soft_modes: Option<f64>,
    /// Where a line along a vibration of the saddle shows the second pass and the rate over
    /// both was not found: what the levels on that line change in `ln κ`. It is in the bar of
    /// `recommended` then.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_the_line: Option<f64>,
}

/// Follows the pointers of the rows to a second pass, and puts the rate over both
/// passes into every row that has a rate, and into one next to or above the crossover whose
/// orbits do not fix one. A row without an orbit takes those of the `family`. Where a row has
/// no pointer, or the pointers led to nothing, the run takes two energies along each vibration
/// of the saddle, which show a low ridge that no orbit leans over. A run that finds none
/// reports nothing.
pub(super) fn add<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    probes: &[Option<Probe>],
    family: Option<&CrossoverFamily>,
    soft: Option<LooseModes>,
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
        || is_linear(system)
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
            // Those of the family only where this row alone would have them too.
            let near = family.is_some_and(|family| {
                *beta < CrossoverFamily::OWN_ORBIT_FROM * family.beta_c || probe.is_none()
            });
            let shared = (coldest.as_ref()).filter(|_| near && (has_rate(row) || waits(row)));
            // The pointer is a look at numbers that are there. Where they do not allow
            // it, the row stays as it is. The orbit of a row next to the crossover is too
            // small to say much.
            probe.iter().chain(shared).find_map(|probe| {
                let found = pointer(system, hessian, *beta, probe).ok()??;
                let bend = straightens(system, &found.start).unwrap_or(false);
                (!bend).then_some((probe.depth, found))
            })
        })
        .collect();
    // The orbit that leads farthest away from the saddle knows most of the rest.
    let first = (pointers.iter().flatten()).max_by(|(a, _), (b, _)| a.total_cmp(b));
    let started = Instant::now();
    let slowest = betas.iter().fold(0.0_f64, |most, beta| most.max(*beta));
    let hottest = betas
        .iter()
        .fold(f64::INFINITY, |least, beta| least.min(*beta));
    let slowest = 2.0 * std::f64::consts::PI / slowest;
    let mut summary = SecondPassReport {
        evaluations: UniformCalls {
            hessians: (report.crossover.as_ref())
                .and_then(|own| own.evaluations.hessians.map(|_| 0)),
            ..UniformCalls::default()
        },
        ..SecondPassReport::default()
    };
    let mut found = first.map(|(_, first)| {
        let (found, calls) = counted(pes, monitor, |pes| {
            search(pes, system, hessian, first, [slowest, hottest], false)
        });
        summary.evaluations.add(calls);
        found
    });
    // This does not depend on the temperature, so that a row alone has what it has in a list.
    let open = (pointers.iter().zip(&report.results))
        .any(|(pointer, row)| pointer.is_none() && (has_rate(row) || waits(row)));
    let mut line = None;
    let mut beside = Beside::default();
    if open || !matches!(found, Some(Ok(Search::Pass(_)))) {
        let (seen, calls) = counted(pes, monitor, |pes| ridge_line::look(pes, system, hessian));
        summary.evaluations.add(calls);
        // An energy that the surface does not give leaves the rows as they are.
        line = seen.ok().flatten();
        beside.line = Some(line.clone());
        if let Some(line) = line
            .as_ref()
            .filter(|_| !matches!(found, Some(Ok(Search::Pass(_)))))
        {
            let (there, calls) = counted(pes, monitor, |pes| {
                search(
                    pes,
                    system,
                    hessian,
                    &line.pointer,
                    [slowest, hottest],
                    true,
                )
            });
            summary.evaluations.add(calls);
            found = match there {
                Ok(Search::TurnedOver) => found,
                there => Some(there),
            };
        }
    }
    let Some(found) = found else {
        if let Some(shared) = &mut report.crossover {
            shared.evaluations.add(summary.evaluations);
        }
        return;
    };
    let points: Vec<bool> = (pointers.iter())
        .map(|pointer| pointer.is_some() || line.is_some())
        .collect();
    let second = match found {
        Ok(Search::Pass(second)) => second,
        Ok(Search::None | Search::TurnedOver) => {
            summary.refusal = Some(
                "the orbits pointed to a second pass or a shoulder, and the surface has none that \
                 is low enough to be one motion with the saddle"
                    .to_string(),
            );
            summary.wall_seconds = started.elapsed().as_secs_f64();
            report.second_pass = Some(summary);
            return;
        }
        Err(error) => {
            let reason = error.to_string();
            let rows = report.results.iter_mut().zip(&points).zip(&betas);
            for ((row, points), beta) in rows {
                if *points && has_rate(row) {
                    let (on_the_line, calls) = counted(pes, monitor, |pes| {
                        Ok(beside.change(pes, system, hessian, *beta))
                    });
                    summary.evaluations.add(calls);
                    row.second_pass = Some(SecondPassSummary {
                        share: 1.0,
                        bar: SecondPassBar {
                            on_the_line: on_the_line.ok().flatten(),
                            ..SecondPassBar::default()
                        },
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
    summary.shoulder = matches!(second.kind, Kind::Shoulder { .. });
    summary.image = second.kind == Kind::Image;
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
    let direction = between(system, &second);
    let mut soft = soft.map(Ok);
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
                    let orbits = warmest.iter().chain(&coldest);
                    let starts = orbits.map(|start| Some((&start.orbit, start.beta)));
                    let mut known = Err(String::new());
                    for start in starts.chain([None]) {
                        known = Anchor::new(pes, system, hessian, start, &second)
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
            .and_then(with_known_error)
        });
        row.second_pass = Some(match rate {
            Ok(rate) => {
                let soft = soft.get_or_insert_with(|| {
                    let (soft, calls) = counted(pes, monitor, |pes| {
                        let modes = known_saddle(pes, system, &mut Some(hessian.clone()))?;
                        LooseModes::new(pes, system, &modes)
                    });
                    if let Some(summary) = &mut report.second_pass {
                        summary.evaluations.add(calls);
                    }
                    soft.map_err(|error| error.to_string())
                });
                let soft_modes = (soft.as_ref().map_err(String::clone)).and_then(|soft| {
                    let size = direction
                        .as_ref()
                        .map(|slope| soft.size_across(beta, slope));
                    size.unwrap_or_else(|error| Err(SiError::runtime(error.to_string())))
                        .map_err(|error| error.to_string())
                });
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
                    image: second.kind == Kind::Image,
                    ln_kappa: Some(rate.ln_kappa),
                    bar: SecondPassBar {
                        total: Some(rate.model + rate.numerical),
                        model: Some(rate.model),
                        numerical: Some(rate.numerical),
                        soft_modes: soft_modes.as_ref().ok().copied(),
                        on_the_line: None,
                    },
                    weight: Some(rate.second_side),
                    ridge_kcal_mol: Some(rate.ridge * HARTREE_TO_KCAL_MOL),
                    hessians: rate.hessians,
                    evaluations,
                    refusal: None,
                    in_orbit: false,
                    soft_modes: Some(soft_modes),
                }
            }
            Err(error) => {
                let (on_the_line, calls) = counted(pes, monitor, |pes| {
                    Ok(beside.change(pes, system, hessian, beta))
                });
                let mut evaluations = evaluations;
                evaluations.add(calls);
                SecondPassSummary {
                    share,
                    bar: SecondPassBar {
                        on_the_line: on_the_line.ok().flatten().map(|change| share * change),
                        ..SecondPassBar::default()
                    },
                    in_orbit: (probe.as_ref().filter(|_| second.kind == Kind::Image)).is_some_and(
                        |own| holds_both(system, &second, &own.orbit).unwrap_or(false),
                    ),
                    evaluations,
                    refusal: Some(error.to_string()),
                    ..SecondPassSummary::default()
                }
            }
        });
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
}

/// A rate whose bar leaves everything open is none, and the one of the orbit stays.
fn with_known_error(rate: Shared) -> Result<Shared, SiError> {
    let bar = rate.model + rate.numerical;
    if bar <= WIDEST_BAR {
        return Ok(rate);
    }
    Err(SiError::runtime(format!(
        "its error of {bar:.1} says nothing about it"
    )))
}

/// What the levels on the line over a low ridge say of a rate that has only one pass.
#[derive(Default)]
struct Beside {
    /// `None` before the look.
    line: Option<Option<RidgeLine>>,
    levels: Option<Result<Vec<f64>, SiError>>,
}

impl Beside {
    fn change<P: Pes>(
        &mut self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        hessian: &[f64],
        beta: f64,
    ) -> Option<f64> {
        let look = || ridge_line::look(pes, system, hessian).ok().flatten();
        let line = self.line.get_or_insert_with(look).as_ref()?;
        if !line.measures {
            return None;
        }
        let levels = self.levels.get_or_insert_with(|| line.levels(pes, system));
        let change = line.change(levels.as_ref().ok()?, beta).abs();
        change.is_finite().then_some(change)
    }
}

/// Where a search from a [`Pointer`] ends.
enum Search {
    Pass(Pass),
    /// At the first pass turned over about a line.
    TurnedOver,
    /// The surface has nothing low enough there.
    None,
}

/// The bends of a linear saddle belong together, and the orbits that leave it can bend to
/// any side: no single place lies beside it.
fn is_linear(system: &ColdSystem<'_>) -> bool {
    matches!(
        crate::cold::system_motion(system),
        Ok(crate::spectral::ExternalMotion::Molecule { linear: true })
    )
}

/// The image of the saddle at `x` or farther on, where the way there stays low at `beta`.
fn joined_image<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    hessian: &[f64],
    x: &[f64],
    beta: f64,
) -> Result<Option<Pass>, SiError> {
    let Some(pass) = image(system, hessian, x, true)? else {
        return Ok(None);
    };
    let joined = !straightens(system, &pass.x)? && pass.is_joined(pes, system, beta)?;
    Ok(joined.then_some(pass))
}

/// The second pass or the shoulder. An error says that there is one and that no search found
/// its place. `behind_ridge` says that the pointer is a low place that the surface showed, and
/// not one that an orbit points to.
fn search<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    hessian: &[f64],
    pointer: &Pointer,
    [slowest, hottest]: [f64; 2],
    behind_ridge: bool,
) -> Result<Search, SiError> {
    let unless_turned = |pass: Pass| {
        Ok(if straightens(system, &pass.x)? {
            Search::TurnedOver
        } else {
            Search::Pass(pass)
        })
    };
    let valley = match second_valley(pes, system, hessian, pointer, hottest) {
        // The ridge before that place can be too high for the floor to be followed over it.
        Ok(Valley::Rises) if behind_ridge => Valley::Second(pointer.start.clone()),
        Ok(valley) => valley,
        // The floor can turn too much to be followed to a place that the symmetry gives.
        Err(error) => {
            let pass = joined_image(pes, system, hessian, &pointer.start, hottest)?;
            return pass.map(Search::Pass).ok_or(error);
        }
    };
    let start = match valley {
        // No search has to find out that the valley is that of the first pass turned over.
        Valley::Second(start) if straightens(system, &start)? => return Ok(Search::TurnedOver),
        Valley::Second(start) => start,
        Valley::Shoulder(pass) => return unless_turned(pass),
        Valley::Rises => return Ok(Search::None),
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
                None => {
                    let pass = joined_image(pes, system, hessian, &start, hottest)?;
                    if let Some(pass) = pass {
                        return Ok(Search::Pass(pass));
                    }
                    (start.clone(), pes.settled(&start)?.0)
                }
            };
            match compare(system, hessian, &x, energy, &start, pointer)? {
                Other::Second(pass) => return unless_turned(pass),
                Other::Same => "the search led back to the first one".to_string(),
            }
        }
        Err(error) => error.to_string(),
    };
    // A soft mode can lead the search away from a saddle whose place the symmetry gives.
    if let Some(pass) = joined_image(pes, system, hessian, &start, hottest)? {
        return Ok(Search::Pass(pass));
    }
    let distance =
        (start.iter().zip(system.x_ts)).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
    Err(SiError::runtime(format!(
        "the potential has a second valley beside the saddle, about {:.2} angstrom away, and no \
         saddle was found there: {why}",
        distance * BOHR_TO_ANGSTROM
    )))
}

#[cfg(test)]
mod tests {
    use super::super::{crossover, execute, run_generic, Formula, Geometry, UNCERTAIN};
    use super::*;
    use crate::PesDeriv;

    const AMU: f64 = 1822.888486;

    /// A proton on a barrier along `x` with two passes in `y`, `depth` between them in
    /// kcal/mol, and a twist `t` that is softer over one of them. Its rates are known from
    /// all states of the three coordinates.
    struct TwoPasses {
        depth: f64,
        /// `false` for the same barrier with one pass, harmonic in `y`.
        two: bool,
    }

    impl TwoPasses {
        fn at(&self, q: &[f64]) -> (f64, [f64; 3], [f64; 9]) {
            const KCAL: f64 = 1.0 / HARTREE_TO_KCAL_MOL;
            const WIDTH: f64 = 0.8;
            const APART: f64 = 0.362;
            const TURN: f64 = 0.08;
            let mass = AMU;
            let square = |wavenumber: f64| (wavenumber / 219_474.63).powi(2);
            let (x, y, t) = (q[0], q[1], q[2]);
            let tanh = (x / WIDTH).tanh();
            let c = 1.0 - tanh * tanh;
            let c1 = -2.0 * c * tanh / WIDTH;
            let c2 = (4.0 * c * tanh * tanh - 2.0 * c * c) / (WIDTH * WIDTH);
            let k = mass * square(720.0);
            let w = [0.5 * k * y * y, k * y, k];
            let g = if self.two {
                let z = y / APART;
                let (high, tilt) = (0.6 * KCAL, -0.6 * self.depth * KCAL);
                [
                    high * (z * z - 1.0).powi(2) + tilt * z,
                    (4.0 * high * z * (z * z - 1.0) + tilt) / APART,
                    high * (12.0 * z * z - 4.0) / (APART * APART),
                ]
            } else {
                w
            };
            let a = [6.26 * KCAL + g[0] - w[0], g[1] - w[1], g[2] - w[2]];
            let soft = |z: f64| TURN * z.exp().ln_1p();
            let u = (APART - y) / TURN;
            let f = 1.0 / (1.0 + (-u).exp());
            let (far, here, free) = (square(250.0), square(150.0), square(400.0));
            let kt = (far - here) / (soft(2.0 * APART / TURN) - soft(0.0));
            let twist = [
                here - kt * soft(0.0) + kt * soft(u),
                -kt * f,
                kt * f * (1.0 - f) / TURN,
            ];
            let h = 0.5 * mass * t * t;
            let all = free * (1.0 - c) + c * twist[0];
            let energy = w[0] + c * a[0] + h * all;
            let gradient = [
                c1 * a[0] + h * c1 * (twist[0] - free),
                w[1] + c * a[1] + h * c * twist[1],
                mass * t * all,
            ];
            let xy = c1 * a[1] + h * c1 * twist[1];
            let xt = mass * t * c1 * (twist[0] - free);
            let yt = mass * t * c * twist[1];
            let hessian = [
                c2 * a[0] + h * c2 * (twist[0] - free),
                xy,
                xt,
                xy,
                w[2] + c * a[2] + h * c * twist[2],
                yt,
                xt,
                yt,
                mass * all,
            ];
            (energy, gradient, hessian)
        }

        /// The pass on the side of positive `y`.
        fn saddle(&self) -> Vec<f64> {
            let mut y = if self.two { 0.3 } else { 0.0 };
            for _ in 0..50 {
                let (_, gradient, hessian) = self.at(&[0.0, y, 0.0]);
                y -= gradient[1] / hessian[4];
            }
            vec![0.0, y, 0.0]
        }

        fn rates(&self, temperatures: &[f64]) -> WorkflowReport {
            let saddle = self.saddle();
            let mut pes = Self { ..*self };
            report_of(&mut pes, &saddle, self.at(&saddle).0, temperatures)
        }
    }

    fn report_of<P: Pes + Send>(
        pes: &mut P,
        saddle: &[f64],
        energy: f64,
        temperatures: &[f64],
    ) -> WorkflowReport {
        let read = |text: String| toml::from_str::<WorkflowConfig>(&text).expect("config");
        let start =
            read("temperatures = [300.0]\n[system]\nname = \"p\"\n[pes]\nkind = \"proton\"".into());
        let mut report = execute(&start, WorkflowCommand::Rate).expect("report");
        report.results.clear();
        (report.crossover, report.second_pass) = (None, None);
        let config = read(format!(
            "temperatures = {temperatures:?}\n[system]\nname = \"two passes\"\n[pes]\nkind = \
                 \"cbe\"\nlibrary = \"not opened\""
        ));
        let geometry = Geometry {
            symbols: vec!["H".to_string()],
            coordinates_bohr: saddle.to_vec(),
            masses_au: vec![AMU; saddle.len()],
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: Vec::new(),
        };
        let command = WorkflowCommand::Rate;
        run_generic(&config, command, &geometry, energy, pes, &mut report);
        report
    }

    impl Pes for TwoPasses {
        fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let all: Vec<_> = xs.chunks_exact(n_dof).map(|x| self.at(x)).collect();
            PesDeriv {
                energy: all.iter().map(|at| at.0).collect(),
                gradient: (deriv > 0).then(|| all.iter().flat_map(|at| at.1).collect()),
                hessian: (deriv > 1).then(|| all.iter().flat_map(|at| at.2).collect()),
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let rows = self.at(x).2;
            let along = |row: &[f64]| row.iter().zip(v).map(|(h, v)| h * v).sum();
            Ok(rows.chunks_exact(3).map(along).collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    fn rate(row: &RateRecord) -> (Formula, f64, f64) {
        let best = (row.recommended.as_ref()).unwrap_or_else(|| panic!("{:?}", row.refusal));
        (best.formula, best.ln_kappa, best.bar.expect("a bar"))
    }

    /// Above, at and below the crossover of the saddle, 193.3 K and 86.1 K here.
    /// The orbit of the saddle alone is up to 2.4 away.
    #[test]
    fn the_rate_over_two_passes_has_the_exact_one_in_its_bar() {
        let cases = [
            (0.05, false, [(212.6, 3.067), (125.6, 8.421)]),
            // The orbits of the saddle fix no rate at 137.7 K.
            (5.0, true, [(137.7, 2.032), (87.8, 5.497)]),
        ];
        for (depth, shoulder, exact) in cases {
            let kelvin: Vec<f64> = exact.iter().map(|(kelvin, _)| *kelvin).collect();
            let report = TwoPasses { depth, two: true }.rates(&kelvin);
            let found = report.second_pass.as_ref().expect("a second place");
            assert_eq!((found.shoulder, &found.refusal), (shoulder, &None));
            for (row, (kelvin, exact)) in report.results.iter().zip(exact) {
                let (formula, ln_kappa, bar) = rate(row);
                assert_eq!((formula, row.status), (Formula::TwoPasses, "ok"));
                let off = (ln_kappa - exact).abs();
                assert!(
                    off < bar && off < 0.3 && bar < 0.75,
                    "{kelvin} K: {ln_kappa} ± {bar}, exact {exact}"
                );
            }
        }
    }

    #[test]
    fn a_temperature_alone_has_the_rate_that_it_has_in_a_list() {
        let pes = TwoPasses {
            depth: 0.05,
            two: true,
        };
        let kelvin = [212.6, 125.6];
        let list = pes.rates(&kelvin);
        for (row, kelvin) in list.results.iter().zip(kelvin) {
            let alone = pes.rates(&[kelvin]);
            let (a, b) = (rate(row), rate(&alone.results[0]));
            assert!(
                (a.1 - b.1).abs() < 1.0e-3 && (a.2 - b.2).abs() < 1.0e-2,
                "{kelvin} K: {a:?} and {b:?}"
            );
        }
    }

    /// Two mirror images with a ridge between them, and a surface that is the same on both
    /// sides, so that no orbit leans over.
    struct Uncoupled {
        /// Height of the ridge in kcal/mol, and half the way between the passes in bohr.
        ridge: f64,
        apart: f64,
        /// Whether the surface refuses gradients beyond the ridge, so that no search ends.
        closed: bool,
    }

    impl Uncoupled {
        /// A ridge of 0.21 quanta.
        const LOW: Self = Self {
            ridge: 0.6,
            apart: 0.45,
            closed: false,
        };

        fn at(&self, q: &[f64]) -> (f64, [f64; 2], [f64; 4]) {
            const KCAL: f64 = 1.0 / HARTREE_TO_KCAL_MOL;
            const WIDTH: f64 = 0.8;
            let tanh = (q[0] / WIDTH).tanh();
            let c = 1.0 - tanh * tanh;
            let c1 = -2.0 * c * tanh / WIDTH;
            let c2 = (4.0 * c * tanh * tanh - 2.0 * c * c) / (WIDTH * WIDTH);
            let (height, ridge) = (8.0 * KCAL, self.ridge * KCAL);
            let z = q[1] / self.apart;
            let across = [
                ridge * (z * z - 1.0).powi(2),
                4.0 * ridge * z * (z * z - 1.0) / self.apart,
                ridge * (12.0 * z * z - 4.0) / self.apart.powi(2),
            ];
            (
                height * c + across[0],
                [height * c1, across[1]],
                [height * c2, 0.0, 0.0, across[2]],
            )
        }

        fn rates(&self, kelvin: &[f64]) -> WorkflowReport {
            let x = [0.0, self.apart];
            let mut pes = Self { ..*self };
            report_of(&mut pes, &x, self.at(&x).0, kelvin)
        }
    }

    impl Pes for Uncoupled {
        fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let all: Vec<_> = xs.chunks_exact(n_dof).map(|x| self.at(x)).collect();
            let refused = |x: &[f64]| self.closed && deriv > 0 && x[1] < -0.1;
            let lost = xs.chunks_exact(n_dof).any(refused);
            let kept = |value: f64| if lost { f64::NAN } else { value };
            PesDeriv {
                energy: all.iter().map(|at| at.0).collect(),
                gradient: (deriv > 0).then(|| all.iter().flat_map(|at| at.1.map(kept)).collect()),
                hessian: (deriv > 1).then(|| all.iter().flat_map(|at| at.2.map(kept)).collect()),
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let rows = self.at(x).2;
            let along = |row: &[f64]| row.iter().zip(v).map(|(h, v)| h * v).sum();
            Ok(rows.chunks_exact(2).map(along).collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_low_ridge_that_no_orbit_leans_over_is_found() {
        let kelvin = [260.0, 170.0];
        let pes = Uncoupled::LOW;
        let list = pes.rates(&kelvin);
        let found = list.second_pass.as_ref().expect("a second pass");
        assert_eq!((&found.refusal, found.shoulder), (&None, false));
        for (row, kelvin) in list.results.iter().zip(kelvin) {
            let (formula, ln_kappa, bar) = rate(row);
            assert_eq!((formula, row.status), (Formula::TwoPasses, "ok"));
            let alone = rate(&pes.rates(&[kelvin]).results[0]);
            assert!((ln_kappa - alone.1).abs() < 1.0e-3 && (bar - alone.2).abs() < 1.0e-2);
        }
    }

    #[test]
    fn a_pass_behind_a_ridge_of_two_quanta_is_found() {
        let pes = Uncoupled {
            ridge: 16.0,
            apart: 0.9,
            closed: false,
        };
        let row = &pes.rates(&[260.0]).results[0];
        let second = row.second_pass.as_ref().expect("a second pass");
        assert_eq!((&second.refusal, row.status), (&None, "ok"));
        assert_eq!(rate(row).0, Formula::TwoPasses);
    }

    #[test]
    fn a_pass_behind_a_ridge_of_five_quanta_is_found() {
        // Quanta are `apart·(m·ridge/8)^½`.
        let ridge = 8.0 * (5.0_f64 / 0.9).powi(2) / AMU * HARTREE_TO_KCAL_MOL;
        let pes = Uncoupled {
            ridge,
            apart: 0.9,
            closed: false,
        };
        let row = &pes.rates(&[260.0]).results[0];
        let second = row.second_pass.as_ref().expect("a second pass");
        assert_eq!((&second.refusal, row.status), (&None, "ok"));
        assert_eq!(rate(row).0, Formula::TwoPasses);
    }

    #[test]
    fn a_row_just_before_the_anchor_has_a_rate_in_line_with_its_neighbours() {
        // The path of the anchor ends at 1.3480 times the crossover here, not at 1.35, and the
        // rows at 151.7 and 151.6 K lie between the two.
        let pes = TwoPasses {
            depth: 0.6,
            two: true,
        };
        let report = pes.rates(&[151.8, 151.7, 151.6, 151.5]);
        let ln_kappa: Vec<f64> = report
            .results
            .iter()
            .map(|row| {
                let second = row.second_pass.as_ref().expect("a second pass");
                assert_eq!((&second.refusal, row.status), (&None, "ok"));
                let (formula, ln_kappa, _) = rate(row);
                assert_eq!(formula, Formula::TwoPasses);
                ln_kappa
            })
            .collect();
        for pair in ln_kappa.windows(2) {
            let step = pair[1] - pair[0];
            assert!((step - 0.007).abs() < 0.002, "{ln_kappa:?}");
        }
    }

    #[test]
    fn a_pass_behind_a_low_ridge_that_no_search_finds_makes_the_row_uncertain() {
        let kelvin = [260.0, 170.0];
        let open = Uncoupled::LOW.rates(&kelvin);
        let lost = Uncoupled {
            closed: true,
            ..Uncoupled::LOW
        }
        .rates(&kelvin);
        for (row, open) in lost.results.iter().zip(&open.results) {
            let (formula, ln_kappa, bar) = rate(row);
            assert!(row.status == UNCERTAIN && formula != Formula::TwoPasses);
            let second = row.second_pass.as_ref().expect("a second pass");
            let change = second.bar.on_the_line.expect("levels on the line");
            assert!(change > 0.1 && bar > change);
            assert!((rate(open).1 - ln_kappa).abs() < bar);
            let why = row.warning.as_deref().unwrap_or("");
            assert!(
                why.contains("second pass") && why.contains("levels"),
                "{why}"
            );
        }
    }

    #[test]
    fn a_rate_whose_bar_says_nothing_is_none() {
        let known = |model| {
            with_known_error(Shared {
                ln_kappa: 72.3,
                numerical: 0.1,
                model,
                hessians: 12,
                second_side: 0.9,
                ridge: 1.0e-3,
            })
        };
        assert!(known(4.0).is_ok());
        let why = known(136.0).err().expect("no rate").to_string();
        assert!(why.contains("136.1"), "{why}");
    }

    #[test]
    fn a_saddle_with_one_pass_is_not_searched() {
        let report = TwoPasses {
            depth: 0.0,
            two: false,
        }
        .rates(&[260.0, 180.0, 130.0]);
        assert!(report.second_pass.is_none());
        for row in &report.results {
            assert!(row.second_pass.is_none() && rate(row).0 != Formula::TwoPasses);
        }
    }

    fn settle(row: &mut RateRecord) {
        let config = toml::from_str(
            "temperatures = [150.0]\n[system]\nname = \"p\"\n[pes]\nkind = \"proton\"",
        );
        crossover::settle_counts(&config.expect("config"), row, 0.0);
    }

    #[test]
    fn a_share_moves_the_rate_and_a_wide_bar_does_not() {
        let pes = TwoPasses {
            depth: 0.0,
            two: false,
        };
        let row = pes.rates(&[130.0]).results.remove(0);
        let (own, ln_kappa, bar) = rate(&row);
        let with = |share: f64, shift: f64, error: f64| {
            let mut row = row.clone();
            row.second_pass = Some(SecondPassSummary {
                share,
                ln_kappa: Some(ln_kappa + shift),
                bar: SecondPassBar {
                    total: Some(error),
                    model: Some(error),
                    numerical: Some(0.0),
                    soft_modes: None,
                    on_the_line: None,
                },
                ..SecondPassSummary::default()
            });
            settle(&mut row);
            rate(&row)
        };
        for share in [1.0, 0.25, 1.0e-3] {
            let (formula, there, error) = with(share, 2.0, 0.5);
            assert_eq!(formula, Formula::TwoPasses);
            assert!((there - ln_kappa - 2.0 * share).abs() < 1.0e-9);
            assert!((error - share * 0.5 - (1.0 - share) * bar).abs() < 1.0e-9);
        }
        assert_eq!(with(1.0, 0.5 * bar, 3.0), (own, ln_kappa, bar));
        assert_eq!(with(1.0, 2.0 * bar, 3.0).0, Formula::TwoPasses);

        // The orbit can be one for both images, so its rate does not stand for this one.
        let mut image = row.clone();
        image.second_pass = Some(SecondPassSummary {
            share: 1.0,
            image: true,
            ln_kappa: Some(ln_kappa + 0.5 * bar),
            bar: SecondPassBar {
                total: Some(3.0),
                numerical: Some(0.0),
                ..SecondPassBar::default()
            },
            ..SecondPassSummary::default()
        });
        settle(&mut image);
        assert_eq!(rate(&image).0, Formula::TwoPasses);
    }

    #[test]
    fn the_numerical_error_has_both_rates_by_their_shares() {
        let pes = TwoPasses {
            depth: 0.0,
            two: false,
        };
        let row = pes.rates(&[130.0]).results.remove(0);
        let (_, ln_kappa, _) = rate(&row);
        let own = row.recommended.as_ref().expect("a rate").numerical;
        let with = |share: f64, error: f64| {
            let mut row = row.clone();
            row.second_pass = Some(SecondPassSummary {
                share,
                ln_kappa: Some(ln_kappa + 2.0),
                bar: SecondPassBar {
                    total: Some(0.5),
                    model: Some(0.5 - error),
                    numerical: Some(error),
                    soft_modes: None,
                    on_the_line: None,
                },
                ..SecondPassSummary::default()
            });
            settle(&mut row);
            let best = crossover::best(&row).expect("a rate");
            best.numerical.expect("a numerical error")
        };
        for share in [0.25, 1.0] {
            // The products are in both.
            let part = with(share, 0.4) - with(share, 0.0);
            assert!((part - 0.4 * share).abs() < 1.0e-9, "{share}: {part}");
            assert!(with(share, 0.0) >= (1.0 - share) * own - 1.0e-9);
        }
    }

    #[test]
    fn the_soft_modes_beside_the_passes_are_in_the_bar_next_to_the_crossover() {
        let pes = TwoPasses {
            depth: 0.0,
            two: false,
        };
        let row = pes.rates(&[130.0]).results.remove(0);
        let with = |formula: Formula, share: f64| {
            let mut row = row.clone();
            row.unsettled.as_mut().expect("a rate").formula = formula;
            row.uniform.as_mut().expect("a rate").soft_modes = Some(Ok(0.3));
            row.second_pass = (share > 0.0).then(|| SecondPassSummary {
                share,
                ln_kappa: Some(3.0),
                bar: SecondPassBar {
                    total: Some(0.5),
                    model: Some(0.5),
                    numerical: Some(0.0),
                    soft_modes: Some(0.2),
                    on_the_line: None,
                },
                soft_modes: Some(Ok(0.2)),
                ..SecondPassSummary::default()
            });
            settle(&mut row);
            rate(&row).2
        };
        let part = |share: f64| with(Formula::Uniform, share) - with(Formula::Plain, share);
        for (share, part) in [0.0, 0.5, 1.0].map(|share| (share, part(share))) {
            assert!((part - 0.3 + 0.1 * share).abs() < 1.0e-9, "{share}: {part}");
        }
    }

    #[test]
    fn a_row_whose_second_pass_was_lost_is_uncertain() {
        let pes = TwoPasses {
            depth: 0.05,
            two: true,
        };
        let mut row = pes.rates(&[150.0]).results.remove(0);
        row.second_pass = Some(SecondPassSummary {
            share: 1.0,
            refusal: Some("no path".to_string()),
            ..SecondPassSummary::default()
        });
        settle(&mut row);
        let best = row.recommended.as_ref().expect("a rate");
        assert_eq!((row.status, best.bar), (UNCERTAIN, None));
        assert!(row.warning.is_some_and(|why| why.contains("no path")));
    }

    #[test]
    fn the_path_next_to_the_crossover_is_found_without_an_orbit() {
        let mut pes = TwoPasses {
            depth: 0.05,
            two: true,
        };
        let row = pes.rates(&[212.6]).results.remove(0);
        let with_orbits = row.second_pass.and_then(|second| second.ln_kappa);
        let x = pes.saddle();
        let (e_ts, _, hessian) = pes.at(&x);
        let hessian = hessian.map(|value| value / AMU);
        let system = ColdSystem {
            masses: &[AMU; 3],
            x_ts: &x,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let mut place = x.clone();
        place[1] = -x[1];
        for _ in 0..50 {
            let (_, gradient, hessian) = pes.at(&place);
            place[1] -= gradient[1] / hessian[4];
        }
        let second = Pass {
            kind: Kind::Saddle,
            own: hessian[4],
            energy: pes.at(&place).0 - e_ts,
            distance: x[1] - place[1],
            x: place,
        };
        let beta = 1.0 / (KB_DEFAULT * 212.6);
        let mut anchor = |pes: &mut _| Anchor::new(pes, &system, &hessian, None, &second);
        let found = shared_rate(
            &mut pes,
            &system,
            &hessian,
            beta,
            None,
            &second,
            1.0,
            &mut anchor,
        );
        let [a, b] = [with_orbits, found.ok().map(|found| found.ln_kappa)];
        let [a, b] = [a, b].map(|rate| rate.expect("a rate"));
        assert!((a - b).abs() < 5.0e-3, "{a} and {b}");
    }

    #[test]
    fn a_linear_saddle_is_not_searched() {
        let of = |y: f64| {
            is_linear(&ColdSystem {
                masses: &[AMU; 9],
                x_ts: &[2.5, 0.0, 0.0, 0.0, 0.0, 0.0, -2.5, y, 0.0],
                e_ts: 0.0,
                molecule: true,
                periodic: false,
            })
        };
        assert_eq!([of(0.0), of(0.5)], [true, false]);
    }
}
