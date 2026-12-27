//! All passes of a molecule whose product is held by a bend that curves down at the crossing.
//!
//! The vibrations fall into two groups that do not mix to second order. The bends without a
//! force, and the one vibration that they mix with, have the energies of the engines on a grid.
//! The others have a closed form, and the molecule turns as a rigid body. The trace is the
//! product of these three parts, and the integral over the time has every later pass.
//!
//! The closed form is second order at the crossing. Each state can have it at the bottom of its
//! well instead, which gives four calculations. Between them are all terms of a higher order, and
//! their largest difference goes into the error.
//!
//! A small molecule has separate rotational levels, and its integral may never settle. The
//! reactant is then not left for good. The error also holds the change that these levels make.

use std::cell::Cell;

use faer::c64;

use super::super::bend_grid::{BendLevels, BendSurface, Quality};
use super::super::correlation::{along, Correlation, Surface, Windows, SETTLED};
use super::*;

/// Relative second derivative between two vibrations that counts as mixing, and the largest one
/// that is left out.
const MIXED: f64 = 0.02;
const LARGEST_LEFT_OUT: f64 = 0.15;
/// Most directions of the grid.
const MOST_BENDS: usize = 2;
/// Energy above the lowest one that the levels reach, in `k_B T` and with the zero-point energy.
const CEILING: f64 = 18.0;
/// Lengths of the windows of the integral, in femtoseconds. The first one is two periods of a
/// vibration of 1000 cm⁻¹, so the first pass alone does not look like the end.
const WINDOWS: [f64; 6] = [62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0];
const PER_FEMTOSECOND: f64 = 41.341_373_335;
/// The window of the printed number. The integral has settled there if it does so at all.
const PRINTED: usize = 3;
/// Change of the integral with twice the window from which on it is on its first plateau.
const PLATEAU: f64 = 0.1;
/// Inverse widths of the first pass that hold 95 % of it on each side.
const FIRST_PASS: f64 = 2.0;
/// Steps to the bottom of a state in the other vibrations, the longest one in mass-weighted
/// atomic units, and the slope at the end in hartree over that unit.
const MOST_STEPS: usize = 60;
const LONGEST_STEP: f64 = 8.0;
const FLAT: f64 = 1e-6;

/// The integral over all passes.
#[derive(Clone, Copy, Debug)]
pub(super) struct AllPasses {
    /// Logarithm of the integral over its leading order at the time where the function is
    /// smallest, which is what the rate of a row has.
    pub log: f64,
    /// Holds the integral from its first plateau to the longest window.
    pub error: f64,
    pub settled: bool,
    /// Half of the time that the first pass takes, in femtoseconds.
    pub first_pass: f64,
}

/// The rate of a row and the one with every later pass. The rate of the row stays that of the
/// first pass.
#[derive(Clone, Debug, Serialize)]
pub struct AllPassesRecord {
    /// The rate with every later pass, per second.
    pub rate_per_s: Option<f64>,
    /// This rate over `rate_per_s` of the same row. It does not belong to the instanton, which
    /// has no part of the integral over the time.
    pub factor_of_row_rate: Option<f64>,
    /// Estimated error of the logarithm of both.
    pub ln_error: Option<f64>,
    /// Whether the integral settles. A molecule where it does not has no rate of its own, only
    /// one with a bath or with a second way out of the product.
    pub settled: Option<bool>,
    /// Time before and after the crossing that the rate of the row is from, in femtoseconds.
    pub first_pass_fs: Option<f64>,
    /// Length of the window that this rate is from, in femtoseconds.
    pub window_fs: Option<f64>,
    /// Why there is no number.
    pub refusal: Option<Refusal>,
}

/// The two groups of vibrations, as directions in the internal coordinates of the crossing.
struct Groups {
    bends: Vec<Vec<f64>>,
    others: Vec<Vec<f64>>,
    /// Largest relative second derivative between them.
    left_out: f64,
}

/// One state in one calculation of the trace.
#[derive(Clone)]
struct Part {
    /// The surface of the other vibrations.
    others: Surface,
    bends: BendSurface,
    /// Place of the state in the other vibrations, for the moments of inertia.
    place: Vec<f64>,
}

fn combined(directions: &[Vec<f64>], values: &[f64]) -> Vec<f64> {
    let n = directions[0].len();
    let part = |i: usize| directions.iter().zip(values).map(|(d, x)| d[i] * x).sum();
    (0..n).map(part).collect()
}

/// An orthonormal basis of everything that `directions` do not span.
fn complement(directions: &[Vec<f64>], n: usize) -> Result<Vec<Vec<f64>>, SiError> {
    let part = |i: usize, j: usize| directions.iter().map(|d| d[i] * d[j]).sum::<f64>();
    let within: Vec<f64> = (0..n * n).map(|cell| part(cell / n, cell % n)).collect();
    let (_, columns) = linalg::eigh(&within, n)?;
    let kept = 0..n - directions.len();
    Ok(kept.map(|k| columns.iter().skip(k).step_by(n).copied().collect()).collect())
}

pub(super) fn refused(reason: impl Into<String>) -> NoResult {
    NoResult::new("no-later-passes", reason)
}

impl Groups {
    fn new(internal: &[Quadratic; 2], downward: Vec<Vec<f64>>) -> Result<Self, NoResult> {
        let n = internal[0].gradient.len();
        let mut bends = downward;
        let mut others = complement(&bends, n)?;
        let matrix = |state: usize, others: &[Vec<f64>], bends: &[Vec<f64>]| {
            let all = [others, bends].concat();
            along(internal[state].parts(), &all).2
        };
        let mixing = |others: &[Vec<f64>], bends: &[Vec<f64>]| -> f64 {
            let mut largest = 0.0_f64;
            for state in [0, 1] {
                let cells = matrix(state, others, bends);
                let at = |i: usize, j: usize| cells[i * n + j];
                for (i, j) in (0..others.len()).flat_map(|i| (others.len()..n).map(move |j| (i, j))) {
                    largest = largest.max(at(i, j).abs() / (at(i, i) * at(j, j)).abs().sqrt());
                }
            }
            largest
        };
        if bends.len() < MOST_BENDS && mixing(&others, &bends) > MIXED {
            // The product has the bend as a vibration of its own, so only the reactant mixes it.
            let cells = matrix(0, &others, &bends);
            let last = others.len();
            let row: Vec<f64> = (0..last).map(|i| cells[i * n + last]).collect();
            let size = blue_norm2(&row);
            let row: Vec<f64> = row.iter().map(|part| part / size).collect();
            bends.push(combined(&others, &row));
            others = complement(&bends, n)?;
        }
        if others.is_empty() || bends.len() > MOST_BENDS {
            return Err(refused(format!(
                "the product bends down in {} directions, and a grid has at most {MOST_BENDS} \
                 besides one vibration with a closed form",
                bends.len()
            )));
        }
        // The vibrations of the product are the axes in which the size of a mixing says most.
        let (_, slopes, cells) = along(internal[1].parts(), &others);
        let (_, columns) = linalg::eigh(&cells, slopes.len())?;
        let column = |k: usize| columns.iter().skip(k).step_by(slopes.len()).copied();
        others = (0..slopes.len())
            .map(|k| combined(&others, &column(k).collect::<Vec<_>>()))
            .collect();
        let left_out = mixing(&others, &bends);
        if left_out > LARGEST_LEFT_OUT {
            return Err(refused(format!(
                "the bend that holds the product mixes with more than one other vibration: {left_out:.2} \
                 of their second derivatives is left between the grid and the rest"
            )));
        }
        Ok(Self {
            bends,
            others,
            left_out,
        })
    }
}

impl Molecule {
    /// All passes for the sum over the crossing points. `None` where no product is held along a
    /// downward bend.
    pub(super) fn every_pass(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> Option<AllPassesRecord> {
        let channels = solved.as_ref().ok()?.iter().zip(&self.crossings.kinds);
        let open: Vec<(&Solved, f64)> = channels
            .filter_map(|(solved, kind)| Some((solved.as_ref().ok()?, kind.count as f64)))
            .collect();
        let found: Option<Vec<_>> = open.iter().map(|(one, _)| one.all_passes.as_ref()).collect();
        let found: Result<Vec<&AllPasses>, &NoResult> =
            found?.into_iter().map(Result::as_ref).collect();
        let found = match found {
            Ok(found) => found,
            Err(refusal) => {
                return Some(AllPassesRecord {
                    rate_per_s: None,
                    factor_of_row_rate: None,
                    ln_error: None,
                    settled: None,
                    first_pass_fs: None,
                    window_fs: None,
                    refusal: Some(refusal.refusal()),
                })
            }
        };
        let rates: Vec<f64> = open.iter().map(|(one, count)| count * exp_certified(one.log)).collect();
        let mean = |of: &dyn Fn(&AllPasses) -> f64| {
            let values: Vec<f64> = found.iter().map(|one| of(one)).collect();
            exact_dot_f64(&rates, &values) / exact_sum_f64(&rates)
        };
        let factor = mean(&|one| exp_certified(one.log));
        Some(AllPassesRecord {
            rate_per_s: Some(factor * exact_sum_f64(&rates)),
            factor_of_row_rate: Some(factor),
            ln_error: Some(found.iter().map(|one| one.error).fold(0.0, f64::max)),
            settled: Some(found.iter().all(|one| one.settled)),
            first_pass_fs: Some(found.iter().map(|one| one.first_pass).fold(0.0, f64::max)),
            window_fs: Some(WINDOWS[PRINTED]),
            refusal: None,
        })
    }
}

impl Channel<'_> {
    /// The integral over the time with every later pass, for a product of the engines that is
    /// held along a downward bend without a force. `None` where the product is no such one, and
    /// a refusal where no number can be given.
    pub(super) fn all_passes(
        &self,
        beta: f64,
        cost: &mut Cost,
    ) -> Option<Result<AllPasses, NoResult>> {
        let engines = self.molecule.engines.as_ref()?;
        let product = &self.internal[1];
        let n = product.gradient.len();
        let (curvatures, columns) = linalg::eigh(&product.hessian, n).ok()?;
        let downward: Vec<Vec<f64>> = (0..n)
            .filter(|k| curvatures[*k] < 0.0)
            .map(|k| columns.iter().skip(k).step_by(n).copied().collect())
            .collect();
        if downward.is_empty() {
            return None;
        }
        let masses = coordinate_masses(&self.molecule.masses_amu);
        if !engines.product_holds(&self.molecule.crossing, &masses, cost) {
            return None;
        }
        Some(self.over_the_grid(engines, downward, beta, cost))
    }

    fn over_the_grid(
        &self,
        engines: &Engines,
        downward: Vec<Vec<f64>>,
        beta: f64,
        cost: &mut Cost,
    ) -> Result<AllPasses, NoResult> {
        let states = States {
            channel: self,
            engines,
            groups: Groups::new(&self.internal, downward)?,
            calls: Cell::new(0),
        };
        let found = states.all_passes(beta);
        cost.gradients += states.calls.get();
        cost.hessians += 2;
        found
    }
}

/// The states of the engines around the crossing, in the two groups of vibrations.
struct States<'a> {
    channel: &'a Channel<'a>,
    engines: &'a Engines,
    groups: Groups,
    calls: Cell<usize>,
}

/// Both states, or the first refusal.
fn both<T>(of: impl Fn(usize) -> Result<T, NoResult>) -> Result<[T; 2], NoResult> {
    Ok([of(0)?, of(1)?])
}

impl States<'_> {
    fn all_passes(&self, beta: f64) -> Result<AllPasses, NoResult> {
        let Groups { bends, others, .. } = &self.groups;
        let internal = &self.channel.internal;
        let origin = vec![0.0; internal[0].gradient.len()];
        let axes = both(|state| {
            let (_, _, within) = along(internal[state].parts(), bends);
            Ok(linalg::eigh(&within, bends.len())?)
        })?;
        let ceilings = axes.each_ref().map(|(curvatures, _)| {
            let zero_point = curvatures.iter().map(|k| k.abs().sqrt()).sum::<f64>();
            CEILING / beta + 0.5 * zero_point
        });
        let grids = both(|state| {
            let (curvatures, columns) = &axes[state];
            let axis = |k: usize| columns.iter().skip(k).step_by(bends.len()).copied().collect();
            let axes = (0..curvatures.len()).map(axis);
            let found = BendSurface::new(axes.collect(), ceilings[state], |bend| {
                self.bend(state, &origin, bend)
            })?;
            found.ok_or_else(|| {
                refused(format!(
                    "the {} does not hold the molecule along its bend up to {:.0} kcal/mol",
                    ["reactant", "product"][state],
                    ceilings[state] / KCAL_MOL
                ))
            })
        })?;
        let crossed = both(|state| {
            let surface = along(internal[state].parts(), others);
            let bottom = quadratic_bottom(&surface.1, &surface.2);
            Ok(Part {
                place: bottom.map_or(origin.clone(), |bottom| combined(others, &bottom)),
                bends: grids[state].clone(),
                others: surface,
            })
        })?;
        let wells = both(|state| {
            let (bottom, energy) = self.other_bottom(state, &crossed[state].others.2)?;
            let place = combined(others, &bottom);
            let hessian = self.other_hessian(state, &place)?;
            let at = |bend: &[f64]| self.bend(state, &place, bend);
            Ok(Part {
                others: at_the_crossing(energy, &bottom, hessian),
                bends: grids[state].moved(ceilings[state], at)?,
                place: place.clone(),
            })
        })?;
        let ceiling = ceilings[0].max(ceilings[1]);
        let states = [&crossed, &wells];
        let value = |reactant: usize, product: usize, quality| {
            self.integral([&states[reactant][0], &states[product][1]], ceiling, quality, beta)
        };
        let full = value(0, 0, Quality::Full)?;
        let unsettled = || refused("the integral over the time falls below zero");
        let printed = full.logs[PRINTED].ok_or_else(unsettled)?;
        let mut numerical = self.groups.left_out;
        for quality in [Quality::Coarse, Quality::LowerDegree] {
            let other = value(0, 0, quality)?.logs[PRINTED].ok_or_else(unsettled)?;
            numerical += (other - printed).abs();
        }
        let own = plateau(&full.logs).ok_or_else(unsettled)?;
        let mut others = own.clone();
        for (reactant, product) in [(0, 1), (1, 0), (1, 1)] {
            let found = value(reactant, product, Quality::Full)?;
            others.extend(plateau(&found.logs).ok_or_else(unsettled)?);
        }
        let furthest = |logs: &[f64]| {
            let changes = logs.iter().map(|log| (log - printed).abs());
            changes.fold(0.0, f64::max)
        };
        let levels = full.levels.ok_or_else(unsettled)?.abs();
        Ok(AllPasses {
            log: printed,
            error: numerical + furthest(&others) + levels,
            settled: furthest(&own) + levels < SETTLED,
            first_pass: FIRST_PASS / (full.width * PER_FEMTOSECOND),
        })
    }

    /// Energy and slopes of a state at a place in the internal coordinates.
    fn at(&self, state: usize, place: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.calls.set(self.calls.get() + 1);
        let x = self.channel.geometry(place);
        let (energy, gradient) = self.engines.states[state].borrow_mut().one(&x)?;
        let slope = per_root_mass(&gradient, &self.channel.masses);
        let columns = self.channel.split.internal.columns().into_iter();
        let slopes = columns.map(|column| exact_dot_f64(&column.to_vec(), &slope));
        Ok((energy - self.engines.zero, slopes.collect()))
    }

    /// The same along some directions from a place.
    fn along(
        &self,
        state: usize,
        place: &[f64],
        directions: &[Vec<f64>],
        way: &[f64],
    ) -> Result<(f64, Vec<f64>), SiError> {
        let moved = combined(directions, way);
        let place: Vec<f64> = place.iter().zip(moved).map(|(a, b)| a + b).collect();
        let (energy, slopes) = self.at(state, &place)?;
        Ok((energy, directions.iter().map(|d| exact_dot_f64(d, &slopes)).collect()))
    }

    fn bend(&self, state: usize, place: &[f64], bend: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.along(state, place, &self.groups.bends, bend)
    }

    /// The Hessian in the other vibrations.
    fn other_hessian(&self, state: usize, place: &[f64]) -> Result<Vec<f64>, SiError> {
        let Channel { split, masses, .. } = self.channel;
        let x = self.channel.geometry(place);
        let mut engine = self.engines.states[state].borrow_mut();
        let hessian = engine.checked_hessian(&x, FOUR_CALL_STEP_BOHR)?;
        let hessian = row_major(&split.reduce(&mass_weighted(&hessian, masses)?));
        let flat = vec![0.0; place.len()];
        Ok(along((0.0, &flat, &hessian), &self.groups.others).2)
    }

    /// The integral with the windows of [`WINDOWS`], over its leading order at the time where the
    /// function is smallest.
    fn integral(
        &self,
        parts: [&Part; 2],
        ceiling: f64,
        quality: Quality,
        beta: f64,
    ) -> Result<Windows, NoResult> {
        let levels = BendLevels::new(&parts.map(|part| part.bends.clone()), ceiling, quality)?
            .ok_or_else(|| refused("the bend reaches too far for a grid"))?;
        let surfaces = parts.map(|part| (part.others.0, &part.others.1[..], &part.others.2[..]));
        let correlation = Correlation::new(surfaces, beta)?;
        let bent = |s: f64| levels.log_trace([beta - s, s]);
        let start = self.channel.fixed_correlation(beta);
        let start = start.map_or(0.5 * beta, |(_, time)| time);
        let leading = || {
            let from = [start, 0.1 * beta, 0.5 * beta, 0.9 * beta];
            let from = from.into_iter().find(|s| correlation.log_start(*s).is_some())?;
            let time = correlation.smallest(from, bent)?;
            let curvature = correlation.curvature(time)? + correlation.bend(time, |s| Some(bent(s)))?;
            let size = correlation.log_start(time)? + bent(time);
            (curvature > 0.0).then(|| (time, size + 0.5 * ln_certified(2.0 * PI / curvature)))
        };
        let (time, leading) = leading().ok_or_else(|| {
            refused("the trace of the vibrations has no smallest value between its singularities")
        })?;
        let mut places = parts.map(|part| part.place.clone());
        let bottom = combined(&self.groups.bends, &levels.bottom);
        for (value, part) in places[1].iter_mut().zip(bottom) {
            *value += part;
        }
        let trace = |times: [c64; 2]| levels.trace(times);
        let windows = WINDOWS.map(|length| length * PER_FEMTOSECOND);
        let mut found = self
            .channel
            .rotation_between(places)
            .and_then(|rotation| correlation.log_windows(time, &rotation, &windows, &trace))
            .ok_or_else(|| refused("the integral over the time has too many steps"))?;
        for log in found.logs.iter_mut().flatten() {
            *log -= leading;
        }
        Ok(found)
    }

    /// The lowest point of a state in the other vibrations next to the crossing and its energy,
    /// by the method of Broyden, Fletcher, Goldfarb and Shanno.
    fn other_bottom(
        &self,
        state: usize,
        hessian: &[f64],
    ) -> Result<(Vec<f64>, f64), NoResult> {
        let others = &self.groups.others;
        let n = others.len();
        let origin = vec![0.0; others[0].len()];
        let look = |x: &[f64]| self.along(state, &origin, others, x);
        let (curvatures, columns) = linalg::eigh(hessian, n)?;
        let mut stiffness: Vec<f64> = (0..n * n)
            .map(|cell| {
                let part = |k: usize| columns[cell / n * n + k] * columns[cell % n * n + k];
                (0..n).map(|k| part(k) * curvatures[k].abs()).sum()
            })
            .collect();
        let mut place = vec![0.0; n];
        let (mut energy, mut slope) = look(&place)?;
        for _ in 0..MOST_STEPS {
            if blue_norm2(&slope) < FLAT {
                return Ok((place, energy));
            }
            let step = linalg::solve(&stiffness, n, &slope)?;
            let mut scale = -(LONGEST_STEP / blue_norm2(&step)).min(1.0);
            let fall = exact_dot_f64(&step, &slope);
            let (next, value, pull) = loop {
                let next: Vec<f64> = place.iter().zip(&step).map(|(x, d)| x + scale * d).collect();
                let (value, pull) = look(&next)?;
                if value <= energy + 1e-4 * scale * fall || scale.abs() < 1e-3 {
                    break (next, value, pull);
                }
                scale *= 0.5;
            };
            let moved: Vec<f64> = next.iter().zip(&place).map(|(a, b)| a - b).collect();
            let change: Vec<f64> = pull.iter().zip(&slope).map(|(a, b)| a - b).collect();
            let curved = exact_dot_f64(&moved, &change);
            if curved > 0.0 {
                let bent: Vec<f64> = stiffness
                    .chunks_exact(n)
                    .map(|row| exact_dot_f64(row, &moved))
                    .collect();
                let size = exact_dot_f64(&moved, &bent);
                for (cell, value) in stiffness.iter_mut().enumerate() {
                    let (i, j) = (cell / n, cell % n);
                    *value += change[i] * change[j] / curved - bent[i] * bent[j] / size;
                }
            }
            (place, energy, slope) = (next, value, pull);
        }
        Err(refused(
            "a state has no lowest point in the vibrations besides its bend, so the size of their \
             higher orders is not known",
        ))
    }
}

/// The integrals from the first plateau to the longest window. `None` if one of them is not known.
fn plateau(logs: &[Option<f64>]) -> Option<Vec<f64>> {
    let steady = |pair: &[Option<f64>]| match pair {
        [Some(one), Some(next)] => (next - one).abs() < PLATEAU,
        _ => false,
    };
    let first = logs.windows(2).position(steady).unwrap_or(logs.len() - 2);
    logs[first..].iter().copied().collect()
}

/// The lowest point of a surface to second order, if it has one.
fn quadratic_bottom(gradient: &[f64], hessian: &[f64]) -> Option<Vec<f64>> {
    let surface = Quadratic {
        energy: 0.0,
        gradient: gradient.to_vec(),
        hessian: hessian.to_vec(),
    };
    Some(surface.bottom()?.0)
}

/// The surface with this Hessian and this lowest point, from the crossing.
fn at_the_crossing(energy: f64, bottom: &[f64], hessian: Vec<f64>) -> Surface {
    let rows = hessian.chunks_exact(bottom.len());
    let gradient: Vec<f64> = rows.map(|row| -exact_dot_f64(row, bottom)).collect();
    let height = -0.5 * exact_dot_f64(&gradient, bottom);
    (energy + height, gradient, hessian)
}
