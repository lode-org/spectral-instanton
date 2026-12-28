//! The thermal rate of a molecule whose product bends down, from the time where the whole
//! integrand is smallest.
//!
//! The path where the action alone is stationary can lie behind the time where the downward bend
//! makes it unstable, or so close to it that the fluctuation of the bend is far too large. The
//! time is therefore chosen first, on the harmonic surfaces of the crossing with the wall of the
//! bend from its levels on a grid, see [`bend_grid`](super::super::bend_grid). The path of the
//! engines at this time, and those next to it, give what the true surfaces change:
//! ```text
//! ln C(s) = ln C_kept(s) + ln C_levels(s) + d(s),
//! ```
//! where `C_kept` has the vibrations besides the bends in closed form, and `d` is the difference of
//! the paths and the harmonic surfaces with their bends. It changes slowly with the time. The
//! harmonic bend is in the path and in the surfaces, so only the levels count.

use std::cell::Cell;

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, ln_certified};

use super::super::bend_grid::{BendLevels, BendSurface, Quality};
use super::super::correlation::{without_free_bends, Correlation};
use super::super::hop_time::{Lifted, Polynomial};
use super::beyond::{deviation_of_draws, Beyond};
use super::*;

/// Times on the product between which the engines get a path. Like all times here they are parts
/// of the time from which on the harmonic bend is unstable, see [`Reference::limit`].
const EARLIEST: f64 = -0.7;
const LATEST: f64 = 0.8;
/// The path is degenerate at zero, and none is searched closer to it than this. Only an inverted
/// molecule has paths before it.
const DEGENERATE: f64 = 0.08;
/// Distance of two paths, and the smallest one.
const APART: f64 = 0.2;
const CLOSE: f64 = 0.05;
/// Most paths of one rate, and how many of them, the nearest ones, give it.
const PATHS: usize = 5;
const NEAREST: usize = 3;
/// Searches for them.
const SEARCHES: usize = 7;
/// Change of `ln k` by the second path after which there is no third one. In any case one path has
/// to be next to the time of the rate.
const SMALL: f64 = 0.02;
/// Farthest place of an atom from its image on a path with the symmetry of the crossing, in bohr.
const SYMMETRIC: f64 = 0.02;
/// Energy above the lowest one that the levels of a bend reach, besides the zero-point energy,
/// over the inverse of the shorter one of `beta` and [`SHORT`] times the limit. In a cold row the
/// time on the product stays short, and `k_B T` alone would leave out levels that count.
const CEILING: f64 = 18.0;
const SHORT: f64 = 2.0;
/// The same energy for the error by the missing levels, over the first one. A coarser grid does
/// not show them.
pub(super) const HIGHER: f64 = 1.75;
/// The most bends of a grid.
const MOST_BENDS: usize = 2;
/// Part of the change by the wall that one coordinate alone can miss.
const WALL_LEFT: f64 = 0.25;
/// Error by what the other vibrations have beyond the second order around the path: a part of the
/// change from the first path alone to all of them, and the least one. This change shows how far
/// the surfaces are from the harmonic ones. Both numbers were chosen on 14 molecules with exact
/// rates, four of them down to 80 K. The first pass on a grid has at least the second one too: where
/// the four calculations of it happen to agree, their differences say too little.
const BEYOND_SECOND_ORDER: f64 = 0.5;
pub(super) const ANHARMONIC: f64 = 0.1;
/// Range of the search for the smallest value, and the number of places.
const RANGE: [f64; 2] = [-1.0, 2.0];
const PLACES: usize = 400;
/// Step of the derivatives.
const STEP: f64 = 0.03;

/// A path for a product with a higher energy, from the closed form of the harmonic surfaces.
struct AtLift<'a> {
    channel: &'a Channel<'a>,
    lift: f64,
    start: Start,
    /// Why the first mesh has no path. A finer one does not help then.
    failed: Cell<Option<SiError>>,
}

impl ThermalPaths for AtLift<'_> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        self.channel.options(beta)
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        if let Some(error) = self.failed.take() {
            self.failed.set(Some(error.clone()));
            return Err(error);
        }
        let start = self.start.clone();
        let found = self
            .channel
            .lifted(self.lift, start, beta, coupling, options, None);
        if let Err(error) = &found {
            self.failed.set(Some(error.clone()));
        }
        found
    }
}

/// `ln C` of the harmonic surfaces, with and without the walls of the bends.
pub(super) struct Reference {
    beta: f64,
    /// Time on the product up to which the harmonic surfaces have a stable path.
    limit: f64,
    whole: Correlation,
    kept: Correlation,
    /// The bends alone, without their walls.
    bends: Correlation,
    /// Their levels, and those of a coarser grid and of a polynomial of lower degree.
    levels: BendLevels,
    others: [BendLevels; 2],
    /// `ln` of the partition function of the harmonic bends of the reactant.
    reactant: f64,
}

/// The smallest value of the integrand.
#[derive(Clone, Copy)]
struct Smallest {
    time: f64,
    /// `ln` of the leading order there.
    log: f64,
    next_order: f64,
}

impl Reference {
    fn harmonic(&self, s: f64) -> Option<f64> {
        Some(self.kept.log_start(s)? + self.bends.log_start(s)?)
    }

    fn held(&self, s: f64) -> Option<f64> {
        let log = self.kept.log_start(s)? + self.of_levels(&self.levels, s);
        log.is_finite().then_some(log)
    }

    /// `ln` of the trace of the bends. The rate is divided by the harmonic partition function of
    /// the reactant, so what the levels change in it is taken out here. It grows with `beta`.
    fn of_levels(&self, levels: &BendLevels, s: f64) -> f64 {
        levels.log_trace([self.beta - s, s]) - levels.log_trace([self.beta, 0.0]) + self.reactant
    }

    /// Error of the levels at `s`, apart from those that are too high for the grid.
    fn numerical(&self, s: f64) -> f64 {
        let log = |levels: &BendLevels| self.of_levels(levels, s);
        let changes = self
            .others
            .each_ref()
            .map(|other| (log(other) - log(&self.levels)).abs());
        exact_sum_f64(&changes)
    }

    /// What the walls change at `s`. Not finite where the harmonic bends diverge.
    fn wall(&self, s: f64) -> f64 {
        let change = || Some(self.held(s)? - self.harmonic(s)?);
        change().unwrap_or(f64::INFINITY).abs()
    }

    /// The smallest value of [`Self::held`] with `more` added, the first one from the left.
    fn smallest(&self, more: impl Fn(f64) -> f64) -> Option<Smallest> {
        let value = |part: f64| {
            let s = part * self.limit;
            Some(self.held(s)? + more(s))
        };
        let [first, last] = RANGE;
        let step = (last - first) / PLACES as f64;
        // Between the places where a time is zero.
        let place = |k: usize| first + (k as f64 + 0.5) * step;
        let values: Vec<Option<f64>> = (0..PLACES).map(|k| value(place(k))).collect();
        let lowest = values
            .windows(3)
            .position(|three| matches!(three, [Some(a), Some(b), Some(c)] if b < a && b <= c))?;
        let [mut low, mut high] = [place(lowest), place(lowest + 2)];
        for _ in 0..40 {
            let third = (high - low) / 3.0;
            if value(low + third)? < value(high - third)? {
                high -= third;
            } else {
                low += third;
            }
        }
        let part = 0.5 * (low + high);
        let around: Option<Vec<f64>> = [-2.0, -1.0, 0.0, 1.0, 2.0]
            .into_iter()
            .map(|k| value(part + k * STEP))
            .collect();
        let [a, b, c, d, e] = around?[..] else {
            return None;
        };
        let second =
            exact_sum_f64(&[-a, 16.0 * b, -30.0 * c, 16.0 * d, -e]) / (12.0 * STEP.powi(2));
        let third = exact_sum_f64(&[-a, 2.0 * b, -2.0 * d, e]) / (2.0 * STEP.powi(3));
        let fourth = exact_sum_f64(&[a, -4.0 * b, 6.0 * c, -4.0 * d, e]) / STEP.powi(4);
        (second > 0.0).then(|| Smallest {
            time: part * self.limit,
            log: c + 0.5 * ln_certified(2.0 * PI * self.limit * self.limit / second),
            next_order: fourth / (8.0 * second * second)
                - 5.0 * third * third / (24.0 * second.powi(3)),
        })
    }

    /// The smallest value with what the points next to it change, from a value near `time`, and
    /// the numbers of these points.
    fn nearest(&self, points: &[Lifted], time: f64) -> Option<(Smallest, Polynomial, Vec<usize>)> {
        let mut time = time;
        let mut chosen = Vec::new();
        for _ in 0..SEARCHES {
            let next = next_to(points, time);
            if next == chosen {
                break;
            }
            chosen = next;
            time = self.corrected(&of_numbers(points, &chosen))?.0.time;
        }
        let (smallest, more) = self.corrected(&of_numbers(points, &chosen))?;
        Some((smallest, more, chosen))
    }

    /// The smallest value with what `points` change.
    fn corrected(&self, points: &[Lifted]) -> Option<(Smallest, Polynomial)> {
        let more = Polynomial::of_values(points, |point| {
            Some(point.log_integrand() - self.harmonic(point.time)?)
        })?;
        Some((self.smallest(|s| more.derivative(0, s))?, more))
    }
}

/// The path next to the time of the rate, and what the rate has beyond it.
pub(super) struct TimeFirst {
    pub path: LobattoGoldenRate,
    pub beyond: Beyond,
}

impl Channel<'_> {
    /// The harmonic surfaces with the walls of their bends. `None` where this is not such a
    /// molecule: the product does not bend down, has a force along the bend or does not hold it.
    pub(super) fn held_bends(&self, beta: f64, cost: &mut Cost) -> Option<Reference> {
        self.held_up_to(1.0, beta, cost)
    }

    /// `higher` multiplies the energy that the levels reach.
    fn held_up_to(&self, higher: f64, beta: f64, cost: &mut Cost) -> Option<Reference> {
        let engines = self.molecule.engines.as_ref()?;
        // The row takes the bend of a linear crossing from its own integral.
        if engines.coupling.is_some() && self.split.modes == 5 {
            return None;
        }
        let surfaces = self.internal.each_ref().map(Quadratic::parts);
        let kept = without_free_bends(surfaces, true).ok()??;
        let kept = kept.each_ref().map(|(e, g, h)| (*e, &g[..], &h[..]));
        let product = Principal::new(&self.internal[1]).ok()?;
        let modes = product.curvatures.iter().zip(&product.slopes);
        let downward = modes
            .zip(&product.directions)
            .filter(|((curvature, _), _)| **curvature < 0.0);
        let mut bends: Vec<&Vec<f64>> = Vec::new();
        for ((curvature, slope), direction) in downward {
            // The top along the vibration is more than half a quantum above the crossing.
            if slope.powi(2) > (-curvature).powf(1.5) {
                return None;
            }
            bends.push(direction);
        }
        if bends.len() > MOST_BENDS {
            return None;
        }
        let within = self.internal.each_ref().map(|surface| {
            let rows = || surface.hessian.chunks_exact(surface.gradient.len());
            let image =
                |bend: &[f64]| -> Vec<f64> { rows().map(|r| exact_dot_f64(r, bend)).collect() };
            let images: Vec<Vec<f64>> = bends.iter().map(|bend| image(bend)).collect();
            let cells = images
                .iter()
                .flat_map(|image| bends.iter().map(|b| exact_dot_f64(image, b)));
            cells.collect::<Vec<f64>>()
        });
        let whole = Correlation::new(surfaces, beta).ok()?;
        let limit = limit(&whole, beta)?;
        let thermal = thermal_ceiling(limit, beta);
        let count = bends.len();
        let slopes = self.internal.each_ref().map(|surface| {
            let along = bends
                .iter()
                .map(|bend| exact_dot_f64(bend, &surface.gradient));
            along.collect::<Vec<f64>>()
        });
        let mut ceiling = 0.0_f64;
        let mut surfaces_of_bends = Vec::with_capacity(2);
        let mut reactant = 0.0;
        for (state, within) in within.iter().enumerate() {
            let (curvatures, columns) = linalg::eigh(within, count).ok()?;
            let zero_point: f64 = curvatures.iter().map(|k| 0.5 * k.abs().sqrt()).sum();
            let own = higher * (thermal + zero_point);
            ceiling = ceiling.max(own);
            let axis =
                |k: usize| -> Vec<f64> { columns.iter().skip(k).step_by(count).copied().collect() };
            if state == 0 {
                for (k, curvature) in curvatures.iter().enumerate() {
                    let slope = exact_dot_f64(&axis(k), &slopes[0]);
                    let half = 0.5 * beta * curvature.sqrt();
                    let thermal = ln_certified(-(-2.0 * half).exp_m1());
                    reactant += 0.5 * beta * slope * slope / curvature - half - thermal;
                }
            }
            let found = BendSurface::new((0..count).map(axis).collect(), own, |way| {
                cost.gradients += 1;
                self.along_bends(engines, state, &bends, way)
            });
            surfaces_of_bends.push(found.ok()??);
        }
        let grids: [BendSurface; 2] = surfaces_of_bends.try_into().ok()?;
        let levels = |quality| BendLevels::new(&grids, ceiling, quality).ok()?;
        let bends = [0, 1].map(|state| (0.0, &slopes[state][..], &within[state][..]));
        Some(Reference {
            beta,
            limit,
            whole,
            kept: Correlation::new(kept, beta).ok()?,
            bends: Correlation::new(bends, beta).ok()?,
            reactant,
            levels: levels(Quality::Full)?,
            others: [levels(Quality::Coarse)?, levels(Quality::LowerDegree)?],
        })
    }

    /// Energy and slopes of a state at a place along the bends.
    fn along_bends(
        &self,
        engines: &Engines,
        state: usize,
        bends: &[&Vec<f64>],
        way: &[f64],
    ) -> Result<(f64, Vec<f64>), SiError> {
        let place: Vec<f64> = (0..bends[0].len())
            .map(|i| bends.iter().zip(way).map(|(bend, x)| bend[i] * x).sum())
            .collect();
        let geometry = self.geometry(&place);
        let (energy, gradient) = engines.states[state].borrow_mut().one(&geometry)?;
        let slope = per_root_mass(&gradient, &self.masses);
        let columns = self.split.internal.columns().into_iter();
        let slopes: Vec<f64> = columns
            .map(|column| exact_dot_f64(&column.to_vec(), &slope))
            .collect();
        let along = bends.iter().map(|bend| exact_dot_f64(bend, &slopes));
        Ok((energy - engines.zero, along.collect()))
    }

    /// The path of the engines at about the time `time` on the product. `offset`
    /// is the energy by which the engines need another lift than the harmonic surfaces.
    fn at_the_time(
        &self,
        reference: &Reference,
        time: f64,
        offset: f64,
        coupling: f64,
    ) -> Result<(LobattoGoldenRate, f64), SiError> {
        let beta = reference.beta;
        let (lift, hop) = reference.whole.lift_to(time)?;
        let turning = |state: usize, time: f64| -> Result<Vec<f64>, SiError> {
            Ok(Principal::new(&self.internal[state])?.turning(&hop, time).0)
        };
        let turning = [turning(0, beta - time)?, turning(1, time)?];
        let lift = lift + offset;
        let start = Start {
            share: 1.0 - time / beta,
            hop: hop.clone(),
            turning,
        };
        let model = AtLift {
            channel: self,
            lift,
            start: self.placed(start),
            failed: Cell::new(None),
        };
        let path = instanton(&model, beta, coupling)?;
        let image = self.farthest_image(&path);
        if image > SYMMETRIC {
            return Err(SiError::value(format!(
                "the path has left the symmetry of the crossing point by {image:.2} bohr"
            )));
        }
        Ok((path, lift))
    }

    /// The rate from the time where the whole integrand is smallest, or `None` where fewer than
    /// two paths are found: one path does not show how the true surfaces change with the time.
    pub(super) fn time_first(
        &self,
        reference: &Reference,
        coupling: f64,
        cost: &mut Cost,
    ) -> Option<TimeFirst> {
        let beta = reference.beta;
        let log_coupling = ln_certified(coupling.abs());
        let span = reference.limit;
        let mut wanted = reference.smallest(|_| 0.0)?.time / span;
        let mut paths: Vec<LobattoGoldenRate> = Vec::new();
        let mut points: Vec<Lifted> = Vec::new();
        let mut drawn = Vec::new();
        let mut estimates: Vec<Smallest> = Vec::new();
        let mut more = None;
        let mut chosen = Vec::new();
        let mut offset = 0.0;
        let inverted = start_share(self.normal().1) > 1.0;
        let mut first = if inverted { EARLIEST } else { DEGENERATE };
        let mut top = LATEST;
        for _ in 0..SEARCHES {
            let part = free_part(&points, wanted.clamp(first, top), [first, top], span);
            let Some(part) = part else {
                break;
            };
            let found = self.at_the_time(reference, part * span, offset, coupling);
            let point = found.and_then(|(path, lift)| {
                let point = Lifted::of_path(&path, lift, beta, log_coupling)
                    .filter(|point| point.time <= LATEST * span)
                    .filter(|point| reference.harmonic(point.time).is_some())
                    .ok_or_else(|| SiError::runtime("the path has no maximum in the time"))?;
                Ok((path, point))
            });
            let Ok((path, point)) = point else {
                if points.len() >= NEAREST {
                    break;
                }
                // An earlier time is farther from the instability.
                if part > 0.0 {
                    top = part - 0.5 * APART;
                } else {
                    first = DEGENERATE;
                }
                if top <= first {
                    break;
                }
                continue;
            };
            offset = point.lift - reference.whole.lift_to(point.time).ok()?.0;
            drawn.push(self.molecule.changes_by_noise(&path, points.len()));
            points.push(point);
            paths.push(path);
            let (smallest, polynomial, numbers) = reference.nearest(&points, wanted * span)?;
            let change = estimates
                .last()
                .map(|before| (smallest.log - before.log).abs());
            estimates.push(smallest);
            more = Some(polynomial);
            chosen = numbers;
            wanted = smallest.time / span;
            let place = wanted.clamp(first, top);
            let there = |point: &Lifted| (point.time / span - place).abs() < 0.5 * APART;
            let small = change.is_some_and(|change| change < SMALL);
            let enough = small || points.len() >= NEAREST;
            if points.len() == PATHS || (enough && points.iter().any(there)) {
                break;
            }
        }
        let [.., before, last] = estimates[..] else {
            return None;
        };
        let more = more?;
        let distance = |point: &Lifted| (point.time - last.time).abs();
        let nearest = (0..points.len())
            .min_by(|a, b| distance(&points[*a]).total_cmp(&distance(&points[*b])))?;
        let [low, high] = [f64::min, f64::max].map(|end| {
            let times = chosen.iter().map(|k| points[*k].time);
            times.reduce(end).unwrap_or(last.time)
        });
        // Beyond the paths their difference is only continued.
        let beyond_paths =
            more.derivative(0, last.time) - more.derivative(0, last.time.clamp(low, high));
        let higher = self.held_up_to(HIGHER, beta, cost);
        let other =
            higher.and_then(|higher| Some(higher.corrected(&of_numbers(&points, &chosen))?.0.log));
        let missing = other.map_or(f64::INFINITY, |log| (log - last.log).abs());
        let left: Option<Vec<f64>> = paths.iter().map(|path| path.error.total()).collect();
        let walls = reference.wall(last.time.min(LATEST * span));
        let error = left.map(|left| {
            exact_sum_f64(&[
                (BEYOND_SECOND_ORDER * (last.log - estimates[0].log).abs()).max(ANHARMONIC),
                last.next_order.abs(),
                (last.log - before.log).abs(),
                beyond_paths.abs(),
                WALL_LEFT * walls,
                reference.numerical(last.time),
                missing,
                left.into_iter().fold(0.0, f64::max),
            ])
        });
        let deviation = deviation_of_draws(&points, drawn, |points| {
            Some(reference.corrected(&of_numbers(points, &chosen))?.0.log)
        });
        let path = paths.swap_remove(nearest);
        let mut calls = SurfaceCalls::default();
        for other in &paths {
            calls += other.calls;
        }
        let log = last.log + 2.0 * log_coupling - path.log_rate_times_zr;
        let error = error.filter(|error| error.is_finite());
        Some(TimeFirst {
            beyond: Beyond {
                log,
                error,
                first_pass: error,
                returned: None,
                settled: false,
                apart: false,
                deviation,
                lift: Some(points[nearest].lift),
                wall_unknown: false,
                calls,
            },
            path,
        })
    }
}

/// The energy of [`CEILING`] for this [`limit`].
pub(super) fn thermal_ceiling(limit: f64, beta: f64) -> f64 {
    CEILING / beta.min(SHORT * limit)
}

/// The numbers of the points next to `time`.
fn next_to(points: &[Lifted], time: f64) -> Vec<usize> {
    let distance = |k: &usize| (points[*k].time - time).abs();
    let mut numbers: Vec<usize> = (0..points.len()).collect();
    numbers.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    numbers.truncate(NEAREST);
    numbers.sort_unstable();
    numbers
}

fn of_numbers(points: &[Lifted], numbers: &[usize]) -> Vec<Lifted> {
    numbers.iter().map(|k| points[*k]).collect()
}

/// The time on the product from which on the harmonic surfaces have no stable path, at most the
/// thermal time. At low temperature it is a small part of it.
pub(super) fn limit(whole: &Correlation, beta: f64) -> Option<f64> {
    let stable = |s: &f64| whole.log_start(*s).is_some();
    let steps = (1..PLACES).map(|k| beta * (k as f64 / PLACES as f64).powi(2));
    steps.take_while(stable).last()
}

/// The part of `span` next to `wanted` that is far enough from the times of the paths.
fn free_part(points: &[Lifted], wanted: f64, [first, last]: [f64; 2], span: f64) -> Option<f64> {
    let clear = |part: &f64| {
        (first..=last).contains(part)
            && part.abs() >= DEGENERATE
            && points
                .iter()
                .all(|point| (point.time / span - part).abs() > CLOSE)
    };
    let far = points
        .iter()
        .any(|point| (point.time / span - wanted).abs() < 0.5 * APART);
    let steps = if far { 1..=8 } else { 0..=8 };
    steps
        .flat_map(|k| [1.0, -1.0].map(|side| wanted + side * APART * f64::from(k)))
        .find(clear)
}
