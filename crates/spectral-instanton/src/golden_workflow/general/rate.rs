//! The rate over all closed paths between two surfaces.
//!
//! `k = c^2 / Z * integral of C(s + i t) dt`, along the line where `C` is smallest. The energies
//! of the two states may differ by a window of 1 kcal/mol, since a molecule with sharp levels
//! has no rate without one, and the integral ends with this window. A quadratic pair gives `C0`
//! on a fine grid of times. Paths of this pair give `C / C0` at a few times, and a cubic spline
//! lies between them. The paths go on in time as long as their noise allows. What lies after
//! them is an error. Two references with their own paths show what the pair and the random
//! numbers do.

use faer::prelude::Solve;
use faer::{c64, Col, Mat};
use rayon::prelude::*;

use super::quadratic::{Coordinate, Frame, Surfaces};
use super::reference::{Effort, Pairs, Reference, Start};
use super::returns::{later, Later, MOST_CHANGE, MOST_TIMES, TIME_STEP, WINDOW_END};
use super::returns::{SPACING, WIDE_SPACING};
use super::ring::{Paths, FEW};
use super::sampler::{seeded, Sampler, Share, Walkers};
use crate::error::SiError;

/// Width of the window of energies: 1 kcal/mol, in hartree.
pub(super) const WINDOW: f64 = 1.0 / 627.509_474_063_1;
/// Time between two nodes, which are the times with paths, over the width of the decay. The next
/// nodes are made this many at once.
const NODE_STEP: f64 = 0.5;
const AT_ONCE: usize = 4;
const GROUPS: usize = 8;
/// Walkers of each group: at first, and at most.
const FIRST: usize = 250;
const MOST: usize = 2000;
/// Statistical error of `ln k` that is asked for, and the largest that is a result.
const GOAL: f64 = 0.03;
const TOO_NOISY: f64 = 0.15;
/// Part of the integral after the last node that is not worth another one.
const NO_REST: f64 = 0.1 * GOAL;
/// Least error of the grid for the molecule that comes back. Two grids can agree by chance.
const LEAST_GRID: f64 = 0.002;
const TRIES: u64 = 4;
/// From one deviation to 19 in 20, for a deviation from few samples.
const COVER: f64 = 2.36;
const TOO_FEW: &str = "too few paths reach both surfaces";
/// Change of `ln k` with half and twice the window that is worth a warning.
const DEPENDS: f64 = 0.2;
const REFERENCE: Effort = Effort {
    rounds: 4,
    groups: 4,
    size: 400,
};

/// Surfaces with the structures where the paths start.
pub(super) struct Problem<'a, S> {
    pub surfaces: &'a S,
    pub frame: &'a Frame,
    /// Minima of the reactant and lowest crossings, as places of the atoms.
    pub wells: &'a [Vec<f64>],
    pub crossings: &'a [Vec<f64>],
    /// Other wells and other crossings that are images of these. Their paths do not count.
    pub images: [&'a [Vec<f64>]; 2],
    pub beta: f64,
    pub window: f64,
    /// Good references of nearly the same surfaces, the best first. Each set of references starts
    /// from one of them, or from the curvatures at the structures.
    pub known: &'a [Pairs],
}

/// Logarithm of a rate in atomic units, for the coupling one.
#[derive(Clone, Debug)]
pub(super) struct Rate {
    pub log: f64,
    /// Error of `log` for 19 in 20, and the parts of it.
    pub error: f64,
    pub degree: f64,
    pub beads: f64,
    pub returns: f64,
    /// What a grid with wider steps changes in `returns`.
    pub grid: f64,
    /// The part of `error` that falls with the number of walkers.
    pub noise: f64,
    /// Whether `log` depends on the window of energies.
    pub needs_window: bool,
    /// Share of the thermal time on the product, for each crossing.
    pub shares: Vec<f64>,
}

/// One value of the rate, and what it changes with.
#[derive(Clone, Copy, Debug)]
struct Value {
    log: f64,
    statistical: f64,
    degree: f64,
    beads: f64,
    /// Size of the integral after the last node over the one before.
    late: f64,
    /// Values with half and with twice the window.
    windows: [f64; 2],
}

/// `C / C0` of each group at each node, over `exp(top)`: with all beads and with half of them.
struct Nodes {
    top: f64,
    fine: Vec<Vec<c64>>,
    half: Vec<Vec<c64>>,
}

/// `C0` on the line where it is smallest, to the end of the window.
struct Curve {
    log_start: f64,
    width: f64,
    log: Vec<c64>,
}

/// The integral of one crossing with the nodes up to `last`.
struct Whole {
    last: usize,
    log: f64,
    /// Logarithm of the size of what comes after the nodes.
    log_rest: f64,
    /// Whether the noise at the latest node is less than the error, so that more nodes can help.
    can_improve: bool,
}

/// One set of references with its own random numbers.
struct Run<'a, S> {
    problem: &'a Problem<'a, S>,
    seed: u64,
    crossings: Vec<Reference>,
    wells: Vec<Reference>,
    curves: Vec<Curve>,
    returns: Later,
    /// What a grid with wider steps changes in the size of `returns`.
    grid: f64,
}

/// Which parts of the samples count, and with which window.
#[derive(Clone, Copy)]
struct Choice {
    without: Option<usize>,
    /// Whether the values with half of the beads show the limit of many.
    limit: bool,
    /// Whether only every other node counts.
    skips: bool,
    window: f64,
}

impl<S: Surfaces> Problem<'_, S> {
    /// The rate, or in words why there is none.
    pub fn rate(&self, seed: u64) -> Result<Rate, SiError> {
        let mut runs: Vec<(Run<S>, Value)> = Vec::with_capacity(2);
        let mut last = None;
        for k in 0..TRIES {
            if runs.len() == 2 {
                break;
            }
            let known = self.known.get(k as usize % self.known.len().max(1));
            let run = Run::new(self, known, seeded(&[seed, k]).bits());
            match run.and_then(|run| Ok((run.value(FIRST)?, run))) {
                Ok((value, run)) => runs.push((run, value)),
                Err(error) => last = Some(error),
            }
        }
        let [first, second] = &mut runs[..] else {
            return Err(last.unwrap_or_else(|| none("no pair of quadratic surfaces has a value")));
        };
        let mut size = FIRST;
        loop {
            let noise = 0.5 * first.1.statistical.hypot(second.1.statistical);
            let more = (noise / GOAL).powi(2);
            // Noise that the most walkers would not bring down far enough needs none of them.
            let least = noise * (size as f64 / MOST as f64).sqrt();
            if more <= 1.2 || size >= MOST || least > TOO_NOISY {
                break;
            }
            size = ((size as f64 * (1.3 * more).max(2.0)) as usize).min(MOST);
            for (run, value) in [&mut *first, &mut *second] {
                *value = run.value(size)?;
            }
        }

        let (a, b) = (first.1, second.1);
        let mean = |of: fn(&Value) -> f64| 0.5 * (of(&a) + of(&b));
        let statistical = 0.5 * a.statistical.hypot(b.statistical);
        if statistical > TOO_NOISY {
            let noisier = if a.statistical > b.statistical {
                &first.0
            } else {
                &second.0
            };
            return Err(none_with(
                noisier.farthest(),
                &format!(
                    "the statistical error of ln k is {statistical:.2} and may be {TOO_NOISY} at most"
                ),
            ));
        }
        let references = 0.5 * (a.log - b.log).abs();
        let degree = mean(|value| value.degree).abs();
        let beads = 0.5 * mean(|value| value.beads).abs();
        // What is left out can take away from the integral, which changes its logarithm most.
        let late = mean(|value| -(-value.late.min(MOST_CHANGE)).ln_1p());
        let on_grid = 0.5 * (first.0.returns.size + second.0.returns.size);
        let returns = on_grid.max(late);
        let grid = 0.5 * (first.0.grid + second.0.grid);
        let [half, _, twice] = first.0.returns.changes;
        let windows = mean(|value| value.windows[0] - value.windows[1]);
        Ok(Rate {
            log: mean(|value| value.log),
            error: COVER * statistical.max(references) + degree + beads + returns + grid,
            degree,
            beads,
            returns,
            grid,
            noise: COVER * statistical,
            needs_window: (half - twice).abs() > DEPENDS || windows.abs() > DEPENDS,
            shares: first
                .0
                .crossings
                .iter()
                .map(|pair| pair.time / self.beta)
                .collect(),
        })
    }
}

impl<'a, S: Surfaces> Run<'a, S> {
    fn new(
        problem: &'a Problem<'a, S>,
        known: Option<&'a Pairs>,
        seed: u64,
    ) -> Result<Self, SiError> {
        let start = |structures, pair: bool, known| Start {
            surfaces: problem.surfaces,
            frame: problem.frame,
            structures,
            images: problem.images[usize::from(pair)],
            pair,
            beta: problem.beta,
            known,
        };
        let of = |number| seeded(&[seed, number]).bits();
        let of_crossings = known.map(|known| &known.crossings[..]);
        let crossings = start(problem.crossings, true, of_crossings);
        let crossings = crossings.references(REFERENCE, of(1))?;
        let of_wells = known.map(|known| &known.wells[..]);
        let wells = start(problem.wells, false, of_wells).references(REFERENCE, of(2))?;
        let mut curves = Vec::with_capacity(crossings.len());
        let mut returns: Option<Later> = None;
        let mut grid = LEAST_GRID;
        for (pair, structure) in crossings.iter().zip(problem.crossings) {
            if !pair.crosses(problem.beta) {
                return Err(none_with(
                    pair,
                    "the time on the product is not between zero and the thermal time, so the \
                     crossing is inverted or next to a minimum",
                ));
            }
            curves.push(Curve::of(pair, problem.window)?);
            let on_grid = |spacing: f64| {
                let (frame, surfaces) = (problem.frame, problem.surfaces);
                later(frame, surfaces, pair, structure, problem.window, spacing)
            };
            let here = on_grid(SPACING)?;
            grid = grid.max((on_grid(WIDE_SPACING)?.size - here.size).abs());
            if returns.is_none_or(|returns| here.size > returns.size) {
                returns = Some(here);
            }
        }
        Ok(Self {
            problem,
            seed,
            crossings,
            wells,
            curves,
            returns: returns.ok_or_else(|| none("there is no crossing"))?,
            grid,
        })
    }

    /// The value from groups of `size` walkers.
    fn value(&self, size: usize) -> Result<Value, SiError> {
        let shares = Share::of(self.problem.crossings, self.problem.images[1]);
        let mut nodes = Vec::with_capacity(self.crossings.len());
        for (k, (pair, share)) in self.crossings.iter().zip(&shares).enumerate() {
            let seed = seeded(&[self.seed, k as u64]).bits();
            let nodes_of = self.nodes(pair, &self.curves[k], share.as_ref(), size, seed)?;
            let whole = self.curves[k].whole(&nodes_of, self.problem.window);
            let whole = whole.ok_or_else(|| none_with(pair, TOO_FEW))?;
            nodes.push((nodes_of, whole));
        }
        let states = self.states(size)?;
        let whole = Choice {
            without: None,
            limit: true,
            skips: false,
            window: self.problem.window,
        };
        let total = |choice: Choice| {
            self.total(&nodes, &states, choice)
                .filter(|value| value.is_finite())
                .ok_or_else(|| none_with(self.farthest(), TOO_FEW))
        };
        let log = total(whole)?;
        let left = (0..GROUPS).map(|group| {
            total(Choice {
                without: Some(group),
                ..whole
            })
        });
        let with = |part: f64| {
            total(Choice {
                window: part * self.problem.window,
                ..whole
            })
        };
        let angles = |k: usize| self.crossings[k].log_angles();
        let known = nodes.iter().enumerate();
        let known = log_sum(known.map(|(k, (_, whole))| whole.log + angles(k)));
        let rest = nodes.iter().enumerate();
        let rest = log_sum(rest.map(|(k, (_, whole))| whole.log_rest + angles(k)));
        Ok(Value {
            log,
            statistical: jackknife(&left.collect::<Result<Vec<f64>, _>>()?),
            degree: log
                - total(Choice {
                    skips: true,
                    ..whole
                })?,
            beads: log
                - total(Choice {
                    limit: false,
                    ..whole
                })?,
            late: (rest - known).exp(),
            windows: [with(0.5)?, with(2.0)?],
        })
    }

    /// The reference whose paths have the least equal weights.
    fn farthest(&self) -> &Reference {
        let all = self.crossings.iter().chain(&self.wells);
        all.max_by(|a, b| a.spread.total_cmp(&b.spread))
            .expect("there is a crossing")
    }

    fn walkers(size: usize) -> Walkers {
        Walkers {
            groups: GROUPS,
            size,
            moves: 4,
            last: 0,
        }
    }

    fn sampler<'b>(&'b self, of: &'b Reference, share: Option<&'b Share>) -> Sampler<'b, S> {
        Sampler {
            surfaces: self.problem.surfaces,
            frame: self.problem.frame,
            shape: &of.shape,
            share,
        }
    }

    /// The nodes of one crossing, as far as they say something.
    fn nodes(
        &self,
        pair: &Reference,
        curve: &Curve,
        share: Option<&Share>,
        size: usize,
        seed: u64,
    ) -> Result<Nodes, SiError> {
        enum Any {
            Real(Paths<f64>),
            Complex(Paths<c64>),
        }
        let sampler = self.sampler(pair, share);
        let walkers = Self::walkers(size);
        let mut starts = Vec::with_capacity(2);
        for part in [1, 2] {
            let beads = pair.beads().map(|beads| beads / part);
            let real = pair
                .shape
                .paths(beads, pair.time)?
                .ok_or_else(|| none("the paths of the quadratic pair have no finite weight"))?;
            let meaning = real.meaning();
            starts.push((beads, real, meaning));
        }
        let mut nodes = Nodes {
            top: f64::NAN,
            fine: Vec::new(),
            half: Vec::new(),
        };
        let mut goes_on = true;
        while goes_on {
            let first = nodes.fine.len();
            let mut next = Vec::with_capacity(2 * AT_ONCE);
            for k in first..first + AT_ONCE {
                let node = k as f64 * NODE_STEP;
                let time = c64::new(pair.time, node / pair.width);
                let mut both = Vec::with_capacity(2);
                for (beads, real, meaning) in &mut starts {
                    let paths = if k == 0 {
                        Any::Real(real.clone())
                    } else {
                        let found = pair.shape.complex_paths(real, time, node, meaning);
                        // Late forms of an unstable pair have no paths.
                        let Ok((paths, moved)) = found else {
                            break;
                        };
                        *meaning = moved;
                        Any::Complex(paths)
                    };
                    both.push((paths, pair.shape.log_ratio(*beads, FEW, time)));
                }
                goes_on = both.len() == 2 && node < curve.end();
                if !goes_on {
                    break;
                }
                next.append(&mut both);
            }
            let logs: Vec<Vec<c64>> = next
                .par_iter()
                .map(|(paths, ratio)| {
                    let groups = match paths {
                        Any::Real(paths) => sampler.logs(paths, walkers, seed),
                        Any::Complex(paths) => sampler.logs(paths, walkers, seed),
                    };
                    groups.into_iter().map(|log| log + ratio).collect()
                })
                .collect();
            if first == 0 {
                let sizes = logs.iter().take(1).flatten().map(|log| log.re);
                nodes.top = sizes.fold(f64::MIN, f64::max);
            }
            for both in logs.chunks_exact(2) {
                let [fine, half] = [&both[0], &both[1]].map(|logs| {
                    let values = logs.iter().map(|log| (log - nodes.top).exp());
                    values.collect::<Vec<c64>>()
                });
                nodes.fine.push(fine);
                nodes.half.push(half);
            }
            let known = curve.known(&nodes, self.problem.window);
            goes_on &= known == nodes.fine.len();
            nodes.fine.truncate(known);
            nodes.half.truncate(known);
            let whole = curve.whole(&nodes, self.problem.window);
            goes_on &= whole
                .is_none_or(|whole| whole.can_improve && whole.log_rest - whole.log > NO_REST.ln());
        }
        Ok(nodes)
    }

    /// Logarithm of the sum over states of each group, with all beads and with half of them.
    fn states(&self, size: usize) -> Result<[Vec<c64>; 2], SiError> {
        let shares = Share::of(self.problem.wells, self.problem.images[0]);
        let beads = self
            .wells
            .iter()
            .map(|well| well.beads()[0])
            .max()
            .unwrap_or(0);
        let mut out = [1, 2].map(|_| vec![c64::new(f64::NEG_INFINITY, 0.0); GROUPS]);
        for (part, out) in [1, 2].into_iter().zip(&mut out) {
            for (k, (well, share)) in self.wells.iter().zip(&shares).enumerate() {
                let paths = well
                    .shape
                    .paths([beads / part, 0], 0.0)?
                    .ok_or_else(|| none("the paths in the reactant have no finite weight"))?;
                let seed = seeded(&[self.seed, 7, k as u64]).bits();
                let sampler = self.sampler(well, share.as_ref());
                let logs = sampler.logs(&paths, Self::walkers(size), seed);
                for (out, log) in out.iter_mut().zip(logs) {
                    let log = log.re + paths.log + well.log_angles();
                    *out = c64::new(log_sum([out.re, log].into_iter()), 0.0);
                }
            }
        }
        Ok(out)
    }

    fn total(
        &self,
        nodes: &[(Nodes, Whole)],
        states: &[Vec<c64>; 2],
        choice: Choice,
    ) -> Option<f64> {
        let mut parts = Vec::with_capacity(nodes.len());
        for ((pair, curve), (nodes, whole)) in self.crossings.iter().zip(&self.curves).zip(nodes) {
            let log = curve.log_integral(nodes, whole.last, choice)?;
            parts.push(log + pair.log_angles());
        }
        let [fine, half] = [0, 1].map(|part| log_mean(&states[part], choice.without).re);
        let states = if choice.limit {
            fine + (fine - half) / 3.0
        } else {
            fine
        };
        Some(log_sum(parts.into_iter()) - states)
    }
}

impl<S: Surfaces> Sampler<'_, S> {
    fn logs<T: Coordinate>(&self, paths: &Paths<T>, walkers: Walkers, seed: u64) -> Vec<c64> {
        let groups = self.anneal(paths, walkers, seed);
        groups.into_iter().map(|group| group.log).collect()
    }
}

impl Nodes {
    /// `C / C0` at each node: the mean over the groups in the limit of many beads.
    fn ratios(&self, without: Option<usize>, limit: bool) -> Vec<c64> {
        let mean = |values: &[c64]| {
            let values = values.iter().enumerate();
            let values = values.filter(|(k, _)| Some(*k) != without);
            let (count, sum) = values
                .fold((0.0, c64::new(0.0, 0.0)), |(count, sum), (_, value)| {
                    (count + 1.0, sum + value)
                });
            sum / count
        };
        let nodes = self.fine.iter().zip(&self.half);
        let ratios = nodes.map(|(fine, half)| {
            let (fine, half) = (mean(fine), mean(half));
            if limit {
                fine + (fine - half) / 3.0
            } else {
                fine
            }
        });
        ratios.collect()
    }

    /// Statistical error of the ratio at one node.
    fn noise(&self, node: usize) -> f64 {
        let groups = self.fine[node].iter().zip(&self.half[node]);
        let groups: Vec<c64> = groups
            .map(|(fine, half)| fine + (fine - half) / 3.0)
            .collect();
        deviation(&groups) / (groups.len() as f64).sqrt()
    }
}

impl Curve {
    fn of(pair: &Reference, window: f64) -> Result<Self, SiError> {
        let end = 2.0 * WINDOW_END / window * pair.width / TIME_STEP;
        let count = end.min(MOST_TIMES as f64) as usize + 2;
        let log_start = pair.shape.log_start(pair.time);
        Ok(Self {
            log_start: log_start.ok_or_else(|| none("the quadratic pair has no value"))?,
            width: pair.width,
            log: pair.shape.along(pair.time, pair.width, TIME_STEP, count),
        })
    }

    /// The last time, over the width of the decay.
    fn end(&self) -> f64 {
        (self.log.len() - 1) as f64 * TIME_STEP
    }

    /// Logarithm of the size of `C0` within the window at one time.
    fn log_size(&self, k: usize, window: f64) -> f64 {
        let time = k as f64 * TIME_STEP / self.width;
        self.log[k].re - 0.5 * (window * time).powi(2)
    }

    /// Nodes before the first one that says nothing. `C` is never larger than at the start, so this
    /// is one with more noise than that.
    fn known(&self, nodes: &Nodes, window: f64) -> usize {
        let ratios = nodes.ratios(None, true);
        let says = |node: &usize| {
            let size = self.log_size(steps_to(*node), window).exp();
            let noise = COVER * size * nodes.noise(*node);
            ratios[*node].norm().is_finite() && noise < ratios[0].re
        };
        (0..ratios.len()).take_while(says).count()
    }

    /// The integral to the node where its noise and what is left out are smallest together.
    fn whole(&self, nodes: &Nodes, window: f64) -> Option<Whole> {
        let choice = Choice {
            without: None,
            limit: true,
            skips: false,
            window,
        };
        let ratios = nodes.ratios(None, true);
        let sure = ratios.iter().enumerate();
        let sure = sure.filter(|(k, ratio)| ratio.norm() > COVER * nodes.noise(*k));
        let largest = sure.map(|(_, ratio)| ratio.norm()).fold(0.0, f64::max);
        let mut best: Option<(f64, Whole)> = None;
        let mut noise = 0.0;
        for last in 2..ratios.len() {
            let left = (0..GROUPS).map(|group| {
                let without = Some(group);
                self.log_integral(nodes, last, Choice { without, ..choice })
            });
            let log = self.log_integral(nodes, last, choice);
            let (Some(log), Some(left)) = (log, left.collect::<Option<Vec<f64>>>()) else {
                continue;
            };
            let size = |k: usize| {
                let size = largest * self.log_size(k, window).exp();
                size.min(ratios[0].re)
            };
            let end = steps_to(last).min(self.log.len() - 1);
            let rest = 0.5 * size(end) + (end + 1..self.log.len()).map(size).sum::<f64>();
            let log_rest = self.log_unit(nodes) + rest.ln();
            let late = (log_rest - log).exp().min(MOST_CHANGE);
            noise = COVER * jackknife(&left);
            let error = noise - (-late).ln_1p();
            if best.as_ref().is_none_or(|(least, _)| error < *least) {
                best = Some((
                    error,
                    Whole {
                        last,
                        log,
                        log_rest,
                        can_improve: true,
                    },
                ));
            }
        }
        best.map(|(error, whole)| Whole {
            can_improve: noise < error,
            ..whole
        })
    }

    /// Logarithm of the unit of the integrals over the ratios of `nodes`.
    fn log_unit(&self, nodes: &Nodes) -> f64 {
        self.log_start + nodes.top + (2.0 * TIME_STEP / self.width).ln()
    }

    /// Logarithm of the integral of `C` to the node `last`.
    fn log_integral(&self, nodes: &Nodes, last: usize, choice: Choice) -> Option<f64> {
        let mut ratios = nodes.ratios(choice.without, choice.limit);
        ratios.truncate(last + 1);
        let between = Between::of(&ratios, choice.skips)?;
        // The window lies around the time where the whole function is smallest.
        let shift = -between.slope / self.width;
        let values = (0..=steps_to(last).min(self.log.len() - 1)).map(|k| {
            let node = k as f64 * TIME_STEP;
            let time = c64::new(-shift, node / self.width);
            let window = time * time * (0.5 * choice.window * choice.window);
            ((self.log[k] + window).exp() * between.at(node)).re
        });
        let values: Vec<f64> = values.collect();
        let ends = values[0] + values[values.len() - 1];
        let sum = values.iter().sum::<f64>() - 0.5 * ends;
        (sum > 0.0).then(|| self.log_unit(nodes) + sum.ln())
    }
}

/// Steps of the time to a node.
fn steps_to(node: usize) -> usize {
    (node as f64 * NODE_STEP / TIME_STEP).round() as usize
}

/// `C / C0` between the nodes: a cubic spline whose real part is even in the time and whose
/// imaginary part is odd, times `exp(i slope t)`.
struct Between {
    slope: f64,
    step: f64,
    values: Vec<c64>,
    /// Second derivatives.
    bends: Vec<c64>,
}

impl Between {
    fn of(ratios: &[c64], skips: bool) -> Option<Self> {
        let slope = (ratios.get(1)? / ratios[0]).ln().im / NODE_STEP;
        let turned = ratios.iter().enumerate();
        let turned = turned.map(|(k, ratio)| {
            let angle = -slope * k as f64 * NODE_STEP;
            ratio * c64::new(0.0, angle).exp()
        });
        let every = if skips && ratios.len() > 4 && ratios.len() % 2 == 1 {
            2
        } else {
            1
        };
        let step = every as f64 * NODE_STEP;
        let values: Vec<c64> = turned.step_by(every).collect();
        let count = values.len();
        let matrix = |is_even: bool| {
            Mat::from_fn(count, count, |i, j| match i {
                0 if is_even => [2.0, 1.0].get(j).copied().unwrap_or(0.0),
                0 => f64::from(u8::from(j == 0)),
                // The last two pieces are one polynomial.
                _ if i + 1 == count && count > 2 => match count - 1 - j {
                    0 | 2 => 1.0,
                    1 => -2.0,
                    _ => 0.0,
                },
                _ if i + 1 == count => f64::from(u8::from(i == j)),
                _ => [4.0, 1.0].get(i.abs_diff(j)).copied().unwrap_or(0.0),
            })
        };
        let right = |is_even: bool| {
            let part = |k: usize| {
                if is_even {
                    values[k].re
                } else {
                    values[k].im
                }
            };
            let square = 6.0 / (step * step);
            Col::from_fn(count, |i| match i {
                0 if is_even && count > 1 => square * (part(1) - part(0)),
                _ if i == 0 || i + 1 == count => 0.0,
                _ => square * (part(i - 1) - 2.0 * part(i) + part(i + 1)),
            })
        };
        let [even, odd] =
            [true, false].map(|is_even| matrix(is_even).partial_piv_lu().solve(&right(is_even)));
        let bends: Vec<c64> = (0..count).map(|k| c64::new(even[k], odd[k])).collect();
        let is_finite = bends.iter().all(|bend| bend.norm().is_finite());
        is_finite.then_some(Self {
            slope,
            step,
            values,
            bends,
        })
    }

    fn at(&self, node: f64) -> c64 {
        let last = self.values.len() - 1;
        let place = (node / self.step).min(last as f64);
        let k = (place as usize).min(last - 1);
        let (left, right) = (k as f64 + 1.0 - place, place - k as f64);
        let bend = |share: f64| self.step * self.step * (share.powi(3) - share) / 6.0;
        let value = self.values[k] * left
            + self.values[k + 1] * right
            + self.bends[k] * bend(left)
            + self.bends[k + 1] * bend(right);
        value * c64::new(0.0, self.slope * node).exp()
    }
}

fn log_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = values.clone().fold(f64::NEG_INFINITY, f64::max);
    top + values.map(|value| (value - top).exp()).sum::<f64>().ln()
}

/// Logarithm of the mean over the groups, without one of them.
fn log_mean(logs: &[c64], without: Option<usize>) -> c64 {
    let logs = logs.iter().enumerate();
    let logs = logs
        .filter(|(k, _)| Some(*k) != without)
        .map(|(_, log)| *log);
    let top = logs.clone().map(|log| log.re).fold(f64::MIN, f64::max);
    let count = logs.clone().count() as f64;
    let sum = logs.fold(c64::new(0.0, 0.0), |sum, log| sum + (log - top).exp());
    (sum / count).ln() + top
}

/// Statistical error of a value from the values without one group each.
fn jackknife(left: &[f64]) -> f64 {
    let count = left.len() as f64;
    let mean = left.iter().sum::<f64>() / count;
    let squares: f64 = left.iter().map(|value| (value - mean).powi(2)).sum();
    ((count - 1.0) / count * squares).sqrt()
}

fn deviation(logs: &[c64]) -> f64 {
    let count = logs.len() as f64;
    let mean = logs.iter().fold(c64::new(0.0, 0.0), |sum, log| sum + log) / count;
    let squares: f64 = logs.iter().map(|log| (log - mean).norm_sqr()).sum();
    (squares / (count - 1.0)).sqrt()
}

/// The reason `what` for no rate, which needs paths of `pair` that have weights on the real
/// surfaces. For a normal distribution of their logarithms, `exp(-spread^2)` of the paths carry
/// the weight of all. Where this is less than one path, the pair itself is the reason.
fn none_with(pair: &Reference, what: &str) -> SiError {
    if REFERENCE.reaches(pair) {
        return none(what);
    }
    none(
        "no pair of quadratic surfaces was found whose paths go where those of the molecule go: \
         fewer than one in a thousand of them would count",
    )
}

pub(super) fn none(what: &str) -> SiError {
    SiError::runtime(format!("the general method gives no rate: {what}"))
}

#[cfg(test)]
mod tests {
    use super::super::quadratic::Quadratic;
    use super::super::ring::tests::{pair, UNSTABLE};
    use super::super::ring::Shape;
    use super::*;
    use faer::Side;
    use std::f64::consts::PI;

    /// The integral of the unstable pair is from an independent program, and the sum over
    /// states of the reactant is a formula.
    #[test]
    fn a_quadratic_pair_has_its_rate() {
        // In a unit of energy of 0.002 hartree.
        const UNIT: f64 = 0.002;
        let mut real = pair(2.0, UNSTABLE, 4.0);
        real.beta /= UNIT;
        for state in &mut real.states {
            *state = Quadratic::new(
                UNIT * state.energy,
                &state.gradient * faer::Scale(UNIT.powf(1.5)),
                &state.curvature * faer::Scale(UNIT * UNIT),
            )
            .unwrap();
        }
        let beta = real.beta;
        let frame = Frame::of_coordinates(&[1.0, 1.0]);
        let state = &real.states[0];
        let well = -(state.curvature.partial_piv_lu().solve(&state.gradient));
        let well: Vec<f64> = well.iter().copied().collect();
        let states: f64 = state
            .squares
            .iter()
            .map(|square| (2.0 * (0.5 * beta * square.sqrt()).sinh()).ln())
            .sum();
        let log = -11.063_069 - UNIT.ln() + states + beta * state.value(&well);
        let problem = Problem {
            surfaces: &real,
            frame: &frame,
            wells: &[well],
            crossings: &[vec![0.0, 0.0]],
            images: [&[]; 2],
            beta,
            window: WINDOW,
            known: &[],
        };
        let rate = problem.rate(1).unwrap();
        assert!(
            (rate.log - log).abs() < rate.error.min(0.05),
            "{} and {log}",
            rate.log
        );
    }

    /// A function that decays as a normal distribution of width one, with paths of no noise.
    fn decay(ratios: &[c64]) -> (Curve, Nodes) {
        let log = (0..80).map(|k| c64::new(-0.5 * (f64::from(k) * TIME_STEP).powi(2), 0.0));
        let curve = Curve {
            log_start: 0.0,
            width: 1.0,
            log: log.collect(),
        };
        let groups: Vec<Vec<c64>> = ratios.iter().map(|ratio| vec![*ratio; GROUPS]).collect();
        let nodes = Nodes {
            top: 0.0,
            fine: groups.clone(),
            half: groups,
        };
        (curve, nodes)
    }

    #[test]
    fn what_comes_after_the_paths_is_a_part_of_the_integral() {
        let ones = [c64::new(1.0, 0.0); 9];
        // Parts of a normal distribution within one, two and four widths.
        for (count, within) in [(3, 0.682_69), (5, 0.954_50), (9, 0.999_94)] {
            let (curve, nodes) = decay(&ones[..count]);
            let whole = curve.whole(&nodes, 1e-6).unwrap();
            assert_eq!(whole.last, count - 1);
            let known = whole.log.exp() / (2.0 * PI).sqrt();
            assert!((known - within).abs() < 0.03, "{known} and {within}");
            let rest = whole.log_rest.exp() / (2.0 * PI).sqrt();
            assert!((known + rest - 1.0).abs() < 0.03, "{known} and {rest}");
        }
    }

    #[test]
    fn a_ratio_that_turns_and_changes_its_sign_has_its_integral() {
        // The factor `cos(a t)` takes `exp(-a a / 2)` from the integral.
        let turns = 1.2;
        let ratios: Vec<c64> = (0..11)
            .map(|k| c64::new((turns * NODE_STEP * f64::from(k)).cos(), 0.0))
            .collect();
        let (curve, nodes) = decay(&ratios);
        let whole = curve.whole(&nodes, 1e-6).unwrap();
        let log = 0.5 * (2.0 * PI).ln() - 0.5 * turns * turns;
        assert!((whole.log - log).abs() < 0.01, "{} and {log}", whole.log);
    }

    #[test]
    fn a_node_with_more_noise_than_the_start_says_nothing() {
        let (curve, mut nodes) = decay(&[c64::new(1.0, 0.0); 9]);
        for (k, group) in nodes.fine[1].iter_mut().enumerate() {
            *group += if k % 2 == 0 { 4.0 } else { -4.0 };
        }
        nodes.half[1] = nodes.fine[1].clone();
        assert_eq!(curve.known(&nodes, 1e-6), 1);
        assert!(curve
            .whole(&nodes, 1e-6)
            .is_some_and(|whole| whole.last > 1));
    }

    /// The product lies so low that the time on it is below zero.
    #[test]
    fn an_inverted_crossing_has_no_rate() {
        let state = |slope: f64, energy: f64| {
            let curvature = Mat::from_fn(1, 1, |_, _| 1e-4);
            Quadratic::new(energy, Col::from_fn(1, |_| slope), curvature).unwrap()
        };
        let surfaces = Shape {
            states: vec![state(1e-3, 0.005), state(2e-3, 0.005)],
            turns: None,
            beta: 1000.0,
        };
        let problem = Problem {
            surfaces: &surfaces,
            frame: &Frame::of_coordinates(&[1.0]),
            wells: &[vec![-10.0]],
            crossings: &[vec![0.0]],
            images: [&[]; 2],
            beta: 1000.0,
            window: WINDOW,
            known: &[],
        };
        let refused = problem.rate(1).unwrap_err().to_string();
        assert!(refused.contains("inverted"), "{refused}");
    }

    /// Two atoms that fly apart on the product.
    struct Pair;

    const REDUCED: f64 = 1836.0;

    impl Pair {
        fn of<T: Coordinate>(state: usize, places: &[T]) -> Vec<c64> {
            let energy = |place: &[T]| {
                let part = |k: usize| (place[k] + place[3 + k].times(-1.0)).complex();
                let square = (0..3).fold(c64::new(0.0, 0.0), |sum, k| sum + part(k) * part(k));
                Self::at(state, square.sqrt())
            };
            places.chunks_exact(6).map(energy).collect()
        }

        fn at(state: usize, r: c64) -> c64 {
            if state == 0 {
                let bond = c64::new(1.0, 0.0) - (-(r - 2.0)).exp();
                bond * bond * 0.15
            } else {
                ((r - 2.6) * -1.5).exp() * 0.02
            }
        }
    }

    impl Surfaces for Pair {
        fn energies(&self, state: usize, places: &[f64]) -> Vec<f64> {
            Self::of(state, places)
                .into_iter()
                .map(|energy| energy.re)
                .collect()
        }

        fn complex_energies(&self, state: usize, places: &[c64]) -> Vec<c64> {
            Self::of(state, places)
        }

        fn couplings(&self, _: &[f64]) -> Option<Vec<f64>> {
            None
        }

        fn complex_couplings(&self, _: &[c64]) -> Option<Vec<c64>> {
            None
        }
    }

    /// The rate from the levels of each angular momentum on a grid of distances.
    fn exact(beta: f64) -> f64 {
        const COUNT: usize = 260;
        let (from, step) = (1.0, 0.03);
        let r = |k: usize| from + step * (k + 1) as f64;
        let times: Vec<f64> = (0..700).map(|k| 4.0 * f64::from(k)).collect();
        let mut sums = vec![c64::new(0.0, 0.0); times.len()];
        let mut states = 0.0;
        // Here the sum over levels is smallest, which is where the window lies.
        let start = 0.65 * beta;
        for turn in (0..90).map(f64::from) {
            let levels = [0, 1].map(|state| {
                let matrix = Mat::from_fn(COUNT, COUNT, |i, j| {
                    let apart = i.abs_diff(j) as f64;
                    let sign = if i.abs_diff(j) % 2 == 0 { 2.0 } else { -2.0 };
                    let motion = if i == j {
                        PI * PI / 3.0
                    } else {
                        sign / (apart * apart)
                    };
                    let motion = motion / (2.0 * REDUCED * step * step);
                    let r = r(i);
                    let turning = turn * (turn + 1.0) / (2.0 * REDUCED * r * r);
                    let energy = Pair::at(state, c64::new(r, 0.0)).re + turning;
                    motion + if i == j { energy.min(0.6) } else { 0.0 }
                });
                matrix.self_adjoint_eigen(Side::Lower).unwrap()
            });
            let overlaps = levels[0].U().transpose() * levels[1].U();
            for i in 0..COUNT {
                let level = levels[0].S()[i];
                states += (2.0 * turn + 1.0) * (-beta * level).exp();
                if beta * level > 60.0 {
                    continue;
                }
                for j in 0..COUNT {
                    let share = (2.0 * turn + 1.0) * overlaps[(i, j)].powi(2);
                    let other = levels[1].S()[j];
                    if other > 0.5 {
                        break;
                    }
                    let first = share * (-(beta - start) * level - start * other).exp();
                    for (sum, time) in sums.iter_mut().zip(&times) {
                        *sum += c64::new(0.0, time * (level - other)).exp() * first;
                    }
                }
            }
        }
        let sum = sums
            .iter()
            .zip(&times)
            .skip(1)
            .fold(0.5 * sums[0].re, |sum, (value, time)| {
                sum + value.re * (-0.5 * (WINDOW * time).powi(2)).exp()
            });
        (2.0 * 4.0 * sum / states).ln()
    }

    #[test]
    fn two_atoms_that_turn_have_the_rate_of_their_levels() {
        let beta = 1.0 / (3.166_811_563_4e-6 * 600.0);
        let frame = Frame::of_molecule(&[2.0 * REDUCED; 2]);
        let problem = Problem {
            surfaces: &Pair,
            frame: &frame,
            wells: &[vec![0.0, 0.0, 2.0, 0.0, 0.0, 0.0]],
            crossings: &[vec![0.0, 0.0, 2.41, 0.0, 0.0, 0.0]],
            images: [&[]; 2],
            beta,
            window: WINDOW,
            known: &[],
        };
        let rate = problem.rate(1).unwrap();
        let log = exact(beta);
        assert!(
            (rate.log - log).abs() < rate.error.min(0.1),
            "{} and {log}",
            rate.log
        );
    }
}
