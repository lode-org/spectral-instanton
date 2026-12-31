//! The rate over all closed paths between two surfaces.
//!
//! `k = c^2 / Z * integral of C(s + i t) dt`, with the first decay of `C` along the line where
//! it is smallest. A quadratic pair gives `C0` on a fine grid of times. Paths of this pair give
//! `ln C / C0` at a few times, and a polynomial of low degree lies between them. The energies
//! of the two states may differ by a window of 1 kcal/mol, since a molecule with sharp levels
//! has no rate without one. Two references with their own paths show what the pair and the
//! random numbers do.

use std::f64::consts::PI;

use faer::prelude::SolveLstsq;
use faer::{c64, Col, Mat};
use rayon::prelude::*;

use super::quadratic::{Coordinate, Frame, Surfaces};
use super::reference::{Effort, Reference, Start};
use super::returns::{first_decay, later, size_of_pair, Later, MOST_TIMES, TIME_STEP, WINDOW_END};
use super::ring::{Paths, FEW};
use super::sampler::{seeded, Sampler, Share, Walkers};
use crate::error::SiError;

/// Width of the window of energies: 1 kcal/mol, in hartree.
pub(super) const WINDOW: f64 = 1.0 / 627.509_474_063_1;
/// Times of the paths, over the width of the decay.
const NODES: [f64; 7] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
const GROUPS: usize = 8;
/// Walkers of each group: at first, and at most.
const FIRST: usize = 250;
const MOST: usize = 2000;
/// Statistical error of `ln k` that is asked for, and the largest that is a result.
const GOAL: f64 = 0.03;
const TOO_NOISY: f64 = 0.15;
/// Noise from which on a time has no value.
const NO_VALUE: f64 = 0.3;
const TRIES: u64 = 4;
/// From one deviation to 19 in 20, for a deviation from few samples.
const COVER: f64 = 2.36;
/// Change of `ln k` with half and twice the window that is worth a warning.
const DEPENDS: f64 = 0.2;
/// Least share of the thermal time that a path has on each surface.
const SHORTEST: f64 = 1e-3;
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
    pub beta: f64,
    pub window: f64,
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
    /// Values with half and with twice the window.
    windows: [f64; 2],
}

/// Logarithms of `C / C0` of each group at each time, with all beads and with half of them.
type Nodes = [Vec<Vec<c64>>; 2];

/// `C0` on the line where it is smallest, to the end of its first decay.
struct Curve {
    log_start: f64,
    width: f64,
    log: Vec<c64>,
}

/// One set of references with its own random numbers.
struct Run<'a, S> {
    problem: &'a Problem<'a, S>,
    seed: u64,
    crossings: Vec<Reference>,
    wells: Vec<Reference>,
    curves: Vec<Curve>,
    returns: Later,
}

/// Which parts of the samples count, and with which window and degree.
#[derive(Clone, Copy)]
struct Choice {
    without: Option<usize>,
    /// Whether the values with half of the beads show the limit of many.
    limit: bool,
    lower: usize,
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
            let run = Run::new(self, seeded(&[seed, k]).bits());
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
            return Err(none(&format!(
                "the statistical error of ln k is {statistical:.2} and may be {TOO_NOISY} at most"
            )));
        }
        let references = 0.5 * (a.log - b.log).abs();
        let degree = mean(|value| value.degree).abs();
        let beads = 0.5 * mean(|value| value.beads).abs();
        let pairs = first.0.crossings.iter().chain(&second.0.crossings);
        let sizes: Vec<f64> = pairs.map(|pair| size_of_pair(pair, self.window)).collect();
        let of_pairs = sizes.iter().sum::<f64>() / sizes.len() as f64;
        let on_grid = 0.5 * (first.0.returns.size + second.0.returns.size);
        let returns = on_grid.max(of_pairs);
        let [half, _, twice] = first.0.returns.changes;
        let windows = mean(|value| value.windows[0] - value.windows[1]);
        Ok(Rate {
            log: mean(|value| value.log),
            error: COVER * statistical.max(references) + degree + beads + returns,
            degree,
            beads,
            returns,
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
    fn new(problem: &'a Problem<'a, S>, seed: u64) -> Result<Self, SiError> {
        let start = |structures, pair| Start {
            surfaces: problem.surfaces,
            frame: problem.frame,
            structures,
            pair,
            beta: problem.beta,
        };
        let of = |number| seeded(&[seed, number]).bits();
        let crossings = start(problem.crossings, true).references(REFERENCE, of(1))?;
        let wells = start(problem.wells, false).references(REFERENCE, of(2))?;
        let mut curves = Vec::with_capacity(crossings.len());
        let mut returns: Option<Later> = None;
        for (pair, structure) in crossings.iter().zip(problem.crossings) {
            let share = pair.time / problem.beta;
            if pair.width == 0.0 || share.min(1.0 - share) < SHORTEST {
                return Err(none(
                    "the time on the product is not between zero and the thermal time. The crossing is \
                     inverted, or it is next to a minimum",
                ));
            }
            curves.push(Curve::of(pair, problem.window)?);
            let here = later(
                problem.frame,
                problem.surfaces,
                pair,
                structure,
                problem.window,
            )?;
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
        })
    }

    /// The value from groups of `size` walkers.
    fn value(&self, size: usize) -> Result<Value, SiError> {
        let shares = Share::of(self.problem.crossings);
        let mut nodes = Vec::with_capacity(self.crossings.len());
        for (k, (pair, share)) in self.crossings.iter().zip(&shares).enumerate() {
            nodes.push(self.nodes(
                pair,
                share.as_ref(),
                size,
                seeded(&[self.seed, k as u64]).bits(),
            )?);
        }
        let states = self.states(size)?;
        let whole = Choice {
            without: None,
            limit: true,
            lower: 0,
            window: self.problem.window,
        };
        let total = |choice: Choice| {
            self.total(&nodes, &states, choice)
                .filter(|value| value.is_finite())
                .ok_or_else(|| none("too few paths reach both surfaces"))
        };
        let log = total(whole)?;
        let mut left = Vec::with_capacity(GROUPS);
        for group in 0..GROUPS {
            left.push(total(Choice {
                without: Some(group),
                ..whole
            })?);
        }
        let mean = left.iter().sum::<f64>() / GROUPS as f64;
        let squares: f64 = left.iter().map(|value| (value - mean).powi(2)).sum();
        let with = |part: f64| {
            total(Choice {
                window: part * self.problem.window,
                ..whole
            })
        };
        Ok(Value {
            log,
            statistical: ((GROUPS - 1) as f64 / GROUPS as f64 * squares).sqrt(),
            degree: log - total(Choice { lower: 1, ..whole })?,
            beads: log
                - total(Choice {
                    limit: false,
                    ..whole
                })?,
            windows: [with(0.5)?, with(2.0)?],
        })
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

    /// `ln C / C0` at the times of one crossing.
    fn nodes(
        &self,
        pair: &Reference,
        share: Option<&Share>,
        size: usize,
        seed: u64,
    ) -> Result<Nodes, SiError> {
        enum Any {
            Real(Paths<f64>),
            Complex(Paths<c64>),
        }
        let sampler = self.sampler(pair, share);
        let mut all = Vec::with_capacity(2 * NODES.len());
        for part in [1, 2] {
            let beads = pair.beads().map(|beads| beads / part);
            let real = pair
                .shape
                .paths(beads, pair.time)?
                .ok_or_else(|| none("the paths of the quadratic pair have no finite weight"))?;
            let mut meaning = real.meaning();
            let mut complex = Vec::with_capacity(NODES.len());
            for node in &NODES[1..] {
                let time = c64::new(pair.time, node / pair.width);
                let (paths, next) = pair.shape.complex_paths(&real, time, *node, &meaning)?;
                meaning = next;
                complex.push((Any::Complex(paths), pair.shape.log_ratio(beads, FEW, time)));
            }
            let time = c64::new(pair.time, 0.0);
            all.push((Any::Real(real), pair.shape.log_ratio(beads, FEW, time)));
            all.append(&mut complex);
        }
        let walkers = Self::walkers(size);
        let logs: Vec<Vec<c64>> = all
            .par_iter()
            .map(|(paths, ratio)| {
                let groups = match paths {
                    Any::Real(paths) => sampler.logs(paths, walkers, seed),
                    Any::Complex(paths) => sampler.logs(paths, walkers, seed),
                };
                groups.into_iter().map(|log| log + ratio).collect()
            })
            .collect();
        let (fine, half) = logs.split_at(NODES.len());
        Ok([fine.to_vec(), half.to_vec()])
    }

    /// Logarithm of the sum over states of each group, with all beads and with half of them.
    fn states(&self, size: usize) -> Result<[Vec<c64>; 2], SiError> {
        let shares = Share::of(self.problem.wells);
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

    fn total(&self, nodes: &[Nodes], states: &[Vec<c64>; 2], choice: Choice) -> Option<f64> {
        let limit = |fine: &[c64], half: &[c64]| {
            let fine = log_mean(fine, choice.without);
            if choice.limit {
                fine + (fine - log_mean(half, choice.without)) / 3.0
            } else {
                fine
            }
        };
        let mut parts = Vec::with_capacity(nodes.len());
        for ((pair, curve), [fine, half]) in self.crossings.iter().zip(&self.curves).zip(nodes) {
            let mut values = Vec::with_capacity(NODES.len());
            let mut noise = Vec::with_capacity(NODES.len());
            for (fine, half) in fine.iter().zip(half) {
                let value = limit(fine, half);
                let deviation = deviation(fine).hypot(deviation(half) / 3.0);
                let deviation = deviation / (GROUPS as f64).sqrt();
                let fits = value.re.is_finite() && value.im.is_finite() && deviation < NO_VALUE;
                if !fits {
                    break;
                }
                values.push(value);
                noise.push(deviation);
            }
            if values.len() < 2 {
                return None;
            }
            let between = Between::of(&values, &noise, choice.lower)?;
            parts.push(curve.log_integral(&between, choice.window)? + pair.log_angles());
        }
        let states = limit(&states[0], &states[1]).re;
        Some(log_sum(parts.into_iter()) - states)
    }
}

impl<S: Surfaces> Sampler<'_, S> {
    fn logs<T: Coordinate>(&self, paths: &Paths<T>, walkers: Walkers, seed: u64) -> Vec<c64> {
        let groups = self.anneal(paths, walkers, seed);
        groups.into_iter().map(|group| group.log).collect()
    }
}

impl Curve {
    fn of(pair: &Reference, window: f64) -> Result<Self, SiError> {
        let end = 2.0 * WINDOW_END / window * pair.width / TIME_STEP;
        let count = end.min(MOST_TIMES as f64) as usize + 2;
        let mut log = pair.shape.along(pair.time, pair.width, TIME_STEP, count);
        let first = first_decay(log.iter().map(|log| log.re.exp()));
        log.truncate(first + 1);
        let log_start = pair.shape.log_start(pair.time);
        Ok(Self {
            log_start: log_start.ok_or_else(|| none("the quadratic pair has no value"))?,
            width: pair.width,
            log,
        })
    }

    /// Logarithm of the integral of `C0 exp(more)` over the time.
    fn log_integral(&self, more: &Between, window: f64) -> Option<f64> {
        // The window lies around the time where the whole function is smallest.
        let shift = -more.slope() / self.width;
        let values = self.log.iter().enumerate().map(|(k, log)| {
            let node = k as f64 * TIME_STEP;
            let time = c64::new(-shift, node / self.width);
            (log + more.at(node) + time * time * (0.5 * window * window))
                .exp()
                .re
        });
        let values: Vec<f64> = values.collect();
        let ends = values[0] + values[values.len() - 1];
        let sum = values.iter().sum::<f64>() - 0.5 * ends;
        (sum > 0.0).then(|| self.log_start + (2.0 * TIME_STEP / self.width * sum).ln())
    }
}

/// `ln C / C0` between the times of the paths: the real part is even in the time, the
/// imaginary part odd.
struct Between {
    even: Vec<f64>,
    odd: Vec<f64>,
    end: f64,
}

impl Between {
    fn of(values: &[c64], noise: &[f64], lower: usize) -> Option<Self> {
        let count = values.len();
        let mut angles = Vec::with_capacity(count);
        for value in values {
            let before = angles.last().copied().unwrap_or(value.im);
            let turns = ((value.im - before) / (2.0 * PI)).round();
            angles.push(value.im - 2.0 * PI * turns);
        }
        let sizes: Vec<f64> = values.iter().map(|value| value.re).collect();
        let fitted = |right: &[f64], terms: usize, first: i32| {
            let weight = |k: usize| 1.0 / noise[k].hypot(0.003);
            let matrix = Mat::from_fn(count, terms, |i, j| {
                NODES[i].powi(2 * j as i32 + first) * weight(i)
            });
            let right = Col::from_fn(count, |k| right[k] * weight(k));
            let found = matrix.qr().solve_lstsq(&right);
            let found: Vec<f64> = (0..terms).map(|k| found[k]).collect();
            found.iter().all(|part| part.is_finite()).then_some(found)
        };
        let even = (count - 1).min(4).max(1 + lower) - lower;
        let odd = (count - 2).min(3).max(1 + lower) - lower;
        Some(Self {
            even: fitted(&sizes, even, 0)?,
            odd: fitted(&angles, odd, 1)?,
            end: NODES[count - 1],
        })
    }

    fn at(&self, node: f64) -> c64 {
        let node = node.min(self.end);
        let square = node * node;
        let sum = |parts: &[f64]| {
            parts
                .iter()
                .rev()
                .fold(0.0, |sum, part| sum * square + part)
        };
        c64::new(sum(&self.even), node * sum(&self.odd))
    }

    fn slope(&self) -> f64 {
        self.odd[0]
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

fn deviation(logs: &[c64]) -> f64 {
    let count = logs.len() as f64;
    let mean = logs.iter().fold(c64::new(0.0, 0.0), |sum, log| sum + log) / count;
    let squares: f64 = logs.iter().map(|log| (log - mean).norm_sqr()).sum();
    (squares / (count - 1.0)).sqrt()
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
    use faer::prelude::Solve;
    use faer::Side;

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
            beta,
            window: WINDOW,
        };
        let rate = problem.rate(1).unwrap();
        assert!(
            (rate.log - log).abs() < rate.error.min(0.05),
            "{} and {log}",
            rate.log
        );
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
            beta: 1000.0,
            window: WINDOW,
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
        let times: Vec<f64> = (0..400).map(|k| 4.0 * f64::from(k)).collect();
        let mut sums = vec![c64::new(0.0, 0.0); times.len()];
        let mut states = 0.0;
        let start = 0.12 * beta;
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
        let first = first_decay(sums.iter().map(|sum| sum.norm() / sums[0].re));
        let sum: f64 = sums[..=first].iter().map(|sum| sum.re).sum();
        let sum = sum - 0.5 * (sums[0].re + sums[first].re);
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
            beta,
            window: WINDOW,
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
