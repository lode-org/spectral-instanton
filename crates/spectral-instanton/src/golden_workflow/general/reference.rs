//! The pair of quadratic surfaces from which the paths come.
//!
//! It starts with the curvatures at a crossing. Paths of the pair are then brought to the real
//! surfaces, and the pair is fitted to the energies where these paths go. A few rounds of this
//! give a pair that is closest to the real surfaces where they matter for the rate.

use faer::prelude::Solve;
use faer::{Col, ColRef, Mat, Side};

use super::quadratic::{failed, Expansion, Frame, Quadratic, Surfaces};
use super::ring::Shape;
use super::sampler::{seeded, Sampler, Share, Walkers};
use crate::error::SiError;

/// Longest step of a path, over the period of the fastest vibration in `2 pi`.
const STEP: f64 = 0.3;
const LEAST_BEADS: usize = 8;
const MOST_BEADS: usize = 96;
/// Energies in one fit of a surface.
const FITTED: usize = 12_000;
/// Share of the mean diagonal that keeps a fit next to the surface before it.
const RIDGE: f64 = 1e-3;
/// Spread of the logarithms of the weights at which a pair is as good as the real surfaces.
const EQUAL: f64 = 0.02;
/// Smallest width of the decay times beta, for a smallest value that is one.
const NARROW: f64 = 1e-3;

/// How a pair is found.
#[derive(Clone, Copy, Debug)]
pub(super) struct Effort {
    pub rounds: usize,
    pub groups: usize,
    pub size: usize,
}

/// A quadratic pair, or the reactant alone, next to one structure.
#[derive(Clone, Debug)]
pub(super) struct Reference {
    pub shape: Shape,
    /// The time on the product where the correlation function is smallest, and the width of its
    /// decay from there. Both are zero for the reactant alone.
    pub time: f64,
    pub width: f64,
}

impl Reference {
    pub fn log_angles(&self) -> f64 {
        self.shape
            .turns
            .as_ref()
            .map_or(0.0, |turns| turns.log_angles)
    }

    /// Beads for the longest time of the integral.
    pub fn beads(&self) -> [usize; 2] {
        beads(&self.shape, self.time, self.width)
    }
}

fn beads(shape: &Shape, time: f64, width: f64) -> [usize; 2] {
    let across = if width > 0.0 { 2.0 / width } else { 0.0 };
    let of = |state: usize, time: f64| {
        let steps = time.hypot(across) * shape.states[state].largest_frequency() / STEP;
        (2 * (0.5 * steps).ceil() as usize).clamp(LEAST_BEADS, MOST_BEADS)
    };
    if shape.states.len() == 1 {
        [of(0, shape.beta), 0]
    } else {
        [of(0, shape.beta - time), of(1, time)]
    }
}

/// The real surfaces and the structures from which the references start.
pub(super) struct Start<'a, S> {
    pub surfaces: &'a S,
    pub frame: &'a Frame,
    /// Places of the atoms: crossings for a pair, minima for the reactant alone.
    pub structures: &'a [Vec<f64>],
    pub pair: bool,
    pub beta: f64,
}

impl<S: Surfaces> Start<'_, S> {
    /// The pair of the curvatures at a structure, or the reactant alone.
    pub fn plain(&self, structure: &[f64]) -> Result<Reference, SiError> {
        let point = self.frame.coordinates(structure);
        let states = if self.pair { 2 } else { 1 };
        let mut expansions = Vec::with_capacity(states);
        for state in 0..states {
            let expansion = Expansion::at(self.frame, self.surfaces, state, point.as_ref())?;
            expansions.push(expansion);
        }
        let quadratic = expansions
            .iter()
            .map(|expansion| Quadratic::of(expansion, point.as_ref()));
        let shape = Shape {
            states: quadratic.collect::<Result<_, _>>()?,
            turns: self.frame.turns(point.as_ref()),
            beta: self.beta,
        };
        let time = if self.pair {
            let slope = &expansions[0].gradient;
            let apart = slope - &expansions[1].gradient;
            let share = (slope.transpose() * &apart) / apart.squared_norm_l2();
            self.beta * share.clamp(0.02, 0.8)
        } else {
            0.0
        };
        let (shape, time) = mended(shape, time, point.as_ref())?;
        Ok(settled(shape, time))
    }

    /// One reference for each structure, fitted to where its own paths go.
    pub fn references(&self, effort: Effort, seed: u64) -> Result<Vec<Reference>, SiError> {
        let shares = Share::of(self.structures);
        let mut out = Vec::with_capacity(self.structures.len());
        for (k, (structure, share)) in self.structures.iter().zip(&shares).enumerate() {
            let seed = seeded(&[seed, k as u64]).bits();
            out.push(self.fitted(structure, share.as_ref(), effort, seed)?);
        }
        Ok(out)
    }

    fn fitted(
        &self,
        structure: &[f64],
        share: Option<&Share>,
        effort: Effort,
        seed: u64,
    ) -> Result<Reference, SiError> {
        let mut now = self.plain(structure)?;
        let mut best: Option<(f64, Reference)> = None;
        for round in 0..effort.rounds as u64 {
            let whole = beads(&now.shape, now.time, 0.0);
            let beads = [
                (whole[0] / 2).max(6),
                if self.pair { (whole[1] / 2).max(4) } else { 0 },
            ];
            let paths = now
                .shape
                .paths(beads, now.time)?
                .ok_or_else(|| failed("a pair of quadratic surfaces with a finite rate"))?;
            let sampler = Sampler {
                surfaces: self.surfaces,
                frame: self.frame,
                shape: &now.shape,
                share,
            };
            let walkers = Walkers {
                groups: effort.groups,
                size: effort.size,
                moves: 5,
                last: 1,
            };
            let groups = sampler.anneal(&paths, walkers, seeded(&[seed, round]).bits());
            let spread = spread(
                groups
                    .iter()
                    .flat_map(|group| &group.first)
                    .copied()
                    .collect(),
            );
            let points = groups
                .iter()
                .map(|group| paths.of(&group.numbers))
                .collect::<Vec<_>>();
            let next = self.fit(&now.shape, beads, &paths.weights, &points)?;
            let next = towards(&now, &next, beads)?;
            if best.as_ref().is_none_or(|(least, _)| spread < *least) {
                best = Some((spread, now));
            }
            now = next;
            if spread < EQUAL {
                break;
            }
        }
        Ok(match best {
            Some((spread, best)) if spread >= EQUAL => best,
            _ => now,
        })
    }

    /// The quadratic surfaces closest to the energies on the paths, by least squares.
    fn fit(
        &self,
        shape: &Shape,
        beads: [usize; 2],
        weights: &[Vec<f64>; 2],
        paths: &[Mat<f64>],
    ) -> Result<Vec<Quadratic>, SiError> {
        let d = self.frame.dimension();
        let all = beads[0] + beads[1];
        let walkers: usize = paths.iter().map(Mat::ncols).sum();
        let mut out = Vec::with_capacity(shape.states.len());
        for (state, old) in shape.states.iter().enumerate() {
            let (first, weights) = (state * beads[0], &weights[state]);
            let count = walkers * weights.len();
            let taken = count.min(FITTED);
            let columns: Vec<ColRef<f64>> = paths.iter().flat_map(|path| path.col_iter()).collect();
            let mut points = Vec::with_capacity(taken * d);
            let mut weight = Vec::with_capacity(taken);
            for k in 0..taken {
                let k = k * (count - 1) / (taken - 1).max(1);
                let (walker, bead) = (k / weights.len(), k % weights.len());
                let from = (first + bead) % all * d;
                points.extend((from..from + d).map(|row| columns[walker][row]));
                weight.push(weights[bead]);
            }
            let energies = self.frame.energies(self.surfaces, state, &points);
            out.push(closest(old, &points, &energies, &weight)?);
        }
        Ok(out)
    }
}

/// The quadratic surface closest to `energies`, drawn a little to the `old` one.
fn closest(
    old: &Quadratic,
    points: &[f64],
    energies: &[f64],
    weights: &[f64],
) -> Result<Quadratic, SiError> {
    let d = old.gradient.nrows();
    let count = energies.len() as f64;
    let mean = Col::from_fn(d, |k| points.iter().skip(k).step_by(d).sum::<f64>() / count);
    let scale = Col::from_fn(d, |k| {
        let squares = points
            .iter()
            .skip(k)
            .step_by(d)
            .map(|x| (x - mean[k]).powi(2));
        (squares.sum::<f64>() / count).sqrt() + 1e-9
    });
    let terms = 1 + d + d * (d + 1) / 2;
    let whole = weights.iter().sum::<f64>() / count;
    let mut rows = Mat::zeros(terms, energies.len());
    let mut right = Col::zeros(energies.len());
    for (n, (point, energy)) in points.chunks_exact(d).zip(energies).enumerate() {
        let root = (weights[n] / whole).sqrt();
        if !energy.is_finite() {
            continue;
        }
        right[n] = root * (energy - old.value(point));
        let mut row = rows.col_mut(n);
        row[0] = root;
        let mut at = 1 + d;
        for i in 0..d {
            let x = (point[i] - mean[i]) / scale[i];
            row[1 + i] = root * x;
            for j in 0..=i {
                let y = (point[j] - mean[j]) / scale[j];
                row[at] = root * x * y * if i == j { 0.5 } else { 1.0 };
                at += 1;
            }
        }
    }
    let mut matrix = &rows * rows.transpose();
    let ridge = RIDGE * matrix.diagonal().column_vector().iter().sum::<f64>() / terms as f64;
    for k in 1..terms {
        matrix[(k, k)] += ridge;
    }
    let factor = matrix
        .llt(Side::Lower)
        .map_err(|_| failed("the fit of a quadratic surface"))?;
    let found = factor.solve(&rows * &right);
    let slope = Col::from_fn(d, |k| found[1 + k] / scale[k]);
    let mut curvature = Mat::zeros(d, d);
    let mut at = 1 + d;
    for i in 0..d {
        for j in 0..=i {
            curvature[(i, j)] = found[at] / (scale[i] * scale[j]);
            curvature[(j, i)] = curvature[(i, j)];
            at += 1;
        }
    }
    let pull = &curvature * &mean;
    Quadratic::new(
        old.energy + found[0] - slope.transpose() * &mean + 0.5 * (mean.transpose() * &pull),
        &old.gradient + &slope - &pull,
        &old.curvature + &curvature,
    )
}

/// The way from a reference to new surfaces, as far as the paths have a finite weight.
fn towards(now: &Reference, next: &[Quadratic], beads: [usize; 2]) -> Result<Reference, SiError> {
    let mut share = 1.0;
    while share > 0.05 {
        let states = now.shape.states.iter().zip(next);
        let states = states.map(|(old, new)| old.towards(new, share));
        let shape = Shape {
            states: states.collect::<Result<_, _>>()?,
            turns: now.shape.turns.clone(),
            beta: now.shape.beta,
        };
        let time = if beads[1] > 0 {
            shape.time_near(now.time)
        } else {
            Some(0.0)
        };
        if let Some(time) = time {
            let reference = settled(shape, time);
            if reference.shape.is_finite(beads, reference.time) {
                return Ok(reference);
            }
        }
        share *= 0.5;
    }
    Ok(now.clone())
}

/// The reference at the time where its correlation function is smallest.
fn settled(shape: Shape, time: f64) -> Reference {
    let least = if shape.states.len() == 2 {
        shape.smallest(time)
    } else {
        None
    };
    let (time, width) = least.unwrap_or((time, 0.0));
    let width = if width * shape.beta > NARROW {
        width
    } else {
        0.0
    };
    Reference { shape, time, width }
}

/// The surfaces with a reactant that is stiff enough for a finite weight of the paths.
fn mended(mut shape: Shape, start: f64, point: ColRef<f64>) -> Result<(Shape, f64), SiError> {
    let pair = shape.states.len() == 2;
    for round in 0..12 {
        let time = if pair {
            shape.time_near(start)
        } else {
            shape.is_finite([LEAST_BEADS, 0], 0.0).then_some(0.0)
        };
        if let Some(time) = time {
            return Ok((shape, time));
        }
        let beta = shape.beta;
        for state in &mut shape.states {
            *state = state.with_squares(point, |square| {
                if round < 4 {
                    square * if square < 0.0 { 0.5 } else { 1.0 }
                } else {
                    square.max(0.0) + 2_f64.powi(round - 4) / (beta * beta)
                }
            })?;
        }
    }
    Err(failed("a pair of quadratic surfaces with a finite rate"))
}

/// Width of a distribution from its tenth and its ninetieth percent.
fn spread(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let count = values.len();
    let near = values.iter().filter(|value| value.abs() < 9e5).count();
    if near * 10 <= count * 9 {
        return 1e9;
    }
    (values[count * 9 / 10] - values[count / 10]) / 2.563
}
