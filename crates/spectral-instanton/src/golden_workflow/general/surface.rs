//! An energy surface that is learned from energies and gradients.
//!
//! The surface is the mean of a Gaussian process in the inverse distances `u = 1 / r` of all
//! pairs of atoms, so it is the same for every place and turn of the molecule. The covariance
//! of two energies is `exp(-sum ((u - u') / l)^2)`, and the mean before any energy is known is
//! one constant. The process is that of the gpridge library, whose values are the check in the
//! tests. It is written again here because the paths go to complex geometries, where the
//! library has no values. Rasmussen and Williams, *Gaussian Processes for Machine Learning*,
//! chapters 2, 5 and 9.4.
//!
//! Far from every known geometry the process knows nothing. The surface rises steeply there,
//! and it is never much lower than the lowest energy that an engine gave. Otherwise the paths
//! of the general method would collect in places that no engine has seen.

use faer::linalg::solvers::Llt;
use faer::{c64, Mat, Side};
use ndarray::{Array1, ArrayView1};
use rgmin::{minimize_method, Control, LineSearch, Method};
use rgsafemath_core::{exact_dot_f64, exact_sum_f64};

use super::kernel::{Places, Sum};
use crate::error::SiError;

/// Shortest and longest length of the kernel, in inverse bohr.
const LENGTHS: [f64; 2] = [0.05, 3.0];
/// Lengths from which the fit starts.
const STARTS: [f64; 2] = [0.3, 0.9];
/// Middle and width of the prior of the logarithm of a length.
const PRIOR: [f64; 2] = [0.35, 0.7];
/// Places from which the lengths are fitted.
const FITTED: usize = 20;
/// Most steps of this fit.
const FIT_STEPS: usize = 40;
/// Added to the diagonal of the covariance, over the variance of an energy. The next one is
/// taken where the matrix is not positive.
const JITTER: [f64; 4] = [1e-8, 1e-7, 1e-6, 1e-5];
/// Smallest singular value of the change of the inverse distances over the largest one, for a
/// direction to count.
const RIGID: f64 = 1e-6;
/// Distance to the nearest known geometry from which the surface rises, in bohr.
const REACH: f64 = 0.5;
/// Rise of the surface at twice this distance, and the most times as large, in hartree.
const STEEP: f64 = 0.05;
const MOST_RISE: f64 = 9.0;
/// Depth of the surface below the lowest known energy that is allowed, in hartree.
const BELOW: f64 = 0.002;
/// Candidates that are tried as the next geometry: the least known, and some of all.
const TRIED: [usize; 2] = [60, 40];

/// A known geometry.
#[derive(Clone, Debug)]
struct Known {
    inverse: Vec<f64>,
    /// Change of the inverse distances along each direction that changes them.
    directions: Vec<Vec<f64>>,
    /// The energy, and its slope along these directions.
    values: Vec<f64>,
}

/// What the surface is computed from.
#[derive(Clone, Debug)]
struct Fit {
    lengths: Vec<f64>,
    places: Places,
    /// Energy far from all places, and the lowest that the surface goes to.
    mean: f64,
    floor: f64,
    variance: f64,
    factor: Llt<f64>,
    jitter: f64,
}

/// Geometries for the next calls of an engine.
#[derive(Clone, Debug)]
pub(super) struct Choice {
    pub chosen: Vec<usize>,
    /// Standard deviation of the surface at each candidate, before these calls.
    pub deviations: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(super) struct LearnedSurface {
    atoms: usize,
    /// Standard deviation of the energies and of the forces of the engine.
    noise: [f64; 2],
    /// Whether it rises far from the known geometries and has a lowest energy.
    bounded: bool,
    known: Vec<Known>,
    lowest: f64,
    fit: Option<Fit>,
}

impl LearnedSurface {
    /// A surface of energies in hartree with `noise` in the energies and in the forces.
    pub fn new(atoms: usize, noise: [f64; 2]) -> Self {
        Self {
            atoms,
            noise,
            bounded: true,
            known: Vec::new(),
            lowest: f64::INFINITY,
            fit: None,
        }
    }

    /// The same without the rise and the lowest value, for a coupling.
    pub fn unbounded(atoms: usize, noise: [f64; 2]) -> Self {
        Self {
            bounded: false,
            ..Self::new(atoms, noise)
        }
    }

    fn pairs(&self) -> usize {
        self.atoms * (self.atoms - 1) / 2
    }

    pub fn is_ready(&self) -> bool {
        self.fit.is_some()
    }

    /// The highest one of the known geometries.
    pub fn highest(&self) -> f64 {
        let energies = self.known.iter().map(|known| known.values[0]);
        energies.fold(f64::NEG_INFINITY, f64::max)
    }

    /// One geometry in bohr with its energy and gradient. [`Self::learn`] has to follow.
    pub fn add(&mut self, geometry: &[f64], energy: f64, gradient: &[f64]) -> Result<(), SiError> {
        let (inverse, change) = self.change(geometry);
        let svd = change
            .thin_svd()
            .map_err(|_| failed("the directions of a geometry"))?;
        let sizes = svd.S().column_vector();
        let mut known = Known {
            inverse,
            directions: Vec::new(),
            values: vec![energy],
        };
        for k in 0..sizes.nrows() {
            if sizes[k] <= RIGID * sizes[0] {
                break;
            }
            let along: Vec<f64> = svd.V().col(k).iter().copied().collect();
            let moved = svd.U().col(k).iter().map(|part| part * sizes[k]);
            known.directions.push(moved.collect());
            known.values.push(exact_dot_f64(gradient, &along));
        }
        if !known.values.iter().all(|value| value.is_finite()) {
            return Err(SiError::Value(
                "an engine gave an energy or a force that is not a number".into(),
            ));
        }
        self.lowest = self.lowest.min(energy);
        self.known.push(known);
        Ok(())
    }

    /// Inverse distances, and their changes with the coordinates.
    fn change(&self, geometry: &[f64]) -> (Vec<f64>, Mat<f64>) {
        let mut inverse = Vec::with_capacity(self.pairs());
        let mut change = Mat::zeros(self.pairs(), geometry.len());
        for (i, j) in pairs(self.atoms) {
            let apart = [0, 1, 2].map(|k| geometry[3 * i + k] - geometry[3 * j + k]);
            let near = exact_dot_f64(&apart, &apart).sqrt().recip();
            for (k, part) in apart.into_iter().enumerate() {
                let slope = part * near.powi(3);
                change[(inverse.len(), 3 * i + k)] = -slope;
                change[(inverse.len(), 3 * j + k)] = slope;
            }
            inverse.push(near);
        }
        (inverse, change)
    }

    /// Fits the lengths of the kernel, and the surface to all known geometries.
    pub fn learn(&mut self) -> Result<(), SiError> {
        let order = self.spread();
        let fitted: Vec<&Known> = order.iter().take(FITTED).map(|k| &self.known[*k]).collect();
        let before = self.fit.as_ref();
        let variance = before.map_or_else(|| self.first_variance(), |fit| fit.variance);
        let noise = self.noise.map(|noise| noise * noise / variance);
        let old = before.map(|fit| fit.lengths.clone());
        let starts = STARTS.map(|length| vec![length; self.pairs()]);
        let likelihood = Likelihood::new(fitted, noise, self.lowest);
        let lengths = likelihood.best(old.into_iter().chain(starts))?;
        self.fit_to_all(lengths, noise, &JITTER, None)
    }

    /// The surface through all known geometries with these lengths, with a mean of its own
    /// where none is given.
    fn fit_to_all(
        &mut self,
        lengths: Vec<f64>,
        noise: [f64; 2],
        jitters: &[f64],
        mean: Option<f64>,
    ) -> Result<(), SiError> {
        let all: Vec<&Known> = self.known.iter().collect();
        let bare = covariance(&lengths, &all, noise);
        let factored = jitters.iter().find_map(|&jitter| {
            let mut matrix = bare.clone();
            for k in 0..matrix.nrows() {
                matrix[(k, k)] += jitter;
            }
            Some((matrix.llt(Side::Lower).ok()?, jitter))
        });
        let (factor, jitter) = factored.ok_or_else(|| failed("the fit of a learned surface"))?;
        let Solved {
            mean,
            weights,
            square,
        } = Solved::new(&factor, &all, self.lowest, mean);
        let variance = (square / weights.len() as f64).max(f64::MIN_POSITIVE);
        self.fit = Some(Fit {
            places: self.places(&lengths, &weights),
            lengths,
            mean: self.lowest + mean,
            floor: self.lowest - BELOW,
            variance,
            factor,
            jitter,
        });
        Ok(())
    }

    /// Mean square of the energies and slopes, where no fit says more.
    fn first_variance(&self) -> f64 {
        let values = self.known.iter().flat_map(|known| {
            let slopes = known.values[1..].iter().copied();
            slopes.chain([known.values[0] - self.lowest])
        });
        let squares: Vec<f64> = values.map(|value| value * value).collect();
        (exact_sum_f64(&squares) / squares.len() as f64).max(1e-12)
    }

    fn places(&self, lengths: &[f64], weights: &[f64]) -> Places {
        let pairs = self.pairs();
        let size = self.known.len() * pairs;
        let [mut at, mut slopes, mut scales] = [0; 3].map(|_| Vec::with_capacity(size));
        let mut heights = Vec::with_capacity(self.known.len());
        let mut row = 0;
        for known in &self.known {
            heights.push(weights[row]);
            let along = &weights[row + 1..][..known.directions.len()];
            for pair in 0..pairs {
                let parts = known.directions.iter().zip(along);
                let slope: f64 = parts.map(|(moved, weight)| moved[pair] * weight).sum();
                at.push(known.inverse[pair] / lengths[pair]);
                slopes.push(2.0 * slope / lengths[pair]);
                scales.push(lengths[pair] / known.inverse[pair].powi(2));
            }
            row += known.values.len();
        }
        Places::new(pairs, &at, &slopes, &scales, &heights)
    }

    /// The known geometries, each as far as possible from those before it.
    fn spread(&self) -> Vec<usize> {
        let count = self.known.len() as f64;
        let pairs = self.pairs();
        let mut scaled = vec![Vec::with_capacity(pairs); self.known.len()];
        for pair in 0..pairs {
            let values: Vec<f64> = self.known.iter().map(|known| known.inverse[pair]).collect();
            let mean = exact_sum_f64(&values) / count;
            let apart: Vec<f64> = values.iter().map(|value| value - mean).collect();
            let width = (exact_dot_f64(&apart, &apart) / count).sqrt() + 1e-3;
            for (scaled, apart) in scaled.iter_mut().zip(apart) {
                scaled.push(apart / width);
            }
        }
        let middle = vec![0.0; pairs];
        let first = (0..scaled.len())
            .min_by(|a, b| squared(&scaled[*a], &middle).total_cmp(&squared(&scaled[*b], &middle)))
            .unwrap_or(0);
        let mut far = vec![f64::INFINITY; scaled.len()];
        let mut order = vec![first];
        while order.len() < scaled.len() {
            let last = order[order.len() - 1];
            far[last] = f64::NEG_INFINITY;
            for (far, scaled_at) in far.iter_mut().zip(&scaled) {
                *far = far.min(squared(scaled_at, &scaled[last]));
            }
            let next = (0..far.len()).max_by(|a, b| far[*a].total_cmp(&far[*b]));
            order.extend(next);
        }
        order
    }

    fn fitted(&self) -> &Fit {
        self.fit.as_ref().expect("the surface has learned")
    }

    /// Energies at geometries one after the other.
    pub fn energies(&self, geometries: &[f64]) -> Vec<f64> {
        let fit = self.fitted();
        let mut at = Vec::with_capacity(geometries.len() / (3 * self.atoms) * self.pairs());
        for geometry in geometries.chunks_exact(3 * self.atoms) {
            for (i, j) in pairs(self.atoms) {
                let [x, y, z] = [0, 1, 2].map(|k| geometry[3 * i + k] - geometry[3 * j + k]);
                at.push((x * x + y * y + z * z).sqrt().recip());
            }
        }
        scale(&mut at, &fit.lengths, |value, length| *value /= length);
        let mut sums: Vec<Sum<f64>> = Vec::with_capacity(at.len() / self.pairs());
        fit.places.real(&at, &mut sums);
        let sums = sums.into_iter();
        sums.map(|sum| {
            let energy = fit.mean + sum.value;
            if self.bounded {
                energy.max(fit.floor) + rise(sum.nearest)
            } else {
                energy
            }
        })
        .collect()
    }

    /// The same at complex geometries, where the surface is the analytic continuation. The rise
    /// is that at the real part of the inverse distances.
    pub fn complex_energies(&self, geometries: &[c64]) -> Vec<c64> {
        let fit = self.fitted();
        let mut at = Vec::with_capacity(geometries.len() / (3 * self.atoms) * self.pairs());
        for geometry in geometries.chunks_exact(3 * self.atoms) {
            for (i, j) in pairs(self.atoms) {
                let [x, y, z] = [0, 1, 2].map(|k| geometry[3 * i + k] - geometry[3 * j + k]);
                let near = (x * x + y * y + z * z).sqrt().inv();
                at.push([near.re, near.im]);
            }
        }
        scale(&mut at, &fit.lengths, |value, length| {
            *value = value.map(|part| part / length);
        });
        let mut sums: Vec<Sum<[f64; 2]>> = Vec::with_capacity(at.len() / self.pairs());
        fit.places.complex(&at, &mut sums);
        let sums = sums.into_iter();
        sums.map(|Sum { value, nearest }| {
            let up = if self.bounded { rise(nearest) } else { 0.0 };
            c64::new(fit.mean + value[0] + up, value[1])
        })
        .collect()
    }

    /// Distance of each geometry to the nearest known one, in bohr over all distances.
    pub fn away(&self, geometries: &[f64]) -> Vec<f64> {
        let away = |geometry: &[f64]| {
            let (inverse, _) = self.change(geometry);
            let far = self.known.iter().map(|known| {
                let pairs = inverse.iter().zip(&known.inverse);
                pairs
                    .map(|(u, known)| ((u - known) / (known * known)).powi(2))
                    .sum::<f64>()
            });
            far.fold(f64::INFINITY, f64::min).sqrt()
        };
        geometries.chunks_exact(3 * self.atoms).map(away).collect()
    }

    /// The candidates whose energies and gradients, one after the other, take most of the mean
    /// variance at all candidates away.
    pub fn choose(&self, candidates: &[f64], count: usize) -> Result<Choice, SiError> {
        let fit = self.fitted();
        let mut asked = Self {
            known: Vec::new(),
            fit: None,
            ..self.clone()
        };
        for geometry in candidates.chunks_exact(3 * self.atoms) {
            asked.add(geometry, 0.0, &vec![0.0; geometry.len()])?;
        }
        let asked = asked.known;
        let known: Vec<&Known> = self.known.iter().collect();
        // Of the energies at all candidates, what the known geometries leave open.
        let bare: Vec<Known> = asked
            .iter()
            .map(|place| Known {
                directions: Vec::new(),
                values: vec![0.0],
                ..place.clone()
            })
            .collect();
        let bare: Vec<&Known> = bare.iter().collect();
        let shared = half_solved(&fit.factor, cross(&fit.lengths, &known, &bare));
        let open: Vec<f64> = shared
            .col_iter()
            .map(|column| (1.0 - column.squared_norm_l2()).max(0.0))
            .collect();
        let deviations = open
            .iter()
            .map(|part| (part * fit.variance).sqrt())
            .collect();

        let mut tried: Vec<usize> = (0..open.len()).collect();
        tried.sort_by(|a, b| open[*b].total_cmp(&open[*a]));
        tried.truncate(TRIED[0]);
        let last = open.len().saturating_sub(1);
        tried.extend((0..TRIED[1]).map(|k| last * k / (TRIED[1] - 1)));
        tried.sort_unstable();
        tried.dedup();

        let places: Vec<&Known> = tried.iter().map(|k| &asked[*k]).collect();
        let half = half_solved(&fit.factor, cross(&fit.lengths, &known, &places));
        let mut own = covariance(&fit.lengths, &places, [0.0; 2]) - half.transpose() * &half;
        let mut all = cross(&fit.lengths, &places, &bare) - half.transpose() * &shared;
        let starts = offsets(&places);
        let mut left: Vec<usize> = (0..places.len()).collect();
        let mut chosen = Vec::new();
        let extra = (10.0 * fit.jitter).max(1e-6);
        while chosen.len() < count.min(places.len()) {
            let gain = |k: &usize| -> Option<(f64, usize, Llt<f64>)> {
                let (row, size) = (starts[*k], places[*k].values.len());
                let mut block = own.as_ref().submatrix(row, row, size, size).to_owned();
                for k in 0..size {
                    block[(k, k)] += extra;
                }
                let factor = block.llt(Side::Lower).ok()?;
                let taken = half_solved(&factor, all.as_ref().subrows(row, size).to_owned());
                Some((taken.squared_norm_l2(), *k, factor))
            };
            let Some((_, k, factor)) = left
                .iter()
                .filter_map(gain)
                .max_by(|a, b| a.0.total_cmp(&b.0))
            else {
                break;
            };
            let (row, size) = (starts[k], places[k].values.len());
            let taken = half_solved(&factor, all.as_ref().subrows(row, size).to_owned());
            let shared = half_solved(&factor, own.as_ref().subrows(row, size).to_owned());
            all -= shared.transpose() * &taken;
            own -= shared.transpose() * &shared;
            left.retain(|other| *other != k);
            chosen.push(tried[k]);
        }
        Ok(Choice { chosen, deviations })
    }
}

fn failed(what: &str) -> SiError {
    SiError::Runtime(format!("{what} has no solution"))
}

/// Pairs of atoms in the order of the inverse distances.
fn pairs(atoms: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..atoms).flat_map(move |i| (i + 1..atoms).map(move |j| (i, j)))
}

fn squared(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}

fn scale<T>(values: &mut [T], lengths: &[f64], change: impl Fn(&mut T, f64)) {
    for values in values.chunks_exact_mut(lengths.len()) {
        for (value, length) in values.iter_mut().zip(lengths) {
            change(value, *length);
        }
    }
}

/// Rise of the surface far from the known geometries, from the square of the distance.
pub(super) fn rise(square: f64) -> f64 {
    let far = (square.sqrt() / REACH - 1.0).max(0.0);
    STEEP * (far * far).min(MOST_RISE)
}

/// First row of each place, and the number of rows.
fn offsets(places: &[&Known]) -> Vec<usize> {
    let mut starts = vec![0];
    for place in places {
        starts.push(starts[starts.len() - 1] + place.values.len());
    }
    starts
}

/// Covariances of two places: of the energies, and of each slope with the other values.
struct Block {
    /// `exp(-z z)`, and `z`.
    near: f64,
    apart: Vec<f64>,
    /// Directions over the lengths, and their products with `z`.
    moved: [Vec<Vec<f64>>; 2],
    along: [Vec<f64>; 2],
}

impl Block {
    fn new(lengths: &[f64], a: &Known, b: &Known) -> Self {
        let apart: Vec<f64> = (0..lengths.len())
            .map(|p| (a.inverse[p] - b.inverse[p]) / lengths[p])
            .collect();
        let over = |place: &Known| -> Vec<Vec<f64>> {
            let directions = place.directions.iter();
            let over = directions.map(|moved| moved.iter().zip(lengths).map(|(m, l)| m / l));
            over.map(Iterator::collect).collect()
        };
        let moved = [over(a), over(b)];
        let along = [0, 1].map(|side: usize| {
            let moved = moved[side].iter();
            moved.map(|moved| product(moved, &apart)).collect()
        });
        Self {
            near: (-product(&apart, &apart)).exp(),
            apart,
            moved,
            along,
        }
    }

    /// Covariance of value `i` of the first place with value `j` of the second one.
    fn value(&self, i: usize, j: usize) -> f64 {
        match (i, j) {
            (0, 0) => self.near,
            (0, j) => 2.0 * self.near * self.along[1][j - 1],
            (i, 0) => -2.0 * self.near * self.along[0][i - 1],
            (i, j) => {
                let turned = product(&self.moved[0][i - 1], &self.moved[1][j - 1]);
                2.0 * self.near * (turned - 2.0 * self.along[0][i - 1] * self.along[1][j - 1])
            }
        }
    }

    /// Its change with the logarithm of each length.
    fn change(&self, i: usize, j: usize, weight: f64, out: &mut [f64]) {
        let value = self.value(i, j);
        for (pair, out) in out.iter_mut().enumerate() {
            let z = self.apart[pair];
            let part = |side: usize, k: usize| self.moved[side][k - 1][pair];
            let rest = match (i, j) {
                (0, 0) => 0.0,
                (0, j) => -4.0 * z * part(1, j),
                (i, 0) => 4.0 * z * part(0, i),
                (i, j) => {
                    let (a, b) = (part(0, i), part(1, j));
                    let along = [self.along[0][i - 1], self.along[1][j - 1]];
                    -4.0 * a * b + 8.0 * z * (a * along[1] + b * along[0])
                }
            };
            *out += weight * (2.0 * z * z * value + self.near * rest);
        }
    }
}

fn product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Covariances of all values at `rows` with all at `columns`.
fn cross(lengths: &[f64], rows: &[&Known], columns: &[&Known]) -> Mat<f64> {
    let (up, over) = (offsets(rows), offsets(columns));
    let mut out = Mat::zeros(up[rows.len()], over[columns.len()]);
    for (b, column) in columns.iter().enumerate() {
        for (a, row) in rows.iter().enumerate() {
            let block = Block::new(lengths, row, column);
            for j in 0..column.values.len() {
                for i in 0..row.values.len() {
                    out[(up[a] + i, over[b] + j)] = block.value(i, j);
                }
            }
        }
    }
    out
}

/// The same of `places` with themselves, with the noise of the energies and of the slopes.
fn covariance(lengths: &[f64], places: &[&Known], noise: [f64; 2]) -> Mat<f64> {
    let mut out = cross(lengths, places, places);
    for (start, place) in offsets(places).into_iter().zip(places) {
        for k in 0..place.values.len() {
            out[(start + k, start + k)] += noise[k.min(1)];
        }
    }
    out
}

/// `L^-1 b` for the factor `L L^T`.
fn half_solved(factor: &Llt<f64>, mut b: Mat<f64>) -> Mat<f64> {
    factor.L().solve_lower_triangular_in_place(b.as_mut());
    b
}

/// The constant mean and the weights that fit the known values.
struct Solved {
    /// Over the lowest energy.
    mean: f64,
    weights: Vec<f64>,
    /// `y^T K^-1 y` of what is left over the mean.
    square: f64,
}

impl Solved {
    fn new(factor: &Llt<f64>, places: &[&Known], lowest: f64, mean: Option<f64>) -> Self {
        let rows = offsets(places);
        let mut sides = Mat::<f64>::zeros(rows[places.len()], 2);
        for (start, place) in rows.iter().zip(places) {
            sides[(*start, 0)] = place.values[0] - lowest;
            sides[(*start, 1)] = 1.0;
            for (k, slope) in place.values.iter().enumerate().skip(1) {
                sides[(start + k, 0)] = *slope;
            }
        }
        let half = half_solved(factor, sides);
        let (y, one) = (half.col(0), half.col(1));
        let best = (one.transpose() * y) / one.squared_norm_l2();
        let mean = mean.map_or(best, |mean| mean - lowest);
        let mut left = Mat::from_fn(half.nrows(), 1, |k, _| y[k] - mean * one[k]);
        let square = left.squared_norm_l2();
        let upper = factor.L().transpose();
        upper.solve_upper_triangular_in_place(left.as_mut());
        Self {
            mean,
            weights: left.col(0).iter().copied().collect(),
            square,
        }
    }
}

/// Minus the logarithm of the probability of the known values, as a function of the lengths.
/// The variance and the constant mean are the most probable ones for these lengths.
struct Likelihood<'a> {
    places: Vec<&'a Known>,
    noise: [f64; 2],
    lowest: f64,
    bounds: eindir_core::Bounds<f64>,
}

impl<'a> Likelihood<'a> {
    fn new(places: Vec<&'a Known>, noise: [f64; 2], lowest: f64) -> Self {
        let size = places[0].inverse.len();
        let all = |value: f64| Array1::from_elem(size, value);
        let span = f64::MAX.sqrt();
        Self {
            places,
            noise,
            lowest,
            bounds: eindir_core::Bounds::new(all(-span), all(span), 0.0),
        }
    }

    /// The fit is over all numbers, which this brings between the shortest and longest length.
    fn length(free: f64) -> f64 {
        let [low, high] = LENGTHS.map(f64::ln);
        (0.5 * (low + high) + 0.5 * (high - low) * free.tanh()).exp()
    }

    fn free(length: f64) -> f64 {
        let [low, high] = LENGTHS.map(f64::ln);
        let share = (2.0 * length.ln() - low - high) / (high - low);
        // At a limit the slope is zero, and the fit could not leave it.
        share.clamp(-0.98, 0.98).atanh()
    }

    fn best(&self, starts: impl Iterator<Item = Vec<f64>>) -> Result<Vec<f64>, SiError> {
        let mut control = Control::default();
        control.gtol = 1e-3;
        control.maxiter = FIT_STEPS;
        let mut best: Option<(f64, Vec<f64>)> = None;
        for start in starts {
            let start: Array1<f64> = start.into_iter().map(Self::free).collect();
            let search = LineSearch::wolfe(1e-4, 0.9, 20);
            let Ok(found) = minimize_method(self, start, &control, Method::lbfgs(), search) else {
                continue;
            };
            let better = best.as_ref().is_none_or(|(value, _)| found.value < *value);
            if found.value.is_finite() && better {
                let lengths = found.coords.iter().map(|free| Self::length(*free));
                best = Some((found.value, lengths.collect()));
            }
        }
        best.map(|(_, lengths)| lengths)
            .ok_or_else(|| failed("the fit of the lengths of a learned surface"))
    }

    /// The function and its slopes along the free numbers. It is infinite where the covariance
    /// has no factor.
    fn at(&self, free: ArrayView1<f64>) -> (f64, Vec<f64>) {
        let lengths: Vec<f64> = free.iter().map(|free| Self::length(*free)).collect();
        let mut matrix = covariance(&lengths, &self.places, self.noise);
        let size = matrix.nrows();
        for k in 0..size {
            matrix[(k, k)] += JITTER[1];
        }
        let Ok(factor) = matrix.llt(Side::Lower) else {
            return (f64::INFINITY, vec![0.0; free.len()]);
        };
        let solved = Solved::new(&factor, &self.places, self.lowest, None);
        let count = size as f64;
        let determinant: f64 = factor
            .L()
            .diagonal()
            .column_vector()
            .iter()
            .map(|d| d.ln())
            .sum();
        let square = solved.square.max(f64::MIN_POSITIVE);
        let mut value = 0.5 * count * (square / count).ln() + determinant;
        let mut slopes = vec![0.0; free.len()];

        let half = half_solved(&factor, Mat::identity(size, size));
        let inverse = half.transpose() * &half;
        let weight = |i: usize, j: usize| {
            inverse[(i, j)] - count / square * solved.weights[i] * solved.weights[j]
        };
        let starts = offsets(&self.places);
        for (a, first) in self.places.iter().enumerate() {
            for (b, second) in self.places.iter().enumerate().take(a + 1) {
                let block = Block::new(&lengths, first, second);
                let twice = if a == b { 0.5 } else { 1.0 };
                for i in 0..first.values.len() {
                    for j in 0..second.values.len() {
                        let weight = twice * weight(starts[a] + i, starts[b] + j);
                        block.change(i, j, weight, &mut slopes);
                    }
                }
            }
        }
        let [low, high] = LENGTHS.map(f64::ln);
        for ((slope, length), free) in slopes.iter_mut().zip(&lengths).zip(free) {
            let from = (length.ln() - PRIOR[0].ln()) / PRIOR[1];
            value += 0.5 * from * from;
            *slope += from / PRIOR[1];
            *slope *= 0.5 * (high - low) / free.cosh().powi(2);
        }
        (value, slopes)
    }
}

impl eindir_core::Objective<f64> for Likelihood<'_> {
    fn dim(&self) -> usize {
        self.places[0].inverse.len()
    }

    fn bounds(&self) -> &eindir_core::Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.at(x).0
    }
}

impl eindir_core::Gradient<f64> for Likelihood<'_> {
    fn dim(&self) -> usize {
        self.places[0].inverse.len()
    }

    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.at(x).1.into()
    }
}

impl eindir_core::DifferentiableObjective<f64> for Likelihood<'_> {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let (value, slopes) = self.at(x);
        (value, slopes.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden_workflow::noise::Signs;

    /// Three bonds with a cubic term, in bohr and hartree, and the gradient.
    fn bonds(x: &[f64]) -> (f64, Vec<f64>) {
        let (mut energy, mut gradient) = (0.0, vec![0.0; 9]);
        let bonds = [(2.0, 0.1, 0.0), (2.0, 0.2, 0.3), (3.0, 0.05, 0.0)];
        for ((i, j), (length, stiff, cubic)) in pairs(3).zip(bonds) {
            let apart = [0, 1, 2].map(|k| x[3 * i + k] - x[3 * j + k]);
            let r = exact_dot_f64(&apart, &apart).sqrt();
            let d = r - length;
            energy += stiff * d * d * (1.0 - cubic * d);
            let slope = stiff * d * (2.0 - 3.0 * cubic * d) / r;
            for (k, part) in apart.into_iter().enumerate() {
                gradient[3 * i + k] += slope * part;
                gradient[3 * j + k] -= slope * part;
            }
        }
        (energy, gradient)
    }

    const MIDDLE: [f64; 9] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, -0.6, 1.9, 0.0];

    fn near(signs: &mut Signs, width: f64) -> Vec<f64> {
        MIDDLE.iter().map(|x| x + width * signs.normal()).collect()
    }

    /// `count` places with random errors `noise` of the energies and forces.
    fn learned(count: usize, noise: [f64; 2]) -> LearnedSurface {
        let mut signs = Signs::new(4);
        let mut surface = LearnedSurface::new(3, noise);
        for _ in 0..count {
            let x = near(&mut signs, 0.15);
            let (mut energy, mut gradient) = bonds(&x);
            energy += noise[0] * signs.normal();
            gradient
                .iter_mut()
                .for_each(|slope| *slope += noise[1] * signs.normal());
            surface.add(&x, energy, &gradient).unwrap();
        }
        surface.learn().unwrap();
        surface
    }

    /// Largest error of the surface at places like the known ones.
    fn error(surface: &LearnedSurface) -> f64 {
        let mut signs = Signs::new(99);
        let errors = (0..40).map(|_| {
            let x = near(&mut signs, 0.1);
            (surface.energies(&x)[0] - bonds(&x).0).abs()
        });
        errors.fold(0.0, f64::max)
    }

    #[test]
    fn it_is_the_process_of_gpridge() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/learned_surface_gpridge.json"
        );
        let data: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        let list = |value: &serde_json::Value| -> Vec<f64> {
            let values = value.as_array().unwrap().iter();
            values.map(|value| value.as_f64().unwrap()).collect()
        };
        let rows = |name: &str| -> Vec<Vec<f64>> {
            data[name].as_array().unwrap().iter().map(list).collect()
        };
        let mut surface = LearnedSurface::new(3, [0.0; 2]);
        let (energies, gradients) = (list(&data["energies"]), rows("gradients"));
        for ((x, energy), gradient) in rows("geometries").iter().zip(energies).zip(&gradients) {
            surface.add(x, energy, gradient).unwrap();
        }
        let jitter = [data["jitter"].as_f64().unwrap()];
        let lengths = list(&data["lengths"]);
        // The library was asked for a process without a mean.
        surface
            .fit_to_all(lengths, [0.0; 2], &jitter, Some(0.0))
            .unwrap();
        let found = surface.energies(&rows("asked").concat());
        for (found, learned) in found.into_iter().zip(list(&data["learned"])) {
            assert!((found - learned).abs() < 2e-7, "{found} {learned}");
        }
    }

    #[test]
    fn it_learns_a_molecule() {
        let [few, more] = [8, 20].map(|count| error(&learned(count, [0.0; 2])));
        assert!(few < 4e-3 && more < 2e-4, "{few:e} {more:e}");
    }

    /// The gradient of a known place comes back, so the slopes have the right signs.
    #[test]
    fn it_has_the_slopes_that_it_was_given() {
        let mut signs = Signs::new(4);
        let x = near(&mut signs, 0.15);
        let surface = learned(3, [0.0; 2]);
        let (energy, gradient) = bonds(&x);
        assert!((surface.energies(&x)[0] - energy).abs() < 1e-6);
        for (k, slope) in gradient.iter().enumerate() {
            let [up, down] = [1e-4, -1e-4].map(|step| {
                let mut x = x.clone();
                x[k] += step;
                surface.energies(&x)[0]
            });
            assert!(((up - down) / 2e-4 - slope).abs() < 1e-5, "{k}");
        }
    }

    /// A small imaginary step gives the slope, and a real geometry the real value.
    #[test]
    fn it_goes_to_complex_geometries() {
        let surface = learned(12, [0.0; 2]);
        let x = near(&mut Signs::new(7), 0.1);
        for k in 0..9 {
            let mut z: Vec<c64> = x.iter().map(|x| c64::new(*x, 0.0)).collect();
            z[k].im = 1e-4;
            let found = surface.complex_energies(&z)[0];
            let [up, down] = [1e-4, -1e-4].map(|step| {
                let mut x = x.clone();
                x[k] += step;
                surface.energies(&x)[0]
            });
            assert!((found.re - surface.energies(&x)[0]).abs() < 1e-8);
            assert!((found.im - 0.5 * (up - down)).abs() < 1e-10);
        }
    }

    #[test]
    fn far_from_the_known_places_it_rises() {
        let surface = learned(12, [0.0; 2]);
        let mut x = MIDDLE.to_vec();
        assert!(surface.away(&x)[0] < REACH);
        x[3] = 0.6;
        assert!(surface.away(&x)[0] > 4.0 * REACH);
        assert!(surface.energies(&x)[0] > STEEP * MOST_RISE - 0.1);
        let z: Vec<c64> = x.iter().map(|x| c64::new(*x, 0.0)).collect();
        assert!((surface.complex_energies(&z)[0].re - surface.energies(&x)[0]).abs() < 0.1);
        let flat = LearnedSurface {
            bounded: false,
            ..surface.clone()
        };
        assert!(flat.energies(&x)[0] < surface.energies(&x)[0] - 0.9 * STEEP * MOST_RISE);
    }

    /// The error of the surface stays below the noise of the forces times a bond's motion, and
    /// a surface that is told of no noise is worse.
    #[test]
    fn it_takes_the_noise_of_an_engine() {
        let noise = [1e-5, 1e-4];
        let told = learned(40, noise);
        let mut untold = told.clone();
        untold.noise = [0.0; 2];
        untold.fit = None;
        untold.learn().unwrap();
        let [told, untold] = [told, untold].map(|surface| error(&surface));
        assert!(told < 3e-5 && told < untold, "{told:e} {untold:e}");
    }

    #[test]
    fn the_slopes_of_the_likelihood_are_its_changes() {
        let surface = learned(6, [0.0; 2]);
        let places = surface.known.iter().collect();
        let likelihood = Likelihood::new(places, [1e-6; 2], surface.lowest);
        let at = Array1::from(vec![0.1, -0.2, 0.05]);
        let (_, slopes) = likelihood.at(at.view());
        for (k, slope) in slopes.into_iter().enumerate() {
            let [up, down] = [1e-5, -1e-5].map(|step| {
                let mut at = at.clone();
                at[k] += step;
                likelihood.at(at.view()).0
            });
            let expected = (up - down) / 2e-5;
            assert!(
                (slope - expected).abs() < 1e-4 * expected.abs().max(1.0),
                "{slope} {expected}"
            );
        }
    }

    /// A place far from the known ones comes first, and each choice lowers the doubt.
    #[test]
    fn it_asks_where_it_knows_least() {
        let mut surface = learned(6, [0.0; 2]);
        let mut signs = Signs::new(21);
        let mut candidates: Vec<Vec<f64>> = (0..30).map(|_| near(&mut signs, 0.02)).collect();
        candidates[17] = near(&mut signs, 0.0);
        candidates[17][3] += 0.6;
        let all = candidates.concat();
        let Choice { chosen, deviations } = surface.choose(&all, 4).unwrap();
        assert_eq!(chosen.len(), 4);
        let least_known = (0..30).max_by(|a, b| deviations[*a].total_cmp(&deviations[*b]));
        assert_eq!(least_known, Some(17));
        assert!(chosen.contains(&17), "{chosen:?}");
        let variance = surface.fitted().variance;
        for k in chosen {
            let (energy, gradient) = bonds(&candidates[k]);
            surface.add(&candidates[k], energy, &gradient).unwrap();
        }
        surface.learn().unwrap();
        let scale = (surface.fitted().variance / variance).sqrt();
        let after = surface.choose(&all, 1).unwrap().deviations;
        assert!(after[17] < 0.05 * scale * deviations[17]);
    }

    /// A straight molecule has no slope along its bend, and the process takes it as it is.
    #[test]
    fn a_straight_molecule_has_fewer_directions() {
        let mut surface = LearnedSurface::new(3, [0.0; 2]);
        let x = [0.0, 0.0, 0.0, 2.1, 0.0, 0.0, -1.9, 0.0, 0.0];
        let (energy, gradient) = bonds(&x);
        surface.add(&x, energy, &gradient).unwrap();
        assert_eq!(surface.known[0].directions.len(), 2);
        surface.learn().unwrap();
        assert!((surface.energies(&x)[0] - energy).abs() < 1e-6);
    }
}
