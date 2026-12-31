//! The golden-rule rate of an inverted crossing as an integral over real time.
//!
//! The rate is
//! ```text
//! k Z = int dt C(s + i t),   C(z) = Tr[D exp(-(beta - z) H_0) D exp(-z H_1)],   hbar = 1
//! ```
//! The leading order of `C` in `hbar` is `D^2 F exp(-S)`, with the action `S` and the fluctuations
//! `F` of the path that spends the time `beta - z` on the reactant and `z` on the product. The
//! instanton is steepest descent of this integral at a real `z < 0`. Next to a soft well the
//! leading order is wrong there: the path from time zero to the instanton crosses places where it
//! is not unique.
//!
//! The integral of the leading order has the same value on every contour, until the contour crosses
//! a pair of complex times where the path is not unique. Such pairs can be close to the real axis on
//! either side of a minimum of `ln C`, and then the contours fall into groups with different values.
//! So `ln C` is followed on the real axis from time zero, where the path rests at the minimum of the
//! reactant, to negative times. A curve starts at each minimum on the way, and on it `C` falls and
//! keeps its phase. The curve is short, and nothing cancels on it. Straight lines before the first
//! minimum are there because the curve can be on the wrong side of such a pair, or because there is
//! no minimum. The exact `ln C` has no concave part on the real axis, and the exact `|C|` on a
//! straight line is nowhere larger than at its start. So the straight lines start before the first
//! concave part, and a line that breaks the second condition has no integral.
//!
//! The next order of `C` in `hbar` has two loops,
//! ```text
//! C = D^2 F exp(-S) (1 + q),   q = -<V4>/8 + <V3 V3>/8 + <V3 V3>/12 + ...,
//! ```
//! with the third and fourth derivatives of the surfaces, the first and second ones of `ln D` at
//! the hops, and the Green's functions of the path. That of the partition function is taken off.
//! `int |C q| dt` over the integral is large on a contour where the leading order fails. The best
//! straight line and the best curve are those where it is smallest, and `ln k` is their mean. The
//! curve counts more the less cancels on it and the more its next order is negative everywhere. The
//! error comes from the next order and from the distance between the two.
//!
//! The path is complex, so the surfaces have to be known at complex coordinates, as polynomials
//! are. An engine is not, and [`super::fitted_surfaces`] puts a polynomial in its place.
//!
//! The path is symmetric about its turning points, so half of each time is enough. The action
//! is a sum over Gauss--Lobatto elements on a line of complex time. Eliminating them one by one
//! from a turning point to the hop gives the boundary operators `L_N` and `L_D` of each side,
//! with the turning point free and held, and
//! ```text
//! F^2 = 4^-d det(L_D0 - L_N0) det(L_D1 - L_N1) / (det(L_N0 + L_N1) det(L_D0 + L_D1)).
//! ```

use std::f64::consts::PI;
use std::ops::Range;

use faer::linalg::solvers::Solve;
use faer::{c64, Mat};
use rayon::prelude::*;
use rgsafemath_core::{exp_certified, ln_certified};
use serde::Serialize;

use crate::diabatic_states::Polynomial;
use super::{refused, SurfaceFitRecord};
use crate::error::SiError;
use crate::quad::gauss_lobatto_rule;
use crate::workflow::Refusal;

/// Degree of an element.
const DEGREE: usize = 10;
/// Largest `omega |h|` of an element.
const PHASE: f64 = 4.0;
const MOST_ELEMENTS: usize = 60;
/// Step of the last Newton iteration, relative to one bohr or to the size of the coordinates.
/// The next one would be about its square.
const CONVERGED: f64 = 1e-8;
const NEWTON_STEPS: usize = 12;
/// Newton steps above which the time step is halved, and how often that is done.
const EASY_STEPS: usize = 7;
const HALVINGS: usize = 12;
const AXIS_HALVINGS: usize = 4;
/// Largest change of the phase of the determinant in one step of the time.
const PHASE_STEP: f64 = 1.0;
/// Time on the product at the start, in units of `beta`. A side without any time has no elements.
const START: f64 = 1e-5;
/// Steps of the first sum over the time, in inverse widths of the energy gap.
const TIME_STEP: f64 = 0.25;
/// Longest time of a line, in inverse widths of the energy gap, and most steps to it. A product that
/// falls slowly next to a vibration needs more than 100 widths.
const LONGEST: f64 = 250.0;
const MOST_TIMES: usize = 1500;
/// Size of `C` over its value at the start where the integral ends, relative to the integral.
const DECAYED: f64 = 1e-6;
/// Change of the integral with every second time only. That with all times is much better.
pub(super) const SUMMED: f64 = 1e-3;
/// Largest `|C|` on a straight line over that at its start. It is one for the exact `C`.
const BOUND: f64 = 2.0;
/// Change of `ln (k Z)` on finer elements that is accepted.
const SAME: f64 = 0.01;
/// Largest step on the way to a time on the real axis, that of the search for the minima, and the
/// last time there, in units of `beta`.
const AXIS_STEP: f64 = 0.02;
const SEARCH_STEP: f64 = 0.0025;
const AXIS_END: f64 = 2.0;
/// Starts of the straight lines, relative to the first minimum or the first concave part.
const STARTS: [f64; 3] = [0.25, 0.5, 0.75];
/// The same for an upper limit of the rate, and the largest next order of `|C|` for it.
const LIMIT_STARTS: [f64; 6] = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75];
const LIMIT_ORDER: f64 = 0.5;
/// Step of `sqrt(ln C_0 - ln C)` on a curve, and the number of steps.
const FALL_STEP: f64 = 0.25;
const FALL_STEPS: usize = 15;
/// Smallest part of the integral, relative to the largest one, whose next order counts.
const COUNTED: f64 = 1e-3;
/// Weight of what cancels on a straight line next to the size of its next order.
const CANCELS: f64 = 0.02;
/// Largest logarithm of `int |C| dt` over the integral on a curve that no straight line checks.
const ALONE: f64 = 0.05;
/// Share in the mean above which finer elements have to confirm a contour.
const SMALL_SHARE: f64 = 0.01;
/// Difference of `ln k` between line and curve from which their shares follow fitted surfaces, and
/// the product of the shares below which no such surface makes the smaller one count.
const FOLLOWED_DIFFERENCE: f64 = 0.05;
const FOLLOWED_SHARES: f64 = 1e-4;
/// `int |C q| dt` over the integral of the contour that is taken above which the next order is as
/// large as the leading one. The error then has to hold every contour and the instanton.
const LARGE: f64 = 1.0;
/// The same above which a contour says nothing about the rate.
const USELESS: f64 = 5.0;
/// The same up to which the error of an instanton still has to hold the contour.
const FARTHEST: f64 = 100.0;
/// Factor that holds the instanton rate in 99.5 % of 3468 rows of models with an inverted crossing.
pub(super) const INSTANTON: f64 = 5.0;
/// The same above which the instanton has the better rate.
const RIVAL: f64 = 1.5;
/// Green's function between two nodes, relative to the largest one, below which it is left out.
/// It counts with its third power.
const FAR: f64 = 1e-3;
/// Largest number of coordinates of all nodes with a next order.
const MOST_UNKNOWNS: usize = 1200;

type Matrix = Mat<c64>;

/// A surface or a coupling that is known at complex coordinates.
pub(super) trait ComplexSurface: Sync {
    /// The derivatives of each of these `orders` at `x`, each as a full row-major tensor.
    fn derivatives(&self, x: &[c64], orders: Range<usize>) -> Vec<Vec<c64>>;
}

impl ComplexSurface for Polynomial {
    fn derivatives(&self, x: &[c64], orders: Range<usize>) -> Vec<Vec<c64>> {
        let d = x.len();
        let tensor = |order: usize| {
            let mut entries: Vec<c64> = Vec::with_capacity(d.pow(order as u32));
            for place in 0..d.pow(order as u32) {
                let mut by: Vec<usize> = (0..order as u32)
                    .rev()
                    .map(|k| place / d.pow(k) % d)
                    .collect();
                by.sort_unstable();
                // The same derivative with the coordinates in order comes first.
                let first = by.iter().fold(0, |sum, k| sum * d + k);
                entries.push(match entries.get(first) {
                    Some(known) => *known,
                    None => self.complex(x, &by),
                });
            }
            entries
        };
        orders.map(tensor).collect()
    }
}

fn zero() -> c64 {
    c64::new(0.0, 0.0)
}

/// Largest matrix that [`eliminate`] takes. A call of `faer` costs more than the whole elimination
/// of one element with few coordinates.
const SMALL: usize = 40;

/// Solution of `a x = b` and `ln det a`, up to a full turn.
fn solve(a: &Matrix, b: &Matrix) -> (Matrix, c64) {
    if a.nrows() <= SMALL {
        return eliminate(a, b);
    }
    let lu = a.partial_piv_lu();
    let mut log = (0..a.nrows()).fold(zero(), |sum, i| sum + lu.U()[(i, i)].ln());
    if lu.P().arrays().0.len() == a.nrows() && odd(lu.P().arrays().0) {
        log += c64::new(0.0, PI);
    }
    (lu.solve(b), log)
}

/// [`solve`] by Gaussian elimination with row pivots.
fn eliminate(a: &Matrix, b: &Matrix) -> (Matrix, c64) {
    let (n, columns) = (a.nrows(), b.ncols());
    let width = n + columns;
    let entry = |k: usize| match (k / width, k % width) {
        (i, j) if j < n => a[(i, j)],
        (i, j) => b[(i, j - n)],
    };
    let mut rows: Vec<c64> = (0..n * width).map(entry).collect();
    let mut log = zero();
    for k in 0..n {
        let size = |i: &usize| rows[i * width + k].norm_sqr();
        let largest = (k + 1..n).fold(k, |best, i| if size(&i) > size(&best) { i } else { best });
        if largest != k {
            for j in k..width {
                rows.swap(k * width + j, largest * width + j);
            }
            log += c64::new(0.0, PI);
        }
        let (above, below) = rows.split_at_mut((k + 1) * width);
        let pivot = &above[k * width..];
        log += pivot[k].ln();
        for row in below.chunks_exact_mut(width) {
            let factor = row[k] / pivot[k];
            for (value, own) in row[k + 1..].iter_mut().zip(&pivot[k + 1..]) {
                *value -= factor * *own;
            }
        }
    }
    let mut x = Matrix::zeros(n, columns);
    for j in 0..columns {
        for i in (0..n).rev() {
            let known = (i + 1..n).fold(zero(), |sum, k| sum + rows[i * width + k] * x[(k, j)]);
            x[(i, j)] = (rows[i * width + n + j] - known) / rows[i * width + i];
        }
    }
    (x, log)
}

/// Inverse of a symmetric matrix of blocks of `size` where only neighbours have entries. The last
/// block can be larger. Each pair of blocks takes one product, and the general inverse takes one
/// for each three blocks. Like [`RealTime::side`] it has no pivots between the blocks.
fn inverse_of_blocks(a: &Matrix, size: usize) -> Matrix {
    let n = a.nrows();
    let count = (n / size).max(1);
    let end = |k: usize| if k + 1 == count { n } else { (k + 1) * size };
    let block =
        |i: usize, j: usize| a.submatrix(i * size, j * size, end(i) - i * size, end(j) - j * size);
    let mut inverse = Matrix::zeros(n, n);
    // `-S_k^-1 A_(k, k + 1)` with what is left of each block after those before it.
    let mut steps: Vec<Matrix> = Vec::with_capacity(count);
    let mut alone: Vec<Matrix> = Vec::with_capacity(count);
    for k in 0..count {
        let mut left = block(k, k).to_owned();
        if let Some(step) = steps.last() {
            left += block(k, k - 1) * step;
        }
        let lu = left.partial_piv_lu();
        alone.push(lu.solve(Matrix::identity(left.nrows(), left.nrows())));
        if k + 1 < count {
            steps.push(-lu.solve(block(k, k + 1)));
        }
    }
    for k in (0..count).rev() {
        let (from, rows) = (k * size, end(k) - k * size);
        let mut own = alone[k].clone();
        if let Some(step) = steps.get(k) {
            let below = end(k);
            let across = step * inverse.submatrix(below, below, end(k + 1) - below, n - below);
            own += across.submatrix(0, 0, rows, end(k + 1) - below) * step.transpose();
            inverse
                .submatrix_mut(from, below, rows, n - below)
                .copy_from(&across);
            inverse
                .submatrix_mut(below, from, n - below, rows)
                .copy_from(across.transpose());
        }
        inverse
            .submatrix_mut(from, from, rows, rows)
            .copy_from(&own);
    }
    inverse
}

/// Whether a permutation is an odd one.
fn odd(places: &[usize]) -> bool {
    let mut seen = vec![false; places.len()];
    let mut odd = false;
    for start in 0..places.len() {
        let mut at = start;
        let mut length = 0;
        while !seen[at] {
            seen[at] = true;
            at = places[at];
            length += 1;
        }
        odd ^= length > 0 && length % 2 == 0;
    }
    odd
}

/// Nodes, weights and `int phi_i' phi_j'` of one element on `[-1, 1]`.
struct Element {
    weights: Vec<f64>,
    stiffness: Vec<f64>,
}

impl Element {
    fn new() -> Result<Self, SiError> {
        let n = DEGREE + 1;
        let rule = gauss_lobatto_rule(n)?;
        let x = &rule.nodes;
        let scale: Vec<f64> = (0..n)
            .map(|i| (0..n).filter(|j| *j != i).map(|j| x[i] - x[j]).product())
            .collect();
        // The derivative of the cardinal function `j` at the node `i`.
        let mut slopes = vec![0.0; n * n];
        for i in 0..n {
            for j in (0..n).filter(|j| *j != i) {
                slopes[i * n + j] = scale[i] / (scale[j] * (x[i] - x[j]));
            }
            slopes[i * n + i] = -(0..n).map(|j| slopes[i * n + j]).sum::<f64>();
        }
        let entry = |cell: usize| {
            let (i, j) = (cell / n, cell % n);
            (0..n)
                .map(|q| rule.weights[q] * slopes[q * n + i] * slopes[q * n + j])
                .sum()
        };
        Ok(Self {
            stiffness: (0..n * n).map(entry).collect(),
            weights: rule.weights,
        })
    }
}

/// The path at one time on the product.
#[derive(Clone)]
struct Path {
    z: c64,
    /// Coordinates at the nodes of both sides, each from the hop to the turning point.
    x: [Vec<c64>; 2],
    /// `S`.
    action: c64,
    /// `ln F^2`, with a phase that has no jumps on the way from time zero.
    log_factor: c64,
}

/// What the elimination of one element leaves.
struct Eliminated {
    /// The inner nodes and the outer one as functions of the node towards the hop.
    inner: Matrix,
    outer: Matrix,
}

struct Side {
    free: Matrix,
    held: Matrix,
    gradient: Matrix,
    /// `ln det(L_D - L_N)`.
    log_gap: c64,
    action: c64,
    elements: Vec<Eliminated>,
}

/// What a row has on the integral over real time.
#[derive(Clone, Debug, Serialize)]
pub struct TimeIntegralRecord {
    /// Without the paths of the other crossings.
    pub rate_per_s: Option<f64>,
    /// At the leading order in `hbar`.
    pub leading_rate_per_s: Option<f64>,
    /// Next order `q` over the leading one. The rate has the factor `1 + q`, or `1 / (1 - q)` where
    /// `q` is negative.
    pub next_order: Option<f64>,
    /// Integral of the size of the next order over that of the leading one. It is larger than
    /// `next_order` where parts of the integral cancel.
    pub next_order_size: Option<f64>,
    /// Difference `d` in `ln k` between the best straight line and the best curve. With a next order
    /// as large as the leading one it is the largest one to any contour.
    pub ln_contour_difference: Option<f64>,
    /// Share `p` of the curve in the mean of `ln k`. `None` where only one contour counts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curve_share: Option<f64>,
    /// Estimated distance of `ln k` to the exact golden-rule rate,
    /// `1.75 next_order_size + 0.01 + sqrt(p (1 - p)) d + 0.2 min(d, 1)`.
    pub ln_error: Option<f64>,
    /// Share of `beta hbar` on the product where the contour starts.
    pub start_time_fraction: Option<f64>,
    /// Mean geometry of the hop.
    pub hop_bohr: Option<Vec<f64>>,
    /// The fit of the surfaces of a molecule with engines.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface_fit: Option<SurfaceFitRecord>,
    pub refusal: Option<Refusal>,
    /// The well of the integral, for a reactant with several.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minimum_bohr: Option<Vec<f64>>,
    /// `ln` of the largest rate that this well can add, where its integral fails and it counts in
    /// the error only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_rate_limit: Option<f64>,
    /// The integrals of the wells that add less.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub other_wells: Vec<TimeIntegralRecord>,
}

impl TimeIntegralRecord {
    /// Takes the rates out of a row that is refused after the integral was found.
    pub(super) fn refuse(&mut self, refusal: &Refusal) {
        self.rate_per_s = None;
        self.leading_rate_per_s = None;
        self.refusal.get_or_insert_with(|| refusal.clone());
        for well in &mut self.other_wells {
            well.refuse(refusal);
        }
    }

    /// `log_unit` is `ln Z` and that of the unit of time.
    pub(super) fn new(
        found: &Result<TimeIntegral, Unsure>,
        log_unit: Option<f64>,
        beta: f64,
    ) -> Self {
        let own = found.as_ref().ok();
        let rate = |log: fn(&TimeIntegral) -> f64| {
            own.zip(log_unit)
                .map(|(own, unit)| exp_certified(log(own) - unit))
        };
        Self {
            rate_per_s: rate(TimeIntegral::log_rate_times_z),
            leading_rate_per_s: rate(|own| own.log),
            next_order: own.map(|own| own.next_order),
            next_order_size: own.map(|own| own.size),
            ln_contour_difference: own.map(|own| own.difference),
            curve_share: own.and_then(|own| own.share),
            ln_error: own.map(TimeIntegral::error),
            start_time_fraction: own.map(|own| own.start / beta),
            hop_bohr: own.map(|own| own.hop.clone()),
            surface_fit: None,
            refusal: found.as_ref().err().map(|unsure| refused(&unsure.reason)),
            minimum_bohr: None,
            ln_rate_limit: None,
            other_wells: Vec::new(),
        }
    }
}

/// The integral on one contour, and what is known about its error.
#[derive(Clone, Debug)]
pub(super) struct TimeIntegral {
    /// `ln (k Z)` at the leading order.
    pub log: f64,
    /// Time on the product at the start of the contour, at most zero.
    pub start: f64,
    /// Mean geometry of the hop.
    pub hop: Vec<f64>,
    /// Next order in `hbar` relative to the leading one.
    pub next_order: f64,
    /// `int |C q| dt` over the integral.
    pub size: f64,
    /// `int |C| dt` over the integral.
    pub cancels: f64,
    /// Difference of `ln (k Z)` between the best line and the best curve. With a large next order it
    /// is the largest one to any contour.
    pub difference: f64,
    /// Share of the curve, for the mean of a line and a curve.
    pub share: Option<f64>,
    /// Lowest and highest `ln (k Z)` of all contours, where the next order is as large as the
    /// leading one.
    pub large: Option<[f64; 2]>,
    /// Every how many points of the contour the sum has.
    skip: usize,
    /// For surfaces that are fitted.
    pub followed: Followed,
    /// For the same: how `ln (k Z)` changes with the surfaces at the leading order.
    pub nodes: Vec<Node>,
}

/// Why no contour gives a rate with an error.
#[derive(Clone, Debug)]
pub(super) struct Unsure {
    pub reason: SiError,
    /// `ln (k Z)` of the best contour, for a row without an instanton, and the size of its next
    /// order.
    best: Option<[f64; 2]>,
    /// `ln (k Z)` of all contours whose next order is below [`FARTHEST`].
    near: Vec<f64>,
}

impl Unsure {
    /// The error of a rate with `ln (k Z)` of `log` that is not from these contours.
    pub fn error(&self, log: f64) -> f64 {
        let away = self.near.iter().map(|near| (near - log).abs());
        ln_certified(INSTANTON) + away.fold(0.0, f64::max)
    }

    /// The same for rates that are smaller by `log`.
    pub fn less(mut self, log: f64) -> Self {
        if let Some([own, _]) = &mut self.best {
            *own -= log;
        }
        self.near.iter_mut().for_each(|near| *near -= log);
        self
    }

    /// The best contour in place of an instanton. Without an error when its next order is too large.
    pub fn best(&self) -> Option<Taken> {
        self.best.map(|[log, size]| Taken {
            log,
            error: (size < USELESS).then(|| 1.75 * size + 0.01 + self.error(log)),
            of_path: false,
        })
    }
}

impl From<SiError> for Unsure {
    fn from(reason: SiError) -> Self {
        Self {
            reason,
            best: None,
            near: Vec::new(),
        }
    }
}

/// `ln (k Z)` of a row and its error.
pub(super) struct Taken {
    pub log: f64,
    pub error: Option<f64>,
    /// That it is the rate of the instanton.
    pub of_path: bool,
}

/// The contours that `ln (k Z)` is the mean of. They are the same function of the surfaces for all
/// surfaces next to those that they were chosen on.
#[derive(Clone, Debug)]
pub(super) struct Followed {
    /// The share of each contour, and every how many of its points the sum has.
    contours: Vec<(f64, Contour, usize)>,
    /// What a contour with a very small share adds to the mean.
    rest: f64,
    /// Whether a line and a curve give different rates, so that their shares have to follow the
    /// surfaces too.
    shares_vary: bool,
}

/// A node of a path of the integral.
#[derive(Clone, Debug)]
pub(super) struct Node {
    pub state: usize,
    /// `ln (k Z)` changes by the real part of this times the change of the surface at `x`.
    pub weight: c64,
    pub x: Vec<c64>,
}

/// Share of the curve in the mean of `ln (k Z)`, next to the best straight line.
///
/// Lines and curve can be on two sides of a pair of times where the path is not unique. The next
/// order of the right curve is negative along all of it and nothing cancels there, so
/// [`TimeIntegral::excess`] is about zero. The three numbers are fitted to exact rates of models.
fn share_of_curve(line: &TimeIntegral, curve: &TimeIntegral) -> f64 {
    let z = 10.0 * (line.next_order.abs().min(1.0) - curve.excess()) + 2.0;
    1.0 / (1.0 + exp_certified(-z.clamp(-50.0, 50.0)))
}

/// The integral of a row and the contours that it is the mean of.
struct Chosen {
    integral: TimeIntegral,
    counted: Vec<(Contour, TimeIntegral)>,
}

impl Chosen {
    /// `None` without any contour. `last` is why a contour is no longer in `known`.
    fn of(
        known: &[(Contour, TimeIntegral)],
        last: Option<&Unsure>,
    ) -> Result<Option<Self>, Unsure> {
        let unsure = |reason: String, own: &TimeIntegral| Unsure {
            reason: SiError::runtime(reason),
            best: Some([own.log_rate_times_z(), own.size]).filter(|[own, _]| own.is_finite()),
            near: Vec::new(),
        };
        let least = |straight: bool, value: fn(&TimeIntegral) -> f64| {
            let own = known
                .iter()
                .filter(|(contour, own)| contour.is_straight() == straight && own.size < USELESS);
            own.min_by(|(_, a), (_, b)| value(a).total_cmp(&value(b)))
        };
        let line = least(true, |own| own.size + CANCELS * ln_certified(own.cancels));
        let curve = least(false, TimeIntegral::excess);
        let (contour, best) = match (line, curve) {
            (Some(line), Some(curve)) => match curve.1.size < line.1.size {
                true => curve,
                false => line,
            },
            (Some(only), None) | (None, Some(only)) => only,
            (None, None) => {
                if let Some(last) = last {
                    return Err(last.clone());
                }
                let best = known
                    .iter()
                    .min_by(|(_, a), (_, b)| a.size.total_cmp(&b.size));
                let Some((_, best)) = best else {
                    return Ok(None);
                };
                let reason = format!(
                    "the next order in hbar is {:.1e} times the integral over real time or more on \
                     every contour",
                    best.size
                );
                return Err(unsure(reason, best));
            }
        };
        if line.is_none() {
            let reason =
                "no straight line checks the only curve of the integral over real time, and";
            if best.size >= LARGE {
                let why = "the next order in hbar is as large as the integral";
                return Err(unsure(format!("{reason} {why}"), best));
            }
            if ln_certified(best.cancels) > ALONE {
                return Err(unsure(format!("{reason} parts of the curve cancel"), best));
            }
        }
        if best.size >= LARGE {
            let logs = known.iter().filter(|(_, own)| own.size < USELESS);
            let logs = logs.map(|(_, own)| own.log_rate_times_z());
            let own = best.log_rate_times_z();
            let [lowest, highest] =
                logs.fold([own; 2], |[low, high], log| [low.min(log), high.max(log)]);
            return Ok(Some(Self {
                integral: TimeIntegral {
                    difference: (highest - own).max(own - lowest),
                    large: Some([lowest, highest]),
                    ..best.clone()
                },
                counted: vec![(*contour, best.clone())],
            }));
        }
        let (Some(line), Some(curve)) = (line, curve) else {
            return Ok(Some(Self {
                integral: best.clone(),
                counted: vec![(*contour, best.clone())],
            }));
        };
        let share = share_of_curve(&line.1, &curve.1);
        let counts = [(1.0 - share, line), (share, curve)];
        let counted = counts.iter().filter(|(share, _)| *share > SMALL_SHARE);
        Ok(Some(Self {
            integral: TimeIntegral::mean(&line.1, &curve.1, share),
            counted: counted.map(|(_, own)| (*own).clone()).collect(),
        }))
    }
}

impl Followed {
    /// Whether the shares follow the surfaces for both or for none.
    pub fn is_followed_like(&self, other: &Self) -> bool {
        self.shares_vary == other.shares_vary
    }
}

impl TimeIntegral {
    /// The mean of `ln (k Z)`, with `share` for the curve.
    fn mean(line: &Self, curve: &Self, share: f64) -> Self {
        let mean = |line: f64, curve: f64| (1.0 - share) * line + share * curve;
        let log = mean(line.log, curve.log);
        let [of_line, of_curve] = [line, curve].map(Self::log_rate_times_z);
        let more = mean(of_line, of_curve) - log;
        let hops = line.hop.iter().zip(&curve.hop);
        let difference = (of_line - of_curve).abs();
        let shares_vary =
            difference > FOLLOWED_DIFFERENCE && share * (1.0 - share) > FOLLOWED_SHARES;
        let counted = [(1.0 - share, line), (share, curve)];
        let counted = counted
            .iter()
            .filter(|(share, _)| shares_vary || *share > SMALL_SHARE);
        let all: f64 = counted.clone().map(|(share, _)| share).sum();
        let counted = counted.map(|(share, own)| (share / all, *own));
        let contours = counted.clone().flat_map(|(share, own)| {
            let contours = own.followed.contours.iter();
            contours.map(move |(part, contour, skip)| (share * part, *contour, *skip))
        });
        let contours = contours.collect();
        let (most, nodes) = Self::joined(counted);
        Self {
            log,
            followed: Followed {
                contours,
                rest: log - most,
                shares_vary,
            },
            nodes,
            start: mean(line.start, curve.start),
            hop: hops.map(|(line, curve)| mean(*line, *curve)).collect(),
            next_order: rgsafemath_core::expm1_certified(more.abs()).copysign(more),
            size: mean(line.size.min(1.0), curve.size),
            cancels: mean(line.cancels, curve.cancels),
            difference,
            share: Some(share),
            large: None,
            skip: line.skip,
        }
    }

    /// `ln (k Z)` at the leading order and the nodes of the mean with these shares.
    fn joined<'b>(parts: impl Iterator<Item = (f64, &'b Self)>) -> (f64, Vec<Node>) {
        let (mut log, mut nodes) = (0.0, Vec::new());
        for (share, own) in parts {
            log += share * own.log;
            nodes.extend(own.nodes.iter().map(|node| Node {
                weight: node.weight * share,
                ..node.clone()
            }));
        }
        (log, nodes)
    }

    /// About zero on a curve whose next order is negative everywhere and on which nothing cancels.
    fn excess(&self) -> f64 {
        self.size + self.next_order + 1.6 * ln_certified(self.cancels)
    }

    /// `ln (k Z)` that draws of fitted surfaces change: the leading order, and with shares that vary
    /// the next one too, because the shares belong to both.
    pub fn followed_log(&self) -> f64 {
        match self.followed.shares_vary {
            true => self.log_rate_times_z(),
            false => self.log,
        }
    }

    /// This integral as one that says nothing about its error.
    pub fn unsure(&self, reason: &str) -> Unsure {
        let own = self.log_rate_times_z();
        Unsure {
            reason: SiError::runtime(reason),
            best: Some([own, self.size]).filter(|[own, _]| own.is_finite()),
            near: vec![own],
        }
    }

    /// `ln (k Z)` with the next order.
    pub fn log_rate_times_z(&self) -> f64 {
        self.log + rgsafemath_core::ln1p_certified(self.next_order.abs()).copysign(self.next_order)
    }

    /// Error of `ln k`, with the distance to the exact rate.
    pub fn error(&self) -> f64 {
        let other = self.share.map_or(0.0, |share| {
            (share * (1.0 - share)).sqrt() * self.difference + 0.2 * self.difference.min(1.0)
        });
        1.75 * self.size + 0.01 + other
    }

    /// The rate next to an instanton with `ln (k Z)` of `path`. Where the next order is as large as
    /// the leading one the error holds the instanton and every contour, and it is larger without an
    /// instanton. The rate is that of the instanton when no contour could be the right one.
    pub fn next_to(&self, path: Option<f64>) -> Taken {
        let own = self.log_rate_times_z();
        let Some([lowest, highest]) = self.large else {
            return Taken {
                log: own,
                error: Some(self.error()),
                of_path: false,
            };
        };
        let instead = path.filter(|_| self.size >= RIVAL);
        let log = instead.unwrap_or(own);
        let ends = [Some(lowest), Some(highest), path].into_iter().flatten();
        let difference = ends.map(|end| (end - log).abs()).fold(0.0, f64::max);
        let unchecked = path.map_or(ln_certified(INSTANTON), |_| 0.0);
        Taken {
            log,
            error: Some(1.75 * self.size + 0.01 + difference + unchecked),
            of_path: instead.is_some(),
        }
    }
}

/// A point of a contour, and `C dz / i` there with the step, relative to `C` at the start.
struct Part {
    size: c64,
    path: Path,
}

/// Points of a contour from the real axis upwards. The other half is its mirror image.
struct Points {
    /// `ln C` at the start.
    origin: f64,
    parts: Vec<Part>,
    /// The next order is smooth, so every `smooth`th point is enough for it.
    smooth: usize,
}

impl Points {
    /// Every `skip`th point with its part of the integral.
    fn taken(&self, skip: usize) -> impl Iterator<Item = (c64, &Path)> + '_ {
        let taken = self.parts.iter().enumerate().step_by(skip);
        taken.map(move |(k, part)| {
            let weight = if k == 0 { 1.0 } else { 2.0 } * skip as f64;
            (part.size * weight, &part.path)
        })
    }
}

/// Where a contour starts, and how it goes on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Contour {
    /// `start + i t`.
    Straight(f64),
    /// The curve from the minimum next to `near` on which `C` falls and keeps its phase. `width` is
    /// the scale of the time there.
    Falling { near: f64, width: f64 },
}

impl Contour {
    fn is_straight(self) -> bool {
        matches!(self, Self::Straight(_))
    }
}

pub(super) struct RealTime<'a> {
    states: [&'a dyn ComplexSurface; 2],
    coupling: &'a dyn ComplexSurface,
    masses: &'a [f64],
    minimum: &'a [f64],
    beta: f64,
    /// Largest frequency along the path.
    fastest: f64,
    element: Element,
}

/// Why a line has no integral.
enum Failure {
    /// The correlation function does not decay in the real time.
    Endless,
    Other(SiError),
}

impl From<SiError> for Failure {
    fn from(error: SiError) -> Self {
        Self::Other(error)
    }
}

impl<'a> RealTime<'a> {
    pub fn new(
        states: &'a [impl ComplexSurface; 2],
        coupling: &'a impl ComplexSurface,
        masses: &'a [f64],
        minimum: &'a [f64],
        beta: f64,
        fastest: f64,
    ) -> Result<Self, SiError> {
        Ok(Self {
            states: states.each_ref().map(|state| state as &dyn ComplexSurface),
            coupling,
            masses,
            minimum,
            beta,
            fastest,
            element: Element::new()?,
        })
    }

    fn d(&self) -> usize {
        self.masses.len()
    }

    /// Half of the time on each surface.
    fn halves(&self, z: c64) -> [c64; 2] {
        [(c64::new(self.beta, 0.0) - z) * 0.5, z * 0.5]
    }

    /// Elements of both sides that resolve the times up to `z`.
    fn counts(&self, z: c64) -> Result<[usize; 2], SiError> {
        let counts = self
            .halves(z)
            .map(|half| (self.fastest * half.norm() / PHASE).ceil().max(1.0));
        if counts.iter().any(|count| *count > MOST_ELEMENTS as f64) {
            return Err(SiError::runtime(
                "the path over the real time needs too many elements",
            ));
        }
        Ok(counts.map(|count| count as usize))
    }

    /// The matrix and the gradient of the half action of one element, and its action.
    fn assemble(&self, side: usize, x: &[c64], h: c64) -> (Matrix, Vec<c64>, c64) {
        let (d, n) = (self.d(), DEGREE + 1);
        let mut matrix = Matrix::zeros(n * d, n * d);
        let mut gradient = vec![zero(); n * d];
        let mut action = zero();
        let kinetic = c64::new(2.0, 0.0) / h;
        for i in 0..n {
            for j in 0..n {
                let part = kinetic * self.element.stiffness[i * n + j];
                for k in 0..d {
                    let part = part * self.masses[k];
                    matrix[(i * d + k, j * d + k)] += part;
                    gradient[i * d + k] += part * x[j * d + k];
                }
            }
        }
        for (place, slope) in x.iter().zip(&gradient) {
            action += *place * *slope * 0.5;
        }
        for i in 0..n {
            let weight = h * (0.5 * self.element.weights[i]);
            let point = &x[i * d..(i + 1) * d];
            let own = self.states[side].derivatives(point, 0..3);
            action += weight * own[0][0];
            for a in 0..d {
                gradient[i * d + a] += weight * own[1][a];
                for b in 0..d {
                    matrix[(i * d + a, i * d + b)] += weight * own[2][a * d + b];
                }
            }
        }
        (matrix, gradient, action)
    }

    /// Eliminates one side from its turning point to the hop.
    fn side(&self, side: usize, x: &[c64], half: c64) -> Side {
        let (d, p) = (self.d(), DEGREE);
        let count = (x.len() / d - 1) / p;
        let h = half / count as f64;
        let inside = (p - 1) * d;
        let mut free = Matrix::zeros(d, d);
        let mut held: Option<Matrix> = None;
        let mut outer_gradient = Matrix::zeros(d, 1);
        let mut log_gap = zero();
        let mut whole = zero();
        let mut elements = Vec::with_capacity(count);
        for element in (0..count).rev() {
            let nodes = &x[element * p * d..((element + 1) * p + 1) * d];
            let (matrix, gradient, action) = self.assemble(side, nodes, h);
            whole += action;
            let ends = |k: usize| if k < d { k } else { k - d + p * d };
            let inner = Matrix::from_fn(inside, inside, |i, j| matrix[(i + d, j + d)]);
            let right = Matrix::from_fn(inside, 2 * d + 1, |i, j| {
                if j < 2 * d {
                    matrix[(i + d, ends(j))]
                } else {
                    gradient[i + d]
                }
            });
            let (solved, _) = solve(&inner, &right);
            let coupled = Matrix::from_fn(2 * d, inside, |i, j| matrix[(ends(i), j + d)]);
            let removed = &coupled * &solved;
            let block = |i: usize, j: usize| matrix[(ends(i), ends(j))] - removed[(i, j)];
            let near = Matrix::from_fn(d, d, block);
            let across = Matrix::from_fn(d, d, |i, j| block(i, j + d));
            let far = Matrix::from_fn(d, d, |i, j| block(i + d, j + d));
            let slope = |i: usize| gradient[ends(i)] - removed[(i, 2 * d)];
            let far_free = &far + &free;
            let right = Matrix::from_fn(d, d + 1, |i, j| {
                if j < d {
                    across[(j, i)]
                } else {
                    slope(i + d) + outer_gradient[(i, 0)]
                }
            });
            let (outer, log_free) = solve(&far_free, &right);
            let pulled = &across * &outer;
            let (_, log_across) = solve(&across, &near);
            free = Matrix::from_fn(d, d, |i, j| near[(i, j)] - pulled[(i, j)]);
            log_gap = log_gap + log_across * 2.0 - log_free;
            held = Some(match held {
                None => near,
                Some(held) => {
                    let (far, log_held) = solve(&(&far + &held), &across.transpose().to_owned());
                    log_gap -= log_held;
                    near - &across * &far
                }
            });
            outer_gradient = Matrix::from_fn(d, 1, |i, _| slope(i) - pulled[(i, d)]);
            elements.push(Eliminated {
                inner: solved,
                outer,
            });
        }
        elements.reverse();
        Side {
            free,
            held: held.unwrap_or_else(|| Matrix::zeros(d, d)),
            gradient: outer_gradient,
            log_gap,
            action: whole,
            elements,
        }
    }

    /// Relaxes the path at the time `z` from `x`. Gives the number of Newton steps too.
    fn relax(&self, z: c64, mut x: [Vec<c64>; 2]) -> Option<(Path, usize)> {
        let (d, p) = (self.d(), DEGREE);
        let halves = self.halves(z);
        for step in 0..NEWTON_STEPS {
            let sides = [0, 1].map(|side| self.side(side, &x[side], halves[side]));
            let free = &sides[0].free + &sides[1].free;
            let held = &sides[0].held + &sides[1].held;
            let (hop, log_free) = solve(&free, &(&sides[0].gradient + &sides[1].gradient));
            let mut largest = 0.0_f64;
            for (values, side) in x.iter_mut().zip(&sides) {
                let mut change: Vec<c64> = (0..d).map(|i| -hop[(i, 0)]).collect();
                for i in 0..d {
                    values[i] += change[i];
                    largest = largest.max(change[i].norm());
                }
                for (e, element) in side.elements.iter().enumerate() {
                    let outer: Vec<c64> = (0..d)
                        .map(|i| {
                            (0..d).fold(-element.outer[(i, d)], |sum, j| {
                                sum - element.outer[(i, j)] * change[j]
                            })
                        })
                        .collect();
                    for i in 0..(p - 1) * d {
                        let own = (0..d).fold(-element.inner[(i, 2 * d)], |sum, j| {
                            sum - element.inner[(i, j)] * change[j]
                                - element.inner[(i, j + d)] * outer[j]
                        });
                        values[(e * p + 1) * d + i] += own;
                        largest = largest.max(own.norm());
                    }
                    for i in 0..d {
                        values[(e + 1) * p * d + i] += outer[i];
                        largest = largest.max(outer[i].norm());
                    }
                    change = outer;
                }
            }
            if !largest.is_finite() {
                return None;
            }
            let size = x
                .iter()
                .flatten()
                .fold(1.0_f64, |size, value| size.max(value.norm()));
            if largest < CONVERGED * size {
                let (_, log_held) = solve(&held, &Matrix::zeros(d, 1));
                let log_factor = sides[0].log_gap + sides[1].log_gap
                    - log_free
                    - log_held
                    - 2.0 * d as f64 * rgsafemath_core::ln_certified(2.0_f64);
                let action = (sides[0].action + sides[1].action) * 2.0;
                return Some((
                    Path {
                        z,
                        x,
                        action,
                        log_factor,
                    },
                    step + 1,
                ));
            }
        }
        None
    }

    /// The path at a time close to zero.
    fn rest(&self, counts: [usize; 2], back: bool) -> Result<Path, SiError> {
        let still = |count: usize| {
            let place = self.minimum.iter().map(|value| c64::new(*value, 0.0));
            place
                .cycle()
                .take((count * DEGREE + 1) * self.d())
                .collect::<Vec<_>>()
        };
        let z = c64::new(if back { -START } else { START } * self.beta, 0.0);
        let found = self.relax(z, counts.map(still));
        let (mut path, _) =
            found.ok_or_else(|| SiError::runtime("the path does not start at the reactant"))?;
        path.log_factor.im = 0.0;
        Ok(path)
    }

    /// The path at `z`, followed from `from`. `before` is one more path of the same line.
    fn follow(
        &self,
        before: Option<&Path>,
        from: &Path,
        z: c64,
        halvings: usize,
    ) -> Result<Path, SiError> {
        let share = before.map(|before| (z - from.z) / (from.z - before.z));
        let guess = [0, 1].map(|side| match (before, share) {
            (Some(before), Some(share)) => from.x[side]
                .iter()
                .zip(&before.x[side])
                .map(|(x, last)| *x + (*x - *last) * share)
                .collect(),
            _ => from.x[side].clone(),
        });
        if let Some((mut path, steps)) = self.relax(z, guess) {
            let turn = path.log_factor.im - from.log_factor.im;
            let turn = turn - 2.0 * PI * (turn / (2.0 * PI)).round();
            path.log_factor.im = from.log_factor.im + turn;
            if steps <= EASY_STEPS && turn.abs() < PHASE_STEP {
                return Ok(path);
            }
        }
        if halvings == 0 {
            return Err(SiError::runtime(
                "the path over the real time was lost on its way from the reactant",
            ));
        }
        let middle = self.follow(before, from, (from.z + z) * 0.5, halvings - 1)?;
        self.follow(Some(from), &middle, z, halvings - 1)
    }

    fn hop<'b>(&self, path: &'b Path) -> &'b [c64] {
        &path.x[0][..self.d()]
    }

    /// `ln C`.
    fn log(&self, path: &Path) -> c64 {
        let coupling = self.coupling.derivatives(self.hop(path), 0..1)[0][0];
        path.log_factor * 0.5 - path.action + (coupling * coupling).ln()
    }

    /// The mean of the best straight line and the best curve, see [`share_of_curve`]. An error when
    /// no contour says anything about the rate. Finer elements have to give the same on each contour
    /// that counts. `None` when the correlation function does not decay on the straight lines, as
    /// for a product that is bound.
    pub fn integral(&self) -> Result<Option<TimeIntegral>, Unsure> {
        let found: Vec<_> = self
            .contours()?
            .into_par_iter()
            .map(|contour| (contour, self.along(contour, 0, true)))
            .collect();
        let endless = |(_, found): &(_, Result<_, Failure>)| matches!(found, Err(Failure::Endless));
        let endless = found.iter().any(endless);
        let mut failure = None;
        let mut known: Vec<(Contour, TimeIntegral)> = Vec::new();
        for (contour, found) in found {
            match found {
                Ok(own) => known.extend(own.into_iter().map(|own| (contour, own))),
                Err(Failure::Endless) => {}
                Err(Failure::Other(error)) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if endless && !known.iter().any(|(contour, _)| contour.is_straight()) {
            return Ok(None);
        }
        let near = known.iter().filter(|(_, own)| own.size < FARTHEST);
        let near: Vec<f64> = near.map(|(_, own)| own.log_rate_times_z()).collect();
        let mut last = None;
        loop {
            let chosen = Chosen::of(&known, last.as_ref()).map_err(|unsure| Unsure {
                near: near.clone(),
                ..unsure
            })?;
            let Some(chosen) = chosen else {
                return failure.map_or(Ok(None), |error| Err(error.into()));
            };
            let mut counted = chosen.counted.iter();
            let worse = counted.find_map(|(contour, own)| {
                let reason = self.changes_on_finer_elements(*contour, own).err()?;
                Some((*contour, reason))
            });
            let Some((contour, reason)) = worse else {
                return Ok(Some(chosen.integral));
            };
            // The other contours are still there.
            known.retain(|(other, _)| *other != contour);
            let own = &chosen.integral;
            last = Some(Unsure {
                reason,
                best: Some([own.log_rate_times_z(), own.size]).filter(|[own, _]| own.is_finite()),
                near: Vec::new(),
            });
        }
    }

    /// Upper limit of `ln (k Z)`, for a well whose integral has no error.
    ///
    /// The exact `|C|` on a straight line is nowhere larger than at its start, and its integral is an
    /// upper limit of the rate. Close to time zero the leading order of `C` is good enough for it
    /// where the one at the end of the axis is not. `None` when no line has a small next order.
    pub fn limit(&self) -> Option<f64> {
        let logs = self.contours().ok()?;
        let first = logs.iter().find_map(|contour| match contour {
            Contour::Straight(start) => Some(start / STARTS[0]),
            Contour::Falling { .. } => None,
        })?;
        let lines = LIMIT_STARTS.map(|share| Contour::Straight(share * first));
        let limits = lines.into_par_iter().filter_map(|line| {
            let own = self.along(line, 0, true).ok()?.pop()?;
            let relative = own.size / own.cancels;
            (relative < LIMIT_ORDER).then(|| own.log + ln_certified(own.cancels * (1.0 + relative)))
        });
        limits.min_by(f64::total_cmp)
    }

    /// An error when finer elements change the integral `own` on `contour`.
    fn changes_on_finer_elements(
        &self,
        contour: Contour,
        own: &TimeIntegral,
    ) -> Result<(), SiError> {
        let finer = self
            .along(contour, 1, false)
            .map_err(|failure| match failure {
                Failure::Endless => SiError::runtime(
                    "the correlation function does not decay in the real time on finer elements",
                ),
                Failure::Other(error) => error,
            })?;
        let same = finer.iter().filter(|finer| finer.skip == own.skip);
        let changes = same.map(|finer| (own.log - finer.log).abs());
        let change = changes.fold(f64::INFINITY, f64::min);
        if change < SAME {
            return Ok(());
        }
        Err(SiError::runtime(format!(
            "ln k from the integral over real time changes by {change:.1e} on finer elements"
        )))
    }

    /// A curve from each minimum of `ln C` on the real axis below time zero, and straight lines
    /// before the first of them and before the first concave part.
    fn contours(&self) -> Result<Vec<Contour>, SiError> {
        let logs = self.axis()?;
        let step = SEARCH_STEP * self.beta;
        let bend = |w: &[(f64, f64)]| (w[0].1 - 2.0 * w[1].1 + w[2].1) / (step * step);
        let lowest = |w: &[(f64, f64)]| w[1].1 < w[0].1 && w[1].1 <= w[2].1;
        let first = logs.windows(3).find(|w| lowest(w) || bend(w) < 0.0);
        let first = first.map(|w| w[1]).or(logs.last().copied());
        let first = first.map_or(0.0, |(time, _)| time);
        let straight = STARTS.map(|share| Contour::Straight(share * first));
        let falling = logs
            .windows(3)
            .filter(|w| lowest(w))
            .map(|w| Contour::Falling {
                near: w[1].0,
                width: bend(w).abs().sqrt().recip().min(0.1 * self.beta),
            });
        Ok(straight.into_iter().chain(falling).collect())
    }

    /// Times on the real axis with `ln C`, from zero to where the path ends.
    fn axis(&self) -> Result<Vec<(f64, f64)>, SiError> {
        let mut farthest = -0.25 * self.beta;
        'elements: loop {
            let counts = self.counts(c64::new(farthest, 0.0))?;
            let mut path = self.rest(counts, true)?;
            let mut before = None;
            let mut logs = vec![(path.z.re, self.log(&path).re)];
            loop {
                let z = path.z.re - SEARCH_STEP * self.beta;
                if z < -AXIS_END * self.beta {
                    return Ok(logs);
                }
                if z < farthest {
                    farthest *= 2.0;
                    continue 'elements;
                }
                let next = self.follow(before.as_ref(), &path, c64::new(z, 0.0), AXIS_HALVINGS);
                let Some(next) = next.ok().filter(|next| self.is_lowest(next)) else {
                    return Ok(logs);
                };
                logs.push((z, self.log(&next).re));
                before = Some(std::mem::replace(&mut path, next));
            }
        }
    }

    /// Whether the hop is a minimum of the action, and a maximum with the turning points held, as
    /// at the instanton of an inverted crossing.
    fn is_lowest(&self, path: &Path) -> bool {
        let halves = self.halves(path.z);
        let sides = [0, 1].map(|side| self.side(side, &path.x[side], halves[side]));
        let positive = |sum: Matrix, sign: f64| {
            let real = Mat::from_fn(self.d(), self.d(), |i, j| sign * sum[(i, j)].re);
            real.llt(faer::Side::Lower).is_ok()
        };
        positive(&sides[0].free + &sides[1].free, 1.0)
            && positive(&sides[0].held + &sides[1].held, -1.0)
    }

    /// Time in which `ln C` falls by a half next to `path`.
    fn width(&self, path: &Path, small: f64) -> Result<f64, SiError> {
        let next = self.follow(None, path, c64::new(path.z.re, small), HALVINGS)?;
        let fall = 2.0 * (self.log(path).re - self.log(&next).re) / (small * small);
        Ok(fall.abs().sqrt().recip())
    }

    /// The integral on `contour`, on elements that are enough for all of its times and `refined`
    /// more on each side. A curve has a second one with every second point. The next order is zero
    /// unless it is `wanted`.
    fn along(
        &self,
        contour: Contour,
        refined: usize,
        wanted: bool,
    ) -> Result<Vec<TimeIntegral>, Failure> {
        // The product has the time `z / 2`, and its elements grow with it.
        let (start, mut last) = match contour {
            Contour::Straight(start) => (start, self.beta),
            Contour::Falling { near, .. } => (near, 0.5 * self.beta),
        };
        loop {
            let counts = self.counts(c64::new(start, last))?;
            let rest = self.rest(counts.map(|count| count + refined), true)?;
            let (points, skips): (_, &[usize]) = match contour {
                Contour::Straight(start) => (self.straight(&rest, start, last)?, &[1]),
                Contour::Falling { near, width } => {
                    (self.falling(&rest, near, width, last)?, &[1, 2])
                }
            };
            let Some(points) = points else {
                last *= 2.0;
                continue;
            };
            let orders = match wanted {
                true => self.orders(&rest, &points)?,
                false => Vec::new(),
            };
            let sums = skips.iter();
            let sums = sums.map(|skip| self.sum(&points, *skip, &orders, contour));
            return Ok(sums.collect::<Result<_, _>>()?);
        }
    }

    /// The path at the real time `end`, followed from `rest`.
    fn walk(&self, rest: &Path, end: f64) -> Result<Path, SiError> {
        let steps = (end.abs() / (AXIS_STEP * self.beta)).ceil() as usize;
        let (mut before, mut path) = (None, rest.clone());
        for k in 1..=steps {
            let z = rest.z.re + (end - rest.z.re) * k as f64 / steps as f64;
            let next = self.follow(before.as_ref(), &path, c64::new(z, 0.0), HALVINGS)?;
            before = Some(std::mem::replace(&mut path, next));
        }
        Ok(path)
    }

    /// Points of a straight line that are enough for the integral, or `None` for times after
    /// `last`.
    fn straight(&self, rest: &Path, start: f64, last: f64) -> Result<Option<Points>, Failure> {
        let first = self.walk(rest, start)?;
        let origin = self.log(&first).re;
        let width = self.width(&first, 0.01 * self.beta)?;
        let width = width.min(0.1 * self.beta);
        let mut step = TIME_STEP * width;
        let mut smooth = 2;
        loop {
            let paths = self.sample(&first, [step, last, LONGEST * width], origin)?;
            let Some(paths) = paths else {
                return Ok(None);
            };
            let sum = |skip: usize| {
                let values = paths.iter().step_by(skip);
                let sum: f64 = values.map(|path| (self.log(path) - origin).exp().re).sum();
                skip as f64 * (sum - 0.5)
            };
            if !((sum(2) / sum(1) - 1.0).abs() < SUMMED) {
                step *= 0.5;
                smooth *= 2;
                continue;
            }
            let part = |path: Path| Part {
                size: (self.log(&path) - origin).exp() * step,
                path,
            };
            return Ok(Some(Points {
                origin,
                parts: paths.into_iter().map(part).collect(),
                smooth,
            }));
        }
    }

    /// Paths at the times `k step` until `C` has decayed, or `None` for times after `last`. No time
    /// is after `longest`.
    fn sample(
        &self,
        first: &Path,
        [step, last, longest]: [f64; 3],
        origin: f64,
    ) -> Result<Option<Vec<Path>>, Failure> {
        let mut paths = vec![first.clone()];
        let mut sum = 0.5;
        // As many small values as the energy gap needs for one width.
        let mut small = 0;
        while small < 8 {
            let k = paths.len();
            let t = k as f64 * step;
            if t > longest || k > MOST_TIMES {
                return Err(Failure::Endless);
            }
            if t > last {
                return Ok(None);
            }
            let before = k.checked_sub(2).map(|k| &paths[k]);
            let z = c64::new(first.z.re, t);
            let next = self.follow(before, &paths[k - 1], z, HALVINGS)?;
            let value = (self.log(&next) - origin).exp();
            if !(value.norm() < BOUND) {
                return Err(Failure::Other(SiError::runtime(
                    "the correlation function grows with the real time",
                )));
            }
            sum += value.re;
            small = if value.norm() < DECAYED * sum.abs() {
                small + 1
            } else {
                0
            };
            paths.push(next);
        }
        Ok(Some(paths))
    }

    /// `ln C` with the phase that is next to that of `near`.
    fn log_next_to(&self, path: &Path, near: c64) -> c64 {
        let mut log = self.log(path);
        log.im -= 2.0 * PI * ((log.im - near.im) / (2.0 * PI)).round();
        log
    }

    /// `ln C` and its slope and curvature, from the times `delta` before and after.
    fn slopes(&self, path: &Path, near: c64, delta: f64) -> Result<[c64; 3], SiError> {
        let own = self.log_next_to(path, near);
        let at = |z: c64| -> Result<c64, SiError> {
            Ok(self.log_next_to(&self.follow(None, path, z, HALVINGS)?, own))
        };
        let (up, down) = (at(path.z + delta)?, at(path.z - delta)?);
        let bend = (up + down - own * 2.0) / (delta * delta);
        Ok([own, (up - down) / (2.0 * delta), bend])
    }

    /// Points of the curve `ln C = ln C_0 - u^2` from the minimum next to `near` at equal steps
    /// of `u`, or `None` for times after `last`.
    fn falling(
        &self,
        rest: &Path,
        near: f64,
        width: f64,
        last: f64,
    ) -> Result<Option<Points>, SiError> {
        let mut path = self.walk(rest, near)?;
        let delta = 0.02 * width;
        let (origin, bend) = loop {
            let [own, slope, bend] = self.slopes(&path, zero(), delta)?;
            let step = -slope.re / bend.re;
            if !(bend.re > 0.0 && (path.z.re + step - near).abs() < width) {
                return Err(SiError::runtime(
                    "the correlation function has no minimum next to one of its lowest values",
                ));
            }
            if step.abs() < 1e-6 * width {
                break (own.re, bend.re);
            }
            path = self.follow(None, &path, path.z + step, HALVINGS)?;
        };
        // `dz / du` at the last point.
        let mut speed = c64::new(0.0, (2.0 / bend).sqrt());
        let mut own = c64::new(origin, 0.0);
        let part = |path: &Path, speed: c64, u: f64| Part {
            size: speed * c64::new(0.0, -FALL_STEP * rgsafemath_core::exp_certified(-u * u)),
            path: path.clone(),
        };
        let mut parts = vec![part(&path, speed, 0.0)];
        let (mut u, mut step) = (0.0, FALL_STEP);
        while parts.len() <= FALL_STEPS {
            let end = parts.len() as f64 * FALL_STEP;
            let next = (u + step).min(end);
            let goal = c64::new(origin - next * next, 0.0);
            match self.fall(&path, own, path.z + speed * (next - u), goal, width) {
                Ok((found, log, slope)) => {
                    (path, own, u) = (found, log, next);
                    speed = -2.0 * u / slope;
                }
                Err(error) if step < FALL_STEP / 32.0 => return Err(error),
                Err(_) => {
                    step *= 0.5;
                    continue;
                }
            }
            if path.z.im > last {
                return Ok(None);
            }
            if u == end {
                parts.push(part(&path, speed, u));
                step = FALL_STEP.min(2.0 * step);
            }
        }
        Ok(Some(Points {
            origin,
            parts,
            smooth: 1,
        }))
    }

    /// The path where `ln C` is `goal`, from the time `guess`, with `ln C` and its slope.
    fn fall(
        &self,
        from: &Path,
        own: c64,
        guess: c64,
        goal: c64,
        width: f64,
    ) -> Result<(Path, c64, c64), SiError> {
        let lost = || SiError::runtime("the curve on which the correlation function falls is lost");
        let mut path = self.follow(None, from, guess, AXIS_HALVINGS)?;
        let mut near = own;
        for _ in 0..8 {
            let [log, slope, _] = self.slopes(&path, near, 0.004 * width)?;
            if (log - goal).norm() < 1e-7 {
                return Ok((path, log, slope));
            }
            let step = (goal - log) / slope;
            if !(step.norm() < 0.5 * width) {
                return Err(lost());
            }
            path = self.follow(None, &path, path.z + step, AXIS_HALVINGS)?;
            near = log;
        }
        Err(lost())
    }

    /// The next order at every `smooth`th point less that of the partition function. It is zero
    /// where the point hardly counts.
    fn orders(&self, rest: &Path, points: &Points) -> Result<Vec<c64>, SiError> {
        let reactant = self.next_order(rest, false)?.re;
        let own: Vec<_> = points.taken(points.smooth).collect();
        let largest = own.iter().fold(0.0_f64, |a, (size, _)| a.max(size.norm()));
        own.par_iter()
            .map(|(size, path)| match size.norm() > COUNTED * largest {
                true => Ok(self.next_order(path, true)? - reactant),
                false => Ok(zero()),
            })
            .collect()
    }

    /// The integral from every `skip`th of its points, with the next `orders`.
    fn sum(
        &self,
        points: &Points,
        skip: usize,
        orders: &[c64],
        contour: Contour,
    ) -> Result<TimeIntegral, SiError> {
        let taken = |skip: usize| points.taken(skip);
        let integral: f64 = taken(skip).map(|(size, _)| size.re).sum();
        if !(integral > 0.0) {
            return Err(SiError::runtime(
                "the integral over the real time is not positive",
            ));
        }
        let (mut next_order, mut size) = (0.0, 0.0);
        if !orders.is_empty() {
            let skip = skip * points.smooth;
            for ((part, _), own) in taken(skip).zip(orders.iter().step_by(skip / points.smooth)) {
                next_order += (part * *own).re / integral;
                size += (part * *own).norm() / integral;
            }
            if !(next_order.is_finite() && size.is_finite()) {
                return Err(SiError::runtime(
                    "the next order of the integral over real time is not finite",
                ));
            }
        }
        let hop = (0..self.d())
            .map(|i| {
                let sum: f64 = taken(skip)
                    .map(|(size, path)| (size * self.hop(path)[i]).re)
                    .sum();
                sum / integral
            })
            .collect();
        Ok(TimeIntegral {
            log: points.origin + rgsafemath_core::ln_certified(integral),
            start: points.parts[0].path.z.re,
            hop,
            next_order,
            size,
            cancels: taken(skip).map(|(size, _)| size.norm()).sum::<f64>() / integral,
            difference: 0.0,
            share: None,
            large: None,
            skip,
            followed: Followed {
                contours: vec![(1.0, contour, skip)],
                rest: 0.0,
                shares_vary: false,
            },
            nodes: self.nodes(taken(skip), integral),
        })
    }

    /// The integral on contours that were taken on surfaces next to these. `None` where these
    /// surfaces do not have one of the contours.
    ///
    /// With shares that vary it has all of the mean. Without, it has the leading order with the same
    /// shares, and only `log`, `nodes` and `followed` are those of the mean.
    pub fn again(&self, followed: &Followed) -> Option<TimeIntegral> {
        if followed.shares_vary {
            let on = |straight: bool| {
                let mut contours = followed.contours.iter();
                let (_, contour, skip) =
                    contours.find(|(_, contour, _)| contour.is_straight() == straight)?;
                let integrals = self.along(*contour, 0, true).ok()?;
                integrals.into_iter().find(|own| own.skip == *skip)
            };
            let (line, curve) = (on(true)?, on(false)?);
            let mut mean = TimeIntegral::mean(&line, &curve, share_of_curve(&line, &curve));
            mean.followed = followed.clone();
            return Some(mean);
        }
        let mut parts = Vec::new();
        for (share, contour, skip) in &followed.contours {
            let integrals = self.along(*contour, 0, false).ok()?;
            let own = integrals.into_iter().find(|own| own.skip == *skip)?;
            parts.push((*share, own));
        }
        let (log, nodes) = TimeIntegral::joined(parts.iter().map(|(share, own)| (*share, own)));
        let (_, first) = parts.into_iter().next()?;
        Some(TimeIntegral {
            log: log + followed.rest,
            nodes,
            followed: followed.clone(),
            ..first
        })
    }

    fn nodes<'b>(&self, taken: impl Iterator<Item = (c64, &'b Path)>, integral: f64) -> Vec<Node> {
        let mut nodes = Vec::new();
        for (size, path) in taken.filter(|(size, _)| size.norm() > COUNTED * integral) {
            for (state, half) in self.halves(path.z).into_iter().enumerate() {
                let elements = path.x[state].len() / self.d() / DEGREE;
                let h = half / elements as f64;
                for element in path.x[state]
                    .windows((DEGREE + 1) * self.d())
                    .step_by(DEGREE * self.d())
                {
                    let points = element.chunks_exact(self.d()).zip(&self.element.weights);
                    nodes.extend(points.map(|(x, weight)| Node {
                        state,
                        weight: size * h * (-weight / integral),
                        x: x.to_vec(),
                    }));
                }
            }
        }
        nodes
    }

    /// The two-loop term of `ln Z` of the reactant around the minimum, which its harmonic value
    /// lacks.
    pub fn ln_anharmonic_partition(&self) -> Result<f64, SiError> {
        let counts = self.counts(c64::new(0.0, 0.0))?;
        Ok(self.next_order(&self.rest(counts, false)?, false)?.re)
    }

    /// The two-loop term of `ln C`, or that of the partition function without the coupling.
    fn next_order(&self, path: &Path, coupled: bool) -> Result<c64, SiError> {
        let (d, p) = (self.d(), DEGREE);
        let halves = self.halves(path.z);
        let counts = [0, 1].map(|side| (path.x[side].len() / d - 1) / p);
        let inside = counts[0] * p;
        let nodes = inside + counts[1] * p + 1;
        if nodes * d > MOST_UNKNOWNS {
            return Err(SiError::runtime(format!(
                "the next order of the integral over real time has {} unknowns, and at most \
                 {MOST_UNKNOWNS} are accepted",
                nodes * d
            )));
        }
        // The nodes in a row from the turning point on the reactant to the other one.
        let place = |side: usize, node: usize| match side {
            0 => inside - node,
            _ => inside + node,
        };
        let mut matrix = Matrix::zeros(nodes * d, nodes * d);
        // Vertices `(node, weight, side, coordinates)`. The hop has one on each side.
        let mut vertices = Vec::new();
        for side in [0, 1] {
            let h = halves[side] / counts[side] as f64;
            for element in 0..counts[side] {
                let x = &path.x[side][element * p * d..((element + 1) * p + 1) * d];
                let (own, _, _) = self.assemble(side, x, h);
                let at = |k: usize| place(side, element * p + k / d) * d + k % d;
                for i in 0..(p + 1) * d {
                    for j in 0..(p + 1) * d {
                        matrix[(at(i), at(j))] += own[(i, j)];
                    }
                }
                for k in 0..=p {
                    let weight = h * (0.5 * self.element.weights[k]);
                    match vertices.last_mut() {
                        Some((_, last, _, _)) if element > 0 && k == 0 => *last += weight,
                        _ => {
                            let node = place(side, element * p + k);
                            vertices.push((node, weight, side, &x[k * d..(k + 1) * d]));
                        }
                    }
                }
            }
        }
        let even = inverse_of_blocks(&matrix, p * d);
        // The same with both turning points held.
        let end = |k: usize| if k < d { k } else { k + (nodes - 2) * d };
        let ends = Matrix::from_fn(2 * d, 2 * d, |i, j| even[(end(i), end(j))]);
        let to_ends = Matrix::from_fn(2 * d, nodes * d, |i, j| even[(end(i), j)]);
        let odd = &even - to_ends.transpose() * solve(&ends, &to_ends).0;
        // Both paths of the loop, on the same half and on the other one.
        let green = |i: usize, j: usize| {
            let (even, odd) = (even[(i, j)], odd[(i, j)]);
            [(even + odd) * 0.5, (even - odd) * 0.5]
        };
        let mut total = zero();
        let mut thirds = Vec::with_capacity(vertices.len());
        // `<V3 x x> / 2` on each half, and `-d ln D / dx` of each hop.
        let mut pulls = Vec::with_capacity(vertices.len() + 1);
        for (node, weight, side, x) in &vertices {
            let state = self.states[*side];
            let own: Vec<c64> = (0..d * d)
                .map(|k| green(node * d + k / d, node * d + k % d)[0])
                .collect();
            let [third, fourth]: [Vec<c64>; 2] = (state.derivatives(x, 3..5).try_into())
                .expect("there is one tensor for each order");
            let with_own = |tensor: &[c64]| {
                let pairs = tensor.iter().zip(&own);
                pairs.fold(zero(), |sum, (a, b)| sum + *a * *b)
            };
            let tadpole: Vec<c64> = third.chunks_exact(d * d).map(with_own).collect();
            let fourth: Vec<c64> = fourth.chunks_exact(d * d).map(with_own).collect();
            total -= *weight * with_own(&fourth) * (2.0 / 8.0);
            thirds.push(third);
            let pull: Vec<c64> = tadpole.iter().map(|part| *weight * *part * 0.5).collect();
            pulls.push((*node, pull));
        }
        if coupled {
            let hop = self.hop(path);
            let own = self.coupling.derivatives(hop, 0..3);
            let value = own[0][0];
            let slope: Vec<c64> = own[1].iter().map(|part| *part / value).collect();
            for a in 0..d {
                for b in 0..d {
                    let bend = own[2][a * d + b] / value - slope[a] * slope[b];
                    total += bend * green(inside * d + a, inside * d + b)[0];
                }
            }
            pulls.push((inside, slope.iter().map(|part| -part).collect()));
        }
        for (node, pull) in &pulls {
            for (other, other_pull) in &pulls {
                for a in 0..d {
                    for b in 0..d {
                        let [same, across] = green(node * d + a, other * d + b);
                        total += pull[a] * (same + across) * other_pull[b];
                    }
                }
            }
        }
        let size = |value: &[c64; 2]| value[0].norm_sqr().max(value[1].norm_sqr());
        let near = |i: usize, j: usize| -> Vec<[c64; 2]> {
            let entry = |k: usize| green(i * d + k / d, j * d + k % d);
            (0..d * d).map(entry).collect()
        };
        let largest = vertices
            .iter()
            .flat_map(|(node, ..)| near(*node, *node))
            .fold(0.0_f64, |largest, value| largest.max(size(&value)));
        let mut turned = [vec![zero(); d * d * d], vec![zero(); d * d * d]];
        for (i, (node, weight, _, _)) in vertices.iter().enumerate() {
            for (j, (other, other_weight, _, _)) in vertices[..=i].iter().enumerate() {
                let between = near(*node, *other);
                if between
                    .iter()
                    .all(|value| size(value) < FAR * FAR * largest)
                {
                    continue;
                }
                let mut sum = zero();
                for half in [0, 1] {
                    // One index of the third derivatives after the other.
                    turned[0].copy_from_slice(&thirds[j]);
                    for _ in 0..3 {
                        let [from, to] = &mut turned;
                        for rest in 0..d * d {
                            for a in 0..d {
                                to[rest * d + a] = (0..d).fold(zero(), |sum, b| {
                                    sum + between[a * d + b][half] * from[b * d * d + rest]
                                });
                            }
                        }
                        turned.swap(0, 1);
                    }
                    let product = thirds[i].iter().zip(&turned[0]);
                    sum += product.fold(zero(), |sum, (a, b)| sum + *a * *b);
                }
                let twice = if i == j { 1.0 } else { 2.0 };
                total += *weight * *other_weight * sum * (twice * 2.0 / 12.0);
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_inverse_of_blocks_is_the_general_one() {
        let mut signs = crate::golden_workflow::noise::Signs::new(6);
        for (size, count) in [(3, 1), (3, 2), (4, 6), (30, 5)] {
            // The last block has one more unknown, as that with the turning point.
            let n = size * count + 1;
            let mut a = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let block = |k: usize| (k / size).min(count - 1);
                    if block(i) - block(j) < 2 {
                        a[(i, j)] = c64::new(signs.normal(), signs.normal());
                        a[(j, i)] = a[(i, j)];
                    }
                }
                a[(i, i)] += c64::new(2.0, 1.0) * (size as f64).sqrt();
            }
            let (general, _) = solve(&a, &Matrix::identity(n, n));
            let apart = (&inverse_of_blocks(&a, size) - &general).norm_max();
            assert!(
                apart < 1e-10 * general.norm_max(),
                "{size} {count}: {apart}"
            );
        }
    }
}
