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
//! The integral of the leading order has the same value on every line, until the line crosses a pair
//! of complex times where the path is not unique. Such a pair can be close to the real axis on either
//! side of a minimum of `ln C`. So `ln C` is followed on the real axis from time zero, where the path
//! rests at the minimum of the reactant, to negative times. A line starts at zero and at each
//! minimum on the way.
//!
//! The next order of `C` in `hbar` has two loops,
//! ```text
//! C = D^2 F exp(-S) (1 + q),   q = -<V4>/8 + <V3 V3>/8 + <V3 V3>/12 + ...,
//! ```
//! with the third and fourth derivatives of the surfaces, the first and second ones of `ln D` at
//! the hops, and the Green's functions of the path. That of the partition function is taken off.
//! `int |C q| dt` over the integral is large on a line where the leading order fails or cancels,
//! and the line where it is smallest is taken. It gives the error of the rate too.
//!
//! The path is complex, so the surfaces have to be known at complex coordinates, as polynomials
//! are.
//!
//! The path is symmetric about its turning points, so half of each time is enough. The action
//! is a sum over Gauss--Lobatto elements on a line of complex time. Eliminating them one by one
//! from a turning point to the hop gives the boundary operators `L_N` and `L_D` of each side,
//! with the turning point free and held, and
//! ```text
//! F^2 = 4^-d det(L_D0 - L_N0) det(L_D1 - L_N1) / (det(L_N0 + L_N1) det(L_D0 + L_D1)).
//! ```

use std::f64::consts::PI;

use faer::linalg::solvers::Solve;
use faer::{c64, Mat};
use rayon::prelude::*;
use rgsafemath_core::exp_certified;
use serde::Serialize;

use crate::diabatic_states::Polynomial;
use super::refused;
use crate::error::SiError;
use crate::quad::gauss_lobatto_rule;
use crate::workflow::Refusal;

/// Degree of an element.
const DEGREE: usize = 10;
/// Largest `omega |h|` of an element.
const PHASE: f64 = 2.5;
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
/// Longest time of a line, in inverse widths of the energy gap, and most steps to it.
const LONGEST: f64 = 100.0;
const MOST_TIMES: usize = 1500;
/// Size of `C` over its value at the start where the integral ends, relative to the integral.
const DECAYED: f64 = 1e-6;
/// Change of the integral with half the time step.
const SUMMED: f64 = 1e-4;
/// Change of `ln (k Z)` on finer elements that is accepted.
const SAME: f64 = 0.01;
/// Largest step on the real axis and the last time there, in units of `beta`.
const AXIS_STEP: f64 = 0.02;
const AXIS_END: f64 = 2.0;
/// How fast a line from a minimum comes back to real time, in units of its start.
const LEAN: f64 = 0.7;
/// Largest `int |C q| dt` over the integral of a line that is taken. A line from a minimum with
/// less than the first one goes before all others.
const GOOD: f64 = 0.5;
const USABLE: f64 = 2.0;
/// Next order below which it stays out of the rate.
const LOWEST_ORDER: f64 = -0.5;
/// Largest number of coordinates of all nodes with a next order.
const MOST_UNKNOWNS: usize = 1200;

type Matrix = Mat<c64>;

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
    /// Next order over the leading one. It is part of the rate, except below -0.5.
    pub next_order: Option<f64>,
    /// Integral of the size of the next order over that of the leading one. It is larger than
    /// `next_order` where parts of the integral cancel.
    pub next_order_size: Option<f64>,
    /// Estimated distance of `ln k` to the exact golden-rule rate, `1.5 next_order_size + 0.01`.
    pub ln_error: Option<f64>,
    /// Share of `beta hbar` on the product where the line starts.
    pub start_time_fraction: Option<f64>,
    /// Mean geometry of the hop.
    pub hop_bohr: Option<Vec<f64>>,
    pub refusal: Option<Refusal>,
}

impl TimeIntegralRecord {
    /// `log_unit` is `ln Z` and that of the unit of time.
    pub(super) fn new(
        found: &Result<TimeIntegral, SiError>,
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
            ln_error: own.map(TimeIntegral::error),
            start_time_fraction: own.map(|own| own.start / beta),
            hop_bohr: own.map(|own| own.hop.clone()),
            refusal: found.as_ref().err().map(refused),
        }
    }
}

/// The integral on one line, and what is known about its error.
#[derive(Clone, Debug)]
pub(super) struct TimeIntegral {
    /// `ln (k Z)` at the leading order.
    pub log: f64,
    /// Time on the product at the start of the line, at most zero.
    pub start: f64,
    /// Mean geometry of the hop.
    pub hop: Vec<f64>,
    /// Next order in `hbar` relative to the leading one.
    pub next_order: f64,
    /// `int |C q| dt` over the integral.
    pub size: f64,
}

impl TimeIntegral {
    /// `ln (k Z)` with the next order.
    pub fn log_rate_times_z(&self) -> f64 {
        if self.next_order > LOWEST_ORDER {
            self.log + self.next_order.ln_1p()
        } else {
            self.log
        }
    }

    /// Error of `ln k`, with the distance to the exact rate.
    pub fn error(&self) -> f64 {
        1.5 * self.size + 0.01
    }
}

/// A line of complex time `start exp(-(lean t / start)^2) + i t`.
#[derive(Clone, Copy)]
struct Line {
    start: f64,
    lean: f64,
}

impl Line {
    fn straight(start: f64) -> Self {
        Self { start, lean: 0.0 }
    }

    /// The time after `t`, and `dz / i dt`.
    fn at(&self, t: f64) -> (c64, c64) {
        if self.lean == 0.0 {
            return (c64::new(self.start, t), c64::new(1.0, 0.0));
        }
        let scaled = self.lean * t / self.start;
        let real = self.start * (-scaled * scaled).exp();
        let slope = 2.0 * scaled * self.lean / self.start * real;
        (c64::new(real, t), c64::new(1.0, slope))
    }
}

pub(super) struct RealTime<'a> {
    states: [&'a Polynomial; 2],
    coupling: &'a Polynomial,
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
        states: &'a [Polynomial; 2],
        coupling: &'a Polynomial,
        masses: &'a [f64],
        minimum: &'a [f64],
        beta: f64,
        fastest: f64,
    ) -> Result<Self, SiError> {
        Ok(Self {
            states: states.each_ref(),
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
            let state = self.states[side];
            action += weight * state.complex(point, &[]);
            for a in 0..d {
                gradient[i * d + a] += weight * state.complex(point, &[a]);
                for b in 0..=a {
                    let value = weight * state.complex(point, &[a, b]);
                    matrix[(i * d + a, i * d + b)] += value;
                    if a != b {
                        matrix[(i * d + b, i * d + a)] += value;
                    }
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
                    - 2.0 * d as f64 * 2.0_f64.ln();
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
        let coupling = self.coupling.complex(self.hop(path), &[]);
        path.log_factor * 0.5 - path.action + (coupling * coupling).ln()
    }

    /// The integral on the line where the next order is smallest. Finer elements have to give the
    /// same. `None` when the correlation function does not decay on any line, as for a product
    /// that is bound.
    pub fn integral(&self) -> Result<Option<TimeIntegral>, SiError> {
        let (minima, end) = self.minima()?;
        let mut lines = vec![Line::straight(0.0)];
        lines.extend(minima.iter().map(|start| Line {
            start: *start,
            lean: LEAN,
        }));
        if minima.is_empty() {
            lines.extend([0.25, 0.5, 0.75, 1.0].map(|share| Line::straight(share * end)));
        }
        let mut smallest = f64::INFINITY;
        let mut failure = None;
        let mut endless = false;
        let mut best: Option<(bool, TimeIntegral, Line)> = None;
        let found: Vec<_> = lines
            .par_iter()
            .map(|line| self.on_line(*line, 0, true))
            .collect();
        for (line, found) in lines.into_iter().zip(found) {
            let found = match found {
                Ok(found) => found,
                Err(Failure::Endless) => {
                    endless = true;
                    continue;
                }
                Err(Failure::Other(error)) => {
                    failure.get_or_insert(error);
                    continue;
                }
            };
            smallest = smallest.min(found.size);
            let first = line.lean > 0.0 && found.size < GOOD;
            let better = best.as_ref().is_none_or(|(other_first, other, _)| {
                (first, other.size) > (*other_first, found.size)
            });
            if found.size < USABLE && better {
                best = Some((first, found, line));
            }
        }
        let Some((_, best, line)) = best else {
            if endless && smallest.is_infinite() {
                return Ok(None);
            }
            return Err(match failure {
                Some(error) if smallest.is_infinite() => error,
                _ => SiError::runtime(format!(
                    "the integral over real time has no line where the next order in hbar is small \
                     enough: its size is {smallest:.1e} of the integral, and at most {USABLE} is \
                     accepted"
                )),
            });
        };
        let finer = self
            .on_line(line, 1, false)
            .map_err(|failure| match failure {
                Failure::Endless => SiError::runtime(
                    "the correlation function does not decay in the real time on finer elements",
                ),
                Failure::Other(error) => error,
            })?;
        let change = (best.log - finer.log).abs();
        if change < SAME {
            return Ok(Some(best));
        }
        Err(SiError::runtime(format!(
            "ln k from the integral over real time changes by {change:.1e} on finer elements"
        )))
    }

    /// Minima of `ln C` on the real axis below time zero, and the time where the path ends.
    fn minima(&self) -> Result<(Vec<f64>, f64), SiError> {
        let mut farthest = -0.25 * self.beta;
        loop {
            if let Some((logs, end)) = self.descend(farthest)? {
                let lowest = |w: &&[(f64, f64)]| w[1].1 < w[0].1 && w[1].1 <= w[2].1;
                let minima = logs.windows(3).filter(lowest).map(|w| w[1].0);
                return Ok((minima.collect(), end));
            }
            farthest *= 2.0;
        }
    }

    /// Times on the real axis with `ln C`, and the last of them. `None` when `farthest` comes before
    /// the end.
    #[allow(clippy::type_complexity)]
    fn descend(&self, farthest: f64) -> Result<Option<(Vec<(f64, f64)>, f64)>, SiError> {
        let counts = self.counts(c64::new(farthest, 0.0))?;
        let rest = self.rest(counts, true)?;
        let small = 0.01 * self.beta;
        let width = self.width(&rest, small)?;
        let step = (0.5 * width).min(AXIS_STEP * self.beta);
        let mut path = rest;
        let mut before = None;
        let mut logs = vec![(path.z.re, self.log(&path).re)];
        loop {
            let z = path.z.re - step;
            if z < -AXIS_END * self.beta {
                break;
            }
            if z < farthest {
                return Ok(None);
            }
            let next = self.follow(before.as_ref(), &path, c64::new(z, 0.0), AXIS_HALVINGS);
            let Some(next) = next.ok().filter(|next| self.is_lowest(next)) else {
                break;
            };
            logs.push((z, self.log(&next).re));
            before = Some(std::mem::replace(&mut path, next));
        }
        Ok(Some((logs, path.z.re)))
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

    /// The integral on `line`, on elements that are enough for all of its times and `refined`
    /// more on each side. The next order is zero unless it is `wanted`.
    fn on_line(&self, line: Line, refined: usize, wanted: bool) -> Result<TimeIntegral, Failure> {
        // The product has the time `z / 2`, and its elements grow with it.
        let mut farthest = c64::new(line.start, self.beta);
        loop {
            let counts = self.counts(farthest)?.map(|count| count + refined);
            match self.up_to(line, counts, farthest.im, wanted)? {
                Some(found) => return Ok(found),
                None => farthest.im *= 2.0,
            }
        }
    }

    /// `None` when the integral needs times after `last`.
    fn up_to(
        &self,
        line: Line,
        counts: [usize; 2],
        last: f64,
        wanted: bool,
    ) -> Result<Option<TimeIntegral>, Failure> {
        let rest = self.rest(counts, line.start < 0.0)?;
        let first = if line.start != 0.0 {
            self.walk(&rest, line.start)?
        } else {
            rest.clone()
        };
        let line = Line {
            start: first.z.re,
            ..line
        };
        let origin = self.log(&first).re;
        let width = self.width(&first, 0.01 * self.beta)?;
        let width = width.min(0.1 * self.beta);
        let mut step = TIME_STEP * width;
        let mut before = None;
        loop {
            let Some(paths) = self.sample(&first, line, [step, last, LONGEST * width], origin)?
            else {
                return Ok(None);
            };
            let value = |path: &Path| (self.log(path) - origin).exp() * line.at(path.z.im).1;
            let sum = |of: &dyn Fn(&Path) -> c64| {
                let parts = paths.iter().map(of);
                2.0 * step * (parts.map(|part| part.re).sum::<f64>() - 0.5 * of(&paths[0]).re)
            };
            let integral = sum(&value);
            if before.is_none_or(|before: f64| !((integral / before - 1.0).abs() < SUMMED)) {
                before = Some(integral);
                step *= 0.5;
                continue;
            }
            if !(integral > 0.0) {
                return Err(Failure::Other(SiError::runtime(
                    "the integral over the real time is not positive",
                )));
            }
            let hop = (0..self.d())
                .map(|i| sum(&|path| value(path) * self.hop(path)[i]) / integral)
                .collect();
            let (next_order, size) = if wanted {
                self.next_order_of(&rest, &paths, step, &value, integral)?
            } else {
                (0.0, 0.0)
            };
            return Ok(Some(TimeIntegral {
                log: origin + integral.ln(),
                start: line.start,
                hop,
                next_order,
                size,
            }));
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

    /// Paths at the times `k step` until `C` has decayed, or `None` for times after `last`. No time
    /// is after `longest`.
    fn sample(
        &self,
        first: &Path,
        line: Line,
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
            let next = self.follow(before, &paths[k - 1], line.at(t).0, HALVINGS)?;
            let value = (self.log(&next) - origin).exp();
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

    /// Next order of the integral less that of the partition function, over the integral.
    fn next_order_of(
        &self,
        rest: &Path,
        paths: &[Path],
        step: f64,
        value: &dyn Fn(&Path) -> c64,
        integral: f64,
    ) -> Result<(f64, f64), SiError> {
        let reactant = self.next_order(rest, false)?.re;
        // The next order is smooth, so every fourth time is enough for its size.
        let skip = 4;
        let times: Vec<(f64, c64, &Path)> = paths
            .iter()
            .enumerate()
            .step_by(skip)
            .map(|(k, path)| (if k == 0 { 0.5 } else { 1.0 }, value(path), path))
            .filter(|(_, size, _)| size.norm() * step > 1e-4 * integral)
            .collect();
        let parts: Result<Vec<c64>, SiError> = times
            .par_iter()
            .map(|(weight, size, path)| {
                Ok(*size * (self.next_order(path, true)? - reactant) * *weight)
            })
            .collect();
        let parts = parts?;
        let sum: f64 = parts.iter().map(|part| part.re).sum();
        let size_sum: f64 = parts.iter().map(|part| part.norm()).sum();
        let over = 2.0 * step * skip as f64 / integral;
        let (order, size) = (over * sum, over * size_sum);
        if !(order.is_finite() && size.is_finite()) {
            return Err(SiError::runtime(
                "the next order of the integral over real time is not finite",
            ));
        }
        Ok((order, size))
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
                    vertices.push((
                        place(side, element * p + k),
                        weight,
                        side,
                        &x[k * d..(k + 1) * d],
                    ));
                }
            }
        }
        let inverse = |a: &Matrix| solve(a, &Matrix::identity(a.nrows(), a.nrows())).0;
        let even = inverse(&matrix);
        let count = (nodes - 2) * d;
        let odd = inverse(&Matrix::from_fn(count, count, |i, j| {
            matrix[(i + d, j + d)]
        }));
        let odd_at = |i: usize, j: usize| {
            let within = |k: usize| k >= d && k < count + d;
            if within(i) && within(j) {
                odd[(i - d, j - d)]
            } else {
                zero()
            }
        };
        // Both paths of the loop, on the same half and on the other one.
        let green = |i: usize, j: usize| {
            let (even, odd) = (even[(i, j)], odd_at(i, j));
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
            let mut third = vec![zero(); d * d * d];
            let mut tadpole = vec![zero(); d];
            let mut fourth = zero();
            for a in 0..d {
                for b in 0..d {
                    for c in 0..d {
                        let value = state.complex(x, &[a, b, c]);
                        third[(a * d + b) * d + c] = value;
                        tadpole[a] += value * own[b * d + c];
                        for e in 0..d {
                            fourth +=
                                state.complex(x, &[a, b, c, e]) * own[a * d + b] * own[c * d + e];
                        }
                    }
                }
            }
            total -= *weight * fourth * (2.0 / 8.0);
            thirds.push(third);
            let pull: Vec<c64> = tadpole.iter().map(|part| *weight * *part * 0.5).collect();
            pulls.push((*node, pull));
        }
        if coupled {
            let hop = self.hop(path);
            let value = self.coupling.complex(hop, &[]);
            let slope: Vec<c64> = (0..d)
                .map(|a| self.coupling.complex(hop, &[a]) / value)
                .collect();
            for a in 0..d {
                for b in 0..d {
                    let bend = self.coupling.complex(hop, &[a, b]) / value - slope[a] * slope[b];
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
        for (i, (node, weight, _, _)) in vertices.iter().enumerate() {
            for (j, (other, other_weight, _, _)) in vertices.iter().enumerate() {
                let between: Vec<[c64; 2]> = (0..d * d)
                    .map(|k| green(node * d + k / d, other * d + k % d))
                    .collect();
                let mut sum = zero();
                for half in [0, 1] {
                    // One index of the third derivatives after the other.
                    let turn = |values: &[c64]| {
                        let mut turned = vec![zero(); d * d * d];
                        for rest in 0..d * d {
                            for a in 0..d {
                                turned[rest * d + a] = (0..d).fold(zero(), |sum, b| {
                                    sum + between[a * d + b][half] * values[b * d * d + rest]
                                });
                            }
                        }
                        turned
                    };
                    let turned = turn(&turn(&turn(&thirds[j])));
                    let product = thirds[i].iter().zip(&turned);
                    sum += product.fold(zero(), |sum, (a, b)| sum + *a * *b) * (2.0 / 12.0);
                }
                total += *weight * *other_weight * sum;
            }
        }
        Ok(total)
    }
}
