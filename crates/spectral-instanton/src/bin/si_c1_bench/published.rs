//! Table I of the reference in the evaluation of the reference, and the steps from there
//! to the ring polymer of `nonadiabatic_generalized`.
//!
//! The reference is Zarotiadis, Lawrence and Richardson, J. Chem. Phys. 163, 044114
//! (2025), doi:10.1063/5.0279454. Sections, equations and appendices are named after it.
//! Every term of the flux correlation function has its own path of 300 beads (Sec. IV).
//! The flux operators are at bead 0 and at bead `n`, the projections halfway between
//! them. The rate is the sum of `sqrt(2 pi / -S'') c(0)` over the terms, each at the `n`
//! with the largest action (Eq. 29).
//!
//! - `S''` is the second difference of the action of the relaxed path (Sec. V). The path
//!   is relaxed without the bounds (Appendix B), so they have no part in `S''`.
//! - A nuclear flux operator is a factor, the momentum of the path (Eq. 39).
//! - The beads of the projections and of an electronic flux operator have Gaussian
//!   fluctuations inside their bounds in `c(0)` (Appendix B).
//!
//! The solver has another discretization, other linear algebra and analytic derivatives,
//! and nothing of it is used here. Units are `hbar = m = omega = 1`.

use std::f64::consts::PI;

use faer::linalg::solvers::{DenseSolveCore, Llt, Solve};
use faer::{Mat, Side};
use rayon::prelude::*;
use serde_json::{json, Value};

use spectral_instanton::nonadiabatic_generalized::GeneralizedNaModel;
use spectral_instanton::quad::gauss_legendre_rule;
use spectral_instanton::{rpi_generalized_na_rate, ZarotiadisDoubleHarmonic};

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// A row of Table I.
pub struct Published {
    pub delta: f64,
    pub x_alpha: f64,
    pub k_zr: f64,
}

const fn published(delta: f64, x_alpha: f64, k_zr: f64) -> Published {
    Published {
        delta,
        x_alpha,
        k_zr,
    }
}

pub const TABLE: [Published; 8] = [
    published(1e-4, 0.83, 1.77e-22),
    published(1e-3, 0.63, 1.77e-20),
    published(1e-2, 0.37, 1.77e-18),
    published(0.1, 0.2, 1.79e-16),
    published(0.25, 0.03, 1.16e-15),
    published(0.5, 0.0, 5.07e-15),
    published(1.5, 0.0, 1.16e-13),
    published(3.0, 0.0, 1.01e-11),
];

const BEADS: usize = 300;
/// Step in `n`. The projections are on beads, so `n` is even.
const STEP: usize = 2;

/// Steps from the evaluation of the reference to that of the solver. The first one adds
/// the other eight nuclear terms. In the second one the momentum has the half steps of
/// the electronic matrices, and in the third one the product of two momenta has the mixed
/// derivative of the action. The next two are in `S''`, where the electronic flux
/// operators and then also the projections stay inside their bounds. The last one takes one
/// Gaussian in time for the sum over the terms, with the mean of `S''` over their `c(0)`.
const STEPS: [&str; 6] = [
    "sixteen_terms",
    "half_step",
    "mixed_derivative",
    "electronic_flux_bounds",
    "projection_bounds",
    "one_time_integral",
];

type Matrix = [[f64; 2]; 2];
/// A value with its first and second derivative by the position of a bead.
type Jet = [f64; 3];

const ONE: Matrix = [[1.0, 0.0], [0.0, 1.0]];

fn times(a: &Matrix, b: &Matrix) -> Matrix {
    let entry = |i: usize, j: usize| a[i][0] * b[0][j] + a[i][1] * b[1][j];
    [[entry(0, 0), entry(0, 1)], [entry(1, 0), entry(1, 1)]]
}

fn sum(a: &Matrix, b: &Matrix) -> Matrix {
    [0, 1].map(|i| [0, 1].map(|j| a[i][j] + b[i][j]))
}

fn trace(a: &Matrix, b: &Matrix) -> f64 {
    a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[1][0] * b[0][1] + a[1][1] * b[1][1]
}

fn projector(state: usize) -> Matrix {
    let mut out = [[0.0; 2]; 2];
    out[state][state] = 1.0;
    out
}

fn product(a: Jet, b: Jet) -> Jet {
    [
        a[0] * b[0],
        a[1] * b[0] + a[0] * b[1],
        a[2] * b[0] + 2.0 * a[1] * b[1] + a[0] * b[2],
    ]
}

/// `exp(-time (V - v))` with the mean `v` of the potentials and half of their difference
/// `d`, and its derivatives. With `w = d^2 + delta^2` it is
/// `cosh(time sqrt(w)) - sinh(time sqrt(w)) / sqrt(w) (d sigma_z + delta sigma_x)`.
fn propagator(time: f64, d: Jet, delta: f64) -> [Matrix; 3] {
    let mut w = product(d, d);
    w[0] += delta * delta;
    // Both functions of `w` are power series. The exponents of `time` start at 0 and 1.
    let series = |start: i32| -> Jet {
        let mut f = [0.0; 3];
        for k in (0..12).rev() {
            let power = 2 * k + start;
            let factorial: f64 = (1..=power).map(f64::from).product();
            let coefficient = time.powi(power) / factorial;
            f = [
                f[0] * w[0] + coefficient,
                f[1] * w[0] + f[0],
                f[2] * w[0] + 2.0 * f[1],
            ];
        }
        [f[0], f[1] * w[1], f[2] * w[1] * w[1] + f[1] * w[2]]
    };
    let (even, odd) = (series(0), series(1));
    let slope = product(odd, d);
    [0, 1, 2].map(|k| {
        let across = -delta * odd[k];
        [[even[k] - slope[k], across], [across, even[k] + slope[k]]]
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Flux {
    /// Momentum at the surface of a state.
    Nuclear(usize),
    /// Hop between the states between the two surfaces.
    Electronic,
}

/// A term of the flux correlation function.
struct Term {
    flux: [Flux; 2],
    /// Electronic matrices of both flux operators.
    operators: [Matrix; 2],
    /// States `kappa'` and `kappa''` of the projections on the reactants and products.
    states: [usize; 2],
}

impl Term {
    /// Projections on the reactants behind their surface on state 0 and on the products
    /// behind theirs on state 1. These terms dominate.
    fn dominates(&self) -> bool {
        self.states == [0, 1]
    }

    /// The reference takes between four and eight nuclear terms (Sec. IV.1) and names the
    /// four that dominate. The other four here have both flux operators at one surface and
    /// both projections on one state. All eight terms with both projections on one state
    /// have nearly the same rate, and other four of them change the sum by less than 2e-4.
    fn is_among_eight(&self) -> bool {
        self.dominates() || (self.flux[0] == self.flux[1] && self.states[0] == self.states[1])
    }

    /// Bounds of the first flux operator, the reactant projection, the second flux
    /// operator and the product projection.
    fn bounds(&self, x_alpha: f64) -> [(f64, f64); 4] {
        let surface = |state: usize| if state == 0 { x_alpha } else { -x_alpha };
        let flux = |flux: Flux| match flux {
            Flux::Nuclear(state) => (surface(state), surface(state)),
            Flux::Electronic => (-x_alpha, x_alpha),
        };
        [
            flux(self.flux[0]),
            (f64::NEG_INFINITY, surface(self.states[0])),
            flux(self.flux[1]),
            (surface(self.states[1]), f64::INFINITY),
        ]
    }
}

/// All nuclear terms (Eq. 26) and the terms with electronic flux operators that dominate
/// (Eqs. 27 and 28).
fn terms() -> Vec<Term> {
    let raise = [[0.0, 1.0], [0.0, 0.0]];
    let lower = [[0.0, 0.0], [-1.0, 0.0]];
    let mut out = Vec::new();
    for a in 0..2 {
        for b in 0..2 {
            for states in [[0, 1], [0, 0], [1, 1], [1, 0]] {
                out.push(Term {
                    flux: [Flux::Nuclear(a), Flux::Nuclear(b)],
                    operators: [projector(a), projector(b)],
                    states,
                });
            }
        }
        out.push(Term {
            flux: [Flux::Nuclear(a), Flux::Electronic],
            operators: [projector(a), raise],
            states: [0, 1],
        });
        out.push(Term {
            flux: [Flux::Electronic, Flux::Nuclear(a)],
            operators: [lower, projector(a)],
            states: [0, 1],
        });
    }
    out.push(Term {
        flux: [Flux::Electronic; 2],
        operators: [lower, sum(&raise, &lower)],
        states: [0, 1],
    });
    out
}

/// Beads of the four operators.
fn vertices(n: usize) -> [usize; 4] {
    [0, n / 2, n, (n + BEADS) / 2]
}

/// A path at the smallest action.
struct Path {
    n: usize,
    x: Vec<f64>,
    action: f64,
    gradient: Vec<f64>,
    hessian: Mat<f64>,
    /// Sign of the electronic trace.
    sign: f64,
    /// What the half steps of the electronic matrices add to the momentum at both flux
    /// operators.
    half_step: [f64; 2],
}

/// Path stretched to another number of beads between the flux operators.
fn stretch(path: &Path, n: usize) -> Vec<f64> {
    let (old, new) = (vertices(path.n), vertices(n));
    let mut x = vec![0.0; BEADS];
    for v in 0..4 {
        let end = |beads: &[usize; 4]| if v == 3 { BEADS } else { beads[v + 1] };
        let (from, to) = (end(&old) - old[v], end(&new) - new[v]);
        for i in 0..to {
            let place = (i * from) as f64 / to as f64;
            let k = (place as usize).min(from - 1);
            let part = place - k as f64;
            let next = path.x[(old[v] + k + 1) % BEADS];
            x[new[v] + i] = (1.0 - part) * path.x[old[v] + k] + part * next;
        }
    }
    x
}

/// Schur complement of a symmetric matrix on the indices `kept`, and the logarithm of
/// the determinant of the block that it removes.
fn schur(matrix: &Mat<f64>, kept: &[usize], removed: &[usize]) -> Option<(Mat<f64>, f64)> {
    let block = |rows: &[usize], columns: &[usize]| {
        Mat::from_fn(rows.len(), columns.len(), |i, j| {
            matrix[(rows[i], columns[j])]
        })
    };
    let factor = Llt::new(block(removed, removed).as_ref(), Side::Lower).ok()?;
    let ln_det = (0..removed.len())
        .map(|i| 2.0 * rgsafemath_core::ln_certified(factor.L()[(i, i)]))
        .sum();
    let coupling = block(removed, kept);
    let through = coupling.transpose() * factor.solve(&coupling);
    Some((block(kept, kept) - through, ln_det))
}

/// Gaussian distribution with mean zero inside a box. The Cholesky factor of the
/// covariance makes the coordinates independent, and a Gauss-Legendre rule takes one after
/// the other over the part of the box that is left.
struct Boxed<'a> {
    factor: Mat<f64>,
    bounds: &'a [(f64, f64)],
    /// Nodes and weights on `[-1, 1]`.
    rule: &'a [(f64, f64)],
    probability: f64,
    first: [f64; 4],
    second: [[f64; 4]; 4],
}

impl Boxed<'_> {
    /// Standard deviations at which the distribution ends.
    const REACH: f64 = 9.0;

    /// Probability of the box and the covariance inside it.
    fn moments(
        covariance: &Mat<f64>,
        bounds: &[(f64, f64)],
        rule: &[(f64, f64)],
    ) -> Option<(f64, Mat<f64>)> {
        let factor = Llt::new(covariance.as_ref(), Side::Lower).ok()?;
        let mut found = Boxed {
            factor: factor.L().to_owned(),
            bounds,
            rule,
            probability: 0.0,
            first: [0.0; 4],
            second: [[0.0; 4]; 4],
        };
        found.integrate(0, 1.0, &mut [0.0; 4]);
        let total = found.probability;
        let n = bounds.len();
        let inside = Mat::from_fn(n, n, |i, j| {
            found.second[i][j] / total - found.first[i] * found.first[j] / (total * total)
        });
        let covariance = &found.factor * inside * found.factor.transpose();
        (total > 0.0).then_some((total, covariance))
    }

    fn integrate(&mut self, level: usize, weight: f64, z: &mut [f64; 4]) {
        if level == self.bounds.len() {
            self.probability += weight;
            for i in 0..level {
                self.first[i] += weight * z[i];
                for j in 0..level {
                    self.second[i][j] += weight * z[i] * z[j];
                }
            }
            return;
        }
        let shift: f64 = (0..level).map(|j| self.factor[(level, j)] * z[j]).sum();
        let scale = self.factor[(level, level)];
        let low = ((self.bounds[level].0 - shift) / scale).max(-Self::REACH);
        let high = ((self.bounds[level].1 - shift) / scale).min(Self::REACH);
        if low >= high {
            return;
        }
        let half = 0.5 * (high - low);
        let rule = self.rule;
        for (node, share) in rule {
            let value = low + half * (1.0 + node);
            z[level] = value;
            let density = rgsafemath_core::exp_certified(-0.5 * value * value) / (2.0 * PI).sqrt();
            self.integrate(level + 1, weight * share * half * density, z);
        }
    }
}

/// The ring polymer at one coupling and one dividing surface.
struct Ring<'a> {
    model: &'a ZarotiadisDoubleHarmonic,
    delta: f64,
    x_alpha: f64,
    /// Imaginary time between two beads.
    time: f64,
    rule: Vec<(f64, f64)>,
}

impl Ring<'_> {
    /// Action with its derivatives (Eq. 24).
    fn action(&self, term: &Term, n: usize, x: Vec<f64>) -> Path {
        let time = self.time;
        let at = vertices(n);
        let [first, second] = term.operators;
        let operators = [
            first,
            projector(term.states[0]),
            second,
            projector(term.states[1]),
        ];
        let mut action = 0.0;
        let mut gradient = vec![0.0; BEADS];
        let mut hessian = Mat::<f64>::zeros(BEADS, BEADS);
        // Electronic matrix of every bead, and its derivatives by the half steps on both
        // sides of a flux operator.
        let mut beads = Vec::with_capacity(BEADS);
        let mut sides = [[[[0.0; 2]; 2]; 2]; 2];
        for i in 0..BEADS {
            let last = (i + BEADS - 1) % BEADS;
            let gap = x[i] - x[last];
            action += gap * gap / (2.0 * time);
            gradient[i] += gap / time;
            gradient[last] -= gap / time;
            for (row, column, sign) in [(i, i, 1.0), (last, last, 1.0), (i, last, -1.0)] {
                hessian[(row, column)] += sign / time;
                if row != column {
                    hessian[(column, row)] += sign / time;
                }
            }
            let (v0, v1) = (self.model.v0_jet(x[i]), self.model.v1_jet(x[i]));
            action += 0.5 * time * (v0.0 + v1.0);
            gradient[i] += 0.5 * time * (v0.1 + v1.1);
            hessian[(i, i)] += 0.5 * time * (v0.2 + v1.2);
            let d = [v0.0 - v1.0, v0.1 - v1.1, v0.2 - v1.2].map(|v| 0.5 * v);
            let Some(v) = at.iter().position(|&bead| bead == i) else {
                beads.push(propagator(time, d, self.delta));
                continue;
            };
            let half = propagator(0.5 * time, d, self.delta);
            let part = |j: usize, k: usize| times(&times(&half[j], &operators[v]), &half[k]);
            let (left, right) = (part(1, 0), part(0, 1));
            let mixed = part(1, 1);
            let bend = sum(&sum(&part(2, 0), &part(0, 2)), &sum(&mixed, &mixed));
            beads.push([part(0, 0), sum(&left, &right), bend]);
            if v % 2 == 0 {
                sides[v / 2] = [left, right];
            }
        }
        // Products of the matrices before and after every bead.
        let mut before = vec![ONE; BEADS + 1];
        for i in 0..BEADS {
            before[i + 1] = times(&before[i], &beads[i][0]);
        }
        let mut after = vec![ONE; BEADS];
        for i in (0..BEADS - 1).rev() {
            after[i] = times(&beads[i + 1][0], &after[i + 1]);
        }
        let total = before[BEADS][0][0] + before[BEADS][1][1];
        action -= rgsafemath_core::ln_certified(total.abs());
        let mean = |i: usize, matrix: &Matrix| trace(&times(&before[i], matrix), &after[i]) / total;
        let slopes: Vec<f64> = (0..BEADS).map(|i| mean(i, &beads[i][1])).collect();
        let behind: Vec<Matrix> = (0..BEADS).map(|j| times(&beads[j][1], &after[j])).collect();
        for i in 0..BEADS {
            gradient[i] -= slopes[i];
            hessian[(i, i)] -= mean(i, &beads[i][2]) - slopes[i] * slopes[i];
            let mut between = times(&before[i], &beads[i][1]);
            for j in i + 1..BEADS {
                let value = trace(&between, &behind[j]) / total - slopes[i] * slopes[j];
                hessian[(i, j)] -= value;
                hessian[(j, i)] -= value;
                between = times(&between, &beads[j][0]);
            }
        }
        let half_step =
            [0, 1].map(|f| 0.5 * (mean(at[2 * f], &sides[f][0]) - mean(at[2 * f], &sides[f][1])));
        Path {
            n,
            x,
            action,
            gradient,
            hessian,
            sign: total.signum(),
            half_step,
        }
    }

    /// Newton steps to a minimum of the action over all beads but those of the nuclear
    /// flux operators (Eq. 23). `None` without one inside the bounds.
    fn relax(&self, term: &Term, n: usize, start: Vec<f64>) -> Option<Path> {
        if n < 16 || n + 16 > BEADS {
            return None;
        }
        let bounds = term.bounds(self.x_alpha);
        let at = vertices(n);
        let mut x = start;
        let mut free = vec![true; BEADS];
        for (bead, (low, high)) in at.into_iter().zip(bounds) {
            if low == high {
                x[bead] = low;
                free[bead] = false;
            }
        }
        let free: Vec<usize> = (0..BEADS).filter(|&i| free[i]).collect();
        let mut path = self.action(term, n, x);
        let mut shift = 0.0;
        for _ in 0..400 {
            let matrix = Mat::from_fn(free.len(), free.len(), |i, j| {
                path.hessian[(free[i], free[j])] + if i == j { shift } else { 0.0 }
            });
            let Ok(factor) = Llt::new(matrix.as_ref(), Side::Lower) else {
                shift = if shift == 0.0 { 0.2 } else { 3.0 * shift };
                continue;
            };
            let gradient = Mat::from_fn(free.len(), 1, |i, _| path.gradient[free[i]]);
            let step = factor.solve(&gradient);
            let gain = (gradient.transpose() * &step)[(0, 0)];
            if gain.sqrt() < 1e-8 {
                let inside = at
                    .iter()
                    .zip(bounds)
                    .all(|(&bead, (low, high))| low <= path.x[bead] && path.x[bead] <= high);
                return (shift == 0.0 && inside).then_some(path);
            }
            let largest = (0..free.len()).fold(0.0_f64, |m, i| m.max(step[(i, 0)].abs()));
            let mut length = (0.4 / largest).min(1.0);
            loop {
                let mut x = path.x.clone();
                for (i, &bead) in free.iter().enumerate() {
                    x[bead] -= length * step[(i, 0)];
                }
                let next = self.action(term, n, x);
                if gain < 1e-10 || next.action <= path.action - 1e-4 * length * gain {
                    path = next;
                    break;
                }
                length *= 0.5;
                if length < 1e-9 {
                    return None;
                }
            }
            shift = if shift > 0.3 { shift / 3.0 } else { 0.0 };
        }
        None
    }

    /// Path at the largest action over `n` between its neighbours.
    fn maximum(&self, term: &Term, start: Vec<f64>) -> Option<[Path; 3]> {
        let next = |path: &Path, n: usize| self.relax(term, n, stretch(path, n));
        let mut middle = self.relax(term, BEADS / 2, start)?;
        let mut low = next(&middle, middle.n - STEP)?;
        let mut high = next(&middle, middle.n + STEP)?;
        while low.action.max(high.action) > middle.action {
            if low.action.min(high.action) > middle.action {
                return None;
            }
            if low.action > middle.action {
                let new = next(&low, low.n - STEP)?;
                high = std::mem::replace(&mut middle, std::mem::replace(&mut low, new));
            } else {
                let new = next(&high, high.n + STEP)?;
                low = std::mem::replace(&mut middle, std::mem::replace(&mut high, new));
            }
        }
        Some([low, middle, high])
    }

    /// Rate of a term in the evaluation of the reference and after each of the second to
    /// fifth of the [`STEPS`], and its last `S''`. `None` without a path inside the bounds or without a maximum over `n`.
    fn rates(&self, term: &Term) -> Option<([f64; 5], f64)> {
        // The path that dominates starts on the straight lines between the wells.
        let well = self.model.x0;
        let lines = |n: usize| -> Vec<f64> {
            let at = vertices(n);
            let ends = [0.0, -well, 0.0, well, 0.0];
            let position = |i: usize| {
                let v = (0..4).rev().find(|&v| at[v] <= i).unwrap_or(0);
                let end = if v == 3 { BEADS } else { at[v + 1] };
                let part = (i - at[v]) as f64 / (end - at[v]) as f64;
                (1.0 - part) * ends[v] + part * ends[v + 1]
            };
            (0..BEADS).map(position).collect()
        };
        let mut start = lines(BEADS / 2);
        if !term.dominates() {
            let first = Term {
                states: [0, 1],
                ..*term
            };
            start = self.relax(&first, BEADS / 2, start)?.x;
        }
        let [low, path, high] = self.maximum(term, start)?;

        let bounds = term.bounds(self.x_alpha);
        let at = vertices(path.n);
        let moving: Vec<usize> = (0..4).filter(|&v| bounds[v].0 < bounds[v].1).collect();
        let kept: Vec<usize> = moving.iter().map(|&v| at[v]).collect();
        let others: Vec<usize> = (0..BEADS).filter(|bead| !at.contains(bead)).collect();
        let (precision, ln_det) = schur(&path.hessian, &kept, &others)?;
        let factor = Llt::new(precision.as_ref(), Side::Lower).ok()?;
        let covariance = factor.inverse();
        let ln_det = ln_det
            + (0..kept.len())
                .map(|i| 2.0 * rgsafemath_core::ln_certified(factor.L()[(i, i)]))
                .sum::<f64>();

        // `c(0)` without the flux operators. Both bounds are relative to the path.
        let bounds_of = |flux_only: bool| -> Vec<(f64, f64)> {
            moving
                .iter()
                .map(|&v| {
                    if flux_only && v % 2 == 1 {
                        (f64::NEG_INFINITY, f64::INFINITY)
                    } else {
                        (bounds[v].0 - path.x[at[v]], bounds[v].1 - path.x[at[v]])
                    }
                })
                .collect()
        };
        let (probability, all) = Boxed::moments(&covariance, &bounds_of(false), &self.rule)?;
        let (_, flux_only) = Boxed::moments(&covariance, &bounds_of(true), &self.rule)?;
        let fixed = (4 - moving.len()) as f64;
        let measure = BEADS as f64 * rgsafemath_core::ln_certified(self.time)
            + fixed * rgsafemath_core::ln_certified(2.0 * PI)
            + ln_det;
        let weight =
            -path.sign * probability * rgsafemath_core::exp_certified(-path.action - 0.5 * measure);

        // Flux operators: the momentum of Eq. (39), with the half steps, and with the
        // mixed derivative of the action by the beads of both operators.
        let (mut momentum, mut full) = ([self.delta; 2], [self.delta; 2]);
        for f in 0..2 {
            if term.flux[f] != Flux::Electronic {
                let bead = at[2 * f];
                let (last, next) = (
                    path.x[(bead + BEADS - 1) % BEADS],
                    path.x[(bead + 1) % BEADS],
                );
                momentum[f] = (last - next) / (2.0 * self.time);
                full[f] = momentum[f] + path.half_step[f];
            }
        }
        let mut mixed = 0.0;
        if !term.flux.contains(&Flux::Electronic) {
            let rest: Vec<usize> = (0..BEADS).filter(|&i| i != at[0] && i != at[2]).collect();
            mixed = 0.25 * schur(&path.hessian, &[at[0], at[2]], &rest)?.0[(0, 1)];
        }

        // Without the bounds the vertices follow their stationary positions `y(tau)`, and
        // `S'' = K - y'.P.y'` with the curvature `K` at fixed vertices and the precision
        // `P`. The covariance `C` inside the bounds has `K - (P y').C.(P y')`.
        let step = STEP as f64 * self.time;
        let relaxed = (low.action - 2.0 * path.action + high.action) / (step * step);
        let velocity = Mat::from_fn(kept.len(), 1, |i, _| {
            let v = moving[i];
            (high.x[vertices(high.n)[v]] - low.x[vertices(low.n)[v]]) / (2.0 * step)
        });
        let force = &precision * velocity;
        let curvature = |inside: &Mat<f64>| {
            relaxed + (force.transpose() * (&covariance - inside) * &force)[(0, 0)]
        };
        let rate =
            |curvature: f64, operators: f64| weight * operators * (2.0 * PI / -curvature).sqrt();
        let operators = full[0] * full[1] + mixed;
        let last = curvature(&all);
        let rates = [
            rate(relaxed, momentum[0] * momentum[1]),
            rate(relaxed, full[0] * full[1]),
            rate(relaxed, operators),
            rate(curvature(&flux_only), operators),
            rate(last, operators),
        ];
        Some((rates, last))
    }
}

/// One coupling of Table I: the rate with eight and with sixteen nuclear terms, the
/// factors of the [`STEPS`], the rate after all of them, and the rate of the solver with
/// as many beads at the same position.
///
/// # Errors
///
/// A term that dominates without a path, and a refusal of the solver.
pub fn row(model: &ZarotiadisDoubleHarmonic, entry: &Published) -> Result<Value, Failure> {
    let rule = gauss_legendre_rule(32)?;
    let ring = Ring {
        model,
        delta: entry.delta,
        x_alpha: entry.x_alpha,
        time: model.beta / BEADS as f64,
        rule: rule.nodes.into_iter().zip(rule.weights).collect(),
    };
    // At x_alpha = 0 there is no room for an electronic flux operator.
    let terms: Vec<Term> = terms()
        .into_iter()
        .filter(|term| entry.x_alpha > 0.0 || !term.flux.contains(&Flux::Electronic))
        .collect();
    let rates: Vec<Option<([f64; 5], f64)>> =
        terms.par_iter().map(|term| ring.rates(term)).collect();
    let (mut eight, mut sums, mut left_out) = (0.0, [0.0; 6], 0);
    let (mut correlation, mut decay) = (0.0, 0.0);
    for (term, rates) in terms.iter().zip(rates) {
        let Some((rates, curvature)) = rates else {
            if term.dominates() {
                return Err(format!("a term has no path at a coupling of {}", entry.delta).into());
            }
            left_out += 1;
            continue;
        };
        if term.is_among_eight() {
            eight += rates[0];
        }
        for (total, rate) in sums.iter_mut().zip(rates) {
            *total += rate;
        }
        let value = rates[4] / (2.0 * PI / -curvature).sqrt();
        correlation += value;
        decay -= value * curvature;
    }
    sums[5] = correlation * (2.0 * PI * correlation / decay).sqrt();
    let mut factors = json!({});
    let mut last = eight;
    for (name, rate) in STEPS.iter().zip(sums) {
        factors[*name] = json!(rate / last);
        last = rate;
    }
    let solver =
        rpi_generalized_na_rate(model, model.beta, entry.delta, BEADS, Some(entry.x_alpha))?;
    Ok(json!({
        "delta": entry.delta,
        "x_alpha": entry.x_alpha,
        "published_k_zr": entry.k_zr,
        "k_zr_eight_terms": eight,
        "k_zr_sixteen_terms": sums[0],
        "factors": factors,
        "k_zr_all_factors": last,
        "rpi_k_zr": solver.rate_zr,
        "terms_without_path": left_out,
    }))
}
