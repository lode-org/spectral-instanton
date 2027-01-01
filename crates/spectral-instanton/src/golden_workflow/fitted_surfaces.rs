//! Polynomials in place of the surfaces of an engine, around the minimum of the reactant.
//!
//! The rate of an inverted crossing is an integral over complex paths, see [`super::real_time`],
//! and an engine knows real geometries only. The paths stay close to the minimum of the reactant,
//! mostly nearer than the crossing point. So both surfaces are fitted there by polynomials in the
//! normal coordinates of the minimum, and the paths run on the polynomials.
//!
//! The order is four, and eight in the coordinates that change most on the way to the crossing.
//!
//! The coefficients have a normal prior, in units of the zero-point widths. That of order `p` has
//! the size `w A kappa^(p - 2) / sqrt(p!)`, and the data set `A` and `kappa`. Orders above the last
//! one count as noise that grows with the distance. The fit starts from a Hessian of each state at
//! the minimum. Every further call of the engine is one energy with its gradient, at the geometry
//! that lowers the spread of `ln k` most: first by the derivatives of `ln k` along the paths, then
//! over surfaces that are drawn from the fit. The spread over new draws, on the same contours, is the
//! error of the fit. A fit that misses its own new geometries by more than it predicts gets more of
//! them, and its error grows with the miss.
//!
//! No polynomial has a gradient that is not the slope of its energy. The forces of an engine can be
//! smooth and still be off from its energies, and a fit that trusts both to the roughness of the
//! forces gets worse with every gradient. So the distance between the two is measured first, and it
//! is noise for the fit.

use std::ops::Range;
use std::sync::Arc;

use faer::c64;
use rayon::prelude::*;
use rgsafemath_core::ln_certified;

use super::noise::Signs;
use super::real_time::{
    ComplexSurface, Followed, Node, RealTime, TimeIntegral, Unsure, INSTANTON, SUMMED,
};
use crate::error::SiError;
use crate::linalg;

/// Order of the polynomials, and that in the coordinates which change most towards the crossing. A
/// curve in complex time goes far along these, and what the highest orders leave open is part of the
/// error there.
const ORDER: usize = 4;
const HIGHER: usize = 8;
/// Number of these coordinates.
const LEADING: usize = 4;
/// Largest number of vibrations of a molecule whose surfaces are fitted.
pub(super) const MOST_MODES: usize = 12;
/// Displacement of an atom for a Hessian from differences of gradients, in bohr.
const STEP: f64 = 0.01;
/// Error of an entry of such a Hessian, times the step, over that of a component of a force.
const DIFFERENCED: f64 = 0.81;
/// Noise of an energy in hartree over that of a component of a force in hartree/bohr.
const ENERGY_NOISE: f64 = 0.1;
/// Rounding of the data, in quanta of the fastest vibration.
const ROUNDING: f64 = 1e-7;
/// Size of the coefficients up to the second order, in the same unit.
const HARMONIC: f64 = 20.0;
/// `A` and `kappa` are tried on a grid of powers, and this is where it starts: the value at zero, the
/// ratio of two neighbours, and the first and the last power. How much less likely than the best
/// values the data may be with the largest ones that count.
const SIZES: (f64, f64, [i32; 2]) = (0.5, 2.0, [-2, 2]);
const GROWTHS: (f64, f64, [i32; 2]) = (1.2, 1.3, [-13, 0]);
const LIKELY: f64 = 2.0;
/// Times that the grid gets wider before the fit fails.
const WIDER: usize = 40;
/// Error of `ln k` by its derivatives along the paths where the draws start, and spread of the
/// draws that is enough.
const LINEAR_ERROR: f64 = 0.03;
const SPREAD: f64 = 0.07;
/// The spread is a random number too. New draws may have this much more than the first ones.
const AGAIN: f64 = 1.4;
/// Pairs of draws that choose a geometry, and those of the error.
const PAIRS: usize = 8;
const FINAL_PAIRS: usize = 16;
/// Final draws that may be without the contour: one in sixteen of both draws of each pair.
const FINAL_LOST: usize = 2 * FINAL_PAIRS / 16;
/// Largest number of gradients for one temperature.
const MOST_GRADIENTS: usize = 60;
/// Gradients on each surface, besides those at the minimum, that a rate needs.
const FEWEST: usize = 2;
/// Miss of the last few geometries over its expected size from which a fit gets more of them, and
/// the most that it then gets.
const MISS: f64 = 1.5;
const LAST: usize = 6;
const MORE: usize = 15;
/// Geometries in a row after which a surface without a contour is given up.
const WITHOUT: usize = 5;
/// Change of `ln k` with a contour that is chosen again.
const SAME_CONTOUR: f64 = 0.02;
/// Geometries that are compared before a call of the engine.
const CANDIDATES: usize = 150;
/// Largest distance of all paths from the minimum along a coordinate that counts as none, in
/// zero-point widths.
const STILL: f64 = 0.1;
/// Largest frequency that the elements of a path resolve, over that of the reactant.
const FASTEST: f64 = 1.4;

/// The powers of a polynomial in several coordinates, with the lower orders first.
struct Monomials {
    d: usize,
    powers: Vec<Vec<u8>>,
    /// Each monomial as an earlier one times a coordinate.
    parents: Vec<(usize, usize)>,
    /// The terms of each derivative as `(factor, coefficient, monomial)`. A derivative has the place
    /// of the monomial with the same powers.
    derivatives: Vec<Vec<(f64, usize, usize)>>,
    /// Place of the derivative of every entry of the tensors up to the last order.
    entries: Vec<Vec<usize>>,
}

impl Monomials {
    /// `leads` says which coordinates have the orders up to [`HIGHER`].
    fn new(leads: &[bool]) -> Self {
        let d = leads.len();
        let mut powers: Vec<Vec<u8>> = vec![vec![0; d]];
        let mut parents = vec![(0, 0)];
        let mut first = 0;
        for order in 1..=HIGHER {
            let last = powers.len();
            for parent in first..last {
                // One way to each monomial: the coordinates come in order.
                let from = powers[parent].iter().rposition(|n| *n > 0).unwrap_or(0);
                for i in from..d {
                    let mut own = powers[parent].clone();
                    own[i] += 1;
                    if order > ORDER && own.iter().zip(leads).any(|(n, leads)| *n > 0 && !leads) {
                        continue;
                    }
                    powers.push(own);
                    parents.push((parent, i));
                }
            }
            first = last;
        }
        let place: std::collections::HashMap<&[u8], usize> = powers
            .iter()
            .enumerate()
            .map(|(k, p)| (&p[..], k))
            .collect();
        let derivatives = powers
            .iter()
            .map(|by| {
                let of = |(k, own): (usize, &Vec<u8>)| {
                    let mut rest = own.clone();
                    let mut factor = 1.0;
                    for (left, n) in rest.iter_mut().zip(by) {
                        for _ in 0..*n {
                            factor *= f64::from(*left);
                            *left = left.checked_sub(1)?;
                        }
                    }
                    Some((factor, k, place[&rest[..]]))
                };
                powers.iter().enumerate().filter_map(of).collect()
            })
            .collect();
        let tensor = |order: usize| {
            let entry = |k: usize| {
                let mut by = vec![0_u8; d];
                for digit in 0..order as u32 {
                    by[k / d.pow(digit) % d] += 1;
                }
                place[&by[..]]
            };
            (0..d.pow(order as u32)).map(entry).collect()
        };
        let entries = (0..=ORDER).map(tensor).collect();
        Self {
            d,
            parents,
            derivatives,
            entries,
            powers,
        }
    }

    fn values(&self, x: &[c64]) -> Vec<c64> {
        let mut values = vec![c64::new(1.0, 0.0)];
        for (parent, i) in &self.parents[1..] {
            values.push(values[*parent] * x[*i]);
        }
        values
    }

    fn order(&self, place: usize) -> usize {
        self.powers[place].iter().map(|n| usize::from(*n)).sum()
    }

    /// `p_1! p_2! ...`
    fn factorials(&self, place: usize) -> f64 {
        self.powers[place]
            .iter()
            .map(|n| factorial((*n).into()))
            .product()
    }
}

fn factorial(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

/// A polynomial with its derivatives at complex coordinates.
struct Fitted {
    monomials: Arc<Monomials>,
    coefficients: Vec<f64>,
}

impl Fitted {
    fn derivative(&self, by: usize, values: &[c64]) -> c64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (factor, coefficient, monomial) in &self.monomials.derivatives[by] {
            let size = factor * self.coefficients[*coefficient];
            re += size * values[*monomial].re;
            im += size * values[*monomial].im;
        }
        c64::new(re, im)
    }

    /// The same polynomial with its coordinates from `x`.
    fn from(&self, x: &[f64]) -> Self {
        let values = self.monomials.values(&complex(x));
        let coefficients = (0..self.coefficients.len())
            .map(|k| self.derivative(k, &values).re / self.monomials.factorials(k))
            .collect();
        Self {
            monomials: self.monomials.clone(),
            coefficients,
        }
    }

    /// Gradient and row-major Hessian at `x`.
    fn slopes(&self, x: &[f64]) -> [Vec<f64>; 2] {
        let real = |tensor: &Vec<c64>| tensor.iter().map(|value| value.re).collect();
        let tensors = self.derivatives(&complex(x), 1..3);
        [real(&tensors[0]), real(&tensors[1])]
    }

    /// Minimum next to the origin.
    fn minimum(&self) -> Result<Vec<f64>, SiError> {
        let d = self.monomials.d;
        let mut x = vec![0.0; d];
        for _ in 0..30 {
            let [gradient, hessian] = self.slopes(&x);
            let step = linalg::solve(&hessian, d, &gradient)?;
            x.iter_mut().zip(&step).for_each(|(x, step)| *x -= step);
            if step.iter().all(|step| step.abs() < 1e-12) {
                return Ok(x);
            }
        }
        Err(SiError::runtime(
            "the fitted surface of the reactant has no minimum",
        ))
    }
}

impl ComplexSurface for Fitted {
    fn derivatives(&self, x: &[c64], orders: Range<usize>) -> Vec<Vec<c64>> {
        let values = self.monomials.values(x);
        let place = |order: usize| self.monomials.entries[order].iter().max().copied();
        let last = orders.clone().filter_map(place).max().unwrap_or(0);
        let first = orders
            .clone()
            .filter_map(|order| self.monomials.entries[order].iter().min());
        let first = first.min().copied().unwrap_or(0);
        let known: Vec<c64> = (first..=last)
            .map(|by| self.derivative(by, &values))
            .collect();
        let tensor = |order: usize| {
            let entries = self.monomials.entries[order].iter();
            entries.map(|by| known[by - first]).collect()
        };
        orders.map(tensor).collect()
    }
}

fn complex(x: &[f64]) -> Vec<c64> {
    x.iter().map(|x| c64::new(*x, 0.0)).collect()
}

/// `ln(2 sinh(x / 2))`
fn log_quantum(x: f64) -> f64 {
    0.5 * x + rgsafemath_core::ln1p_certified(-rgsafemath_core::exp_certified(-x))
}

/// What the noise of a number by the orders above those of the fit depends on.
struct Place {
    /// Order of the derivative.
    order: usize,
    /// Squared distance from the minimum.
    square: f64,
    /// The part of it in the coordinates with the higher orders. Zero for a derivative by another
    /// coordinate.
    leading: f64,
}

/// The data of one surface and what they say about its coefficients.
struct State {
    /// One row of the values of the monomials, or of their derivatives, for each number.
    rows: Vec<Vec<f64>>,
    values: Vec<f64>,
    noise: Vec<f64>,
    places: Vec<Place>,
    /// Sums over the coefficients of one order, `rows prior^2 rows^T` without the part of `A` and
    /// `kappa`.
    shares: Vec<Vec<f64>>,
    mean: Vec<f64>,
    prior: Vec<f64>,
    /// Orthonormal directions of the coefficients that the data know, and what the data take from
    /// the width there.
    known: Vec<Vec<f64>>,
    taken: Vec<f64>,
    /// Geometries besides the minimum.
    geometries: usize,
    /// Whether one of them is beside the paths, see [`FittedSurfaces::beside`].
    has_beside: bool,
}

/// A Hessian in the normal coordinates.
pub(super) struct Curvature {
    pub hessian: Vec<f64>,
    /// Displacement of the atoms for the gradients that it comes from, in bohr.
    pub step: f64,
    /// Error of an entry that is no noise, over the root of the two diagonal entries.
    pub share: f64,
    /// The differences of gradients that it is made of. Without any it has the second derivatives.
    pub differences: Vec<Difference>,
}

/// Half of the change of the gradient from `-by` to `by`, and how much of it the row of each
/// coordinate has.
pub(super) struct Difference {
    pub by: Vec<f64>,
    pub weights: Vec<f64>,
}

/// What an engine says at one geometry, in the normal coordinates.
struct Measured {
    energy: f64,
    gradient: Vec<f64>,
}

impl State {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            values: Vec::new(),
            noise: Vec::new(),
            places: Vec::new(),
            shares: vec![Vec::new(); HIGHER + 1],
            mean: Vec::new(),
            prior: Vec::new(),
            known: Vec::new(),
            taken: Vec::new(),
            geometries: 0,
            has_beside: false,
        }
    }

    /// A draw of the coefficients around zero from numbers with a width of one. The root of the
    /// covariance is a symmetric matrix times the prior, so it does not depend on the directions that
    /// were found for the same data.
    fn drawn(&self, numbers: &[f64]) -> Vec<f64> {
        let rest = self.without_known(numbers.to_vec());
        rest.iter().zip(&self.prior).map(|(a, b)| a * b).collect()
    }

    /// The transposed root of the covariance times a function of the coefficients.
    fn spread_of(&self, function: &[f64]) -> Vec<f64> {
        self.without_known(
            function
                .iter()
                .zip(&self.prior)
                .map(|(a, b)| a * b)
                .collect(),
        )
    }

    fn without_known(&self, mut vector: Vec<f64>) -> Vec<f64> {
        let along: Vec<f64> = self.known.iter().map(|own| dot(own, &vector)).collect();
        for ((own, along), taken) in self.known.iter().zip(&along).zip(&self.taken) {
            let along = along * taken;
            vector
                .iter_mut()
                .zip(own)
                .for_each(|(v, own)| *v -= along * own);
        }
        vector
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Solution for a symmetric positive matrix, and half of the logarithm of its determinant.
fn solve_positive(matrix: &[f64], right: &[f64]) -> Result<(Vec<f64>, f64), SiError> {
    let failed = |error| SiError::runtime(format!("the fit of the surfaces: {error:?}"));
    let n = right.len();
    // With a diagonal of one the rounding is the same for large and for small numbers.
    let sizes: Vec<f64> = matrix.iter().step_by(n + 1).map(|v| v.sqrt()).collect();
    let mut scaled: Vec<f64> = (0..n * n)
        .map(|k| matrix[k] / (sizes[k / n] * sizes[k % n]))
        .collect();
    let rounding = 10.0 * n as f64 * f64::EPSILON;
    scaled
        .iter_mut()
        .step_by(n + 1)
        .for_each(|v| *v += rounding);
    let right: Vec<f64> = right.iter().zip(&sizes).map(|(v, s)| v / s).collect();
    let factor = linalg::factor_spd(&scaled, n).map_err(failed)?;
    let solution = linalg::solve_spd(&factor, &right).map_err(failed)?;
    let solution = solution.iter().zip(&sizes).map(|(v, s)| v / s).collect();
    let half_log: f64 = sizes
        .iter()
        .map(|s| rgsafemath_core::ln_certified(*s))
        .sum();
    Ok((solution, 0.5 * factor.log_det() + half_log))
}

/// The largest `A` and `kappa` that are almost as likely as the best ones. The grid gets wider until
/// all of the likely values are inside, because one on an edge says that the best can be outside.
fn likely_sizes(
    likelihood: impl Fn([f64; 2]) -> Result<f64, SiError> + Sync,
) -> Result<[f64; 2], SiError> {
    let axes = [SIZES, GROWTHS];
    let sizes = |place: &[i32; 2]| [0, 1].map(|k| axes[k].0 * axes[k].1.powi(place[k]));
    let mut ends = axes.map(|(.., ends)| ends);
    let mut found: Vec<([i32; 2], f64)> = Vec::new();
    for _ in 0..WIDER {
        let [first, second] = ends.map(|[low, high]| low..=high);
        let places = first.flat_map(|a| second.clone().map(move |b| [a, b]));
        let new: Vec<_> = places
            .filter(|place| found.iter().all(|(known, _)| known != place))
            .collect();
        let new = new
            .par_iter()
            .map(|place| Ok((*place, likelihood(sizes(place))?)));
        found.extend(new.collect::<Result<Vec<_>, SiError>>()?);
        let best = (found.iter()).fold(f64::MIN, |best, (_, value)| best.max(*value));
        let likely = || found.iter().filter(|(_, value)| *value > best - LIKELY);
        let mut wider = ends;
        for (k, [low, high]) in ends.into_iter().enumerate() {
            wider[k][0] -= i32::from(likely().any(|(place, _)| place[k] == low));
            wider[k][1] += i32::from(likely().any(|(place, _)| place[k] == high));
        }
        if wider == ends {
            let fourth = |[size, growth]: [f64; 2]| size * growth.powi(2);
            return likely()
                .map(|(place, _)| sizes(place))
                .max_by(|a, b| fourth(*a).total_cmp(&fourth(*b)))
                .ok_or_else(|| SiError::runtime("the surfaces of the engine have no fit"));
        }
        ends = wider;
    }
    Err(SiError::runtime(
        "the coefficients of the surfaces of the engine have no likely size",
    ))
}

/// The rate on the fitted surfaces.
pub(super) struct FittedRate {
    pub integral: TimeIntegral,
    /// `ln Z` of the vibrations of the reactant, with the energies from its minimum in the fit.
    pub log_partition: f64,
    /// Standard deviation of `ln k` by what the fit leaves open.
    pub spread: f64,
    /// Miss of the last geometries over its expected size.
    pub miss: f64,
    /// Whether too many of the surfaces next to the fit lose the contour for `spread` to say much.
    pub contour_is_lost: bool,
    /// Mean of the hop in the normal coordinates.
    pub hop: Vec<f64>,
    /// Minimum of the reactant in the fit, from which the nodes of the integral are.
    minimum: Vec<f64>,
}

impl FittedRate {
    /// Part of the error of `ln k` that comes from the fit.
    pub fn fit_error(&self) -> f64 {
        // Two integrals that differ by less than their sums over the time are the same.
        let own = 2.0 * (self.spread * self.miss.max(1.0) + SUMMED);
        match self.contour_is_lost {
            true => own.max(ln_certified(INSTANTON)),
            false => own,
        }
    }

    /// Mean of the real part of a function of the normal coordinates over the paths. `ln (k Z)`
    /// changes by `-beta` times it, in first order, when both surfaces change by the function.
    pub fn mean(&self, function: impl Fn(&[c64]) -> Vec<c64>) -> Vec<f64> {
        let (mut sums, mut total) = (Vec::new(), 0.0);
        for node in &self.integral.nodes {
            let x: Vec<c64> = (node.x.iter().zip(&self.minimum))
                .map(|(x, by)| *x + *by)
                .collect();
            let values = function(&x);
            sums.resize(values.len(), 0.0);
            sums.iter_mut()
                .zip(values)
                .for_each(|(sum, value)| *sum += (node.weight * value).re);
            total += node.weight.re;
        }
        sums.iter().map(|sum| sum / total).collect()
    }
}

/// Calls of the engines: the state and a displacement from the minimum in the normal coordinates.
/// The energy is counted from the minimum of the reactant.
pub(super) trait Engine {
    fn at(&mut self, state: usize, x: &[f64]) -> Result<(f64, Vec<f64>), SiError>;
}

/// The surfaces of a molecule around the minimum of the reactant, with all that is known so far.
/// Each temperature adds to it.
pub(super) struct FittedSurfaces {
    monomials: Arc<Monomials>,
    /// Frequencies of the reactant. The coordinates are in its zero-point widths.
    frequencies: Vec<f64>,
    /// `1 / (2 w)`
    masses: Vec<f64>,
    /// Distance that the atoms move for one zero-point width, for each coordinate in bohr.
    lengths: Vec<f64>,
    /// Which coordinates have the orders above four.
    leads: Vec<bool>,
    /// Size of the coefficients without `A` and `kappa`.
    sizes: Vec<f64>,
    /// Error of a component of a force in hartree/bohr.
    noise: f64,
    states: [State; 2],
    /// Squared misses of the geometries over their expected size.
    misses: Vec<f64>,
    random: Signs,
}

/// Surfaces with the coordinates from the minimum of the reactant.
struct Placed {
    states: [Fitted; 2],
    minimum: Vec<f64>,
    log_partition: f64,
    fastest: f64,
}

/// The paths on the last fit.
struct Paths {
    integral: TimeIntegral,
    log_partition: f64,
    minimum: Vec<f64>,
    /// Derivatives of `ln (k Z)` by the coefficients of both states.
    slopes: [Vec<f64>; 2],
}

impl Paths {
    fn log(&self) -> f64 {
        self.integral.followed_log() - self.log_partition
    }
}

/// Changes of `ln k` over draws of the surfaces.
struct Draws {
    numbers: Vec<[Vec<f64>; 2]>,
    /// For each draw and for the one with the opposite numbers. `None` where the contour is lost.
    changes: Vec<[Option<f64>; 2]>,
}

impl Draws {
    fn lost(&self) -> usize {
        self.changes
            .iter()
            .flatten()
            .filter(|c| c.is_none())
            .count()
    }

    fn spread(&self) -> f64 {
        let known: Vec<f64> = self.changes.iter().flatten().flatten().copied().collect();
        match known.len() {
            0 => f64::INFINITY,
            count => (dot(&known, &known) / count as f64).sqrt(),
        }
    }
}

impl FittedSurfaces {
    /// `noise` is the roughness of a component of a force, `lengths` has the distance that all atoms
    /// move for one zero-point width, `towards` that of the crossing point in these widths.
    pub fn new(frequencies: Vec<f64>, lengths: Vec<f64>, noise: f64, towards: &[f64]) -> Self {
        let mut order: Vec<usize> = (0..frequencies.len()).collect();
        order.sort_by(|a, b| towards[*b].abs().total_cmp(&towards[*a].abs()));
        let mut leads = vec![false; frequencies.len()];
        order.iter().take(LEADING).for_each(|k| leads[*k] = true);
        let monomials = Arc::new(Monomials::new(&leads));
        let fastest = frequencies.iter().fold(0.0_f64, |most, w| most.max(*w));
        let stiffest = frequencies.iter().position(|w| *w == fastest).unwrap_or(0);
        // A coordinate whose atoms move farther has larger high orders in its own width.
        let far: Vec<f64> = lengths.iter().map(|l| l / lengths[stiffest]).collect();
        let sizes = (0..monomials.powers.len())
            .map(|k| {
                let order = monomials.order(k);
                let several = (factorial(order) / monomials.factorials(k)).sqrt();
                let powers = monomials.powers[k].iter().zip(&far);
                let far: f64 = powers.map(|(n, far)| far.powi((*n).into())).product();
                fastest * several * if order < 3 { 1.0 } else { far }
            })
            .collect();
        Self {
            masses: frequencies.iter().map(|w| 0.5 / w).collect(),
            monomials,
            frequencies,
            lengths,
            sizes,
            noise,
            states: [State::new(), State::new()],
            leads,
            misses: Vec::new(),
            random: Signs::new(4),
        }
    }

    fn d(&self) -> usize {
        self.frequencies.len()
    }

    fn fastest(&self) -> f64 {
        self.frequencies.iter().fold(0.0, |most, w| most.max(*w))
    }

    /// Number of gradients besides those at the minimum.
    pub fn geometries(&self) -> usize {
        self.states.iter().map(|state| state.geometries).sum()
    }

    /// Error of a component of a force that the fit counts with.
    pub fn noise(&self) -> f64 {
        self.noise
    }

    /// Both states at the minimum of the reactant. The Hessian of the product comes from gradients,
    /// and the noise also from how far they are from the slopes of the energies.
    pub fn start(
        &mut self,
        engine: &mut impl Engine,
        reactant: (f64, Vec<f64>, Curvature),
    ) -> Result<(), SiError> {
        let d = self.d();
        let origin = vec![0.0; d];
        let (energy, gradient, first) = reactant;
        let reactant = Measured { energy, gradient };
        let (energy, gradient) = engine.at(1, &origin)?;
        let product = Measured { energy, gradient };
        let around = [self.around(engine, 0)?, self.around(engine, 1)?];
        let apart = [
            self.off_energies(&reactant, &around[0]),
            self.off_energies(&product, &around[1]),
        ];
        self.noise = rgsafemath_core::hypot_certified(self.noise, apart[0].max(apart[1]));
        let mut hessian = vec![0.0; d * d];
        let mut differences = Vec::new();
        for (i, (length, [down, up])) in self.lengths.iter().zip(&around[1]).enumerate() {
            let step = STEP / length;
            let along = |size: f64| (0..d).map(|k| if k == i { size } else { 0.0 }).collect();
            differences.push(Difference {
                by: along(step),
                weights: along(1.0 / step),
            });
            for (j, (up, down)) in up.gradient.iter().zip(&down.gradient).enumerate() {
                let part = (up - down) / (4.0 * step);
                hessian[i * d + j] += part;
                hessian[j * d + i] += part;
            }
        }
        let second = Curvature {
            hessian,
            step: STEP,
            share: 0.0,
            differences,
        };
        self.add(0, &origin, &reactant, Some(&first))?;
        self.add(1, &origin, &product, Some(&second))
    }

    /// A state before and behind the minimum of the reactant along each coordinate.
    fn around(
        &self,
        engine: &mut impl Engine,
        state: usize,
    ) -> Result<Vec<[Measured; 2]>, SiError> {
        let mut at = |i: usize, step: f64| -> Result<Measured, SiError> {
            let mut x = vec![0.0; self.d()];
            x[i] = step / self.lengths[i];
            let (energy, gradient) = engine.at(state, &x)?;
            Ok(Measured { energy, gradient })
        };
        let both = |i: usize| Ok([at(i, -STEP)?, at(i, STEP)?]);
        (0..self.d()).map(both).collect()
    }

    /// Distance of a component of a force from the slope of the energies: the root of the mean square
    /// over the coordinates. Simpson's rule for the gradient has an error in the fifth order of the
    /// surface only, which is far below the noise of an engine.
    fn off_energies(&self, middle: &Measured, around: &[[Measured; 2]]) -> f64 {
        let of = |(i, [down, up]): (usize, &[Measured; 2])| {
            let mean = (down.gradient[i] + 4.0 * middle.gradient[i] + up.gradient[i])
                / (6.0 * self.lengths[i]);
            ((up.energy - down.energy) / (2.0 * STEP) - mean).powi(2)
        };
        let squares: f64 = around.iter().enumerate().map(of).sum();
        (squares / around.len() as f64).sqrt()
    }

    /// Values of the monomials at `x`, and then their derivatives by each coordinate.
    fn first_rows(&self, x: &[f64]) -> Vec<Vec<f64>> {
        self.rows(x, 0..self.d() + 1)
    }

    /// Derivatives of the monomials, one row for each place of a derivative.
    fn rows(&self, x: &[f64], places: Range<usize>) -> Vec<Vec<f64>> {
        let values = self.monomials.values(&complex(x));
        let row = |by: usize| {
            let mut row = vec![0.0; values.len()];
            for (factor, coefficient, monomial) in &self.monomials.derivatives[by] {
                row[*coefficient] = factor * values[*monomial].re;
            }
            row
        };
        places.map(row).collect()
    }

    /// Noise of the energy and of each component of the gradient.
    fn first_noise(&self) -> Vec<f64> {
        let gradient = self.lengths.iter().map(|length| self.noise * length);
        std::iter::once(ENERGY_NOISE * self.noise)
            .chain(gradient)
            .collect()
    }

    fn add(
        &mut self,
        state: usize,
        x: &[f64],
        measured: &Measured,
        curvature: Option<&Curvature>,
    ) -> Result<(), SiError> {
        let d = self.d();
        let mut rows = self.first_rows(x);
        let mut noise = self.first_noise();
        let mut values = vec![measured.energy];
        values.extend(&measured.gradient);
        if let Some(curvature) = curvature {
            let places = d + 1..self.monomials.powers.len();
            let second = places.take_while(|k| self.monomials.order(*k) == 2);
            let measured = self.differenced(&curvature.differences);
            for place in second {
                let (parent, j) = self.monomials.parents[place];
                let (_, i) = self.monomials.parents[parent];
                rows.push(match measured.is_empty() {
                    true => self.rows(x, place..place + 1).concat(),
                    false => {
                        let both = measured[i * d + j].iter().zip(&measured[j * d + i]);
                        both.map(|(a, b)| 0.5 * (a + b)).collect()
                    }
                });
                values.push(curvature.hessian[i * d + j]);
                let size = curvature.hessian[i * d + i] * curvature.hessian[j * d + j];
                let left = curvature.share * size.abs().sqrt();
                let own = DIFFERENCED * self.noise / curvature.step;
                noise.push(rgsafemath_core::hypot_certified(
                    own * self.lengths[i] * self.lengths[j],
                    left,
                ));
            }
        } else {
            self.states[state].geometries += 1;
        }
        let far = self.lengths[self.stiffest()];
        let squares = x.iter().zip(&self.lengths);
        let squares: Vec<f64> = squares.map(|(x, l)| (x * l / far).powi(2)).collect();
        let square = squares.iter().sum();
        let along = squares.iter().zip(&self.leads);
        let leading: f64 = along.filter(|(_, leads)| **leads).map(|(x, _)| x).sum();
        let place = |k: usize| {
            let mut by = self.monomials.powers[k].iter().zip(&self.leads);
            Place {
                order: self.monomials.order(k),
                square,
                leading: match by.all(|(n, leads)| *n == 0 || *leads) {
                    true => leading,
                    false => 0.0,
                },
            }
        };
        let places: Vec<_> = (0..rows.len()).map(place).collect();
        let own = &mut self.states[state];
        own.values.extend(values);
        own.noise.extend(noise);
        own.places.extend(places);
        own.rows.extend(rows);
        self.fit(state)
    }

    /// What a Hessian from differences has at each place, as rows of the monomials. The change of
    /// the gradient over a finite step has the orders above the second one too.
    fn differenced(&self, differences: &[Difference]) -> Vec<Vec<f64>> {
        let d = self.d();
        if differences.is_empty() {
            return Vec::new();
        }
        let mut sums = vec![vec![0.0; self.sizes.len()]; d * d];
        for Difference { by, weights } in differences {
            let back: Vec<f64> = by.iter().map(|x| -x).collect();
            let [up, down] = [by, &back].map(|x| self.rows(x, 1..d + 1));
            for (i, (up, down)) in up.iter().zip(&down).enumerate() {
                for (j, weight) in weights.iter().enumerate() {
                    let sum = sums[i * d + j].iter_mut();
                    let change = up.iter().zip(down);
                    sum.zip(change)
                        .for_each(|(sum, (up, down))| *sum += 0.5 * weight * (up - down));
                }
            }
        }
        sums
    }

    fn stiffest(&self) -> usize {
        let fastest = self.fastest();
        self.frequencies
            .iter()
            .position(|w| *w == fastest)
            .unwrap_or(0)
    }

    /// Size of the coefficients of one order for `A` and `kappa`.
    fn scale(order: usize, [size, growth]: [f64; 2]) -> f64 {
        match order {
            0..=2 => HARMONIC,
            _ => size * growth.powi(order as i32 - 2) * (2.0 / factorial(order)).sqrt(),
        }
    }

    /// Variance of each number by the noise, by rounding and by the first orders that the fit does
    /// not have.
    fn variances(&self, state: &State, sizes: [f64; 2]) -> Vec<f64> {
        let fastest = self.fastest();
        let next = [ORDER + 1, HIGHER + 1].map(|above| fastest * Self::scale(above, sizes));
        let of = |(place, noise): (&Place, &f64)| {
            let part = |above: usize, square: f64| {
                let falling: f64 = (0..place.order).map(|k| (above - k) as f64).product();
                falling.powi(2) * square.powi((above - place.order) as i32)
            };
            let missing = part(ORDER + 1, place.square) - part(ORDER + 1, place.leading);
            noise.powi(2)
                + (ROUNDING * fastest).powi(2)
                + next[0].powi(2) * missing.max(0.0)
                + next[1].powi(2) * part(HIGHER + 1, place.leading)
        };
        state.places.iter().zip(&state.noise).map(of).collect()
    }

    /// The most likely sizes of the prior, and the coefficients with them.
    fn fit(&mut self, state: usize) -> Result<(), SiError> {
        self.extend_shares(state);
        let own = &self.states[state];
        let n = own.values.len();
        let likelihood = |sizes: [f64; 2]| -> Result<f64, SiError> {
            let mut matrix = vec![0.0; n * n];
            for (order, share) in own.shares.iter().enumerate() {
                let scale = Self::scale(order, sizes).powi(2);
                matrix
                    .iter_mut()
                    .zip(share)
                    .for_each(|(sum, part)| *sum += scale * part);
            }
            for (k, variance) in self.variances(own, sizes).iter().enumerate() {
                matrix[k * n + k] += variance;
            }
            let (solved, half_log) = solve_positive(&matrix, &own.values)?;
            let [size, growth] = sizes;
            let hyper = (rgsafemath_core::ln_certified(growth / 0.3) / 0.7).powi(2)
                + (rgsafemath_core::ln_certified(size / 0.5) / 0.7).powi(2);
            Ok(-0.5 * dot(&own.values, &solved) - half_log - 0.5 * hyper)
        };
        let sizes = likely_sizes(likelihood)?;
        let prior: Vec<f64> = (self.sizes.iter().enumerate())
            .map(|(k, size)| size * Self::scale(self.monomials.order(k), sizes))
            .collect();
        let deviations: Vec<f64> = self
            .variances(own, sizes)
            .iter()
            .map(|v| v.sqrt())
            .collect();
        let columns = prior.len();
        let scaled: Vec<f64> = own
            .rows
            .iter()
            .zip(&deviations)
            .flat_map(|(row, own)| row.iter().zip(&prior).map(move |(a, b)| a * b / own))
            .collect();
        let (left, singular, right) = linalg::svd_full_thin(&scaled, n, columns)?;
        let k = singular.len();
        let known: Vec<Vec<f64>> = right.chunks_exact(columns).map(<[f64]>::to_vec).collect();
        let mut mean = vec![0.0; columns];
        for (j, (value, direction)) in singular.iter().zip(&known).enumerate() {
            let data = own.values.iter().zip(&deviations).enumerate();
            let along: f64 = data.map(|(i, (v, s))| left[i * k + j] * v / s).sum();
            let along = along * value / (1.0 + value * value);
            mean.iter_mut()
                .zip(direction)
                .for_each(|(m, v)| *m += along * v);
        }
        mean.iter_mut()
            .zip(&prior)
            .for_each(|(m, prior)| *m *= prior);
        let own = &mut self.states[state];
        own.taken = singular
            .iter()
            .map(|v| 1.0 - (1.0 + v * v).sqrt().recip())
            .collect();
        (own.mean, own.prior, own.known) = (mean, prior, known);
        Ok(())
    }

    /// The sums for the numbers that came in last.
    fn extend_shares(&mut self, state: usize) {
        let own = &mut self.states[state];
        let n = own.rows.len();
        for order in 0..=HIGHER {
            let places: Vec<usize> = (0..self.sizes.len())
                .filter(|k| self.monomials.order(*k) == order)
                .collect();
            let part = |i: usize| -> Vec<f64> {
                let row = &own.rows[i];
                places.iter().map(|k| row[*k] * self.sizes[*k]).collect()
            };
            let parts: Vec<Vec<f64>> = (0..n).map(part).collect();
            let old = (own.shares[order].len() as f64).sqrt() as usize;
            let entry = |k: usize| {
                let (i, j) = (k / n, k % n);
                match i < old && j < old {
                    true => own.shares[order][i * old + j],
                    false => dot(&parts[i], &parts[j]),
                }
            };
            own.shares[order] = (0..n * n).map(entry).collect();
        }
    }

    /// The surfaces with these coefficients around the minimum of the reactant.
    fn placed(&self, coefficients: [Vec<f64>; 2], beta: f64) -> Result<Placed, SiError> {
        let states = coefficients.map(|coefficients| Fitted {
            monomials: self.monomials.clone(),
            coefficients,
        });
        let minimum = states[0].minimum()?;
        let states = states.map(|state| state.from(&minimum));
        let d = self.d();
        let [_, mut hessian] = states[0].slopes(&vec![0.0; d]);
        for i in 0..d {
            for j in 0..d {
                hessian[i * d + j] /= (self.masses[i] * self.masses[j]).sqrt();
            }
        }
        let curvatures = linalg::eigvalsh_values(&hessian, d)?;
        if !curvatures.iter().all(|curvature| *curvature > 0.0) {
            return Err(SiError::runtime(
                "the fitted surface of the reactant has no minimum",
            ));
        }
        let frequencies: Vec<f64> = curvatures.iter().map(|value| value.sqrt()).collect();
        let vibrations = frequencies.iter().map(|w| log_quantum(beta * w));
        Ok(Placed {
            log_partition: -vibrations.sum::<f64>() - beta * states[0].coefficients[0],
            fastest: FASTEST * frequencies.iter().fold(0.0_f64, |most, w| most.max(*w)),
            states,
            minimum,
        })
    }

    /// Something of the integral on these surfaces.
    fn on<T>(
        &self,
        placed: &Placed,
        beta: f64,
        coupling: f64,
        of: impl FnOnce(&RealTime<'_>) -> Result<Option<T>, Unsure>,
    ) -> Result<Option<T>, Unsure> {
        let mut constant = vec![0.0; self.sizes.len()];
        constant[0] = coupling;
        let coupling = Fitted {
            monomials: self.monomials.clone(),
            coefficients: constant,
        };
        let origin = vec![0.0; self.d()];
        let fastest = placed.fastest;
        of(&RealTime::new(
            &placed.states,
            &coupling,
            &self.masses,
            &origin,
            beta,
            fastest,
        )?)
    }

    /// The paths on the mean of the fit, on contours that are known or on new ones. An error has
    /// `ln k` in place of `ln (k Z)`.
    fn paths(
        &self,
        known: Option<&Followed>,
        beta: f64,
        coupling: f64,
    ) -> Result<Option<Paths>, Unsure> {
        let placed = self.placed(self.states.each_ref().map(|own| own.mean.clone()), beta)?;
        let found = self.on(&placed, beta, coupling, |time| match known {
            Some(followed) => Ok(time.again(followed)),
            None => time.integral(),
        });
        let found = found.map_err(|unsure| unsure.less(placed.log_partition))?;
        Ok(found.map(|integral| {
            let mut slopes = [0, 1].map(|_| vec![0.0; self.sizes.len()]);
            for node in &integral.nodes {
                let x: Vec<c64> = node
                    .x
                    .iter()
                    .zip(&placed.minimum)
                    .map(|(x, by)| *x + *by)
                    .collect();
                let values = self.monomials.values(&x);
                for (slope, value) in slopes[node.state].iter_mut().zip(values) {
                    *slope += (node.weight * value).re;
                }
            }
            Paths {
                integral,
                log_partition: placed.log_partition,
                minimum: placed.minimum,
                slopes,
            }
        }))
    }

    /// Changes of `ln k` by draws of the surfaces, on the contours of `paths`.
    fn draws(&mut self, paths: &Paths, pairs: usize, beta: f64, coupling: f64) -> Draws {
        let n = self.sizes.len();
        let random = &mut self.random;
        let numbers: Vec<[Vec<f64>; 2]> = (0..pairs)
            .map(|_| [0, 1].map(|_| (0..n).map(|_| random.normal()).collect()))
            .collect();
        let change = |numbers: &[Vec<f64>; 2], sign: f64| -> Option<f64> {
            let coefficients = [0, 1].map(|k| {
                let own = &self.states[k];
                let drawn = own.drawn(&numbers[k]);
                own.mean
                    .iter()
                    .zip(drawn)
                    .map(|(mean, by)| mean + sign * by)
                    .collect()
            });
            let placed = self.placed(coefficients, beta).ok()?;
            let again = |time: &RealTime<'_>| Ok(time.again(&paths.integral.followed));
            let found = self.on(&placed, beta, coupling, again).ok()??;
            Some(found.followed_log() - placed.log_partition - paths.log())
        };
        let changes = numbers
            .par_iter()
            .map(|own| {
                let (up, down) = rayon::join(|| change(own, 1.0), || change(own, -1.0));
                [up, down]
            })
            .collect();
        Draws { numbers, changes }
    }

    /// Covariance of the numbers that an engine gives at a geometry, with its noise.
    fn expected(&self, spreads: &[Vec<f64>]) -> Vec<f64> {
        let rounding = (ROUNDING * self.fastest()).powi(2);
        let noise = self.first_noise();
        let n = spreads.len();
        let entry = |k: usize| {
            let (i, j) = (k / n, k % n);
            let own = if i == j {
                noise[i].powi(2) + rounding
            } else {
                0.0
            };
            own + dot(&spreads[i], &spreads[j])
        };
        (0..n * n).map(entry).collect()
    }

    /// Fall of the variance of `ln k` by the energy and the gradient at a geometry.
    fn gain(&self, state: usize, x: &[f64], paths: &Paths, draws: Option<&Draws>) -> f64 {
        let own = &self.states[state];
        let spreads: Vec<Vec<f64>> = self
            .first_rows(x)
            .iter()
            .map(|row| own.spread_of(row))
            .collect();
        let with_log: Vec<f64> = match draws {
            None => {
                let slope = own.spread_of(&paths.slopes[state]);
                spreads.iter().map(|row| dot(row, &slope)).collect()
            }
            Some(draws) => {
                let pairs = || draws.numbers.iter().zip(&draws.changes);
                let odd = |change: &[Option<f64>; 2]| match change {
                    [Some(up), Some(down)] => 0.5 * (up - down),
                    _ => 0.0,
                };
                let of = |row: &Vec<f64>| -> f64 {
                    let parts = pairs().map(|(own, change)| dot(row, &own[state]) * odd(change));
                    parts.sum::<f64>() / draws.numbers.len() as f64
                };
                spreads.iter().map(of).collect()
            }
        };
        solve_positive(&self.expected(&spreads), &with_log)
            .map_or(0.0, |(solved, _)| dot(&with_log, &solved))
    }

    /// Geometries beside the hop, for coordinates that every path leaves at their minimum, as the
    /// bends of a straight molecule. Along the paths alone the surfaces say nothing about how the
    /// curvature across them changes, and the likely size of the coefficients says that it does not.
    /// Empty without such a coordinate.
    fn beside(&self, paths: &Paths, beta: f64) -> Vec<Vec<f64>> {
        let nodes = &paths.integral.nodes;
        let is_still = |k: usize| {
            let along = |node: &Node| (node.x[k] + paths.minimum[k]).norm();
            nodes.iter().map(along).fold(0.0, f64::max) < STILL
        };
        let still: Vec<bool> = (0..self.d()).map(is_still).collect();
        if !still.contains(&true) {
            return Vec::new();
        }
        let hop = paths.integral.hop.iter().zip(&paths.minimum);
        let hop: Vec<f64> = hop.map(|(x, by)| x + by).collect();
        // The width of each vibration at this temperature.
        let widths = self.frequencies.iter().map(|w| {
            rgsafemath_core::tanh_certified(0.5 * beta * w)
                .sqrt()
                .recip()
        });
        let widths: Vec<f64> = widths.collect();
        let at = |share: f64| {
            let own = hop.iter().zip(&widths).zip(&still);
            own.map(|((x, width), still)| x + if *still { share * width } else { 0.0 })
                .collect()
        };
        [1.0, 0.5, -0.5, 0.25].map(at).to_vec()
    }

    /// Real geometries next to the paths, the best one first.
    fn candidates(
        &mut self,
        paths: &Paths,
        few: bool,
        draws: Option<&Draws>,
    ) -> Vec<(usize, Vec<f64>)> {
        let mut points = Vec::new();
        for state in [0, 1] {
            let own: Vec<_> = paths
                .integral
                .nodes
                .iter()
                .filter(|n| n.state == state)
                .collect();
            for node in own.iter().step_by((own.len() / 60).max(1)) {
                for share in [0.0, 0.7, -0.7] {
                    let parts = node.x.iter().zip(&paths.minimum);
                    let x: Vec<f64> = parts.map(|(x, by)| x.re + by + share * x.im).collect();
                    points.push((state, x));
                }
            }
        }
        for k in 0..CANDIDATES.min(points.len()) {
            let other = k + (self.random.share() * (points.len() - k) as f64) as usize;
            points.swap(k, other);
        }
        points.truncate(CANDIDATES);
        let counts = [0, 1].map(|state| self.states[state].geometries);
        if few {
            let least = usize::from(counts[1] < counts[0]);
            if points.iter().any(|(state, _)| *state == least) {
                points.retain(|(state, _)| *state == least);
            }
        }
        if draws.is_some() {
            for k in 0..points.len() {
                let (state, x) = &points[k];
                let far = [0.5, 1.0, 1.5][(3.0 * self.random.share()) as usize];
                let x = x.iter().map(|x| x + far * self.random.normal()).collect();
                points.push((*state, x));
            }
        }
        let gains: Vec<f64> = points
            .par_iter()
            .map(|(state, x)| self.gain(*state, x, paths, draws))
            .collect();
        let mut both: Vec<_> = points.into_iter().zip(gains).collect();
        both.sort_by(|a, b| b.1.total_cmp(&a.1));
        both.into_iter().map(|(point, _)| point).collect()
    }

    /// Takes the first of the geometries that the engine can do, and gives its place.
    fn measure(
        &mut self,
        engine: &mut impl Engine,
        geometries: impl IntoIterator<Item = (usize, Vec<f64>)>,
    ) -> Result<usize, SiError> {
        /// Failures of an engine in a row that are no accident.
        const FAILURES: usize = 4;
        let mut failure = SiError::runtime("the fit of the surfaces has no geometry to go on");
        for (place, (state, x)) in geometries.into_iter().take(FAILURES).enumerate() {
            let (energy, gradient) = match engine.at(state, &x) {
                Ok(found) => found,
                Err(error) => {
                    failure = error;
                    continue;
                }
            };
            let own = &self.states[state];
            let rows = self.first_rows(&x);
            let numbers = std::iter::once(&energy).chain(&gradient);
            let misses: Vec<f64> = rows
                .iter()
                .zip(numbers)
                .map(|(row, value)| value - dot(row, &own.mean))
                .collect();
            let spreads: Vec<Vec<f64>> = rows.iter().map(|row| own.spread_of(row)).collect();
            let (solved, _) = solve_positive(&self.expected(&spreads), &misses)?;
            self.misses
                .push(dot(&misses, &solved) / misses.len() as f64);
            self.add(state, &x, &Measured { energy, gradient }, None)?;
            return Ok(place);
        }
        Err(failure)
    }

    fn miss(&self) -> f64 {
        let last = &self.misses[self.misses.len().saturating_sub(LAST)..];
        match last.len() {
            0 => 1.0,
            n => (last.iter().sum::<f64>() / n as f64).sqrt(),
        }
    }

    /// The rate at `beta`. `None` where the fit has no contour on which the correlation function
    /// decays, and an error with `ln k` where no contour says anything about the rate.
    pub fn rate(
        &mut self,
        engine: &mut impl Engine,
        beta: f64,
        coupling: f64,
    ) -> Result<Option<FittedRate>, Unsure> {
        let mut followed: Option<Followed> = None;
        let mut without = 0;
        // Number of the steps from the minimum that were tried.
        let mut stepped = 0;
        let mut failure = None;
        // Number of gradients when the spread was small for the first time.
        let mut held = None;
        for n in 0.. {
            let mut paths = match &followed {
                Some(known) => self.paths(Some(known), beta, coupling).ok().flatten(),
                None => None,
            };
            let is_new = paths.is_none();
            if is_new {
                match self.paths(None, beta, coupling) {
                    Ok(found) => (paths, failure) = (found, None),
                    Err(error) => failure = Some(error),
                }
            }
            let Some(mut paths) = paths else {
                (followed, without) = (None, without + 1);
                if without > WITHOUT {
                    return failure.map_or(Ok(None), Err);
                }
                // A step along each coordinate, on both surfaces and in both directions.
                let d = self.d();
                let steps = (stepped..).map(|k| {
                    let mut x = vec![0.0; d];
                    x[k / 4 % d] = if k / 2 % 2 == 0 { 1.2 } else { -1.2 };
                    (k % 2, x)
                });
                stepped += self.measure(engine, steps)? + 1;
                continue;
            };
            followed = Some(paths.integral.followed.clone());
            without = 0;
            let counts = [0, 1].map(|state| self.states[state].geometries);
            let few = counts.iter().any(|count| *count < FEWEST);
            if let Some(state) = self.states.iter().position(|state| !state.has_beside) {
                let beside = self.beside(&paths, beta);
                if !few && !beside.is_empty() {
                    self.measure(engine, beside.into_iter().map(|x| (state, x)))?;
                    self.states[state].has_beside = true;
                    continue;
                }
            }
            let variance = |state: usize| {
                let own = self.states[state].spread_of(&paths.slopes[state]);
                dot(&own, &own)
            };
            let linear = (variance(0) + variance(1)).sqrt();
            let last = n >= MOST_GRADIENTS || held.is_some_and(|held| n - held >= MORE);
            let mut draws = None;
            if last || (linear < LINEAR_ERROR && !few) {
                let own = self.draws(&paths, PAIRS, beta, coupling);
                if last || (own.spread() < SPREAD && own.lost() == 0) {
                    // The contour is chosen again on the last surfaces, and the stop picks a small
                    // spread, so the error takes new draws.
                    let chosen = (!is_new).then(|| self.paths(None, beta, coupling));
                    let new = match chosen {
                        // This round has chosen it on the same surfaces.
                        None => None,
                        Some(Ok(Some(new))) => Some(new),
                        Some(Err(error)) if last => return Err(error),
                        Some(Ok(None)) if last => {
                            let reason =
                                "the integral over real time has no contour on the last surfaces";
                            return Err(SiError::runtime(reason).into());
                        }
                        _ => {
                            let candidates = self.candidates(&paths, false, Some(&own));
                            self.measure(engine, candidates)?;
                            continue;
                        }
                    };
                    let same = new.as_ref().is_none_or(|new| {
                        (new.integral.followed).is_followed_like(&paths.integral.followed)
                            && (new.log() - paths.log()).abs() < SAME_CONTOUR
                    });
                    paths = new.unwrap_or(paths);
                    followed = Some(paths.integral.followed.clone());
                    // They take most of the time, so they wait until this round can be the last one.
                    let can_end = same && (held.is_none() || self.miss() < MISS);
                    if !last && !can_end {
                        let candidates = self.candidates(&paths, false, Some(&own));
                        self.measure(engine, candidates)?;
                        continue;
                    }
                    let again = self.draws(&paths, FINAL_PAIRS, beta, coupling);
                    let done =
                        same && again.spread() < AGAIN * SPREAD && again.lost() <= FINAL_LOST;
                    if done && held.is_none() {
                        held = Some(n);
                    }
                    if last && again.lost() == 2 * FINAL_PAIRS {
                        let reason = "no surface next to the last ones has the contour of the \
                                      integral over real time";
                        return Err(paths.integral.unsure(reason).less(paths.log_partition));
                    }
                    if last || (done && self.miss() < MISS) {
                        let own = Some(own.spread()).filter(|own| same && own.is_finite());
                        let spread = again.spread().max(own.unwrap_or(0.0));
                        let hop = paths.integral.hop.iter().zip(&paths.minimum);
                        return Ok(Some(FittedRate {
                            hop: hop.map(|(x, by)| x + by).collect(),
                            minimum: paths.minimum,
                            log_partition: paths.log_partition,
                            integral: paths.integral,
                            spread,
                            miss: self.miss(),
                            contour_is_lost: again.lost() > FINAL_LOST,
                        }));
                    }
                }
                draws = Some(own);
            }
            let candidates = self.candidates(&paths, few && n >= 3, draws.as_ref());
            self.measure(engine, candidates)?;
        }
        unreachable!("the last of the gradients gives a rate")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two polynomials as an engine, whose gradients are `off` by this from the slope along each
    /// coordinate.
    struct Known {
        states: [Fitted; 2],
        off: Vec<f64>,
        calls: usize,
    }

    impl Engine for Known {
        fn at(&mut self, state: usize, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
            self.calls += 1;
            let tensors = self.states[state].derivatives(&complex(x), 0..2);
            let gradient = tensors[1].iter().zip(&self.off);
            let gradient = gradient.map(|(value, off)| value.re + off).collect();
            Ok((tensors[0][0].re, gradient))
        }
    }

    fn polynomial(monomials: &Arc<Monomials>, terms: &[(&[u8], f64)]) -> Fitted {
        let mut coefficients = vec![0.0; monomials.powers.len()];
        for (powers, value) in terms {
            let place = monomials.powers.iter().position(|own| own == powers);
            coefficients[place.expect("the polynomial has this monomial")] = *value;
        }
        Fitted {
            monomials: monomials.clone(),
            coefficients,
        }
    }

    #[test]
    fn derivatives_are_those_of_the_polynomial() {
        let monomials = Arc::new(Monomials::new(&[true; 2]));
        // 3 x^2 y^2 - 2 x y + y^3 at (1 + i, 2)
        let own = polynomial(
            &monomials,
            &[(&[2, 2], 3.0), (&[1, 1], -2.0), (&[0, 3], 1.0)],
        );
        let (x, y) = (c64::new(1.0, 1.0), c64::new(2.0, 0.0));
        let found = own.derivatives(&[x, y], 0..5);
        let near = |found: c64, wanted: c64| assert!((found - wanted).norm() < 1e-12, "{found}");
        near(found[0][0], x * x * y * y * 3.0 - x * y * 2.0 + y * y * y);
        near(found[1][0], x * y * y * 6.0 - y * 2.0);
        near(found[2][1], x * y * 12.0 - 2.0);
        near(found[2][1], found[2][2]);
        near(found[3][3], x * 12.0);
        near(found[4][0b0110], c64::new(12.0, 0.0));
        let shifted = own.from(&[0.5, -1.0]);
        let moved = [x - 0.5, y + 1.0];
        near(shifted.derivatives(&moved, 0..1)[0][0], found[0][0]);
    }

    #[test]
    fn a_hessian_from_differences_has_the_fourth_order_too() {
        let towards = [1.0, 0.0];
        let surfaces = FittedSurfaces::new(vec![0.01; 2], vec![0.1; 2], 1e-9, &towards);
        let own = polynomial(
            &surfaces.monomials,
            &[(&[2, 0], 2.0), (&[1, 1], 0.3), (&[0, 2], 1.0)],
        );
        let curved = polynomial(
            &surfaces.monomials,
            &[
                (&[2, 0], 2.0),
                (&[1, 1], 0.3),
                (&[0, 2], 1.0),
                (&[4, 0], 5.0),
                (&[1, 3], 0.7),
            ],
        );
        // Steps of two atoms that are no steps along the coordinates.
        let differences = [[0.06_f64, 0.08_f64], [-0.08, 0.06]].map(|by| Difference {
            by: by.to_vec(),
            weights: by.map(|x| x / 0.01).to_vec(),
        });
        let mut hessian = [0.0; 4];
        for Difference { by, weights } in &differences {
            let back = by.iter().map(|x| -x).collect::<Vec<_>>();
            let [up, down] = [by, &back].map(|x| curved.slopes(x)[0].clone());
            for (k, entry) in hessian.iter_mut().enumerate() {
                *entry += 0.5 * weights[k % 2] * (up[k / 2] - down[k / 2]);
            }
        }
        let rows = surfaces.differenced(&differences);
        for (row, entry) in rows.iter().zip(hessian) {
            let found = dot(row, &curved.coefficients);
            assert!((found - entry).abs() < 1e-12, "{found} is not {entry}");
        }
        // The second derivatives are far from it.
        let second = own.slopes(&[0.0, 0.0])[1][0];
        assert!((hessian[0] - second).abs() > 0.1);
    }

    #[test]
    fn a_likely_size_on_the_edge_makes_the_grid_wider() {
        for [size, growth] in [[0.01_f64, 0.002_f64], [0.5, 0.3], [30.0, 6.0]] {
            let found = likely_sizes(|tried| {
                let away = [(tried[0] / size).ln(), (tried[1] / growth).ln()];
                Ok(-2.0 * dot(&away, &away))
            });
            let [a, b] = found.expect("the likelihood has a maximum");
            // Two less than the largest likelihood is a factor of e away.
            assert!((a / size).ln().abs() < 1.0, "{a} is far from {size}");
            assert!((b / growth).ln().abs() < 1.0, "{b} is far from {growth}");
            assert!(a * b * b >= 0.9 * size * growth * growth);
        }
        for side in [-1.0, 1.0] {
            let found = likely_sizes(|tried| Ok(side * tried[1].ln()));
            assert!(found.is_err(), "{found:?} is on the edge");
        }
    }

    /// An engine that has no energy at a coordinate above one.
    struct Partial(Known);

    impl Engine for Partial {
        fn at(&mut self, state: usize, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
            if x[0] > 1.0 {
                return Err(SiError::runtime("no convergence"));
            }
            self.0.at(state, x)
        }
    }

    #[test]
    fn the_next_geometry_takes_the_place_of_one_that_fails() {
        let monomials = Arc::new(Monomials::new(&[true]));
        let well = polynomial(&monomials, &[(&[2], 0.002)]);
        let line = polynomial(&monomials, &[(&[1], -0.01)]);
        let [_, hessian] = well.slopes(&[0.0]);
        let states = [well, line];
        let mut engine = Partial(Known {
            states,
            off: vec![0.0],
            calls: 0,
        });
        let mut surfaces = FittedSurfaces::new(vec![0.008], vec![0.2], 0.0, &[-2.0]);
        let curvature = Curvature {
            hessian,
            step: STEP,
            share: 0.0,
            differences: Vec::new(),
        };
        let reactant = (0.0, vec![0.0], curvature);
        surfaces.start(&mut engine, reactant).unwrap();
        let steps = [1.2, 1.2, -1.2, 0.5].map(|x| (0, vec![x]));
        let before = surfaces.geometries();
        assert_eq!(surfaces.measure(&mut engine, steps.clone()).unwrap(), 2);
        assert_eq!(surfaces.geometries(), before + 1);
        assert!(surfaces
            .measure(&mut engine, steps[..2].iter().cloned())
            .is_err());
    }

    #[test]
    fn a_spread_without_any_draw_is_not_zero() {
        let mut draws = Draws {
            numbers: Vec::new(),
            changes: vec![[None, None]; 4],
        };
        assert_eq!((draws.lost(), draws.spread()), (8, f64::INFINITY));
        draws.changes[1] = [Some(0.1), None];
        assert_eq!((draws.lost(), draws.spread()), (7, 0.1));
    }

    /// The second vibration gets softer along the first one, and by symmetry no path has any of it,
    /// as the bend of a straight molecule. A gradient on the paths cannot tell.
    #[test]
    fn a_vibration_that_no_path_has_is_seen_from_beside() {
        const BETA: f64 = 600.0;
        const COUPLING: f64 = 4e-4;
        const NOISE: f64 = 1e-6;
        let (mass, stiff, soft) = (1836.0, 0.0067, 0.004);
        let lengths = [stiff, soft].map(|w: f64| (2.0 * mass * w).sqrt().recip());
        let monomials = Arc::new(Monomials::new(&[true; 2]));
        let a = lengths[0];
        let well = polynomial(
            &monomials,
            &[
                (&[2, 0], 0.25 * stiff),
                (&[0, 2], 0.25 * soft),
                (&[1, 2], 0.08 * soft),
            ],
        );
        let line = polynomial(
            &monomials,
            &[
                (&[0, 0], -0.006_25),
                (&[1, 0], -0.020_13 * a),
                (&[0, 2], 0.25 * soft),
            ],
        );
        let new = || FittedSurfaces::new(vec![stiff, soft], lengths.to_vec(), NOISE, &[-3.0, 0.0]);
        let log_rate = |surfaces: &FittedSurfaces, states: [&Fitted; 2]| {
            let placed = surfaces.placed(states.map(|own| own.coefficients.clone()), BETA);
            let placed = placed.unwrap();
            let integral = surfaces.on(&placed, BETA, COUPLING, |time| time.integral());
            integral.unwrap().unwrap().log - placed.log_partition
        };
        let exact = log_rate(&new(), [&well, &line]);
        let mut apart = well.coefficients.clone();
        let bend = monomials
            .powers
            .iter()
            .position(|powers| powers[..] == [1, 2]);
        apart[bend.unwrap()] = 0.0;
        let apart = Fitted {
            monomials: monomials.clone(),
            coefficients: apart,
        };
        let without = (log_rate(&new(), [&apart, &line]) - exact).abs();
        let [_, hessian] = well.slopes(&[0.0, 0.0]);
        let mut engine = Known {
            states: [well, line],
            off: vec![0.0; 2],
            calls: 0,
        };
        let mut surfaces = new();
        let curvature = Curvature {
            hessian,
            step: STEP,
            share: 0.0,
            differences: Vec::new(),
        };
        surfaces
            .start(&mut engine, (0.0, vec![0.0; 2], curvature))
            .unwrap();
        let found = surfaces.rate(&mut engine, BETA, COUPLING).unwrap().unwrap();
        let off = (found.integral.log - found.log_partition - exact).abs();
        assert!(
            off < found.fit_error() && 2.0 * found.fit_error() < without,
            "{off} {} {without}",
            found.fit_error()
        );
        assert!(surfaces.states.iter().all(|state| state.has_beside));
        assert!(surfaces.geometries() <= 25, "{}", surfaces.geometries());
    }

    /// The bond gets wider towards the crossing, and a second vibration follows it. The forces of the
    /// engine are smooth, and in the second case off from the energies.
    #[test]
    fn the_error_of_the_fit_holds_the_rate_of_the_surfaces_themselves() {
        for off in [0.0, 5e-5] {
            holds_the_rate(off);
        }
    }

    fn holds_the_rate(off: f64) {
        const BETA: f64 = 600.0;
        const COUPLING: f64 = 4e-4;
        const NOISE: f64 = 3e-6;
        let (mass, stiff, soft) = (1836.0, 0.0067, 0.004);
        let lengths = [stiff, soft].map(|w: f64| (2.0 * mass * w).sqrt().recip());
        let monomials = Arc::new(Monomials::new(&[true; 2]));
        let [a, b] = lengths;
        let well = polynomial(
            &monomials,
            &[
                (&[2, 0], 0.25 * stiff),
                (&[3, 0], 0.041_86 * a.powi(3)),
                (&[4, 0], 0.024_09 * a.powi(4)),
                (&[0, 2], 0.25 * soft),
                (&[2, 1], 0.01 * a * a * b),
            ],
        );
        let line = polynomial(
            &monomials,
            &[
                (&[0, 0], -0.006_25),
                (&[1, 0], -0.020_13 * a),
                (&[0, 2], 0.25 * soft),
                (&[0, 1], 0.002 * b),
            ],
        );
        let exact = {
            let surfaces =
                FittedSurfaces::new(vec![stiff, soft], lengths.to_vec(), NOISE, &[-3.0, 0.0]);
            let coefficients = [&well, &line].map(|own| own.coefficients.clone());
            let placed = surfaces.placed(coefficients, BETA).unwrap();
            let integral = surfaces.on(&placed, BETA, COUPLING, |time| time.integral());
            let integral = integral.unwrap().unwrap();
            integral.log - placed.log_partition
        };
        let [_, hessian] = well.slopes(&[0.0, 0.0]);
        let mut engine = Known {
            states: [well, line],
            off: lengths.map(|length| off * length).to_vec(),
            calls: 0,
        };
        let mut surfaces =
            FittedSurfaces::new(vec![stiff, soft], lengths.to_vec(), NOISE, &[-3.0, 0.0]);
        let curvature = Curvature {
            hessian,
            step: STEP,
            share: 0.0,
            differences: Vec::new(),
        };
        let reactant = (0.0, vec![0.0; 2], curvature);
        surfaces.start(&mut engine, reactant).unwrap();
        assert_eq!(engine.calls, 9);
        assert!((surfaces.noise() - NOISE.hypot(off)).abs() < 1e-8);
        let found = surfaces.rate(&mut engine, BETA, COUPLING).unwrap().unwrap();
        let off = (found.integral.log - found.log_partition - exact).abs();
        assert!(
            off < found.fit_error() && found.fit_error() < 0.4,
            "{off} {}",
            found.fit_error()
        );
        assert_eq!(engine.calls, 9 + surfaces.geometries());
        assert!(surfaces.geometries() <= 20, "{}", surfaces.geometries());
        // The next temperature has the data of this one.
        let before = surfaces.geometries();
        surfaces.rate(&mut engine, BETA, COUPLING).unwrap().unwrap();
        assert!(surfaces.geometries() <= before + 2);
    }
}
