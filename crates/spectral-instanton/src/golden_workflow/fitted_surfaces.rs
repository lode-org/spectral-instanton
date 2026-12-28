//! Polynomials in place of the surfaces of an engine, around the minimum of the reactant.
//!
//! The rate of an inverted crossing is an integral over complex paths, see [`super::real_time`],
//! and an engine knows real geometries only. The paths stay close to the minimum of the reactant,
//! mostly nearer than the crossing point. So both surfaces are fitted there by polynomials in the
//! normal coordinates of the minimum, and the paths run on the polynomials.
//!
//! The coefficients have a normal prior, in units of the zero-point widths. That of order `p` has
//! the size `w A kappa^(p - 2) / sqrt(p!)`, and the data set `A` and `kappa`. Orders above the last
//! one count as noise that grows with the distance. The fit starts from a Hessian of each state at
//! the minimum. Every further call of the engine is one energy with its gradient, at the geometry
//! that lowers the spread of `ln k` most: first by the derivatives of `ln k` along the paths, then
//! over surfaces that are drawn from the fit. The spread over new draws, on the same contours, is the
//! error of the fit. A fit that misses its own new geometries by more than it predicts gets more of
//! them, and its error grows with the miss.

use std::ops::Range;
use std::sync::Arc;

use rgsafemath_core::{exp_certified, ln1p_certified, ln_certified, pow_certified};

use faer::c64;
use rayon::prelude::*;

use super::noise::Signs;
use super::real_time::{ComplexSurface, Followed, RealTime, TimeIntegral, Unsure};
use crate::error::SiError;
use crate::linalg;

/// Order of the polynomials. The tests with 6 have the same errors for the same number of calls.
const ORDER: usize = 4;
/// Largest number of vibrations of a molecule whose surfaces are fitted.
pub(super) const MOST_MODES: usize = 12;
/// Displacement of an atom for a Hessian from differences of gradients, in bohr.
const STEP: f64 = 0.01;
/// Error of an entry of such a Hessian, times the step, over that of a component of a force.
pub(super) const DIFFERENCED: f64 = 0.81;
/// Noise of an energy in hartree over that of a component of a force in hartree/bohr.
const ENERGY_NOISE: f64 = 0.1;
/// Rounding of the data, in quanta of the fastest vibration.
const ROUNDING: f64 = 1e-7;
/// Size of the coefficients up to the second order, in the same unit.
const HARMONIC: f64 = 20.0;
/// Values of `A` and `kappa` that are tried, and how much less likely than the best ones the data
/// may be with the largest of them.
const SIZES: [f64; 5] = [0.12, 0.25, 0.5, 1.0, 2.0];
const GROWTHS: (f64, f64, usize) = (0.04, 1.2, 14);
const LIKELY: f64 = 2.0;
/// Error of `ln k` by its derivatives along the paths where the draws start, and spread of the
/// draws that is enough.
const LINEAR_ERROR: f64 = 0.03;
const SPREAD: f64 = 0.07;
/// The spread is a random number too. New draws may have this much more than the first ones.
const AGAIN: f64 = 1.4;
/// Pairs of draws that choose a geometry, and those of the error.
const PAIRS: usize = 8;
const FINAL_PAIRS: usize = 16;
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
    fn new(d: usize) -> Self {
        let mut powers: Vec<Vec<u8>> = vec![vec![0; d]];
        let mut parents = vec![(0, 0)];
        let mut first = 0;
        for _ in 0..ORDER {
            let last = powers.len();
            for parent in first..last {
                // One way to each monomial: the coordinates come in order.
                let from = powers[parent].iter().rposition(|n| *n > 0).unwrap_or(0);
                for i in from..d {
                    let mut own = powers[parent].clone();
                    own[i] += 1;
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
    0.5 * x + ln1p_certified(-exp_certified(-x))
}

/// The data of one surface and what they say about its coefficients.
struct State {
    /// One row of the values of the monomials, or of their derivatives, for each number.
    rows: Vec<Vec<f64>>,
    values: Vec<f64>,
    noise: Vec<f64>,
    /// Order of the derivative, and squared distance from the minimum.
    places: Vec<(usize, f64)>,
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
}

/// A Hessian in the normal coordinates and the noise of its entries for unit vectors.
pub(super) struct Curvature {
    pub hessian: Vec<f64>,
    pub noise: f64,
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
            shares: vec![Vec::new(); ORDER + 1],
            mean: Vec::new(),
            prior: Vec::new(),
            known: Vec::new(),
            taken: Vec::new(),
            geometries: 0,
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
    let factor = linalg::factor_spd(matrix, right.len()).map_err(failed)?;
    let solution = linalg::solve_spd(&factor, right).map_err(failed)?;
    Ok((solution, 0.5 * factor.log_det()))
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
    /// Mean of the hop in the normal coordinates.
    pub hop: Vec<f64>,
}

impl FittedRate {
    /// Part of the error of `ln k` that comes from the fit.
    pub fn fit_error(&self) -> f64 {
        2.0 * self.spread * self.miss.max(1.0)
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
    /// Size of the coefficients without `A` and `kappa`.
    sizes: Vec<f64>,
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
        self.integral.log - self.log_partition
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
        (dot(&known, &known) / known.len() as f64).sqrt()
    }
}

impl FittedSurfaces {
    /// `noise` is that of a component of a force, `lengths` has the distance that all atoms move for
    /// one zero-point width.
    pub fn new(frequencies: Vec<f64>, lengths: Vec<f64>, noise: f64) -> Self {
        let monomials = Arc::new(Monomials::new(frequencies.len()));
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

    /// Both states at the minimum of the reactant. The Hessian of the product comes from gradients.
    pub fn start(
        &mut self,
        engine: &mut impl Engine,
        reactant: (f64, Vec<f64>, Curvature),
    ) -> Result<(), SiError> {
        let d = self.d();
        let origin = vec![0.0; d];
        let (energy, gradient, curvature) = reactant;
        self.add(0, &origin, &Measured { energy, gradient }, Some(&curvature))?;
        let (energy, gradient) = engine.at(1, &origin)?;
        let mut hessian = vec![0.0; d * d];
        for (i, length) in self.lengths.iter().enumerate() {
            let step = STEP / length;
            let mut slope = |step: f64| -> Result<Vec<f64>, SiError> {
                let mut x = origin.clone();
                x[i] = step;
                Ok(engine.at(1, &x)?.1)
            };
            for (j, (up, down)) in slope(step)?.iter().zip(slope(-step)?).enumerate() {
                let part = (up - down) / (4.0 * step);
                hessian[i * d + j] += part;
                hessian[j * d + i] += part;
            }
        }
        let curvature = Curvature {
            hessian,
            noise: DIFFERENCED * self.noise / STEP,
        };
        self.add(1, &origin, &Measured { energy, gradient }, Some(&curvature))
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
            for place in second {
                rows.extend(self.rows(x, place..place + 1));
                let (parent, j) = self.monomials.parents[place];
                let (_, i) = self.monomials.parents[parent];
                values.push(curvature.hessian[i * d + j]);
                noise.push(curvature.noise * self.lengths[i] * self.lengths[j]);
            }
        } else {
            self.states[state].geometries += 1;
        }
        let far = self.lengths[self.stiffest()];
        let square = x.iter().zip(&self.lengths);
        let square: f64 = square.map(|(x, l)| (x * l / far).powi(2)).sum();
        let orders = (0..rows.len()).map(|k| self.monomials.order(k));
        let places: Vec<_> = orders.map(|order| (order, square)).collect();
        let own = &mut self.states[state];
        own.values.extend(values);
        own.noise.extend(noise);
        own.places.extend(places);
        own.rows.extend(rows);
        self.fit(state)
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

    /// Variance of each number by the noise, by rounding and by the first order above the last one.
    fn variances(&self, state: &State, sizes: [f64; 2]) -> Vec<f64> {
        let above = ORDER + 1;
        let fastest = self.fastest();
        let next = fastest * Self::scale(above, sizes);
        let of = |((order, square), noise): (&(usize, f64), &f64)| {
            let falling: f64 = (0..*order).map(|k| (above - k) as f64).product();
            let distance = square.max(1e-30).sqrt().powi((above - order) as i32);
            noise.powi(2) + (ROUNDING * fastest).powi(2) + (next * falling * distance).powi(2)
        };
        state.places.iter().zip(&state.noise).map(of).collect()
    }

    /// The most likely sizes of the prior, and the coefficients with them.
    fn fit(&mut self, state: usize) -> Result<(), SiError> {
        self.extend_shares(state);
        let own = &self.states[state];
        let n = own.values.len();
        let (low, high, count) = GROWTHS;
        let growths =
            (0..count).map(|k| low * pow_certified(high / low, k as f64 / (count - 1) as f64));
        let tried: Vec<[f64; 2]> = growths
            .flat_map(|growth| SIZES.map(|size| [size, growth]))
            .collect();
        let likelihood = |sizes: &[f64; 2]| -> Result<f64, SiError> {
            let mut matrix = vec![0.0; n * n];
            for (order, share) in own.shares.iter().enumerate() {
                let scale = Self::scale(order, *sizes).powi(2);
                matrix
                    .iter_mut()
                    .zip(share)
                    .for_each(|(sum, part)| *sum += scale * part);
            }
            for (k, variance) in self.variances(own, *sizes).iter().enumerate() {
                matrix[k * n + k] += variance;
            }
            let trace: f64 = matrix.iter().step_by(n + 1).sum();
            matrix
                .iter_mut()
                .step_by(n + 1)
                .for_each(|v| *v += 1e-14 * trace / n as f64);
            let (solved, half_log) = solve_positive(&matrix, &own.values)?;
            let [size, growth] = sizes;
            let hyper = (ln_certified(growth / 0.3) / 0.7).powi(2)
                + (ln_certified(size / 0.5) / 0.7).powi(2);
            Ok(-0.5 * dot(&own.values, &solved) - half_log - 0.5 * hyper)
        };
        let found: Vec<f64> = tried.par_iter().map(likelihood).collect::<Result<_, _>>()?;
        let best = found.iter().fold(f64::MIN, |best, value| best.max(*value));
        let fourth = |[size, growth]: &[f64; 2]| size * growth.powi(2);
        let sizes = tried
            .iter()
            .zip(&found)
            .filter(|(_, value)| **value > best - LIKELY)
            .map(|(sizes, _)| *sizes)
            .max_by(|a, b| fourth(a).total_cmp(&fourth(b)))
            .ok_or_else(|| SiError::runtime("the surfaces of the engine have no fit"))?;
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
        for order in 0..=ORDER {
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
            Some(found.log - placed.log_partition - paths.log())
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

    /// Takes the first of the geometries that the engine can do.
    fn measure(
        &mut self,
        engine: &mut impl Engine,
        geometries: Vec<(usize, Vec<f64>)>,
    ) -> Result<(), SiError> {
        /// Failures of an engine in a row that are no accident.
        const FAILURES: usize = 4;
        let mut failure = SiError::runtime("the fit of the surfaces has no geometry to go on");
        for (state, x) in geometries.into_iter().take(FAILURES) {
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
            return self.add(state, &x, &Measured { energy, gradient }, None);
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
        let mut failure = None;
        // Number of gradients when the spread was small for the first time.
        let mut held = None;
        for n in 0.. {
            let mut paths = match &followed {
                Some(known) => self.paths(Some(known), beta, coupling).ok().flatten(),
                None => None,
            };
            if paths.is_none() {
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
                let mut x = vec![0.0; self.d()];
                x[n / 4 % self.d()] = if n / 2 % 2 == 0 { 1.2 } else { -1.2 };
                self.measure(engine, vec![(n % 2, x)])?;
                continue;
            };
            followed = Some(paths.integral.followed.clone());
            without = 0;
            let counts = [0, 1].map(|state| self.states[state].geometries);
            let few = counts.iter().any(|count| *count < FEWEST);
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
                    let new = match self.paths(None, beta, coupling) {
                        Ok(Some(new)) => new,
                        Err(error) if last => return Err(error),
                        Ok(None) if last => {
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
                    let same = (new.log() - paths.log()).abs() < SAME_CONTOUR;
                    paths = new;
                    followed = Some(paths.integral.followed.clone());
                    let again = self.draws(&paths, FINAL_PAIRS, beta, coupling);
                    let done =
                        same && again.spread() < AGAIN * SPREAD && again.lost() <= FINAL_PAIRS / 8;
                    if done && held.is_none() {
                        held = Some(n);
                    }
                    if last || (done && self.miss() < MISS) {
                        let spread = if same {
                            own.spread().max(again.spread())
                        } else {
                            again.spread()
                        };
                        let hop = paths.integral.hop.iter().zip(&paths.minimum);
                        return Ok(Some(FittedRate {
                            hop: hop.map(|(x, by)| x + by).collect(),
                            log_partition: paths.log_partition,
                            integral: paths.integral,
                            spread,
                            miss: self.miss(),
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

    /// Two polynomials as an engine.
    struct Known {
        states: [Fitted; 2],
        calls: usize,
    }

    impl Engine for Known {
        fn at(&mut self, state: usize, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
            self.calls += 1;
            let tensors = self.states[state].derivatives(&complex(x), 0..2);
            let gradient = tensors[1].iter().map(|value| value.re).collect();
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
        let monomials = Arc::new(Monomials::new(2));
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

    /// The bond gets wider towards the crossing, and a second vibration follows it.
    #[test]
    fn the_error_of_the_fit_holds_the_rate_of_the_surfaces_themselves() {
        const BETA: f64 = 600.0;
        const COUPLING: f64 = 4e-4;
        const NOISE: f64 = 3e-6;
        let (mass, stiff, soft) = (1836.0, 0.0067, 0.004);
        let lengths = [stiff, soft].map(|w: f64| (2.0 * mass * w).sqrt().recip());
        let monomials = Arc::new(Monomials::new(2));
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
            let surfaces = FittedSurfaces::new(vec![stiff, soft], lengths.to_vec(), NOISE);
            let coefficients = [&well, &line].map(|own| own.coefficients.clone());
            let placed = surfaces.placed(coefficients, BETA).unwrap();
            let integral = surfaces.on(&placed, BETA, COUPLING, |time| time.integral());
            let integral = integral.unwrap().unwrap();
            integral.log - placed.log_partition
        };
        let [_, hessian] = well.slopes(&[0.0, 0.0]);
        let mut engine = Known {
            states: [well, line],
            calls: 0,
        };
        let mut surfaces = FittedSurfaces::new(vec![stiff, soft], lengths.to_vec(), NOISE);
        let curvature = Curvature {
            hessian,
            noise: DIFFERENCED * NOISE / STEP,
        };
        let reactant = (0.0, vec![0.0; 2], curvature);
        surfaces.start(&mut engine, reactant).unwrap();
        assert_eq!(engine.calls, 5);
        let found = surfaces.rate(&mut engine, BETA, COUPLING).unwrap().unwrap();
        let off = (found.integral.log - found.log_partition - exact).abs();
        assert!(
            off < found.fit_error() && found.fit_error() < 0.4,
            "{off} {}",
            found.fit_error()
        );
        assert_eq!(engine.calls, 5 + surfaces.geometries());
        assert!(surfaces.geometries() <= 20, "{}", surfaces.geometries());
        // The next temperature has the data of this one.
        let before = surfaces.geometries();
        surfaces.rate(&mut engine, BETA, COUPLING).unwrap().unwrap();
        assert!(surfaces.geometries() <= before + 2);
    }
}
