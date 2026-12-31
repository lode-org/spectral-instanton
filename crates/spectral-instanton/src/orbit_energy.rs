//! The rate through the crossover to first order in `ħ`, as one integral over
//! the energy of the orbits.
//!
//! An orbit of energy `V - ε` below the barrier top `V` has the action `W(ε)`
//! and the period `W'(ε)`. With `β_c = 1`, one closed path at a time gives
//!
//! ```text
//! κ = β ∫₀ dε e^{βε - W(ε) + h(ε) + g(ε)}
//!     + πρ/sin(πρ) (1 + Γ_top) - ρ/(1-ρ) (1 + Γ_end),    ρ = β/β_c.
//! ```
//!
//! `h` holds the vibrations across the orbit at the lowest order and `g` the
//! first order in `ħ` at a fixed energy. Below the crossover the integral is
//! the orbit with its own first order `Γ`, by which `h` and `g` are read off
//! orbits at a few temperatures. Above it the integral is `ρ/(1-ρ) (1 + Γ_end)`
//! from its end at `ε = 0`, and the barrier top with its `Γ_top` is left. `W`,
//! `h` and `g` are smooth at `ε = 0`, where no orbit exists, so that one table
//! holds on both sides. The poles of `Γ_top` at `ρ = 1` give `W''`, `h'` and `g`
//! there, and are those of `Γ_end`.
//!
//! The path that goes round twice is in `πρ/sin(πρ)` only, whose next pole is at
//! `ρ = 2`. See `docs/derivations/anharmonic-rate.md`.

use rgsafemath_core::Neumaier;

use crate::error::SiError;
use crate::uniform_crossover::regular_csc;
use crate::uniform_rate::{derivative, fit_polynomial, horner};

/// `β/β_c` of the barrier tops from which the poles are read.
pub(crate) const TOPS: [f64; 8] = [0.55, 0.66, 0.78, 0.9, 1.1, 1.22, 1.36, 1.5];
/// `β/β_c` of the orbits.
pub(crate) const ORBITS: [f64; 8] = [1.06, 1.12, 1.22, 1.36, 1.55, 1.8, 2.15, 2.7];
/// Orbits past this one only show how the energy goes on below the rows. The first
/// order of such an orbit says nothing where it is above [`LARGEST_FIRST`], and
/// neither does that of a colder one. The orbits at [`CLOSER`] take their place.
pub(crate) const LAST_NEEDED: f64 = 1.6;
pub(crate) const LARGEST_FIRST: f64 = 1.0;
pub(crate) const CLOSER: [f64; 3] = [1.16, 1.29, 1.45];
/// Fewest orbits that fix the table.
pub(crate) const LEAST_ORBITS: usize = 5;
/// Largest `β/β_c` at which the second turn is still small.
pub(crate) const COLDEST: f64 = 1.5;
/// How far the energy goes on past the coldest orbit, as a multiple of
/// `1 - β_c/β` there.
const PAST: f64 = 1.15;
/// Degrees of `ε/z`, `h/z` and `g` in `z`. Three derivatives of `ε` are used, and
/// a polynomial through every orbit would take them from the rounding.
const DEGREES: [usize; 3] = [5, 4, 3];
/// Intervals of Simpson's rule.
const INTERVALS: usize = 2000;

/// One orbit: `β/β_c`, its energy below the barrier times `β_c`, its `ln κ` and
/// `Γ`, less that of the reactants at the same temperature.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sample {
    pub ratio: f64,
    pub depth: f64,
    pub ln_kappa: f64,
    pub gamma: f64,
}

/// What the barrier top gives at the crossover.
#[derive(Clone, Debug)]
pub(crate) struct Top {
    /// `W''`, `h'` and `g` at `ε = 0`.
    curvature: f64,
    slope: f64,
    gamma: f64,
    /// `πρ/sin(πρ) Γ_top (1-ρ)³` as a polynomial in `1 - ρ`.
    poles: Vec<f64>,
}

impl Top {
    /// From `Γ_top` at [`TOPS`].
    pub fn new(gammas: &[f64]) -> Result<Self, SiError> {
        let mut points = Vec::with_capacity(gammas.len());
        for (ratio, gamma) in TOPS.iter().zip(gammas) {
            let away = 1.0 - ratio;
            points.push((away, flux(*ratio) * gamma * away.powi(3)));
        }
        let poles = through(&points);
        let curvature = -poles[0];
        let slope = poles[1] - curvature;
        if !(curvature > 0.0) {
            return Err(SiError::runtime(
                "the action of the orbits next to the barrier top is not convex",
            ));
        }
        Ok(Self {
            curvature,
            slope,
            gamma: poles[2] + slope,
            poles,
        })
    }

    pub fn needs_own(ratio: f64) -> bool {
        ratio < TOPS[0]
    }

    /// What the integral leaves of the barrier top, without and with the first
    /// order. `own` is `Γ_top` at `ratio` where the poles are far.
    fn rest(&self, ratio: f64, own: Option<f64>) -> Result<(f64, f64), SiError> {
        let away = 1.0 - ratio;
        let none = -ratio * regular_csc(-away)?.value;
        let first = match own {
            Some(own) => {
                let end = self.gamma + self.slope / away - self.curvature / (away * away);
                flux(ratio) * own - ratio / away * end
            }
            None => horner(&self.poles[3..], away) + self.gamma,
        };
        Ok((none, first))
    }
}

/// `πρ/sin(πρ)`.
fn flux(ratio: f64) -> f64 {
    let angle = std::f64::consts::PI * ratio;
    angle / rgsafemath_core::sin_certified(angle)
}

/// The rate at one temperature.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Terms {
    /// The integral without `g`, with `e^g`, and with `g` as a factor.
    pub orbits: f64,
    pub orbits_whole: f64,
    orbits_first: f64,
    top: f64,
    /// What the barrier top adds to first order.
    pub top_first: f64,
}

impl Terms {
    /// `ln κ` with `e^g`, with `g` to first order only, and without it.
    pub fn ln_kappa(&self) -> Result<[f64; 3], SiError> {
        let none = self.orbits + self.top;
        let whole = self.orbits_whole + self.top + self.top_first;
        if !(none > 0.0 && whole > 0.0 && whole.is_finite()) {
            return Err(SiError::runtime(
                "the rate through the crossover is not positive",
            ));
        }
        let first = self.orbits_first + self.top_first;
        Ok([
            rgsafemath_core::ln_certified(whole),
            rgsafemath_core::ln_certified(none) + first / none,
            rgsafemath_core::ln_certified(none),
        ])
    }
}

/// `W`, `h` and `g` as functions of `z = 1 - β_c/β`, with `β` that of the
/// orbit.
#[derive(Clone, Debug)]
pub(crate) struct Table {
    depth: Vec<f64>,
    h: Vec<f64>,
    g: Vec<f64>,
    last: f64,
}

impl Table {
    pub fn new(samples: &[Sample], top: &Top) -> Result<Self, SiError> {
        let at = |sample: &Sample| 1.0 - 1.0 / sample.ratio;
        let fit = |degree: usize, start: f64, values: Vec<f64>| {
            let points: Vec<(f64, f64)> = std::iter::once((0.0, start))
                .chain(samples.iter().map(at).zip(values))
                .collect();
            fit_polynomial(degree.min(points.len() - 1), &points, &[])
        };
        let times_z = |c: Vec<f64>| -> Vec<f64> { std::iter::once(0.0).chain(c).collect() };
        let start = 1.0 / top.curvature;
        let mut out = Self {
            depth: times_z(fit(
                DEGREES[0],
                start,
                samples.iter().map(|s| s.depth / at(s)).collect(),
            )?),
            h: Vec::new(),
            g: Vec::new(),
            last: samples.iter().map(at).fold(0.0, f64::max),
        };
        let opening = derivative(&out.depth);
        let action = Action::new(&opening);
        let mut across = Vec::with_capacity(samples.len());
        for sample in samples {
            let z = at(sample);
            // `dε/dβ`, the inverse of `W''`.
            let width = horner(&opening, z) * (1.0 - z).powi(2);
            if !(width > 0.0) {
                return Err(SiError::runtime(
                    "the energy of the orbits does not fall with the temperature",
                ));
            }
            let gap = sample.ratio * horner(&out.depth, z) - action.at(z);
            let gaussian = 0.5 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * width);
            across.push(
                (sample.ln_kappa - rgsafemath_core::ln_certified(sample.ratio) - gap - gaussian)
                    / z,
            );
        }
        out.h = times_z(fit(DEGREES[1], top.slope * start, across)?);
        let left = (samples.iter())
            .map(|sample| sample.gamma - out.first_order(at(sample)))
            .collect();
        out.g = fit(DEGREES[2], top.gamma, left)?;
        Ok(out)
    }

    /// The first order in `ħ` of the integral about the orbit at `z`, without
    /// `g`.
    fn first_order(&self, z: f64) -> f64 {
        // Derivatives of the energy and of `h` by `z`.
        let e1 = derivative(&self.depth);
        let e2 = derivative(&e1);
        let (rise, bend, third) = (
            1.0 / horner(&e1, z),
            horner(&e2, z),
            horner(&derivative(&e2), z),
        );
        let h1 = derivative(&self.h);
        let (h1, h2) = (horner(&h1, z), horner(&derivative(&h1), z));
        let beta = 1.0 / (1.0 - z);
        let period = [beta.powi(2), 2.0 * beta.powi(3), 6.0 * beta.powi(4)];
        // The same by the energy: `W''`, `W'''`, `W''''`, `h'` and `h''`.
        let w2 = period[0] * rise;
        let w3 = period[1] * rise.powi(2) - period[0] * bend * rise.powi(3);
        let w4 = period[2] * rise.powi(3) - 3.0 * period[1] * bend * rise.powi(4)
            + period[0] * (3.0 * bend * bend * rise.powi(5) - third * rise.powi(4));
        let (h1, h2) = (h1 * rise, h2 * rise.powi(2) - h1 * bend * rise.powi(3));
        (h2 + h1 * h1) / (2.0 * w2) - h1 * w3 / (2.0 * w2 * w2) - w4 / (8.0 * w2 * w2)
            + 5.0 * w3 * w3 / (24.0 * w2.powi(3))
    }

    /// The rate at `ratio`. With `short` the energy ends at the coldest orbit.
    pub fn terms(
        &self,
        top: &Top,
        ratio: f64,
        own: Option<f64>,
        short: bool,
    ) -> Result<Terms, SiError> {
        let opening = derivative(&self.depth);
        let action = Action::new(&opening);
        let mut end = if short { self.last } else { PAST * self.last };
        // Past the coldest orbit the energy is a guess and can turn round.
        while !short && horner(&opening, end) <= 0.0 && end > self.last {
            end -= 0.01 * self.last;
        }
        let mut sums = [Neumaier::new(), Neumaier::new(), Neumaier::new()];
        for i in 0..=INTERVALS {
            let z = end * i as f64 / INTERVALS as f64;
            let share = match i {
                0 | INTERVALS => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            let known = z.min(self.last);
            let exponent = ratio * horner(&self.depth, z) - action.at(z) + horner(&self.h, known);
            let weight = share * horner(&opening, z) * rgsafemath_core::exp_certified(exponent);
            let g = horner(&self.g, known);
            for (sum, factor) in sums
                .iter_mut()
                .zip([1.0, rgsafemath_core::exp_certified(g), g])
            {
                sum.add(weight * factor);
            }
        }
        let scale = ratio * end / (3 * INTERVALS) as f64;
        let [orbits, orbits_whole, orbits_first] = sums.map(|sum| scale * sum.total());
        let (top, top_first) = top.rest(ratio, own)?;
        Ok(Terms {
            orbits,
            orbits_whole,
            orbits_first,
            top,
            top_first,
        })
    }
}

/// `W(z) = ∫₀ ε'(z)/(1-z) dz` in closed form.
struct Action {
    whole: Vec<f64>,
    log: f64,
}

impl Action {
    fn new(opening: &[f64]) -> Self {
        // `ε' = q(z) (1-z) + r` with `r = ε'(1)`.
        let log: f64 = opening.iter().sum();
        let mut whole = vec![0.0];
        let mut left = log;
        for (k, c) in opening.iter().enumerate().take(opening.len() - 1) {
            left -= c;
            whole.push(-left / (k + 1) as f64);
        }
        Self { whole, log }
    }

    fn at(&self, z: f64) -> f64 {
        horner(&self.whole, z) - self.log * rgsafemath_core::ln1p_certified(-z)
    }
}

/// The polynomial through `points`, lowest order first.
fn through(points: &[(f64, f64)]) -> Vec<f64> {
    let mut slopes: Vec<f64> = points.iter().map(|p| p.1).collect();
    for order in 1..points.len() {
        for i in (order..points.len()).rev() {
            slopes[i] = (slopes[i] - slopes[i - 1]) / (points[i].0 - points[i - order].0);
        }
    }
    let mut out = vec![0.0; points.len()];
    for (slope, (x, _)) in slopes.iter().zip(points).rev() {
        for k in (1..out.len()).rev() {
            out[k] = out[k - 1] - x * out[k];
        }
        out[0] = slope - x * out[0];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The symmetric Eckart barrier has `W = c (1 - √E)` and one constant `g`.
    #[test]
    fn a_table_gives_back_its_orbits_and_the_end_of_the_integral() {
        let height = 9.0;
        let samples: Vec<Sample> = (ORBITS.iter())
            .map(|&ratio| {
                let energy = 1.0 / (ratio * ratio);
                let depth = height * (1.0 - energy);
                let gap = ratio * depth - 2.0 * height * (1.0 - energy.sqrt());
                // `dε/dβ = 2V/β³`.
                let width = 2.0 * height / ratio.powi(3);
                let ln_kappa = ratio.ln() + gap + 0.5 * (2.0 * std::f64::consts::PI * width).ln();
                Sample {
                    ratio,
                    depth,
                    ln_kappa,
                    gamma: 0.2,
                }
            })
            .collect();
        let top = Top {
            curvature: 0.5 / height,
            slope: 0.0,
            gamma: 0.2,
            poles: vec![0.0; 4],
        };
        let table = Table::new(&samples, &top).unwrap();
        for z in [0.0, 0.2, 0.5] {
            assert!(horner(&table.h, z).abs() < 1e-9, "h {z}");
            assert!((horner(&table.g, z) - 0.2).abs() < 1e-9, "g {z}");
        }
        // Far above the crossover the integral is its end.
        let terms = table.terms(&top, 0.2, Some(0.0), false).unwrap();
        let first = 1.0 - top.curvature / 0.8_f64.powi(2);
        assert!((terms.orbits / (0.2 / 0.8 * first) - 1.0).abs() < 0.03);
    }
}
