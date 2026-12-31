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
//! The period is held as `u = 1 - (β_c/β)²`, a function of `ε`. It is `ε` over the
//! height of a symmetric Eckart barrier. `W''` at the top is half of its slope there.
//! Where that is not positive, the orbits begin at an energy below the top and not at
//! it, and there is no integral.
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
/// The energy of the orbits levels off where it grows by less than this share of its
/// growth at the top, both as powers of `β`. No polynomial follows it from there on,
/// so the orbits up to [`LAST_ABOVE_FOOT`] stay, with those at [`NEAR_TOP`].
pub(crate) const LEVEL: f64 = 0.013;
pub(crate) const LAST_ABOVE_FOOT: f64 = 1.4;
pub(crate) const NEAR_TOP: [f64; 6] = [1.02, 1.03, 1.045, 1.09, 1.16, 1.29];
/// Fewest orbits that fix the table.
pub(crate) const LEAST_ORBITS: usize = 5;
/// Largest `β/β_c` at which the second turn is still small.
pub(crate) const COLDEST: f64 = 1.5;
/// How far the energy goes on past the coldest orbit, as a multiple of
/// `1 - β_c/β` and of the energy there, and the largest `1 - β_c/β`.
const PAST: f64 = 1.15;
const PAST_DEPTH: f64 = 1.5;
const LARGEST_PAST: f64 = 0.995;
/// Degrees of `u/ε`, `h/ε` and `g` in `ε`. Three derivatives of `u` are used, and
/// a polynomial through every orbit would take them from the rounding.
const DEGREES: [usize; 3] = [4, 3, 2];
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

impl Sample {
    /// The power of `β` with which the energy grows from this orbit to `other`.
    fn growth(&self, other: &Sample) -> f64 {
        (other.depth / self.depth).ln() / (other.ratio / self.ratio).ln()
    }
}

/// Whether the energy of the orbits levels off between the coldest one of `samples`,
/// from the hottest one on, and `cold`. The path then rests at the foot of the barrier.
pub(crate) fn levels_off(samples: &[Sample], cold: &Sample) -> bool {
    let ([hottest, next, ..], Some(last)) = (samples, samples.last()) else {
        return false;
    };
    samples.len() > 2
        && cold.ratio > LAST_NEEDED
        && last.growth(cold) < LEVEL * hottest.growth(next)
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
    angle / angle.sin()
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
        Ok([whole.ln(), none.ln() + first / none, none.ln()])
    }
}

/// `u = 1 - (β_c/β)²`, `h` and `g` as functions of the energy `ε` below the top.
#[derive(Clone, Debug)]
pub(crate) struct Table {
    u: Vec<f64>,
    h: Vec<f64>,
    g: Vec<f64>,
    /// `ε` and `1 - β_c/β` of the coldest orbit.
    last: f64,
    coldest: f64,
}

impl Table {
    /// `samples` from the hottest orbit to the coldest one.
    pub fn new(samples: &[Sample], top: &Top) -> Result<Self, SiError> {
        if !samples.windows(2).all(|pair| pair[1].depth > pair[0].depth) {
            return Err(SiError::runtime(
                "a colder orbit does not have the lower energy",
            ));
        }
        let fit = |degree: usize, start: f64, values: Vec<f64>| {
            let points: Vec<(f64, f64)> = std::iter::once((0.0, start))
                .chain(samples.iter().map(|s| s.depth).zip(values))
                .collect();
            fit_polynomial(degree.min(points.len() - 1), &points, &[])
        };
        let times_depth = |c: Vec<f64>| -> Vec<f64> { std::iter::once(0.0).chain(c).collect() };
        let mut out = Self {
            u: times_depth(fit(
                DEGREES[0],
                2.0 * top.curvature,
                (samples.iter())
                    .map(|s| (1.0 - s.ratio.powi(-2)) / s.depth)
                    .collect(),
            )?),
            h: Vec::new(),
            g: Vec::new(),
            last: samples.iter().map(|s| s.depth).fold(0.0, f64::max),
            coldest: (samples.iter())
                .map(|s| 1.0 - 1.0 / s.ratio)
                .fold(0.0, f64::max),
        };
        let opening = derivative(&out.u);
        if !samples.iter().all(|s| horner(&opening, s.depth) > 0.0) {
            return Err(SiError::runtime(
                "the period does not grow from one orbit to the next colder one",
            ));
        }
        if !out.actions(out.last).iter().all(|step| step.is_finite()) {
            return Err(SiError::runtime(
                "the period has no limit before the coldest orbit",
            ));
        }
        let mut across = Vec::with_capacity(samples.len());
        for sample in samples {
            let gap = sample.ratio * sample.depth - out.action(sample.depth);
            let width = 1.0 / out.bends(sample.depth)[0];
            let gaussian = 0.5 * (2.0 * std::f64::consts::PI * width).ln();
            across.push((sample.ln_kappa - sample.ratio.ln() - gap - gaussian) / sample.depth);
        }
        out.h = times_depth(fit(DEGREES[1], top.slope, across)?);
        let left = (samples.iter())
            .map(|sample| sample.gamma - out.first_order(sample.depth))
            .collect();
        out.g = fit(DEGREES[2], top.gamma, left)?;
        Ok(out)
    }

    /// `W' = β/β_c` at `depth`. Not finite where the period has no limit.
    fn period(&self, depth: f64) -> f64 {
        (1.0 - horner(&self.u, depth)).powf(-0.5)
    }

    /// `W''`, `W'''` and `W''''` at `depth`.
    fn bends(&self, depth: f64) -> [f64; 3] {
        let beta = self.period(depth);
        let u1 = derivative(&self.u);
        let u2 = derivative(&u1);
        let (u1, u2, u3) = (
            horner(&u1, depth),
            horner(&u2, depth),
            horner(&derivative(&u2), depth),
        );
        [
            0.5 * u1 * beta.powi(3),
            0.5 * u2 * beta.powi(3) + 0.75 * u1 * u1 * beta.powi(5),
            0.5 * u3 * beta.powi(3)
                + 2.25 * u1 * u2 * beta.powi(5)
                + 1.875 * u1.powi(3) * beta.powi(7),
        ]
    }

    /// `W` at the ends of [`INTERVALS`] equal steps from the top to `end`, by
    /// Simpson's rule on each step.
    fn actions(&self, end: f64) -> Vec<f64> {
        let step = end / INTERVALS as f64;
        let mut sum = Neumaier::new();
        let mut before = self.period(0.0);
        let mut out = vec![0.0];
        for i in 0..INTERVALS {
            let after = self.period(step * (i + 1) as f64);
            let middle = self.period(step * (i as f64 + 0.5));
            sum.add(step / 6.0 * (before + 4.0 * middle + after));
            out.push(sum.total());
            before = after;
        }
        out
    }

    fn action(&self, depth: f64) -> f64 {
        self.actions(depth)[INTERVALS]
    }

    /// The first order in `ħ` of the integral about the orbit at `depth`, without
    /// `g`.
    fn first_order(&self, depth: f64) -> f64 {
        let [w2, w3, w4] = self.bends(depth);
        let h1 = derivative(&self.h);
        let (h1, h2) = (horner(&h1, depth), horner(&derivative(&h1), depth));
        (h2 + h1 * h1) / (2.0 * w2) - h1 * w3 / (2.0 * w2 * w2) - w4 / (8.0 * w2 * w2)
            + 5.0 * w3 * w3 / (24.0 * w2.powi(3))
    }

    /// Where the integral ends. Past the coldest orbit the period is a guess and
    /// can turn round.
    fn end(&self) -> f64 {
        let opening = derivative(&self.u);
        let limit = (PAST * self.coldest).min(LARGEST_PAST);
        let step = 0.002 * self.last;
        let mut end = self.last;
        while end < PAST_DEPTH * self.last
            && horner(&opening, end + step) > 0.0
            && 1.0 - 1.0 / self.period(end + step) < limit
        {
            end += step;
        }
        end
    }

    /// The rate at `ratio`. With `short` the energy ends at the coldest orbit.
    pub fn terms(
        &self,
        top: &Top,
        ratio: f64,
        own: Option<f64>,
        short: bool,
    ) -> Result<Terms, SiError> {
        let end = if short { self.last } else { self.end() };
        let mut sums = [Neumaier::new(), Neumaier::new(), Neumaier::new()];
        for (i, action) in self.actions(end).into_iter().enumerate() {
            let depth = end * i as f64 / INTERVALS as f64;
            let share = match i {
                0 | INTERVALS => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            let known = depth.min(self.last);
            let weight = share * (ratio * depth - action + horner(&self.h, known)).exp();
            let g = horner(&self.g, known);
            for (sum, factor) in sums.iter_mut().zip([1.0, g.exp(), g]) {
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

    const G: f64 = 0.2;

    /// Orbits of the action with `u` as given, without anything across them and with
    /// `g = 0.2`, and the barrier top that belongs to them.
    fn made_of(u: &[f64]) -> (Vec<Sample>, Top) {
        let shape = Table {
            u: u.to_vec(),
            h: vec![0.0],
            g: vec![G],
            last: 0.0,
            coldest: 0.0,
        };
        let samples = (ORBITS.iter())
            .map(|&ratio| {
                // `u` rises between its lowest point and the energy looked for.
                let (mut low, mut high) = (0.0, 100.0);
                while high - low > 1e-13 * high {
                    let middle = 0.5 * (low + high);
                    if horner(u, middle) < 1.0 - ratio.powi(-2) {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                let width = 1.0 / shape.bends(high)[0];
                let gap = ratio * high - shape.action(high);
                Sample {
                    ratio,
                    depth: high,
                    ln_kappa: ratio.ln() + gap + 0.5 * (2.0 * std::f64::consts::PI * width).ln(),
                    gamma: G + shape.first_order(high),
                }
            })
            .collect();
        let top = Top {
            curvature: 0.5 * u[1],
            slope: 0.0,
            gamma: G,
            poles: vec![0.0; 4],
        };
        (samples, top)
    }

    /// The symmetric Eckart barrier has `W = 2V (1 - √E)` and one constant `g`.
    #[test]
    fn a_table_gives_back_its_orbits_and_the_end_of_the_integral() {
        let height = 9.0;
        let (samples, top) = made_of(&[0.0, 1.0 / height]);
        for sample in &samples {
            let energy = sample.ratio.powi(-2);
            assert!((sample.depth - height * (1.0 - energy)).abs() < 1e-9);
            // `dε/dβ = 2V/β³`.
            let width = 2.0 * height / sample.ratio.powi(3);
            let gap = sample.ratio * sample.depth - 2.0 * height * (1.0 - energy.sqrt());
            let known = sample.ratio.ln() + gap + 0.5 * (2.0 * std::f64::consts::PI * width).ln();
            assert!((sample.ln_kappa - known).abs() < 1e-9);
            assert!((sample.gamma - G).abs() < 1e-9);
        }
        let table = Table::new(&samples, &top).unwrap();
        for depth in [0.0, 2.0, 7.0] {
            assert!(horner(&table.h, depth).abs() < 1e-9, "h {depth}");
            assert!((horner(&table.g, depth) - G).abs() < 1e-9, "g {depth}");
        }
        // Far above the crossover the integral is its end.
        let terms = table.terms(&top, 0.2, Some(0.0), false).unwrap();
        let first = 1.0 - top.curvature / 0.8_f64.powi(2);
        assert!((terms.orbits / (0.2 / 0.8 * first) - 1.0).abs() < 0.03);
    }

    /// Next to a foot the energy levels off and the period grows without limit.
    #[test]
    fn a_foot_gives_back_its_orbits() {
        let u = [0.0, 0.1, 0.0, 0.0, 0.0, 2.6e-4];
        let (samples, top) = made_of(&u);
        let table = Table::new(&samples, &top).unwrap();
        for sample in &samples {
            let depth = sample.depth;
            assert!((horner(&table.u, depth) - horner(&u, depth)).abs() < 1e-8);
            assert!(horner(&table.h, depth).abs() < 1e-6, "h {depth}");
            assert!((horner(&table.g, depth) - G).abs() < 1e-5, "g {depth}");
        }
        let terms = table.terms(&top, 1.3, None, false).unwrap();
        assert!((terms.orbits_whole / terms.orbits - G.exp()).abs() < 1e-5);
    }

    #[test]
    fn only_a_foot_levels_the_energy_off() {
        let coldest = |u: &[f64]| {
            let (samples, _) = made_of(u);
            let (known, cold) = samples.split_at(5);
            levels_off(known, &cold[0])
        };
        // An Eckart barrier, and one whose energy has an end.
        let mut steep = [0.0; 25];
        (steep[1], steep[24]) = (0.1, 3e-8);
        assert!(!coldest(&[0.0, 0.1]));
        assert!(coldest(&steep));
        let (samples, _) = made_of(&[0.0, 0.1]);
        assert!(!levels_off(&samples[..2], &samples[7]));
        // Above the crossover range every barrier is taken as it is.
        let flat = Sample {
            depth: samples[3].depth,
            ..samples[4]
        };
        assert!(flat.ratio < LAST_NEEDED && !levels_off(&samples[..4], &flat));
    }

    #[test]
    fn the_bends_of_the_action_are_its_derivatives() {
        let table = Table {
            u: vec![0.0, 0.1, -0.02, 0.003],
            h: vec![0.0],
            g: vec![0.0],
            last: 0.0,
            coldest: 0.0,
        };
        let (at, step) = (3.0, 1e-3);
        let [far, near] = [2.0, 1.0].map(|n| {
            let [low, high] = [at - n * step, at + n * step];
            (
                table.bends(low),
                table.bends(high),
                table.period(high) - table.period(low),
            )
        });
        let slope = |far: f64, near: f64| (8.0 * near - far) / (12.0 * step);
        let [w2, w3, w4] = table.bends(at);
        assert!((slope(far.2, near.2) - w2).abs() < 1e-8);
        for (order, known) in [(0, w3), (1, w4)] {
            let found = slope(far.1[order] - far.0[order], near.1[order] - near.0[order]);
            assert!((found - known).abs() < 1e-8, "{found} {known}");
        }
    }

    #[test]
    fn orbits_that_fix_no_energy_are_refused() {
        let (samples, top) = made_of(&[0.0, 0.1]);
        let refused = |samples: &[Sample]| Table::new(samples, &top).unwrap_err().to_string();
        let mut other = samples.clone();
        other[3].depth = other[2].depth;
        assert!(refused(&other).contains("lower energy"));
        // The coldest orbit far below the others.
        let mut other = samples;
        other[7].depth = 80.0;
        let reason = refused(&other);
        assert!(reason.contains("period"), "{reason}");
    }
}
