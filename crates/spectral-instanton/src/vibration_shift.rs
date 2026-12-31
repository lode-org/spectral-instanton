//! What the vibrations of a geometry at rest do to `ln Q` beyond their parabolas.
//!
//! First order in `ħ` holds the third and fourth derivatives of all of them
//! together: with the propagator `g_i(τ)` of a vibration and `G_i = g_i(0)`,
//!
//! ```text
//! F = −β/8 Σ_ij V_iijj G_i G_j + β/8 Σ_i (Σ_j V_ijj G_j)²/ω_i²
//!     + β/12 Σ_ijk V_ijk² ∫ g_i g_j g_k dτ .
//! ```
//!
//! A vibration far from its parabola needs more than that. [`Line`] has the exact
//! levels in the potential along its own straight line, and the difference to the
//! part of `F` that belongs to this vibration alone is what the higher orders do.
//!
//! The derivatives are differences of Hessian-vector products beside the geometry,
//! `m(m + 2)` for `m` vibrations. In a pair of equal vibrations the two directions
//! are arbitrary. `F` does not depend on them, and the levels do: in H + CH4 by
//! at most 0.01.

use crate::error::SiError;
use crate::linalg;
use crate::pes::{Pes, Phase};

/// Distance of the products from the geometry, in widths `1/√ω`.
const STEP: f64 = 0.12;
/// The longest of these steps. Noise of the products makes them longer, and then a step
/// twice as long shows the error.
const LONGEST: f64 = 0.5;
/// What the noise of the products may do to `F` before the steps grow.
const NOISE: f64 = 0.01;
/// Distance of the energies along a line, in widths.
const SPACING: f64 = 0.5;
/// Energy in quanta where a line ends, and the largest number of its points on a side.
const TOP: f64 = 12.0;
const FARTHEST: usize = 16;
/// Points on a side, five widths, that show how far the potential rises.
const REACH: usize = 10;
/// Quanta above which the potential along a line is cut, and the wall beyond its ends.
const CUT: f64 = 60.0;
const WALL: f64 = 40.0;
const GRID: usize = 300;

/// The vibrations of one geometry with their derivatives.
#[derive(Clone, Debug)]
pub(crate) struct Vibrations {
    pub omega: Vec<f64>,
    /// Short steps first, and those twice as long on a noisy surface.
    sets: Vec<Derivatives>,
    /// Levels of the vibrations that are stiff enough to need them.
    pub lines: Vec<Option<Line>>,
}

/// Third derivatives `V_ijk` and the fourth ones `V_iijj`, in mass-weighted vibrations.
#[derive(Clone, Debug)]
struct Derivatives {
    cubic: Vec<f64>,
    quartic: Vec<f64>,
    /// Size of the noise in each of `quartic`.
    noise: Vec<f64>,
}

/// How [`Vibrations::new`] takes its points.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sampling {
    /// Frequency above which a vibration gets its levels.
    pub softest_line: f64,
    /// Largest `β` that the derivatives serve.
    pub coldest: f64,
    /// From [`noise_of_products`].
    pub noise: Option<f64>,
}

/// Error of a product over the difference of the two products of an engine. With `n(h)` for
/// the noise of a central difference, of size `s / (√2 h)`, a product has
/// `(4 n(h) − n(2h)) / 3` and the difference `(5 n(h) − n(2h) − 4 n(h/2)) / 3`.
const PRODUCT_SHARE: f64 = 0.4267;

/// Typical error of one component of a product along a direction of length one. `None`
/// where the surface has noise of unknown size.
pub(crate) fn noise_of_products<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    modes: &[(f64, &[f64])],
) -> Result<Option<f64>, SiError> {
    let (mut sum, mut count) = (0.0, 0);
    for (_, mode) in modes {
        let (_, unit) = direction(mode, masses);
        let again = match pes.independent_product(x, &unit) {
            Ok(Some(again)) => again,
            Ok(None) => return Ok(Some(0.0)),
            Err(_) => return Ok(None),
        };
        let product = pes.product(x, &unit)?;
        sum += (product.iter().zip(&again))
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>();
        count += product.len();
    }
    let size = PRODUCT_SHARE * (sum / count.max(1) as f64).sqrt();
    Ok(Some(size).filter(|size| size.is_finite()))
}

/// Length of the step of the atoms for one unit of a mass-weighted `mode`, and its
/// direction.
fn direction(mode: &[f64], masses: &[f64]) -> (f64, Vec<f64>) {
    let mut away: Vec<f64> = mode
        .iter()
        .zip(masses)
        .map(|(v, mass)| v / mass.sqrt())
        .collect();
    let length = away.iter().map(|part| part * part).sum::<f64>().sqrt();
    away.iter_mut().for_each(|part| *part /= length);
    (length, away)
}

/// A vibration on its own straight line.
#[derive(Clone, Debug)]
pub(crate) struct Line {
    /// Above the energy of the geometry, in quanta.
    levels: Vec<f64>,
    /// How far the potential rises within five widths, in quanta, on the side where it
    /// rises less.
    pub top: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `(1/2ω) coth(βω/2)`.
fn at_once(omega: f64, beta: f64) -> f64 {
    1.0 / (2.0 * omega * (0.5 * beta * omega).tanh())
}

/// `∫₀^β g_a g_b g_c dτ`.
fn three_lines([a, b, c]: [f64; 3], beta: f64) -> f64 {
    let whole = a + b + c;
    let mut sum = 0.0;
    for along in [1.0, -1.0] {
        for across in [1.0, -1.0] {
            let rate = (a + along * b + across * c).abs();
            let area = if rate * beta < 1.0e-8 {
                beta
            } else {
                -(-rate * beta).exp_m1() / rate
            };
            sum += 0.25 * area * (0.5 * (rate - whole) * beta).exp();
        }
    }
    let ends: f64 = [a, b, c]
        .iter()
        .map(|omega| -(-omega * beta).exp_m1() * omega)
        .product();
    sum / ends
}

/// First order of one vibration alone.
pub(crate) fn own_first_order(omega: f64, cubic: f64, quartic: f64, beta: f64) -> f64 {
    let g = at_once(omega, beta);
    let push = cubic * g / omega;
    beta * (-quartic * g * g / 8.0
        + push * push / 8.0
        + cubic * cubic * three_lines([omega; 3], beta) / 12.0)
}

/// The same of a degenerate pair with `c r³ cos 3φ/6 + q r⁴/24` in its plane. The cubic
/// term pushes neither of the two.
pub(crate) fn pair_first_order(omega: f64, cubic: f64, quartic: f64, beta: f64) -> f64 {
    let g = at_once(omega, beta);
    beta * (-quartic * g * g / 3.0 + cubic * cubic * three_lines([omega; 3], beta) / 3.0)
}

impl Derivatives {
    fn cubic(&self, i: usize, j: usize, k: usize) -> f64 {
        let m = self.quartic.len().isqrt();
        self.cubic[(i * m + j) * m + k]
    }

    fn own(&self, i: usize) -> [f64; 2] {
        let m = self.quartic.len().isqrt();
        [self.cubic(i, i, i), self.quartic[i * m + i]]
    }
}

impl Vibrations {
    /// `modes` are the curvature and the mass-weighted direction of each vibration at
    /// `x`.
    pub fn new<P: Pes>(
        pes: &mut P,
        x: &[f64],
        masses: &[f64],
        modes: &[(f64, &[f64])],
        how: Sampling,
    ) -> Result<Self, SiError> {
        pes.set_phase(Phase::Saddle);
        let mut out = Self {
            omega: modes.iter().map(|(value, _)| value.sqrt()).collect(),
            sets: Vec::new(),
            lines: Vec::new(),
        };
        if modes.is_empty() {
            return Ok(out);
        }
        if out.omega.iter().any(|omega| !(*omega > 0.0)) {
            return Err(SiError::runtime("a vibration has no positive curvature"));
        }
        let away: Vec<(f64, Vec<f64>)> = modes
            .iter()
            .map(|(_, mode)| direction(mode, masses))
            .collect();
        let still: Vec<f64> = (away.iter())
            .map(|(length, unit)| Ok(length * length * dot(&pes.product(x, unit)?, unit)))
            .collect::<Result<_, SiError>>()?;
        let noise = how.noise.unwrap_or(0.0);
        let of_step = out.noise_of_first_order(&away, how.coldest, noise, STEP);
        let longer = match how.noise {
            Some(_) => (of_step / NOISE).sqrt().clamp(1.0, LONGEST / STEP),
            None => LONGEST / STEP,
        };
        let steps = [longer * STEP, 2.0 * longer * STEP];
        let taken = if longer > 1.0 { 2 } else { 1 };
        for step in &steps[..taken] {
            let set = out.derivatives(pes, x, &away, &still, *step, noise)?;
            out.sets.push(set);
        }
        let start = pes.settled(x)?.0;
        for (omega, (length, unit)) in out.omega.iter().zip(&away) {
            let line = (*omega > how.softest_line)
                .then(|| Line::new(pes, x, unit, *length, *omega, start))
                .transpose()?;
            out.lines.push(line);
        }
        Ok(out)
    }

    /// Error of `V_iijj` where the products have this `noise`: three of them count, one
    /// of them twice.
    fn noise_of(&self, i: usize, length: f64, noise: f64, step: f64) -> f64 {
        6.0_f64.sqrt() * noise * length * length * self.omega[i] / (step * step)
    }

    fn noise_of_first_order(
        &self,
        away: &[(f64, Vec<f64>)],
        beta: f64,
        noise: f64,
        step: f64,
    ) -> f64 {
        let m = away.len();
        let of = |(i, j): (usize, usize)| self.noise_of(i.min(j), away[i.max(j)].0, noise, step);
        let all: Vec<f64> = (0..m * m).map(|at| of((at / m, at % m))).collect();
        self.spread(&all, beta, &vec![1.0; m])
    }

    /// What independent errors of the fourth derivatives do to `F`.
    fn spread(&self, noise: &[f64], beta: f64, weights: &[f64]) -> f64 {
        let m = self.omega.len();
        let g: Vec<f64> = (self.omega.iter().zip(weights))
            .map(|(omega, weight)| weight * at_once(*omega, beta))
            .collect();
        let mut sum = 0.0;
        for i in 0..m {
            for j in i..m {
                let times = if i == j { 1.0 } else { 2.0 };
                sum += (times * noise[i * m + j] * g[i] * g[j]).powi(2);
            }
        }
        beta / 8.0 * sum.sqrt()
    }

    /// Differences of products with every vibration on both sides along each one. A
    /// derivative with more than one place for the shift is taken once, along the
    /// first of them. `still` are the curvatures at `x`.
    fn derivatives<P: Pes>(
        &self,
        pes: &mut P,
        x: &[f64],
        away: &[(f64, Vec<f64>)],
        still: &[f64],
        step: f64,
        noise: f64,
    ) -> Result<Derivatives, SiError> {
        let m = away.len();
        let moved = |i: usize, sign: f64| -> Vec<f64> {
            let (length, unit) = &away[i];
            let q = sign * step * length / self.omega[i].sqrt();
            x.iter().zip(unit).map(|(x, u)| x + q * u).collect()
        };
        let sides = [1.0, -1.0];
        pes.expect_products(&mut (0..m).flat_map(|i| {
            let points = sides.map(|sign| moved(i, sign));
            (points.into_iter())
                .flat_map(move |point| (i..m).map(move |j| (point.clone(), away[j].1.clone())))
        }));
        let mut set = Derivatives {
            cubic: vec![0.0; m * m * m],
            quartic: vec![0.0; m * m],
            noise: vec![0.0; m * m],
        };
        for i in 0..m {
            let q = step / self.omega[i].sqrt();
            let mut both = [vec![0.0; m * m], vec![0.0; m * m]];
            for (sign, hessian) in sides.into_iter().zip(&mut both) {
                let point = moved(i, sign);
                for j in i..m {
                    let (length, unit) = &away[j];
                    let product = pes.product(&point, unit)?;
                    for k in j..m {
                        hessian[j * m + k] = length * away[k].0 * dot(&product, &away[k].1);
                    }
                }
            }
            for j in i..m {
                for k in j..m {
                    let slope = (both[0][j * m + k] - both[1][j * m + k]) / (2.0 * q);
                    for [a, b, c] in [
                        [i, j, k],
                        [i, k, j],
                        [j, i, k],
                        [j, k, i],
                        [k, i, j],
                        [k, j, i],
                    ] {
                        set.cubic[(a * m + b) * m + c] = slope;
                    }
                }
                let bent = (both[0][j * m + j] + both[1][j * m + j] - 2.0 * still[j]) / (q * q);
                let error = self.noise_of(i, away[j].0, noise, step);
                for at in [i * m + j, j * m + i] {
                    (set.quartic[at], set.noise[at]) = (bent, error);
                }
            }
        }
        if (set.cubic.iter().chain(&set.quartic)).all(|value| value.is_finite()) {
            Ok(set)
        } else {
            Err(SiError::runtime(
                "the surface gave a product beside the geometry that is not a number",
            ))
        }
    }

    /// `F` with the propagator of each vibration times its weight.
    pub fn first_order(&self, beta: f64, weights: &[f64]) -> f64 {
        self.sets
            .first()
            .map_or(0.0, |set| self.sum(set, beta, weights))
    }

    /// What the noise of the products leaves open in `F`, and what longer steps change.
    pub fn numerical(&self, beta: f64, weights: &[f64]) -> f64 {
        let Some(short) = self.sets.first() else {
            return 0.0;
        };
        let longer = self.sets.get(1).map_or(0.0, |long| {
            (self.sum(short, beta, weights) - self.sum(long, beta, weights)).abs()
        });
        self.spread(&short.noise, beta, weights) + longer
    }

    fn sum(&self, set: &Derivatives, beta: f64, weights: &[f64]) -> f64 {
        let m = self.omega.len();
        let g: Vec<f64> = (self.omega.iter().zip(weights))
            .map(|(omega, weight)| weight * at_once(*omega, beta))
            .collect();
        let mut sum = 0.0;
        for i in 0..m {
            let push: f64 = (0..m).map(|j| set.cubic(i, j, j) * g[j]).sum();
            sum += weights[i] * (push / self.omega[i]).powi(2) / 8.0;
            sum -= (0..m)
                .map(|j| set.quartic[i * m + j] * g[i] * g[j])
                .sum::<f64>()
                / 8.0;
            for j in i..m {
                for k in j..m {
                    let weight = weights[i] * weights[j] * weights[k];
                    let cubic = set.cubic(i, j, k);
                    if weight == 0.0 || cubic == 0.0 {
                        continue;
                    }
                    let orders = match (i == j, j == k) {
                        (true, true) => 1.0,
                        (false, false) => 6.0,
                        _ => 3.0,
                    };
                    let omegas = [i, j, k].map(|at| self.omega[at]);
                    sum += orders * weight * cubic * cubic * three_lines(omegas, beta) / 12.0;
                }
            }
        }
        beta * sum
    }

    /// The part of `F` that vibration `i` has alone.
    pub fn own(&self, i: usize, beta: f64) -> f64 {
        self.sets.first().map_or(0.0, |set| {
            let [cubic, quartic] = set.own(i);
            own_first_order(self.omega[i], cubic, quartic, beta)
        })
    }

    /// What the levels of vibration `i` have beyond [`Self::own`].
    pub fn beyond(&self, i: usize, beta: f64) -> f64 {
        self.lines[i].as_ref().map_or(0.0, |line| {
            line.shift(beta * self.omega[i]) - self.own(i, beta)
        })
    }
}

impl Line {
    /// Energies along the direction `unit` until they are [`TOP`] quanta above the
    /// `start`. A unit of the vibration is a step of this `length`.
    fn new<P: Pes>(
        pes: &mut P,
        x: &[f64],
        unit: &[f64],
        length: f64,
        omega: f64,
        start: f64,
    ) -> Result<Self, SiError> {
        let mut side = |sign: f64| -> Result<Vec<f64>, SiError> {
            let mut found = Vec::new();
            for place in 1..=FARTHEST {
                let q = sign * SPACING * place as f64 * length / omega.sqrt();
                let point: Vec<f64> = x.iter().zip(unit).map(|(x, u)| x + q * u).collect();
                let energy = (pes.settled(&point)?.0 - start) / omega;
                found.push(energy);
                if energy > TOP {
                    break;
                }
            }
            Ok(found)
        };
        let (right, left) = (side(1.0)?, side(-1.0)?);
        let highest = |side: &[f64]| side.iter().take(REACH).copied().fold(0.0, f64::max);
        let top = highest(&right).min(highest(&left));
        let mut energies: Vec<f64> = left.iter().rev().copied().collect();
        energies.push(0.0);
        energies.extend(&right);
        energies
            .iter_mut()
            .for_each(|energy| *energy = energy.min(CUT));
        let levels = levels(&energies)?;
        Ok(Self { levels, top })
    }

    /// `ln` of the sum over the levels over that of the parabola, at `βω = x`.
    fn shift(&self, x: f64) -> f64 {
        let lowest = self.levels.first().copied().unwrap_or(0.0);
        let sum: f64 = (self.levels.iter())
            .map(|level| (-x * (level - lowest)).exp())
            .sum();
        sum.ln() - x * (lowest - 0.5) + (-(-x).exp_m1()).ln()
    }
}

/// Levels in quanta of the potential with these `energies` at [`SPACING`]: a cubic spline
/// between them and a wall behind.
fn levels(energies: &[f64]) -> Result<Vec<f64>, SiError> {
    let bends = spline(energies)?;
    let last = energies.len() - 1;
    let between = |place: f64| -> f64 {
        // `place` counts the points.
        if place < 0.0 || place > last as f64 {
            return WALL;
        }
        let i = (place as usize).min(last - 1);
        let (b, h2) = (place - i as f64, SPACING * SPACING);
        let a = 1.0 - b;
        a * energies[i]
            + b * energies[i + 1]
            + ((a * a * a - a) * bends[i] + (b * b * b - b) * bends[i + 1]) * h2 / 6.0
    };
    let (from, to) = (-2.0, last as f64 + 2.0);
    let step = (to - from) / (GRID - 1) as f64;
    let width = step * SPACING;
    let mut matrix = vec![0.0; GRID * GRID];
    for i in 0..GRID {
        for j in 0..GRID {
            matrix[i * GRID + j] = if i == j {
                std::f64::consts::PI.powi(2) / (6.0 * width * width)
                    + between(from + step * i as f64)
            } else {
                let apart = i.abs_diff(j);
                let sign = if apart % 2 == 0 { 1.0 } else { -1.0 };
                sign / (apart * apart) as f64 / (width * width)
            };
        }
    }
    let mut levels = linalg::eigvalsh(&matrix, GRID)?;
    levels.sort_by(f64::total_cmp);
    Ok(levels)
}

/// Second derivatives at the points of a cubic spline whose third derivative does not
/// jump at the second point and at the last but one.
fn spline(energies: &[f64]) -> Result<Vec<f64>, SiError> {
    let n = energies.len();
    if n < 4 {
        return Err(SiError::runtime(
            "a vibration has too few energies along its line for its levels",
        ));
    }
    let mut matrix = vec![0.0; n * n];
    let mut right = vec![0.0; n];
    for (row, at) in [(0, 0), (n - 1, n - 3)] {
        matrix[row * n + at] = 1.0;
        matrix[row * n + at + 1] = -2.0;
        matrix[row * n + at + 2] = 1.0;
    }
    for i in 1..n - 1 {
        matrix[i * n + i - 1] = 1.0;
        matrix[i * n + i] = 4.0;
        matrix[i * n + i + 1] = 1.0;
        let second = energies[i - 1] - 2.0 * energies[i] + energies[i + 1];
        right[i] = 6.0 * second / (SPACING * SPACING);
    }
    linalg::solve(&matrix, n, &right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;

    /// Two Morse stretches `D (1 - e^{-aq})²` with a coupling `k q² r`, masses of one.
    /// Every product has an error of the size `noise`, another one at each point.
    struct Stretches {
        d: [f64; 2],
        a: [f64; 2],
        k: f64,
        noise: f64,
        products: usize,
    }

    impl Stretches {
        fn new(d: [f64; 2], a: [f64; 2], k: f64, noise: f64) -> Self {
            Self {
                d,
                a,
                k,
                noise,
                products: 0,
            }
        }

        fn omega(&self, i: usize) -> f64 {
            self.a[i] * (2.0 * self.d[i]).sqrt()
        }

        fn vibrations(&mut self, coldest: f64) -> Vibrations {
            let curvatures = [0, 1].map(|i| self.omega(i).powi(2));
            let modes = [
                (curvatures[0], &[1.0, 0.0][..]),
                (curvatures[1], &[0.0, 1.0]),
            ];
            let (x, masses) = ([0.0; 2], [1.0; 2]);
            let noise = noise_of_products(self, &x, &masses, &modes).expect("noise");
            let how = Sampling {
                softest_line: 0.0,
                coldest,
                noise,
            };
            Vibrations::new(self, &x, &masses, &modes, how).expect("derivatives")
        }
    }

    impl Pes for Stretches {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let e = [0, 1].map(|i| (-self.a[i] * xs[i]).exp());
            let own: f64 = (0..2).map(|i| self.d[i] * (1.0 - e[i]).powi(2)).sum();
            let slope = [0, 1].map(|i| 2.0 * self.d[i] * self.a[i] * (1.0 - e[i]) * e[i]);
            PesDeriv {
                energy: vec![own + self.k * xs[0] * xs[0] * xs[1]],
                gradient: Some(vec![
                    slope[0] + 2.0 * self.k * xs[0] * xs[1],
                    slope[1] + self.k * xs[0] * xs[0],
                ]),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            let bent = [0, 1].map(|i| {
                let e = (-self.a[i] * x[i]).exp();
                2.0 * self.d[i] * self.a[i].powi(2) * (2.0 * e * e - e)
            });
            let error = |i: f64| self.noise * (1e4 * (x[0] - 0.7 * x[1]) + 3.0 * v[0] + i).sin();
            let mixed = 2.0 * self.k * x[0];
            Ok(vec![
                (bent[0] + 2.0 * self.k * x[1]) * v[0] + mixed * v[1] + error(1.0),
                mixed * v[0] + bent[1] * v[1] + error(2.0),
            ])
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            if self.noise == 0.0 {
                return Ok(None);
            }
            let product = self.product(x, v)?;
            let apart = self.noise * 0.5_f64.sqrt() / PRODUCT_SHARE;
            Ok(Some(product.iter().map(|value| value - apart).collect()))
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// `ω` of 0.0137 hartree, a C-H stretch with 22 quanta to the top.
    const BOND: ([f64; 2], [f64; 2]) = ([0.17 * 1836.0 / 1836.0; 2], [0.0235, 0.0150]);

    /// The level of a Morse oscillator is `ω(n + ½) - ω²(n + ½)²/4D`.
    #[test]
    fn a_line_has_the_levels_of_a_morse_oscillator() {
        let mut surface = Stretches::new(BOND.0, BOND.1, 0.0, 0.0);
        let found = surface.vibrations(1e3);
        for i in 0..2 {
            let line = found.lines[i].as_ref().expect("a line");
            let quantum = found.omega[i] / (4.0 * surface.d[i]);
            for (n, level) in line.levels.iter().take(3).enumerate() {
                let half = n as f64 + 0.5;
                let exact = half - quantum * half * half;
                assert!((level - exact).abs() < 2e-3, "{n}: {level} {exact}");
            }
            assert!(line.top > 4.0);
        }
    }

    /// With the levels the sum is right to second order, and without them it is not.
    #[test]
    fn the_levels_replace_the_own_first_order_of_a_bond() {
        let mut surface = Stretches::new(BOND.0, BOND.1, 0.0, 0.0);
        let found = surface.vibrations(1e3);
        for beta in [300.0, 1500.0] {
            let first = found.first_order(beta, &[1.0; 2]);
            let own: f64 = (0..2).map(|i| found.own(i, beta)).sum();
            assert!((first - own).abs() < 1e-9 * own.abs(), "{first} {own}");
            let whole = first + (0..2).map(|i| found.beyond(i, beta)).sum::<f64>();
            let exact: f64 = (0..2)
                .map(|i| {
                    let (omega, d) = (found.omega[i], surface.d[i]);
                    let sum: f64 = (0..8)
                        .map(|n| f64::from(n) + 0.5)
                        .map(|half| {
                            (-beta * omega * (half - omega / (4.0 * d) * half * half)).exp()
                        })
                        .sum();
                    sum.ln() + (2.0 * (0.5 * beta * omega).sinh()).ln()
                })
                .sum();
            assert!((whole - exact).abs() < 4e-3, "{beta}: {whole} {exact}");
        }
    }

    /// `three_lines` against the sum over the points of the period.
    #[test]
    fn the_product_of_three_propagators_is_integrated_exactly() {
        let line = |omega: f64, beta: f64, tau: f64| {
            (omega * (0.5 * beta - tau)).cosh() / (0.5 * omega * beta).sinh() / (2.0 * omega)
        };
        for omegas in [[1.0, 1.0, 2.0], [0.3, 1.1, 1.7], [0.5; 3]] {
            for beta in [0.5, 4.0, 20.0] {
                let n = 20000;
                let sum: f64 = (0..n)
                    .map(|i| beta * (f64::from(i) + 0.5) / f64::from(n))
                    .map(|tau| omegas.iter().map(|w| line(*w, beta, tau)).product::<f64>())
                    .sum();
                let sum = sum * beta / f64::from(n);
                let exact = three_lines(omegas, beta);
                assert!(
                    (exact / sum - 1.0).abs() < 1e-5,
                    "{omegas:?} {beta}: {exact} {sum}"
                );
            }
        }
    }

    /// Two bonds that push each other. The third derivatives are `k` times two, and
    /// each mixed term is there once.
    #[test]
    fn the_first_order_has_the_coupling_of_two_vibrations() {
        let (k, beta) = (2e-7, 600.0);
        let still = Stretches::new(BOND.0, BOND.1, 0.0, 0.0).vibrations(beta);
        let found = Stretches::new(BOND.0, BOND.1, k, 0.0).vibrations(beta);
        let change = found.first_order(beta, &[1.0; 2]) - still.first_order(beta, &[1.0; 2]);
        let g = [0, 1].map(|i| at_once(found.omega[i], beta));
        let [_, w] = [found.omega[0], found.omega[1]];
        let own = found.sets[0].cubic(1, 1, 1);
        // `(2k G₀ + V₁₁₁ G₁)²` less `(V₁₁₁ G₁)²`, and three orders of `V₀₀₁²`.
        let push = (2.0 * k * g[0] + own * g[1]).powi(2) - (own * g[1]).powi(2);
        let turned = 12.0 * k * k * three_lines([found.omega[0], found.omega[0], w], beta);
        let exact = beta * (push / (8.0 * w * w) + turned / 12.0);
        assert!(
            (change - exact).abs() < 2e-4 * exact.abs().max(0.1),
            "{change} {exact}"
        );
        let none = found.first_order(beta, &[1.0, 0.0]) - found.own(0, beta);
        assert!(none.abs() < 1e-9, "{none}");
    }

    #[test]
    fn noise_of_the_products_makes_the_steps_longer_and_is_in_the_error() {
        let (k, beta) = (2e-7, 1000.0);
        let weights = [1.0; 2];
        let mut quiet = Stretches::new(BOND.0, BOND.1, k, 0.0);
        let exact = quiet.vibrations(beta).first_order(beta, &weights);
        assert_eq!(quiet.vibrations(beta).numerical(beta, &weights), 0.0);
        assert_eq!(quiet.products / 2, 2 * 4);
        for noise in [1e-10, 1e-9, 2e-8, 1e-7] {
            let found = Stretches::new(BOND.0, BOND.1, k, noise).vibrations(beta);
            let value = found.first_order(beta, &weights);
            let error = found.numerical(beta, &weights);
            assert!(
                (value - exact).abs() < 3.0 * error,
                "{noise}: {value} {exact} {error}"
            );
            assert_eq!(
                found.sets.len(),
                if noise < 1e-8 { 1 } else { 2 },
                "{noise}"
            );
        }
    }
}
