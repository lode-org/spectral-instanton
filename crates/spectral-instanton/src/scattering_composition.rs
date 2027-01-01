//! Flux-normalized composition of one-dimensional scattering blocks.
//!
//! A scattering block maps incoming amplitudes `(left, right)` to outgoing
//! ones. Two blocks in series compose by the Redheffer star product
//! (J. Math. and Phys. 39, 269 (1960), doi:10.1002/sapm1960391269)
//!
//! ```text
//! t = t_a t_b / (1 − r'_a r_b),
//! ```
//!
//! which keeps the multiple-reflection phase. A scalar action per segment
//! cannot: two identical barriers with the same local transmission give
//! `T = 1` at a resonant separation and `T = T₁²/(1 + R₁)²` at an
//! antiresonant one. Averaging the interference phase uniformly instead
//! adds resistances,
//!
//! ```text
//! 1/T − 1 = (1/T₁ − 1) + (1/T₂ − 1),
//! ```
//!
//! which is the incoherent composition law; [`phase_averaged`] returns it and
//! [`coherent_range`] the interval the coherent value sweeps.

use std::ops::{Add, Div, Mul, Sub};

/// Minimal complex number for the 2×2 scattering algebra.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub const ONE: Self = Self::new(1.0, 0.0);
    pub const ZERO: Self = Self::new(0.0, 0.0);
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    pub fn cis(phase: f64) -> Self {
        Self::new(
            rgsafemath_core::cos_certified(phase),
            rgsafemath_core::sin_certified(phase),
        )
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Div for Complex {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let d = o.norm_sqr();
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

/// Flux-normalized two-port scattering block.
///
/// `rl` reflects from the left, `rr` from the right; `tl` transmits left to
/// right and `tr` right to left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatteringBlock {
    pub rl: Complex,
    pub tr: Complex,
    pub tl: Complex,
    pub rr: Complex,
}

impl ScatteringBlock {
    /// The empty block.
    pub const IDENTITY: Self = Self {
        rl: Complex::ZERO,
        tr: Complex::ONE,
        tl: Complex::ONE,
        rr: Complex::ZERO,
    };

    /// Redheffer star product: `self` on the left, `next` on the right.
    pub fn then(self, next: Self) -> Self {
        let d = Complex::ONE - self.rr * next.rl;
        Self {
            rl: self.rl + self.tr * next.rl * self.tl / d,
            tr: self.tr * next.tr / d,
            tl: next.tl * self.tl / d,
            rr: next.rr + next.tl * self.rr * next.tr / d,
        }
    }

    /// Left-to-right transmission probability.
    pub fn transmission(self) -> f64 {
        self.tl.norm_sqr()
    }

    /// Spectral norm of `S†S − 1`, zero for a lossless block.
    pub fn unitarity_residual(self) -> f64 {
        let s = [[self.rl, self.tr], [self.tl, self.rr]];
        let mut m = [[Complex::ZERO; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                for row in &s {
                    m[i][j] = m[i][j] + row[i].conj() * row[j];
                }
            }
            m[i][i] = m[i][i] - Complex::ONE;
        }
        let a = m[0][0].re;
        let d = m[1][1].re;
        let b = m[0][1].norm_sqr();
        let half = 0.5 * (a + d);
        let rad = (0.25 * (a - d) * (a - d) + b).sqrt();
        (half.abs() + rad).max((half - rad).abs())
    }
}

/// Zero-range barrier `g δ(x)` at wavenumber `k` in units `ħ²/2m = 1`.
pub fn delta_barrier(k: f64, g: f64) -> ScatteringBlock {
    let d = Complex::new(-g, 2.0 * k);
    let t = Complex::new(0.0, 2.0 * k) / d;
    let r = Complex::new(g, 0.0) / d;
    ScatteringBlock {
        rl: r,
        tr: t,
        tl: t,
        rr: r,
    }
}

/// Free propagation over length `length` at wavenumber `k`.
pub fn free_segment(k: f64, length: f64) -> ScatteringBlock {
    let t = Complex::cis(k * length);
    ScatteringBlock {
        rl: Complex::ZERO,
        tr: t,
        tl: t,
        rr: Complex::ZERO,
    }
}

/// Phase-averaged series transmission: resistances `1/T − 1` add.
pub fn phase_averaged(t1: f64, t2: f64) -> f64 {
    t1 * t2 / (t1 + t2 - t1 * t2)
}

/// The interval `[T₁T₂/(1+q)², T₁T₂/(1−q)²]`, `q = √(R₁R₂)`, swept by the
/// coherent series transmission as the interference phase varies.
pub fn coherent_range(t1: f64, t2: f64) -> (f64, f64) {
    let q = ((1.0 - t1) * (1.0 - t2)).sqrt();
    (t1 * t2 / (1.0 + q).powi(2), t1 * t2 / (1.0 - q).powi(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(k: f64, g: f64, length: f64) -> ScatteringBlock {
        delta_barrier(k, g)
            .then(free_segment(k, length))
            .then(delta_barrier(k, g))
    }

    #[test]
    fn blocks_stay_unitary_and_compose_associatively() {
        let k = 1.3;
        let (a, b, c) = (
            delta_barrier(k, 3.0),
            free_segment(k, 2.1),
            delta_barrier(k, 7.0),
        );
        for block in [a, b, c, a.then(b).then(c)] {
            assert!(block.unitarity_residual() < 1e-14);
        }
        let left = a.then(b).then(c);
        let right = a.then(b.then(c));
        assert!((left.tl - right.tl).norm_sqr().sqrt() < 1e-14);
        assert!((left.rl - right.rl).norm_sqr().sqrt() < 1e-14);
    }

    #[test]
    fn equal_local_transmission_admits_resonance_and_suppression() {
        let (k, g) = (1.0, 6.0);
        let t1 = delta_barrier(k, g).transmission();
        let (lo, hi) = coherent_range(t1, t1);
        assert!((hi - 1.0).abs() < 1e-14);
        let samples: Vec<f64> = (0..100_000)
            .map(|i| pair(k, g, 4.0 + i as f64 * std::f64::consts::PI / 100_000.0).transmission())
            .collect();
        let max = samples.iter().cloned().fold(0.0_f64, f64::max);
        let min = samples.iter().cloned().fold(1.0_f64, f64::min);
        assert!((max - 1.0).abs() < 1e-6, "{max}");
        assert!((min / lo - 1.0).abs() < 1e-6, "{min} vs {lo}");
        assert!(max / min > 50.0);
    }

    #[test]
    fn the_uniform_phase_average_adds_resistances() {
        let k = 0.8;
        let (t1, t2) = (
            delta_barrier(k, 3.0).transmission(),
            delta_barrier(k, 7.0).transmission(),
        );
        let n = 4096;
        let period = std::f64::consts::PI / k;
        let mean = (0..n)
            .map(|i| {
                delta_barrier(k, 3.0)
                    .then(free_segment(k, 5.0 + period * i as f64 / n as f64))
                    .then(delta_barrier(k, 7.0))
                    .transmission()
            })
            .sum::<f64>()
            / n as f64;
        let average = phase_averaged(t1, t2);
        assert!((mean / average - 1.0).abs() < 1e-12, "{mean} vs {average}");
        assert!(((1.0 / average - 1.0) - (1.0 / t1 - 1.0) - (1.0 / t2 - 1.0)).abs() < 1e-12);
    }
}
