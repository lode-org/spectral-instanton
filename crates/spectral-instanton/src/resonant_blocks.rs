//! First-order transmission of resonant transverse blocks.
//!
//! Near a saddle with one unstable frequency `λ` and harmonic stable modes,
//! transverse states sharing one harmonic energy `s` form a degenerate block.
//! At scaled energy `e = (E − V‡)/ħ` the unstable action `i₀ = (e − s)/λ` is a
//! scalar on the block, and the resonant quartic normal form adds a Hermitian
//! matrix `Q_s(i)` that need not be diagonal or commute with itself at other
//! actions:
//!
//! ```text
//! e = s + λ i + ħ Q_s(i) + O(ħ²).
//! ```
//!
//! Expanding each eigenvalue branch about the scalar `i₀` and summing over the
//! block gives
//!
//! ```text
//! N_s = d_s f(i₀) − (ħ/λ) f′(i₀) tr Q_s(i₀) + O(ħ²),   f(i) = 1/(1 + e^{−2πi}),
//! ```
//!
//! with no eigenvector matching and invariant under any unitary rotation of
//! the block. For `Q_s(i) = A_s i² + B_s i + D_s` the thermal transform
//! `K(τ) = τ ∫ e^{−τe} Σ_s N_s(e) de` is analytic for `0 < τ < c = 2π/λ`:
//!
//! ```text
//! K₀ = τ M Σ_s d_s e^{−τs}
//! K₁ = −τ Σ_s e^{−τs} [ tr A_s/λ² (τM″ + 2M′) − tr B_s/λ (τM′ + M) + tr D_s τM ],
//! M(τ) = π / (c sin(πτ/c)).
//! ```

use crate::error::SiError;
use rgsafemath_core::{exp_certified, sincospi_certified};

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// Logistic barrier transmission `f(i) = 1/(1 + e^{−2πi})`.
pub fn logistic_transmission(i: f64) -> f64 {
    if i >= 0.0 {
        1.0 / (1.0 + exp_certified(-TWO_PI * i))
    } else {
        let e = exp_certified(TWO_PI * i);
        e / (1.0 + e)
    }
}

/// `f′(i) = 2π f (1 − f)`.
pub fn logistic_slope(i: f64) -> f64 {
    let f = logistic_transmission(i);
    TWO_PI * f * (1.0 - f)
}

/// Traces of one block's resonant normal form `Q_s(i) = A i² + B i + D`.
#[derive(Debug, Clone, Copy)]
pub struct ResonantBlock {
    /// Harmonic transverse energy shared by the block, in units of `ħ`.
    pub energy: f64,
    /// Block dimension.
    pub degeneracy: usize,
    pub trace_a: f64,
    pub trace_b: f64,
    pub trace_d: f64,
}

impl ResonantBlock {
    fn trace_q(&self, i: f64) -> f64 {
        self.trace_a * i * i + self.trace_b * i + self.trace_d
    }

    /// `N_s(e)` through first order in `ħ`.
    pub fn transmission(&self, e: f64, lambda: f64, hbar: f64) -> f64 {
        let i0 = (e - self.energy) / lambda;
        self.degeneracy as f64 * logistic_transmission(i0)
            - hbar / lambda * logistic_slope(i0) * self.trace_q(i0)
    }
}

/// `M(τ) = (π/c) / sin(πτ/c)` and its first two derivatives. `M` is the
/// thermal integral over the barrier whose first crossover is at `τ = c`.
pub(crate) fn barrier_factor(tau: f64, c: f64) -> [f64; 3] {
    let k = std::f64::consts::PI / c;
    let (sin, cos) = sincospi_certified(tau / c);
    [
        k / sin,
        -k * k * cos / (sin * sin),
        k * k * k * (1.0 + cos * cos) / (sin * sin * sin),
    ]
}

/// Leading and first-order thermal coefficients `(K₀, K₁)`.
pub fn thermal_coefficients(
    blocks: &[ResonantBlock],
    lambda: f64,
    tau: f64,
) -> Result<(f64, f64), SiError> {
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(SiError::value(
            "resonant blocks need a positive barrier frequency",
        ));
    }
    let c = TWO_PI / lambda;
    if !(tau > 0.0 && tau < c) {
        return Err(SiError::value(
            "resonant thermal transform needs 0 < τ < 2π/λ",
        ));
    }
    let [m, m1, m2] = barrier_factor(tau, c);
    let (mut k0, mut k1) = (0.0, 0.0);
    for b in blocks {
        let boltzmann = exp_certified(-tau * b.energy);
        k0 += tau * m * b.degeneracy as f64 * boltzmann;
        k1 -= tau
            * boltzmann
            * (b.trace_a / (lambda * lambda) * (tau * m2 + 2.0 * m1)
                - b.trace_b / lambda * (tau * m1 + m)
                + b.trace_d * tau * m);
    }
    if !(k0.is_finite() && k1.is_finite()) {
        return Err(SiError::value(
            "resonant thermal coefficients are not finite",
        ));
    }
    Ok((k0, k1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg;

    struct Block {
        energy: f64,
        a: Vec<f64>,
        b: Vec<f64>,
        d: Vec<f64>,
        n: usize,
    }

    fn trace(m: &[f64], n: usize) -> f64 {
        (0..n).map(|i| m[i * n + i]).sum()
    }

    impl Block {
        fn traces(&self) -> ResonantBlock {
            ResonantBlock {
                energy: self.energy,
                degeneracy: self.n,
                trace_a: trace(&self.a, self.n),
                trace_b: trace(&self.b, self.n),
                trace_d: trace(&self.d, self.n),
            }
        }

        fn branches(&self, i: f64) -> Vec<f64> {
            let q: Vec<f64> = (0..self.n * self.n)
                .map(|k| self.a[k] * i * i + self.b[k] * i + self.d[k])
                .collect();
            let (mut values, _) = linalg::eigh(&q, self.n).unwrap();
            values.sort_by(f64::total_cmp);
            values
        }

        /// Exact total transmission of the finite model: each sorted branch
        /// of `e = s + λ i + ħ μ_k(i)` solved by bisection.
        fn exact(&self, e: f64, lambda: f64, hbar: f64) -> f64 {
            let i0 = (e - self.energy) / lambda;
            (0..self.n)
                .map(|k| {
                    let g = |i: f64| e - self.energy - lambda * i - hbar * self.branches(i)[k];
                    let (mut lo, mut hi) = (i0 - 2.0, i0 + 2.0);
                    assert!(g(lo) > 0.0 && g(hi) < 0.0);
                    for _ in 0..200 {
                        let mid = 0.5 * (lo + hi);
                        if g(mid) > 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    logistic_transmission(0.5 * (lo + hi))
                })
                .sum()
        }
    }

    fn symmetric(n: usize, seed: &mut u64) -> Vec<f64> {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let v = next();
                m[i * n + j] = v;
                m[j * n + i] = v;
            }
        }
        m
    }

    fn blocks() -> Vec<Block> {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        [(0.45, 1), (1.35, 2), (2.25, 3)]
            .into_iter()
            .map(|(energy, n)| Block {
                energy,
                a: symmetric(n, &mut seed),
                b: symmetric(n, &mut seed),
                d: symmetric(n, &mut seed),
                n,
            })
            .collect()
    }

    #[test]
    fn noncommuting_blocks_converge_at_second_order_through_their_trace() {
        let lambda = 1.1;
        let blocks = blocks();
        let mut errors = Vec::new();
        for hbar in [0.12, 0.06, 0.03, 0.015] {
            let mut worst = 0.0_f64;
            for e in [0.2, 0.9, 1.6, 2.4] {
                let exact: f64 = blocks.iter().map(|b| b.exact(e, lambda, hbar)).sum();
                let nlo: f64 = blocks
                    .iter()
                    .map(|b| b.traces().transmission(e, lambda, hbar))
                    .sum();
                worst = worst.max((nlo / exact - 1.0).abs());
            }
            errors.push(worst);
        }
        for pair in errors.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(ratio > 3.2 && ratio < 5.0, "{errors:?}");
        }
    }

    #[test]
    fn a_unitary_rotation_of_a_block_leaves_its_transmission_unchanged() {
        let blocks = blocks();
        let block = &blocks[1];
        let (c, s) = (0.28_f64, 0.96_f64);
        let u = [c, -s, s, c];
        let rotate = |m: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; 4];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..2 {
                            out[i * 2 + j] += u[i * 2 + k] * m[k * 2 + l] * u[j * 2 + l];
                        }
                    }
                }
            }
            out
        };
        let turned = Block {
            energy: block.energy,
            a: rotate(&block.a),
            b: rotate(&block.b),
            d: rotate(&block.d),
            n: 2,
        };
        for e in [0.5, 1.4, 2.0] {
            let a = block.exact(e, 1.1, 0.05);
            let b = turned.exact(e, 1.1, 0.05);
            assert!((a - b).abs() < 1e-13);
            let x = block.traces().transmission(e, 1.1, 0.05);
            let y = turned.traces().transmission(e, 1.1, 0.05);
            assert!((x - y).abs() < 1e-14);
        }
    }

    #[test]
    fn the_thermal_coefficients_match_direct_energy_quadrature() {
        let lambda = 1.3;
        let traces: Vec<ResonantBlock> = blocks().iter().map(Block::traces).collect();
        for tau in [0.5, 2.0, 4.0] {
            let (k0, k1) = thermal_coefficients(&traces, lambda, tau).unwrap();
            let (lo, hi, n) = (-60.0, 60.0, 600_000);
            let h = (hi - lo) / n as f64;
            let (mut q0, mut q1) = (0.0, 0.0);
            for j in 0..=n {
                let e = lo + h * j as f64;
                let w = if j == 0 || j == n { 0.5 * h } else { h };
                let boltz = tau * (-tau * e).exp();
                let lead: f64 = traces.iter().map(|b| b.transmission(e, lambda, 0.0)).sum();
                let first: f64 = traces
                    .iter()
                    .map(|b| b.transmission(e, lambda, 1.0) - b.transmission(e, lambda, 0.0))
                    .sum();
                q0 += w * boltz * lead;
                q1 += w * boltz * first;
            }
            assert!((q0 / k0 - 1.0).abs() < 1e-9, "τ={tau}: {q0} vs {k0}");
            assert!(
                (q1 - k1).abs() < 1e-9 * k0.abs().max(1.0),
                "τ={tau}: {q1} vs {k1}"
            );
        }
    }
}
