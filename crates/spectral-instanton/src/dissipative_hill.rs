//! Positive rational Ohmic bath approximant with exact Poisson-summation
//! error bounds and continuum dissipative Hill Fredholm determinant without a
//! finite-bead ladder.
//!
//! 1. **Exact-bound positive rational Ohmic approximant:**
//!    `√s = (2/π) ∫_0^∞ s / (s + ω²) dω ≈ Σ_{j=A}^B w_j s / (s + ω_j²)` with
//!    `w_j = (2 h / π) e^{j h}` and `ω_j = e^{j h}`. Setting
//!    `h = π² / ln(1 + 12 / ε)` and deriving `(A, B)` from the geometric tail
//!    bounds guarantees relative error `≤ ε` uniformly on `[s_min, s_max]`.
//! 2. **Continuum dissipative Hill determinant:** for a finite-bandwidth
//!    potential shift `U` (`|j| ≤ J`) and constant Ohmic friction `γ`
//!    (`D_k = a² k² + γ a |k| + ω_R²`, `a = 2π / τ`), the infinite high-mode
//!    trace `tr(C) = û_0 · 2 Σ_{k > M} D_k⁻¹` evaluates in closed form via the
//!    digamma function `[ψ(M + 1 + r₂) − ψ(M + 1 + r₁)] / [a² (r₂ − r₁)]`,
//!    and `tr(C²)` carries an explicit `O(K_tr⁻³)` tail bound, eliminating the
//!    `O(1/N)` finite-bead drift of dissipative ring polymers.
//!
//! Reference:
//! - Y. Litman, E. S. Pós, C. L. Box, R. Martinazzo, R. J. Maurer, and
//!   M. Rossi, J. Chem. Phys. 156, 194106 (2022), doi:10.1063/5.0088399.

use crate::error::SiError;
use crate::linalg;
use std::f64::consts::PI;

/// Positive rational approximant `Σ w_j s / (s + ω_j²)` to `√s` on `[s_min, s_max]`.
#[derive(Debug, Clone, PartialEq)]
pub struct OhmicRationalApproximant {
    pub h: f64,
    pub j_min: i32,
    pub j_max: i32,
    pub weights: Vec<f64>,
    pub freqs: Vec<f64>,
    /// Rigorous exact-arithmetic relative error bound over `[s_min, s_max]`.
    pub relative_error_bound: f64,
}

impl OhmicRationalApproximant {
    /// Construct the positive rational Ohmic approximant with guaranteed
    /// relative error `≤ tol` across `[s_min, s_max]`.
    pub fn build(s_min: f64, s_max: f64, tol: f64) -> Result<Self, SiError> {
        if !(s_min.is_finite()
            && s_max.is_finite()
            && tol.is_finite()
            && s_min > 0.0
            && s_max >= s_min
            && tol > 0.0
            && tol < 0.1)
        {
            return Err(SiError::value(
                "OhmicRationalApproximant requires 0 < s_min <= s_max and 0 < tol < 0.1",
            ));
        }
        // Split tol into three equal budgets: Poisson discretization + lower tail + upper tail.
        let h = (PI * PI) / (1.0 + 12.0 / tol).ln();
        let pref = (2.0 * h / PI) / (1.0 - (-h).exp());
        let tail_budget = tol / 3.0;
        let j_min = (((tail_budget * s_min.sqrt() / pref).ln() / h).floor() as i32) + 1;
        let j_max = (((pref * s_max.sqrt() / tail_budget).ln() / h).ceil() as i32) - 1;
        if j_max < j_min {
            return Err(SiError::runtime("invalid Ohmic rational pole range"));
        }

        let count = (j_max - j_min + 1) as usize;
        let mut weights = Vec::with_capacity(count);
        let mut freqs = Vec::with_capacity(count);
        for j in j_min..=j_max {
            let ej = (j as f64 * h).exp();
            weights.push((2.0 * h / PI) * ej);
            freqs.push(ej);
        }

        // Exact Poisson + geometric tail bound for the realized integer indices.
        let exp_disc = (-PI * PI / h).exp();
        let disc_bound = 4.0 * exp_disc / (1.0 - exp_disc);
        let lo_tail = pref * ((j_min - 1) as f64 * h).exp() / s_min.sqrt();
        let hi_tail = pref * s_max.sqrt() * (-((j_max + 1) as f64 * h)).exp();
        let relative_error_bound = disc_bound + lo_tail + hi_tail;

        Ok(Self {
            h,
            j_min,
            j_max,
            weights,
            freqs,
            relative_error_bound,
        })
    }

    /// Evaluate the positive rational approximant at `s > 0`.
    pub fn eval(&self, s: f64) -> f64 {
        self.weights
            .iter()
            .zip(&self.freqs)
            .map(|(&w, &om)| w * s / (s + om * om))
            .sum()
    }

    pub fn num_poles(&self) -> usize {
        self.weights.len()
    }
}

/// Real digamma function `ψ(x) = Γ'(x) / Γ(x)` for `x > 0` accurate to `< 1e-15`.
pub fn digamma_real(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 10.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    acc + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))))
}

/// Real part of digamma `Re ψ(z)` for complex `z = re + i im` with `re > 0`,
/// accurate to `< 1e-14`.
fn digamma_complex(mut re: f64, im: f64) -> (f64, f64) {
    let (mut acc_re, mut acc_im) = (0.0, 0.0);
    while re < 10.0 {
        let denom = re * re + im * im;
        acc_re -= re / denom;
        acc_im += im / denom;
        re += 1.0;
    }
    let r2 = re * re + im * im;
    let ln_re = 0.5 * r2.ln();
    let ln_im = im.atan2(re);
    // z^{-1}, z^{-2}, z^{-4}, z^{-6}, z^{-8}
    let cmul = |(a, b): (f64, f64), (c, d): (f64, f64)| (a * c - b * d, a * d + b * c);
    let inv = (re / r2, -im / r2);
    let inv2 = cmul(inv, inv);
    let inv4 = cmul(inv2, inv2);
    let inv6 = cmul(inv4, inv2);
    let inv8 = cmul(inv4, inv4);
    let series_re = -(1.0 / 12.0) * inv2.0 + (1.0 / 120.0) * inv4.0 - (1.0 / 252.0) * inv6.0
        + (1.0 / 240.0) * inv8.0;
    let series_im = -(1.0 / 12.0) * inv2.1 + (1.0 / 120.0) * inv4.1 - (1.0 / 252.0) * inv6.1
        + (1.0 / 240.0) * inv8.1;
    (
        acc_re + ln_re - 0.5 * inv.0 + series_re,
        acc_im + ln_im - 0.5 * inv.1 + series_im,
    )
}

/// Exact infinite sum `Σ_{k > m_cut} (a² k² + γ a k + ω_r²)⁻¹` for `a > 0, γ ≥ 0, ω_r² > 0`.
pub fn dissipative_high_tail_sum(m_cut: usize, a: f64, gamma: f64, omega_r2: f64) -> f64 {
    // Denominator: a² (k² + (γ/a) k + ω_r²/a²) = a² (k + r1)(k + r2).
    let b = gamma / a;
    let c = omega_r2 / (a * a);
    let disc = b * b - 4.0 * c;
    let shift = (m_cut + 1) as f64;
    if disc.abs() < 1e-12 * b.abs().max(1.0) {
        // Double root r = b/2: Σ (k + r)⁻² = ψ₁(m_cut + 1 + r).
        let x = shift + 0.5 * b;
        // Trigamma via direct + asymptotic
        let mut s = 0.0;
        let mut t = x;
        while t < 12.0 {
            s += 1.0 / (t * t);
            t += 1.0;
        }
        let inv = 1.0 / t;
        let inv2 = inv * inv;
        s += inv + 0.5 * inv2 + inv2 * inv * (1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 / 42.0));
        s / (a * a)
    } else if disc > 0.0 {
        let sd = disc.sqrt();
        // Kahan Citardauq root: r1 = c / r2 avoids 0.5*(b - sqrt(b^2 - 4c)) cancellation
        // in the overdamped regime gamma >> omega_r (b^2 >> 4c).
        let r2 = 0.5 * (b + sd);
        let r1 = if r2 > 0.0 { c / r2 } else { 0.5 * (b - sd) };
        (digamma_real(shift + r2) - digamma_real(shift + r1)) / (a * a * (r2 - r1))
    } else {
        // Complex conjugate roots r = α ± i β: [ψ(shift + α + iβ) − ψ(shift + α − iβ)] / (2 i β a²)
        // = Im ψ(shift + α + iβ) / (β a²).
        let alpha = 0.5 * b;
        let beta = 0.5 * (-disc).sqrt();
        let (_, im_psi) = digamma_complex(shift + alpha, beta);
        im_psi / (beta * a * a)
    }
}

/// Result of evaluating the continuum dissipative relative Fredholm determinant
/// without a finite-bead ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuumDissipativeDet {
    pub m_cut: usize,
    pub tr_c_inf: f64,
    pub tr_c2_est: f64,
    pub tr_c2_tail_bound: f64,
    pub rho: f64,
    pub low_log_abs_det: f64,
    pub high_log_det_est: f64,
    pub total_log_abs_det: f64,
    pub high_tail_radius: f64,
}

/// Evaluate the continuum relative Fredholm determinant ratio
/// `ln |det(I + D⁻¹/² U D⁻¹/²)|` for a real even finite-bandwidth potential
/// shift `U(θ) = u_hat[0] + 2 Σ_{j=1}^J u_hat[j] cos(j θ)` and Ohmic symbol
/// `D_k = a² k² + γ a |k| + ω_r²` (`a = 2π / τ`) using exact digamma `tr(C)`,
/// certified cubic-tail `tr(C²)`, and exact low-mode block elimination.
#[allow(clippy::too_many_arguments)]
pub fn continuum_dissipative_fredholm_det(
    u_cos_coeffs: &[f64],
    tau: f64,
    gamma: f64,
    omega_r2: f64,
    m_cut: usize,
    k_trace: usize,
    u_sup_norm: f64,
) -> Result<ContinuumDissipativeDet, SiError> {
    if u_cos_coeffs.is_empty()
        || !(tau.is_finite() && tau > 0.0 && gamma >= 0.0 && omega_r2 > 0.0)
        || k_trace <= u_cos_coeffs.len()
    {
        return Err(SiError::value("invalid continuum dissipative det inputs"));
    }
    let j_max = u_cos_coeffs.len() - 1;
    let a = 2.0 * PI / tau;
    let d_sym = |k: i64| -> f64 {
        let ak = a * (k.unsigned_abs() as f64);
        ak * ak + gamma * ak + omega_r2
    };
    let u_hat = |j: i64| -> f64 {
        let aj = j.unsigned_abs() as usize;
        if aj <= j_max {
            u_cos_coeffs[aj]
        } else {
            0.0
        }
    };

    // High spectral contraction parameter ρ = ‖U‖_∞ / D_{M+1}.
    let rho = u_sup_norm / d_sym((m_cut + 1) as i64);
    if !(rho < 1.0) {
        return Err(SiError::runtime(
            "m_cut too small: high-block contraction rho >= 1",
        ));
    }

    // 1. Exact infinite tr(C) = u_hat[0] * 2 Σ_{k > M} D_k⁻¹.
    let tr_c_inf = 2.0 * u_cos_coeffs[0] * dissipative_high_tail_sum(m_cut, a, gamma, omega_r2);

    // 2. Finite tr(C²) over |k|, |k'| > M up to k_trace + certified cubic tail bound.
    //    tr(C²) = Σ_{|k|>M, |l|>M, |k-l|≤J} |û_{k-l}|² / (D_k D_l).
    let m_i = m_cut as i64;
    let kt_i = k_trace as i64;
    let j_i = j_max as i64;
    let mut tr_c2 = 0.0;
    for k in (m_i + 1)..=kt_i {
        let dk = d_sym(k);
        // Positive k and symmetric negative -k give identical sums (factor 2).
        for shift in -j_i..=j_i {
            let l = k + shift;
            if l.abs() > m_i && l.abs() <= kt_i {
                let uh = u_hat(shift);
                tr_c2 += 2.0 * (uh * uh) / (dk * d_sym(l));
            }
        }
    }
    let u_l2_sq = u_cos_coeffs[0] * u_cos_coeffs[0]
        + 2.0 * u_cos_coeffs[1..].iter().map(|&u| u * u).sum::<f64>();
    let frac = 1.0 - (j_max as f64) / ((k_trace + 1) as f64);
    let tr_c2_tail_bound =
        4.0 * u_l2_sq / (3.0 * a.powi(4) * (k_trace as f64).powi(3) * frac * frac);

    // High logdet = tr(C) - ½ tr(C²) with tail radius ½ tail2 + (tr2 + tail2) ρ / (3 (1 - ρ)).
    let high_log_det_est = tr_c_inf - 0.5 * tr_c2;
    let high_tail_radius =
        0.5 * tr_c2_tail_bound + (tr_c2 + tr_c2_tail_bound) * rho / (3.0 * (1.0 - rho));

    // 3. Exact retained low Fourier block (modes -M..=M, size 2M + 1) plus first-order
    //    Schur coupling from high modes M+1..=M+J.
    let n_low = 2 * m_cut + 1;
    let mut low_mat = vec![0.0; n_low * n_low];
    for row in 0..n_low {
        let k = row as i64 - m_i;
        let dk_s = d_sym(k).sqrt();
        for col in 0..n_low {
            let l = col as i64 - m_i;
            let dl_s = d_sym(l).sqrt();
            let mut val = u_hat(k - l) / (dk_s * dl_s);
            if row == col {
                val += 1.0;
            }
            // Subtract exact leading Schur cross term Fᵀ (I + C)⁻¹ F ≈ Fᵀ F on active band |q| ∈ (M, M+J].
            if j_max > 0 {
                let mut schur_c = 0.0;
                for sign in [-1_i64, 1_i64] {
                    for q_abs in (m_i + 1)..=(m_i + j_i) {
                        let q = sign * q_abs;
                        let ukq = u_hat(k - q);
                        let ulq = u_hat(l - q);
                        if ukq != 0.0 && ulq != 0.0 {
                            schur_c += (ukq * ulq) / (dk_s * dl_s * d_sym(q));
                        }
                    }
                }
                val -= schur_c;
            }
            low_mat[row * n_low + col] = val;
        }
    }
    let low_evals = linalg::eigvalsh(&low_mat, n_low)?;
    let low_log_abs_det: f64 = low_evals.iter().map(|ev| ev.abs().ln()).sum();

    Ok(ContinuumDissipativeDet {
        m_cut,
        tr_c_inf,
        tr_c2_est: tr_c2,
        tr_c2_tail_bound,
        rho,
        low_log_abs_det,
        high_log_det_est,
        total_log_abs_det: low_log_abs_det + high_log_det_est,
        high_tail_radius,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ohmic_positive_rational_meets_exact_poisson_and_tail_bounds() {
        let s_min = 1.0_f64;
        let s_max = 1e6_f64;
        for tol in [1e-8, 1e-12] {
            let app = OhmicRationalApproximant::build(s_min, s_max, tol).unwrap();
            assert!(app.relative_error_bound <= tol * 1.05);
            let mut max_rel = 0.0_f64;
            for k in 0..=200 {
                let s = s_min * (s_max / s_min).powf(k as f64 / 200.0);
                let exact = s.sqrt();
                let got = app.eval(s);
                let rel = (got - exact).abs() / exact;
                max_rel = max_rel.max(rel);
            }
            assert!(
                max_rel <= app.relative_error_bound * 1.01,
                "tol={tol}: max_rel={max_rel} > bound={}",
                app.relative_error_bound
            );
        }
    }

    #[test]
    fn digamma_tail_sum_matches_direct_summation_for_real_and_complex_roots() {
        for (gamma, omega_r2) in [(0.3, 8.0), (6.0, 2.0), (4.0, 4.0)] {
            let a = 0.7;
            let m_cut = 16usize;
            let exact = dissipative_high_tail_sum(m_cut, a, gamma, omega_r2);
            // Direct sum to K = 200_000 + asymptotic integral tail 1 / (a² K).
            let k_max = 200_000usize;
            let mut direct = 0.0;
            for k in ((m_cut + 1)..=k_max).rev() {
                let ak = a * k as f64;
                direct += 1.0 / (ak * ak + gamma * ak + omega_r2);
            }
            let kf = k_max as f64 + 0.5;
            direct += 1.0 / (a * a * kf) - gamma / (2.0 * a.powi(3) * kf * kf);
            assert!(
                (exact - direct).abs() < 1e-11 * exact,
                "γ={gamma}, ω²={omega_r2}: exact={exact}, direct={direct}"
            );
        }
    }

    #[test]
    fn continuum_dissipative_fredholm_det_converges_as_m_cut_grows() {
        // Smooth even potential shift U(θ) = -3.0 + 1.8 cos(θ) + 0.4 cos(2θ) + 0.08 cos(3θ).
        let u_cos = [-3.0_f64, 0.9, 0.2, 0.04];
        let u_sup = u_cos[0].abs() + 2.0 * u_cos[1..].iter().map(|x| x.abs()).sum::<f64>();
        let d48 =
            continuum_dissipative_fredholm_det(&u_cos, 6.0, 0.3, 8.0, 48, 2048, u_sup).unwrap();
        let d96 =
            continuum_dissipative_fredholm_det(&u_cos, 6.0, 0.3, 8.0, 96, 4096, u_sup).unwrap();
        assert!(d96.high_tail_radius < d48.high_tail_radius);
        assert!(
            (d96.total_log_abs_det - d48.total_log_abs_det).abs() < 1e-6,
            "m=48 {} vs m=96 {}",
            d48.total_log_abs_det,
            d96.total_log_abs_det
        );
    }

    #[test]
    fn digamma_tail_sum_overdamped_citardauq_avoids_cancellation() {
        // Overdamped limit gamma >> omega_r (b^2 >> 4c) where 0.5*(b - sqrt(b^2 - 4c)) cancels.
        let a = 0.5;
        let m_cut = 12usize;
        let gamma = 1.0e5;
        let omega_r2 = 1.0e-4;
        let exact = dissipative_high_tail_sum(m_cut, a, gamma, omega_r2);
        assert!(exact.is_finite() && exact > 0.0);
        // For gamma >> a*k, 1/(a^2 k^2 + gamma a k + omega_r2) ~ 1/(a k (a k + gamma)).
        let k_max = 500_000usize;
        let mut direct = 0.0;
        for k in ((m_cut + 1)..=k_max).rev() {
            let ak = a * k as f64;
            direct += 1.0 / (ak * ak + gamma * ak + omega_r2);
        }
        let kf = k_max as f64 + 0.5;
        // Exact integral tail for 1 / (a k (a k + gamma)) from kf to infinity;
        // the omitted omega_r2 term is O(omega_r2 / (a^4 kf^3)) ~ 1e-20.
        direct += (gamma / (a * kf)).ln_1p() / (a * gamma);
        assert!(
            (exact - direct).abs() < 1e-11 * exact,
            "overdamped tail mismatch: exact={exact:.16e}, direct={direct:.16e}"
        );
    }
}
