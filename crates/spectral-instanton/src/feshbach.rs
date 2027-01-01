//! Feshbach–Schur elimination of a high block with deterministic bounds.
//!
//! Split a symmetric operator into retained and high modes,
//! `H = [A C; Cᵀ D]`, with the high block `D = K + V`, `K` diagonal and
//! positive (the Fourier symbol `π²k² + ω²` of a Hill operator) and `V` the
//! coupling that `K` leaves out. With `E = K^{−1/2} V K^{−1/2}` and
//! `η = ‖E‖₂ < 1`, the resolvent is the Neumann series
//!
//! ```text
//! D⁻¹ = K^{−1/2} Σ_j (−E)^j K^{−1/2},
//! ‖D⁻¹ − R_p‖ ≤ η^{p+1} / (λ_min(K) (1 − η))
//! ```
//!
//! for `R_p` the first `p + 1` terms. The retained Schur complement
//! `S = A − C D⁻¹ Cᵀ` is then approximated by `S̃ = A − C R_p Cᵀ` with
//! `‖S − S̃‖ ≤ δ = ‖C‖² ‖D⁻¹ − R_p‖`. If the smallest absolute eigenvalue
//! `g` of `S̃` exceeds `δ`, Weyl's inequality fixes the inertia of `S` to that
//! of `S̃`, and
//!
//! ```text
//! ‖S⁻¹ − S̃⁻¹‖ ≤ δ / (g (g − δ)),
//! |ln|det S| − ln|det S̃|| ≤ r ln(g / (g − δ)).
//! ```
//!
//! The high determinant is `ln det K + ln det(I + E)`, and the trace series
//! of `ln det(I + E)` stopped after `p ≥ 1` terms errs by at most
//! `‖E‖²_F η^{p−1} / ((p + 1)(1 − η))`. These bounds take the coupling
//! between high and low modes into account, which a per-node symbol sum
//! does not. The norms here are computed in floating point from the dense
//! blocks, so the bounds are exact-arithmetic statements about the computed
//! operator, not interval enclosures.
//!
//! Reference: G. Dusson, I. M. Sigal and B. Stamm, Math. Comp. 92, 217
//! (2023), arXiv:2008.10871.

use crate::outward::{div_up, mul_up, neg_ln_one_minus_up, sqrt_up};
use crate::{linalg, SiError};
use rgsafemath_core::expm1_certified;

/// The approximate elimination and its bounds.
#[derive(Debug, Clone)]
pub struct Feshbach {
    /// `S̃ = A − C R_p Cᵀ`, row-major over the retained modes.
    pub schur: Vec<f64>,
    /// `ln det K + Σ_{j≤p} (−1)^{j+1} tr(E^j)/j`.
    pub log_det_high: f64,
    /// `‖E‖₂`.
    pub eta: f64,
    /// Bound on `‖D⁻¹ − R_p‖₂`.
    pub resolvent_error: f64,
    /// Bound on `‖S − S̃‖₂`.
    pub schur_error: f64,
    /// Smallest absolute eigenvalue of `S̃`.
    pub gap: f64,
    /// Negative eigenvalues of `S̃`, equal to those of `S` when certified.
    pub negative: usize,
    /// `ln|det S̃|`.
    pub log_abs_det_schur: f64,
    /// Bounds on `‖S⁻¹ − S̃⁻¹‖₂` and on the two log-determinant errors;
    /// `None` when `g ≤ δ`, where neither the inertia nor the inverse is
    /// certified.
    pub inverse_error: Option<f64>,
    pub log_det_schur_error: Option<f64>,
    pub log_det_high_error: f64,
}

fn sym_norm2(a: &[f64], n: usize) -> Result<f64, SiError> {
    if n == 0 {
        return Ok(0.);
    }
    Ok(linalg::eigvalsh(a, n)?
        .iter()
        .fold(0_f64, |m, x| m.max(x.abs())))
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.; m * n];
    for i in 0..m {
        for l in 0..k {
            let x = a[i * k + l];
            if x == 0. {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += x * b[l * n + j];
            }
        }
    }
    out
}

/// Eliminate the modes not in `low` from the symmetric `h` (`n × n`),
/// with `k_diag` the diagonal reference of the high block in the order of
/// the eliminated indices, and `terms = p ≥ 1` Neumann terms beyond the
/// first. Refused unless `K` is positive and `η < 1`.
pub fn eliminate(
    h: &[f64],
    n: usize,
    low: &[usize],
    k_diag: &[f64],
    terms: usize,
) -> Result<Feshbach, SiError> {
    if h.len() != n * n || h.iter().any(|x| !x.is_finite()) || terms == 0 {
        return Err(SiError::value("invalid Feshbach input"));
    }
    let mut keep = vec![false; n];
    for &i in low {
        if i >= n || keep[i] {
            return Err(SiError::value(
                "retained indices repeat or are out of range",
            ));
        }
        keep[i] = true;
    }
    let high: Vec<usize> = (0..n).filter(|&i| !keep[i]).collect();
    let (r, m) = (low.len(), high.len());
    if k_diag.len() != m || k_diag.iter().any(|x| !(*x > 0.) || !x.is_finite()) {
        return Err(SiError::value(
            "the high reference must be positive, one per high mode",
        ));
    }
    let at = |i: usize, j: usize| h[i * n + j];
    let a: Vec<f64> = (0..r * r).map(|x| at(low[x / r], low[x % r])).collect();
    let c: Vec<f64> = (0..r * m).map(|x| at(low[x / m], high[x % m])).collect();
    // E = K^{-1/2} (D − K) K^{-1/2}.
    let s: Vec<f64> = k_diag.iter().map(|x| x.sqrt().recip()).collect();
    let e: Vec<f64> = (0..m * m)
        .map(|x| {
            let (i, j) = (x / m, x % m);
            let v = at(high[i], high[j]) - if i == j { k_diag[i] } else { 0. };
            s[i] * v * s[j]
        })
        .collect();
    let eta = sym_norm2(&e, m)?;
    if !(eta < 1.) {
        return Err(SiError::runtime(format!(
            "the high block is not dominated by its reference, eta = {eta}"
        )));
    }
    let lam_min = k_diag.iter().cloned().fold(f64::INFINITY, f64::min);
    // Σ_{j=0}^{p} (−E)^j and the trace series, by repeated products.
    let mut sum = linalg::eye(m);
    let mut power = linalg::eye(m);
    let mut log_det_high: f64 = k_diag
        .iter()
        .map(|x| rgsafemath_core::ln_certified(*x))
        .sum();
    for j in 1..=terms {
        power = matmul(&power, &e, m, m, m);
        let sign = if j % 2 == 1 { -1. } else { 1. };
        for (x, y) in sum.iter_mut().zip(&power) {
            *x += sign * y;
        }
        let tr: f64 = (0..m).map(|i| power[i * m + i]).sum();
        log_det_high -= sign * tr / j as f64;
    }
    // R_p = K^{-1/2} sum K^{-1/2}.
    let rp: Vec<f64> = (0..m * m).map(|x| s[x / m] * sum[x] * s[x % m]).collect();
    let resolvent_error = eta.powi(terms as i32 + 1) / (lam_min * (1. - eta));
    let crc = matmul(&matmul(&c, &rp, r, m, m), &transpose(&c, r, m), r, m, r);
    let mut schur: Vec<f64> = a.iter().zip(&crc).map(|(x, y)| x - y).collect();
    let st = transpose(&schur, r, r);
    for (x, y) in schur.iter_mut().zip(st) {
        *x = 0.5 * (*x + y);
    }
    // ‖C‖₂² = ‖C Cᵀ‖₂.
    let cct = matmul(&c, &transpose(&c, r, m), r, m, r);
    let c_norm_sq = sym_norm2(&cct, r)?;
    let schur_error = c_norm_sq * resolvent_error;
    let ev = if r > 0 {
        linalg::eigvalsh(&schur, r)?
    } else {
        vec![]
    };
    let gap = ev.iter().fold(f64::INFINITY, |g, x| g.min(x.abs()));
    let negative = ev.iter().filter(|x| **x < 0.).count();
    let log_abs_det_schur = ev
        .iter()
        .map(|x| rgsafemath_core::ln_certified(x.abs()))
        .sum();
    let (inverse_error, log_det_schur_error) = if gap > schur_error {
        (
            Some(schur_error / (gap * (gap - schur_error))),
            Some(r as f64 * rgsafemath_core::ln_certified(gap / (gap - schur_error))),
        )
    } else {
        (None, None)
    };
    let e_fro_sq: f64 = e.iter().map(|x| x * x).sum();
    let log_det_high_error =
        e_fro_sq * eta.powi(terms as i32 - 1) / ((terms as f64 + 1.) * (1. - eta));
    Ok(Feshbach {
        schur,
        log_det_high,
        eta,
        resolvent_error,
        schur_error,
        gap,
        negative,
        log_abs_det_schur,
        inverse_error,
        log_det_schur_error,
        log_det_high_error,
    })
}

/// Feshbach–Schur elimination of high Fourier modes (`j_low < k <= j_high`)
/// on a sampled periodic Hill operator `−d²/dτ² + W(τ)`, including a
/// projected-subspace NLO propagator tail bound.
#[derive(Debug, Clone)]
pub struct HillFeshbach {
    /// Underlying Feshbach–Schur elimination certificate.
    pub feshbach: Feshbach,
    /// Spatial dimension `d`.
    pub d: usize,
    /// Retained Fourier cutoff `J_low`.
    pub j_low: usize,
    /// High Fourier ceiling `J_high`.
    pub j_high: usize,
    /// Dimension of the retained block `r = d (2 J_low + 1)`.
    pub n_low: usize,
    /// Dimension of the eliminated high block `m = 2 d (J_high − J_low)`.
    pub n_high: usize,
    /// Minimum diagonal symbol `λ_min(K)` on the high block.
    pub k_diag_min: f64,
    /// Spectral norm `‖C‖₂` of the low–high Fourier coupling block.
    pub coupling_norm: f64,
    /// Deterministic upper bound `1 / (λ_min(K)(1 − η))` on `‖D⁻¹‖₂`.
    pub high_resolvent_norm_bound: f64,
    /// Exact high–low Schur shift `ln|det' S̃| − ln|det' A|` omitted by a
    /// diagonal/uncoupled high-mode tail (zero-modes excluded when `zero_tol`
    /// is provided).
    pub schur_coupling_log_det_shift: f64,
    /// Number of retained modes excluded as near-zero (e.g. phase/translation).
    pub zero_modes_excluded: usize,
    /// Smallest absolute non-zero eigenvalue of `S̃` after excluding near-zero modes.
    pub projected_gap: f64,
    /// Certified negative-mode count of `S` on the projected subspace (when
    /// `projected_gap > schur_error`).
    pub projected_negative: usize,
    /// Deterministic bound `δ / (g_proj (g_proj − δ))` on the projected NLO
    /// propagator error `‖S_proj⁻¹ − S̃_proj⁻¹‖₂`, or `None` if uncertified.
    pub projected_inverse_error: Option<f64>,
    /// Certified log-determinant error bound `r_proj ln(g_proj / (g_proj − δ))`
    /// on the projected Schur block.
    pub projected_log_det_error: Option<f64>,
}

/// Apply Feshbach–Schur elimination to the Fourier Hill operator assembled from
/// uniform periodic Hessian samples `w_samples` (`nq × d × d`, row-major) at
/// inverse temperature `beta`, retaining Fourier modes `0..=j_low` and
/// eliminating modes `j_low + 1 ..= j_high` with `terms = p ≥ 1` Neumann terms.
///
/// The high-block diagonal reference `K` is the exact Fourier Matsubara symbol
/// `ν_k² + ω_a²` in the eigenbasis of the mean Hessian `W_0` (falling back to
/// `ν_k²` if any `ν_k² + ω_a² ≤ 0`). If `zero_tol` is `Some(tol)`, modes of `S̃`
/// and `A` with `|λ| ≤ tol` (such as the instanton phase zero mode) are
/// excluded when certifying the projected NLO propagator error `‖S_proj⁻¹ − S̃_proj⁻¹‖₂`.
#[allow(clippy::too_many_arguments)]
pub fn eliminate_hill_samples(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    j_low: usize,
    j_high: usize,
    terms: usize,
    zero_tol: Option<f64>,
) -> Result<HillFeshbach, SiError> {
    if j_high <= j_low {
        return Err(SiError::value(
            "Feshbach Hill elimination requires j_high > j_low",
        ));
    }
    if let Some(tol) = zero_tol {
        if !(tol.is_finite() && tol >= 0.0) {
            return Err(SiError::value("zero_tol must be finite and non-negative"));
        }
    }
    let (h, mean_evals) =
        crate::hill::real_hill_matrix_in_mean_basis(w_samples, nq, d, beta, j_high)?;
    let n = d * (2 * j_high + 1);
    let r = d * (2 * j_low + 1);
    let m = n - r;
    let low: Vec<usize> = (0..r).collect();

    // Build exact Matsubara diagonal symbol K_k = ν_k² + ω_a² on high modes.
    let mut k_diag = Vec::with_capacity(m);
    let mut all_shifted_pos = true;
    for k in (j_low + 1)..=j_high {
        let nu2 = (2.0 * std::f64::consts::PI * k as f64 / beta).powi(2);
        for _sector in 0..2 {
            for &w0 in &mean_evals {
                if !(nu2 + w0).is_finite() || nu2 + w0 <= 0.0 {
                    all_shifted_pos = false;
                }
            }
        }
    }
    for k in (j_low + 1)..=j_high {
        let nu2 = (2.0 * std::f64::consts::PI * k as f64 / beta).powi(2);
        for _sector in 0..2 {
            for &w0 in &mean_evals {
                k_diag.push(if all_shifted_pos { nu2 + w0 } else { nu2 });
            }
        }
    }

    let feshbach = eliminate(&h, n, &low, &k_diag, terms)?;
    let k_diag_min = k_diag.iter().copied().fold(f64::INFINITY, f64::min);
    let high_resolvent_norm_bound = 1.0 / (k_diag_min * (1.0 - feshbach.eta));
    let coupling_norm = if feshbach.resolvent_error > 0.0 {
        (feshbach.schur_error / feshbach.resolvent_error).sqrt()
    } else {
        let c: Vec<f64> = (0..r * m).map(|x| h[(x / m) * n + r + x % m]).collect();
        let cct = matmul(&c, &transpose(&c, r, m), r, m, r);
        sym_norm2(&cct, r)?.sqrt()
    };

    // Compare bare retained block A against Schur-corrected block S̃.
    let a: Vec<f64> = (0..r * r).map(|x| h[(x / r) * n + x % r]).collect();
    let ev_a = linalg::eigvalsh(&a, r)?;
    let ev_s = linalg::eigvalsh(&feshbach.schur, r)?;
    let tol = zero_tol.unwrap_or(0.0);
    let kept_s: Vec<f64> = ev_s.iter().copied().filter(|x| x.abs() > tol).collect();
    let kept_a: Vec<f64> = ev_a.iter().copied().filter(|x| x.abs() > tol).collect();
    let zero_modes_excluded = r.saturating_sub(kept_s.len());
    let log_det_s_proj: f64 = kept_s
        .iter()
        .map(|x| rgsafemath_core::ln_certified(x.abs()))
        .sum();
    let log_det_a_proj: f64 = kept_a
        .iter()
        .map(|x| rgsafemath_core::ln_certified(x.abs()))
        .sum();
    let schur_coupling_log_det_shift = log_det_s_proj - log_det_a_proj;

    let projected_gap = kept_s.iter().fold(f64::INFINITY, |g, x| g.min(x.abs()));
    let projected_negative = kept_s.iter().filter(|x| **x < 0.0).count();
    let (projected_inverse_error, projected_log_det_error) = if projected_gap.is_finite()
        && projected_gap > feshbach.schur_error
    {
        (
            Some(feshbach.schur_error / (projected_gap * (projected_gap - feshbach.schur_error))),
            Some(
                kept_s.len() as f64
                    * rgsafemath_core::ln_certified(
                        projected_gap / (projected_gap - feshbach.schur_error),
                    ),
            ),
        )
    } else {
        (None, None)
    };

    Ok(HillFeshbach {
        feshbach,
        d,
        j_low,
        j_high,
        n_low: r,
        n_high: m,
        k_diag_min,
        coupling_norm,
        high_resolvent_norm_bound,
        schur_coupling_log_det_shift,
        zero_modes_excluded,
        projected_gap,
        projected_negative,
        projected_inverse_error,
        projected_log_det_error,
    })
}

fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// Eigenvector-free signed covariance-factor coupling on a perturbed signed
/// Schur complement `S = S̃ + ΔS` with `‖ΔS‖₂ ≤ δ_S < g = σ_min(S̃)`.
///
/// Factoring `S̃⁻¹ = L J Lᵀ` (`J = diag(±1)`) and setting `T = L J^{1/2}`
/// (real columns for `J_a = +1`, purely imaginary columns for `J_a = −1`),
/// `Tᵀ S T = I + F` with `F = Tᵀ ΔS T` satisfies `‖F‖₂ ≤ δ_S / g < 1`, so
/// the exact formal covariance factor `T (I + F)^{-1/2}` is analytic without
/// differentiating eigenvectors across near-degeneracies and obeys
/// `‖T (I + F)^{-1/2} − T‖₂ ≤ ‖T‖₂ [(1 − δ_S / g)^{-1/2} − 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SignedFactorCoupling {
    /// Dimension `r` of the retained Schur block.
    pub r: usize,
    /// Signs `J_a ∈ {−1, +1}` of the eigenvalues of `S̃`.
    pub signs: Vec<i8>,
    /// Real magnitude factor `L` (`r × r`, row-major) with `S̃⁻¹ = L J Lᵀ`.
    pub factor_l: Vec<f64>,
    /// Spectral norm `‖T‖₂ = ‖L‖₂ = g^{-1/2}`.
    pub t_norm: f64,
    /// Dimensionless coupling ratio `ρ = δ_S / g < 1` bounding `‖F‖₂`.
    pub f_norm_bound: f64,
    /// Certified factor-difference bound `‖T (I + F)^{-1/2} − T‖₂ ≤ ‖T‖₂ [(1 − ρ)^{-1/2} − 1]`.
    pub factor_error_bound: f64,
}

/// Construct the signed covariance factor `T = L J^{1/2}` of `S̃` and certify
/// its perturbation bound against any symmetric `S` with `‖S − S̃‖₂ ≤ schur_error`.
pub fn signed_factor_coupling(
    s_tilde: &[f64],
    r: usize,
    schur_error: f64,
) -> Result<SignedFactorCoupling, SiError> {
    if r == 0
        || s_tilde.len() != r * r
        || !schur_error.is_finite()
        || schur_error < 0.0
        || s_tilde.iter().any(|x| !x.is_finite())
    {
        return Err(SiError::value("invalid signed_factor_coupling input"));
    }
    let (evals, evecs) = linalg::eigh(s_tilde, r)?;
    let gap = evals.iter().fold(f64::INFINITY, |g, x| g.min(x.abs()));
    if !gap.is_finite() || gap <= schur_error || gap == 0.0 {
        return Err(SiError::runtime(
            "signed_factor_coupling requires gap > schur_error",
        ));
    }
    let mut signs = Vec::with_capacity(r);
    let mut factor_l = vec![0.0; r * r];
    for a in 0..r {
        let lam = evals[a];
        signs.push(if lam < 0.0 { -1 } else { 1 });
        let inv_sqrt = 1.0 / lam.abs().sqrt();
        for i in 0..r {
            factor_l[i * r + a] = evecs[i * r + a] * inv_sqrt;
        }
    }
    let t_norm = 1.0 / gap.sqrt();
    let f_norm_bound = div_up(schur_error, gap);
    // (1 − ρ)^{-1/2} − 1 = expm1(−½ ln(1 − ρ)) keeps the digits of a small ρ.
    let growth = expm1_certified(0.5 * neg_ln_one_minus_up(f_norm_bound)).next_up();
    let factor_error_bound = mul_up(sqrt_up(div_up(1.0, gap)), growth);
    Ok(SignedFactorCoupling {
        r,
        signs,
        factor_l,
        t_norm,
        f_norm_bound,
        factor_error_bound,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
        }
    }

    /// A Hill-like operator: retained modes with a signed spectrum, high
    /// modes with a growing positive symbol, random symmetric coupling.
    fn operator(rng: &mut Lcg, r: usize, m: usize, coupling: f64) -> (Vec<f64>, Vec<f64>) {
        let n = r + m;
        let mut h = vec![0.; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = coupling * rng.next();
                h[i * n + j] = v;
                h[j * n + i] = v;
            }
        }
        for i in 0..r {
            h[i * n + i] += if i == 0 { -1.5 } else { 1. + i as f64 };
        }
        let mut k = vec![0.; m];
        for (a, kk) in k.iter_mut().enumerate() {
            let sym = (std::f64::consts::PI * (r + a + 1) as f64).powi(2);
            *kk = sym;
            h[(r + a) * n + r + a] += sym;
        }
        (h, k)
    }

    fn exact(h: &[f64], n: usize, r: usize) -> (Vec<f64>, Vec<f64>, f64) {
        let m = n - r;
        let d: Vec<f64> = (0..m * m).map(|x| h[(r + x / m) * n + r + x % m]).collect();
        let c: Vec<f64> = (0..r * m).map(|x| h[(x / m) * n + r + x % m]).collect();
        let a: Vec<f64> = (0..r * r).map(|x| h[(x / r) * n + x % r]).collect();
        let dinv_ct = linalg::solve_columns(&d, m, &transpose(&c, r, m), r).unwrap();
        let s: Vec<f64> = a
            .iter()
            .zip(matmul(&c, &dinv_ct, r, m, r))
            .map(|(x, y)| x - y)
            .collect();
        let ld = linalg::eigvalsh(&d, m)
            .unwrap()
            .iter()
            .map(|x| x.ln())
            .sum();
        (s, d, ld)
    }

    #[test]
    fn bounds_hold_against_the_dense_elimination() {
        let mut rng = Lcg(3);
        let (r, m) = (4, 12);
        let n = r + m;
        for coupling in [0.5, 3.0, 12.0] {
            let (h, k) = operator(&mut rng, r, m, coupling);
            let (s, _, ld_exact) = exact(&h, n, r);
            let low: Vec<usize> = (0..r).collect();
            for p in [1, 2, 4, 8] {
                let f = eliminate(&h, n, &low, &k, p).unwrap();
                let diff: Vec<f64> = s.iter().zip(&f.schur).map(|(x, y)| x - y).collect();
                let err = sym_norm2(&diff, r).unwrap();
                assert!(
                    err <= f.schur_error * (1. + 1e-10) + 1e-13,
                    "{coupling} {p}: {err} > {}",
                    f.schur_error
                );
                assert!((f.log_det_high - ld_exact).abs() <= f.log_det_high_error + 1e-11);
                let ev = linalg::eigvalsh(&s, r).unwrap();
                let ld_s: f64 = ev.iter().map(|x| x.abs().ln()).sum();
                if let Some(b) = f.log_det_schur_error {
                    assert_eq!(f.negative, ev.iter().filter(|x| **x < 0.).count());
                    assert!((f.log_abs_det_schur - ld_s).abs() <= b + 1e-12);
                    let inv_exact = linalg::solve_columns(&s, r, &linalg::eye(r), r).unwrap();
                    let inv_approx =
                        linalg::solve_columns(&f.schur, r, &linalg::eye(r), r).unwrap();
                    let d: Vec<f64> = inv_exact
                        .iter()
                        .zip(&inv_approx)
                        .map(|(x, y)| x - y)
                        .collect();
                    assert!(
                        sym_norm2(&d, r).unwrap()
                            <= f.inverse_error.unwrap() * (1. + 1e-10) + 1e-13
                    );
                }
            }
        }
    }

    #[test]
    fn more_terms_tighten_the_bound_geometrically() {
        let mut rng = Lcg(9);
        let (h, k) = operator(&mut rng, 3, 10, 5.0);
        let low = [0, 1, 2];
        let b: Vec<f64> = [1, 2, 3, 4]
            .iter()
            .map(|&p| eliminate(&h, 13, &low, &k, p).unwrap().schur_error)
            .collect();
        let eta = eliminate(&h, 13, &low, &k, 1).unwrap().eta;
        for w in b.windows(2) {
            assert!((w[1] / w[0] - eta).abs() < 1e-12);
        }
        // At four terms the bound is far below the gap, so the inertia of
        // the exact Schur complement is certified.
        let f = eliminate(&h, 13, &low, &k, 4).unwrap();
        assert!(f.inverse_error.is_some());
        let (s, _, _) = exact(&h, 13, 3);
        let neg = linalg::eigvalsh(&s, 3)
            .unwrap()
            .iter()
            .filter(|x| **x < 0.)
            .count();
        assert_eq!(f.negative, neg);
    }

    #[test]
    fn a_reference_that_does_not_dominate_is_refused() {
        let mut rng = Lcg(1);
        let (h, _) = operator(&mut rng, 2, 4, 1.0);
        assert!(eliminate(&h, 6, &[0, 1], &[1e-3; 4], 2).is_err());
        assert!(eliminate(&h, 6, &[0, 1], &[-1.; 4], 2).is_err());
    }

    #[test]
    fn hill_operator_feshbach_certifies_inertia_and_projected_inverse() {
        // 2D coupled periodic Hill curvature W(tau) resembling an Eckart barrier
        // coupled to a perpendicular oscillator along a bounce orbit.
        let nq = 64usize;
        let d = 2usize;
        let beta = 9.0_f64;
        let mut w_samples = vec![0.0; nq * d * d];
        for t in 0..nq {
            let theta = 2.0 * std::f64::consts::PI * (t as f64) / (nq as f64);
            // Localized negative-curvature barrier well near theta = 0, pi
            let sech2 = 1.0 / (1.8 * theta.sin()).cosh().powi(2);
            let w00 = 0.35 - 1.6 * sech2 + 0.12 * (2.0 * theta).cos();
            let w11 = 2.4 + 0.45 * (2.0 * theta).cos() + 0.15 * (4.0 * theta).cos();
            let w01 = 0.35 * theta.cos() + 0.18 * (3.0 * theta).cos();
            let base = t * d * d;
            w_samples[base] = w00;
            w_samples[base + 1] = w01;
            w_samples[base + 2] = w01;
            w_samples[base + 3] = w11;
        }
        let j_low = 4;
        let j_high = 12;
        let (h_full, _) =
            crate::hill::real_hill_matrix_in_mean_basis(&w_samples, nq, d, beta, j_high).unwrap();
        let n = d * (2 * j_high + 1);
        let r = d * (2 * j_low + 1);
        let (s_exact, _, ld_exact) = exact(&h_full, n, r);
        let inv_exact = linalg::solve_columns(&s_exact, r, &linalg::eye(r), r).unwrap();

        let mut prev_err = f64::INFINITY;
        for p in [1, 2, 4, 8] {
            let hf =
                eliminate_hill_samples(&w_samples, nq, d, beta, j_low, j_high, p, None).unwrap();
            assert!(hf.feshbach.eta < 1.0 && hf.feshbach.eta > 0.0);
            let diff: Vec<f64> = s_exact
                .iter()
                .zip(&hf.feshbach.schur)
                .map(|(x, y)| x - y)
                .collect();
            let err_s = sym_norm2(&diff, r).unwrap();
            assert!(
                err_s <= hf.feshbach.schur_error * (1.0 + 1e-10) + 1e-13,
                "p={p}: err_s={err_s} > bound={}",
                hf.feshbach.schur_error
            );
            assert!(
                (hf.feshbach.log_det_high - ld_exact).abs()
                    <= hf.feshbach.log_det_high_error + 1e-11
            );
            let inv_approx =
                linalg::solve_columns(&hf.feshbach.schur, r, &linalg::eye(r), r).unwrap();
            let inv_diff: Vec<f64> = inv_exact
                .iter()
                .zip(&inv_approx)
                .map(|(x, y)| x - y)
                .collect();
            let err_inv = sym_norm2(&inv_diff, r).unwrap();
            let inv_bound = hf.projected_inverse_error.unwrap();
            assert!(
                err_inv <= inv_bound * (1.0 + 1e-10) + 1e-13,
                "p={p}: err_inv={err_inv} > bound={inv_bound}"
            );
            assert!(hf.feshbach.schur_error < prev_err);
            prev_err = hf.feshbach.schur_error;
            // High-low coupling shifts ln|det S| relative to bare retained block A.
            assert!(hf.schur_coupling_log_det_shift.abs() > 1e-6);
        }
    }

    #[test]
    fn the_factor_error_bound_is_not_below_its_exact_value() {
        // The smallest binary64 at or above `(1 - x)^(-1/2) - 1`, from mpmath.
        for (ratio, exact) in [
            (1.0e-17, 5.000_000_000_000_001e-18),
            (1.017e-6, 5.085_003_878_587_037e-7),
            (0.05, 0.025_978_352_085_154_1),
        ] {
            let bound = signed_factor_coupling(&[1.0], 1, ratio)
                .unwrap()
                .factor_error_bound;
            assert!(bound >= exact, "{ratio:e}: {bound:e} is below {exact:e}");
            assert!(bound <= exact * (1.0 + 2e-15), "{ratio:e}: {bound:e}");
        }
    }

    #[test]
    fn signed_factor_coupling_bounds_indefinite_near_degenerate_schur_without_eigenvector_tracking()
    {
        // Indefinite 3x3 Schur block with near-degenerate positive eigenvalues (1.0, 1.0 + 1e-6)
        // and one negative saddle mode (-0.8): eigenvector derivatives blow up as 1e6, yet
        // the complex-symmetric factor T (I + F)^{-1/2} stays smooth and obeys its bound.
        let r = 3;
        let s_tilde = vec![-0.8, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 + 1e-6];
        let delta_s = vec![
            0.004, -0.007, 0.003, -0.007, 0.005, 0.009, 0.003, 0.009, -0.006,
        ];
        let delta_norm = sym_norm2(&delta_s, r).unwrap();
        let cpl = signed_factor_coupling(&s_tilde, r, delta_norm).unwrap();
        assert_eq!(cpl.signs, vec![-1, 1, 1]);
        assert!(cpl.f_norm_bound < 0.05);

        // Compute complex matrix F = T^T ΔS T directly (T_a = L_a for J=+1, i L_a for J=-1)
        // and evaluate exact binomial series (I + F)^{-1/2} - I to 30 terms.
        let mut f_re = vec![0.0; r * r];
        let mut f_im = vec![0.0; r * r];
        for a in 0..r {
            for b in 0..r {
                let mut s = 0.0;
                for i in 0..r {
                    for j in 0..r {
                        s += cpl.factor_l[i * r + a] * delta_s[i * r + j] * cpl.factor_l[j * r + b];
                    }
                }
                match (cpl.signs[a], cpl.signs[b]) {
                    (1, 1) => f_re[a * r + b] = s,
                    (-1, -1) => f_re[a * r + b] = -s,
                    _ => f_im[a * r + b] = s,
                }
            }
        }
        // Series sum_{k>=1} binom(-1/2, k) F^k; compute Frobenius norm of T * diff (>= spectral norm).
        let mut pow_re = f_re.clone();
        let mut pow_im = f_im.clone();
        let mut acc_re = vec![0.0; r * r];
        let mut acc_im = vec![0.0; r * r];
        let mut coeff = -0.5;
        for k in 1..=30 {
            for idx in 0..r * r {
                acc_re[idx] += coeff * pow_re[idx];
                acc_im[idx] += coeff * pow_im[idx];
            }
            let mut next_re = vec![0.0; r * r];
            let mut next_im = vec![0.0; r * r];
            for i in 0..r {
                for j in 0..r {
                    for l in 0..r {
                        next_re[i * r + j] += pow_re[i * r + l] * f_re[l * r + j]
                            - pow_im[i * r + l] * f_im[l * r + j];
                        next_im[i * r + j] += pow_re[i * r + l] * f_im[l * r + j]
                            + pow_im[i * r + l] * f_re[l * r + j];
                    }
                }
            }
            pow_re = next_re;
            pow_im = next_im;
            coeff *= (-0.5 - k as f64) / ((k + 1) as f64);
        }
        // Multiply by T = L J^{1/2} on the left and verify ‖T ((I+F)^{-1/2} - I)‖_2 <= bound.
        let mut td_re = vec![0.0; r * r];
        let mut td_im = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..r {
                for a in 0..r {
                    let l_ia = cpl.factor_l[i * r + a];
                    if cpl.signs[a] == 1 {
                        td_re[i * r + j] += l_ia * acc_re[a * r + j];
                        td_im[i * r + j] += l_ia * acc_im[a * r + j];
                    } else {
                        td_re[i * r + j] -= l_ia * acc_im[a * r + j];
                        td_im[i * r + j] += l_ia * acc_re[a * r + j];
                    }
                }
            }
        }
        // Exact spectral norm via largest singular value of Hermitian (T Δ)† (T Δ) -> upper-bounded
        // by Frobenius norm, and even better compute exact Hermitian gram matrix norm via 2r×2r real eigh.
        let mut g_re = vec![0.0; r * r];
        let mut g_im = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..r {
                for k in 0..r {
                    g_re[i * r + j] +=
                        td_re[k * r + i] * td_re[k * r + j] + td_im[k * r + i] * td_im[k * r + j];
                    g_im[i * r + j] +=
                        td_re[k * r + i] * td_im[k * r + j] - td_im[k * r + i] * td_re[k * r + j];
                }
            }
        }
        let mut real_gram = vec![0.0; 4 * r * r];
        for i in 0..r {
            for j in 0..r {
                real_gram[i * (2 * r) + j] = g_re[i * r + j];
                real_gram[i * (2 * r) + (r + j)] = -g_im[i * r + j];
                real_gram[(r + i) * (2 * r) + j] = g_im[i * r + j];
                real_gram[(r + i) * (2 * r) + (r + j)] = g_re[i * r + j];
            }
        }
        let evals = linalg::eigvalsh(&real_gram, 2 * r).unwrap();
        let actual_norm2 = evals
            .iter()
            .fold(0.0_f64, |acc, x| acc.max(x.max(0.0)))
            .sqrt();
        assert!(
            actual_norm2 <= cpl.factor_error_bound * (1.0 + 1e-12),
            "actual={actual_norm2} > bound={}",
            cpl.factor_error_bound
        );
        assert!(actual_norm2 > 0.1 * cpl.factor_error_bound);
    }
}
