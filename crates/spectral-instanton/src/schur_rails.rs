//! Finite-error, signed Schur-complement rails and structured Loewner envelope.
//!
//! Consider a symmetric block matrix `K = [P B; B^T C]` with nonsingular `P`
//! (`p x p`, any inertia), `B` (`p x q`), and symmetric `C` (`q x q`), subject
//! to a structured symmetric perturbation box
//!
//! ```text
//! E(J) = [U; V^T] J [U; V^T]^T,   -I <= J <= I,
//! ```
//!
//! with `U` (`p x r`) and `V` (`r x q`). Let `X = P^-1 B`, `Y = P^-1 U`,
//! `D = U^T P^-1 U`, `Z = V - U^T X`, and `S = C - B^T P^-1 B`.
//! Whenever `||D||_2 < 1`, every perturbed pivot `P + U J U^T` is nonsingular
//! with unchanged inertia, and the exact Schur complement `S(J)` satisfies the
//! sharp signed Loewner rails:
//!
//! ```text
//! S - Z^T (I - D)^-1 Z <= S(J) <= S + Z^T (I + D)^-1 Z
//! ```
//!
//! and the symmetric finite-error envelope `-H <= S(J) - Q_f <= +H`, where
//!
//! ```text
//! H = (G_f + rz * I) / (1 - eta) + c0 * I,
//! ```
//!
//! certified from untrusted solves `X`, `Y`, exact single-rounding residuals
//! `R_X = B - P X` and `R_Y = U - P Y` via `rgsafemath_core::gemm_exact_residual`,
//! exact symmetric congruence `Q = sym(C - B^T X - X^T R_X)`, and a verified
//! lower bound `g <= min_i |lambda_i(P)|`.

use ndarray::Array2;
use rgsafemath_core::gemm_exact_residual;

use crate::linalg::eigvalsh_values;
use crate::outward::{add_up, div_up, mul_up, sqrt_up, sub_down};

const SUBMIN: f64 = f64::from_bits(1);

#[inline(always)]
fn sub_up(left: f64, right: f64) -> f64 {
    add_up(left, -right)
}

#[inline(always)]
fn single_rounding_radius(v: f64) -> f64 {
    let av = v.abs();
    mul_up(0.5, sub_up(av.next_up(), av)).max(SUBMIN)
}

/// Error returned by Schur-complement rail certification routines.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SchurRailsError {
    /// Incompatible matrix shapes or zero dimensions.
    Shape,
    /// Input matrix contains NaN/infinity, or `P`/`C` is not exact symmetric.
    InvalidInput,
    /// Could not verify a strictly positive spectral gap `g <= min |lambda(P)|`.
    NoVerifiedGap,
    /// Structured perturbation failed contraction (`eta >= 1` or non-finite).
    EtaNotContracting,
    /// Untrusted linear solve failed.
    ProposalSolveFailed,
}

impl std::fmt::Display for SchurRailsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible Schur-rails matrix dimensions"),
            Self::InvalidInput => {
                f.write_str("Schur-rails inputs must be finite with exact symmetric P and C")
            }
            Self::NoVerifiedGap => f.write_str("no verified positive spectral gap for pivot P"),
            Self::EtaNotContracting => {
                f.write_str("perturbation contraction parameter eta >= 1 (or non-finite)")
            }
            Self::ProposalSolveFailed => f.write_str("untrusted proposal solve for P failed"),
        }
    }
}

impl std::error::Error for SchurRailsError {}

/// Certified finite-error Schur-complement Loewner envelope around `center`.
///
/// For every symmetric `-I <= J <= I`, the exact perturbed Schur complement
/// `S(J)` satisfies `-H <= S(J) - center <= +H` in Loewner order, where
/// `H = (gram + rz * I) / (1 - eta) + c0 * I` evaluated in exact real arithmetic.
#[derive(Clone, Debug, PartialEq)]
pub struct SchurRailsCert {
    /// Retained block dimension `q`.
    pub q: usize,
    /// Verified spectral gap `g <= min_i |lambda_i(P)|`.
    pub gap: f64,
    /// Verified upper bound `eta >= ||U^T P^-1 U||_2` (strictly `< 1`).
    pub eta: f64,
    /// Verified upper bound on `||B - P X||_F`.
    pub residual_frob: f64,
    /// Additive diagonal center residual `c0 = ||R_X||_F^2 / g + q_err`.
    pub c0: f64,
    /// Additive diagonal Gram residual `rz = 2 ||Z_hat||_F e_Z + e_Z^2 + g_err`.
    pub rz: f64,
    /// Outward upper bound on `2 * tr(H)`.
    pub trace_width: f64,
    /// Reference scalar-norm independent linear trace bound `2 * q * ||L^T L||_2 * (1 + ||X||_2^2)`.
    pub scalar_trace_bound: f64,
    /// Exact-symmetric binary64 center matrix `Q_f` (`q x q`).
    pub center: Array2<f64>,
    /// Exact-symmetric binary64 correlated Gram factor `G_f` (`q x q`).
    pub gram: Array2<f64>,
}

impl SchurRailsCert {
    /// Ratio `scalar_trace_bound / trace_width` quantifying how much tighter
    /// the structured Loewner envelope is than an uncorrelated scalar norm bound.
    #[must_use]
    pub fn structured_vs_scalar_ratio(&self) -> Option<f64> {
        if self.trace_width.is_finite()
            && self.trace_width > 0.0
            && self.scalar_trace_bound.is_finite()
        {
            Some(self.scalar_trace_bound / self.trace_width)
        } else {
            None
        }
    }

    /// Materialize a conservative symmetric binary64 matrix `H_mat` (`q x q`)
    /// satisfying `H_mat >= H = (gram + rz * I) / (1 - eta) + c0 * I` in Loewner order.
    #[must_use]
    pub fn materialize_majorant(&self) -> Option<Array2<f64>> {
        let q = self.q;
        let denom_lo = sub_down(1.0, self.eta);
        if denom_lo.is_nan() || denom_lo <= 0.0 {
            return None;
        }
        let gram = to_row_major(&self.gram);
        let mut h = vec![0.0_f64; q * q];
        let mut row_err_max = 0.0_f64;
        for i in 0..q {
            let mut row_err = 0.0_f64;
            for j in 0..q {
                let gij = gram[i * q + j];
                let (val, e_ij) = if i == j {
                    let num_hi = add_up(gij, self.rz);
                    let div_hi = div_up(num_hi, denom_lo);
                    let v = add_up(div_hi, self.c0);
                    (v, 0.0)
                } else {
                    let v = gij / denom_lo;
                    let lo = if gij >= 0.0 {
                        gij / denom_lo
                    } else {
                        div_up(gij, denom_lo)
                    };
                    let hi = if gij >= 0.0 {
                        div_up(gij, denom_lo)
                    } else {
                        gij / denom_lo
                    };
                    let d1 = sub_up(v.abs(), lo.abs()).max(sub_up(lo.abs(), v.abs()));
                    let d2 = sub_up(hi.abs(), v.abs()).max(sub_up(v.abs(), hi.abs()));
                    let err = add_up(d1.max(d2), single_rounding_radius(v));
                    (v, err)
                };
                if !val.is_finite() || !e_ij.is_finite() {
                    return None;
                }
                h[i * q + j] = val;
                row_err = add_up(row_err, e_ij);
            }
            if row_err > row_err_max {
                row_err_max = row_err;
            }
        }
        for i in 0..q {
            h[i * q + i] = add_up(h[i * q + i], row_err_max);
            if !h[i * q + i].is_finite() {
                return None;
            }
            for j in (i + 1)..q {
                h[j * q + i] = h[i * q + j];
            }
        }
        Array2::from_shape_vec((q, q), h).ok()
    }
}

/// Sharp signed Schur-complement rails `S - lower_shift <= S(J) <= S + upper_shift`,
/// where `lower_shift = Z^T (I - D)^-1 Z` and `upper_shift = Z^T (I + D)^-1 Z`.
#[derive(Clone, Debug, PartialEq)]
pub struct SharpSchurRails {
    pub center: Array2<f64>,
    pub lower_shift: Array2<f64>,
    pub upper_shift: Array2<f64>,
    pub gram: Array2<f64>,
    pub eta: f64,
    pub trace_rail: f64,
    pub trace_symmetric: f64,
    pub scalar_trace: f64,
}

fn to_row_major(mat: &Array2<f64>) -> Vec<f64> {
    let (m, n) = mat.dim();
    let mut out = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            out.push(mat[(i, j)]);
        }
    }
    out
}

fn check_exact_symmetric(n: usize, a: &[f64]) -> bool {
    for i in 0..n {
        if !a[i * n + i].is_finite() {
            return false;
        }
        for j in (i + 1)..n {
            let aij = a[i * n + j];
            let aji = a[j * n + i];
            if !aij.is_finite() || aij.to_bits() != aji.to_bits() {
                return false;
            }
        }
    }
    true
}

fn verified_gershgorin_or_diag_gap(p: usize, mat: &[f64]) -> Option<f64> {
    let mut g = f64::INFINITY;
    let mut is_diag = true;
    for i in 0..p {
        let mut off = 0.0_f64;
        for j in 0..p {
            if i != j {
                let v = mat[i * p + j].abs();
                if v != 0.0 {
                    is_diag = false;
                }
                off = add_up(off, v);
            }
        }
        let row_floor = sub_down(mat[i * p + i], off);
        if row_floor < g {
            g = row_floor;
        }
    }
    if g.is_finite() && g > 0.0 {
        return Some(g);
    }
    if is_diag {
        let mut min_abs = f64::INFINITY;
        for i in 0..p {
            let v = mat[i * p + i].abs();
            if v < min_abs {
                min_abs = v;
            }
        }
        if min_abs.is_finite() && min_abs > 0.0 {
            return Some(min_abs);
        }
    }
    None
}

fn frob_upper_exact(a: &[f64]) -> Option<f64> {
    let mut s = 0.0_f64;
    for &v in a {
        if !v.is_finite() {
            return None;
        }
        let av = v.abs();
        s = add_up(s, mul_up(av, av));
    }
    let r = sqrt_up(s);
    if r.is_finite() {
        Some(r)
    } else {
        None
    }
}

fn frob_upper_with_err(a: &[f64], err: &[f64]) -> Option<f64> {
    let mut s = 0.0_f64;
    for (&v, &e) in a.iter().zip(err.iter()) {
        if !v.is_finite() || !e.is_finite() {
            return None;
        }
        let hi = add_up(v.abs(), e);
        s = add_up(s, mul_up(hi, hi));
    }
    let r = sqrt_up(s);
    if r.is_finite() {
        Some(r)
    } else {
        None
    }
}

fn transpose_rm(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

fn symmetric_spectral_norm(n: usize, sym: &[f64]) -> f64 {
    if let Ok(eigs) = eigvalsh_values(sym, n) {
        return eigs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    }
    let mut max_row = 0.0_f64;
    for i in 0..n {
        let s: f64 = (0..n).map(|j| sym[i * n + j].abs()).sum();
        max_row = max_row.max(s);
    }
    max_row
}

fn scalar_linear_trace_comparator(
    p: usize,
    q: usize,
    r: usize,
    u: &[f64],
    v: &[f64],
    x: &[f64],
) -> f64 {
    // L = [U; V^T] has shape (p + q) x r, so L^T L = U^T U + V V^T (r x r).
    let mut ltl = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in 0..=i {
            let mut s = 0.0_f64;
            for k in 0..p {
                s += u[k * r + i] * u[k * r + j];
            }
            for k in 0..q {
                s += v[i * q + k] * v[j * q + k];
            }
            ltl[i * r + j] = s;
            ltl[j * r + i] = s;
        }
    }
    let op_ltl = symmetric_spectral_norm(r, &ltl);

    // ||X||_2^2 = ||X^T X||_2 (q x q).
    let mut xtx = vec![0.0_f64; q * q];
    for i in 0..q {
        for j in 0..=i {
            let mut s = 0.0_f64;
            for k in 0..p {
                s += x[k * q + i] * x[k * q + j];
            }
            xtx[i * q + j] = s;
            xtx[j * q + i] = s;
        }
    }
    let op_x2 = symmetric_spectral_norm(q, &xtx);
    2.0 * (q as f64) * op_ltl * (1.0 + op_x2)
}

/// Untrusted dense symmetric linear solve (`P X = RHS`, row-major) via Cholesky
/// when SPD or Gaussian elimination with partial pivoting otherwise.
fn solve_symmetric_proposal(p: usize, nrhs: usize, p_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; p * p];
    let mut spd_ok = true;
    for i in 0..p {
        for j in 0..=i {
            let mut sum = p_mat[i * p + j];
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    spd_ok = false;
                    break;
                }
                l[i * p + i] = sum.sqrt();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
        if !spd_ok {
            break;
        }
    }
    if spd_ok {
        let mut x = rhs.to_vec();
        for col in 0..nrhs {
            for i in 0..p {
                let mut s = x[i * nrhs + col];
                for k in 0..i {
                    s -= l[i * p + k] * x[k * nrhs + col];
                }
                x[i * nrhs + col] = s / l[i * p + i];
            }
            for i in (0..p).rev() {
                let mut s = x[i * nrhs + col];
                for k in (i + 1)..p {
                    s -= l[k * p + i] * x[k * nrhs + col];
                }
                x[i * nrhs + col] = s / l[i * p + i];
            }
        }
        if x.iter().all(|w| w.is_finite()) {
            return Some(x);
        }
    }

    let mut a = p_mat.to_vec();
    let mut b = rhs.to_vec();
    for k in 0..p {
        let mut piv = k;
        let mut max_v = a[k * p + k].abs();
        for i in (k + 1)..p {
            let v = a[i * p + k].abs();
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        if !max_v.is_finite() || max_v <= 0.0 {
            return None;
        }
        if piv != k {
            for j in k..p {
                a.swap(k * p + j, piv * p + j);
            }
            for j in 0..nrhs {
                b.swap(k * nrhs + j, piv * nrhs + j);
            }
        }
        let diag = a[k * p + k];
        for i in (k + 1)..p {
            let f = a[i * p + k] / diag;
            a[i * p + k] = 0.0;
            for j in (k + 1)..p {
                a[i * p + j] -= f * a[k * p + j];
            }
            for j in 0..nrhs {
                b[i * nrhs + j] -= f * b[k * nrhs + j];
            }
        }
    }
    for i in (0..p).rev() {
        let diag = a[i * p + i];
        for col in 0..nrhs {
            let mut s = b[i * nrhs + col];
            for j in (i + 1)..p {
                s -= a[i * p + j] * b[j * nrhs + col];
            }
            let val = s / diag;
            if !val.is_finite() {
                return None;
            }
            b[i * nrhs + col] = val;
        }
    }
    Some(b)
}

/// Certify the finite-error structured Schur-complement envelope for
/// `K = [P B; B^T C]` under perturbation `E(J) = [U; V^T] J [U; V^T]^T` (`-I <= J <= I`),
/// given untrusted approximate solves `X ≈ P^-1 B` and `Y ≈ P^-1 U`.
#[allow(clippy::too_many_arguments)]
pub fn certify_schur_rails(
    p_mat: &Array2<f64>,
    b: &Array2<f64>,
    c: &Array2<f64>,
    u: &Array2<f64>,
    v: &Array2<f64>,
    x: &Array2<f64>,
    y: &Array2<f64>,
    verified_gap: Option<f64>,
) -> Result<SchurRailsCert, SchurRailsError> {
    let (p, p2) = p_mat.dim();
    let (bp, q) = b.dim();
    let (cq1, cq2) = c.dim();
    let (up, r) = u.dim();
    let (vr, vq) = v.dim();
    if p == 0
        || q == 0
        || r == 0
        || p != p2
        || bp != p
        || cq1 != q
        || cq2 != q
        || up != p
        || vr != r
        || vq != q
        || x.dim() != (p, q)
        || y.dim() != (p, r)
    {
        return Err(SchurRailsError::Shape);
    }

    let p_rm = to_row_major(p_mat);
    let b_rm = to_row_major(b);
    let c_rm = to_row_major(c);
    let u_rm = to_row_major(u);
    let v_rm = to_row_major(v);
    let x_rm = to_row_major(x);
    let y_rm = to_row_major(y);

    if !check_exact_symmetric(p, &p_rm) || !check_exact_symmetric(q, &c_rm) {
        return Err(SchurRailsError::InvalidInput);
    }
    if !b_rm.iter().all(|w| w.is_finite())
        || !u_rm.iter().all(|w| w.is_finite())
        || !v_rm.iter().all(|w| w.is_finite())
        || !x_rm.iter().all(|w| w.is_finite())
        || !y_rm.iter().all(|w| w.is_finite())
    {
        return Err(SchurRailsError::InvalidInput);
    }

    let g = match verified_gap {
        Some(gv) if gv.is_finite() && gv > 0.0 => gv,
        Some(_) => return Err(SchurRailsError::NoVerifiedGap),
        None => verified_gershgorin_or_diag_gap(p, &p_rm).ok_or(SchurRailsError::NoVerifiedGap)?,
    };

    // 1. Exact single-rounding residuals R_X = B - P X and R_Y = U - P Y.
    let mut rx = vec![0.0_f64; p * q];
    let mut ry = vec![0.0_f64; p * r];
    gemm_exact_residual(&p_rm, &x_rm, &b_rm, p, p, q, &mut rx)
        .map_err(|_| SchurRailsError::InvalidInput)?;
    gemm_exact_residual(&p_rm, &y_rm, &u_rm, p, p, r, &mut ry)
        .map_err(|_| SchurRailsError::InvalidInput)?;
    let err_rx: Vec<f64> = rx.iter().map(|&w| single_rounding_radius(w)).collect();
    let err_ry: Vec<f64> = ry.iter().map(|&w| single_rounding_radius(w)).collect();

    let u_frob = frob_upper_exact(&u_rm).ok_or(SchurRailsError::InvalidInput)?;
    let rx_frob = frob_upper_with_err(&rx, &err_rx).ok_or(SchurRailsError::InvalidInput)?;
    let ry_frob = frob_upper_with_err(&ry, &err_ry).ok_or(SchurRailsError::InvalidInput)?;

    // 2. D_hat = sym(U^T Y), eta = ||D_hat||_inf + ||U||_F ||R_Y||_F / g.
    let mut neg_ut = transpose_rm(p, r, &u_rm);
    for w in &mut neg_ut {
        *w = -*w;
    }
    let zeros_rr = vec![0.0_f64; r * r];
    let mut dh_raw = vec![0.0_f64; r * r];
    gemm_exact_residual(&neg_ut, &y_rm, &zeros_rr, r, p, r, &mut dh_raw)
        .map_err(|_| SchurRailsError::InvalidInput)?;
    let mut dh_inf = 0.0_f64;
    for i in 0..r {
        let mut row_sum = 0.0_f64;
        for j in 0..r {
            let a = dh_raw[i * r + j];
            let b_ij = dh_raw[j * r + i];
            if !a.is_finite() || !b_ij.is_finite() {
                return Err(SchurRailsError::EtaNotContracting);
            }
            let s = a + b_ij;
            let sym_abs = add_up(
                mul_up(0.5, add_up(s.abs(), single_rounding_radius(s))),
                mul_up(
                    0.5,
                    add_up(single_rounding_radius(a), single_rounding_radius(b_ij)),
                ),
            );
            row_sum = add_up(row_sum, sym_abs);
        }
        if row_sum > dh_inf {
            dh_inf = row_sum;
        }
    }
    let e_d = div_up(mul_up(u_frob, ry_frob), g);
    let eta = add_up(dh_inf, e_d);
    if !eta.is_finite() || eta >= 1.0 {
        return Err(SchurRailsError::EtaNotContracting);
    }

    // 3. Exact symmetric congruence Q = sym(C - B^T X - X^T R_X).
    let mut m_left = vec![0.0_f64; q * 2 * p];
    let mut m_right = vec![0.0_f64; 2 * p * q];
    for i in 0..q {
        for k in 0..p {
            m_left[i * (2 * p) + k] = b_rm[k * q + i];
            m_left[i * (2 * p) + p + k] = x_rm[k * q + i];
        }
    }
    for k in 0..p {
        for j in 0..q {
            m_right[k * q + j] = x_rm[k * q + j];
            m_right[(p + k) * q + j] = rx[k * q + j];
        }
    }
    let mut q_raw = vec![0.0_f64; q * q];
    gemm_exact_residual(&m_left, &m_right, &c_rm, q, 2 * p, q, &mut q_raw)
        .map_err(|_| SchurRailsError::InvalidInput)?;

    let mut qf = vec![0.0_f64; q * q];
    let mut qerr = 0.0_f64;
    for i in 0..q {
        let mut row_err = 0.0_f64;
        for j in 0..q {
            let mut ex_ij = 0.0_f64;
            let mut ex_ji = 0.0_f64;
            for k in 0..p {
                ex_ij = add_up(ex_ij, mul_up(x_rm[k * q + i].abs(), err_rx[k * q + j]));
                ex_ji = add_up(ex_ji, mul_up(x_rm[k * q + j].abs(), err_rx[k * q + i]));
            }
            let ex_sym = mul_up(0.5, add_up(ex_ij, ex_ji));
            let (val, e_round) = if i == j {
                let raw = q_raw[i * q + i];
                (raw, single_rounding_radius(raw))
            } else {
                let a = q_raw[i * q + j];
                let b_ij = q_raw[j * q + i];
                let s = a + b_ij;
                let half = 0.5 * s;
                let e_s = add_up(mul_up(0.5, single_rounding_radius(s)), SUBMIN);
                let e_ab = mul_up(
                    0.5,
                    add_up(single_rounding_radius(a), single_rounding_radius(b_ij)),
                );
                (half, add_up(e_s, e_ab))
            };
            if !val.is_finite() {
                return Err(SchurRailsError::InvalidInput);
            }
            qf[i * q + j] = val;
            row_err = add_up(row_err, add_up(e_round, ex_sym));
        }
        if row_err > qerr {
            qerr = row_err;
        }
    }
    for i in 0..q {
        for j in (i + 1)..q {
            qf[j * q + i] = qf[i * q + j];
        }
    }

    // 4. Z_hat = V - U^T X and G = Z_hat^T Z_hat.
    let ut = transpose_rm(p, r, &u_rm);
    let mut zh = vec![0.0_f64; r * q];
    gemm_exact_residual(&ut, &x_rm, &v_rm, r, p, q, &mut zh)
        .map_err(|_| SchurRailsError::InvalidInput)?;
    let err_zh: Vec<f64> = zh.iter().map(|&w| single_rounding_radius(w)).collect();
    let zh_frob = frob_upper_with_err(&zh, &err_zh).ok_or(SchurRailsError::InvalidInput)?;

    let mut neg_zht = transpose_rm(r, q, &zh);
    for w in &mut neg_zht {
        *w = -*w;
    }
    let zeros_qq = vec![0.0_f64; q * q];
    let mut gf = vec![0.0_f64; q * q];
    gemm_exact_residual(&neg_zht, &zh, &zeros_qq, q, r, q, &mut gf)
        .map_err(|_| SchurRailsError::InvalidInput)?;

    let mut gerr = 0.0_f64;
    for i in 0..q {
        let mut row_err = 0.0_f64;
        for j in 0..q {
            let mut prop = 0.0_f64;
            for k in 0..r {
                let zi = zh[k * q + i].abs();
                let zj = zh[k * q + j].abs();
                let ei = err_zh[k * q + i];
                let ej = err_zh[k * q + j];
                prop = add_up(
                    prop,
                    add_up(add_up(mul_up(zi, ej), mul_up(zj, ei)), mul_up(ei, ej)),
                );
            }
            let e_ij = add_up(single_rounding_radius(gf[i * q + j]), prop);
            row_err = add_up(row_err, e_ij);
        }
        if row_err > gerr {
            gerr = row_err;
        }
    }
    for i in 0..q {
        for j in (i + 1)..q {
            gf[j * q + i] = gf[i * q + j];
        }
    }

    // 5. Final structured envelope coefficients and trace width.
    let e_z = div_up(mul_up(u_frob, rx_frob), g);
    let rz = add_up(
        add_up(mul_up(mul_up(2.0, zh_frob), e_z), mul_up(e_z, e_z)),
        gerr,
    );
    let c0 = add_up(div_up(mul_up(rx_frob, rx_frob), g), qerr);

    let mut g_trace_hi = 0.0_f64;
    for i in 0..q {
        g_trace_hi = add_up(g_trace_hi, gf[i * q + i].max(0.0));
    }
    let denom_lo = sub_down(1.0, eta);
    let q_f = q as f64;
    let trace_width = mul_up(
        2.0,
        add_up(
            div_up(add_up(g_trace_hi, mul_up(q_f, add_up(rz, gerr))), denom_lo),
            mul_up(q_f, c0),
        ),
    );
    if !rz.is_finite() || !c0.is_finite() || !trace_width.is_finite() {
        return Err(SchurRailsError::InvalidInput);
    }

    let scalar_trace_bound = scalar_linear_trace_comparator(p, q, r, &u_rm, &v_rm, &x_rm);
    let center = Array2::from_shape_vec((q, q), qf).map_err(|_| SchurRailsError::Shape)?;
    let gram = Array2::from_shape_vec((q, q), gf).map_err(|_| SchurRailsError::Shape)?;

    Ok(SchurRailsCert {
        q,
        gap: g,
        eta,
        residual_frob: rx_frob,
        c0,
        rz,
        trace_width,
        scalar_trace_bound,
        center,
        gram,
    })
}

/// Compute untrusted proposal solves `X ≈ P^-1 B`, `Y ≈ P^-1 U` and certify
/// the finite-error structured Schur-complement envelope.
pub fn solve_and_certify_schur_rails(
    p_mat: &Array2<f64>,
    b: &Array2<f64>,
    c: &Array2<f64>,
    u: &Array2<f64>,
    v: &Array2<f64>,
    verified_gap: Option<f64>,
) -> Result<SchurRailsCert, SchurRailsError> {
    let (p, p2) = p_mat.dim();
    let (bp, q) = b.dim();
    let (up, r) = u.dim();
    if p == 0 || q == 0 || r == 0 || p != p2 || bp != p || up != p {
        return Err(SchurRailsError::Shape);
    }
    let p_rm = to_row_major(p_mat);
    let b_rm = to_row_major(b);
    let u_rm = to_row_major(u);
    let x_rm =
        solve_symmetric_proposal(p, q, &p_rm, &b_rm).ok_or(SchurRailsError::ProposalSolveFailed)?;
    let y_rm =
        solve_symmetric_proposal(p, r, &p_rm, &u_rm).ok_or(SchurRailsError::ProposalSolveFailed)?;
    let x = Array2::from_shape_vec((p, q), x_rm).map_err(|_| SchurRailsError::Shape)?;
    let y = Array2::from_shape_vec((p, r), y_rm).map_err(|_| SchurRailsError::Shape)?;
    certify_schur_rails(p_mat, b, c, u, v, &x, &y, verified_gap)
}

/// Compute the sharp asymmetric signed Schur rails
/// `S - Z^T (I - D)^-1 Z <= S(J) <= S + Z^T (I + D)^-1 Z` for `-I <= J <= I`.
pub fn sharp_schur_rails(
    p_mat: &Array2<f64>,
    b: &Array2<f64>,
    c: &Array2<f64>,
    u: &Array2<f64>,
    v: &Array2<f64>,
) -> Result<SharpSchurRails, SchurRailsError> {
    let (p, p2) = p_mat.dim();
    let (bp, q) = b.dim();
    let (cq1, cq2) = c.dim();
    let (up, r) = u.dim();
    let (vr, vq) = v.dim();
    if p == 0
        || q == 0
        || r == 0
        || p != p2
        || bp != p
        || cq1 != q
        || cq2 != q
        || up != p
        || vr != r
        || vq != q
    {
        return Err(SchurRailsError::Shape);
    }
    let p_rm = to_row_major(p_mat);
    let b_rm = to_row_major(b);
    let c_rm = to_row_major(c);
    let u_rm = to_row_major(u);
    let v_rm = to_row_major(v);
    if !check_exact_symmetric(p, &p_rm) || !check_exact_symmetric(q, &c_rm) {
        return Err(SchurRailsError::InvalidInput);
    }
    let x_rm =
        solve_symmetric_proposal(p, q, &p_rm, &b_rm).ok_or(SchurRailsError::ProposalSolveFailed)?;
    let y_rm =
        solve_symmetric_proposal(p, r, &p_rm, &u_rm).ok_or(SchurRailsError::ProposalSolveFailed)?;

    // D = sym(U^T Y)
    let mut d = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..p {
                s += 0.5 * (u_rm[k * r + i] * y_rm[k * r + j] + u_rm[k * r + j] * y_rm[k * r + i]);
            }
            d[i * r + j] = s;
            d[j * r + i] = s;
        }
    }
    let eta = symmetric_spectral_norm(r, &d);
    if !eta.is_finite() || eta >= 1.0 {
        return Err(SchurRailsError::EtaNotContracting);
    }

    // S = sym(C - B^T X)
    let mut s_mat = vec![0.0_f64; q * q];
    for i in 0..q {
        for j in 0..=i {
            let mut s = c_rm[i * q + j];
            for k in 0..p {
                s -= 0.5 * (b_rm[k * q + i] * x_rm[k * q + j] + b_rm[k * q + j] * x_rm[k * q + i]);
            }
            s_mat[i * q + j] = s;
            s_mat[j * q + i] = s;
        }
    }

    // Z = V - U^T X
    let mut z = vec![0.0_f64; r * q];
    for i in 0..r {
        for j in 0..q {
            let mut val = v_rm[i * q + j];
            for k in 0..p {
                val -= u_rm[k * r + i] * x_rm[k * q + j];
            }
            z[i * q + j] = val;
        }
    }

    // I - D and I + D are SPD since ||D||_2 = eta < 1.
    let mut imd = vec![0.0_f64; r * r];
    let mut ipd = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in 0..r {
            let eye = if i == j { 1.0 } else { 0.0 };
            imd[i * r + j] = eye - d[i * r + j];
            ipd[i * r + j] = eye + d[i * r + j];
        }
    }
    let z_lo =
        solve_symmetric_proposal(r, q, &imd, &z).ok_or(SchurRailsError::ProposalSolveFailed)?;
    let z_hi =
        solve_symmetric_proposal(r, q, &ipd, &z).ok_or(SchurRailsError::ProposalSolveFailed)?;

    let mut lo = vec![0.0_f64; q * q];
    let mut hi = vec![0.0_f64; q * q];
    let mut g_mat = vec![0.0_f64; q * q];
    let mut trace_rail = 0.0_f64;
    let mut trace_g = 0.0_f64;
    for i in 0..q {
        for j in 0..=i {
            let mut s_lo = 0.0;
            let mut s_hi = 0.0;
            let mut s_g = 0.0;
            for k in 0..r {
                s_lo += 0.5 * (z[k * q + i] * z_lo[k * q + j] + z[k * q + j] * z_lo[k * q + i]);
                s_hi += 0.5 * (z[k * q + i] * z_hi[k * q + j] + z[k * q + j] * z_hi[k * q + i]);
                s_g += z[k * q + i] * z[k * q + j];
            }
            lo[i * q + j] = s_lo;
            lo[j * q + i] = s_lo;
            hi[i * q + j] = s_hi;
            hi[j * q + i] = s_hi;
            g_mat[i * q + j] = s_g;
            g_mat[j * q + i] = s_g;
            if i == j {
                trace_rail += s_lo + s_hi;
                trace_g += s_g;
            }
        }
    }

    let trace_symmetric = 2.0 * trace_g / (1.0 - eta);
    let scalar_trace = scalar_linear_trace_comparator(p, q, r, &u_rm, &v_rm, &x_rm);

    Ok(SharpSchurRails {
        center: Array2::from_shape_vec((q, q), s_mat).map_err(|_| SchurRailsError::Shape)?,
        lower_shift: Array2::from_shape_vec((q, q), lo).map_err(|_| SchurRailsError::Shape)?,
        upper_shift: Array2::from_shape_vec((q, q), hi).map_err(|_| SchurRailsError::Shape)?,
        gram: Array2::from_shape_vec((q, q), g_mat).map_err(|_| SchurRailsError::Shape)?,
        eta,
        trace_rail,
        trace_symmetric,
        scalar_trace,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn min_eig_2x2(m: &Array2<f64>) -> f64 {
        let a = m[(0, 0)];
        let d = m[(1, 1)];
        let b = 0.5 * (m[(0, 1)] + m[(1, 0)]);
        0.5 * ((a + d) - ((a - d).hypot(2.0 * b)))
    }

    #[test]
    fn signed_and_positive_pivots_enclose_400_exact_perturbed_cases() {
        // 80 deterministic dyadic 3x3 pivots (half indefinite, half SPD) x 5 J choices.
        let mut seed = 0x2026_1229_u64;
        let mut next_dyadic = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let k = ((seed >> 33) % 7) as i64 - 3;
            (k as f64) * 0.25
        };

        let mut verified = 0usize;
        let mut first_order_failures = 0usize;

        for case in 0..120 {
            if verified >= 400 {
                break;
            }
            let mut p = Array2::<f64>::zeros((3, 3));
            p[(0, 0)] = 3.0;
            p[(1, 1)] = if case % 2 == 1 { -2.0 } else { 2.0 };
            p[(2, 2)] = 4.0;
            for i in 0..3 {
                for j in 0..=i {
                    let v = next_dyadic() * 0.125;
                    p[(i, j)] += v;
                    if i != j {
                        p[(j, i)] += v;
                    }
                }
            }
            let b = Array2::from_shape_fn((3, 2), |_| next_dyadic());
            let c = Array2::from_diag_elem(2, 2.0);
            let u = Array2::from_shape_fn((3, 2), |_| next_dyadic());
            let v = Array2::from_shape_fn((2, 2), |_| next_dyadic());

            let eigs_p = eigvalsh_values(&to_row_major(&p), 3).unwrap();
            let gap = eigs_p
                .iter()
                .fold(f64::INFINITY, |acc, &w| acc.min(w.abs()))
                * 0.999_999;

            let Ok(rails) = sharp_schur_rails(&p, &b, &c, &u, &v) else {
                continue;
            };
            let cert_opt = solve_and_certify_schur_rails(&p, &b, &c, &u, &v, Some(gap)).ok();

            let j_cases = [
                Array2::eye(2),
                -Array2::eye(2),
                Array2::zeros((2, 2)),
                Array2::from_shape_vec((2, 2), vec![1.0 / 3.0, 0.0, 0.0, -0.6]).unwrap(),
                Array2::from_shape_vec((2, 2), vec![0.0, 0.5, 0.5, 0.0]).unwrap(),
            ];
            for j_mat in &j_cases {
                let p_j = &p + &u.dot(j_mat).dot(&u.t());
                let b_j = &b + &u.dot(j_mat).dot(&v);
                let c_j = &c + &v.t().dot(j_mat).dot(&v);
                let x_j = Array2::from_shape_vec(
                    (3, 2),
                    solve_symmetric_proposal(3, 2, &to_row_major(&p_j), &to_row_major(&b_j))
                        .unwrap(),
                )
                .unwrap();
                let s_j = &c_j - &b_j.t().dot(&x_j);
                let diff = &s_j - &rails.center;

                assert!(
                    min_eig_2x2(&(&diff + &rails.lower_shift)) >= -1e-11,
                    "lower rail violated at case {case}"
                );
                assert!(
                    min_eig_2x2(&(&rails.upper_shift - &diff)) >= -1e-11,
                    "upper rail violated at case {case}"
                );
                if let Some(ref cert) = cert_opt {
                    let h = cert.materialize_majorant().unwrap();
                    let d_cert = &s_j - &cert.center;
                    assert!(min_eig_2x2(&(&h + &d_cert)) >= -1e-11);
                    assert!(min_eig_2x2(&(&h - &d_cert)) >= -1e-11);
                }
                if min_eig_2x2(&(&diff + &rails.gram)) < -1e-11
                    || min_eig_2x2(&(&rails.gram - &diff)) < -1e-11
                {
                    first_order_failures += 1;
                }
                verified += 1;
            }
        }
        assert!(verified >= 400, "verified={verified}");
        assert!(
            first_order_failures > 50,
            "expected first-order approximation to fail many nonlinear cases, got {first_order_failures}"
        );
    }

    #[test]
    fn near_critical_eta_099_is_tight_and_eta_101_is_refused() {
        for &sign in &[1.0_f64, -1.0] {
            let p = Array2::from_diag(&ndarray::array![sign * 0.01, 2.0, 5.0]);
            let b = Array2::from_shape_vec((3, 2), vec![0.4, -0.3, 0.2, 0.5, -0.1, 0.6]).unwrap();
            let c = Array2::from_diag_elem(2, 10.0);

            // eta = 0.99: sharp rails are ~1.99x tighter than symmetric envelope.
            let u99 =
                Array2::from_shape_vec((3, 1), vec![(0.99 * 0.01_f64).sqrt(), 0.0, 0.0]).unwrap();
            let v99 = Array2::from_shape_vec((1, 2), vec![1.0, -2.0]).unwrap();
            let rails = sharp_schur_rails(&p, &b, &c, &u99, &v99).unwrap();
            assert!((rails.eta - 0.99).abs() < 1e-12);
            let asym_gain = rails.trace_symmetric / rails.trace_rail;
            assert!(
                asym_gain > 1.95 && asym_gain < 2.05,
                "expected ~1.99x asymmetric gain at eta=0.99, got {asym_gain}"
            );
            let cert = solve_and_certify_schur_rails(&p, &b, &c, &u99, &v99, None).unwrap();
            assert!(cert.eta < 1.0 && cert.gap == 0.01);

            // eta = 1.01: must refuse contraction!
            let u101 =
                Array2::from_shape_vec((3, 1), vec![(1.01 * 0.01_f64).sqrt(), 0.0, 0.0]).unwrap();
            assert_eq!(
                sharp_schur_rails(&p, &b, &c, &u101, &v99).unwrap_err(),
                SchurRailsError::EtaNotContracting
            );
            assert_eq!(
                solve_and_certify_schur_rails(&p, &b, &c, &u101, &v99, None).unwrap_err(),
                SchurRailsError::EtaNotContracting
            );
        }
    }
}
