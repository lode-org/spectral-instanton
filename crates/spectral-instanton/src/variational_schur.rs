//! Variational closed-sector Schur complement with a posteriori residual
//! certification and matrix-free Hutch++ positive transmission trace.
//!
//! 1. **Variational Schur complement:** partitioning a Hermitian scattering
//!    Hamiltonian into retained open sector `P` and closed sector `Q` with
//!    spectral gap `D(E) = H_QQ − E I ≥ g(E) I > 0` and coupling `B = H_QP`,
//!    for any approximate solution `Z` with residual `R = B − D Z`:
//!
//!    ```text
//!    K(E) = Bᵀ D⁻¹ B = K_lo + Rᵀ D⁻¹ R,
//!    K_lo = Bᵀ Z + Zᵀ B − Zᵀ D Z,
//!    0 ⪯ K(E) − K_lo ⪯ Rᵀ R / g(E).
//!    ```
//!
//!    Building one energy-independent orthonormal block Krylov basis `Q` for
//!    `(H_QQ, B)` with `T = Qᵀ H_QQ Q`, `U = Qᵀ B`, `C = H_QQ Q − Q T`, and
//!    residual Gram `G = Cᵀ C` diagonalizes `T` once and evaluates certified
//!    Loewner brackets `[K_lo(E), K_hi(E)]` across arbitrary energy shifts
//!    using only small dense matrices.
//! 2. **Positive matrix-free transmission trace (Hutch++):** for any
//!    orthonormal incoming sketch basis `Y` (`P = Y Yᵀ`),
//!    `‖X‖_F² = ‖X Y‖_F² + ‖X (I − P)‖_F²` with zero cross-term interference,
//!    plus the open-channel unitarity cutoff bound `β⁻¹ Σ_{j ∈ J} e^{−β ε_j}`.
//!
//! References:
//! - R. A. Meyer, C. Musco, C. Musco, and D. P. Woodruff, SOSA (2021),
//!   doi:10.1137/1.9781611976496.16.
//! - U. Manthe and W. H. Miller, J. Chem. Phys. 99, 3411 (1993),
//!   doi:10.1063/1.465151.

use crate::error::SiError;
use crate::linalg;
use rgsafemath_core::exp_certified;

/// Precomputed energy-independent block Krylov reduction of a closed-sector
/// Hermitian operator `H_QQ` and coupling `B = H_QP`.
#[derive(Debug, Clone)]
pub struct VariationalSchurBasis {
    /// Subspace rank `r`.
    pub rank: usize,
    /// Number of coupling columns `b`.
    pub n_cols: usize,
    /// Eigenvalues `t_evals` (length `r`) of projected `T = Qᵀ H_QQ Q`.
    pub t_evals: Vec<f64>,
    /// Projected coupling `W = V_Tᵀ U` (`r × b`, row-major) in the eigenbasis of `T`.
    pub w_proj: Vec<f64>,
    /// Residual Gram matrix `G_eig = V_Tᵀ (Cᵀ C) V_T` (`r × r`, row-major) in
    /// the eigenbasis of `T`, where `C = H_QQ Q − Q T`.
    pub gram_eig: Vec<f64>,
    /// Squared residual norm of any component of `B` outside `span(Q)` (zero when `B ∈ span(Q)`).
    pub external_b_norm_sq: f64,
}

/// Certified Loewner bracket `[K_lo(E), K_hi(E)]` at energy `E` (`b × b`).
#[derive(Debug, Clone, PartialEq)]
pub struct SchurBracket {
    pub energy: f64,
    pub gap: f64,
    pub k_lo: Vec<f64>,
    pub k_hi: Vec<f64>,
    pub trace_lo: f64,
    pub trace_hi: f64,
    pub rel_trace_width: f64,
}

/// Build an orthonormal block Krylov basis `Q` for `(h_apply, b_cols)` using
/// modified Gram–Schmidt (twice for full orthogonality), then diagonalize
/// `T = Qᵀ H Q` once and precompute the residual Gram `G = Cᵀ C`.
///
/// `h_apply` applies symmetric `H_QQ` to a vector of length `m`.
/// `b_cols` contains `b` coupling columns, each of length `m`.
pub fn build_variational_schur_basis<F>(
    m: usize,
    h_apply: F,
    b_cols: &[Vec<f64>],
    max_steps: usize,
) -> Result<VariationalSchurBasis, SiError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let n_cols = b_cols.len();
    if m == 0 || n_cols == 0 || max_steps == 0 || b_cols.iter().any(|c| c.len() != m) {
        return Err(SiError::value(
            "invalid build_variational_schur_basis inputs",
        ));
    }

    let mut q_basis: Vec<Vec<f64>> = Vec::new();
    let add_orth = |q_basis: &mut Vec<Vec<f64>>, mut v: Vec<f64>| {
        for _pass in 0..2 {
            for q in q_basis.iter() {
                let dot: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > 1e-13 {
            for vi in &mut v {
                *vi /= nrm;
            }
            q_basis.push(v);
            true
        } else {
            false
        }
    };

    // Step 0: orthonormalize B into Q so B ∈ span(Q).
    for col in b_cols {
        add_orth(&mut q_basis, col.clone());
    }
    let mut prev_start = 0usize;
    let mut prev_end = q_basis.len();
    for _step in 1..max_steps {
        if prev_start >= prev_end || q_basis.len() >= m {
            break;
        }
        let mut next_vecs = Vec::new();
        for idx in prev_start..prev_end {
            next_vecs.push(h_apply(&q_basis[idx]));
        }
        prev_start = prev_end;
        for v in next_vecs {
            if q_basis.len() >= m {
                break;
            }
            add_orth(&mut q_basis, v);
        }
        prev_end = q_basis.len();
    }

    let r = q_basis.len();
    let hq: Vec<Vec<f64>> = q_basis.iter().map(|q| h_apply(q)).collect();

    // T = Qᵀ H Q (r × r symmetric).
    let mut t_mat = vec![0.0; r * r];
    for i in 0..r {
        for j in i..r {
            let v: f64 = q_basis[i].iter().zip(&hq[j]).map(|(a, b)| a * b).sum();
            t_mat[i * r + j] = v;
            t_mat[j * r + i] = v;
        }
    }
    let (t_evals, t_evecs) = linalg::eigh(&t_mat, r)?;

    // U = Qᵀ B (r × b) and check residual outside span(Q).
    let mut u_mat = vec![0.0; r * n_cols];
    let mut external_b_norm_sq = 0.0;
    for col_idx in 0..n_cols {
        let mut rem = b_cols[col_idx].clone();
        for i in 0..r {
            let dot: f64 = q_basis[i]
                .iter()
                .zip(&b_cols[col_idx])
                .map(|(a, b)| a * b)
                .sum();
            u_mat[i * n_cols + col_idx] = dot;
            for (ri, &qi) in rem.iter_mut().zip(&q_basis[i]) {
                *ri -= dot * qi;
            }
        }
        external_b_norm_sq += rem.iter().map(|x| x * x).sum::<f64>();
    }

    // W = V_Tᵀ U (r × b).
    let mut w_proj = vec![0.0; r * n_cols];
    for a in 0..r {
        for j in 0..n_cols {
            let mut s = 0.0;
            for i in 0..r {
                s += t_evecs[i * r + a] * u_mat[i * n_cols + j];
            }
            w_proj[a * n_cols + j] = s;
        }
    }

    // Residual matrix C = H Q − Q T (columns c_j of length m), Gram G = Cᵀ C (r × r).
    let mut c_cols = Vec::with_capacity(r);
    for j in 0..r {
        let mut c = hq[j].clone();
        for i in 0..r {
            let tij = t_mat[i * r + j];
            for (ck, &qik) in c.iter_mut().zip(&q_basis[i]) {
                *ck -= tij * qik;
            }
        }
        c_cols.push(c);
    }
    let mut gram = vec![0.0; r * r];
    for i in 0..r {
        for j in i..r {
            let gij: f64 = c_cols[i].iter().zip(&c_cols[j]).map(|(a, b)| a * b).sum();
            gram[i * r + j] = gij;
            gram[j * r + i] = gij;
        }
    }
    // Transform Gram into eigenbasis of T: G_eig = V_Tᵀ G V_T.
    let mut tmp = vec![0.0; r * r];
    for i in 0..r {
        for a in 0..r {
            let mut s = 0.0;
            for j in 0..r {
                s += gram[i * r + j] * t_evecs[j * r + a];
            }
            tmp[i * r + a] = s;
        }
    }
    let mut gram_eig = vec![0.0; r * r];
    for a in 0..r {
        for b in a..r {
            let mut s = 0.0;
            for i in 0..r {
                s += t_evecs[i * r + a] * tmp[i * r + b];
            }
            gram_eig[a * r + b] = s;
            gram_eig[b * r + a] = s;
        }
    }

    Ok(VariationalSchurBasis {
        rank: r,
        n_cols,
        t_evals,
        w_proj,
        gram_eig,
        external_b_norm_sq,
    })
}

impl VariationalSchurBasis {
    /// Evaluate certified Loewner bracket `[K_lo(E), K_hi(E)]` at shift `energy`
    /// given a verified closed-sector spectral lower bound `h_floor` so that
    /// `D(E) = H_QQ − E I ≥ g(E) I` with `g(E) = h_floor − energy > 0`.
    pub fn evaluate_shift(&self, energy: f64, h_floor: f64) -> Result<SchurBracket, SiError> {
        let gap = h_floor - energy;
        if !(gap.is_finite() && gap > 0.0) {
            return Err(SiError::value(
                "variational Schur bracket requires closed-sector gap h_floor - energy > 0",
            ));
        }
        let r = self.rank;
        let b = self.n_cols;
        // Y_eig[a, j] = W[a, j] / (t_evals[a] - energy).
        let mut y_eig = vec![0.0; r * b];
        for a in 0..r {
            let denom = self.t_evals[a] - energy;
            if denom <= 0.0 {
                return Err(SiError::runtime(
                    "projected Ritz value violates closed-sector positivity",
                ));
            }
            for j in 0..b {
                y_eig[a * b + j] = self.w_proj[a * b + j] / denom;
            }
        }
        // K_lo = Wᵀ Y_eig.
        let mut k_lo = vec![0.0; b * b];
        for i in 0..b {
            for j in i..b {
                let mut s = 0.0;
                for a in 0..r {
                    s += self.w_proj[a * b + i] * y_eig[a * b + j];
                }
                k_lo[i * b + j] = s;
                k_lo[j * b + i] = s;
            }
        }
        // Residual quadratic form Y_eigᵀ G_eig Y_eig / gap.
        let mut gy = vec![0.0; r * b];
        for a in 0..r {
            for j in 0..b {
                let mut s = 0.0;
                for c in 0..r {
                    s += self.gram_eig[a * r + c] * y_eig[c * b + j];
                }
                gy[a * b + j] = s;
            }
        }
        let mut k_hi = k_lo.clone();
        let inv_gap = 1.0 / gap;
        for i in 0..b {
            for j in i..b {
                let mut s = 0.0;
                for a in 0..r {
                    s += y_eig[a * b + i] * gy[a * b + j];
                }
                k_hi[i * b + j] += s * inv_gap;
                if i != j {
                    k_hi[j * b + i] += s * inv_gap;
                }
            }
        }
        let trace_lo: f64 = (0..b).map(|i| k_lo[i * b + i]).sum();
        let trace_hi: f64 = (0..b).map(|i| k_hi[i * b + i]).sum();
        let rel_trace_width = if trace_lo.abs() > 0.0 {
            (trace_hi - trace_lo) / trace_lo
        } else {
            trace_hi - trace_lo
        };
        Ok(SchurBracket {
            energy,
            gap,
            k_lo,
            k_hi,
            trace_lo,
            trace_hi,
            rel_trace_width,
        })
    }
}

/// Exact positive Hutch++ Frobenius-norm decomposition:
/// `‖X‖_F² = ‖X Y‖_F² + ‖X (I − Y Yᵀ)‖_F²` for an orthonormal column basis `Y`.
/// Returns `(deterministic_part, orthogonal_residual_part)` whose sum equals `‖X‖_F²`
/// with zero cross-term interference.
pub fn hutchpp_positive_trace_split(
    x_mat: &[f64],
    m_rows: usize,
    n_cols: usize,
    y_basis: &[Vec<f64>],
) -> Result<(f64, f64), SiError> {
    if x_mat.len() != m_rows * n_cols || y_basis.iter().any(|y| y.len() != n_cols) {
        return Err(SiError::value(
            "invalid hutchpp_positive_trace_split dimensions",
        ));
    }
    let mut det_part = 0.0;
    for y in y_basis {
        for i in 0..m_rows {
            let mut s = 0.0;
            for j in 0..n_cols {
                s += x_mat[i * n_cols + j] * y[j];
            }
            det_part += s * s;
        }
    }
    // Compute residual matrix X (I - Y Yᵀ) directly and sum squares.
    let mut rem_part = 0.0;
    for i in 0..m_rows {
        let mut row = x_mat[i * n_cols..(i + 1) * n_cols].to_vec();
        for y in y_basis {
            let dot: f64 = row.iter().zip(y).map(|(a, b)| a * b).sum();
            for (rj, &yj) in row.iter_mut().zip(y) {
                *rj -= dot * yj;
            }
        }
        rem_part += row.iter().map(|v| v * v).sum::<f64>();
    }
    Ok((det_part, rem_part))
}

/// Deterministic open-channel unitarity upper bound on the thermal numerator
/// omitted by dropping incoming channels with thresholds `omitted_thresholds`:
/// `ΔI ≤ β⁻¹ Σ_{j ∈ J} exp(−β ε_j)`.
pub fn open_channel_unitarity_bound(beta: f64, omitted_thresholds: &[f64]) -> Result<f64, SiError> {
    if !(beta.is_finite() && beta > 0.0) {
        return Err(SiError::value("beta must be finite and positive"));
    }
    Ok(omitted_thresholds
        .iter()
        .map(|&eps| exp_certified(-beta * eps))
        .sum::<f64>()
        / beta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variational_schur_loewner_bracket_encloses_exact_inverse_across_shifts() {
        // 1D discrete Schrödinger closed-sector Hamiltonian of size m = 64 with
        // spectral floor H_QQ >= 1.0 and 3 localized couplings.
        let m = 64usize;
        let h_apply = |v: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; m];
            for i in 0..m {
                let diag = 1.0 + 0.04 * (i as f64 / m as f64).powi(2) + 0.4;
                let mut s = diag * v[i];
                if i > 0 {
                    s -= 0.2 * v[i - 1];
                }
                if i + 1 < m {
                    s -= 0.2 * v[i + 1];
                }
                out[i] = s;
            }
            out
        };
        let mut b_cols = Vec::new();
        for center in [12.0_f64, 30.0, 48.0] {
            let col: Vec<f64> = (0..m)
                .map(|i| (-0.08 * (i as f64 - center).powi(2)).exp())
                .collect();
            b_cols.push(col);
        }

        // Dense matrix for exact reference K(E) = Bᵀ (H - E I)⁻¹ B.
        let mut h_dense = vec![0.0; m * m];
        for j in 0..m {
            let mut e = vec![0.0; m];
            e[j] = 1.0;
            let col = h_apply(&e);
            for i in 0..m {
                h_dense[i * m + j] = col[i];
            }
        }
        let h_floor = linalg::eigvalsh(&h_dense, m)
            .unwrap()
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        assert!(h_floor >= 1.0 - 1e-12);

        let basis = build_variational_schur_basis(m, h_apply, &b_cols, 6).unwrap();
        assert!(basis.external_b_norm_sq < 1e-26);

        for energy in [0.0, 0.25, 0.5, 0.8, 0.95] {
            let br = basis.evaluate_shift(energy, h_floor).unwrap();
            let mut d_mat = h_dense.clone();
            for i in 0..m {
                d_mat[i * m + i] -= energy;
            }
            let b = b_cols.len();
            let mut k_exact = vec![0.0; b * b];
            for j in 0..b {
                let sol = linalg::solve(&d_mat, m, &b_cols[j]).unwrap();
                for i in 0..b {
                    k_exact[i * b + j] = b_cols[i].iter().zip(&sol).map(|(x, y)| x * y).sum();
                }
            }
            // Check Loewner order: K_exact - K_lo >= 0 and K_hi - K_exact >= 0.
            let diff_lo: Vec<f64> = k_exact.iter().zip(&br.k_lo).map(|(x, y)| x - y).collect();
            let diff_hi: Vec<f64> = br.k_hi.iter().zip(&k_exact).map(|(x, y)| x - y).collect();
            let ev_lo = linalg::eigvalsh(&diff_lo, b).unwrap();
            let ev_hi = linalg::eigvalsh(&diff_hi, b).unwrap();
            assert!(
                ev_lo.iter().all(|&v| v >= -1e-12),
                "E={energy}: K_exact - K_lo not PSD: {ev_lo:?}"
            );
            assert!(
                ev_hi.iter().all(|&v| v >= -1e-12),
                "E={energy}: K_hi - K_exact not PSD: {ev_hi:?}"
            );
            assert!(
                br.rel_trace_width < 1e-3,
                "E={energy}: width={}",
                br.rel_trace_width
            );
        }
    }

    #[test]
    fn hutchpp_split_has_zero_cross_interference() {
        let m = 4;
        let n = 5;
        let x: Vec<f64> = (0..m * n).map(|i| ((i as f64) * 0.7 - 1.2).sin()).collect();
        let total: f64 = x.iter().map(|v| v * v).sum();
        // Orthonormal 2-column basis Y in ℝ⁵.
        let mut y0 = vec![1.0, -1.0, 0.5, 0.25, -0.5];
        let n0 = y0.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut y0 {
            *v /= n0;
        }
        let mut y1 = vec![0.3, 0.7, -0.4, 1.1, 0.2];
        let dot: f64 = y0.iter().zip(&y1).map(|(a, b)| a * b).sum();
        for (a, b) in y1.iter_mut().zip(&y0) {
            *a -= dot * b;
        }
        let n1 = y1.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut y1 {
            *v /= n1;
        }
        let (det, rem) = hutchpp_positive_trace_split(&x, m, n, &[y0, y1]).unwrap();
        assert!((det + rem - total).abs() < 1e-14);
        assert!(det >= 0.0 && rem >= 0.0);
    }
}
