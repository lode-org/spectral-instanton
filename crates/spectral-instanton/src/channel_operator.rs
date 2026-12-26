//! Positive coherent channel-operator scattering via optical Schur center
//! elimination, observable-specific PSD channel compression without modifying
//! coherent dynamics, and uniform isotope action/NLO scaling.
//!
//! 1. **Optical Schur center elimination:** for a real symmetric grid
//!    Hamiltonian `H` and disjoint positive complex absorbing potentials (CAPs)
//!    `W_L, W_R ≥ 0`, let `A = H − E I − i(W_L + W_R)` and `G = A⁻¹`.
//!    Eliminating left and right leads yields the center operator
//!    `A_c = H_c − E I − Σ_L − Σ_R` with `Σ_α = C_αᵀ A_α⁻¹ C_α` and exact
//!    optical identity
//!
//!    ```text
//!    F_α = 2 Im Σ_α = 2 C_αᵀ A_α⁻¹ W_α A_α⁻* C_α ⪰ 0,
//!    P(E) = ‖√(2 W_R) G √(2 W_L)‖_F² = ‖F_R^{1/2} A_c⁻¹ F_L^{1/2}‖_F² ≥ 0.
//!    ```
//!
//! 2. **Observable-specific PSD channel compression:** splitting
//!    `F_L = F_{L,k} + F_{L,tail}` and `F_R = F_{R,k} + F_{R,tail}` into
//!    positive semidefinite retained and tail parts while leaving the full
//!    self-energies `Σ_L, Σ_R` intact in `A_c` certifies
//!
//!    ```text
//!    0 ≤ P(E) − P_k(E) ≤ ‖A_c⁻¹‖_2² [tr(F_{L,tail}) ‖F_R‖_2 + tr(F_{R,tail}) ‖F_L‖_2].
//!    ```
//!
//! 3. **Uniform isotope scaling law:** for uniform mass scaling `m_B = a² m_A`
//!    at `β_B = a β_A`, the stationary physical orbit and all potential
//!    derivatives are invariant, `S_B = a S_A`, and every perturbation order
//!    `n` scales as `a⁻ⁿ` from one shared contraction (`k_{0,B} = a⁻¹ k_{0,A} exp(-(a−1) S_A)`
//!    for collinear bimolecular kinetics).
//!
//! References:
//! - S. L. Mielke, B. C. Garrett, and K. A. Peterson, J. Chem. Phys. 116,
//!   4142 (2002), doi:10.1063/1.1432319.
//! - U. Manthe and W. H. Miller, J. Chem. Phys. 99, 3411 (1993),
//!   doi:10.1063/1.465151.

use crate::error::SiError;
use crate::linalg;
use rgsafemath_core::{cosh_certified, exp_certified};

/// Minimal complex scalar `(re, im)` for self-contained dense CAP-Green arithmetic.
#[derive(Debug, Clone, Copy, Default)]
struct C64(f64, f64);

impl C64 {
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }
    fn norm2(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}

/// Complex Gaussian elimination with partial pivoting solving `A X = B` where
/// `A` is `n × n` and `B` is `n × m` (both row-major).
fn solve_complex_multi(
    a_in: &[C64],
    n: usize,
    b_in: &[C64],
    m: usize,
) -> Result<Vec<C64>, SiError> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].norm2();
        for i in (k + 1)..n {
            let v = a[i * n + k].norm2();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best <= 1e-30 {
            return Err(SiError::runtime(
                "singular complex system in channel_operator",
            ));
        }
        if piv != k {
            for j in k..n {
                a.swap(k * n + j, piv * n + j);
            }
            for j in 0..m {
                b.swap(k * m + j, piv * m + j);
            }
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let fac = a[i * n + k].div(diag);
            if fac.norm2() == 0.0 {
                continue;
            }
            for j in (k + 1)..n {
                a[i * n + j] = a[i * n + j].sub(fac.mul(a[k * n + j]));
            }
            for j in 0..m {
                b[i * m + j] = b[i * m + j].sub(fac.mul(b[k * m + j]));
            }
        }
    }
    for k in (0..n).rev() {
        let diag = a[k * n + k];
        for j in 0..m {
            let mut s = b[k * m + j];
            for col in (k + 1)..n {
                s = s.sub(a[k * n + col].mul(b[col * m + j]));
            }
            b[k * m + j] = s.div(diag);
        }
    }
    Ok(b)
}

/// Result of verifying optical Schur center elimination and observable-specific
/// PSD channel compression on a 2D coupled barrier + harmonic channel CAP grid.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelOperatorVerification {
    pub full_dim: usize,
    pub center_dim: usize,
    pub energy: f64,
    pub p_full_green: f64,
    pub p_schur_center: f64,
    pub schur_vs_full_rel_diff: f64,
    pub retained_rank: usize,
    pub p_compressed: f64,
    pub actual_tail_error: f64,
    pub certified_tail_bound: f64,
    pub max_singular_value: f64,
}

/// Build a coupled 2D reaction + transverse harmonic oscillator grid
/// (`n_x` reaction slices × `n_y` transverse modes, symmetric barrier
/// `V(x, y) = V_0 sech²(x) + ½ ω(x)² y²` with coupling `c x y²`) and disjoint
/// quadratic CAP absorbers on the left/right outer slices.
///
/// Verifies:
/// 1. Full-domain outgoing Green `P = ‖√(2 W_R) G √(2 W_L)‖_F²` equals the
///    Schur-reduced center trace `‖F_R^{1/2} A_c⁻¹ F_L^{1/2}‖_F²` to machine precision.
/// 2. Unitarity: largest transmission singular value `≤ 1`.
/// 3. Observable-specific PSD channel compression at rank `k_retain` satisfies
///    `0 ≤ P − P_k ≤ ‖A_c⁻¹‖_2² [tr(F_{L,tail}) ‖F_R‖_2 + tr(F_{R,tail}) ‖F_L‖_2]`.
pub fn verify_channel_operator_schur(
    n_x: usize,
    n_y: usize,
    energy: f64,
    k_retain: usize,
) -> Result<ChannelOperatorVerification, SiError> {
    if n_x < 7 || n_x.is_multiple_of(2) || n_y < 2 || k_retain == 0 || k_retain >= n_y {
        return Err(SiError::value(
            "invalid verify_channel_operator_schur sizes",
        ));
    }
    let dx = 0.35_f64;
    let t_kin = 0.5 / (dx * dx);
    let n_half = (n_x - 1) / 2; // left slices 0..n_half, center slice n_half, right slices (n_half+1)..n_x.
    let n_full = n_x * n_y;
    let n_c = n_y;

    // Build full complex matrix A = H - E I - i (W_L + W_R) and CAP diagonals.
    let mut a_full = vec![C64(0.0, 0.0); n_full * n_full];
    let mut w_l = vec![0.0; n_full];
    let mut w_r = vec![0.0; n_full];
    let x_half = 0.5 * (n_x - 1) as f64 * dx;
    let x_cap = 0.55 * x_half;

    for ix in 0..n_x {
        let x = (ix as f64 - n_half as f64) * dx;
        let v_bar = 1.0 / cosh_certified(x).powi(2);
        let cap_l = if x < -x_cap {
            0.8 * (-x - x_cap).powi(2)
        } else {
            0.0
        };
        let cap_r = if x > x_cap {
            0.8 * (x - x_cap).powi(2)
        } else {
            0.0
        };
        for iy in 0..n_y {
            let idx = ix * n_y + iy;
            w_l[idx] = cap_l;
            w_r[idx] = cap_r;
            // Transverse harmonic levels ω_0 (iy + 1/2) with reaction-coupled frequency shift.
            let e_trans = (1.6 + 0.25 * v_bar) * (iy as f64 + 0.5);
            let diag_re = 2.0 * t_kin + v_bar + e_trans - energy;
            a_full[idx * n_full + idx] = C64(diag_re, -(cap_l + cap_r));
            // Transverse off-diagonal anharmonic coupling inside each slice (keeps H symmetric).
            if iy + 1 < n_y {
                let cpl = 0.12 * v_bar * ((iy + 1) as f64).sqrt();
                a_full[idx * n_full + (idx + 1)] = C64(cpl, 0.0);
                a_full[(idx + 1) * n_full + idx] = C64(cpl, 0.0);
            }
            if ix + 1 < n_x {
                let nxt = (ix + 1) * n_y + iy;
                a_full[idx * n_full + nxt] = C64(-t_kin, 0.0);
                a_full[nxt * n_full + idx] = C64(-t_kin, 0.0);
            }
        }
    }

    // 1. Full-domain outgoing Green: solve A X = diag(√(2 W_L)) on active left CAP columns.
    let l_active: Vec<usize> = (0..n_full).filter(|&i| w_l[i] > 0.0).collect();
    let r_active: Vec<usize> = (0..n_full).filter(|&i| w_r[i] > 0.0).collect();
    let mut rhs_l = vec![C64(0.0, 0.0); n_full * l_active.len()];
    for (col, &row) in l_active.iter().enumerate() {
        rhs_l[row * l_active.len() + col] = C64((2.0 * w_l[row]).sqrt(), 0.0);
    }
    let sol_full = solve_complex_multi(&a_full, n_full, &rhs_l, l_active.len())?;
    let mut p_full = 0.0;
    for &r_row in &r_active {
        let wr2 = 2.0 * w_r[r_row];
        for col in 0..l_active.len() {
            p_full += wr2 * sol_full[r_row * l_active.len() + col].norm2();
        }
    }

    // 2. Exact optical Schur center elimination of left block (0..n_half*n_y) and right block.
    let n_lead = n_half * n_y;
    let c_off = n_half * n_y;
    let r_off = (n_half + 1) * n_y;

    let extract_sub = |r0: usize, nr: usize, c0: usize, nc: usize| -> Vec<C64> {
        let mut out = vec![C64(0.0, 0.0); nr * nc];
        for r in 0..nr {
            for c in 0..nc {
                out[r * nc + c] = a_full[(r0 + r) * n_full + (c0 + c)];
            }
        }
        out
    };
    let a_l = extract_sub(0, n_lead, 0, n_lead);
    let c_l = extract_sub(0, n_lead, c_off, n_c);
    let a_r = extract_sub(r_off, n_lead, r_off, n_lead);
    let c_r = extract_sub(r_off, n_lead, c_off, n_c);
    let a_cc = extract_sub(c_off, n_c, c_off, n_c);

    // Self-energies Σ_α = C_αᵀ A_α⁻¹ C_α (note C_α is real).
    let y_l = solve_complex_multi(&a_l, n_lead, &c_l, n_c)?;
    let y_r = solve_complex_multi(&a_r, n_lead, &c_r, n_c)?;
    let mut sig_l = vec![C64(0.0, 0.0); n_c * n_c];
    let mut sig_r = vec![C64(0.0, 0.0); n_c * n_c];
    for i in 0..n_c {
        for j in 0..n_c {
            let (mut sl, mut sr) = (C64(0.0, 0.0), C64(0.0, 0.0));
            for k in 0..n_lead {
                sl = sl.add(c_l[k * n_c + i].mul(y_l[k * n_c + j]));
                sr = sr.add(c_r[k * n_c + i].mul(y_r[k * n_c + j]));
            }
            sig_l[i * n_c + j] = sl;
            sig_r[i * n_c + j] = sr;
        }
    }

    // Center operator A_c = A_cc - Σ_L - Σ_R, optical factors F_α = 2 Im Σ_α (real symmetric PSD).
    let mut a_c = vec![C64(0.0, 0.0); n_c * n_c];
    let mut f_l = vec![0.0; n_c * n_c];
    let mut f_r = vec![0.0; n_c * n_c];
    for i in 0..n_c * n_c {
        a_c[i] = a_cc[i].sub(sig_l[i]).sub(sig_r[i]);
        // Note: A = H - E - i W => Im(A_α^{-1}) >= 0 => Σ_α = C^T A_α^{-1} C has Im Σ_α >= 0,
        // and A_c = A_cc - Σ_L - Σ_R has -Im A_c = Im Σ_L + Im Σ_R = (F_L + F_R)/2 >= 0!
        f_l[i] = 2.0 * sig_l[i].1;
        f_r[i] = 2.0 * sig_r[i].1;
    }

    // Invert A_c directly (center dimension n_c is small) to form G_c = A_c⁻¹.
    let mut eye_c = vec![C64(0.0, 0.0); n_c * n_c];
    for i in 0..n_c {
        eye_c[i * n_c + i] = C64(1.0, 0.0);
    }
    let g_c = solve_complex_multi(&a_c, n_c, &eye_c, n_c)?;

    // Eigendecompose PSD F_L and F_R (ascending order -> largest eigenvalues are at the end).
    let (ev_l, vec_l) = linalg::eigh(&f_l, n_c)?;
    let (ev_r, vec_r) = linalg::eigh(&f_r, n_c)?;

    // Build transmission matrix T_ab = √λ_{R,a} (v_{R,a}ᵀ G_c v_{L,b}) √λ_{L,b}.
    let mut t_mat = vec![C64(0.0, 0.0); n_c * n_c];
    for a in 0..n_c {
        let sr = ev_r[a].max(0.0).sqrt();
        for b in 0..n_c {
            let sl = ev_l[b].max(0.0).sqrt();
            let mut val = C64(0.0, 0.0);
            for i in 0..n_c {
                let vr = vec_r[i * n_c + a];
                for j in 0..n_c {
                    let vl = vec_l[j * n_c + b];
                    val = val.add(C64(vr * vl, 0.0).mul(g_c[i * n_c + j]));
                }
            }
            t_mat[a * n_c + b] = C64(sr * sl, 0.0).mul(val);
        }
    }
    let p_schur: f64 = t_mat.iter().map(|z| z.norm2()).sum();

    // Check largest singular value of T via real Hermitian matrix T† T (real part sufficient for bound?
    // Compute exact real-embedded Hermitian [Re(T†T), -Im(T†T); Im(T†T), Re(T†T)] eigenvalues).
    let mut tdag_t = vec![C64(0.0, 0.0); n_c * n_c];
    for i in 0..n_c {
        for j in 0..n_c {
            let mut s = C64(0.0, 0.0);
            for k in 0..n_c {
                let tik = t_mat[k * n_c + i];
                let tkj = t_mat[k * n_c + j];
                s = s.add(C64(tik.0, -tik.1).mul(tkj));
            }
            tdag_t[i * n_c + j] = s;
        }
    }
    let mut big_tt = vec![0.0; 4 * n_c * n_c];
    for i in 0..n_c {
        for j in 0..n_c {
            let z = tdag_t[i * n_c + j];
            big_tt[i * (2 * n_c) + j] = z.0;
            big_tt[(n_c + i) * (2 * n_c) + (n_c + j)] = z.0;
            big_tt[i * (2 * n_c) + (n_c + j)] = -z.1;
            big_tt[(n_c + i) * (2 * n_c) + j] = z.1;
        }
    }
    let max_sv = linalg::eigvalsh(&big_tt, 2 * n_c)?
        .into_iter()
        .fold(0.0_f64, f64::max)
        .sqrt();

    // Exact spectral norm ‖G_c‖_2 via real-embedded G_c† G_c.
    let mut big_gg = vec![0.0; 4 * n_c * n_c];
    for i in 0..n_c {
        for j in 0..n_c {
            let mut s = C64(0.0, 0.0);
            for k in 0..n_c {
                let gki = g_c[k * n_c + i];
                let gkj = g_c[k * n_c + j];
                s = s.add(C64(gki.0, -gki.1).mul(gkj));
            }
            big_gg[i * (2 * n_c) + j] = s.0;
            big_gg[(n_c + i) * (2 * n_c) + (n_c + j)] = s.0;
            big_gg[i * (2 * n_c) + (n_c + j)] = -s.1;
            big_gg[(n_c + i) * (2 * n_c) + j] = s.1;
        }
    }
    let g_norm_sq = linalg::eigvalsh(&big_gg, 2 * n_c)?
        .into_iter()
        .fold(0.0_f64, f64::max);

    // 3. Observable-specific PSD channel compression: retain top k_retain modes on each side.
    let start = n_c - k_retain;
    let mut p_comp = 0.0;
    for a in start..n_c {
        for b in start..n_c {
            p_comp += t_mat[a * n_c + b].norm2();
        }
    }
    let tr_l_tail: f64 = ev_l[..start].iter().map(|&v| v.max(0.0)).sum();
    let tr_r_tail: f64 = ev_r[..start].iter().map(|&v| v.max(0.0)).sum();
    let norm_fl = ev_l[n_c - 1].max(0.0);
    let norm_fr = ev_r[n_c - 1].max(0.0);
    let cert_bound = g_norm_sq * (tr_l_tail * norm_fr + tr_r_tail * norm_fl);

    Ok(ChannelOperatorVerification {
        full_dim: n_full,
        center_dim: n_c,
        energy,
        p_full_green: p_full,
        p_schur_center: p_schur,
        schur_vs_full_rel_diff: (p_schur - p_full).abs() / p_full.max(1e-30),
        retained_rank: k_retain,
        p_compressed: p_comp,
        actual_tail_error: p_schur - p_comp,
        certified_tail_bound: cert_bound,
        max_singular_value: max_sv,
    })
}

/// Exact uniform isotope scaling law for collinear bimolecular instanton rates:
/// for `m_B = a² m_A` at `β_B = a β_A`, `S_B = a S_A`, `Γ_B = Γ_A / a`, and
/// `k_{0,B} = a⁻¹ k_{0,A} exp(-(a − 1) S_A)` from one shared physical orbit.
pub fn uniform_isotope_scale_collinear(
    mass_ratio_m_b_over_m_a: f64,
    s_a: f64,
    k0_a: f64,
    gamma1_a: f64,
) -> Result<(f64, f64, f64, f64), SiError> {
    if !(mass_ratio_m_b_over_m_a.is_finite()
        && mass_ratio_m_b_over_m_a > 0.0
        && s_a.is_finite()
        && k0_a > 0.0
        && gamma1_a.is_finite())
    {
        return Err(SiError::value(
            "invalid uniform_isotope_scale_collinear args",
        ));
    }
    let a = mass_ratio_m_b_over_m_a.sqrt();
    let s_b = a * s_a;
    let k0_b = (k0_a / a) * exp_certified(-(a - 1.0) * s_a);
    let gamma1_b = gamma1_a / a;
    let k1c_b = k0_b * exp_certified(gamma1_b);
    Ok((s_b, k0_b, gamma1_b, k1c_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optical_schur_center_matches_full_cap_green_and_certifies_psd_compression() {
        let ver = verify_channel_operator_schur(15, 5, 1.85, 2).unwrap();
        assert!(
            ver.schur_vs_full_rel_diff < 1e-13,
            "schur={} vs full={} (rel={})",
            ver.p_schur_center,
            ver.p_full_green,
            ver.schur_vs_full_rel_diff
        );
        assert!(ver.max_singular_value <= 1.0 + 1e-12);
        assert!(ver.actual_tail_error >= -1e-15);
        assert!(
            ver.actual_tail_error <= ver.certified_tail_bound * (1.0 + 1e-12),
            "tail={} > bound={}",
            ver.actual_tail_error,
            ver.certified_tail_bound
        );
    }

    #[test]
    fn uniform_isotope_scaling_reproduces_h3_d3_t3_rates_from_h3_alone() {
        // Exact H3 CCI reference at beta = 2 beta_c: S_H = 23.04663255516,
        // k0_H = 0.00794508, Gamma_H = ln(0.01219945 / 0.00794508).
        let s_h = 23.04663255516;
        let k0_h = 0.00794508;
        let g1_h = (0.01219945_f64 / k0_h).ln();
        // D/H mass ratio ≈ 1.998467, T/H ≈ 2.993718.
        let (_, k0_d, _, k1c_d) =
            uniform_isotope_scale_collinear(1.998467, s_h, k0_h, g1_h).unwrap();
        let (_, k0_t, _, k1c_t) =
            uniform_isotope_scale_collinear(2.993718, s_h, k0_h, g1_h).unwrap();
        assert!((k0_d / 4.06747e-7 - 1.0).abs() < 2e-2);
        assert!((k1c_d / 5.50893e-7 - 1.0).abs() < 2e-2);
        assert!((k0_t / 2.27132e-10 - 1.0).abs() < 3e-2);
        assert!((k1c_t / 2.91029e-10 - 1.0).abs() < 3e-2);
    }
}
