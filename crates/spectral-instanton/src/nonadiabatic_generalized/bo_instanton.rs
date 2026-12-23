//! Born--Oppenheimer instanton on the lower adiabatic surface.

use super::dense::{dense_lu_solve, sym_eigenvalues};
use super::element::{build_gll_element, element_reg_log_measure};
use super::{GeneralizedNaModel, ZarotiadisDoubleHarmonic, PI};

/// 1D Born--Oppenheimer instanton rate `k_BO Z_R` on the lower adiabatic surface
/// `E_-(x) = V_bar(x) - sqrt(dV(x)^2 + Delta^2)`, computed with a folded Lobatto
/// spectral-element half-bounce (`x_dot(0) = x_dot(B/2) = 0`), element-mean
/// bubble regularized fluctuation determinant, and the discrete cyclic-shift zero-mode
/// tangent norm `||dq/dt||_2`.
///
/// Returns `None` when no non-trivial instanton exists (`beta |omega_ddagger| <= 2 pi`),
/// or when `Delta` is too small for the BO surface to be physical (`Delta < 0.20`).
pub fn bo_instanton_1d_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> Option<f64> {
    let k_ho = model.mass * model.omega * model.omega;
    if delta < 0.20 || delta >= k_ho * model.x0 * model.x0 {
        return None;
    }
    // Check crossover criterion beta * hbar * |omega_ddagger| > 2 pi at x = 0.
    // E_-''(0) = k_ho - (k_ho * x0)^2 / delta.
    let e_dd0 = k_ho - (k_ho * model.x0).powi(2) / delta;
    if e_dd0 >= 0.0 {
        return None;
    }
    let omega_dd = (-e_dd0 / model.mass).sqrt();
    if model.beta * model.hbar * omega_dd <= 2.0 * PI * 1.01 {
        return None;
    }

    let adiabat_jet = |x: f64| -> (f64, f64, f64) {
        let (v0, dv0, d2v0) = model.v0_jet(x);
        let (v1, dv1, d2v1) = model.v1_jet(x);
        let vb = 0.5 * (v0 + v1);
        let dvb = 0.5 * (dv0 + dv1);
        let d2vb = 0.5 * (d2v0 + d2v1);
        let dv = 0.5 * (v0 - v1);
        let ddv = 0.5 * (dv0 - dv1);
        let d2dv = 0.5 * (d2v0 - d2v1);
        let r = dv.hypot(delta);
        let dr = (dv * ddv) / r;
        let d2r = (ddv * ddv + dv * d2dv) / r - (dv * dv * ddv * ddv) / (r * r * r);
        (vb - r, dvb - dr, d2vb - d2r)
    };

    // Discretize folded half-bounce on [0, B/2] with symmetric graded GLL elements
    // clustered toward the avoided crossing t = B/4 so sharp cusps at small Delta
    // remain spectrally resolved and satisfy sqrt(|W_bar|) * h << pi on every element.
    let b_tot = model.beta * model.hbar;
    let q_tot = 0.25 * b_tot;
    let elems_q = 5usize;
    let elems_half = 2 * elems_q;
    let p = 6usize;
    let gll = build_gll_element(p).ok()?;

    let h_inner = (q_tot / (elems_q as f64))
        .min(0.35 / omega_dd)
        .max(1e-3 * q_tot);
    let mut w_q = vec![q_tot / (elems_q as f64); elems_q];
    if h_inner < 0.999 * q_tot / (elems_q as f64) {
        let target = q_tot / h_inner;
        let mut lo = 1.0_f64;
        let mut hi = target.max(2.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let mut sum = 0.0;
            let mut pw = 1.0;
            for _ in 0..elems_q {
                sum += pw;
                pw *= mid;
            }
            if sum < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        let mut pw = 1.0;
        for j in 0..elems_q {
            w_q[j] = h_inner * pw;
            pw *= r;
        }
    }
    let mut h_half = Vec::with_capacity(elems_half);
    for j in (0..elems_q).rev() {
        h_half.push(w_q[j]);
    }
    for j in 0..elems_q {
        h_half.push(w_q[j]);
    }

    let n_half = elems_half * p + 1;

    // Initial guess: smooth cosine from -x_init to +x_init on [0, B/2].
    let x_init = (0.65 * model.x0).min(model.x0 - 0.3);
    let mut q = vec![0.0; n_half];
    let mut t_start = 0.0;
    for e in 0..elems_half {
        let he = h_half[e];
        for k in 0..=p {
            let t = t_start + 0.5 * he * (gll.x[k] + 1.0);
            q[e * p + k] = -x_init * (2.0 * PI * t / b_tot).cos();
        }
        t_start += he;
    }

    // Solve stationary point of folded half-action S_half(q) = sum_e [ (m/h_e) q^T Kref q + (h_e/2) sum_k w_k E_-(q_k) ]
    // with free endpoints (Neumann x'(0) = x'(B/2) = 0) and antisymmetry pinned at midpoint q[n_half/2] = 0
    // to eliminate the time-translation zero mode during Newton!
    let mid_idx = n_half / 2;
    q[mid_idx] = 0.0;
    let free_idx: Vec<usize> = (0..n_half).filter(|&i| i != mid_idx).collect();
    let nf = free_idx.len();

    let mut converged = false;
    for _it in 0..100 {
        let mut grad = vec![0.0; n_half];
        let mut hess = vec![vec![0.0; n_half]; n_half];
        for e in 0..elems_half {
            let off = e * p;
            let he = h_half[e];
            let fac = 2.0 * model.mass / he;
            for i in 0..=p {
                let gi = off + i;
                let (_, dv, d2v) = adiabat_jet(q[gi]);
                let wt = 0.5 * he * gll.w[i];
                grad[gi] += wt * dv;
                hess[gi][gi] += wt * d2v;
                for j in 0..=p {
                    let gj = off + j;
                    let kval = fac * gll.k_ref[i][j];
                    grad[gi] += kval * q[gj];
                    hess[gi][gj] += kval;
                }
            }
        }
        let mut gmax = 0.0_f64;
        let mut gf = vec![0.0; nf];
        let mut hff = vec![vec![0.0; nf]; nf];
        for a in 0..nf {
            gf[a] = grad[free_idx[a]];
            gmax = gmax.max(gf[a].abs());
            for b in 0..nf {
                hff[a][b] = hess[free_idx[a]][free_idx[b]];
            }
        }
        if !gmax.is_finite() {
            return None;
        }
        if gmax < 1e-11 {
            converged = true;
            break;
        }
        // Full indefinite Newton solve (bounce has 1 negative mode!).
        let step = dense_lu_solve(&hff, &gf)?;
        let mut alpha = 1.0;
        let step_max = step.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
        if step_max > 0.35 {
            alpha = 0.35 / step_max;
        }
        for a in 0..nf {
            q[free_idx[a]] -= alpha * step[a];
        }
        q[mid_idx] = 0.0;
    }
    if !converged {
        return None;
    }

    // Check non-triviality (amplitude must exceed 0.1).
    let amp = q.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    if amp < 0.1 {
        return None;
    }

    // Unfold to full periodic ring of E_full = 2 * elems_half elements (N_ring = 2 * elems_half * p nodes).
    let e_full = 2 * elems_half;
    let n_ring = e_full * p;
    let mut h_full = Vec::with_capacity(e_full);
    h_full.extend_from_slice(&h_half);
    h_full.extend(h_half.iter().rev().copied());
    let mut q_ring = vec![0.0; n_ring];
    for i in 0..n_half {
        q_ring[i] = q[i];
    }
    for i in 1..(n_half - 1) {
        q_ring[n_ring - i] = q[i];
    }

    // Compute full bounce action S_full, full ring Hessian H_ring,
    // and element-mean regularized free measure.
    let mut s_full = 0.0;
    let mut h_ring = vec![vec![0.0; n_ring]; n_ring];
    let mut log_pref_reg = 0.0;

    for e in 0..e_full {
        let he = h_full[e];
        let mut qe = vec![0.0; p + 1];
        for k in 0..=p {
            qe[k] = q_ring[(e * p + k) % n_ring];
        }
        let mut s_kin_e = 0.0;
        let mut s_pot_e = 0.0;
        let fac = 2.0 * model.mass / he;
        let mut h_bb = vec![vec![0.0; p - 1]; p - 1];
        for i in 0..=p {
            let gi = (e * p + i) % n_ring;
            let (v, _, d2v) = adiabat_jet(qe[i]);
            let wt = 0.5 * he * gll.w[i];
            s_pot_e += wt * v;
            h_ring[gi][gi] += wt * d2v;
            if i >= 1 && i < p {
                h_bb[i - 1][i - 1] += wt * d2v;
            }
            for j in 0..=p {
                let gj = (e * p + j) % n_ring;
                let kval = fac * gll.k_ref[i][j];
                s_kin_e += 0.5 * kval * qe[i] * qe[j];
                h_ring[gi][gj] += kval;
                if i >= 1 && i < p && j >= 1 && j < p {
                    h_bb[i - 1][j - 1] += kval;
                }
            }
        }
        s_full += s_kin_e + s_pot_e;
        log_pref_reg += element_reg_log_measure(he, model.mass, model.hbar, &h_bb, &gll)?;
    }

    // Compute the discrete cyclic-shift zero-mode tangent vector u[i] = dq/dt
    // directly from the GLL differentiation matrix D (averaging left/right element
    // derivatives at shared vertices). Under the path-integral coordinate measure,
    // ||u||_2 / sqrt(det' H_ring) is an exact algebraic invariant of arbitrary mesh grading.
    let mut u_zero = vec![0.0; n_ring];
    let mut count = vec![0usize; n_ring];
    for e in 0..e_full {
        let he = h_full[e];
        let mut qe = vec![0.0; p + 1];
        for k in 0..=p {
            qe[k] = q_ring[(e * p + k) % n_ring];
        }
        for i in 0..=p {
            let mut dq_dxi = 0.0;
            for j in 0..=p {
                dq_dxi += gll.d_mat[i][j] * qe[j];
            }
            let gi = (e * p + i) % n_ring;
            u_zero[gi] += (2.0 / he) * dq_dxi;
            count[gi] += 1;
        }
    }
    for i in 0..n_ring {
        u_zero[i] /= count[i] as f64;
    }
    let u_norm = u_zero.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(u_norm > 1e-10) {
        return None;
    }
    // Verify u_zero is genuinely in the near-nullspace of H_ring.
    let mut hu_norm2 = 0.0;
    for i in 0..n_ring {
        let mut s = 0.0;
        for j in 0..n_ring {
            s += h_ring[i][j] * u_zero[j];
        }
        hu_norm2 += s * s;
    }
    if hu_norm2.sqrt() / u_norm > 1e-2 {
        return None;
    }

    // Symmetrize H_ring and compute all eigenvalues via Jacobi.
    let evals = sym_eigenvalues(&h_ring);
    // Locate the zero mode (smallest |lambda|) and verify exactly 1 negative mode.
    let mut zero_idx = 0usize;
    let mut min_abs = f64::INFINITY;
    for (i, &ev) in evals.iter().enumerate() {
        if ev.abs() < min_abs {
            min_abs = ev.abs();
            zero_idx = i;
        }
    }
    if min_abs > 1e-2 {
        return None;
    }
    let mut neg_count = 0usize;
    let mut log_abs_det_prime = 0.0;
    for (i, &ev) in evals.iter().enumerate() {
        if i == zero_idx {
            continue;
        }
        if ev < 0.0 {
            neg_count += 1;
        }
        if ev.abs() < 1e-14 {
            return None;
        }
        log_abs_det_prime += ev.abs().ln();
    }
    if neg_count != 1 {
        return None;
    }

    // Analytic continuation of the single negative fluctuation mode contributes a
    // factor of 1/2 to Im Z_ring, cancelling the factor of 2 in k Z_R = (2 / B) Im Z_ring.
    // Dividing out the cyclic S^1 orbit length B yields the prefactor u_norm.
    let log_rate = -s_full / model.hbar
        + log_pref_reg
        + 0.5 * ((n_ring - 1) as f64) * (2.0 * PI * model.hbar).ln()
        - 0.5 * log_abs_det_prime
        + u_norm.ln();
    Some(log_rate.exp())
}
