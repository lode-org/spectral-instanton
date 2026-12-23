//! Value of one branch: prefactor at a fixed imaginary time and the saddle in it.

use super::branches::{vertex_constraints, BranchKind, BranchSpec};
use super::dense::{cholesky_decomp, cholesky_logdet, cholesky_solve, gauss_int_1d};
use super::element::{element_reg_log_measure, GllElement};
use super::minimize::minimize_ring;
use super::ring::EvalCounts;
use super::{GeneralizedLobattoOptions, GeneralizedNaModel, PI};
use crate::quad::gauss_legendre_rule;

struct TauEval {
    c: f64,
    s_eff: f64,
    q: Vec<f64>,
    action_valid: bool,
}

fn eval_branch_at_tau(
    model: &dyn GeneralizedNaModel,
    beta_hbar: f64,
    tau: f64,
    delta: f64,
    xa: f64,
    elems: usize,
    gll: &GllElement,
    gl24: &crate::quad::QuadratureRule,
    branch: BranchSpec,
    q_init: &[f64],
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> TauEval {
    // At x_alpha == 0, electronic flux intervals [-xa, xa] have measure zero -> exact c = 0!
    if xa <= 1e-14 && branch.kind != BranchKind::Nn {
        return TauEval {
            c: 0.0,
            s_eff: f64::INFINITY,
            q: q_init.to_vec(),
            action_valid: false,
        };
    }

    let p = gll.p;
    let m_step = elems * p;
    let n_tot = 4 * m_step;
    let mass = model.mass();
    let hbar = model.hbar();
    let taus = [
        0.5 * tau,
        0.5 * tau,
        0.5 * (beta_hbar - tau),
        0.5 * (beta_hbar - tau),
    ];

    let (q, cur, vc) = minimize_ring(
        model, taus, delta, elems, gll, branch, xa, q_init, opts, counts,
    );
    if !cur.valid || !cur.s_eff.is_finite() {
        return TauEval {
            c: 0.0,
            s_eff: f64::INFINITY,
            q,
            action_valid: false,
        };
    }

    // Partition ring DOFs into delta-pinned, tight (non-Gaussian / finite-window / near-boundary),
    // and deep interior (eliminated analytically via Cholesky Schur complement).
    let mut lo = vec![-1e9; n_tot];
    let mut hi = vec![1e9; n_tot];
    let mut is_delta = vec![false; n_tot];
    for v in 0..4 {
        lo[v * m_step] = vc[v].lo;
        hi[v * m_step] = vc[v].hi;
        is_delta[v * m_step] = vc[v].is_delta;
    }

    let mut tight = Vec::new();
    let mut interior = Vec::new();
    for i in 0..n_tot {
        if is_delta[i] {
            continue;
        }
        let is_vert = i % m_step == 0;
        if !is_vert {
            interior.push(i);
            continue;
        }
        let has_two_sided = lo[i] > -1e8 && hi[i] < 1e8;
        if has_two_sided {
            tight.push(i);
            continue;
        }
        let sig = 1.0 / (cur.hess[i][i] / hbar).max(1e-6).sqrt();
        if (q[i] - lo[i]) < 4.5 * sig || (hi[i] - q[i]) < 4.5 * sig {
            tight.push(i);
        } else {
            interior.push(i);
        }
    }

    let ni = interior.len();
    let nt = tight.len();
    let mut hii = vec![vec![0.0; ni]; ni];
    for a in 0..ni {
        for b in 0..ni {
            hii[a][b] = cur.hess[interior[a]][interior[b]];
        }
    }
    let Some(lii) = cholesky_decomp(&hii) else {
        return TauEval {
            c: 0.0,
            s_eff: cur.s_eff,
            q,
            action_valid: true,
        };
    };

    // Regularized measure across all 4 * elems GLL elements.
    let mut log_pref = 0.0;
    let nb = p - 1;
    for s in 0..4 {
        let h_e = taus[s] / (elems as f64);
        for e in 0..elems {
            let mut h_bb = vec![vec![0.0; nb]; nb];
            let off = s * m_step + e * p;
            for i in 0..nb {
                for j in 0..nb {
                    h_bb[i][j] = cur.hess[(off + 1 + i) % n_tot][(off + 1 + j) % n_tot];
                }
            }
            let Some(lp) = element_reg_log_measure(h_e, mass, hbar, &h_bb, gll) else {
                return TauEval {
                    c: 0.0,
                    s_eff: cur.s_eff,
                    q,
                    action_valid: true,
                };
            };
            log_pref += lp;
        }
    }
    let log_int = 0.5 * (ni as f64) * (2.0 * PI * hbar).ln() - 0.5 * cholesky_logdet(&lii);

    let mut stt = vec![vec![0.0; nt]; nt];
    let mut gt = vec![0.0; nt];
    if nt > 0 {
        let mut hit = vec![vec![0.0; ni]; nt];
        for a in 0..nt {
            for b in 0..ni {
                hit[a][b] = cur.hess[interior[b]][tight[a]];
            }
        }
        let inv_hit: Vec<Vec<f64>> = hit.iter().map(|col| cholesky_solve(&lii, col)).collect();
        for a in 0..nt {
            gt[a] = cur.grad[tight[a]];
            for b in 0..nt {
                let mut s = cur.hess[tight[a]][tight[b]];
                for k in 0..ni {
                    s -= hit[a][k] * inv_hit[b][k];
                }
                stt[a][b] = s;
            }
        }
    }

    // Tight integral I0 and 1st/2nd moments for Appendix C boundary-pinned flux corrections.
    let i0: f64;
    let mut mean_u = vec![0.0; nt];
    let mut mean_u2 = vec![0.0; nt];
    let mut mean_u0u1 = 0.0_f64;
    if nt == 0 {
        i0 = 1.0;
    } else if nt == 1 {
        let idx = tight[0];
        let a = lo[idx] - q[idx];
        let b = hi[idx] - q[idx];
        let prec = stt[0][0] / hbar;
        let g0 = gt[0] / hbar;
        if prec > 1e-12 && b > a {
            let mu = -g0 / prec;
            let sig = 1.0 / prec.sqrt();
            let center = mu.clamp(a, b);
            let slope = prec * (center - mu).abs();
            let span = if slope > 1e-12 {
                (8.0 * sig).min(36.0 / slope)
            } else {
                8.0 * sig
            };
            let u_lo = a.max(center - span);
            let u_hi = b.min(center + span);
            if u_hi > u_lo {
                let mid = 0.5 * (u_lo + u_hi);
                let half = 0.5 * (u_hi - u_lo);
                let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
                for k in 0..gl24.nodes.len() {
                    let u = mid + half * gl24.nodes[k];
                    let w = half * gl24.weights[k];
                    let expo = -(g0 * u + 0.5 * prec * u * u);
                    if expo > -700.0 && expo < 700.0 {
                        let v = w * expo.exp();
                        s0 += v;
                        s1 += v * u;
                        s2 += v * u * u;
                    }
                }
                i0 = s0;
                if s0 > 0.0 {
                    mean_u[0] = s1 / s0;
                    mean_u2[0] = s2 / s0;
                }
            } else {
                i0 = 0.0;
            }
        } else {
            i0 = 0.0;
        }
    } else if nt == 2 {
        let i_a = tight[0];
        let i_b = tight[1];
        let a0 = lo[i_a] - q[i_a];
        let b0 = hi[i_a] - q[i_a];
        let a1 = lo[i_b] - q[i_b];
        let b1 = hi[i_b] - q[i_b];
        let s00 = stt[0][0] / hbar;
        let s01 = stt[0][1] / hbar;
        let s11 = stt[1][1] / hbar;
        let g0 = gt[0] / hbar;
        let g1 = gt[1] / hbar;
        let det = s00 * s11 - s01 * s01;
        if det > 1e-14 && s11 > 1e-14 && b0 > a0 && b1 > a1 {
            let a_marg = det / s11;
            let sig0 = 1.0 / a_marg.sqrt();
            let sig1 = 1.0 / s11.sqrt();
            let mu0 = -(s11 * g0 - s01 * g1) / det;
            let center0 = mu0.clamp(a0, b0);
            let slope0 = a_marg * (center0 - mu0).abs();
            let span0 = if slope0 > 1e-12 {
                (8.0 * sig0).min(36.0 / slope0)
            } else {
                8.0 * sig0
            };
            let u0_lo = a0.max(center0 - span0);
            let u0_hi = b0.min(center0 + span0);
            let (mut s0, mut su0, mut su0sq, mut su1, mut su1sq, mut su0u1) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            if u0_hi > u0_lo {
                let mid0 = 0.5 * (u0_lo + u0_hi);
                let half0 = 0.5 * (u0_hi - u0_lo);
                for k0 in 0..gl24.nodes.len() {
                    let u0 = mid0 + half0 * gl24.nodes[k0];
                    let w0 = half0 * gl24.weights[k0];
                    let mu1 = -(g1 + s01 * u0) / s11;
                    let c1 = mu1.clamp(a1, b1);
                    let slope1 = s11 * (c1 - mu1).abs();
                    let span1 = if slope1 > 1e-12 {
                        (8.0 * sig1).min(36.0 / slope1)
                    } else {
                        8.0 * sig1
                    };
                    let u1_lo = a1.max(c1 - span1);
                    let u1_hi = b1.min(c1 + span1);
                    if !(u1_hi > u1_lo) {
                        continue;
                    }
                    let peak_exp = -(g0 * u0
                        + g1 * c1
                        + 0.5 * (s00 * u0 * u0 + 2.0 * s01 * u0 * c1 + s11 * c1 * c1));
                    if !(peak_exp > -700.0 && peak_exp < 700.0) {
                        continue;
                    }
                    let w0_peak = w0 * peak_exp.exp();
                    let mid1 = 0.5 * (u1_lo + u1_hi);
                    let half1 = 0.5 * (u1_hi - u1_lo);
                    let (mut j0, mut j1, mut j2) = (0.0, 0.0, 0.0);
                    for k1 in 0..gl24.nodes.len() {
                        let u1 = mid1 + half1 * gl24.nodes[k1];
                        let w1 = half1 * gl24.weights[k1];
                        let rel_exp = -0.5 * s11 * (u1 - c1) * (u1 + c1 - 2.0 * mu1);
                        if rel_exp > -700.0 {
                            let v = w1 * rel_exp.exp();
                            j0 += v;
                            j1 += v * u1;
                            j2 += v * u1 * u1;
                        }
                    }
                    let dj0 = w0_peak * j0;
                    let dj1 = w0_peak * j1;
                    let dj2 = w0_peak * j2;
                    s0 += dj0;
                    su0 += dj0 * u0;
                    su0sq += dj0 * u0 * u0;
                    su1 += dj1;
                    su1sq += dj2;
                    su0u1 += dj1 * u0;
                }
            }
            i0 = s0;
            if s0 > 0.0 {
                mean_u[0] = su0 / s0;
                mean_u2[0] = su0sq / s0;
                mean_u[1] = su1 / s0;
                mean_u2[1] = su1sq / s0;
                mean_u0u1 = su0u1 / s0;
            }
        } else {
            i0 = 0.0;
        }
    } else if nt == 3 {
        // Rare 3D tight case: nested GL12 + analytic inner Gaussian.
        if let Ok(gl12) = gauss_legendre_rule(12) {
            let (i_a, i_b, i_c) = (tight[0], tight[1], tight[2]);
            let (a0, b0) = (lo[i_a] - q[i_a], hi[i_a] - q[i_a]);
            let (a1, b1) = (lo[i_b] - q[i_b], hi[i_b] - q[i_b]);
            let (a2, b2) = (lo[i_c] - q[i_c], hi[i_c] - q[i_c]);
            let sig0 = 1.0 / (stt[0][0] / hbar).max(1e-6).sqrt();
            let sig1 = 1.0 / (stt[1][1] / hbar).max(1e-6).sqrt();
            let (u0_lo, u0_hi) = (a0.max(-8.0 * sig0), b0.min(8.0 * sig0));
            let (u1_lo, u1_hi) = (a1.max(-8.0 * sig1), b1.min(8.0 * sig1));
            let s22 = stt[2][2] / hbar;
            let mut sum = 0.0;
            if u0_hi > u0_lo && u1_hi > u1_lo && s22 > 1e-12 {
                let (m0, h0) = (0.5 * (u0_lo + u0_hi), 0.5 * (u0_hi - u0_lo));
                let (m1, h1) = (0.5 * (u1_lo + u1_hi), 0.5 * (u1_hi - u1_lo));
                for k0 in 0..12 {
                    let u0 = m0 + h0 * gl12.nodes[k0];
                    let w0 = h0 * gl12.weights[k0];
                    for k1 in 0..12 {
                        let u1 = m1 + h1 * gl12.nodes[k1];
                        let w1 = h1 * gl12.weights[k1];
                        let b2eff = (gt[2] + stt[0][2] * u0 + stt[1][2] * u1) / hbar;
                        let mu2 = -b2eff / s22;
                        let exp01 = -(gt[0] * u0
                            + gt[1] * u1
                            + 0.5
                                * (stt[0][0] * u0 * u0
                                    + 2.0 * stt[0][1] * u0 * u1
                                    + stt[1][1] * u1 * u1))
                            / hbar
                            + 0.5 * s22 * mu2 * mu2;
                        if exp01 > -700.0 {
                            sum += w0 * w1 * exp01.exp() * gauss_int_1d(a2, b2, mu2, s22);
                        }
                    }
                }
            }
            i0 = sum;
        } else {
            i0 = 0.0;
        }
    } else if nt == 4 {
        // Rare 4D tight case (Ee with all 4 vertices near boundaries): nested GL8 + analytic 4th Gaussian.
        if let Ok(gl8) = gauss_legendre_rule(8) {
            let (i_a, i_b, i_c, i_d) = (tight[0], tight[1], tight[2], tight[3]);
            let (a0, b0) = (lo[i_a] - q[i_a], hi[i_a] - q[i_a]);
            let (a1, b1) = (lo[i_b] - q[i_b], hi[i_b] - q[i_b]);
            let (a2, b2) = (lo[i_c] - q[i_c], hi[i_c] - q[i_c]);
            let (a3, b3) = (lo[i_d] - q[i_d], hi[i_d] - q[i_d]);
            let sig0 = 1.0 / (stt[0][0] / hbar).max(1e-6).sqrt();
            let sig1 = 1.0 / (stt[1][1] / hbar).max(1e-6).sqrt();
            let sig2 = 1.0 / (stt[2][2] / hbar).max(1e-6).sqrt();
            let (u0_lo, u0_hi) = (a0.max(-7.0 * sig0), b0.min(7.0 * sig0));
            let (u1_lo, u1_hi) = (a1.max(-7.0 * sig1), b1.min(7.0 * sig1));
            let (u2_lo, u2_hi) = (a2.max(-7.0 * sig2), b2.min(7.0 * sig2));
            let s33 = stt[3][3] / hbar;
            let mut sum = 0.0;
            if u0_hi > u0_lo && u1_hi > u1_lo && u2_hi > u2_lo && s33 > 1e-12 {
                let (m0, h0) = (0.5 * (u0_lo + u0_hi), 0.5 * (u0_hi - u0_lo));
                let (m1, h1) = (0.5 * (u1_lo + u1_hi), 0.5 * (u1_hi - u1_lo));
                let (m2, h2) = (0.5 * (u2_lo + u2_hi), 0.5 * (u2_hi - u2_lo));
                for k0 in 0..8 {
                    let u0 = m0 + h0 * gl8.nodes[k0];
                    let w0 = h0 * gl8.weights[k0];
                    for k1 in 0..8 {
                        let u1 = m1 + h1 * gl8.nodes[k1];
                        let w1 = h1 * gl8.weights[k1];
                        for k2 in 0..8 {
                            let u2 = m2 + h2 * gl8.nodes[k2];
                            let w2 = h2 * gl8.weights[k2];
                            let b3eff =
                                (gt[3] + stt[0][3] * u0 + stt[1][3] * u1 + stt[2][3] * u2) / hbar;
                            let mu3 = -b3eff / s33;
                            let q012 = gt[0] * u0
                                + gt[1] * u1
                                + gt[2] * u2
                                + 0.5
                                    * (stt[0][0] * u0 * u0
                                        + stt[1][1] * u1 * u1
                                        + stt[2][2] * u2 * u2
                                        + 2.0 * stt[0][1] * u0 * u1
                                        + 2.0 * stt[0][2] * u0 * u2
                                        + 2.0 * stt[1][2] * u1 * u2);
                            let exp012 = -q012 / hbar + 0.5 * s33 * mu3 * mu3;
                            if exp012 > -700.0 {
                                sum += w0 * w1 * w2 * exp012.exp() * gauss_int_1d(a3, b3, mu3, s33);
                            }
                        }
                    }
                }
            }
            i0 = sum;
        } else {
            i0 = 0.0;
        }
    } else {
        i0 = 0.0;
    }

    if !(i0 > 0.0) || !i0.is_finite() {
        return TauEval {
            c: 0.0,
            s_eff: cur.s_eff,
            q,
            action_valid: true,
        };
    }

    let panel_boundary_grads = |s: usize, a: usize, b: usize| -> (f64, f64) {
        let pe = &cur.panels[s];
        let kab = pe.k_mat[a][b];
        if !kab.is_finite() || kab.abs() < 1e-300 {
            return (f64::NAN, f64::NAN);
        }
        let last = pe.g_kin.len() - 1;
        let d0 = pe.g_kin[0] - hbar * pe.dk[0][a][b] / kab;
        let dp = pe.g_kin[last] - hbar * pe.dk[last][a][b] / kab;
        (d0, dp)
    };

    let flux_pref = match branch.kind {
        BranchKind::Ee => cur.sign * (delta / hbar) * (delta / hbar),
        BranchKind::Ne => {
            let (d0, _) = panel_boundary_grads(0, branch.phi1, branch.kap1);
            let (_, d3) = panel_boundary_grads(3, branch.kap2, branch.phi1);
            -cur.sign * (delta / hbar) * ((d0 - d3) / (2.0 * mass))
        }
        BranchKind::En => {
            let (_, d1) = panel_boundary_grads(1, branch.kap1, branch.phi2);
            let (d2, _) = panel_boundary_grads(2, branch.phi2, branch.kap2);
            -cur.sign * (delta / hbar) * ((d1 - d2) / (2.0 * mass))
        }
        BranchKind::Nn => {
            let (ds0_0, _) = panel_boundary_grads(0, branch.phi1, branch.kap1);
            let (_, ds1_p) = panel_boundary_grads(1, branch.kap1, branch.phi2);
            let (ds2_0, _) = panel_boundary_grads(2, branch.phi2, branch.kap2);
            let (_, ds3_p) = panel_boundary_grads(3, branch.kap2, branch.phi1);

            // Exact Appendix C Eq. (C7)-(C11) half-ring cross-second-derivatives and dg/dx.
            let half_ring = |start_panel: usize| -> Option<(f64, f64, f64, usize)> {
                let va = (start_panel * m_step) % n_tot;
                let vmid = ((start_panel + 1) * m_step) % n_tot;
                let vb = ((start_panel + 2) * m_step) % n_tot;
                let mid_is_tight = tight.contains(&vmid);
                let mut mn = Vec::with_capacity(2 * m_step);
                for k in 1..m_step {
                    mn.push((start_panel * m_step + k) % n_tot);
                }
                if !mid_is_tight {
                    mn.push(vmid);
                }
                for k in 1..m_step {
                    mn.push(((start_panel + 1) * m_step + k) % n_tot);
                }
                let nm = mn.len();
                let mut hmm = vec![vec![0.0; nm]; nm];
                for i in 0..nm {
                    for j in 0..nm {
                        hmm[i][j] = cur.hess[mn[i]][mn[j]];
                    }
                }
                let lmm = cholesky_decomp(&hmm)?;
                let mut ha = vec![0.0; nm];
                let mut hb = vec![0.0; nm];
                for i in 0..nm {
                    ha[i] = cur.hess[mn[i]][va];
                    hb[i] = cur.hess[mn[i]][vb];
                }
                let inv_ha = cholesky_solve(&lmm, &ha);
                let inv_hb = cholesky_solve(&lmm, &hb);
                let mut d2s = cur.hess[va][vb];
                for i in 0..nm {
                    d2s -= ha[i] * inv_hb[i];
                }
                let mut dg_a = if mid_is_tight {
                    cur.hess[vmid][va]
                } else {
                    0.0
                };
                let mut dg_b = if mid_is_tight {
                    cur.hess[vmid][vb]
                } else {
                    0.0
                };
                if mid_is_tight {
                    for i in 0..nm {
                        dg_a -= cur.hess[vmid][mn[i]] * inv_ha[i];
                        dg_b -= cur.hess[vmid][mn[i]] * inv_hb[i];
                    }
                }
                Some((d2s, dg_a, dg_b, vmid))
            };

            let (Some((d2s_01, dg01_0, dg01_2, vm1)), Some((d2s_23, dg23_2, dg23_0, vm3))) =
                (half_ring(0), half_ring(2))
            else {
                return TauEval {
                    c: 0.0,
                    s_eff: cur.s_eff,
                    q,
                    action_valid: true,
                };
            };
            let (mut eu1, mut eu1sq, mut eu3, mut eu3sq, mut eu1u3) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut idx1, mut idx3) = (None, None);
            for k in 0..nt {
                if tight[k] == vm1 {
                    eu1 = mean_u[k];
                    eu1sq = mean_u2[k];
                    idx1 = Some(k);
                }
                if tight[k] == vm3 {
                    eu3 = mean_u[k];
                    eu3sq = mean_u2[k];
                    idx3 = Some(k);
                }
            }
            if nt == 2 && idx1.is_some() && idx3.is_some() {
                eu1u3 = mean_u0u1;
            }
            let d0 = ds0_0 - ds3_p;
            let d2 = ds1_p - ds2_0;
            let vel_exp = d0 * d2
                + d0 * (dg01_2 * eu1 - dg23_2 * eu3)
                + d2 * (dg01_0 * eu1 - dg23_0 * eu3)
                + dg01_0 * dg01_2 * eu1sq
                + dg23_0 * dg23_2 * eu3sq
                - (dg01_0 * dg23_2 + dg23_0 * dg01_2) * eu1u3;
            (vel_exp - hbar * (d2s_01 + d2s_23)) / (4.0 * mass * mass)
        }
    };

    let allow_neg = matches!(branch.kind, BranchKind::Ne | BranchKind::En)
        && (branch.kap1, branch.kap2) == (1, 0);
    if !flux_pref.is_finite() || flux_pref == 0.0 || (!allow_neg && !(flux_pref > 0.0)) {
        return TauEval {
            c: 0.0,
            s_eff: cur.s_eff,
            q,
            action_valid: true,
        };
    }

    let log_abs_c = -cur.s_eff / hbar + log_pref + log_int + i0.ln() + flux_pref.abs().ln();
    TauEval {
        c: flux_pref.signum() * log_abs_c.exp(),
        s_eff: cur.s_eff,
        q,
        action_valid: true,
    }
}

fn build_seed_q(v_pos: [f64; 4], elems: usize, gll: &GllElement) -> Vec<f64> {
    let p = gll.p;
    let m_step = elems * p;
    let n_tot = 4 * m_step;
    let mut q = vec![0.0; n_tot];
    for s in 0..4 {
        let a = v_pos[s];
        let b = v_pos[(s + 1) % 4];
        for e in 0..elems {
            for k in 0..p {
                let frac = ((e as f64) + 0.5 * (gll.x[k] + 1.0)) / (elems as f64);
                q[s * m_step + e * p + k] = a + frac * (b - a);
            }
        }
    }
    q
}

pub(super) fn eval_branch_rate(
    model: &dyn GeneralizedNaModel,
    beta_hbar: f64,
    delta: f64,
    xa: f64,
    elems: usize,
    gll: &GllElement,
    gl24: &crate::quad::QuadratureRule,
    branch: BranchSpec,
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> (f64, f64) {
    if xa <= 1e-14 && branch.kind != BranchKind::Nn {
        return (0.0, 0.0);
    }
    let vc = vertex_constraints(branch, xa);
    let xr = model.x_reactant_guess();
    let xp = model.x_product_guess();

    // Candidate 1: vertices in reactant/product wells (clamped to bounds) — catches adiabatic mixing!
    let vp_well = [
        0.0_f64.clamp(vc[0].lo, vc[0].hi),
        xr.clamp(vc[1].lo, vc[1].hi),
        0.0_f64.clamp(vc[2].lo, vc[2].hi),
        xp.clamp(vc[3].lo, vc[3].hi),
    ];
    let q_well = build_seed_q(vp_well, elems, gll);

    // Candidate 2 (only needed for mismatched electronic states kap1==1 or kap2==0):
    // pin mismatched vertex at its boundary to avoid starting deep in the forbidden diabatic well.
    let mut seeds = vec![q_well];
    if branch.kap1 == 1 || branch.kap2 == 0 {
        let vp_pin = [
            0.0_f64.clamp(vc[0].lo, vc[0].hi),
            (if branch.kap1 == 0 { xr } else { -xa }).clamp(vc[1].lo, vc[1].hi),
            0.0_f64.clamp(vc[2].lo, vc[2].hi),
            (if branch.kap2 == 1 { xp } else { xa }).clamp(vc[3].lo, vc[3].hi),
        ];
        seeds.push(build_seed_q(vp_pin, elems, gll));
    }

    let is_sym_tau = model.is_symmetric()
        && ((branch.kind == BranchKind::Ee && branch.kap1 + branch.kap2 == 1)
            || (branch.kind == BranchKind::Nn
                && branch.phi1 + branch.phi2 == 1
                && branch.kap1 + branch.kap2 == 1));

    // Pick best initial seed at tau = beta_hbar / 2.
    let mut best_seed = seeds[0].clone();
    if seeds.len() > 1 {
        let e_a = eval_branch_at_tau(
            model,
            beta_hbar,
            0.5 * beta_hbar,
            delta,
            xa,
            elems,
            gll,
            gl24,
            branch,
            &seeds[0],
            opts,
            counts,
        );
        let e_b = eval_branch_at_tau(
            model,
            beta_hbar,
            0.5 * beta_hbar,
            delta,
            xa,
            elems,
            gll,
            gl24,
            branch,
            &seeds[1],
            opts,
            counts,
        );
        best_seed = match (e_a.action_valid, e_b.action_valid) {
            (true, true) => {
                if e_b.s_eff < e_a.s_eff {
                    e_b.q
                } else {
                    e_a.q
                }
            }
            (false, true) => e_b.q,
            _ => e_a.q,
        };
    }

    let max_score = |e: &TauEval| -> f64 {
        if e.action_valid && e.s_eff.is_finite() {
            e.s_eff
        } else {
            f64::NEG_INFINITY
        }
    };

    let (tau_star, mid) = if is_sym_tau {
        let ts = 0.5 * beta_hbar;
        let ev = eval_branch_at_tau(
            model, beta_hbar, ts, delta, xa, elems, gll, gl24, branch, &best_seed, opts, counts,
        );
        (ts, ev)
    } else {
        // Golden-section search maximizing S_eff(tau) on [0.12*B, 0.88*B].
        let mut a = 0.12 * beta_hbar;
        let mut b = 0.88 * beta_hbar;
        let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut c1 = b - gr * (b - a);
        let mut c2 = a + gr * (b - a);
        let mut e1 = eval_branch_at_tau(
            model, beta_hbar, c1, delta, xa, elems, gll, gl24, branch, &best_seed, opts, counts,
        );
        let mut e2 = eval_branch_at_tau(
            model, beta_hbar, c2, delta, xa, elems, gll, gl24, branch, &best_seed, opts, counts,
        );
        for _ in 0..20 {
            if max_score(&e1) > max_score(&e2) {
                b = c2;
                c2 = c1;
                e2 = e1;
                c1 = b - gr * (b - a);
                e1 = eval_branch_at_tau(
                    model, beta_hbar, c1, delta, xa, elems, gll, gl24, branch, &e2.q, opts, counts,
                );
            } else {
                a = c1;
                c1 = c2;
                e1 = e2;
                c2 = a + gr * (b - a);
                e2 = eval_branch_at_tau(
                    model, beta_hbar, c2, delta, xa, elems, gll, gl24, branch, &e1.q, opts, counts,
                );
            }
            if b - a < 2e-4 * beta_hbar {
                break;
            }
        }
        let ts = 0.5 * (a + b);
        let seed_mid = if max_score(&e1) >= max_score(&e2) {
            &e1.q
        } else {
            &e2.q
        };
        let ev = eval_branch_at_tau(
            model, beta_hbar, ts, delta, xa, elems, gll, gl24, branch, seed_mid, opts, counts,
        );
        (ts, ev)
    };

    if !mid.action_valid || mid.c == 0.0 || !mid.c.is_finite() {
        return (0.0, 0.0);
    }

    let dt = (5e-4 * beta_hbar).min(3e-3);
    let ep = eval_branch_at_tau(
        model,
        beta_hbar,
        tau_star + dt,
        delta,
        xa,
        elems,
        gll,
        gl24,
        branch,
        &mid.q,
        opts,
        counts,
    );
    let em = eval_branch_at_tau(
        model,
        beta_hbar,
        tau_star - dt,
        delta,
        xa,
        elems,
        gll,
        gl24,
        branch,
        &mid.q,
        opts,
        counts,
    );
    if !ep.action_valid || !em.action_valid {
        return (0.0, 0.0);
    }
    let neg_d2s = -(ep.s_eff - 2.0 * mid.s_eff + em.s_eff) / (dt * dt);
    if !(neg_d2s > 1e-8) || !neg_d2s.is_finite() {
        return (0.0, 0.0);
    }
    let k_val = (2.0 * PI * model.hbar() / neg_d2s).sqrt() * mid.c;
    (k_val, mid.c)
}
