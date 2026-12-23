mod bo_instanton;
mod boundary;
mod limits;
mod paths;
mod propagator;
mod scattering;

use super::branches::{BranchKind, BranchSpec};
use super::dense::{cholesky_decomp, cholesky_logdet};
use super::element::{build_gll_element, element_reg_log_measure};
use super::matrix_exponential::{mat_exp_2x2_jet, MatExp2x2Jet};
use super::ring::{eval_ring, EvalCounts};
use super::*;

/// Compare with the error `tolerance` for values below 1, and relative to larger ones.
fn assert_close(found: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (found - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{what}: {found:.15e} against {expected:.15e}"
    );
}

/// The same for all components of two vectors, relative to the largest one.
fn assert_all_close(found: &[f64], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(found.len(), expected.len(), "{what}");
    let scale = expected.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (a, b)) in found.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * scale,
            "{what}, component {i}: {a:.15e} against {b:.15e}"
        );
    }
}

/// Derivative at 0 from four values at distances of at most `2 h`, with an error of
/// order `h^4`.
fn derivative(h: f64, f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let [far_below, below, above, far_above] = [-2.0, -1.0, 1.0, 2.0].map(|k| f(k * h));
    (0..below.len())
        .map(|i| (8.0 * (above[i] - below[i]) - (far_above[i] - far_below[i])) / (12.0 * h))
        .collect()
}

/// Two harmonic wells at -4 and 4 without an end, the product lower by `bias`, for
/// `hbar = m = omega = 1`.
struct BiasedHarmonic {
    bias: f64,
}

impl GeneralizedNaModel for BiasedHarmonic {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        (0.5 * (x + 4.0).powi(2), x + 4.0, 1.0)
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        (0.5 * (x - 4.0).powi(2) - self.bias, x - 4.0, 1.0)
    }

    fn mass(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        -2.3
    }

    fn x_product_guess(&self) -> f64 {
        2.3
    }
}

/// The model in other units of time and energy. The unit of length is the same.
fn other_units(
    model: &ZarotiadisDoubleHarmonic,
    time: f64,
    energy: f64,
) -> ZarotiadisDoubleHarmonic {
    ZarotiadisDoubleHarmonic {
        hbar: model.hbar * energy * time,
        mass: model.mass * energy * time * time,
        omega: model.omega / time,
        x0: model.x0,
        beta: model.beta / energy,
    }
}

#[test]
fn mat_exp_2x2_derivatives_match_finite_difference() {
    let m = ZarotiadisDoubleHarmonic::paper_default();
    let alpha = 0.35;
    let delta = 0.75;
    let h = 1e-6;
    let h2 = 1e-4;
    for &x in &[-2.1, -0.3, 0.0, 0.45, 2.3] {
        let c = mat_exp_2x2_jet(&m, alpha, x, delta);
        let p = mat_exp_2x2_jet(&m, alpha, x + h, delta);
        let q = mat_exp_2x2_jet(&m, alpha, x - h, delta);
        let p2 = mat_exp_2x2_jet(&m, alpha, x + h2, delta);
        let q2 = mat_exp_2x2_jet(&m, alpha, x - h2, delta);
        let full_m = |j: &MatExp2x2Jet| -> [[f64; 2]; 2] {
            let s = (j.scale - c.scale).exp();
            [
                [s * j.m[0][0], s * j.m[0][1]],
                [s * j.m[1][0], s * j.m[1][1]],
            ]
        };
        let full_dm = |j: &MatExp2x2Jet| -> [[f64; 2]; 2] {
            let s = (j.scale - c.scale).exp();
            [
                [s * j.dm[0][0], s * j.dm[0][1]],
                [s * j.dm[1][0], s * j.dm[1][1]],
            ]
        };
        let fp = full_m(&p);
        let fq = full_m(&q);
        let fc = full_m(&c);
        let fp2 = full_m(&p2);
        let fq2 = full_m(&q2);
        let dmp = full_dm(&p);
        let dmq = full_dm(&q);
        for a in 0..2 {
            for b in 0..2 {
                let fd1 = (fp[a][b] - fq[a][b]) / (2.0 * h);
                let fd2_dm = (dmp[a][b] - dmq[a][b]) / (2.0 * h);
                let fd2_m = (fp2[a][b] - 2.0 * fc[a][b] + fq2[a][b]) / (h2 * h2);
                assert!(
                    (c.dm[a][b] - fd1).abs() < 1e-8 * (1.0 + fd1.abs()),
                    "dM mismatch at x={x} ({a},{b}): {} vs {fd1}",
                    c.dm[a][b]
                );
                assert!(
                    (c.d2m[a][b] - fd2_dm).abs() < 1e-8 * (1.0 + fd2_dm.abs()),
                    "d2M (from dM FD) mismatch at x={x} ({a},{b}): {} vs {fd2_dm}",
                    c.d2m[a][b]
                );
                assert!(
                    (c.d2m[a][b] - fd2_m).abs() < 1e-6 * (1.0 + fd2_m.abs()),
                    "d2M (from M FD) mismatch at x={x} ({a},{b}): {} vs {fd2_m}",
                    c.d2m[a][b]
                );
            }
        }
    }
}

#[test]
fn regularized_four_panel_harmonic_partition_function_is_exact() {
    let m = ZarotiadisDoubleHarmonic::paper_default();
    let gll = build_gll_element(6).unwrap();
    let elems = 1usize;
    let p = gll.p;
    let n_tot = 4 * elems * p;
    let q = vec![-3.99999; n_tot];
    let br = BranchSpec {
        kind: BranchKind::Nn,
        phi1: 0,
        kap1: 0,
        phi2: 0,
        kap2: 0,
        mult: 1.0,
    };
    let mut cnt = EvalCounts {
        pot_evals: 0,
        hess_evals: 0,
    };
    let ev = eval_ring(&m, [1.5; 4], &q, 0.0, elems, &gll, br, &mut cnt);
    let l = cholesky_decomp(&ev.hess).unwrap();
    let mut log_pref = 0.0;
    for s in 0..4 {
        let mut h_bb = vec![vec![0.0; p - 1]; p - 1];
        for i in 0..(p - 1) {
            for j in 0..(p - 1) {
                h_bb[i][j] = ev.hess[s * p + 1 + i][s * p + 1 + j];
            }
        }
        log_pref += element_reg_log_measure(1.5, m.mass, m.hbar, &h_bb, &gll).unwrap();
    }
    let z_num =
        (log_pref + 0.5 * (n_tot as f64) * (2.0 * PI).ln() - 0.5 * cholesky_logdet(&l)).exp();
    let z_exact = 1.0 / (2.0 * (0.5 * m.beta).sinh());
    assert!(
        (z_num / z_exact - 1.0).abs() < 1e-9,
        "Z_HO={z_num:.12} vs exact={z_exact:.12}"
    );
}

#[test]
fn lobatto_generalized_na_matches_zarotiadis_table1_across_regimes() {
    let m = ZarotiadisDoubleHarmonic::paper_default();
    let opts = GeneralizedLobattoOptions::default(); // 2 elems/panel, degree 5 (40 nodes)
    for &(delta, pub_k, max_rel) in &[
        (1e-4, 1.77e-22, 0.05),
        (0.25, 1.16e-15, 0.06),
        (3.0, 1.01e-11, 0.06),
    ] {
        let res = lobatto_generalized_na_rate(&m, m.beta, delta, &opts).unwrap();
        let ratio = res.rate_zr / pub_k;
        assert!(
            (ratio - 1.0).abs() < max_rel,
            "Delta={delta}: k={:.4e} vs pub {pub_k:.2e} (ratio={ratio:.4}, xa*={:.3})",
            res.rate_zr,
            res.x_alpha_star
        );
    }
    // Verify exact GR limit at large x_alpha.
    let gr_opts = GeneralizedLobattoOptions {
        elems_per_panel: 2,
        degree: 5,
        xa_grid: vec![10.0],
        refine_xa: false,
        ..Default::default()
    };
    let gr_res = lobatto_generalized_na_rate(&m, m.beta, 1e-4, &gr_opts).unwrap();
    let gr_exact = golden_rule_analytic_rate_zr(&m, 1e-4);
    assert!(
        (gr_res.rate_zr / gr_exact - 1.0).abs() < 1e-3,
        "GR limit: {:.6e} vs {:.6e}",
        gr_res.rate_zr,
        gr_exact
    );
}

#[test]
fn eval_ring_gradient_and_hessian_match_fd_for_all_branches_and_nonunit_hbar() {
    let mut m = ZarotiadisDoubleHarmonic::paper_default();
    m.hbar = 2.5;
    let gll = build_gll_element(3).unwrap();
    let elems = 1usize;
    let n_tot = 4 * elems * gll.p;
    let taus = [1.4, 1.6, 1.5, 1.5];
    let delta = 0.65;
    let q: Vec<f64> = (0..n_tot)
        .map(|i| {
            let th = 2.0 * PI * (i as f64) / (n_tot as f64);
            -2.0 * th.sin() + 0.07 * (2.0 * th).cos()
        })
        .collect();
    let eps = 1e-6;
    for kind in [
        BranchKind::Nn,
        BranchKind::Ne,
        BranchKind::En,
        BranchKind::Ee,
    ] {
        for &(kap1, kap2) in &[(0, 1), (0, 0), (1, 1), (1, 0)] {
            let br = BranchSpec {
                kind,
                phi1: 0,
                kap1,
                phi2: 1,
                kap2,
                mult: 1.0,
            };
            let mut cnt = EvalCounts {
                pot_evals: 0,
                hess_evals: 0,
            };
            let c = eval_ring(&m, taus, &q, delta, elems, &gll, br, &mut cnt);
            assert!(c.valid, "branch {kind:?} ({kap1},{kap2}) should be valid");
            for i in 0..n_tot {
                let mut qp = q.clone();
                let mut qm = q.clone();
                qp[i] += eps;
                qm[i] -= eps;
                let ep = eval_ring(&m, taus, &qp, delta, elems, &gll, br, &mut cnt);
                let em = eval_ring(&m, taus, &qm, delta, elems, &gll, br, &mut cnt);
                let fd_g = (ep.s_eff - em.s_eff) / (2.0 * eps);
                assert!(
                    (c.grad[i] - fd_g).abs() < 1e-6 * (1.0 + fd_g.abs()),
                    "branch {kind:?} ({kap1},{kap2}) grad[{i}]: analytic={} vs fd={fd_g}",
                    c.grad[i]
                );
                for j in 0..n_tot {
                    let fd_h = (ep.grad[j] - em.grad[j]) / (2.0 * eps);
                    assert!(
                        (c.hess[i][j] - fd_h).abs() < 1e-5 * (1.0 + fd_h.abs()),
                        "branch {kind:?} ({kap1},{kap2}) hess[{i}][{j}]: analytic={} vs fd={fd_h}",
                        c.hess[i][j]
                    );
                }
            }
        }
    }
}

#[test]
fn symmetric_branch_orbits_match_full_36_branch_enumeration() {
    let m = ZarotiadisDoubleHarmonic::paper_default();
    let base = GeneralizedLobattoOptions {
        elems_per_panel: 2,
        degree: 4,
        xa_grid: vec![0.35],
        refine_xa: false,
        use_symmetry: true,
        ..Default::default()
    };
    let full = GeneralizedLobattoOptions {
        use_symmetry: false,
        ..base.clone()
    };
    let r_sym = lobatto_generalized_na_rate(&m, m.beta, 3.0, &base).unwrap();
    let r_full = lobatto_generalized_na_rate(&m, m.beta, 3.0, &full).unwrap();
    for (name, a, b) in [
        ("rate_zr", r_sym.rate_zr, r_full.rate_zr),
        ("c0_total", r_sym.c0_total, r_full.c0_total),
        ("rate_nn", r_sym.rate_nn, r_full.rate_nn),
        ("rate_ne_en", r_sym.rate_ne_en, r_full.rate_ne_en),
        ("rate_ee", r_sym.rate_ee, r_full.rate_ee),
    ] {
        let rel = (a - b).abs() / b.abs().max(1e-300);
        assert!(
            rel < 1e-6,
            "{name}: sym={a:.12e} vs full={b:.12e} (rel={rel:.3e})"
        );
    }
}
