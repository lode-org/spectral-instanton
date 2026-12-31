//! Reproducible benchmark and verification record for the three spectral-instanton
//! mathematical transfers:
//!   1. Feshbach–Schur certified high-Fourier elimination (Dusson–Sigal–Stamm 2023),
//!   2. Wiener-chaos Gaussian Schur elimination tree for NLO log jets (Itô / Kubo / Kschischang),
//!   3. Soft-mode Lyapunov–Schmidt reduction, exact 2D `erfcx` integral, and
//!      nonperturbative relaxed reduced-action crossover (Berglund–Gentz / Schomerus–Sieber).

use serde_json::{json, Value};
use spectral_instanton::certified_orbit::{certify_radii_polynomial, dwr_output_correction};
use spectral_instanton::channel_operator::{
    uniform_isotope_scale_collinear, verify_channel_operator_schur,
};
use spectral_instanton::dissipative_hill::{
    continuum_dissipative_fredholm_det, OhmicRationalApproximant,
};
use spectral_instanton::feshbach::{eliminate_hill_samples, signed_factor_coupling};
use spectral_instanton::goal_acquisition::{
    select_goal_directed_observation, signed_logdet_remainder_certificate,
    transverse_curvature_identifiability_witness,
};
use spectral_instanton::isotope_transport::{
    high_dim_fourier_transport_benchmark, three_coord_fourier_benchmark,
};
use spectral_instanton::kubo_mori::{compress_positive_spectrum, pauli_composition_benchmark};
use spectral_instanton::log_jet::{
    chaos_norm_sq, eliminate_chain_scalar_terminal, eliminate_chain_sequential,
    eliminate_chain_tree, naive_block_diagonal_nlo, nelson_intermediate_q_bound,
    on_shell_temporal_nlo, ChainNloProblem, LogJet, TelescopingLedger,
};
use spectral_instanton::ohtst_response::{optimize_ohtst_plane_2d, SkewedDoubleWell};
use spectral_instanton::soft_mode::{
    lyapunov_schmidt_quartic, lyapunov_schmidt_via_log_jet, CoupledSaddleSoftMode,
    EckartSoftModeModel,
};
use spectral_instanton::transmission_enclosure::{
    amplitude_tilt_sandwich, boonserm_visser_bound, forbidden_core_enclosure,
};
use spectral_instanton::variational_schur::{
    build_variational_schur_basis, hutchpp_positive_trace_split, open_channel_unitarity_bound,
};
use spectral_instanton::{dense_solve, eigvalsh_values, InvertedBarrier, SiError};
use std::f64::consts::PI;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn symmetrize_tensor(t: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut perms = vec![vec![]];
    for a in 0..k {
        let mut next = Vec::new();
        for p in &perms {
            for pos in 0..=p.len() {
                let mut q = p.clone();
                q.insert(pos, a);
                next.push(q);
            }
        }
        perms = next;
    }
    let total = n.pow(k as u32);
    let mut out = vec![0.0; total];
    let mut idx = vec![0usize; k];
    for (o, x) in out.iter_mut().enumerate() {
        let mut rem = o;
        for a in (0..k).rev() {
            idx[a] = rem % n;
            rem /= n;
        }
        *x = perms
            .iter()
            .map(|p| t[p.iter().fold(0, |acc, &a| acc * n + idx[a])])
            .sum::<f64>()
            / (perms.len() as f64);
    }
    out
}

fn random_jet(rng: &mut Lcg, n: usize) -> LogJet {
    let mut jet = LogJet::zeros(n);
    for k in 0..=4 {
        let raw: Vec<f64> = (0..n.pow(k as u32)).map(|_| 0.4 * rng.next()).collect();
        let sym = symmetrize_tensor(&raw, n, k);
        if k <= 3 {
            jet.p[k] = sym.clone();
        }
        jet.q[k] = sym;
    }
    jet
}

fn random_precision(rng: &mut Lcg, n: usize) -> Vec<f64> {
    let b: Vec<f64> = (0..n * n).map(|_| rng.next()).collect();
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = (0..n).map(|k| b[i * n + k] * b[j * n + k]).sum::<f64>() * 0.5;
        }
        h[i * n + i] += 1.5;
    }
    h
}

fn random_pd(rng: &mut Lcg, d: usize, shift: f64) -> Vec<f64> {
    let b: Vec<f64> = (0..d * d).map(|_| rng.next()).collect();
    let mut h = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            h[i * d + j] = 0.4 * (0..d).map(|k| b[i * d + k] * b[j * d + k]).sum::<f64>();
        }
        h[i * d + i] += shift;
    }
    h
}

fn build_ring_problem(seed: u64, m: usize, d: usize) -> ChainNloProblem {
    let mut rng = Lcg(seed);
    let mut site_hess = Vec::with_capacity(m);
    let mut site_jets = Vec::with_capacity(m);
    for _ in 0..m {
        site_hess.push(random_pd(&mut rng, d, 2.2));
        site_jets.push(random_jet(&mut rng, d));
    }
    let mut edge_hess = Vec::with_capacity(m);
    for _ in 0..m {
        // Off-diagonal kinetic-spring-like coupling + anisotropic cross term.
        let mut e = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                e[i * d + j] = if i == j { -0.55 } else { 0.12 * rng.next() };
            }
        }
        edge_hess.push(e);
    }
    ChainNloProblem {
        d,
        site_hess,
        edge_hess,
        site_jets,
        edge_jets: None,
        periodic: true,
    }
}

fn run_feshbach_record() -> Value {
    let nq = 64usize;
    let d = 2usize;
    let beta = 9.0_f64;
    let mut w_samples = vec![0.0; nq * d * d];
    for t in 0..nq {
        let theta = 2.0 * PI * (t as f64) / (nq as f64);
        let sech2 = 1.0
            / rgsafemath_core::cosh_certified(1.8 * rgsafemath_core::sin_certified(theta)).powi(2);
        let w00 = 0.35 - 1.6 * sech2 + 0.12 * rgsafemath_core::cos_certified(2.0 * theta);
        let w11 = 2.4
            + 0.45 * rgsafemath_core::cos_certified(2.0 * theta)
            + 0.15 * rgsafemath_core::cos_certified(4.0 * theta);
        let w01 = 0.35 * rgsafemath_core::cos_certified(theta)
            + 0.18 * rgsafemath_core::cos_certified(3.0 * theta);
        let base = t * d * d;
        w_samples[base] = w00;
        w_samples[base + 1] = w01;
        w_samples[base + 2] = w01;
        w_samples[base + 3] = w11;
    }
    let j_low = 4;
    let j_high = 12;
    // Reference at high order p = 24 where eta^25 < 1e-30 (exact to machine precision).
    let ref_hf = eliminate_hill_samples(&w_samples, nq, d, beta, j_low, j_high, 24, None)
        .expect("reference Feshbach");
    let r = ref_hf.n_low;

    let mut rows = Vec::new();
    for p in [1usize, 2, 4, 8] {
        let hf = eliminate_hill_samples(&w_samples, nq, d, beta, j_low, j_high, p, None)
            .expect("Feshbach run");
        // Spectral norm of S_ref - S_p via Frobenius upper-check or max abs? Use exact Frobenius/max diff:
        let diff_fro = hf
            .feshbach
            .schur
            .iter()
            .zip(&ref_hf.feshbach.schur)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let log_det_high_err = (hf.feshbach.log_det_high - ref_hf.feshbach.log_det_high).abs();
        let log_det_schur_err =
            (hf.feshbach.log_abs_det_schur - ref_hf.feshbach.log_abs_det_schur).abs();
        rows.push(json!({
            "terms": p,
            "eta": hf.feshbach.eta,
            "k_diag_min": hf.k_diag_min,
            "coupling_norm": hf.coupling_norm,
            "resolvent_error_bound": hf.feshbach.resolvent_error,
            "schur_error_bound": hf.feshbach.schur_error,
            "schur_frobenius_error": diff_fro,
            "gap": hf.feshbach.gap,
            "certified_negative": hf.feshbach.negative,
            "inverse_error_bound": hf.feshbach.inverse_error,
            "log_det_schur_error_actual": log_det_schur_err,
            "log_det_schur_error_bound": hf.feshbach.log_det_schur_error,
            "log_det_high_error_actual": log_det_high_err,
            "log_det_high_error_bound": hf.feshbach.log_det_high_error,
            "schur_coupling_log_det_shift": hf.schur_coupling_log_det_shift,
        }));
    }
    json!({
        "d": d,
        "nq": nq,
        "beta": beta,
        "j_low": j_low,
        "j_high": j_high,
        "n_low": r,
        "n_high": ref_hf.n_high,
        "eta": ref_hf.feshbach.eta,
        "schur_coupling_log_det_shift": ref_hf.schur_coupling_log_det_shift,
        "rows": rows,
    })
}

fn run_wiener_chaos_record() -> Value {
    let mut rows = Vec::new();
    for (seed, m, d) in [
        (41u64, 4usize, 2usize),
        (42, 8, 2),
        (43, 16, 2),
        (44, 32, 2),
    ] {
        let prob = build_ring_problem(seed, m, d);
        let seq = eliminate_chain_sequential(&prob).expect("sequential elimination");
        let tree = eliminate_chain_tree(&prob).expect("tree elimination");
        let naive = naive_block_diagonal_nlo(&prob).expect("naive block diagonal");
        let dense_diff = if m * d <= 8 {
            let (h, jet) = prob.to_dense().expect("dense assembly");
            let d_nlo = jet.nlo(&h).expect("dense nlo");
            Some((tree.nlo - d_nlo).abs())
        } else {
            None
        };
        let tree_vs_seq = (tree.nlo - seq.nlo).abs();
        let det_diff = (tree.log_abs_det - seq.log_abs_det).abs();
        let partial_avg_rel_err = (naive - tree.nlo).abs() / tree.nlo.abs().max(1e-30);
        rows.push(json!({
            "sites": m,
            "site_dim": d,
            "total_vars": m * d,
            "dense_quartic_entries": (m * d).pow(4),
            "tree_local_vars": 3 * d,
            "tree_nlo": tree.nlo,
            "seq_nlo": seq.nlo,
            "tree_vs_seq_abs_diff": tree_vs_seq,
            "tree_vs_dense_abs_diff": dense_diff,
            "log_abs_det": tree.log_abs_det,
            "log_abs_det_diff": det_diff,
            "naive_partial_avg_nlo": naive,
            "partial_avg_rel_error": partial_avg_rel_err,
        }));
    }
    json!({
        "rows": rows,
    })
}

fn run_soft_mode_record() -> Value {
    let gamma = 12.0_f64;
    let beta_c = gamma;
    let ratios = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4];

    let mut barrier_records = Vec::new();
    for (name, asym) in [
        ("symmetric_eckart", 0.0_f64),
        ("asymmetric_eckart_0p5", 0.5_f64),
    ] {
        let mut rows = Vec::new();
        let mut max_rel_bare = 0.0_f64;
        let mut max_rel_ls = 0.0_f64;
        let mut max_rel_relaxed_lo = 0.0_f64;
        let mut max_rel_relaxed_nlo = 0.0_f64;
        for &ratio in &ratios {
            let beta = ratio * beta_c;
            let model = EckartSoftModeModel::new(asym, gamma, beta, 4).expect("Eckart model");
            let rates = model.crossover_rates(64).expect("crossover rates");
            let exact = model.exact_quantum_kappa().expect("exact quantum kappa");
            let rel_bare = (rates.kappa_erfcx_bare - exact).abs() / exact;
            let rel_ls = (rates.kappa_erfcx_ls - exact).abs() / exact;
            let rel_lo = (rates.kappa_relaxed_lo - exact).abs() / exact;
            let rel_nlo = (rates.kappa_relaxed_hard_nlo - exact).abs() / exact;
            max_rel_bare = max_rel_bare.max(rel_bare);
            max_rel_ls = max_rel_ls.max(rel_ls);
            max_rel_relaxed_lo = max_rel_relaxed_lo.max(rel_lo);
            max_rel_relaxed_nlo = max_rel_relaxed_nlo.max(rel_nlo);
            rows.push(json!({
                "beta_over_beta_c": ratio,
                "beta": beta,
                "z_ls": rates.z_ls,
                "bare_quartic": rates.reduction.bare_quartic,
                "cubic_shift": rates.reduction.cubic_shift,
                "effective_quartic": rates.reduction.effective_quartic,
                "kappa_exact": exact,
                "kappa_erfcx_bare": rates.kappa_erfcx_bare,
                "kappa_erfcx_ls": rates.kappa_erfcx_ls,
                "kappa_relaxed_lo": rates.kappa_relaxed_lo,
                "kappa_relaxed_hard_nlo": rates.kappa_relaxed_hard_nlo,
                "rel_err_bare_pct": 100.0 * rel_bare,
                "rel_err_ls_pct": 100.0 * rel_ls,
                "rel_err_relaxed_lo_pct": 100.0 * rel_lo,
                "rel_err_relaxed_nlo_pct": 100.0 * rel_nlo,
                "max_relax_residual": rates.max_relax_residual,
            }));
        }
        barrier_records.push(json!({
            "name": name,
            "asymptote": asym,
            "opacity": gamma,
            "max_rel_err_bare_pct": 100.0 * max_rel_bare,
            "max_rel_err_ls_pct": 100.0 * max_rel_ls,
            "max_rel_err_relaxed_lo_pct": 100.0 * max_rel_relaxed_lo,
            "max_rel_err_relaxed_nlo_pct": 100.0 * max_rel_relaxed_nlo,
            "rows": rows,
        }));
    }

    // Coupled multidimensional saddle at T_c (verifying perpendicular shift + LogJet identity).
    let eck = EckartSoftModeModel::new(0.25, gamma, beta_c, 3).expect("eckart");
    let uncoupled = CoupledSaddleSoftMode {
        eckart: eck.clone(),
        omega_perp: vec![1.8, 3.2],
        c3_perp: vec![0.0, 0.0],
        c4_perp: vec![0.0, 0.0],
    }
    .lyapunov_schmidt()
    .expect("uncoupled LS");
    let coupled = CoupledSaddleSoftMode {
        eckart: eck,
        omega_perp: vec![1.8, 3.2],
        c3_perp: vec![0.12, -0.08],
        c4_perp: vec![0.05, 0.02],
    }
    .lyapunov_schmidt()
    .expect("coupled LS");

    // Verify LS == LogJet elimination identity explicitly on a 4D coupled model.
    let n = 4usize;
    let hess = vec![
        0.15, 0.0, 0.0, 0.0, //
        0.0, -1.2, 0.25, -0.1, //
        0.0, 0.25, 2.8, 0.3, //
        0.0, -0.1, 0.3, 4.1, //
    ];
    let u = vec![1.0, 0.0, 0.0, 0.0];
    let hard_cols = vec![
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];
    let c_uu = vec![0.0, 0.7, -0.45, 1.1];
    let q_uuuu = 3.6;
    let ls_check = lyapunov_schmidt_quartic(&hess, n, &u, &hard_cols, &c_uu, q_uuuu).unwrap();
    let mut cubic = vec![0.0; n * n * n];
    for h in 1..n {
        cubic[h] = c_uu[h];
        cubic[h * n] = c_uu[h];
        cubic[h * n * n] = c_uu[h];
    }
    let mut quartic = vec![0.0; n * n * n * n];
    quartic[0] = q_uuuu;
    let jet_q_eff = lyapunov_schmidt_via_log_jet(&hess, n, &cubic, &quartic).unwrap();

    json!({
        "barriers": barrier_records,
        "coupled_saddle": {
            "q_eff_uncoupled": uncoupled.effective_quartic,
            "q_eff_coupled": coupled.effective_quartic,
            "perpendicular_shift": coupled.effective_quartic - uncoupled.effective_quartic,
            "bare_quartic": coupled.bare_quartic,
            "total_cubic_shift": coupled.cubic_shift,
        },
        "ls_log_jet_identity_abs_diff": (ls_check.effective_quartic - jet_q_eff).abs(),
    })
}

fn run_telescoping_compression_record() -> Value {
    let mut rng = Lcg(77);
    let n = 4usize;
    let h0 = random_precision(&mut rng, n);
    let exact0 = random_jet(&mut rng, n);
    let gamma_exact = exact0.nlo(&h0).expect("exact nlo");

    let mut ledger = TelescopingLedger::new();
    let mut comp0 = exact0.clone();
    for x in comp0.p[3].iter_mut().chain(comp0.q[4].iter_mut()) {
        if x.abs() < 0.08 {
            *x = 0.0;
        }
    }
    let cb1 = ledger
        .record("stage1_4var", &exact0, &comp0, &h0)
        .expect("stage1");
    let e1_exact = exact0.eliminate(&h0, &[0, 1, 2]).expect("e1 exact");
    let e1_comp = comp0.eliminate(&h0, &[0, 1, 2]).expect("e1 comp");

    let q_diff: Vec<Vec<f64>> = e1_exact
        .jet
        .q
        .iter()
        .zip(&e1_comp.jet.q)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect())
        .collect();
    let actual_q_l2 = chaos_norm_sq(&q_diff, 3, &e1_exact.schur)
        .expect("q diff norm")
        .sqrt();
    let nelson_bound = nelson_intermediate_q_bound(&cb1);

    let mut comp1 = e1_comp.jet.clone();
    for x in comp1.p[3].iter_mut().chain(comp1.q[4].iter_mut()) {
        if x.abs() < 0.06 {
            *x = 0.0;
        }
    }
    let cb2 = ledger
        .record("stage2_3var", &e1_comp.jet, &comp1, &e1_comp.schur)
        .expect("stage2");
    let gamma_comp = comp1.nlo(&e1_comp.schur).expect("comp nlo");

    json!({
        "gamma_exact": gamma_exact,
        "gamma_compressed": gamma_comp,
        "actual_gamma_error": (gamma_exact - gamma_comp).abs(),
        "telescoping_bound": ledger.total_bound(),
        "stage1_bound": cb1.bound,
        "stage2_bound": cb2.bound,
        "stage1_actual_q_l2": actual_q_l2,
        "stage1_nelson_q_bound": nelson_bound,
    })
}

fn run_signed_factor_and_dwr_record() -> Value {
    // 1. Eigenvector-free signed-factor coupling on an indefinite near-degenerate Schur block.
    let r = 3usize;
    let s_tilde = vec![-0.8, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 + 1e-6];
    let delta_s = vec![
        0.004, -0.007, 0.003, -0.007, 0.005, 0.009, 0.003, 0.009, -0.006,
    ];
    let delta_evals = eigvalsh_values(&delta_s, r).expect("delta evals");
    let delta_norm = delta_evals.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    let cpl = signed_factor_coupling(&s_tilde, r, delta_norm).expect("signed factor");

    // 2. Radii-polynomial validated orbit + DWR output-specific correction on a 2D saddle.
    let action_2d = |x: [f64; 2]| -> (f64, [f64; 2], [f64; 4], f64, [f64; 2]) {
        let (x0, x1) = (x[0], x[1]);
        let s = -0.6 * x0 * x0 + 1.4 * x1 * x1 + 0.15 * x0.powi(3) + 0.25 * x0 * x1 * x1
            - 0.12 * x0
            + 0.18 * x1;
        let g = [
            -1.2 * x0 + 0.45 * x0 * x0 + 0.25 * x1 * x1 - 0.12,
            2.8 * x1 + 0.5 * x0 * x1 + 0.18,
        ];
        let h00 = -1.2 + 0.9 * x0;
        let h01 = 0.5 * x1;
        let h11 = 2.8 + 0.5 * x0;
        let h = [h00, h01, h01, h11];
        let det = h00 * h11 - h01 * h01;
        let a = -0.5 * rgsafemath_core::ln_certified(det.abs());
        let ddet_0 = 0.9 * h11 + 0.5 * h00;
        let ddet_1 = -h01;
        let grad_a = [-0.5 * ddet_0 / det, -0.5 * ddet_1 / det];
        (s, g, h, a, grad_a)
    };
    let mut x_star = [0.0, 0.0];
    for _ in 0..30 {
        let (_, g, h, _, _) = action_2d(x_star);
        let step = dense_solve(&h, 2, &g).expect("newton");
        x_star[0] -= step[0];
        x_star[1] -= step[1];
    }
    let (s_star, _, _, a_star, _) = action_2d(x_star);
    let x = [x_star[0] + 0.008, x_star[1] - 0.006];
    let true_dist = ((x[0] - x_star[0]).powi(2) + (x[1] - x_star[1]).powi(2)).sqrt();
    let (s0, res, h, a0, grad_a) = action_2d(x);
    let h_inv_r = dense_solve(&h, 2, &res).expect("h_inv_r");
    let y_bound = (h_inv_r[0] * h_inv_r[0] + h_inv_r[1] * h_inv_r[1]).sqrt();
    let hess_lip_m = 1.1;
    let evals = eigvalsh_values(&h, 2).expect("h evals");
    let inv_h_norm = 1.0 / evals.iter().fold(f64::INFINITY, |acc, v| acc.min(v.abs()));
    let cert = certify_radii_polynomial(y_bound, 0.0, inv_h_norm * hess_lip_m).expect("radii cert");
    let dwr = dwr_output_correction(s0, a0, &res, &h, &grad_a, hess_lip_m, 1.0, cert.rho_min)
        .expect("dwr");

    json!({
        "signed_factor": {
            "delta_norm": delta_norm,
            "f_norm_bound": cpl.f_norm_bound,
            "t_norm": cpl.t_norm,
            "factor_error_bound": cpl.factor_error_bound,
            "near_degeneracy_gap": 1e-6,
        },
        "radii_and_dwr": {
            "true_orbit_dist": true_dist,
            "rho_min": cert.rho_min,
            "rho_max": cert.rho_max,
            "contraction": cert.contraction,
            "raw_action_error": (s_star - s0).abs(),
            "dwr_action_error": (s_star - dwr.s_corr).abs(),
            "dwr_action_bound": dwr.s_error_bound,
            "raw_logamp_error": (a_star - a0).abs(),
            "dwr_logamp_error": (a_star - dwr.a_corr).abs(),
            "dwr_logamp_bound": dwr.a_error_bound,
        }
    })
}

fn run_temporal_inversion_record() -> Value {
    let mut rng = Lcg(131);
    let n = 4usize;
    let mut h = random_precision(&mut rng, n);
    h[(n - 1) * n + (n - 1)] = -2.4;
    let mut jet = random_jet(&mut rng, n);
    jet.p[0].fill(0.0);
    jet.p[2].fill(0.0);
    jet.q[1].fill(0.0);
    jet.q[3].fill(0.0);
    let joint_gamma = jet.nlo(&h).expect("joint nlo");
    let two_solve = on_shell_temporal_nlo(&jet, &h).expect("two-solve temporal");
    json!({
        "spatial_dim": n - 1,
        "f2": two_solve.f2,
        "f3": two_solve.f3,
        "f4": two_solve.f4,
        "gamma_canonical": two_solve.gamma_canonical,
        "gamma_time": two_solve.gamma_time,
        "gamma_two_solve": two_solve.gamma_total,
        "gamma_joint": joint_gamma,
        "abs_diff": (two_solve.gamma_total - joint_gamma).abs(),
    })
}

fn run_moment_tomography_record() -> Value {
    // Asymmetric barrier x_±(t) = ±t + c t², c = 0.3, V‡ = 2.0.
    // Computed via 64-node midpoint-sin quadrature (identical to family_inversion tests).
    let c = 0.3_f64;
    let barrier = 2.0_f64;
    let xp = |t: f64| (t + c * t * t, 1.0 + 2.0 * c * t, 2.0 * c);
    let xm = |t: f64| (-t + c * t * t, -1.0 + 2.0 * c * t, 2.0 * c);
    let n_ang = 256usize;
    let mut orbits = Vec::new();
    for k in 0..=24 {
        let big_t = rgsafemath_core::sin_certified(std::f64::consts::FRAC_PI_2 * k as f64 / 24.0);
        let (mut tau, mut j1, mut h) = (0.0, 0.0, 0.0);
        let dphi = std::f64::consts::FRAC_PI_2 / n_ang as f64;
        for m in 0..n_ang {
            let ang = (m as f64 + 0.5) * dphi;
            let tt = big_t * rgsafemath_core::sin_certified(ang);
            let (p, p1, p2) = xp(tt);
            let (mm, m1, m2) = xm(tt);
            tau += dphi * (p1 - m1);
            j1 += dphi * (p * p1 - mm * m1);
            let st = 2.0 / p1 - 2.0 * tt * p2 / (p1 * p1) - 2.0 / m1 + 2.0 * tt * m2 / (m1 * m1);
            h -= dphi * st;
        }
        let r2 = std::f64::consts::SQRT_2;
        orbits.push((-big_t * big_t, r2 * tau, r2 * h, r2 * j1));
    }
    let inv = InvertedBarrier::from_orbit_moments(&orbits, Some((barrier, 0.0)))
        .expect("moment inversion");
    let truth = |x: f64| {
        let t = if x >= 0.0 {
            (-1.0 + (1.0 + 4.0 * c * x).sqrt()) / (2.0 * c)
        } else {
            (1.0 - (1.0 + 4.0 * c * x).sqrt()) / (2.0 * c)
        };
        barrier - t * t
    };
    let probes = [-0.6, -0.3, -0.1, 0.05, 0.4, 0.9, 1.2];
    let max_potential_err = probes
        .iter()
        .map(|&x| (inv.potential(x) - truth(x)).abs())
        .fold(0.0_f64, f64::max);
    json!({
        "orbits": orbits.len(),
        "asymmetry": inv.asymmetry,
        "curvature_residual": inv.curvature_residual,
        "max_potential_error": max_potential_err,
    })
}

fn run_ohtst_response_record() -> Value {
    let pes = SkewedDoubleWell::default();
    let r2 = optimize_ohtst_plane_2d(&pes, 2.0, 0.15, 0.4, 8.0, 256).expect("ohtst beta=2");
    let h = 1e-4;
    let p2 =
        optimize_ohtst_plane_2d(&pes, 2.0 + h, r2.stats.s, r2.stats.phi, 8.0, 256).expect("p2");
    let m2 =
        optimize_ohtst_plane_2d(&pes, 2.0 - h, r2.stats.s, r2.stats.phi, 8.0, 256).expect("m2");
    let fd_curv_2 = (p2.stats.log_z - 2.0 * r2.stats.log_z + m2.stats.log_z) / (h * h);

    let r10 = optimize_ohtst_plane_2d(&pes, 10.0, 0.05, 0.5, 6.0, 256).expect("ohtst beta=10");
    let p10 =
        optimize_ohtst_plane_2d(&pes, 10.0 + h, r10.stats.s, r10.stats.phi, 6.0, 256).expect("p10");
    let m10 =
        optimize_ohtst_plane_2d(&pes, 10.0 - h, r10.stats.s, r10.stats.phi, 6.0, 256).expect("m10");
    let fd_curv_10 = (p10.stats.log_z - 2.0 * r10.stats.log_z + m10.stats.log_z) / (h * h);

    json!({
        "beta2": {
            "s_opt": r2.stats.s,
            "phi_opt": r2.stats.phi,
            "flux_ratio": r2.flux_ratio,
            "flux_reduction_pct": 100.0 * (1.0 - r2.flux_ratio),
            "frozen_curvature": r2.frozen_curvature,
            "relaxation_shift": r2.relaxation_shift,
            "relaxation_fraction_pct": 100.0 * r2.relaxation_shift / r2.frozen_curvature,
            "optimized_curvature": r2.optimized_curvature,
            "fd_reoptimized_curvature": fd_curv_2,
            "abs_diff": (r2.optimized_curvature - fd_curv_2).abs(),
        },
        "beta10": {
            "flux_ratio": r10.flux_ratio,
            "frozen_curvature": r10.frozen_curvature,
            "relaxation_shift": r10.relaxation_shift,
            "optimized_curvature": r10.optimized_curvature,
            "fd_reoptimized_curvature": fd_curv_10,
            "abs_diff": (r10.optimized_curvature - fd_curv_10).abs(),
        }
    })
}

fn run_kubo_mori_and_compression_record() -> Result<Value, SiError> {
    let pauli = pauli_composition_benchmark()?;
    let spec = |e: f64| {
        let a0 = 0.4 * rgsafemath_core::exp_certified(-0.5 * e);
        let b0 = -0.5 / (1.0 + e);
        let r = ((0.25 * rgsafemath_core::tanh_certified(e - 1.0) + 0.15 / (1.0 + e)).powi(2)
            + 0.35_f64.powi(2)
            + 0.75_f64.powi(2))
        .sqrt();
        2.0 * rgsafemath_core::exp_certified(
            -2.2 + 0.9 * rgsafemath_core::tanh_certified(e - 1.0) + a0 + b0,
        ) * rgsafemath_core::cosh_certified(r)
    };
    let betas = [0.5, 1.0, 2.0, 4.0, 8.0];
    let mut comp_rows = Vec::new();
    for n_panels in [16usize, 64, 256] {
        let panels = compress_positive_spectrum(spec, 0.0, 12.0, n_panels).expect("compress");
        let mut worst_rel_width = 0.0_f64;
        for &beta in &betas {
            let (mut lo_s, mut hi_s) = (0.0, 0.0);
            for p in &panels {
                let (l, u) = p.thermal_enclosure(beta);
                lo_s += l;
                hi_s += u;
            }
            worst_rel_width = worst_rel_width.max((hi_s - lo_s) / (0.5 * (lo_s + hi_s)));
        }
        comp_rows.push(json!({
            "panels": n_panels,
            "worst_rel_width": worst_rel_width,
            "worst_rel_width_pct": 100.0 * worst_rel_width,
        }));
    }
    Ok(json!({
        "pauli": {
            "naive_product_factor": pauli.naive_product_factor,
            "joint_factor": pauli.joint_factor,
            "naive_relative_error_pct": 100.0 * pauli.naive_relative_error,
            "exact_log_interaction": pauli.exact_log_interaction,
            "cov_integral_interaction": pauli.cov_integral_interaction,
            "interaction_abs_diff": pauli.interaction_abs_diff,
            "path_attribution": pauli.path_attribution,
        },
        "gauss_lobatto_compression": comp_rows,
    }))
}

fn run_variational_schur_and_dissipative_record() -> Value {
    // 1. Block-Krylov variational Schur complement across shifts + Hutch++ split + unitarity cutoff.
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
    let b_cols: Vec<Vec<f64>> = [12.0_f64, 30.0, 48.0]
        .into_iter()
        .map(|c| {
            (0..m)
                .map(|i| rgsafemath_core::exp_certified(-0.08 * (i as f64 - c).powi(2)))
                .collect()
        })
        .collect();
    let basis = build_variational_schur_basis(m, h_apply, &b_cols, 6).expect("schur basis");
    let br_08 = basis.evaluate_shift(0.8, 1.0).expect("shift 0.8");
    let br_095 = basis.evaluate_shift(0.95, 1.0).expect("shift 0.95");

    let x_mat: Vec<f64> = (0..20)
        .map(|i| rgsafemath_core::sin_certified((i as f64) * 0.7 - 1.2))
        .collect();
    let x_tot: f64 = x_mat.iter().map(|v| v * v).sum();
    let mut y0 = vec![1.0, -1.0, 0.5, 0.25, -0.5];
    let n0 = y0.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut y0 {
        *v /= n0;
    }
    let (h_det, h_rem) = hutchpp_positive_trace_split(&x_mat, 4, 5, &[y0]).expect("hutchpp");
    let unitarity_tail = open_channel_unitarity_bound(4.0, &[3.5, 4.2, 5.0]).expect("unitarity");

    // 2. Positive rational Ohmic bath approximant + continuum dissipative Hill determinant.
    let ohmic_8 = OhmicRationalApproximant::build(1.0, 1e6, 1e-8).expect("ohmic 1e-8");
    let ohmic_12 = OhmicRationalApproximant::build(1.0, 1e6, 1e-12).expect("ohmic 1e-12");
    let mut ohmic_max_rel_12 = 0.0_f64;
    for k in 0..=200 {
        let s = rgsafemath_core::pow_certified(1e6_f64, k as f64 / 200.0);
        let rel = (ohmic_12.eval(s) - s.sqrt()).abs() / s.sqrt();
        ohmic_max_rel_12 = ohmic_max_rel_12.max(rel);
    }
    let u_cos = [-3.0_f64, 0.9, 0.2, 0.04];
    let u_sup = u_cos[0].abs() + 2.0 * u_cos[1..].iter().map(|x| x.abs()).sum::<f64>();
    let det48 =
        continuum_dissipative_fredholm_det(&u_cos, 6.0, 0.3, 8.0, 48, 2048, u_sup).expect("det48");
    let det96 =
        continuum_dissipative_fredholm_det(&u_cos, 6.0, 0.3, 8.0, 96, 4096, u_sup).expect("det96");

    // 3. Monotone forbidden-core enclosure + Boonserm-Visser + amplitude tilt + two-pass scalar terminal.
    let x_turn = rgsafemath_core::ln_certified(5.0_f64).sqrt();
    let enc2048 = forbidden_core_enclosure(
        |x| rgsafemath_core::exp_certified(-x * x),
        2.0,
        -x_turn,
        x_turn,
        0.2,
        0.2,
        2048,
    )
    .expect("forbidden enc");
    let (bv_lo, bv_hi) = boonserm_visser_bound(0.4, 0.05).expect("bv");
    let depths: Vec<f64> = (-20..=20).map(|i| 0.025 * i as f64).collect();
    let raw_w: Vec<f64> = depths
        .iter()
        .map(|&d| rgsafemath_core::exp_certified(-4.0 * d * d))
        .collect();
    let sum_w: f64 = raw_w.iter().sum();
    let w: Vec<f64> = raw_w.iter().map(|x| x / sum_w).collect();
    let (amp_lo, amp_hi) =
        amplitude_tilt_sandwich(&depths, &w, 0.0, 0.2, -0.36, -0.24).expect("amp");

    let ring32 = build_ring_problem(44, 32, 2);
    let tree32 = eliminate_chain_tree(&ring32).expect("tree32");
    let st32 = eliminate_chain_scalar_terminal(&ring32).expect("scalar_terminal32");

    json!({
        "variational_schur": {
            "subspace_rank": basis.rank,
            "rel_width_e0p8": br_08.rel_trace_width,
            "rel_width_e0p95": br_095.rel_trace_width,
            "hutchpp_split_residual": (h_det + h_rem - x_tot).abs(),
            "open_channel_unitarity_bound": unitarity_tail,
        },
        "dissipative_hill": {
            "ohmic_poles_1e8": ohmic_8.num_poles(),
            "ohmic_poles_1e12": ohmic_12.num_poles(),
            "ohmic_bound_1e12": ohmic_12.relative_error_bound,
            "ohmic_max_rel_1e12": ohmic_max_rel_12,
            "det_m48": det48.total_log_abs_det,
            "det_m96": det96.total_log_abs_det,
            "det_m48_vs_m96_diff": (det96.total_log_abs_det - det48.total_log_abs_det).abs(),
            "det_m96_tail_radius": det96.high_tail_radius,
        },
        "transmission_and_scalar_terminal": {
            "forbidden_t_lo": enc2048.t_lo,
            "forbidden_t_hi": enc2048.t_hi,
            "forbidden_rel_width": enc2048.rel_width,
            "boonserm_visser_lo": bv_lo,
            "boonserm_visser_hi": bv_hi,
            "amplitude_tilt_lo": amp_lo,
            "amplitude_tilt_hi": amp_hi,
            "scalar_terminal_32site_abs_diff": (st32.nlo - tree32.nlo).abs(),
        }
    })
}

fn run_isotope_channel_goal_record() -> Value {
    // 1. Positive spectral isotope transport (3-coord quadrature + 16D harmonic-whitened ray).
    let iso3 = three_coord_fourier_benchmark().expect("3-coord isotope");
    let iso16 = high_dim_fourier_transport_benchmark(8, 4000, 17).expect("16D isotope");

    // 2. Positive coherent channel operator + PSD compression + uniform isotope scaling.
    let chan = verify_channel_operator_schur(15, 5, 1.85, 2).expect("channel operator");
    let s_h = 23.04663255516;
    let k0_h = 0.00794508;
    let g1_h = rgsafemath_core::ln_certified(0.01219945_f64 / k0_h);
    let (_, k0_d, _, k1c_d) =
        uniform_isotope_scale_collinear(1.998467, s_h, k0_h, g1_h).expect("D scale");
    let (_, k0_t, _, k1c_t) =
        uniform_isotope_scale_collinear(2.993718, s_h, k0_h, g1_h).expect("T scale");

    // 3. Observable-directed GP acquisition, signed logdet remainder, & transverse identifiability.
    let h_signed = vec![
        -1.4, 0.2, -0.1, 0.05, //
        0.2, 2.3, 0.3, -0.2, //
        -0.1, 0.3, 3.1, 0.15, //
        0.05, -0.2, 0.15, 4.0, //
    ];
    let delta = vec![
        0.12, -0.05, 0.03, -0.02, //
        -0.05, 0.18, -0.04, 0.06, //
        0.03, -0.04, -0.15, 0.05, //
        -0.02, 0.06, 0.05, 0.20, //
    ];
    let rem = signed_logdet_remainder_certificate(&h_signed, &delta, 4).expect("signed rem");
    let goal_a = vec![0.2, 0.1, 0.0, 1.0, 0.1, 0.0];
    let obs = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ];
    let cands = vec![
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        vec![0.0, 0.0, 0.0, 1.0, 0.1, 0.0],
    ];
    let acq = select_goal_directed_observation(&goal_a, &obs, &cands, 1e-12, 1e-12).expect("acq");
    let f_rows = vec![vec![0.0, 0.8, -0.4, 0.2], vec![0.0, 0.1, 0.6, 0.7]];
    let wit = transverse_curvature_identifiability_witness(&h_signed, 4, &f_rows).expect("wit");

    json!({
        "isotope_transport": {
            "z_ratio_3d": iso3.z_ratio,
            "cv2_direct_3d": iso3.cv2_direct,
            "cv2_ray_3d": iso3.cv2_equal_action_ray,
            "cv2_rb_3d": iso3.cv2_rao_blackwell,
            "ray_gain_3d": iso3.ray_variance_reduction,
            "rb_gain_3d": iso3.rb_variance_reduction,
            "dim_hd": iso16.dim,
            "cv2_direct_hd": iso16.cv2_direct,
            "cv2_ray_hd": iso16.cv2_unwhitened_ray,
            "cv2_whitened_hd": iso16.cv2_whitened_ray,
            "whitened_vs_direct_gain_hd": iso16.cv2_direct / iso16.cv2_whitened_ray,
        },
        "channel_operator": {
            "full_dim": chan.full_dim,
            "center_dim": chan.center_dim,
            "p_schur": chan.p_schur_center,
            "schur_vs_full_rel_diff": chan.schur_vs_full_rel_diff,
            "retained_rank": chan.retained_rank,
            "actual_tail_error": chan.actual_tail_error,
            "certified_tail_bound": chan.certified_tail_bound,
            "max_singular_value": chan.max_singular_value,
            "uniform_scale_d_k0": k0_d,
            "uniform_scale_d_k1c": k1c_d,
            "uniform_scale_t_k0": k0_t,
            "uniform_scale_t_k1c": k1c_t,
        },
        "goal_acquisition": {
            "signed_rem_r": rem.spectral_radius_r,
            "signed_rem_actual": rem.actual_remainder,
            "signed_rem_bound": rem.certified_remainder_bound,
            "initial_goal_var": acq.initial_goal_var,
            "goal_var_after_best": acq.best_goal_var_after,
            "goal_var_after_marginal": acq.marginal_goal_var_after,
            "identifiability_delta_l": wit.lemma_delta_l,
            "identifiability_abs_diff": wit.abs_diff,
            "identifiability_neg_modes": wit.negative_modes_after,
        }
    })
}

fn main() -> Result<(), SiError> {
    let record = json!({
        "schema": "spectral-instanton.disciplinary-transfers.v4",
        "feshbach_schur": run_feshbach_record(),
        "wiener_chaos_elimination": run_wiener_chaos_record(),
        "soft_mode_crossover": run_soft_mode_record(),
        "telescoping_compression": run_telescoping_compression_record(),
        "signed_factor_and_dwr": run_signed_factor_and_dwr_record(),
        "temporal_inversion_nlo": run_temporal_inversion_record(),
        "moment_abel_tomography": run_moment_tomography_record(),
        "ohtst_response": run_ohtst_response_record(),
        "kubo_mori_composition": run_kubo_mori_and_compression_record()?,
        "hpc_dissipative_enclosures": run_variational_schur_and_dissipative_record(),
        "isotope_channel_goal": run_isotope_channel_goal_record(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&record).expect("serialize json")
    );
    Ok(())
}
