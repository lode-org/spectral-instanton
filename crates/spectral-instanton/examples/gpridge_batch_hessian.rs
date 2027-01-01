//! Benchmark and verify TheochemUI/gpridge C ABI integration:
//! - `GprModelConfig::use_hssvd_backend` (trailing ABI 1.18+ field)
//! - `GpCurvaturePes::hessian_batch` (`gpr_model_mean_hessian_batch_checked`, 11 args)
//! - `GpCurvaturePes::hessian_trace_variance` (`gpr_model_hessian_trace_variance_checked`, 11 args)
//!
//! Uses a synthetic 2-atom anharmonic dimer potential with exact analytical
//! energy, gradient, and Hessian.
//!
//! Run with a gpridge shared library (ABI >= 1.26):
//!
//!     GPR_CAPI=/path/to/libgpridge.so \
//!       cargo run --release --features gpridge --example gpridge_batch_hessian

use std::path::PathBuf;

use spectral_instanton::{GpCurvaturePes, HillPolicy, Pes, PesDeriv, RefitPolicy};

const R0: f64 = 1.40;
const K2: f64 = 0.80;
const K3: f64 = -0.35;
const K4: f64 = 0.25;

fn dimer_geom(r: f64) -> [f64; 6] {
    [0.0, 0.0, 0.0, r, 0.0, 0.0]
}

fn dimer_egh(x: &[f64]) -> (f64, [f64; 6], [f64; 36]) {
    let dx = x[3] - x[0];
    let dy = x[4] - x[1];
    let dz = x[5] - x[2];
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    let dr = r - R0;
    let e = 0.5 * K2 * dr * dr + (K3 / 6.0) * dr.powi(3) + (K4 / 24.0) * dr.powi(4);
    let dv = K2 * dr + 0.5 * K3 * dr * dr + (K4 / 6.0) * dr.powi(3);
    let d2v = K2 + K3 * dr + 0.5 * K4 * dr * dr;

    let u = [dx / r, dy / r, dz / r];
    let mut g = [0.0; 6];
    for a in 0..3 {
        g[a] = -dv * u[a];
        g[3 + a] = dv * u[a];
    }

    let mut b = [[0.0; 3]; 3];
    for a in 0..3 {
        for c in 0..3 {
            let delta = if a == c { 1.0 } else { 0.0 };
            b[a][c] = d2v * u[a] * u[c] + (dv / r) * (delta - u[a] * u[c]);
        }
    }
    let mut h = [0.0; 36];
    for a in 0..3 {
        for c in 0..3 {
            let v = b[a][c];
            h[a * 6 + c] = v;
            h[(3 + a) * 6 + (3 + c)] = v;
            h[a * 6 + (3 + c)] = -v;
            h[(3 + a) * 6 + c] = -v;
        }
    }
    (e, g, h)
}

struct AnharmonicDimer;

impl Pes for AnharmonicDimer {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom * n_dof);
        let mut hessian = Vec::with_capacity(n_geom * n_dof * n_dof);
        for x in xs.chunks(n_dof).take(n_geom) {
            let (e, g, h) = dimer_egh(x);
            energy.push(e);
            if deriv >= 1 {
                gradient.extend_from_slice(&g);
            }
            if deriv >= 2 {
                hessian.extend_from_slice(&h);
            }
        }
        PesDeriv {
            energy,
            gradient: (deriv >= 1).then_some(gradient),
            hessian: (deriv >= 2).then_some(hessian),
        }
    }
}

fn main() {
    let capi = PathBuf::from(
        std::env::var("GPR_CAPI")
            .expect("set GPR_CAPI=/path/to/libgpridge.so (ABI >= 1.26) to run this example"),
    );

    let x_ref = dimer_geom(R0);
    let (e_ref, _, h_ref) = dimer_egh(&x_ref);

    // 25 probe geometries spanning r in [1.14, 1.66]
    let n_probe = 25usize;
    let mut probe_r = Vec::with_capacity(n_probe);
    let mut probe_xs = Vec::with_capacity(n_probe * 6);
    let mut probe_h_true = Vec::with_capacity(n_probe);
    for i in 0..n_probe {
        let frac = (i as f64) / ((n_probe - 1) as f64);
        let r = 1.14 + 0.52 * frac;
        let x = dimer_geom(r);
        let (_, _, h) = dimer_egh(&x);
        probe_r.push(r);
        probe_xs.extend_from_slice(&x);
        probe_h_true.push(h);
    }

    // Weight matrix selecting the longitudinal bond-stretch curvature H_{0,0} = d^2V/dr^2
    let mut w_radial = vec![0.0_f64; 36];
    w_radial[0] = 1.0;

    println!("kind\tn_train\tr\tmax_batch_single_diff\tradial_h_err\ttrace_var");

    for &n_train in &[4usize, 6, 8, 12, 16, 24, 32] {
        let mut pes = GpCurvaturePes::new(
            AnharmonicDimer,
            &capi,
            &x_ref,
            e_ref,
            &h_ref,
            HillPolicy::Gp,
            |cfg| {
                cfg.sigma2 = 1e-10;
                cfg.jitter_sigma2 = 1e-12;
                cfg.max_iter = 120;
                cfg.use_hssvd_backend = 2; // Cholesky posterior for ABI 1.26 trace variance
            },
        )
        .expect("init GpCurvaturePes")
        .with_refit_policy(RefitPolicy::Judged { sigmas: 3.0 })
        .expect("enable judged Cholesky refit");

        let mut train_xs = Vec::with_capacity(n_train * 6);
        let mut train_e = Vec::with_capacity(n_train);
        let mut train_g = Vec::with_capacity(n_train * 6);
        for i in 0..n_train {
            let frac = (i as f64) / ((n_train - 1) as f64);
            let r = 1.12 + 0.56 * frac;
            let x = dimer_geom(r);
            let (e, g, _) = dimer_egh(&x);
            train_xs.extend_from_slice(&x);
            train_e.push(e);
            train_g.extend_from_slice(&g);
        }
        pes.learn_points(&train_xs, n_train, &train_e, &train_g);

        let batch = pes
            .hessian_batch(&probe_xs, n_probe)
            .expect("ABI 1.26 hessian_batch");

        let mut max_diff = 0.0_f64;
        let mut err_sum = 0.0_f64;
        let mut var_sum = 0.0_f64;
        for i in 0..n_probe {
            let x = &probe_xs[i * 6..(i + 1) * 6];
            let single = pes.hessian(x).expect("single hessian");
            let pred = &batch[i * 36..(i + 1) * 36];
            for (a, b) in pred.iter().zip(&single) {
                max_diff = max_diff.max((a - b).abs());
            }
            let h_err = (pred[0] - probe_h_true[i][0]).abs();
            let tvar = pes
                .hessian_trace_variance(x, &w_radial)
                .expect("ABI 1.26 hessian_trace_variance")
                .max(0.0);
            err_sum += h_err;
            var_sum += tvar;

            if matches!(n_train, 4 | 8 | 16) {
                println!(
                    "profile\t{n_train}\t{:.4}\t{max_diff:.3e}\t{h_err:.6e}\t{tvar:.6e}",
                    probe_r[i]
                );
            }
        }
        println!(
            "summary\t{n_train}\t0.0000\t{max_diff:.3e}\t{:.6e}\t{:.6e}",
            err_sum / (n_probe as f64),
            var_sum / (n_probe as f64),
        );
    }
}
