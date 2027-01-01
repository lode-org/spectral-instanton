//! Bead reference ladder of H + CH4 with exact jet Hessians.
//!
//! ```text
//! si-cbe-ring --temperature 300 --beads 64,128,256 --saddle x_ts.f64 [--target 1e-10] [--beta B]
//! ```
//!
//! `--saddle` is the saddle as 18 little-endian f64 values in bohr. Every rung
//! is seeded from the converged spectral orbit sampled at the bead times, so
//! no rung depends on another. One JSON object per rung goes to stdout, then
//! the even-power bracket of `ln κ(∞)` over the last three rungs.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::path::Path;
use std::time::Instant;

use serde_json::json;
use spectral_instanton::cbe_ring::{even_power_bracket, ring_rung, ring_saddle};
use spectral_instanton::{cbe_ln_kappa, cosine_path, CbePes, Pes, KB_DEFAULT};

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|item| item == name)
        .and_then(|index| args.get(index + 1).cloned())
}

fn read_saddle(path: &Path) -> Vec<f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("read saddle: {error}"));
    assert!(
        bytes.len() == 18 * 8,
        "the saddle file is not 18 f64 values"
    );
    bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64 word")))
        .collect()
}

fn main() {
    let temperature: f64 = argument("--temperature")
        .expect("--temperature")
        .parse()
        .expect("temperature");
    let beads: Vec<usize> = argument("--beads")
        .expect("--beads")
        .split(',')
        .map(|t| t.trim().parse().expect("bead count"))
        .collect();
    let x_ts = read_saddle(Path::new(&argument("--saddle").expect("--saddle")));
    let target: f64 = argument("--target")
        .map(|t| t.parse().expect("target"))
        .unwrap_or(1e-10);
    // `--beta` pins the inverse temperature of a record made with another
    // Boltzmann constant; the spectral seed still runs at `--temperature`.
    let beta = argument("--beta")
        .map(|t| t.parse().expect("beta"))
        .unwrap_or(1.0 / (KB_DEFAULT * temperature));

    let mut pes = CbePes::open_located().unwrap_or_else(|error| panic!("libcbe: {error}"));
    let d = pes.dimension();
    let e_ts = pes.evaluate(&x_ts, 1, d, 0).energy[0];
    let started = Instant::now();
    let orbit = cbe_ln_kappa(&mut pes, &x_ts, e_ts, temperature)
        .unwrap_or_else(|error| panic!("spectral orbit: {error}"));
    let saddle =
        ring_saddle(&mut pes, &x_ts, beta).unwrap_or_else(|error| panic!("saddle: {error}"));
    println!(
        "{}",
        json!({
            "kind": "header",
            "version": env!("CARGO_PKG_VERSION"),
            "temperature_K": temperature,
            "beta": beta,
            "hessian": "cbe_jet forward-mode products of the analytic gradient",
            "saddle_energy": saddle.energy,
            "saddle_log_det_I": saddle.log_det_i,
            "saddle_log_2sinh": saddle.log_2sinh,
            "saddle_unstable": saddle.unstable,
            "spectral_log_kappa": orbit.log_kappa,
            "spectral_k": orbit.k_count,
            "spectral_seconds": started.elapsed().as_secs_f64(),
        })
    );
    let mut logs = Vec::new();
    for n in beads {
        let m = n / 2 + 1;
        let tau: Vec<f64> = (0..m).map(|j| beta * j as f64 / n as f64).collect();
        let path = cosine_path(&orbit.coeff, orbit.k_count, d, beta, &tau);
        let seed: Vec<Vec<f64>> = path.chunks_exact(d).map(|b| b.to_vec()).collect();
        let t0 = Instant::now();
        let (rung, _) = ring_rung(&mut pes, &saddle, beta, n, &seed, target, 40)
            .unwrap_or_else(|error| panic!("ring {n}: {error}"));
        logs.push(rung.log_kappa);
        println!(
            "{}",
            json!({
                "kind": "rung",
                "N": rung.beads,
                "log_kappa": rung.log_kappa,
                "kappa": rgsafemath_core::exp_certified(rung.log_kappa),
                "action": rung.action,
                "raw": rung.raw,
                "phase_log": rung.phase_log,
                "log_rot": rung.log_rot,
                "log_det_even": rung.log_det_even,
                "log_det_odd": rung.log_det_odd,
                "negative_even": rung.negative.0,
                "negative_odd": rung.negative.1,
                "phase_eigenvalue": rung.phase_eigenvalue,
                "gradient": rung.gradient,
                "newton_steps": rung.newton_steps,
                "products": rung.products,
                "gradients": rung.gradients,
                "seconds": t0.elapsed().as_secs_f64(),
            })
        );
    }
    if logs.len() >= 3 {
        match even_power_bracket(&logs) {
            Ok((lo, hi, ratio)) => println!(
                "{}",
                json!({
                    "kind": "bracket",
                    "log_kappa_low": lo,
                    "log_kappa_high": hi,
                    "kappa_low": rgsafemath_core::exp_certified(lo),
                    "kappa_high": rgsafemath_core::exp_certified(hi),
                    "kappa_mid": 0.5 * (rgsafemath_core::exp_certified(lo) + rgsafemath_core::exp_certified(hi)),
                    "relative_half_width": (rgsafemath_core::exp_certified(hi) - rgsafemath_core::exp_certified(lo)) / (rgsafemath_core::exp_certified(hi) + rgsafemath_core::exp_certified(lo)),
                    "last_ratio": ratio,
                })
            ),
            Err(error) => println!(
                "{}",
                json!({"kind": "bracket", "refused": error.to_string()})
            ),
        }
    }
}
