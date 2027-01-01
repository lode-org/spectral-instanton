//! H + CH4 at one temperature with gpridge curvature.
//!
//! The orbit's Newton Jacobian is built from gpridge posterior-mean Hessians
//! learnt from the true CBE gradients the solve itself evaluates. The saddle
//! Hessian is the true one, assembled from the surface's own Hessian-vector
//! products. `--hill true` keeps the fold's Hessians true;
//! `--hill gp` takes them from the process as well. `--refit judged
//! --judge-sigmas Z` judges each new row against the posterior before it
//! (default `--refit cold`). The kappa printed is compared with the Python
//! record 9.712425801958842 at 300 K.
//!
//! ```
//! si-gpridge-cbe --capi /path/libgpr_optim.so --cbe build/libcbe.so \
//!     --saddle testdata/cbe_saddle_x.f64 --temperature 300 --hill true
//! ```
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::path::PathBuf;
use std::time::Instant;

use spectral_instanton::{
    dense_hessian, spectral_kappa_seeded, CbePes, GpCurvaturePes, HillPolicy, Pes, Phase,
    RefitPolicy,
};

const KAPPA_300K_PYTHON: f64 = 9.712425801958842;

fn load_f64(path: &std::path::Path) -> Vec<f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[
            "--capi",
            "--cbe",
            "--gp-jitter",
            "--gp-max-iter",
            "--gp-sigma2",
            "--hill",
            "--judge-sigmas",
            "--nq",
            "--refit",
            "--saddle",
            "--save-orbit",
            "--seed-coeff",
            "--seed-k",
            "--seed-temperature",
            "--surrogate-passes",
            "--temperature",
            "--tol",
        ],
        switches: &["--secant"],
        positional: false,
    });
    let capi = PathBuf::from(arg("--capi").expect("--capi libgpr_optim.so"));
    let cbe = PathBuf::from(arg("--cbe").expect("--cbe libcbe.so"));
    let saddle = PathBuf::from(arg("--saddle").expect("--saddle cbe_saddle_x.f64"));
    let temperature: f64 = arg("--temperature")
        .map(|s| s.parse().unwrap())
        .unwrap_or(300.0);
    let mut orbit_options = spectral_instanton::OrbitOptions::default();
    if std::env::args().any(|a| a == "--secant") {
        orbit_options.amplitude_root = spectral_instanton::AmplitudeRoot::Secant;
    }
    let policy = match arg("--hill").as_deref().unwrap_or("true") {
        "true" => HillPolicy::True,
        "gp" => HillPolicy::Gp,
        other => panic!("--hill {other}: expected true or gp"),
    };
    let refit = match (arg("--refit").as_deref(), arg("--judge-sigmas")) {
        (None | Some("cold"), None) => RefitPolicy::Cold,
        (Some("judged"), Some(z)) => match z.parse::<f64>() {
            Ok(sigmas) => RefitPolicy::Judged { sigmas },
            Err(_) => {
                println!("--judge-sigmas {z}: expected a number");
                std::process::exit(2);
            }
        },
        (Some("judged"), None) => {
            println!("--refit judged needs --judge-sigmas Z");
            std::process::exit(2);
        }
        (_, Some(_)) => {
            println!("--judge-sigmas goes with --refit judged");
            std::process::exit(2);
        }
        (Some(other), None) => {
            println!("--refit {other}: expected cold or judged");
            std::process::exit(2);
        }
    };
    let max_iter: i32 = arg("--gp-max-iter")
        .map(|s| s.parse().unwrap())
        .unwrap_or(400);
    let nq_start: Option<usize> = arg("--nq").map(|s| s.parse().unwrap());

    let x_ts = load_f64(&saddle);
    assert_eq!(x_ts.len(), 18, "CBE saddle has 18 coordinates");
    let mut truth = CbePes::open(&cbe).expect("libcbe");
    let spot = truth.evaluate(&x_ts, 1, 18, 2);
    let e_ts = spot.energy[0];
    let h_ts = match dense_hessian(&mut truth, &x_ts) {
        Ok(h) => h,
        Err(e) => {
            println!("T={temperature} saddle Hessian failed: {e}");
            std::process::exit(1);
        }
    };

    let t0 = Instant::now();
    let gp_sigma2: Option<f64> = arg("--gp-sigma2").map(|s| s.parse().unwrap());
    let gp_jitter: Option<f64> = arg("--gp-jitter").map(|s| s.parse().unwrap());
    let pes = GpCurvaturePes::new(truth, &capi, &x_ts, e_ts, &h_ts, policy, |cfg| {
        cfg.max_iter = max_iter;
        if let Some(v) = gp_sigma2 {
            cfg.sigma2 = v;
        }
        if let Some(v) = gp_jitter {
            cfg.jitter_sigma2 = v;
        }
    })
    .expect("gpridge curvature");
    let mut pes = match pes.with_refit_policy(refit) {
        Ok(p) => p,
        Err(e) => {
            println!("T={temperature} --refit {refit:?} failed: {e}");
            std::process::exit(1);
        }
    };
    pes.set_phase(Phase::Saddle);
    let seed_coeff = arg("--seed-coeff").map(|f| load_f64(std::path::Path::new(&f)));
    let seed = match (&seed_coeff, arg("--seed-k"), arg("--seed-temperature")) {
        (Some(c), Some(k), Some(t)) => Some((
            c.as_slice(),
            k.parse::<usize>().unwrap(),
            t.parse::<f64>().unwrap(),
        )),
        (None, None, None) => None,
        _ => panic!("--seed-coeff, --seed-k and --seed-temperature go together"),
    };
    let surrogate_passes: usize = arg("--surrogate-passes")
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    let tolerance: Option<f64> = arg("--tol").map(|s| s.parse().unwrap());
    let got = spectral_kappa_seeded(
        &mut pes,
        &x_ts,
        e_ts,
        temperature,
        nq_start,
        seed,
        surrogate_passes,
        tolerance,
        &orbit_options,
        &spectral_instanton::HillOptions::default(),
    );
    let wall = t0.elapsed().as_secs_f64();
    let stats = pes.stats;
    let mut failed = false;
    match got {
        Ok(f) => {
            let rel = if (temperature - 300.0).abs() < 1e-12 {
                Some((f.kappa - KAPPA_300K_PYTHON) / KAPPA_300K_PYTHON)
            } else {
                None
            };
            println!(
                "T={temperature} hill={policy:?} kappa={:.15e} ln_kappa={:.12} action={:.12} cosines={} index={} nq={} modes={}",
                f.kappa, f.log_kappa, f.action, f.instanton.k_count, f.instanton.index, f.nq, f.modes
            );
            if let Some(path) = arg("--save-orbit") {
                let bytes: Vec<u8> = f
                    .instanton
                    .coeff
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                std::fs::write(&path, bytes).expect("--save-orbit");
                println!("orbit saved to {path}: {} cosines", f.instanton.k_count);
            }
            match rel {
                Some(r) => println!("rel_vs_python={r:.3e} bar=1e-7 pass={}", r.abs() <= 1e-7),
                None => println!("rel_vs_python=na"),
            }
            println!(
                "solver_counts energy={} gradient={} hessian={}",
                f.calls.energy, f.calls.gradient, f.calls.hessian
            );
        }
        Err(e) => {
            println!("T={temperature} hill={policy:?} failed: {e}");
            failed = true;
        }
    }
    println!(
        "true_calls energy={} gradient={} hessian={} gp_hessians={} fits={} observations={} wall_s={wall:.3}",
        stats.true_energy_calls,
        stats.true_gradient_calls,
        stats.true_hessian_calls,
        stats.gp_hessians,
        stats.fits,
        stats.observations
    );
    if matches!(refit, RefitPolicy::Judged { .. }) {
        println!(
            "judged rows_judged={} rows_contradicted={} appends={} appends_refused={} rows_refused={}",
            stats.rows_judged,
            stats.rows_contradicted,
            stats.appends,
            stats.appends_refused,
            stats.rows_refused
        );
    }
    if failed {
        std::process::exit(1);
    }
}
