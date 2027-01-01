//! Serial host arm for the fixed-energy LI-NEB head-to-head.
//!
//! `cbe` calls the landed [`spectral_instanton::cbe_ln_kappa`] API.
//! `coupled-cold` calls the landed [`spectral_instanton::cold_ln_kappa`] API.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[path = "common/proton_path.rs"]
mod proton_path;

use std::path::Path;
use std::time::Instant;

use spectral_instanton::{
    cbe_ln_kappa, cold_ln_kappa, coupled_masses, CbePes, ColdSystem, CoupledWell, Pes, KB_DEFAULT,
};

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[],
        switches: &[],
        positional: true,
    });
    let mut args = std::env::args().skip(1);
    let route = args.next().expect("route: cbe or coupled-cold");
    let temperature: f64 = args
        .next()
        .expect("temperature in kelvin")
        .parse()
        .expect("temperature");
    let started = Instant::now();
    match route.as_str() {
        "cbe" => {
            let library = args.next().expect("libcbe.so");
            let saddle = args.next().expect("saddle file");
            let x_ts = read_saddle(Path::new(&saddle));
            let mut pes =
                CbePes::open(Path::new(&library)).unwrap_or_else(|error| panic!("libcbe: {error}"));
            let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
            let row = cbe_ln_kappa(&mut pes, &x_ts, e_ts, temperature)
                .unwrap_or_else(|error| panic!("cbe_ln_kappa: {error}"));
            emit(
                "cbe_ln_kappa",
                temperature,
                row.log_kappa,
                row.bar,
                row.forces,
                row.hvps,
                None,
                started.elapsed().as_secs_f64(),
            );
        }
        "coupled-cold" => {
            let masses = coupled_masses();
            let x_ts = [0.0, 0.0];
            let ledger = spectral_instanton::SurfaceLedger::default();
            let mut pes = CoupledWell::with_ledger(1.0, ledger.clone());
            let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts,
                molecule: false,
                periodic: false,
            };
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let result = cold_ln_kappa(&mut pes, &system, beta);
            eprintln!("surface_ledger={}", ledger.json());
            let row = result.unwrap_or_else(|error| panic!("cold_ln_kappa: {error}"));
            let map = spectral_instanton::ChirpMap::new(row.theta_star, row.sigma)
                .expect("orbit coordinate map");
            proton_path::write(&row.coeff, row.k_count, Some(map)).expect("write proton orbit");
            emit(
                "cold_ln_kappa",
                temperature,
                row.log_kappa,
                row.bar,
                row.forces,
                row.hvps,
                Some(&ledger),
                started.elapsed().as_secs_f64(),
            );
        }
        other => panic!("unknown route {other}"),
    }
}

fn read_saddle(path: &Path) -> Vec<f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("read saddle: {error}"));
    if bytes.len() % std::mem::size_of::<f64>() != 0 {
        panic!("the saddle file is not a whole number of f64 values");
    }
    bytes
        .chunks_exact(std::mem::size_of::<f64>())
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64 word")))
        .collect()
}

fn emit(
    route: &str,
    temperature: f64,
    ln_kappa: f64,
    bar: f64,
    forces: u64,
    hvps: u64,
    ledger: Option<&spectral_instanton::SurfaceLedger>,
    wall_seconds: f64,
) {
    let counts = ledger
        .map(|counts| counts.json())
        .unwrap_or_else(|| "null".into());
    println!(
        "{{\"route\":\"{route}\",\"temperature_K\":{temperature:.17e},\"ln_kappa\":{ln_kappa:.17e},\"bar\":{bar:.17e},\"forces\":{forces},\"hvps\":{hvps},\"evaluation_counts\":{counts},\"wall_seconds\":{wall_seconds:.9}}}"
    );
}
