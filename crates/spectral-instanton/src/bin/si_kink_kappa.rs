//! Full ln kappa on a model surface: cosine orbit plus the kink prefactor.
//!
//! ```text
//! si-kink-kappa coupled 150
//! si-kink-kappa cbe 150 libcbe.so saddle.f64
//! ```
//!
//! One JSON object on stdout. The fluctuation products are directional.
//! A node Hessian is not allocated.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[path = "common/proton_path.rs"]
mod proton_path;

use std::path::Path;

use spectral_instanton::{
    cbe_ln_kappa, coupled_ln_kappa_with_orbit, CbeLnKappa, CbePes, CoupledLnKappa, Pes, KB_DEFAULT,
};

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[],
        switches: &[],
        positional: true,
    });
    let mut args = std::env::args().skip(1);
    let surface = args.next().expect("surface: coupled or cbe");
    let temperature: f64 = args
        .next()
        .expect("temperature in kelvin")
        .parse()
        .expect("temperature");
    if !(temperature > 0.0) {
        panic!("temperature must be positive");
    }
    let started = std::time::Instant::now();
    match surface.as_str() {
        "coupled" => {
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let ledger = spectral_instanton::SurfaceLedger::default();
            let mut pes = spectral_instanton::CoupledWell::with_ledger(1.0, ledger.clone());
            let result = coupled_ln_kappa_with_orbit(beta, &mut pes, |orbit| {
                proton_path::write(&orbit.coeff, orbit.k_count, None)
                    .map_err(|error| spectral_instanton::SiError::runtime(error.to_string()))
            });
            eprintln!("surface_ledger={}", ledger.json());
            let row = result.unwrap_or_else(|err| panic!("coupled ln kappa: {err}"));
            emit(
                "coupled",
                temperature,
                &row_coupled(&row),
                Some(&ledger),
                started.elapsed().as_secs_f64(),
            );
        }
        "cbe" => {
            let library = args.next().expect("libcbe.so");
            let saddle = args.next().expect("saddle file");
            let row = cbe_row(Path::new(&library), Path::new(&saddle), temperature);
            emit(
                "cbe",
                temperature,
                &row,
                None,
                started.elapsed().as_secs_f64(),
            );
        }
        other => panic!("unknown surface {other}"),
    }
}

struct Row {
    log_kappa: f64,
    bar: f64,
    forces: u64,
    hvps: u64,
    products: u64,
    nodes: usize,
    d: usize,
    action: f64,
    log_det: f64,
    phase: f64,
    log_rot: f64,
    log_2sinh: f64,
}

fn row_coupled(row: &CoupledLnKappa) -> Row {
    Row {
        log_kappa: row.log_kappa,
        bar: row.bar,
        forces: row.forces,
        hvps: row.hvps,
        products: row.products,
        nodes: row.nodes,
        d: row.d,
        action: row.action,
        log_det: row.log_det,
        phase: row.phase,
        log_rot: 0.0,
        log_2sinh: row.log_2sinh,
    }
}

fn row_cbe(row: &CbeLnKappa) -> Row {
    Row {
        log_kappa: row.log_kappa,
        bar: row.bar,
        forces: row.forces,
        hvps: row.hvps,
        products: row.products,
        nodes: row.nodes,
        d: row.d,
        action: row.action,
        log_det: row.log_det,
        phase: row.phase,
        log_rot: row.log_rot,
        log_2sinh: row.log_2sinh,
    }
}

fn cbe_row(library: &Path, saddle: &Path, temperature: f64) -> Row {
    let bytes = std::fs::read(saddle).unwrap_or_else(|err| panic!("read saddle: {err}"));
    if bytes.len() % 8 != 0 {
        panic!("the saddle file is not a whole number of f64 values");
    }
    let mut x_ts = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word.copy_from_slice(chunk);
        x_ts.push(f64::from_le_bytes(word));
    }
    let mut pes = CbePes::open(library).unwrap_or_else(|err| panic!("libcbe: {err}"));
    let spot = pes.evaluate(&x_ts, 1, x_ts.len(), 0);
    let e_ts = match spot.energy.first() {
        Some(value) => *value,
        None => panic!("the saddle energy is missing"),
    };
    let row = cbe_ln_kappa(&mut pes, &x_ts, e_ts, temperature)
        .unwrap_or_else(|err| panic!("cbe ln kappa: {err}"));
    row_cbe(&row)
}

fn emit(
    surface: &str,
    temperature: f64,
    row: &Row,
    ledger: Option<&spectral_instanton::SurfaceLedger>,
    wall_s: f64,
) {
    let counts = ledger
        .map(|counts| counts.json())
        .unwrap_or_else(|| "null".into());
    println!(
        "{{ \"surface\": \"{surface}\", \"temperature\": {temperature}, \"d\": {}, \"ln_kappa\": {:.12e}, \"bar\": {:.6e}, \"forces\": {}, \"hvps\": {}, \"products\": {}, \"nodes\": {}, \"action\": {:.12e}, \"phase\": {:.12e}, \"log_rot\": {:.12e}, \"log_2sinh\": {:.12e}, \"ln_det\": {:.12e}, \"evaluation_counts\": {counts}, \"wall_s\": {wall_s:.6}, \"hessian_entries\": 0 }}",
        row.d,
        row.log_kappa,
        row.bar,
        row.forces,
        row.hvps,
        row.products,
        row.nodes,
        row.action,
        row.phase,
        row.log_rot,
        row.log_2sinh,
        row.log_det,
    );
}
