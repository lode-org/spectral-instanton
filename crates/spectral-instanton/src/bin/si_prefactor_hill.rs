//! Head-to-head timing of the production stable-shooting prefactor and its
//! refined-grid oracle on the solved two-coordinate proton well.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use spectral_instanton::{
    production_prefactor, solved_coupled_orbit, uniform_column, CoupledWell, KB_DEFAULT,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[],
        switches: &[],
        positional: true,
    });
    let mut args = env::args().skip(1);
    let command = args
        .next()
        .ok_or("usage: si-prefactor-hill solve|production|reference <path>")?;
    let path = args.next().ok_or("the orbit path is required")?;
    match command.as_str() {
        "solve" => solve(Path::new(&path))?,
        "production" => measure(Path::new(&path), true)?,
        "reference" => measure(Path::new(&path), false)?,
        other => return Err(format!("unknown prefactor command {other}").into()),
    }
    Ok(())
}

fn solve(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let beta = 1.0 / (KB_DEFAULT * 150.0);
    let orbit = solved_coupled_orbit(beta)?;
    let mut pes = CoupledWell::new(1.0);
    let production = production_prefactor(
        &orbit.coeff,
        orbit.k_count,
        beta,
        &orbit.masses,
        &mut pes,
        1,
    )?;
    let reference_nodes = production
        .nodes
        .checked_mul(2)
        .ok_or("reference node count overflowed")?;
    let mut text = format!("{}\n{reference_nodes}\n", orbit.k_count);
    for mass in &orbit.masses {
        text.push_str(&format!("{mass:.16e}\n"));
    }
    for value in &orbit.coeff {
        text.push_str(&format!("{value:.16e}\n"));
    }
    fs::write(path, text)?;
    Ok(())
}

fn measure(path: &Path, production: bool) -> Result<(), Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let k_count: usize = lines
        .next()
        .ok_or("orbit file has no cosine count")?
        .parse()?;
    let reference_nodes: usize = lines
        .next()
        .ok_or("orbit file has no reference node count")?
        .parse()?;
    let mut masses = Vec::new();
    for _ in 0..2 {
        masses.push(
            lines
                .next()
                .ok_or("orbit file has no mass")?
                .parse::<f64>()?,
        );
    }
    let mut coeff = Vec::new();
    for line in lines {
        if !line.is_empty() {
            coeff.push(line.parse::<f64>()?);
        }
    }
    if coeff.len() != k_count * masses.len() {
        return Err("orbit coefficient length does not match the cosine count".into());
    }

    let beta = 1.0 / (KB_DEFAULT * 150.0);
    let mut pes = CoupledWell::new(1.0);
    let started = Instant::now();
    let (log_det, bar, products, nodes) = if production {
        let value = production_prefactor(&coeff, k_count, beta, &masses, &mut pes, 1)?;
        (value.log_det, value.bar, value.products, value.nodes)
    } else {
        let value = uniform_column(&coeff, k_count, beta, &masses, &mut pes, 1, reference_nodes)?;
        (value.log_det, value.bar, value.products, value.nodes)
    };
    let wall_s = started.elapsed().as_secs_f64();
    println!(
        "{{\"wall_s\":{wall_s:.6},\"log_det\":{log_det:.16e},\"bar\":{bar:.16e},\"products\":{products},\"nodes\":{nodes}}}"
    );
    Ok(())
}
