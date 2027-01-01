//! Fixed-grid CBE Hill tail and an independent stable-shooting score.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spectral_instanton::{
    action_tolerance, cbe_hill_grid, cbe_masses, production_prefactor, spectral_kappa_seeded,
    CbePes, Pes, HILL_REMOVE,
};

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|item| item == name)
        .and_then(|index| args.get(index + 1).cloned())
}

fn required(name: &str) -> Result<String, Box<dyn std::error::Error>> {
    argument(name).ok_or_else(|| format!("{name} is required").into())
}

fn load_f64(path: &Path) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % std::mem::size_of::<f64>() != 0 {
        return Err(format!("{} does not contain whole f64 values", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(std::mem::size_of::<f64>())
        .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("f64 chunk")))
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[
            "--cbe",
            "--csv",
            "--nodes",
            "--orbit",
            "--saddle",
            "--temperature",
        ],
        switches: &[],
        positional: false,
    });
    let cbe_path = PathBuf::from(required("--cbe")?);
    let saddle_path = PathBuf::from(required("--saddle")?);
    let csv_path = PathBuf::from(required("--csv")?);
    let orbit_path = PathBuf::from(required("--orbit")?);
    let temperature: f64 = required("--temperature")?.parse()?;
    let nodes: Vec<usize> = required("--nodes")?
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let first_nodes = *nodes
        .first()
        .ok_or_else(|| "--nodes must contain at least one grid".to_string())?;

    let saddle = load_f64(&saddle_path)?;
    let mut seed_pes = CbePes::open(&cbe_path)?;
    let saddle_value = seed_pes.evaluate(&saddle, 1, saddle.len(), 0);
    let e_ts = *saddle_value
        .energy
        .first()
        .ok_or_else(|| "the CBE saddle has no energy".to_string())?;

    let seed_started = Instant::now();
    let seed = spectral_kappa_seeded(
        &mut seed_pes,
        &saddle,
        e_ts,
        temperature,
        Some(first_nodes),
        None,
        0,
        Some(action_tolerance()),
        &spectral_instanton::OrbitOptions::default(),
        &spectral_instanton::HillOptions::default(),
    )?;
    let seed_wall = seed_started.elapsed().as_secs_f64();
    if seed.nq != first_nodes {
        return Err(format!(
            "the requested first grid {first_nodes} was too coarse; the solver used {}",
            seed.nq
        )
        .into());
    }
    let orbit_bytes: Vec<u8> = seed
        .instanton
        .coeff
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    fs::write(orbit_path, orbit_bytes)?;

    let d = cbe_masses().len() as u64;
    let first_hvps = (first_nodes / 2 + 1) as u64 * d;
    let first_hvps = seed
        .calls
        .hessian
        .checked_add(first_hvps)
        .ok_or_else(|| "the first-grid HVP count overflowed".to_string())?;
    let mut csv = String::from(
        "route,nodes,ln_kappa,bar,action,log_det,modes,force_calls,energy_evaluations,hvps,wall_s\n",
    );
    csv.push_str(&format!(
        "hill_seed_solve,{},{:.16e},{:.16e},{:.16e},{:.16e},{},{},{},{},{:.16e}\n",
        seed.nq,
        seed.log_kappa,
        seed.bar,
        seed.action,
        seed.raw,
        seed.modes,
        seed.calls.gradient,
        seed.calls.energy,
        first_hvps,
        seed_wall,
    ));
    fs::write(&csv_path, &csv)?;

    for &grid in nodes.iter().skip(1) {
        let started = Instant::now();
        let scored = cbe_hill_grid(
            &mut seed_pes,
            &saddle,
            e_ts,
            temperature,
            &seed.instanton.coeff,
            seed.instanton.k_count,
            grid,
        )?;
        let wall = started.elapsed().as_secs_f64();
        csv.push_str(&format!(
            "hill_fixed,{},{:.16e},{:.16e},{:.16e},{:.16e},{},{},{},{},{:.16e}\n",
            scored.nodes,
            scored.log_kappa,
            scored.bar,
            scored.action,
            scored.log_det,
            scored.modes,
            0,
            scored.energy_evaluations,
            scored.hvps,
            wall,
        ));
        fs::write(&csv_path, &csv)?;
    }

    let shooting_started = Instant::now();
    let shooting = production_prefactor(
        &seed.instanton.coeff,
        seed.instanton.k_count,
        1.0 / (spectral_instanton::KB_DEFAULT * temperature),
        &cbe_masses(),
        &mut seed_pes,
        HILL_REMOVE,
    )?;
    let shooting_wall = shooting_started.elapsed().as_secs_f64();
    let shooting_rate = seed.log_kappa + shooting.log_det - seed.raw;
    csv.push_str(&format!(
        "stable_shooting,{},{:.16e},{:.16e},{:.16e},{:.16e},,{},{},{},{:.16e}\n",
        shooting.nodes,
        shooting_rate,
        shooting.bar,
        seed.action,
        shooting.log_det,
        0,
        0,
        shooting.products,
        shooting_wall,
    ));
    fs::write(csv_path, csv)?;
    Ok(())
}
