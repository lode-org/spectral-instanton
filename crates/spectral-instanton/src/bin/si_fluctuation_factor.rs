//! Anharmonic factor of the stable fluctuations for H + CH4 on CBE.
//!
//! For each temperature the instanton orbit is solved, the fluctuations
//! about it are drawn from the harmonic Gaussian, and the same draw is
//! made about a constant path at the separated reactants. The difference
//! of the two log factors corrects the harmonic instanton rate.
//!
//! Usage: `si-fluctuation-factor [pairs] [T ...]`.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use spectral_instanton::{
    anharmonic_fluctuation_factor, annealed_fluctuation_factor, cbe_masses, dense_hessian, eigh,
    pre_codata_kelvin, spectral_kappa, CbePes, Pes, SiError, HILL_REMOVE, KB_DEFAULT,
};

/// Separation of the free atom from the carbon in the reactant geometry, bohr.
const SEPARATION: f64 = 15.0;
/// Translations and rotations of methane and translations of the free atom.
const REACTANT_REMOVE: usize = 9;

/// Relax the saddle geometry with the free hydrogen, the one farthest
/// from the carbon (atom 1) at the saddle, moved away and held there.
fn reactant(pes: &mut CbePes, x_ts: &[f64]) -> Result<(Vec<f64>, f64, f64), SiError> {
    let d = x_ts.len();
    let mut x = x_ts.to_vec();
    let reach = |atom: usize| -> f64 {
        (0..3)
            .map(|c| (x_ts[3 * atom + c] - x_ts[3 + c]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let free = (0..d / 3)
        .filter(|&a| a != 1)
        .max_by(|&p, &q| reach(p).total_cmp(&reach(q)))
        .unwrap();
    let held = 3 * free..3 * free + 3;
    let norm = reach(free);
    for c in 0..3 {
        x[3 * free + c] = x_ts[3 + c] + SEPARATION * (x_ts[3 * free + c] - x_ts[3 + c]) / norm;
    }
    eprintln!("free hydrogen is atom {free}, {norm:.4} bohr from the carbon at the saddle");
    let mut residual = f64::INFINITY;
    for _ in 0..400 {
        let out = pes.try_evaluate(&x, 1, d, 1)?;
        let mut g = out.gradient.ok_or_else(|| SiError::value("no gradient"))?;
        g[held.clone()].iter_mut().for_each(|v| *v = 0.0);
        residual = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if residual < 1.0e-8 {
            break;
        }
        let h = dense_hessian(pes, &x)?;
        let (values, vectors) = eigh(&h, d)?;
        let mut step = vec![0.0; d];
        for (col, &lambda) in values.iter().enumerate() {
            if lambda.abs() < 1.0e-3 {
                continue;
            }
            let overlap: f64 = (0..d).map(|r| vectors[r * d + col] * g[r]).sum();
            for r in 0..d {
                step[r] -= overlap / lambda.abs() * vectors[r * d + col];
            }
        }
        step[held.clone()].iter_mut().for_each(|v| *v = 0.0);
        let length = step.iter().map(|v| v * v).sum::<f64>().sqrt();
        let cap = if length > 0.2 { 0.2 / length } else { 1.0 };
        for r in 0..d {
            x[r] += cap * step[r];
        }
    }
    let energy = pes.try_evaluate(&x, 1, d, 0)?.energy[0];
    Ok((x, energy, residual))
}

fn main() -> Result<(), SiError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pairs: usize = args.first().and_then(|v| v.parse().ok()).unwrap_or(2000);
    let population = pairs;
    let transverse = std::env::var("SI_FLUCTUATION_ALL_STABLE").is_err();
    let mut temperatures: Vec<f64> = args.iter().skip(1).filter_map(|v| v.parse().ok()).collect();
    if temperatures.is_empty() {
        temperatures = vec![300.0];
    }
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located()?;
    let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64"))
        .map_err(|e| SiError::runtime(format!("cbe saddle: {e}")))?;
    let x_ts: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let (x_r, e_r, residual) = reactant(&mut pes, &x_ts)?;
    println!(
        "cbe.reactant separation={SEPARATION} energy_below_saddle={:.8e} gradient={:.2e}",
        e_ts - e_r,
        residual
    );
    for t in temperatures {
        let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(t));
        let rate = spectral_kappa(&mut pes, &x_ts, e_ts, pre_codata_kelvin(t))?;
        // SI_FLUCTUATION_NQ overrides the grid of the orbit solve, to test
        // the convergence of the factor in the imaginary-time step.
        let nq = std::env::var("SI_FLUCTUATION_NQ")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(rate.nq);
        println!(
            "cbe.orbit T={t} ln_kappa={:.6} cosines={} nq={nq}",
            rate.log_kappa, rate.instanton.k_count
        );
        let mut logs = [0.0; 2];
        let mut bars = [0.0; 2];
        for (slot, (tag, coeff, k, remove)) in [
            (
                "orbit",
                rate.instanton.coeff.as_slice(),
                rate.instanton.k_count,
                HILL_REMOVE,
            ),
            ("reactant", x_r.as_slice(), 1, REACTANT_REMOVE),
        ]
        .into_iter()
        .enumerate()
        {
            let f = anharmonic_fluctuation_factor(
                &mut pes,
                coeff,
                k,
                beta,
                &masses,
                nq,
                remove,
                pairs,
                20261209 + slot as u64,
            )?;
            println!(
                "cbe.fluct T={t} path={tag} ln_f={:+.5} bar={:.5} cumulant2={:+.5} mean_dS={:+.5} var_dS={:.5} k_hat={:.3} ess={:.1} draws={} rejected={} negative={} removed_max={:.3e} kept_min={:.3e} energies={}",
                f.ln_factor,
                f.bar,
                -f.mean_shift + 0.5 * f.variance_shift,
                f.mean_shift,
                f.variance_shift,
                f.k_hat,
                f.ess,
                f.draws,
                f.rejected,
                f.negative,
                f.removed_max,
                f.kept_min,
                f.energies
            );
            let mut annealed = Vec::new();
            for run in 0..3u64 {
                let s = annealed_fluctuation_factor(
                    &mut pes,
                    coeff,
                    k,
                    beta,
                    &masses,
                    nq,
                    if transverse && slot == 0 {
                        remove - 1
                    } else {
                        remove
                    },
                    population,
                    6,
                    transverse && slot == 0,
                    977 + 31 * run + slot as u64,
                )?;
                println!(
                    "cbe.annealed T={t} path={tag} run={run} ln_f={:+.5} stages={} acceptance={:.3} min_ess={:.1} energies={}",
                    s.ln_factor,
                    s.ladder.len(),
                    s.acceptance,
                    s.min_ess,
                    s.energies
                );
                annealed.push(s.ln_factor);
            }
            let mean = annealed.iter().sum::<f64>() / 3.0;
            let spread =
                (annealed.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 2.0 / 3.0).sqrt();
            println!(
                "cbe.annealed T={t} path={tag} mean={mean:+.5} bar={spread:.5} plain={:+.5}",
                f.ln_factor
            );
            logs[slot] = mean;
            bars[slot] = spread;
        }
        println!(
            "cbe.anharmonic T={t} ln_kappa={:.6} ln_ratio={:+.5} bar={:.5} ln_kappa_corrected={:.6}",
            rate.log_kappa,
            logs[0] - logs[1],
            (bars[0] * bars[0] + bars[1] * bars[1]).sqrt(),
            rate.log_kappa + logs[0] - logs[1]
        );
    }
    Ok(())
}
