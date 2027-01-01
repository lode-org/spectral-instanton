//! Fluctuation Hessians interpolated from nested coarser grids against every
//! Hill node, on a one-dimensional Eckart barrier and the two-dimensional
//! coupled double well, from close to the crossover to well below it.
//!
//! Both runs must return the same rate within half the ln κ target, and the
//! interpolated run must not take more fluctuation products.

use spectral_instanton::{
    coupled_masses, ln_kappa_target, uniform_ln_kappa_refined_with, ColdSystem, CoupledWell,
    Eckart, HillOptions, OrbitOptions, Pes, SiError, KB_DEFAULT,
};

fn crossover<P: Pes>(pes: &mut P, x_ts: &[f64], masses: &[f64]) -> f64 {
    let d = x_ts.len();
    let h = 1e-4;
    let mut hess = vec![0.0; d * d];
    for j in 0..d {
        let mut plus = x_ts.to_vec();
        let mut minus = x_ts.to_vec();
        plus[j] += h;
        minus[j] -= h;
        let gp = pes.evaluate(&plus, 1, d, 1).gradient.expect("gradient");
        let gm = pes.evaluate(&minus, 1, d, 1).gradient.expect("gradient");
        for i in 0..d {
            hess[i * d + j] = (gp[i] - gm[i]) / (2.0 * h) / (masses[i] * masses[j]).sqrt();
        }
    }
    let lowest = if d == 1 {
        hess[0]
    } else {
        let (a, b, c) = (hess[0], 0.5 * (hess[1] + hess[2]), hess[3]);
        0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt()
    };
    assert!(lowest < 0.0, "the saddle has no unstable mode");
    (-lowest).sqrt() / (2.0 * std::f64::consts::PI * KB_DEFAULT)
}

/// Returns how many temperatures took fewer fluctuation products.
fn compare<P: Pes>(
    label: &str,
    make: impl Fn() -> P,
    x_ts: &[f64],
    masses: &[f64],
) -> Result<usize, SiError> {
    let e_ts = make().evaluate(x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses,
        x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let t_c = crossover(&mut make(), x_ts, masses);
    let (mut compared, mut saved) = (0, 0);
    for fraction in [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35] {
        let temperature = fraction * t_c;
        let solve = |hill: HillOptions| {
            uniform_ln_kappa_refined_with(
                &mut make(),
                &system,
                temperature,
                0,
                None,
                &OrbitOptions::default(),
                &hill,
                |_, _| Ok(()),
            )
        };
        let full = match solve(HillOptions::default()) {
            Ok(rate) => rate,
            Err(error) => {
                eprintln!("{label} T/Tc {fraction}: the reference refused ({error}); not compared");
                continue;
            }
        };
        let interpolated = solve(HillOptions::default().with_interpolation(true))?;
        let gap = (interpolated.log_kappa - full.log_kappa).abs();
        eprintln!(
            "{label} T/Tc {fraction}: ln kappa {:.10} vs {:.10} (gap {gap:.2e}); Hill nodes {}; fluctuation products {} vs {}",
            interpolated.log_kappa, full.log_kappa, full.nodes, interpolated.products, full.products,
        );
        assert!(
            gap <= 0.5 * ln_kappa_target(),
            "{label} at T/Tc {fraction}: interpolated ln kappa differs by {gap:.3e}"
        );
        assert!(
            interpolated.products <= full.products,
            "{label} at T/Tc {fraction}: {} fluctuation products against {}",
            interpolated.products,
            full.products
        );
        compared += 1;
        if interpolated.products < full.products {
            saved += 1;
        }
    }
    assert!(
        compared >= 3,
        "{label}: only {compared} temperatures compared"
    );
    Ok(saved)
}

#[test]
fn interpolated_fluctuation_hessians_match_every_node_on_independent_surfaces(
) -> Result<(), SiError> {
    let eckart = Eckart::from_opacity(12.0, 300.0)?;
    let mass = [eckart.mass];
    let saved = compare("eckart", || eckart.clone(), &[0.0], &mass)?;
    let masses = coupled_masses();
    let saved = saved
        + compare(
            "coupled well",
            || CoupledWell::new(1.0),
            &[0.0, 0.0],
            &masses,
        )?;
    assert!(saved > 0, "no temperature took fewer fluctuation products");
    Ok(())
}
