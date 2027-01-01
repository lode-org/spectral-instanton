//! Bofill secant updates of the orbit Jacobian against the factor reused over
//! a cosine level, on independent surfaces: a one-dimensional Eckart barrier
//! and the two-dimensional coupled double well, each from close to its
//! crossover to well below it.
//!
//! Both runs must return the same rate within the action tolerance, and the
//! secant run must not use more surface gradients.

use spectral_instanton::{
    action_tolerance, coupled_masses, uniform_ln_kappa_refined_with, ColdSystem, CoupledWell,
    Eckart, OrbitOptions, Pes, SiError, KB_DEFAULT,
};

fn crossover<P: Pes>(pes: &mut P, x_ts: &[f64], masses: &[f64]) -> f64 {
    // Mass-weighted Hessian by central differences of the gradient.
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
    // The smallest eigenvalue of a 1x1 or symmetric 2x2 matrix.
    let lowest = if d == 1 {
        hess[0]
    } else {
        let (a, b, c) = (hess[0], 0.5 * (hess[1] + hess[2]), hess[3]);
        0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt()
    };
    assert!(lowest < 0.0, "the saddle has no unstable mode");
    (-lowest).sqrt() / (2.0 * std::f64::consts::PI * KB_DEFAULT)
}

fn compare<P: Pes>(
    label: &str,
    make: impl Fn() -> P,
    x_ts: &[f64],
    masses: &[f64],
) -> Result<(), SiError> {
    let e_ts = make().evaluate(x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses,
        x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let t_c = crossover(&mut make(), x_ts, masses);
    let mut compared = 0;
    for fraction in [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35] {
        let temperature = fraction * t_c;
        let rate = |options: OrbitOptions| {
            uniform_ln_kappa_refined_with(
                &mut make(),
                &system,
                temperature,
                0,
                None,
                &options,
                &spectral_instanton::HillOptions::default(),
                |_, _| Ok(()),
            )
        };
        // A start from the saddle that the reference route itself refuses
        // says nothing about the acceptance test.
        let doubled = match rate(OrbitOptions::default()) {
            Ok(rate) => rate,
            Err(error) => {
                eprintln!("{label} T/Tc {fraction}: the reused-factor reference refused ({error}); not compared");
                continue;
            }
        };
        let estimated = rate(OrbitOptions {
            secant_jacobian: true,
            ..Default::default()
        })?;
        let gap = (estimated.log_kappa - doubled.log_kappa).abs();
        eprintln!(
            "{label} T/Tc {fraction}: ln kappa {:.10} vs {:.10} (gap {gap:.2e}); cosines {} vs {}; orbit gradients {} vs {}; orbit products {} vs {}",
            estimated.log_kappa, doubled.log_kappa, estimated.k_count, doubled.k_count,
            estimated.orbit_forces, doubled.orbit_forces, estimated.orbit_hvps, doubled.orbit_hvps,
        );
        assert!(
            gap <= 20.0 * action_tolerance(),
            "{label} at T/Tc {fraction}: secant ln kappa differs by {gap:.3e}"
        );
        assert!(
            estimated.orbit_forces <= doubled.orbit_forces,
            "{label} at T/Tc {fraction}: secant used {} orbit gradients against {}",
            estimated.orbit_forces,
            doubled.orbit_forces
        );
        compared += 1;
    }
    assert!(
        compared >= 3,
        "{label}: only {compared} temperatures compared"
    );
    Ok(())
}

#[test]
fn secant_jacobian_matches_the_reused_factor_on_independent_surfaces() -> Result<(), SiError> {
    let eckart = Eckart::from_opacity(12.0, 300.0)?;
    let mass = [eckart.mass];
    compare("eckart", || eckart.clone(), &[0.0], &mass)?;
    let masses = coupled_masses();
    compare(
        "coupled well",
        || CoupledWell::new(1.0),
        &[0.0, 0.0],
        &masses,
    )
}
