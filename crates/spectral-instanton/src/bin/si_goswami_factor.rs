//! Scores the Goswami (Dunham–Kemble) factor `G(β)` against exact quantum
//! transmission and multidimensional instanton rates across eight families:
//!   - `eckart`: symmetric Eckart barriers (α = 6, 12)
//!   - `asym-eckart`: exoergic asymmetric Eckart barriers (ΔV/V0 = -0.5, -1.0; α = 6, 12)
//!   - `gaussian`: non-Eckart Gaussian barriers V = exp(-x²) (α = 6, 12)
//!   - `broad-sech`: flat-top non-Eckart barrier V = (1 + 0.5 x²) sech²(x) (α = 8, 12)
//!   - `lorentz2`: algebraic-wing non-Eckart barrier V = (1 + x²)^{-2} (α = 8, 12)
//!   - `kie`: dual-crossover H/D kinetic isotope effect across Tc(D) < T < Tc(H)
//!   - `proton`: 2D coupled anharmonic proton-transfer double well
//!   - `cbe`: 18-DOF H + CH4 -> H2 + CH3 reaction (CBE surface) across Tc = 340.7 K
//!
//! Usage: `si-goswami-factor [--out-capnp PATH] [family...]`

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[cfg(feature = "capnp-wire")]
use spectral_instanton::capnp_io::{
    write_goswami_factor_report, GoswamiFactorRowData, HostProvenanceData,
};
use spectral_instanton::{
    cbe_masses, cold_eckart_rate, cold_ln_kappa, converged_1d_scattering, coupled_masses,
    dunham_family, exact_asymmetric_eckart_ln_kappa, exact_eckart_rate, pre_codata_kelvin,
    spectral_kappa, AsymmetricEckart, CbePes, ColdSystem, CoupledWell, DirectionalProduct,
    DunhamFactor, DunhamFamily, Eckart, Pes, PesDeriv, SiError, KB_DEFAULT,
};
use std::f64::consts::PI;

const RHOS_ECKART: [f64; 11] = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 4.0 / 3.0, 1.5, 2.0, 3.0, 6.0];
const RHOS_BARRIER: [f64; 10] = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 4.0 / 3.0, 1.5, 2.0, 3.0];
const KIE_T_RATIOS: [f64; 13] = [
    0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.15, 1.35,
];
const INTERVALS: usize = 24;

/// `V = exp(-x²)` with `V0 = 1` and `m = (α/π)²/2`, so `β_c V0 = α`.
#[derive(Clone)]
struct Gaussian;

impl Gaussian {
    fn local(x: f64) -> [f64; 5] {
        let v = rgsafemath_core::exp_certified(-x * x);
        let x2 = x * x;
        [
            v,
            -2.0 * x * v,
            (4.0 * x2 - 2.0) * v,
            (-8.0 * x2 * x + 12.0 * x) * v,
            (16.0 * x2 * x2 - 48.0 * x2 + 12.0) * v,
        ]
    }
}

impl Pes for Gaussian {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 1);
        assert_eq!(xs.len(), n_geom);
        let jets: Vec<[f64; 5]> = xs.iter().map(|&x| Gaussian::local(x)).collect();
        PesDeriv {
            energy: jets.iter().map(|j| j[0]).collect(),
            gradient: (deriv >= 1).then(|| jets.iter().map(|j| j[1]).collect()),
            hessian: None,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != 1 || v.len() != 1 {
            return Err(SiError::value("Gaussian directional-product length"));
        }
        let j = Gaussian::local(x[0]);
        Ok(DirectionalProduct {
            value: vec![j[2] * v[0]],
            cubic: vec![j[3] * v[0] * v[0]],
            quartic: vec![j[4] * v[0] * v[0] * v[0]],
            ops: 16,
            scale: j[2].abs().max(j[3].abs()).max(j[4].abs()).max(1.0),
        })
    }
}

/// Flat-top non-Eckart barrier `V(x) = (1 + c x²) sech²(x)` with `c = 0.5`.
/// At `x = 0`: `V(0) = 1`, `V''(0) = -1`, `V''''(0) = +4` (much flatter top
/// than Eckart's `V'' = -2`, `V'''' = +16`).
#[derive(Clone)]
struct BroadSech {
    c: f64,
}

impl BroadSech {
    fn local(&self, x: f64) -> [f64; 5] {
        let ch = rgsafemath_core::cosh_certified(x);
        let s = 1.0 / (ch * ch);
        let t = rgsafemath_core::tanh_certified(x);
        let s0 = s;
        let s1 = -2.0 * s * t;
        let s2 = 4.0 * s - 6.0 * s * s;
        let s3 = 8.0 * s * t * (3.0 * s - 1.0);
        let s4 = 16.0 * s - 120.0 * s * s + 120.0 * s * s * s;
        let p0 = 1.0 + self.c * x * x;
        let p1 = 2.0 * self.c * x;
        let p2 = 2.0 * self.c;
        [
            p0 * s0,
            p0 * s1 + p1 * s0,
            p0 * s2 + 2.0 * p1 * s1 + p2 * s0,
            p0 * s3 + 3.0 * p1 * s2 + 3.0 * p2 * s1,
            p0 * s4 + 4.0 * p1 * s3 + 6.0 * p2 * s2,
        ]
    }
}

impl Pes for BroadSech {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 1);
        assert_eq!(xs.len(), n_geom);
        let jets: Vec<[f64; 5]> = xs.iter().map(|&x| self.local(x)).collect();
        PesDeriv {
            energy: jets.iter().map(|j| j[0]).collect(),
            gradient: (deriv >= 1).then(|| jets.iter().map(|j| j[1]).collect()),
            hessian: None,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != 1 || v.len() != 1 {
            return Err(SiError::value("BroadSech directional-product length"));
        }
        let j = self.local(x[0]);
        Ok(DirectionalProduct {
            value: vec![j[2] * v[0]],
            cubic: vec![j[3] * v[0] * v[0]],
            quartic: vec![j[4] * v[0] * v[0] * v[0]],
            ops: 24,
            scale: j[2].abs().max(j[3].abs()).max(j[4].abs()).max(1.0),
        })
    }
}

/// Algebraic-wing Lorentzian-squared barrier `V(x) = (1 + x²)⁻²`.
/// Unlike exponential (`sech²`) or entire (`exp(-x²)`) barriers, its wings
/// decay algebraically as `x⁻⁴` with poles at `x = ±i`. At `x = 0`:
/// `V(0) = 1`, `V''(0) = -4`, `V''''(0) = +72`.
#[derive(Clone)]
struct Lorentz2;

impl Lorentz2 {
    fn local(x: f64) -> [f64; 5] {
        let x2 = x * x;
        let u = 1.0 / (1.0 + x2);
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u2 * u2;
        let u5 = u4 * u;
        let u6 = u3 * u3;
        [
            u2,
            -4.0 * x * u3,
            24.0 * x2 * u4 - 4.0 * u3,
            72.0 * x * u4 - 192.0 * x * x2 * u5,
            72.0 * u4 - 1152.0 * x2 * u5 + 1920.0 * x2 * x2 * u6,
        ]
    }
}

impl Pes for Lorentz2 {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 1);
        assert_eq!(xs.len(), n_geom);
        let jets: Vec<[f64; 5]> = xs.iter().map(|&x| Lorentz2::local(x)).collect();
        PesDeriv {
            energy: jets.iter().map(|j| j[0]).collect(),
            gradient: (deriv >= 1).then(|| jets.iter().map(|j| j[1]).collect()),
            hessian: None,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != 1 || v.len() != 1 {
            return Err(SiError::value("Lorentz2 directional-product length"));
        }
        let j = Lorentz2::local(x[0]);
        Ok(DirectionalProduct {
            value: vec![j[2] * v[0]],
            cubic: vec![j[3] * v[0] * v[0]],
            quartic: vec![j[4] * v[0] * v[0] * v[0]],
            ops: 20,
            scale: j[2].abs().max(j[3].abs()).max(j[4].abs()).max(1.0),
        })
    }
}

fn pct(gap: f64) -> f64 {
    100.0 * rgsafemath_core::expm1_certified(gap)
}

fn bell_ln_kappa(rho: f64) -> Option<f64> {
    if rho > 0.0 && rho < 0.9999 {
        let th = PI * rho;
        Some(rgsafemath_core::ln_certified(
            th / rgsafemath_core::sin_certified(th),
        ))
    } else {
        None
    }
}

fn family_line(name: &str, family: &DunhamFamily) {
    let spread = family
        .samples
        .iter()
        .fold(0.0_f64, |a, s| a.max(s.energy_spread));
    println!(
        "{name}.family beta_c={:.10e} beta_max={:.10e} nodes={} skipped={:?} forces={} hvps={} max_energy_spread={:.3e}",
        family.beta_c,
        family.beta_max,
        family.samples.len(),
        family.skipped,
        family.forces,
        family.hvps,
        spread
    );
    // One line per orbit, so the period-energy relation can be inverted
    // outside this binary.
    for s in &family.samples {
        println!(
            "{name}.orbit node={} beta={:.12e} energy={:.12e} w0={:.12e} f={:.12e} h={:.12e}",
            s.node, s.beta, s.energy, s.w0, s.f, s.h
        );
    }
}

/// `ln κ` of the barrier the family inverts to, one line per period.
fn inversion_lines(name: &str, family: &DunhamFamily, reaction: Option<f64>, betas: &[(f64, f64)]) {
    barrier_lines(name, "inv", family.inverted_barrier(reaction), betas);
}

/// The same for a barrier already built, under the line tag `tag`.
fn barrier_lines(
    name: &str,
    tag: &str,
    barrier: Result<spectral_instanton::InvertedBarrier, SiError>,
    betas: &[(f64, f64)],
) {
    let barrier = match barrier {
        Ok(b) => b,
        Err(e) => {
            println!("{name}.{tag}-error {e:?}");
            return;
        }
    };
    let (jl, jr) = barrier.join_heights();
    println!(
        "{name}.{tag}-barrier v_top={:.8e} v_left={:.8e} v_right={:.8e} depth={:.6e} asymmetry={:.4} join_left={:.3e} join_right={:.3e} rational={:?}",
        barrier.v_top, barrier.v_left, barrier.v_right, barrier.depth, barrier.asymmetry, jl, jr, barrier.rational
    );
    for &(label, beta) in betas {
        match barrier.ln_kappa(beta) {
            Ok(r) => println!(
                "{name}.{tag} x={label:.4} beta={beta:.10e} ln_kappa={:.8} bar={:.1e}",
                r.ln_kappa, r.bar
            ),
            Err(e) => println!("{name}.{tag}-error x={label:.4} {e:?}"),
        }
    }
}

fn factor_line(name: &str, f: &DunhamFactor) {
    println!(
        "{name}.factor beta={:.10e} ln_g={} factor_bar={:.2e} flux_bar={:.2e} w2_top={:.6e} tail={:.2e}",
        f.beta,
        f.log_g.map_or("none".into(), |g| format!("{g:+.8e}")),
        f.factor_bar,
        f.flux_bar,
        f.w2_top,
        f.tail,
    );
}

#[cfg(feature = "capnp-wire")]
#[allow(clippy::too_many_arguments)]
fn push_capnp_row(
    rows: &mut Vec<GoswamiFactorRowData>,
    system: &str,
    alpha: f64,
    rho: f64,
    temperature_k: f64,
    exact: f64,
    bell: Option<f64>,
    inst: Option<f64>,
    kemble: f64,
    goswami: f64,
    lin_voros: f64,
    dynamic_flux: f64,
    ln_g: Option<f64>,
    ln_g_lin: Option<f64>,
    ln_g_dyn: Option<f64>,
    ln_base: f64,
    dyn_est: Option<&spectral_instanton::LaplaceQuadEstimate>,
) {
    rows.push(GoswamiFactorRowData {
        system: system.to_string(),
        alpha,
        rho,
        temperature_k,
        ln_kappa_exact: exact,
        instanton_rel_err: inst.map_or(f64::NAN, |v| pct(v - exact)),
        instanton_refused: inst.is_none(),
        kemble_rel_err: if exact.is_finite() && kemble.is_finite() {
            pct(kemble - exact)
        } else {
            f64::NAN
        },
        goswami_rel_err: if exact.is_finite() && goswami.is_finite() {
            pct(goswami - exact)
        } else {
            f64::NAN
        },
        goswami_lin_voros_rel_err: if exact.is_finite() && lin_voros.is_finite() {
            pct(lin_voros - exact)
        } else {
            f64::NAN
        },
        goswami_dynamic_rel_err: if exact.is_finite() && dynamic_flux.is_finite() {
            pct(dynamic_flux - exact)
        } else {
            f64::NAN
        },
        bell_rel_err: bell.map_or(f64::NAN, |v| pct(v - exact)),
        ln_g: ln_g.unwrap_or(f64::NAN),
        ln_g_lin_voros: ln_g_lin.unwrap_or(f64::NAN),
        ln_g_dynamic: ln_g_dyn.unwrap_or(f64::NAN),
        ln_kappa_base: ln_base,
        ln_z_laplace: dyn_est.map_or(f64::NAN, |d| d.log_z_laplace),
        ln_c_dynamic: dyn_est.map_or(f64::NAN, |d| d.log_c_dynamic),
        ln_c_psis: dyn_est.map_or(f64::NAN, |d| d.log_c_psis),
        ln_c_bridge: dyn_est.map_or(f64::NAN, |d| d.log_c_bridge),
        psis_k_hat: dyn_est.map_or(f64::NAN, |d| d.psis_k_hat),
        psis_ess: dyn_est.map_or(f64::NAN, |d| d.psis_ess),
        bridge_rrmse: dyn_est.map_or(f64::NAN, |d| d.bridge_rrmse),
        energy_map: dyn_est.map_or(f64::NAN, |d| d.mode.first().copied().unwrap_or(f64::NAN)),
        energy_skewness: dyn_est.map_or(f64::NAN, |d| {
            d.posterior_skewness.first().copied().unwrap_or(f64::NAN)
        }),
        dynamic_tier: dyn_est.map_or_else(String::new, |d| d.tier.as_str().to_string()),
    });
}

fn eckart(
    #[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>,
) -> Result<(), SiError> {
    let tc = 300.0;
    for opacity in [6.0, 12.0] {
        let barrier = Eckart::from_opacity(opacity, tc)?;
        let x_ts = [0.0];
        let masses = [barrier.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: barrier.barrier,
            molecule: false,
            periodic: false,
        };
        let beta_c = 1.0 / (KB_DEFAULT * tc);
        let mut pes = barrier.clone();
        let family = dunham_family(&mut pes, &system, 4.0 * 6.0 * beta_c, INTERVALS)?
            .with_energy_floor(-barrier.barrier);
        let name = format!("eckart.a{opacity}");
        family_line(&name, &family);
        for rho in RHOS_ECKART {
            let temperature = tc / rho;
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let exact = exact_eckart_rate(&barrier, temperature)?.log_kappa;
            let f = family.factor(beta)?;
            factor_line(&name, &f);
            let inst = if rho > 1.0 {
                cold_eckart_rate(&barrier, temperature)
                    .ok()
                    .map(|r| r.log_kappa)
            } else {
                None
            };
            let bell = bell_ln_kappa(rho);
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "eckart",
                opacity,
                rho,
                temperature,
                exact,
                bell,
                inst,
                f.log_kemble,
                f.log_flux,
                f64::NAN,
                f.log_flux_dynamic,
                f.log_g,
                None,
                f.log_g_dynamic,
                inst.unwrap_or(f64::NAN),
                Some(&f.dynamic),
            );
            println!(
                "{name}.row rho={rho:.4} exact={exact:.8} bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}% khat={:.3} tier={}",
                bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact))),
                inst.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact))),
                pct(f.log_kemble - exact),
                pct(f.log_flux - exact),
                pct(f.log_flux_dynamic - exact),
                f.dynamic.psis_k_hat,
                f.dynamic.tier.as_str(),
            );
        }
    }
    Ok(())
}

fn asym_eckart(
    #[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>,
) -> Result<(), SiError> {
    for (label, asym_ratio) in [("asym-eckart-0.5", -0.5_f64), ("asym-eckart-1.0", -1.0_f64)] {
        for opacity in [6.0, 12.0] {
            let mut probe = AsymmetricEckart {
                barrier: 1.0,
                asymptote: asym_ratio,
                width: 1.0,
                mass: 1.0,
            };
            let (x_top, v_top) = probe.top()?;
            let curv = -probe.directional(&[x_top], &[1.0])?.value[0];
            let mass = curv * (opacity / (2.0 * PI * v_top)).powi(2);
            let mut barrier = AsymmetricEckart {
                barrier: 1.0,
                asymptote: asym_ratio,
                width: 1.0,
                mass,
            };
            let x_ts = [x_top];
            let masses = [mass];
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts: v_top,
                molecule: false,
                periodic: false,
            };
            let beta_c = opacity / v_top;
            let family = dunham_family(&mut barrier, &system, 4.0 * 3.0 * beta_c, INTERVALS)?
                .with_energy_floor(-v_top);
            let name = format!("{label}.a{opacity}");
            family_line(&name, &family);
            let inv_betas: Vec<(f64, f64)> =
                RHOS_BARRIER.iter().map(|&r| (r, r * beta_c)).collect();
            inversion_lines(&name, &family, Some(asym_ratio), &inv_betas);

            // Cross-check analytical exact_asymmetric_eckart_ln_kappa vs Riccati scattering at rho = 1.2
            let b_chk = 1.2 * beta_c;
            let exact_ana = exact_asymmetric_eckart_ln_kappa(&barrier, b_chk)?;
            let pot_fn = |x: f64| {
                let mut p = barrier.clone();
                p.evaluate(&[x], 1, 1, 0).energy[0]
            };
            // Below the reactant threshold the product side has no orbit;
            // here it follows the barrier itself, as a downhill path would.
            let root_mass = mass.sqrt();
            let path = |s: f64| pot_fn(x_top + s / root_mass);
            barrier_lines(
                &name,
                "inv-path",
                family
                    .inverted_barrier(Some(asym_ratio))
                    .and_then(|b| b.with_low_side_profile(&path, 14.0 * root_mass)),
                &inv_betas,
            );
            let exact_scat =
                converged_1d_scattering(&pot_fn, mass, b_chk, 0.0, asym_ratio, v_top, 12.0)?;
            println!(
                "{name}.xcheck rho=1.2 analytic={exact_ana:.10} riccati={:.10} diff={:.2e} bar={:.2e}",
                exact_scat.ln_kappa,
                (exact_ana - exact_scat.ln_kappa).abs(),
                exact_scat.bar
            );
            assert!(
                (exact_ana - exact_scat.ln_kappa).abs() < 1e-4,
                "{name} analytical vs Riccati mismatch"
            );

            for rho in RHOS_BARRIER {
                let beta = rho * beta_c;
                let exact = exact_asymmetric_eckart_ln_kappa(&barrier, beta)?;
                let f = family.factor(beta)?;
                let bell = bell_ln_kappa(rho);
                #[cfg(feature = "capnp-wire")]
                push_capnp_row(
                    rows,
                    label,
                    opacity,
                    rho,
                    0.0,
                    exact,
                    bell,
                    f.log_steepest,
                    f.log_kemble,
                    f.log_flux,
                    f64::NAN,
                    f.log_flux_dynamic,
                    f.log_g,
                    None,
                    f.log_g_dynamic,
                    f.log_steepest.unwrap_or(f64::NAN),
                    Some(&f.dynamic),
                );
                println!(
                    "{name}.row rho={rho:.4} exact={exact:.8} bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}% khat={:.3} tier={}",
                    bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact))),
                    f.log_steepest.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact))),
                    pct(f.log_kemble - exact),
                    pct(f.log_flux - exact),
                        pct(f.log_flux_dynamic - exact),
                    f.dynamic.psis_k_hat,
                    f.dynamic.tier.as_str(),
                );
            }
        }
    }
    Ok(())
}

fn gaussian(
    #[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>,
) -> Result<(), SiError> {
    for opacity in [6.0, 12.0] {
        let mass = (opacity / PI).powi(2) / 2.0;
        let x_ts = [0.0];
        let masses = [mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let beta_c = opacity;
        let mut pes = Gaussian;
        let family = dunham_family(&mut pes, &system, 4.0 * 3.0 * beta_c, INTERVALS)?
            .with_energy_floor(-1.0);
        let name = format!("gaussian.a{opacity}");
        family_line(&name, &family);
        let inv_betas: Vec<(f64, f64)> = RHOS_BARRIER.iter().map(|&r| (r, r * beta_c)).collect();
        inversion_lines(&name, &family, Some(0.0), &inv_betas);
        let pot_fn = |x: f64| rgsafemath_core::exp_certified(-x * x);
        for rho in RHOS_BARRIER {
            let beta = rho * beta_c;
            let scat = converged_1d_scattering(&pot_fn, mass, beta, 0.0, 0.0, 1.0, 8.0)?;
            let exact = scat.ln_kappa;
            let f = family.factor(beta)?;
            let bell = bell_ln_kappa(rho);
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "gaussian",
                opacity,
                rho,
                0.0,
                exact,
                bell,
                f.log_steepest,
                f.log_kemble,
                f.log_flux,
                f64::NAN,
                f.log_flux_dynamic,
                f.log_g,
                None,
                f.log_g_dynamic,
                f.log_steepest.unwrap_or(f64::NAN),
                Some(&f.dynamic),
            );
            println!(
                "{name}.row rho={rho:.4} exact={exact:.8} (bar={:.1e}) bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}% khat={:.3} tier={}",
                scat.bar,
                bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact))),
                f.log_steepest.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact))),
                pct(f.log_kemble - exact),
                pct(f.log_flux - exact),
                pct(f.log_flux_dynamic - exact),
                f.dynamic.psis_k_hat,
                f.dynamic.tier.as_str(),
            );
        }
    }
    Ok(())
}

fn broad_sech(
    #[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>,
) -> Result<(), SiError> {
    let c = 0.5;
    for opacity in [8.0, 12.0] {
        // V(0)=1, |V''(0)|=1 => omega_b = 1/sqrt(m), beta_c = 2*pi*sqrt(m) = opacity
        let mass = (opacity / (2.0 * PI)).powi(2);
        let x_ts = [0.0];
        let masses = [mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let beta_c = opacity;
        let mut pes = BroadSech { c };
        let family = dunham_family(&mut pes, &system, 2.0 * 3.0 * beta_c, INTERVALS)?
            .with_energy_floor(-1.0);
        let name = format!("broad-sech.a{opacity}");
        family_line(&name, &family);
        let inv_betas: Vec<(f64, f64)> = RHOS_BARRIER.iter().map(|&r| (r, r * beta_c)).collect();
        inversion_lines(&name, &family, Some(0.0), &inv_betas);
        let pot_fn = |x: f64| {
            let ch = rgsafemath_core::cosh_certified(x);
            (1.0 + c * x * x) / (ch * ch)
        };
        for rho in RHOS_BARRIER {
            let beta = rho * beta_c;
            let scat = converged_1d_scattering(&pot_fn, mass, beta, 0.0, 0.0, 1.0, 12.0)?;
            let exact = scat.ln_kappa;
            let f = family.factor(beta)?;
            let bell = bell_ln_kappa(rho);
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "broad-sech",
                opacity,
                rho,
                0.0,
                exact,
                bell,
                f.log_steepest,
                f.log_kemble,
                f.log_flux,
                f64::NAN,
                f.log_flux_dynamic,
                f.log_g,
                None,
                f.log_g_dynamic,
                f.log_steepest.unwrap_or(f64::NAN),
                Some(&f.dynamic),
            );
            println!(
                "{name}.row rho={rho:.4} exact={exact:.8} (bar={:.1e}) bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}% khat={:.3} tier={}",
                scat.bar,
                bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact))),
                f.log_steepest.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact))),
                pct(f.log_kemble - exact),
                pct(f.log_flux - exact),
                pct(f.log_flux_dynamic - exact),
                f.dynamic.psis_k_hat,
                f.dynamic.tier.as_str(),
            );
        }
    }
    Ok(())
}

fn lorentz2(
    #[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>,
) -> Result<(), SiError> {
    for opacity in [8.0, 12.0] {
        // V(0)=1, |V''(0)|=4 => omega_b = 2/sqrt(m), beta_c = pi*sqrt(m) = opacity
        let mass = (opacity / PI).powi(2);
        let x_ts = [0.0];
        let masses = [mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let beta_c = opacity;
        let mut pes = Lorentz2;
        let family = dunham_family(&mut pes, &system, 2.5 * 3.0 * beta_c, INTERVALS)?
            .with_energy_floor(-1.0);
        let name = format!("lorentz2.a{opacity}");
        family_line(&name, &family);
        let inv_betas: Vec<(f64, f64)> = RHOS_BARRIER.iter().map(|&r| (r, r * beta_c)).collect();
        inversion_lines(&name, &family, Some(0.0), &inv_betas);
        let pot_fn = |x: f64| 1.0 / (1.0 + x * x).powi(2);
        for rho in RHOS_BARRIER {
            let beta = rho * beta_c;
            let scat = converged_1d_scattering(&pot_fn, mass, beta, 0.0, 0.0, 1.0, 14.0)?;
            let exact = scat.ln_kappa;
            let f = family.factor(beta)?;
            let bell = bell_ln_kappa(rho);
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "lorentz2",
                opacity,
                rho,
                0.0,
                exact,
                bell,
                f.log_steepest,
                f.log_kemble,
                f.log_flux,
                f64::NAN,
                f.log_flux_dynamic,
                f.log_g,
                None,
                f.log_g_dynamic,
                f.log_steepest.unwrap_or(f64::NAN),
                Some(&f.dynamic),
            );
            println!(
                "{name}.row rho={rho:.4} exact={exact:.8} (bar={:.1e}) bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}% khat={:.3} tier={}",
                scat.bar,
                bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact))),
                f.log_steepest.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact))),
                pct(f.log_kemble - exact),
                pct(f.log_flux - exact),
                pct(f.log_flux_dynamic - exact),
                f.dynamic.psis_k_hat,
                f.dynamic.tier.as_str(),
            );
        }
    }
    Ok(())
}

fn kie_dual_crossover(
    #[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>,
) -> Result<(), SiError> {
    let alpha_h = 8.0;
    let alpha_d = alpha_h * 2.0_f64.sqrt();
    let tc_h = 300.0;

    // 1. Symmetric Eckart H/D KIE across Tc(D)=212.1K .. Tc(H)=300.0K
    {
        let bh = Eckart::from_opacity(alpha_h, tc_h)?;
        let bd = Eckart {
            mass: 2.0 * bh.mass,
            ..bh
        };
        let bc_h = 1.0 / (KB_DEFAULT * tc_h);
        let sh = ColdSystem {
            masses: &[bh.mass],
            x_ts: &[0.0],
            e_ts: bh.barrier,
            molecule: false,
            periodic: false,
        };
        let sd = ColdSystem {
            masses: &[bd.mass],
            x_ts: &[0.0],
            e_ts: bd.barrier,
            molecule: false,
            periodic: false,
        };
        let mut ph = bh.clone();
        let mut pd = bd.clone();
        let fh =
            dunham_family(&mut ph, &sh, 10.0 * bc_h, INTERVALS)?.with_energy_floor(-bh.barrier);
        let fd =
            dunham_family(&mut pd, &sd, 10.0 * bc_h, INTERVALS)?.with_energy_floor(-bd.barrier);
        for tr in KIE_T_RATIOS {
            let temp = tc_h * tr;
            let beta = 1.0 / (KB_DEFAULT * temp);
            let rho_h = 1.0 / tr;
            let rho_d = rho_h / 2.0_f64.sqrt();
            let ex_h = exact_eckart_rate(&bh, temp)?.log_kappa;
            let ex_d = exact_eckart_rate(&bd, temp)?.log_kappa;
            let exact_ln_kie = ex_h - ex_d;
            let r_h = fh.factor(beta)?;
            let r_d = fd.factor(beta)?;
            let bell = match (bell_ln_kappa(rho_h), bell_ln_kappa(rho_d)) {
                (Some(a), Some(b)) => Some(a - b),
                _ => None,
            };
            let inst = match (r_h.log_steepest, r_d.log_steepest) {
                (Some(a), Some(b)) => Some(a - b),
                _ => None,
            };
            let kemble = r_h.log_kemble - r_d.log_kemble;
            let g_kie = r_h.log_flux - r_d.log_flux;
            #[cfg(feature = "capnp-wire")]
            let g_lin = f64::NAN;
            let g_dyn = r_h.log_flux_dynamic - r_d.log_flux_dynamic;
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "kie-eckart",
                alpha_h,
                rho_h,
                temp,
                exact_ln_kie,
                bell,
                inst,
                kemble,
                g_kie,
                g_lin,
                g_dyn,
                None,
                None,
                None,
                rgsafemath_core::exp_certified(exact_ln_kie),
                Some(&r_h.dynamic),
            );
            println!(
                "kie-eckart T/TcH={tr:.2} KIE_exact={:.4} bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}%",
                rgsafemath_core::exp_certified(exact_ln_kie),
                bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact_ln_kie))),
                inst.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact_ln_kie))),
                pct(kemble - exact_ln_kie),
                pct(g_kie - exact_ln_kie),
                pct(g_dyn - exact_ln_kie),
            );
        }
    }

    // 2. Asymmetric Eckart (-0.5) H/D KIE
    {
        let asym = -0.5;
        let mut probe = AsymmetricEckart {
            barrier: 1.0,
            asymptote: asym,
            width: 1.0,
            mass: 1.0,
        };
        let (x_top, v_top) = probe.top()?;
        let curv = -probe.directional(&[x_top], &[1.0])?.value[0];
        let m_h = curv * (alpha_h / (2.0 * PI * v_top)).powi(2);
        let mut bh = AsymmetricEckart {
            barrier: 1.0,
            asymptote: asym,
            width: 1.0,
            mass: m_h,
        };
        let mut bd = AsymmetricEckart {
            mass: 2.0 * m_h,
            ..bh.clone()
        };
        let bc_h = alpha_h / v_top;
        let sh = ColdSystem {
            masses: &[m_h],
            x_ts: &[x_top],
            e_ts: v_top,
            molecule: false,
            periodic: false,
        };
        let sd = ColdSystem {
            masses: &[2.0 * m_h],
            x_ts: &[x_top],
            e_ts: v_top,
            molecule: false,
            periodic: false,
        };
        let fh = dunham_family(&mut bh, &sh, 10.0 * bc_h, INTERVALS)?.with_energy_floor(-v_top);
        let fd = dunham_family(&mut bd, &sd, 10.0 * bc_h, INTERVALS)?.with_energy_floor(-v_top);
        for tr in KIE_T_RATIOS {
            let beta = bc_h / tr;
            let rho_h = 1.0 / tr;
            let rho_d = rho_h / 2.0_f64.sqrt();
            let ex_h = exact_asymmetric_eckart_ln_kappa(&bh, beta)?;
            let ex_d = exact_asymmetric_eckart_ln_kappa(&bd, beta)?;
            let exact_ln_kie = ex_h - ex_d;
            let r_h = fh.factor(beta)?;
            let r_d = fd.factor(beta)?;
            let bell = match (bell_ln_kappa(rho_h), bell_ln_kappa(rho_d)) {
                (Some(a), Some(b)) => Some(a - b),
                _ => None,
            };
            let inst = match (r_h.log_steepest, r_d.log_steepest) {
                (Some(a), Some(b)) => Some(a - b),
                _ => None,
            };
            let kemble = r_h.log_kemble - r_d.log_kemble;
            let g_kie = r_h.log_flux - r_d.log_flux;
            #[cfg(feature = "capnp-wire")]
            let g_lin = f64::NAN;
            let g_dyn = r_h.log_flux_dynamic - r_d.log_flux_dynamic;
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "kie-asym-eckart",
                alpha_h,
                rho_h,
                tc_h * tr,
                exact_ln_kie,
                bell,
                inst,
                kemble,
                g_kie,
                g_lin,
                g_dyn,
                None,
                None,
                None,
                rgsafemath_core::exp_certified(exact_ln_kie),
                Some(&r_h.dynamic),
            );
            println!(
                "kie-asym-eckart T/TcH={tr:.2} KIE_exact={:.4} bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}%",
                rgsafemath_core::exp_certified(exact_ln_kie),
                bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact_ln_kie))),
                inst.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact_ln_kie))),
                pct(kemble - exact_ln_kie),
                pct(g_kie - exact_ln_kie),
                pct(g_dyn - exact_ln_kie),
            );
        }
    }

    // 3. Non-Eckart Gaussian H/D KIE
    {
        let m_h = (alpha_h / PI).powi(2) / 2.0;
        let m_d = (alpha_d / PI).powi(2) / 2.0;
        let bc_h = alpha_h;
        let sh = ColdSystem {
            masses: &[m_h],
            x_ts: &[0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let sd = ColdSystem {
            masses: &[m_d],
            x_ts: &[0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let mut ph = Gaussian;
        let mut pd = Gaussian;
        let fh = dunham_family(&mut ph, &sh, 6.0 * bc_h, INTERVALS)?.with_energy_floor(-1.0);
        let fd = dunham_family(&mut pd, &sd, 6.0 * bc_h, INTERVALS)?.with_energy_floor(-1.0);
        let pot_fn = |x: f64| rgsafemath_core::exp_certified(-x * x);
        for tr in KIE_T_RATIOS {
            let beta = bc_h / tr;
            let rho_h = 1.0 / tr;
            let rho_d = rho_h / 2.0_f64.sqrt();
            let ex_h = converged_1d_scattering(&pot_fn, m_h, beta, 0.0, 0.0, 1.0, 8.0)?.ln_kappa;
            let ex_d = converged_1d_scattering(&pot_fn, m_d, beta, 0.0, 0.0, 1.0, 8.0)?.ln_kappa;
            let exact_ln_kie = ex_h - ex_d;
            let r_h = fh.factor(beta)?;
            let r_d = fd.factor(beta)?;
            let bell = match (bell_ln_kappa(rho_h), bell_ln_kappa(rho_d)) {
                (Some(a), Some(b)) => Some(a - b),
                _ => None,
            };
            let inst = match (r_h.log_steepest, r_d.log_steepest) {
                (Some(a), Some(b)) => Some(a - b),
                _ => None,
            };
            let kemble = r_h.log_kemble - r_d.log_kemble;
            let g_kie = r_h.log_flux - r_d.log_flux;
            #[cfg(feature = "capnp-wire")]
            let g_lin = f64::NAN;
            let g_dyn = r_h.log_flux_dynamic - r_d.log_flux_dynamic;
            #[cfg(feature = "capnp-wire")]
            push_capnp_row(
                rows,
                "kie-gaussian",
                alpha_h,
                rho_h,
                tc_h * tr,
                exact_ln_kie,
                bell,
                inst,
                kemble,
                g_kie,
                g_lin,
                g_dyn,
                None,
                None,
                None,
                rgsafemath_core::exp_certified(exact_ln_kie),
                Some(&r_h.dynamic),
            );
            println!(
                "kie-gaussian T/TcH={tr:.2} KIE_exact={:.4} bell={} inst={} kemble={:+.3}% G={:+.3}% G_dyn={:+.3}%",
                rgsafemath_core::exp_certified(exact_ln_kie),
                bell.map_or("div".into(), |v| format!("{:+.3}%", pct(v - exact_ln_kie))),
                inst.map_or("refused".into(), |v| format!("{:+.3}%", pct(v - exact_ln_kie))),
                pct(kemble - exact_ln_kie),
                pct(g_kie - exact_ln_kie),
                pct(g_dyn - exact_ln_kie),
            );
        }
    }
    Ok(())
}

fn proton(
    #[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>,
) -> Result<(), SiError> {
    let temps = [100.0, 125.0, 150.0, 175.0, 200.0, 250.0, 300.0];
    let masses = coupled_masses();
    let mut pes = CoupledWell::new(1.0);
    let saddle = [0.0, 0.0];
    let e_ts = pes.evaluate(&saddle, 1, 2, 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &saddle,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let beta_low = 1.0 / (KB_DEFAULT * pre_codata_kelvin(100.0));
    let family =
        dunham_family(&mut pes, &system, 1.3 * beta_low, INTERVALS)?.with_energy_floor(-e_ts);
    family_line("proton", &family);
    for t in temps {
        let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(t));
        let rho = beta / family.beta_c;
        let base = if rho > 1.02 {
            cold_ln_kappa(&mut pes, &system, beta)
                .ok()
                .map(|r| r.log_kappa)
        } else {
            None
        };
        let f = family.factor(beta)?;
        factor_line("proton", &f);
        #[cfg(feature = "capnp-wire")]
        let bell = bell_ln_kappa(rho);
        #[cfg(feature = "capnp-wire")]
        push_capnp_row(
            rows,
            "proton-2d",
            family.beta_c * e_ts,
            rho,
            t,
            f64::NAN,
            bell,
            f.log_steepest,
            f.log_kemble,
            f.log_flux,
            f64::NAN,
            f.log_flux_dynamic,
            f.log_g,
            None,
            f.log_g_dynamic,
            base.unwrap_or(f64::NAN),
            Some(&f.dynamic),
        );
        println!(
            "proton.row T={t:.1} rho={rho:.4} base={} ln_g={} ln_g_dyn={} log_flux={:.6} khat={:.3} tier={}",
            base.map_or("none".into(), |v| format!("{v:.6}")),
            f.log_g.map_or("none".into(), |v| format!("{v:+.5e}")),
            f.log_g_dynamic.map_or("none".into(), |v| format!("{v:+.5e}")),
            f.log_flux,
            f.dynamic.psis_k_hat,
            f.dynamic.tier.as_str(),
        );
    }
    Ok(())
}

fn cbe(#[cfg(feature = "capnp-wire")] rows: &mut Vec<GoswamiFactorRowData>) -> Result<(), SiError> {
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
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };
    let temperatures = [
        200.0, 225.0, 250.0, 275.0, 300.0, 320.0, 330.0, 340.7, 351.0, 382.0, 460.0,
    ];
    let beta_low = 1.0 / (KB_DEFAULT * pre_codata_kelvin(200.0));
    let family = dunham_family(&mut pes, &system, 2.0 * beta_low, INTERVALS)?;
    family_line("cbe", &family);
    let inv_betas: Vec<(f64, f64)> = temperatures
        .iter()
        .map(|&t| (t, 1.0 / (KB_DEFAULT * pre_codata_kelvin(t))))
        .collect();
    inversion_lines("cbe", &family, None, &inv_betas);
    for t in temperatures {
        let temperature = pre_codata_kelvin(t);
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let rho = beta / family.beta_c;
        let base = if rho > 1.02 {
            spectral_kappa(&mut pes, &x_ts, e_ts, temperature)
                .ok()
                .map(|r| r.log_kappa)
        } else {
            None
        };
        let f = family.factor(beta)?;
        factor_line("cbe", &f);
        let bell = bell_ln_kappa(rho);
        #[cfg(feature = "capnp-wire")]
        push_capnp_row(
            rows,
            "cbe-18dof",
            family.beta_c * e_ts,
            rho,
            t,
            f64::NAN,
            bell,
            f.log_steepest,
            f.log_kemble,
            f.log_flux,
            f64::NAN,
            f.log_flux_dynamic,
            f.log_g,
            None,
            f.log_g_dynamic,
            base.unwrap_or(f64::NAN),
            Some(&f.dynamic),
        );
        println!(
            "cbe.row T={t:.1} rho={rho:.4} base={} bell={} inst_1d={} log_flux={:.6} log_flux_dyn={:.6} ln_g={} ln_g_dyn={} khat={:.3} tier={}",
            base.map_or("none".into(), |v| format!("{v:.6}")),
            bell.map_or("div".into(), |v| format!("{v:.6}")),
            f.log_steepest.map_or("refused".into(), |v| format!("{v:.6}")),
            f.log_flux,
            f.log_flux_dynamic,
            f.log_g.map_or("none".into(), |v| format!("{v:+.5e}")),
            f.log_g_dynamic.map_or("none".into(), |v| format!("{v:+.5e}")),
            f.dynamic.psis_k_hat,
            f.dynamic.tier.as_str(),
        );
    }
    Ok(())
}

fn main() -> Result<(), SiError> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--out-capnp"],
        switches: &[],
        positional: true,
    });
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_capnp: Option<std::path::PathBuf> = None;
    let mut args = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--out-capnp" && i + 1 < raw_args.len() {
            out_capnp = Some(std::path::PathBuf::from(&raw_args[i + 1]));
            i += 2;
        } else {
            args.push(raw_args[i].clone());
            i += 1;
        }
    }
    const FAMILIES: [&str; 8] = [
        "eckart",
        "asym-eckart",
        "gaussian",
        "broad-sech",
        "lorentz2",
        "kie",
        "proton",
        "cbe",
    ];
    if let Some(unknown) = args.iter().find(|a| !FAMILIES.contains(&a.as_str())) {
        eprintln!(
            "si-goswami-factor: unknown family {unknown}; known families: {}",
            FAMILIES.join(" ")
        );
        std::process::exit(2);
    }
    #[cfg(feature = "capnp-wire")]
    let mut capnp_rows: Vec<GoswamiFactorRowData> = Vec::new();
    let all = args.is_empty();
    let want = |s: &str| all || args.iter().any(|a| a == s);
    if want("eckart") {
        eckart(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("asym-eckart") {
        asym_eckart(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("gaussian") {
        gaussian(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("broad-sech") {
        broad_sech(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("lorentz2") {
        lorentz2(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("kie") {
        kie_dual_crossover(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("proton") {
        proton(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if want("cbe") {
        cbe(
            #[cfg(feature = "capnp-wire")]
            &mut capnp_rows,
        )?;
    }
    if let Some(path) = out_capnp {
        #[cfg(feature = "capnp-wire")]
        {
            let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            let prov = HostProvenanceData {
                hostname,
                git_sha: option_env!("SPECTRAL_INSTANTON_GIT_SHA")
                    .unwrap_or("unknown")
                    .to_string(),
                slurm_job_id: std::env::var("SLURM_JOB_ID").unwrap_or_default(),
                slurm_partition: std::env::var("SLURM_JOB_PARTITION").unwrap_or_default(),
                stackhands_modules: std::env::var("LOADEDMODULES").unwrap_or_default(),
                ..Default::default()
            };
            write_goswami_factor_report(&path, &prov, &capnp_rows)?;
            println!(
                "Wrote packed Cap'n Proto Goswami factor report ({} rows) -> {}",
                capnp_rows.len(),
                path.display()
            );
        }
        #[cfg(not(feature = "capnp-wire"))]
        {
            let _ = path;
            return Err(SiError::runtime(
                "--out-capnp requires building with --features capnp-wire (or --features hpc)",
            ));
        }
    }
    Ok(())
}
