//! Leading-order matched thermal transform of H + CH₄ on the CBE surface.
//!
//! The barrier-top side is the saddle normal form from step-extrapolated
//! differences of exact Hessian-vector products; the deep side is the
//! bounce-orbit family, each orbit with its Hill-determinant instanton
//! factor. Every line is `key value` pairs for the record scripts.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use spectral_instanton::{
    cbe_masses, dunham_family, matched_leading, pes_normal_form, pre_codata_kelvin, spectral_kappa,
    CbePes, ColdSystem, FamilyNode, LeadingPrimitive, Pes, SiError, KB_DEFAULT,
};

const INTERVALS: usize = 24;
const PANELS: usize = 400;

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<(), SiError> {
    let step: f64 = argument("--step")
        .map(|s| {
            s.parse()
                .map_err(|_| SiError::value("--step must be a number"))
        })
        .transpose()?
        .unwrap_or(0.05);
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

    let nf = pes_normal_form(&mut pes, &system, step)?;
    let c = nf.crossover();
    println!(
        "nf lambda={:.12e} c={:.12e} step={step} cubic_gap={:.3e} quartic_gap={:.3e} products={} cubic_detuning={:.3e}",
        nf.lambda, c, nf.cubic_gap, nf.quartic_gap, nf.products, nf.cubic_detuning
    );
    println!(
        "nf omegas={}",
        nf.omegas
            .iter()
            .map(|w| format!("{w:.10e}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    println!(
        "nf A={:.10e} B={} D={:.10e} D_W={:.10e} action_curvature={:.10e}",
        nf.form.a,
        nf.form
            .b
            .iter()
            .map(|v| format!("{v:.6e}"))
            .collect::<Vec<_>>()
            .join(","),
        nf.form.d,
        nf.form.d_weyl,
        nf.action_curvature()
    );

    let beta_low = 1.0 / (KB_DEFAULT * pre_codata_kelvin(200.0));
    let family = dunham_family(&mut pes, &system, 2.0 * beta_low, INTERVALS)?;
    println!(
        "family beta_c={:.12e} nodes={} skipped={:?} forces={} hvps={}",
        family.beta_c,
        family.samples.len(),
        family.skipped,
        family.forces,
        family.hvps
    );
    let mut nodes = Vec::new();
    for sample in &family.samples {
        if !(sample.energy < 0.0) {
            continue;
        }
        let temperature = 1.0 / (KB_DEFAULT * sample.beta);
        match spectral_kappa(&mut pes, &x_ts, e_ts, temperature) {
            Ok(factor) => {
                println!(
                    "node depth={:.12e} period={:.12e} w0={:.12e} log_kappa={:.12e} action={:.12e} bar={:.3e}",
                    -sample.energy,
                    sample.beta,
                    sample.w0,
                    factor.log_kappa,
                    factor.action,
                    factor.bar
                );
                nodes.push(FamilyNode {
                    depth: -sample.energy,
                    period: sample.beta,
                    log_kappa: factor.log_kappa,
                    action: factor.action,
                });
            }
            Err(error) => println!(
                "node depth={:.12e} period={:.12e} refused={error}",
                -sample.energy, sample.beta
            ),
        }
    }
    let primitive = LeadingPrimitive::new(c, &nodes)?;
    for ((d, ln_a), gap) in primitive
        .node_log_amplitude
        .iter()
        .zip(&primitive.action_gaps)
    {
        println!("amplitude depth={d:.12e} ln_a={ln_a:.12e} action_gap={gap:.3e}");
    }
    let (_, slope0, _) = primitive.period.eval(0.0);
    let first = &primitive.node_log_amplitude;
    let extrapolated = if first.len() >= 3 {
        let (x0, y0) = first[0];
        let (x1, y1) = first[1];
        let (x2, y2) = first[2];
        y0 * x1 * x2 / ((x0 - x1) * (x0 - x2))
            + y1 * x0 * x2 / ((x1 - x0) * (x1 - x2))
            + y2 * x0 * x1 / ((x2 - x0) * (x2 - x1))
    } else {
        f64::NAN
    };
    println!(
        "top period_slope_family={slope0:.10e} period_slope_nf={:.10e} ln_a_extrapolated={extrapolated:.10e} depth={:.10e}",
        nf.action_curvature(),
        primitive.depth
    );

    let mut temperatures = vec![
        200.0, 225.0, 250.0, 275.0, 300.0, 320.0, 330.0, 340.7, 351.0, 382.0, 460.0,
    ];
    temperatures.extend((0..=20).map(|i| 300.0 + 4.0 * i as f64));
    temperatures.sort_by(f64::total_cmp);
    temperatures.dedup();
    for t in temperatures {
        let tau = 1.0 / (KB_DEFAULT * pre_codata_kelvin(t));
        if !(tau < 2.0 * c) {
            continue;
        }
        let m = matched_leading(c, &primitive, tau, PANELS)?;
        let fine = matched_leading(c, &primitive, tau, 2 * PANELS)?;
        let instanton = if tau > 1.02 * c {
            spectral_kappa(&mut pes, &x_ts, e_ts, pre_codata_kelvin(t))
                .ok()
                .map(|f| f.log_kappa)
        } else {
            None
        };
        // Block transform through first order above crossover, every
        // transverse occupation summed: ln κ = ln(τM) + ln(1 + K₁/K₀).
        let block = if tau < c {
            nf.thermal.thermal_ratio(tau).ok().map(|(log_k0, ratio)| {
                (
                    log_k0 - nf.log_partition(tau).unwrap_or(f64::NAN),
                    log_k0 - nf.log_partition(tau).unwrap_or(f64::NAN)
                        + rgsafemath_core::ln1p_certified(ratio),
                    ratio,
                )
            })
        } else {
            None
        };
        println!(
            "row T={t:.2} rho={:.6} ln_kappa_u={:.10e} quadrature_gap={:.3e} primitive={:.6e} boundary={:.6e} ln_kappa_inst={} block={}",
            tau / c,
            m.log_kappa,
            (fine.log_kappa - m.log_kappa).abs(),
            m.primitive,
            m.boundary,
            instanton.map_or("none".into(), |v| format!("{v:.10e}")),
            block.map_or("none".into(), |(lo, nlo, r)| format!(
                "lo={lo:.10e},nlo={nlo:.10e},k1_over_k0={r:.6e}"
            ))
        );
    }
    Ok(())
}
