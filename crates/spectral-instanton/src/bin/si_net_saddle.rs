//! Recorded symmetric-Eckart identity and typed comparison refusals.
//!
//! Prints one `key=value` line per measured quantity. The three-barrier
//! thermal scoreboard is `certify/net_saddle_scoreboard.py`. Expected typed
//! refusals are printed and are not a nonzero exit.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::cmp::Ordering;
use std::path::PathBuf;

use spectral_instanton::{
    cbe_masses, cold_ln_kappa, comparison_claim, comparison_edge, comparison_transmission,
    continuum_threshold, coupled_masses, eckart_actions, eckart_exact_transmission,
    eckart_net_rate, eckart_penetration, eckart_probability_bound, eckart_transmission,
    gaussian_actions, gaussian_fourth, phase_corrected_transmission, pre_codata_kelvin,
    semiclassical_eckart_rate, uniform_transmission, CbePes, ColdSystem, ComparisonRefusal,
    ContinuumRefusal, CoupledWell, Eckart, Entrance, Pes, SiError, StationError, KB_DEFAULT,
};

fn line(key: &str, value: impl std::fmt::Display) {
    println!("{key}={value}");
}

fn num(key: &str, value: f64) {
    println!("{key}={value:.16e}");
}

fn gt(left: f64, right: f64) -> bool {
    left.partial_cmp(&right) == Some(Ordering::Greater)
}

fn lt(left: f64, right: f64) -> bool {
    left.partial_cmp(&right) == Some(Ordering::Less)
}

fn eckart() -> Result<(), SiError> {
    let barrier = Eckart::from_opacity(12.0, 300.0)?;
    let alpha = barrier.opacity();
    let series = -(std::f64::consts::PI * std::f64::consts::PI) / (4.0 * alpha);
    let half = eckart_actions(&barrier, 0.5 * barrier.barrier)?;
    num("eckart.opacity", alpha);
    num("eckart.barrier", barrier.barrier);
    num("eckart.w2_closed", half.w2);
    num("eckart.w2_series", series);
    num("eckart.two_delta", -2.0 * half.w2);
    let mut fractions = Vec::new();
    let mut step = 1i32;
    while lt(f64::from(step) / 20.0, 4.0) {
        if step != 20 {
            fractions.push(f64::from(step) / 20.0);
        }
        step += 1;
    }
    fractions.push(2.0 / 3.0);
    let mut count = 0u64;
    let mut worst_uniform = 0.0_f64;
    let mut worst_kemble = 0.0_f64;
    let mut worst_fraction = fractions[0];
    let mut worst_bound = 0.0_f64;
    let mut inside = true;
    for fraction in fractions {
        let energy = fraction * barrier.barrier;
        let got = eckart_transmission(&barrier, energy)?;
        let exact = eckart_exact_transmission(&barrier, energy)?;
        let err_n = (got.probability - exact).abs();
        let err_k = (got.kemble - exact).abs();
        let this_inside = !gt(err_n, got.bound);
        inside &= this_inside;
        if !this_inside {
            line(
                &format!("eckart.scan.{fraction:.6e}.refused"),
                "the probability bar does not cover the uniform gap",
            );
        }
        if gt(err_n, worst_uniform) {
            worst_uniform = err_n;
            worst_fraction = fraction;
            worst_bound = got.bound;
            worst_kemble = err_k;
        }
        count += 1;
    }
    line("eckart.scan.count", count);
    num("eckart.scan.worst_fraction", worst_fraction);
    num("eckart.scan.worst_uniform", worst_uniform);
    num("eckart.scan.worst_kemble", worst_kemble);
    num("eckart.scan.worst_bound", worst_bound);
    line("eckart.scan.self_image", true);
    line(
        "eckart.scan.identity",
        "taylor remainder of sqrt(1-pi^2/(4*alpha^2))",
    );
    line("eckart.scan.inside_bound", inside);
    for fraction in [1.0e-3, 0.05, 0.25, 0.5, 2.0 / 3.0, 0.8, 0.95, 1.5, 4.0] {
        let energy = fraction * barrier.barrier;
        let pair = eckart_actions(&barrier, energy)?;
        let got = eckart_transmission(&barrier, energy)?;
        let exact = eckart_exact_transmission(&barrier, energy)?;
        let tag = format!("{fraction:.6e}");
        num(&format!("eckart.point.{tag}.w0"), pair.w0);
        num(&format!("eckart.point.{tag}.w2"), pair.w2);
        num(&format!("eckart.point.{tag}.bar"), pair.bar);
        num(&format!("eckart.point.{tag}.delta"), got.delta);
        let uniform_error = (got.probability - exact).abs();
        if gt(uniform_error, got.bound) {
            line(
                &format!("eckart.point.{tag}.uniform"),
                "refused: the bar does not cover the gap",
            );
        } else {
            num(&format!("eckart.point.{tag}.uniform"), got.probability);
        }
        num(&format!("eckart.point.{tag}.kemble"), got.kemble);
        num(&format!("eckart.point.{tag}.exact"), exact);
        num(&format!("eckart.point.{tag}.uniform_error"), uniform_error);
        num(
            &format!("eckart.point.{tag}.kemble_error"),
            (got.kemble - exact).abs(),
        );
        num(&format!("eckart.point.{tag}.bound"), got.bound);
    }
    let half_gamma = alpha - 0.5 * half.w0;
    let bound = eckart_probability_bound(alpha, half.bar, half_gamma, half.bar)?;
    num("eckart.probability_bound", bound);
    for temperature in [600.0, 450.0, 300.0, 225.0, 150.0, 100.0, 50.0, 20.0] {
        let rate = eckart_net_rate(&barrier, temperature)?;
        let uniform_gap = (rate.log_kappa - rate.exact_log_kappa).abs();
        let kemble_gap = (rate.kemble_log_kappa - rate.exact_log_kappa).abs();
        let allowance = rate.bar + rate.exact_bar;
        let this_inside = !gt(uniform_gap, allowance);
        let tag = format!("{temperature:.0}");
        if this_inside {
            num(&format!("eckart.rate.{tag}.uniform"), rate.log_kappa);
        } else {
            line(
                &format!("eckart.rate.{tag}.uniform"),
                "refused: the bar does not cover the gap",
            );
        }
        num(&format!("eckart.rate.{tag}.uniform_bar"), rate.bar);
        num(&format!("eckart.rate.{tag}.kemble"), rate.kemble_log_kappa);
        num(&format!("eckart.rate.{tag}.kemble_bar"), rate.kemble_bar);
        num(&format!("eckart.rate.{tag}.exact"), rate.exact_log_kappa);
        num(&format!("eckart.rate.{tag}.exact_bar"), rate.exact_bar);
        num(&format!("eckart.rate.{tag}.uniform_gap"), uniform_gap);
        num(&format!("eckart.rate.{tag}.kemble_gap"), kemble_gap);
        num(&format!("eckart.rate.{tag}.allowance"), allowance);
        num(&format!("eckart.rate.{tag}.w2"), rate.w2);
        num(&format!("eckart.rate.{tag}.w2_bar"), rate.w2_bar);
        num(
            &format!("eckart.rate.{tag}.truncation_bound"),
            rate.truncation_bound,
        );
        line(&format!("eckart.rate.{tag}.self_image"), true);
        line(
            &format!("eckart.rate.{tag}.identity"),
            "taylor remainder of the symmetric barrier",
        );
        line(&format!("eckart.rate.{tag}.inside_bound"), this_inside);
        let quadratic_gap = (rate.quadratic_log_kappa - rate.exact_log_kappa).abs();
        let quadratic_allowance = rate.quadratic_bar + rate.exact_bar;
        if gt(quadratic_gap, quadratic_allowance) {
            line(
                &format!("eckart.rate.{tag}.quadratic"),
                "refused: the bar does not cover the gap",
            );
        } else {
            num(
                &format!("eckart.rate.{tag}.quadratic"),
                rate.quadratic_log_kappa,
            );
        }
        num(
            &format!("eckart.rate.{tag}.quadratic_bar"),
            rate.quadratic_bar,
        );
        num(&format!("eckart.rate.{tag}.quadratic_gap"), quadratic_gap);
        num(
            &format!("eckart.rate.{tag}.quadratic_truncation"),
            rate.quadratic_truncation,
        );
        num(
            &format!("eckart.rate.{tag}.quadratic_allowance"),
            quadratic_allowance,
        );
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let reduced = beta * barrier.barrier / alpha;
        match (
            semiclassical_eckart_rate(&barrier, temperature),
            eckart_penetration(barrier.mass, barrier.width, barrier.barrier, reduced),
        ) {
            (Ok(rpi), Ok(penetration)) => {
                let corrected = rpi + penetration;
                num(&format!("eckart.rate.{tag}.rpi"), rpi);
                num(
                    &format!("eckart.rate.{tag}.rpi_gap"),
                    (rpi - rate.exact_log_kappa).abs(),
                );
                num(&format!("eckart.rate.{tag}.rpi_pc"), corrected);
                num(
                    &format!("eckart.rate.{tag}.rpi_pc_gap"),
                    (corrected - rate.exact_log_kappa).abs(),
                );
            }
            (Err(error), _) => {
                line(
                    &format!("eckart.rate.{tag}.rpi"),
                    format!("refused: {error}"),
                );
                line(
                    &format!("eckart.rate.{tag}.rpi_pc"),
                    format!("refused: {error}"),
                );
            }
            (Ok(rpi), Err(error)) => {
                num(&format!("eckart.rate.{tag}.rpi"), rpi);
                num(
                    &format!("eckart.rate.{tag}.rpi_gap"),
                    (rpi - rate.exact_log_kappa).abs(),
                );
                line(
                    &format!("eckart.rate.{tag}.rpi_pc"),
                    format!("refused: {error}"),
                );
            }
        }
    }
    let height = 4.0;
    let inflection = rgsafemath_core::exp_certified(-0.5_f64);
    let (lo, hi) = comparison_edge(0.05, 0.2, |fraction| {
        let pair = gaussian_actions(height, 1.0, fraction * height)?;
        Ok(comparison_transmission(pair.w0, pair.w2).is_ok())
    })?;
    num("gaussian.domain.edge", hi);
    let mut fractions = vec![lo, hi, 0.12, 0.197, 0.209, 0.219, 0.5, inflection, 1.2];
    if fractions.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime("a Gaussian fraction was not finite"));
    }
    fractions.sort_by(|left, right| left.total_cmp(right));
    for fraction in fractions {
        let pair = gaussian_actions(height, 1.0, fraction * height)?;
        let fourth = gaussian_fourth(height, 1.0, fraction * height)?;
        let tag = format!("{fraction:.16e}");
        num(&format!("gaussian.point.{tag}.w0"), pair.w0);
        num(&format!("gaussian.point.{tag}.w2"), pair.w2);
        num(&format!("gaussian.point.{tag}.w4"), fourth.w2);
        let plain = comparison_transmission(pair.w0, pair.w2);
        let corrected = phase_corrected_transmission(pair.w0, pair.w2, fourth.w2);
        let claimed = comparison_claim(pair.w0, pair.w2, fourth.w2, fourth.bar);
        match uniform_transmission(pair.w0, pair.w2) {
            Ok(uniform) => num(&format!("gaussian.point.{tag}.uniform"), uniform),
            Err(refusal) => line(
                &format!("gaussian.point.{tag}.uniform"),
                format!("refused: {refusal}"),
            ),
        }
        match (&plain, &corrected, &claimed) {
            (Ok(plain), Ok(corrected), Ok(claimed)) => {
                num(&format!("gaussian.point.{tag}.comparison"), *plain);
                num(&format!("gaussian.point.{tag}.corrected"), *corrected);
                num(&format!("gaussian.point.{tag}.kemble"), kemble_of(pair.w0)?);
                num(&format!("gaussian.point.{tag}.claim"), *claimed);
            }
            (Err(plain), Err(corrected), Err(claimed)) => {
                if !matches!(plain, ComparisonRefusal::Domain { .. })
                    || !matches!(corrected, ComparisonRefusal::Domain { .. })
                    || !matches!(claimed, ComparisonRefusal::Domain { .. })
                {
                    return Err(SiError::runtime(format!(
                        "Gaussian fraction {fraction} refused outside the comparison domain"
                    )));
                }
                line(&format!("gaussian.point.{tag}.refused"), plain.to_string());
            }
            _ => {
                return Err(SiError::runtime(format!(
                    "Gaussian fraction {fraction} did not agree on the comparison domain"
                )));
            }
        }
    }
    line(
        "gaussian.thermal",
        "refused: the comparison domain does not cover the Boltzmann axis below the derived gamma = 0 edge",
    );
    line(
        "gaussian.rpi_pc",
        "longitudinal Gamma1 is the saddle expansion in certify/net_saddle_exact.py",
    );
    Ok(())
}

fn kemble_of(w0: f64) -> Result<f64, SiError> {
    let probability = if !lt(w0, 0.0) {
        let decay = rgsafemath_core::exp_certified(-w0);
        decay / (1.0 + decay)
    } else {
        1.0 / (1.0 + rgsafemath_core::exp_certified(w0))
    };
    if !probability.is_finite() {
        return Err(SiError::runtime("Kemble transmission is not finite"));
    }
    Ok(probability)
}

fn leading_gap(
    name: &str,
    temperature: f64,
    got: f64,
    bar: f64,
    reference: f64,
) -> Result<(), SiError> {
    let gap = (got - reference).abs();
    let tag = format!("{name}.{temperature:.0}");
    num(&format!("{tag}.reference"), reference);
    num(&format!("{tag}.reference_gap"), gap);
    if gt(gap, bar) {
        line(
            &format!("{tag}.refused"),
            "the bar does not cover the reference gap",
        );
    }
    Ok(())
}

fn proton(temperature: f64) -> Result<(), SiError> {
    let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
    let masses = coupled_masses();
    let mut pes = CoupledWell::new(1.0);
    let saddle = vec![0.0, 0.0];
    let energy = pes.evaluate(&saddle, 1, 2, 0).energy[0];
    if !energy.is_finite() {
        return Err(SiError::runtime("the proton saddle energy is not finite"));
    }
    let system = ColdSystem {
        masses: &masses,
        x_ts: &saddle,
        e_ts: energy,
        molecule: false,
        periodic: false,
    };
    let rate = cold_ln_kappa(&mut pes, &system, beta)?;
    let reference = if temperature == 150.0 {
        1114.3970945222
    } else if temperature == 100.0 {
        2150.6218435448
    } else {
        return Err(SiError::value("proton reference temperature"));
    };
    leading_gap("proton", temperature, rate.log_kappa, rate.bar, reference)?;
    report_threshold(
        &format!("proton.{temperature:.0}"),
        continuum_threshold(
            pes,
            &rate,
            beta,
            &masses,
            &saddle,
            Entrance::Unimolecular,
            spectral_instanton::ExternalMotion::None,
        ),
    )
}

fn load_saddle(path: &std::path::Path) -> Result<Vec<f64>, SiError> {
    let bytes =
        std::fs::read(path).map_err(|err| SiError::runtime(format!("saddle file: {err}")))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::runtime(
            "the saddle file length is not a multiple of 8",
        ));
    }
    let mut saddle = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let bytes: [u8; 8] = chunk
            .try_into()
            .map_err(|_| SiError::runtime("a saddle sample is not eight bytes"))?;
        saddle.push(f64::from_le_bytes(bytes));
    }
    Ok(saddle)
}

fn cbe(temperature: f64) -> Result<(), SiError> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located()?;
    let saddle = load_saddle(&manifest.join("testdata/cbe_saddle_x.f64"))?;
    let masses = cbe_masses();
    let energy = pes.evaluate(&saddle, 1, masses.len(), 0).energy[0];
    if !energy.is_finite() {
        return Err(SiError::runtime("the CBE saddle energy is not finite"));
    }
    let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
    let system = ColdSystem {
        masses: &masses,
        x_ts: &saddle,
        e_ts: energy,
        molecule: true,
        periodic: false,
    };
    let rate = cold_ln_kappa(&mut pes, &system, beta)?;
    // Independent of `cold_ln_kappa`. The same values are the reference outputs
    // in `cbe_rates_match_code_outputs` (150 K `cbe::cbe_ln_kappa`, 100 K
    // unchirped `cold_ln_kappa`). The distance is carried by `rate.bar`.
    let reference = if temperature == 150.0 {
        11.45022621209
    } else if temperature == 100.0 {
        28.543903951198
    } else {
        return Err(SiError::value("CBE reference temperature"));
    };
    leading_gap("cbe", temperature, rate.log_kappa, rate.bar, reference)?;
    report_threshold(
        &format!("cbe.{temperature:.0}"),
        continuum_threshold(
            pes,
            &rate,
            beta,
            &masses,
            &saddle,
            Entrance::Bimolecular,
            spectral_instanton::ExternalMotion::Molecule { linear: false },
        ),
    )
}

fn report_threshold(
    label: &str,
    result: Result<ContinuumRefusal, StationError>,
) -> Result<(), SiError> {
    match result {
        Ok(refusal) => {
            line(&format!("{label}.refused"), refusal.to_string());
            Ok(())
        }
        Err(StationError::Surface(error)) => Err(error),
        Err(error) => Err(SiError::runtime(error.to_string())),
    }
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[],
        switches: &[],
        positional: false,
    });
    let mut failed = false;
    for (label, result) in [
        ("eckart", eckart()),
        ("proton.150", proton(150.0)),
        ("proton.100", proton(100.0)),
        ("cbe.150", cbe(150.0)),
        ("cbe.100", cbe(100.0)),
    ] {
        if let Err(error) = result {
            let text = error.to_string();
            line(&format!("{label}.error"), &text);
            eprintln!("si-net-saddle: {text}");
            failed = true;
        }
    }
    if failed {
        std::process::exit(1);
    }
}
