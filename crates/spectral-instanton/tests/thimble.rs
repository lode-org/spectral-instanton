#![cfg(feature = "thimble")]

use spectral_instanton::{thimble_rate, FamilyGrid, FamilyPoint, HalfFamily, SiError, ThimbleRefusal};

// Regression pins of the opacity-12 closed form at V‡ = 1: exact transmission,
// leading instanton, Kemble, and McConnell–Kästner.
struct ClosedFormPin {
    asymptote: f64,
    b: f64,
    exact: f64,
    rpi: f64,
    kemble: f64,
    mk33: f64,
}

const SYMMETRIC_1_2: ClosedFormPin = ClosedFormPin {
    asymptote: 0.0,
    b: 1.2,
    exact: 2.7002020367666535,
    rpi: 2.8168046699816682,
    kemble: 2.5133980386162548,
    mk33: 2.639363496660026,
};

const SYMMETRIC_1_05: ClosedFormPin = ClosedFormPin {
    asymptote: 0.0,
    b: 1.05,
    exact: 2.0173102149935133,
    rpi: 2.512141794865358,
    kemble: 1.8434325723144123,
    mk33: 1.9959354697741907,
};

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The closed-form symmetric family, `E = u²` and `Φ = 2β_c(1 − u)`, so that
/// `S = Φ − β'(1 − E)`. With `β_c = 12` it is the opacity-12 Eckart family.
fn grid(beta_c: f64, u_min: f64, nodes: usize) -> FamilyGrid {
    FamilyGrid::new(beta_c, u_min, 1.0, nodes).expect("family grid")
}

fn symmetric_family(beta_c: f64, u_min: f64, nodes: usize) -> Vec<FamilyPoint> {
    grid(beta_c, u_min, nodes)
        .periods()
        .expect("periods")
        .into_iter()
        .map(|beta| {
            let u = beta_c / beta;
            let phi = 2.0 * beta_c * (1.0 - u);
            FamilyPoint::one_dimensional(beta, u * u, phi - beta * (1.0 - u * u))
                .expect("family point")
        })
        .collect()
}

fn closed_form_rpi(beta_c: f64, beta: f64) -> f64 {
    let u = beta_c / beta;
    beta.ln() + beta * (1.0 - u * u) - 2.0 * beta_c * (1.0 - u)
        + 0.5 * (2.0 * std::f64::consts::PI * 2.0 * u * u * u / beta_c).ln()
}

fn thimble_refusal<T: std::fmt::Debug>(result: Result<T, SiError>) -> ThimbleRefusal {
    match result {
        Err(SiError::Thimble(refusal)) => refusal,
        other => panic!("expected a thimble refusal, got {other:?}"),
    }
}

#[test]
fn a_half_family_gap_past_the_limit_is_uncertified() {
    // Symmetric family, beta_c = 48, u_min = 0.25, 16 nodes, barrier 1,
    // beta = 57.6. The action at beta' = 57.59961956264465 (u = 0.8333388373823508)
    // is raised by 0.001. The integral bars stay under the limit and the
    // half-family gap is past it, so each summed bar is past it.
    let beta_c = 48.0;
    let beta = 57.6;
    let u_min = 0.25;
    let nodes = 16usize;
    let orbit = 57.59961956264465;
    let limit = spectral_instanton::LN_KAPPA_CERTIFICATION_BAR;
    assert_eq!(beta_c / orbit, 0.8333388373823508);
    let mut points = symmetric_family(beta_c, u_min, nodes);
    let mut hits = 0;
    for point in &mut points {
        if point.beta == orbit {
            point.action += 0.001;
            hits += 1;
        }
    }
    assert_eq!(hits, 1);
    let integral_below = 7.449719468031129e-5;
    let integral_above = 7.449703309450664e-5;
    let gap = 2.7498745439569205e-4;
    assert!(integral_below <= limit && integral_above <= limit);
    assert!(gap > limit);
    let plain = symmetric_family(beta_c, u_min, nodes);
    let rpi = closed_form_rpi(beta_c, beta);
    thimble_rate(1.0, &grid(beta_c, u_min, nodes), &plain, beta, rpi).expect("unperturbed family");
    assert_eq!(
        thimble_refusal(thimble_rate(
            1.0,
            &grid(beta_c, u_min, nodes),
            &points,
            beta,
            rpi,
        )),
        ThimbleRefusal::Uncertified {
            below: integral_below + gap,
            above: integral_above + gap,
            limit,
        },
    );
}

#[test]
fn opacity_12_closed_form_bars_exceed_the_certification_limit() {
    let beta_c = 12.0;
    let limit = spectral_instanton::LN_KAPPA_CERTIFICATION_BAR;
    let pins = [
        (SYMMETRIC_1_05, 0.0010435282737394896, 0.0010424404575497394),
        (SYMMETRIC_1_2, 0.0005308899135115611, 0.0005306082189534844),
    ];
    for (pin, below, above) in pins {
        assert_eq!(pin.asymptote, 0.0);
        assert!((pin.exact - pin.kemble).abs() > limit);
        let beta = pin.b * beta_c;
        let u_min = 1.0 / (4.0 * pin.b);
        let points = symmetric_family(beta_c, u_min, 16);
        let log_rpi = closed_form_rpi(beta_c, beta);
        assert!((log_rpi - pin.rpi).abs() < 1e-12);
        assert!(below > limit && above > limit);
        assert_eq!(
            thimble_refusal(thimble_rate(
                1.0,
                &grid(beta_c, u_min, points.len()),
                &points,
                beta,
                pin.rpi,
            )),
            ThimbleRefusal::Uncertified {
                below,
                above,
                limit
            },
        );
    }
}

#[test]
fn a_colder_closed_form_stays_inside_the_certification_bar() {
    let beta_c = 48.0;
    let b = 1.2;
    let beta = b * beta_c;
    let u_min = 1.0 / (4.0 * b);
    let points = symmetric_family(beta_c, u_min, 16);
    let log_rpi = closed_form_rpi(beta_c, beta);
    let rate = thimble_rate(
        1.0,
        &grid(beta_c, u_min, points.len()),
        &points,
        beta,
        log_rpi,
    )
    .expect("certified thimble");
    let limit = spectral_instanton::LN_KAPPA_CERTIFICATION_BAR;
    assert_eq!(rate.bar_below, 1.3462785676026036e-5);
    assert_eq!(rate.bar_above, 1.3462604431867927e-5);
    assert!(rate.bar_below <= limit && rate.bar_above <= limit);
    assert!((rate.log_kappa_family - log_rpi).abs() <= 1e-10);
    assert!(rate.interpolation <= 1e-10 && rate.quadrature <= 1e-10);
    let u = rate.saddle_energy.sqrt();
    let phi = 2.0 * beta_c * (1.0 - u);
    assert!((logistic(phi) * beta_c / u - beta).abs() <= 1e-9 * beta);
    assert!((rate.saddle_period - beta_c / u).abs() <= 1e-9 * beta);
}

#[test]
fn a_transverse_factor_moves_the_thimble_to_its_adiabatic_energy() {
    // ln F = γ(1 − u) on the closed-form family: d ln F/dβ' = γu²/β_c, so the
    // family becomes ε = (1 − γ/β_c)u², Φ = (2β_c − γ)(1 − u) + γu, and
    // J = (E_u/ε_u)^{1/2} is the constant (1 − γ/β_c)^{-1/2}. Opacity 48
    // keeps both summed bars at or under the certification limit.
    let beta_c = 48.0;
    let gamma = 0.5;
    let points: Vec<FamilyPoint> = symmetric_family(beta_c, 0.25, 16)
        .into_iter()
        .map(|point| {
            let u = beta_c / point.beta;
            let log_kappa = closed_form_rpi(beta_c, point.beta) + gamma * (1.0 - u);
            FamilyPoint::with_log_kappa(point.beta, point.energy, point.action, log_kappa)
                .expect("family point")
        })
        .collect();
    let beta = 1.2 * beta_c;
    let u_beta = beta_c / beta;
    let canonical = closed_form_rpi(beta_c, beta) + gamma * (1.0 - u_beta);
    let rate = thimble_rate(
        1.0,
        &grid(beta_c, 0.25, points.len()),
        &points,
        beta,
        canonical,
    )
    .expect("thimble");
    let squeeze = 1.0 - gamma / beta_c;
    let u = (rate.saddle_energy / squeeze).sqrt();
    let phi = (2.0 * beta_c - gamma) * (1.0 - u) + gamma * u;
    assert!((logistic(phi) * beta_c / u - beta).abs() <= 1e-9 * beta);
    let shift = rate.adiabatic_shift.expect("the grid has its top");
    assert!((shift - gamma / beta_c).abs() < 1e-10);
    assert!(rate.transverse_top.expect("multidimensional family").abs() < 1e-10);
    assert!((rate.log_kappa_family - canonical).abs() < 1e-10);
    assert!(rate.interpolation <= 1e-10 && rate.quadrature <= 1e-10);
}

#[test]
fn the_thimble_refuses_a_temperature_outside_its_family() {
    let beta_c = 12.0;
    let points = symmetric_family(beta_c, 0.5, 8);
    let hot = thimble_rate(
        1.0,
        &grid(beta_c, 0.5, points.len()),
        &points,
        0.9 * beta_c,
        0.0,
    );
    assert_eq!(
        thimble_refusal(hot),
        ThimbleRefusal::OutsideFamily {
            beta: 0.9 * beta_c,
            low: beta_c,
            high: 2.0 * beta_c,
        }
    );
    let cold = thimble_rate(
        1.0,
        &grid(beta_c, 0.5, points.len()),
        &points,
        2.5 * beta_c,
        0.0,
    );
    assert_eq!(
        thimble_refusal(cold),
        ThimbleRefusal::OutsideFamily {
            beta: 2.5 * beta_c,
            low: beta_c,
            high: 2.0 * beta_c,
        }
    );
    for edge in [beta_c, 2.0 * beta_c] {
        let at = thimble_rate(1.0, &grid(beta_c, 0.5, points.len()), &points, edge, 0.0);
        assert_eq!(
            thimble_refusal(at),
            ThimbleRefusal::OutsideFamily {
                beta: edge,
                low: beta_c,
                high: 2.0 * beta_c,
            }
        );
    }
    let short = thimble_rate(1.0, &grid(beta_c, 0.5, 8), &points[..7], 1.2 * beta_c, 0.0);
    assert_eq!(thimble_refusal(short), ThimbleRefusal::Grid);
    for (u_min, u_max, nodes) in [
        (0.5, 1.0, 3),
        (0.5, 1.0, 2),
        (0.0, 1.0, 8),
        (0.6, 0.5, 8),
        (0.5, 1.5, 8),
    ] {
        assert_eq!(
            thimble_refusal(FamilyGrid::new(beta_c, u_min, u_max, nodes)),
            ThimbleRefusal::Grid
        );
    }
}

#[test]
fn a_family_below_the_top_bounds_both_tails_without_a_crest_model() {
    let beta_c = 120.0;
    let beta = 2.0 * beta_c;
    let truncated = FamilyGrid::new(beta_c, 0.25, 0.8, 8).expect("family grid");
    let points: Vec<FamilyPoint> = truncated
        .periods()
        .expect("periods")
        .into_iter()
        .map(|period| {
            let u = beta_c / period;
            let energy = u * u;
            let phi = 2.0 * beta_c * (1.0 - u);
            FamilyPoint::one_dimensional(period, energy, phi - period * (1.0 - energy))
                .expect("family point")
        })
        .collect();
    assert_eq!(points.len(), 9);
    let full = thimble_rate(
        1.0,
        &grid(beta_c, 0.25, 8),
        &symmetric_family(beta_c, 0.25, 8),
        beta,
        closed_form_rpi(beta_c, beta),
    )
    .expect("full family");
    let rate = thimble_rate(
        1.0,
        &truncated,
        &points,
        beta,
        closed_form_rpi(beta_c, beta),
    )
    .expect("truncated family");
    assert_eq!(rate.crest_model, 0.0);
    assert!(rate.adiabatic_shift.is_none());
    assert!(rate.tail_above > 0.0);
    let fraction = rate.quadrature + rate.tail_below + rate.tail_above;
    let gap = match rate.half_family {
        HalfFamily::Gap(gap) => gap,
        HalfFamily::OddNodes => panic!("eight nodes have a half family"),
    };
    assert_eq!(
        rate.bar_below,
        -(-fraction).ln_1p() + rate.interpolation + gap
    );
    assert_eq!(rate.bar_above, fraction.ln_1p() + rate.interpolation + gap);
    assert!(rate.bar_below > rate.bar_above);
    assert!(
        rate.log_kappa - rate.bar_below <= full.log_kappa + full.bar_above
            && full.log_kappa - full.bar_below <= rate.log_kappa + rate.bar_above,
        "{} vs {} within {} {} and {} {}",
        rate.log_kappa,
        full.log_kappa,
        rate.bar_below,
        rate.bar_above,
        full.bar_below,
        full.bar_above
    );
    assert!((rate.log_kappa_family - full.log_kappa_family).abs() < 1e-10);
    let hot = thimble_rate(1.0, &truncated, &points, 1.1 * beta_c, 0.0);
    assert_eq!(
        thimble_refusal(hot),
        ThimbleRefusal::OutsideFamily {
            beta: 1.1 * beta_c,
            low: beta_c / 0.8,
            high: beta_c / 0.25,
        }
    );
}

#[test]
fn non_finite_inputs_are_refused() {
    let beta_c = 12.0;
    let points = symmetric_family(beta_c, 0.5, 8);
    let beta = 1.2 * beta_c;
    for (barrier, beta_in, rpi, name) in [
        (1.0, beta, f64::NAN, "canonical ln kappa"),
        (1.0, beta, f64::INFINITY, "canonical ln kappa"),
        (1.0, f64::INFINITY, 2.0, "beta"),
        (1.0, f64::NAN, 2.0, "beta"),
        (f64::NAN, beta, 2.0, "barrier"),
    ] {
        let result = thimble_rate(
            barrier,
            &grid(beta_c, 0.5, points.len()),
            &points,
            beta_in,
            rpi,
        );
        assert_eq!(thimble_refusal(result), ThimbleRefusal::NonFinite { name });
    }
    for beta_c in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            thimble_refusal(FamilyGrid::new(beta_c, 0.5, 1.0, 8)),
            ThimbleRefusal::Grid
        );
    }
    for (energy, action, log_kappa, name) in [
        (f64::NAN, 0.0, 0.0, "family energy"),
        (0.5, f64::INFINITY, 0.0, "family action"),
        (0.5, 0.0, f64::NAN, "family ln kappa"),
    ] {
        assert_eq!(
            thimble_refusal(FamilyPoint::with_log_kappa(15.0, energy, action, log_kappa)),
            ThimbleRefusal::NonFinite { name }
        );
    }
    let mut poisoned = points.clone();
    poisoned[3].energy = f64::NAN;
    let result = thimble_rate(
        1.0,
        &grid(beta_c, 0.5, poisoned.len()),
        &poisoned,
        beta,
        2.0,
    );
    assert_eq!(
        thimble_refusal(result),
        ThimbleRefusal::NonFinite {
            name: "family energy"
        }
    );
}

#[test]
fn a_half_family_refusal_refuses_the_rate() {
    let beta_c = 120.0;
    let beta = 1.5 * beta_c;
    let rpi = closed_form_rpi(beta_c, beta);
    let half = |nodes: usize| {
        thimble_rate(
            1.0,
            &grid(beta_c, 0.25, nodes),
            &symmetric_family(beta_c, 0.25, nodes),
            beta,
            rpi,
        )
    };
    assert!(matches!(
        half(16).map(|rate| rate.half_family),
        Ok(HalfFamily::Gap(gap)) if gap.is_finite()
    ));
    assert_eq!(thimble_refusal(half(6)), ThimbleRefusal::Grid);
    assert!(matches!(
        half(7).map(|rate| rate.half_family),
        Ok(HalfFamily::OddNodes)
    ));
}

#[test]
fn a_flat_energy_is_refused_as_a_zero_derivative() {
    let beta_c = 12.0;
    let mut points = symmetric_family(beta_c, 0.5, 8);
    for point in points.iter_mut() {
        point.energy = 0.5;
    }
    let result = thimble_rate(
        1.0,
        &grid(beta_c, 0.5, points.len()),
        &points,
        1.2 * beta_c,
        2.0,
    );
    assert_eq!(
        thimble_refusal(result),
        ThimbleRefusal::NotIncreasing {
            name: "E_u",
            // Crest energy is the barrier and every orbit is flat, so the
            // first non-positive Lobatto slope is the second orbit.
            u: 0.5 + 0.25 * (1.0 + (std::f64::consts::PI / 4.0).cos()),
        }
    );
}

#[test]
fn a_slope_that_vanishes_between_nodes_is_refused() {
    // E = c + a(u − u0)³/3 is positive-sloped at every node, but E_u has a
    // double zero at u0 between two nodes. Φ = β_c ∫_u^1 E_t/t dt keeps
    // −dΦ/dε = β' for the exact family; its interpolant does not, so the
    // sampled log-density slope changes sign where ε_u vanishes, and a
    // branch point of J sits on the real line inside every ellipse.
    let beta_c = 12.0;
    let (a, u0) = (8.0_f64, 0.55_f64);
    let c = 1.0 - a * (1.0 - u0).powi(3) / 3.0;
    let points: Vec<FamilyPoint> = grid(beta_c, 0.5, 8)
        .periods()
        .expect("periods")
        .into_iter()
        .map(|beta| {
            let u = beta_c / beta;
            let energy = c + a * (u - u0).powi(3) / 3.0;
            let phi = a * beta_c * (0.5 * (1.0 - u * u) - 2.0 * u0 * (1.0 - u) - u0 * u0 * u.ln());
            FamilyPoint::one_dimensional(beta, energy, phi - beta * (1.0 - energy))
                .expect("family point")
        })
        .collect();
    let refusal = thimble_refusal(thimble_rate(
        1.0,
        &grid(beta_c, 0.5, points.len()),
        &points,
        1.2 * beta_c,
        2.0,
    ));
    assert_eq!(refusal, ThimbleRefusal::NotUnimodal { changes: 3 });
}

#[test]
fn halving_panels_clears_a_pole_close_to_the_real_line() {
    // Φ = 2β_c(1 − u) at β_c = 1200 reaches |Im Φ| = π a distance π/2400 off
    // the real line next to the crest, inside the first ellipse there.
    let beta_c = 1200.0;
    let points = symmetric_family(beta_c, 0.5, 8);
    let beta = 1.2 * beta_c;
    let rate = thimble_rate(
        1.0,
        &grid(beta_c, 0.5, points.len()),
        &points,
        beta,
        closed_form_rpi(beta_c, beta),
    )
    .expect("thimble");
    assert!(rate.panels > 16, "panels {}", rate.panels);
    assert!(rate.quadrature <= 1e-10);
}

#[test]
fn a_mixed_or_misplaced_family_is_refused() {
    let beta_c = 12.0;
    let mut points = symmetric_family(beta_c, 0.5, 8);
    let beta = 1.2 * beta_c;
    let mut mixed = points.clone();
    mixed[2].log_kappa = Some(1.0);
    let result = thimble_rate(1.0, &grid(beta_c, 0.5, mixed.len()), &mixed, beta, 2.0);
    assert_eq!(thimble_refusal(result), ThimbleRefusal::MixedFamily);
    points[4].beta *= 1.0 + 1e-6;
    let result = thimble_rate(1.0, &grid(beta_c, 0.5, points.len()), &points, beta, 2.0);
    assert_eq!(
        thimble_refusal(result),
        ThimbleRefusal::OffNode { index: 5 }
    );
}

fn inconsistent_family(beta_c: f64, u_min: f64, nodes: usize, c: f64) -> Vec<FamilyPoint> {
    symmetric_family(beta_c, u_min, nodes)
        .into_iter()
        .map(|point| {
            let u = beta_c / point.beta;
            FamilyPoint::one_dimensional(point.beta, point.energy, point.action + c * (1.0 - u))
                .expect("family point")
        })
        .collect()
}

#[test]
fn an_action_inconsistent_with_its_energies_is_refused() {
    let clean = thimble_rate(
        1.0,
        &grid(120.0, 0.5, 8),
        &symmetric_family(120.0, 0.5, 8),
        144.0,
        2.8,
    )
    .expect("consistent family");
    assert!(
        clean.hamilton_jacobi > 0.0 && clean.hamilton_jacobi < 1.0,
        "{}",
        clean.hamilton_jacobi
    );
    for c in [5e-2, -5e-2, 1.0] {
        let points = inconsistent_family(12.0, 0.5, 8, c);
        let refusal = thimble_refusal(thimble_rate(1.0, &grid(12.0, 0.5, 8), &points, 14.4, 2.8));
        match refusal {
            ThimbleRefusal::HamiltonJacobi { u, residual, bar } => {
                assert_eq!(u, 1.0, "{c}");
                assert!(residual.abs() > bar, "{c}: {residual} {bar}");
                assert!(
                    (residual + c).abs() < 0.1 * c.abs(),
                    "{c}: residual {residual}"
                );
            }
            other => panic!("{c}: {other:?}"),
        }
    }
}

/// The closed-form family with transverse factor `ln F = profile(u)`.
fn transverse_family(beta_c: f64, profile: impl Fn(f64) -> f64) -> Vec<FamilyPoint> {
    symmetric_family(beta_c, 0.25, 16)
        .into_iter()
        .map(|point| {
            let u = beta_c / point.beta;
            let log_kappa = closed_form_rpi(beta_c, point.beta) + profile(u);
            FamilyPoint::with_log_kappa(point.beta, point.energy, point.action, log_kappa)
                .expect("family point")
        })
        .collect()
}

#[test]
fn a_transverse_factor_nonzero_at_the_top_is_refused() {
    let beta_c = 48.0;
    let beta = 1.2 * beta_c;
    let rate =
        |points: &[FamilyPoint]| thimble_rate(1.0, &grid(beta_c, 0.25, 16), points, beta, 2.8);
    for profile in [(|u: f64| 0.5 * (1.0 - u)) as fn(f64) -> f64, |u: f64| {
        0.2 * ((1.0 - u).exp() - 1.0)
    }] {
        let clean = rate(&transverse_family(beta_c, profile)).expect("ln F(1) = 0");
        let top = clean.transverse_top.expect("top");
        let bar = clean.transverse_top_bar.expect("bar");
        assert!(top.abs() <= bar && bar < 1e-8, "{top} {bar}");
    }
    for offset in [1e-6, -1e-6, 1e-3] {
        let points = transverse_family(beta_c, |u| 0.5 * (1.0 - u) + offset);
        let refusal = thimble_refusal(rate(&points));
        assert!(
            matches!(refusal, ThimbleRefusal::TransverseTop { value, bar }
                if (value - offset).abs() < 1e-3 * offset.abs() && bar < 1e-3 * offset.abs()),
            "{offset}: {refusal:?}"
        );
    }
}
