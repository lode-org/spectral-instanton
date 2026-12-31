//! A distant dividing surface, where no closer one has a reliable rate.

use super::super::*;
use super::predissociation::{hydride, instanton, TRITIUM};
use super::{assert_close, BiasedHarmonic};

fn solve(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    lobatto_generalized_na_rate(model, beta, delta, &GeneralizedLobattoOptions::default())
}

fn golden_rule(bias: f64, beta: f64) -> f64 {
    let model = BiasedDoubleHarmonic {
        hbar: 1.0,
        mass: 1.0,
        omega: 1.0,
        x0: 4.0,
        bias,
    };
    biased_golden_rule_rate_zr(&model, beta, 1e-4)
}

fn double_well(beta: f64) -> ZarotiadisDoubleHarmonic {
    ZarotiadisDoubleHarmonic {
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    }
}

/// Wells at -4 and 4 that are flat behind their minima, the product lower by `bias`.
struct BiasedFlat {
    bias: f64,
}

impl GeneralizedNaModel for BiasedFlat {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        double_well(1.0).v0_jet(x)
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let (v, dv, ddv) = double_well(1.0).v1_jet(x);
        (v - self.bias, dv, ddv)
    }

    fn mass(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        -2.3
    }

    fn x_product_guess(&self) -> f64 {
        2.3
    }
}

/// Whether the rate stays the same at the other positions, as at every distant surface.
fn is_steady(found: &GeneralizedNaRate) -> bool {
    found
        .position_error
        .is_some_and(|error| error <= LARGEST_GAP)
}

/// The states cross at -2.8. The guess for the reactant well at -2.3 is on the side of the
/// product, and a path from there ends in the product well.
#[test]
fn a_cold_exothermic_reaction_has_its_golden_rule() {
    for beta in [6.0, 12.0, 40.0] {
        let found = solve(&BiasedHarmonic { bias: 22.4 }, beta, 1e-4).unwrap();
        let ratio = found.rate_zr / golden_rule(22.4, beta);
        assert_close(ratio, 1.0, 0.05, &format!("beta = {beta}"));
        if let Some(error) = found.position_error {
            assert!(error <= 0.05, "{error}");
        }
    }
}

/// At the crossing the part of one pair of flux operators grows in real time and has 40 % of
/// `c(0)`. One Gaussian for the sum hid this, and the rate was 2.9 to 4.8 times the golden
/// rule.
#[test]
fn a_part_that_grows_in_time_does_not_hide_in_the_sum() {
    for (bias, beta) in [(-1.2, 40.0), (1.2, 40.0), (-1.2, 100.0)] {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 2.0,
            bias,
        };
        let found = solve(&model, beta, 1e-3).unwrap();
        let expected = biased_golden_rule_rate_zr(&model, beta, 1e-3);
        let what = format!("bias = {bias}, beta = {beta}");
        assert_close(found.rate_zr / expected, 1.0, 0.01, &what);
        assert!(is_steady(&found), "{what}");
    }
}

/// Which of two surfaces has the smaller cost depends on the mesh here, and the rates there
/// differ by 1.9 %. The error of the mesh was the only one of the row.
#[test]
fn a_rate_near_the_crossing_has_the_change_to_a_distant_surface() {
    let model = BiasedDoubleHarmonic {
        hbar: 1.0,
        mass: 1.0,
        omega: 1.0,
        x0: 3.0,
        bias: 2.7,
    };
    let rates = [2, 16].map(|elems_per_panel| {
        let opts = GeneralizedLobattoOptions {
            elems_per_panel,
            ..GeneralizedLobattoOptions::default()
        };
        lobatto_generalized_na_rate(&model, 40.0, 1e-3, &opts).unwrap()
    });
    let [first, finer] = &rates;
    assert!(finer.x_alpha_star > 1.2 * first.x_alpha_star);
    let change = (finer.rate_zr / first.rate_zr - 1.0).abs();
    let (mesh, position) = (first.mesh_error.unwrap(), first.position_error.unwrap());
    assert!(change > mesh && change < mesh + position, "{change}");
}

/// Fluctuations inside the product well are 1e21 times the rate here.
#[test]
fn a_path_inside_one_well_has_no_part_in_the_rate() {
    let opts = GeneralizedLobattoOptions {
        xa_grid: vec![10.0],
        refine_xa: false,
        ..GeneralizedLobattoOptions::default()
    };
    let model = BiasedHarmonic { bias: 22.4 };
    let found = lobatto_generalized_na_rate(&model, 6.0, 1e-4, &opts).unwrap();
    assert_close(found.rate_zr / golden_rule(22.4, 6.0), 1.0, 0.05, "rate");
    assert!(found
        .paths
        .iter()
        .any(|p| p.rate_zr == Err(NoRate::OneWell)));
    assert!(is_steady(&found));
}

/// A path in the product well is 400 `hbar` below its start here. It needs 52 Newton steps on
/// the second mesh, and the rate was accepted without its four branches.
#[test]
fn a_rate_has_a_value_for_every_branch() {
    let model = BiasedHarmonic { bias: 22.4 };
    let found = solve(&model, 24.0, 0.05).unwrap();
    assert!(found.refused.is_empty() && is_steady(&found));
    let expected = golden_rule(22.4, 24.0) * (0.05_f64 / 1e-4).powi(2);
    assert_close(found.rate_zr / expected, 1.0, 0.05, "rate");

    let opts = GeneralizedLobattoOptions {
        max_newton_iters: 40,
        ..GeneralizedLobattoOptions::default()
    };
    match lobatto_generalized_na_rate(&model, 24.0, 0.05, &opts) {
        Err(GeneralizedNaRefusal::Unresolved { refused, .. }) => assert!(refused
            .iter()
            .any(|r| matches!(r.reason, Refusal::NotConverged { .. }))),
        other => panic!("{other:?}"),
    }
}

/// The searches on the first mesh need more steps than those on the two finer ones here. The
/// row was refused although the second mesh has a value for every branch.
#[test]
fn a_search_that_stops_on_the_first_mesh_only_is_no_reason_to_refuse() {
    let model = BiasedDoubleHarmonic {
        hbar: 1.0,
        mass: 1.0,
        omega: 1.0,
        x0: 4.0,
        bias: 22.4,
    };
    let opts = GeneralizedLobattoOptions {
        max_newton_iters: 23,
        ..GeneralizedLobattoOptions::default()
    };
    let found = lobatto_generalized_na_rate(&model, 16.0, 1e-3, &opts).unwrap();
    assert!(found.refused.is_empty() && is_steady(&found));
    let expected = solve(&model, 16.0, 1e-3).unwrap();
    assert_close(found.rate_zr / expected.rate_zr, 1.0, 1e-3, "rate");
}

/// The exact rates are those of the same wells with an open product.
///
/// In the first one the moment of a hop does not change the action of a path, and rounding
/// errors make its Hessian indefinite. In the other two the action of a pair loses its
/// maximum in the imaginary time on the way to the best places of the electronic fluxes.
/// These searches have a result and did not fail, so the rate does not miss their branches.
#[test]
fn a_path_without_a_rate_still_has_a_value() {
    for (x0, bias, beta, delta, exact, tolerance) in [
        (5.9686, 32.9878, 42.997, 0.02, 2.0888e-19, 0.01),
        (2.2228, 7.6743, 27.578, 0.05023, 1.7975e-9, 0.09),
        (4.0, 28.8, 4.0, 0.02, 2.1432e-5, 0.02),
    ] {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0,
            bias,
        };
        let what = format!("x0 = {x0}, bias = {bias}, beta = {beta}");
        let found = solve(&model, beta, delta).unwrap();
        assert_close(found.rate_zr / exact, 1.0, tolerance, &what);
        assert!(is_steady(&found), "{what}");
        assert!(found.refused.is_empty(), "{what}");
    }
}

/// The rate of the first wells was 2.55 times the integral of the golden rule up to half a
/// period, and that of the second ones 20 times. The next order of the last ones is -0.8 times
/// the rate, so it does not refuse them.
#[test]
fn two_closed_wells_whose_correlation_does_not_decay_have_no_rate() {
    let closed = |x0: f64, bias: f64| BiasedDoubleHarmonic {
        hbar: 1.0,
        mass: 1.0,
        omega: 1.0,
        x0,
        bias,
    };
    for (x0, bias, beta, delta, left) in [
        (2.51375, -0.02676, 22.7378, 0.03581, 0.9479),
        (4.0, 0.0, 24.0, 1e-4, 0.9992),
        (4.0, 0.0, 14.0, 1e-4, 0.8869),
        (3.0, 0.1, 40.0, 1e-3, 0.8187),
    ] {
        let what = format!("x0 = {x0}, bias = {bias}, beta = {beta}");
        match solve(&closed(x0, bias), beta, delta) {
            Err(GeneralizedNaRefusal::NoDecay {
                remaining,
                half_period,
            }) => {
                assert_close(remaining, left, 2e-3, &what);
                assert_close(half_period / PI, 1.0, 1e-12, &what);
            }
            other => panic!("{what}: {other:?}"),
        }
    }
    // Less is left of these, and they are within 16 % of the same integral.
    for (x0, bias, beta) in [(4.0, 0.0, 12.0), (1.6, 0.102, 7.0), (2.0, -0.4, 40.0)] {
        let what = format!("x0 = {x0}, bias = {bias}, beta = {beta}");
        let found = solve(&closed(x0, bias), beta, 1e-4).unwrap();
        let expected = biased_golden_rule_rate_zr(&closed(x0, bias), beta, 1e-4);
        assert_close(found.rate_zr / expected, 1.0, 0.05, &what);
    }
    // Wells that end behind their minima have a continuous spectrum and an exact rate.
    assert!(solve(&double_well(12.0), 12.0, 1e-4).is_ok());
    // The next order of the integral is `sinh(7) / 256` of the rate here.
    let open = solve(&double_well(14.0), 14.0, 1e-4);
    assert!(
        matches!(open, Err(GeneralizedNaRefusal::TimeIntegral { .. })),
        "{open:?}"
    );
}

/// Wells at -4 and 4 with guesses for them that are closer to the crossing.
struct CloseGuesses;

impl GeneralizedNaModel for CloseGuesses {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        BiasedHarmonic { bias: 0.03 }.v0_jet(x)
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        BiasedHarmonic { bias: 0.03 }.v1_jet(x)
    }

    fn mass(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        -1.5
    }

    fn x_product_guess(&self) -> f64 {
        1.5
    }
}

/// At the distance between the guesses behind their minima these wells are below the crossing.
#[test]
fn closed_wells_are_found_from_their_minima_and_not_from_the_guesses() {
    match solve(&CloseGuesses, 16.0, 1e-3) {
        Err(GeneralizedNaRefusal::NoDecay { half_period, .. }) => {
            assert_close(half_period / PI, 1.0, 1e-9, "half a period");
        }
        other => panic!("{other:?}"),
    }
}

/// The first number is `1 - I / rate` with the golden rule `I` integrated over one period. The
/// two terms of the next order cancel for the first wells, so it does not show their error.
#[test]
fn a_rate_of_two_closed_wells_has_the_part_that_comes_back() {
    for (expected, x0, bias, beta) in [
        (0.167, 3.0, 0.1174, 11.89),
        (0.133, 3.0, 0.1783, 24.43),
        (-0.079, 3.0, 0.0, 9.29),
        (-0.163, 4.0, 0.0, 8.04),
    ] {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0,
            bias,
        };
        let what = format!("x0 = {x0}, bias = {bias}, beta = {beta}");
        let found = solve(&model, beta, 1e-3).unwrap();
        assert_close(found.return_excess.unwrap(), expected, 0.02, &what);
        if bias == 0.1174 {
            assert!(found.next_order.unwrap().abs() < 0.02);
        }
    }
    let open = solve(&double_well(8.0), 8.0, 1e-3).unwrap();
    assert_eq!(open.return_excess, None);
}

/// Close to the crossover the paths near the crossing have a maximum of the action, but one
/// that is too close to the path at rest.
#[test]
fn a_distant_surface_replaces_one_with_a_low_action_margin() {
    let beta = 3.0;
    let model = ZarotiadisDoubleHarmonic {
        x0: 3.0,
        ..double_well(beta)
    };
    let near = GeneralizedLobattoOptions {
        xa_grid: SURFACE_POSITIONS[..7].iter().map(|x| 3.0 * x).collect(),
        ..GeneralizedLobattoOptions::default()
    };
    let error = lobatto_generalized_na_rate(&model, beta, 1e-4, &near).unwrap_err();
    assert!(
        matches!(error, GeneralizedNaRefusal::NoMaximum { .. }),
        "{error}"
    );
    let found = solve(&model, beta, 1e-4).unwrap();
    assert!(is_steady(&found));
    let exact = exact_two_channel_scattering_rate(&model, 1e-4, &ExactScatteringOptions::default())
        .unwrap();
    assert_close(found.rate_zr / exact, 1.0, 0.02, "rate");
}

/// The correlation function of a branch near the crossing falls more slowly than a Gaussian.
/// The rate there is 1.4 to 1.8 times the golden rule.
#[test]
fn a_distant_surface_replaces_one_with_another_rate() {
    for (x0, bias, beta) in [
        (2.5, 2.5, 60.0),
        (5.0, 21.0, 24.0),
        (5.0, -20.0, 24.0),
        (4.0, 11.0, 24.0),
        (3.8, 10.0, 24.0),
        (2.0, 1.0, 40.0),
    ] {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0,
            bias,
        };
        let what = format!("x0 = {x0}, bias = {bias}, beta = {beta}");
        let found = solve(&model, beta, 1e-3).unwrap();
        let expected = biased_golden_rule_rate_zr(&model, beta, 1e-3);
        assert_close(found.rate_zr / expected, 1.0, 0.01, &what);
        assert!(is_steady(&found), "{what}");
    }
}

/// Biased wells at `x0` with `hbar = m = omega = 1`.
fn biased_wells(x0: f64, bias: f64) -> BiasedDoubleHarmonic {
    BiasedDoubleHarmonic {
        hbar: 1.0,
        mass: 1.0,
        omega: 1.0,
        x0,
        bias,
    }
}

/// One pair of nuclear flux operators near the crossing hardly falls in real time, and has no
/// maximum in the imaginary time a little farther out. The second of these rates was refused, and the
/// others were 1.74, 1.19, 1.37 and 1.21 times the exact ones. The last two are closer to the
/// crossover.
#[test]
fn a_distant_surface_replaces_one_at_medium_coupling() {
    for (x0, bias, beta, delta) in [
        (
            2.5361033918996414,
            2.588695629831838,
            5.903899161377109,
            0.5201039580738158,
        ),
        (3.776, 12.6626, 5.0011, 0.6802),
        (2.8064, -3.0003, 13.3571, 0.3415),
        (3.1100, -3.8694, 4.21, 0.547),
        (3.6642, -4.7169, 3.55, 0.777),
    ] {
        let model = biased_wells(x0, bias);
        let exact = biased_decay_width_rate(&model, beta, delta).unwrap();
        let found = solve(&model, beta, delta).unwrap();
        let what = format!("x0 = {x0}, bias = {bias}");
        assert!(exact.error() < 0.05, "{what}: {}", exact.error());
        assert_close(found.rate_zr / exact.rate_zr, 1.0, 0.1, &what);
        assert!(is_steady(&found), "{what}");
    }
}

/// The action of the paths over a high barrier is flat in the imaginary time, and their
/// correlation function falls faster than its Gaussian. The rates were 1.57, 1.41, 1.27 and 1.32
/// times the exact ones. The first and the third have an action margin below [`NEAR_CROSSOVER`].
/// In the second and the last one only the next order of the integral over time shows the error.
#[test]
fn a_distant_surface_replaces_one_above_a_high_barrier() {
    for (x0, bias, beta, delta) in [
        (4.9064, -15.06315, 3.16624, 1.05814),
        (4.6546, -13.21023, 3.57673, 1.14802),
        (4.5923, -7.04524, 2.68473, 0.95119),
        (5.8033, -21.96595, 3.07474, 0.83885),
    ] {
        let model = biased_wells(x0, bias);
        let exact = biased_decay_width_rate(&model, beta, delta).unwrap();
        let found = solve(&model, beta, delta).unwrap();
        let what = format!("x0 = {x0}, bias = {bias}");
        assert!(exact.error() < 0.05, "{what}: {}", exact.error());
        assert_close(found.rate_zr / exact.rate_zr, 1.0, 0.13, &what);
        assert!(is_steady(&found), "{what}");
    }
}

/// The rates were 1.21, 0.77 and 0.81 times the exact ones. The coupling is too strong for the
/// golden rule, at a distant surface in the first case and at the one near the crossing in the
/// others. On the mesh of the rate the exponent of the last one is below the limit.
#[test]
fn a_rate_that_stays_undecided_is_refused() {
    let error = solve(&biased_wells(2.5264, -2.1271), 7.9948, 1.0408).unwrap_err();
    assert!(
        matches!(error, GeneralizedNaRefusal::TimeSpread { spread } if spread > LARGEST_NEAR_SPREAD),
        "{error}"
    );
    for (x0, bias, beta, delta) in [
        (2.6518, 1.4364, 2.8575, 0.7902),
        (3.1448, 0.6414, 2.6227, 0.8353),
    ] {
        let error = solve(&biased_wells(x0, bias), beta, delta).unwrap_err();
        assert!(
            matches!(error, GeneralizedNaRefusal::StrongCoupling { hop_exponent, .. }
                if hop_exponent > LARGEST_DOUBTFUL_EXPONENT),
            "x0 = {x0}: {error}"
        );
    }
}

/// The S--T bond close to the crossover at a strong coupling, where no distant surface
/// holds. The next order is negative and has its limit from the energy above both wells.
#[test]
fn a_rate_that_the_next_order_shows_to_be_too_large_is_refused() {
    let error = instanton(&hydride(TRITIUM), 220.0, 500.0).unwrap_err();
    assert!(
        matches!(error, GeneralizedNaRefusal::TimeIntegral { next_order }
            if next_order < -LARGEST_SURPLUS && next_order > -LARGEST_NEXT_ORDER),
        "{error}"
    );
}

/// With hardly a diabatic barrier the expansion counts too many hops. The distant surfaces have
/// 1.52, 1.43 and 1.33 times the exact rates, and only the coupling relative to the barrier
/// tells them from good ones.
#[test]
fn a_distant_surface_needs_a_barrier_at_medium_coupling() {
    for (x0, share, beta, delta) in [
        (1.71, -0.78, 11.0, 0.13),
        (2.16, -0.78, 15.7, 0.141),
        (2.69, 0.75, 6.0, 0.28),
    ] {
        let model = biased_wells(x0, share * 2.0 * x0 * x0);
        let error = solve(&model, beta, delta).unwrap_err();
        assert!(
            matches!(
                error,
                GeneralizedNaRefusal::NoMaximum { .. } | GeneralizedNaRefusal::NoRate { .. }
            ),
            "x0 = {x0}: {error}"
        );
    }
}

/// The rate at a distant surface is also constant here, at 0.39 and 0.07 times the exact
/// one, because it misses that the reaction paths hop back.
#[test]
fn a_distant_surface_is_not_used_at_strong_coupling() {
    for delta in [5.0, 9.0] {
        let error = solve(&double_well(1.0), 1.0, delta).unwrap_err();
        assert!(
            matches!(error, GeneralizedNaRefusal::NoMaximum { .. }),
            "Delta = {delta}: {error}"
        );
    }
}

/// Without a barrier the path stays near the crossing for long. The expansion counts too many
/// hops, 11 % above the square of the coupling, and the exact rate does not rise.
#[test]
fn a_distant_surface_is_not_used_for_more_than_two_hops() {
    let model = BiasedHarmonic { bias: 30.0 };
    let found = solve(&model, 12.0, 1e-4).unwrap();
    assert_close(found.rate_zr / golden_rule(30.0, 12.0), 1.0, 0.05, "rate");
    let error = solve(&model, 12.0, 0.05).unwrap_err();
    assert!(
        matches!(error, GeneralizedNaRefusal::NoRate { .. }),
        "{error}"
    );
}

/// The exact rates are the scattering rates of the same wells. The wells are flat behind their
/// minima, and at low temperature the exact rate is far above that of harmonic wells.
#[test]
fn cold_biased_wells_that_are_not_harmonic_have_no_rate() {
    for (bias, exact) in [(-8.0, 1.879_342e-36), (8.0, 1.315_227e-15)] {
        let found = solve(&BiasedFlat { bias }, 6.0, 1e-4).unwrap();
        assert_close(found.rate_zr / exact, 1.0, 0.06, &format!("bias = {bias}"));
    }
    // The paths of the last five are too close to an end of the imaginary time to search for
    // the minimum of c(0) around them. Without a refusal their rates are 0.05 to 0.54 of the
    // exact ones.
    let cold = [
        (-8.0, 12.0),
        (8.0, 12.0),
        (16.0, 12.0),
        (22.4, 6.0),
        (22.4, 12.0),
        (26.0, 6.0),
        (26.0, 12.0),
        (30.0, 6.0),
        (30.0, 12.0),
    ];
    for (bias, beta) in cold {
        let error = solve(&BiasedFlat { bias }, beta, 1e-4).unwrap_err();
        assert!(
            matches!(error, GeneralizedNaRefusal::Anharmonic { .. }),
            "bias = {bias}, beta = {beta}: {error}"
        );
    }
}

#[test]
fn the_first_model_stays_refused_at_very_low_temperature() {
    assert!(solve(&double_well(36.0), 36.0, 1e-4).is_err());
}

#[test]
fn the_golden_rule_of_biased_wells_agrees_with_its_limits() {
    for beta in [1.0, 6.0, 12.0] {
        let symmetric = golden_rule_analytic_rate_zr(&double_well(beta), 1e-4);
        let what = format!("beta = {beta}");
        assert_close(golden_rule(0.0, beta) / symmetric, 1.0, 1e-12, &what);
        // Detailed balance of the forward and the backward rate, here and past the
        // activationless reaction at a bias of 32.
        for bias in [8.0, 22.4, 33.0] {
            let ratio = golden_rule(bias, beta) / golden_rule(-bias, beta);
            assert_close(ratio.ln() / (beta * bias), 1.0, 1e-12, &what);
        }
    }
    assert_close(golden_rule(22.4, 6.0) / 5.308_346_5e-11, 1.0, 1e-8, "value");
    // sinh(750) exceeds the range of f64.
    assert!(golden_rule(-0.1, 1500.0).is_finite());
}
