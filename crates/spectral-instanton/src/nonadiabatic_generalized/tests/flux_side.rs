//! Exact rate with all energies: the scattering rate, bound states, convergence and units.

use super::super::*;
use super::{assert_close, other_units};

fn rate(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    opts: &ExactFluxSideOptions,
) -> ExactFluxSideRate {
    exact_two_channel_flux_side_rate(model, delta, opts).unwrap()
}

/// Hardly any energy is below the asymptotes at these couplings.
#[test]
fn weak_coupling_has_the_scattering_rate() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [1e-3, 1e-2, 0.1, 0.25, 0.5, 1.0] {
        let found = rate(&model, delta, &ExactFluxSideOptions::default());
        let scattering = ExactScatteringOptions::default();
        let expected = exact_two_channel_scattering_rate(&model, delta, &scattering).unwrap();
        let error = (found.rate_zr / expected - 1.0).abs();
        assert!(
            error < 2e-3 && found.plateau_error < 5e-3,
            "Delta = {delta}: {found:?} against {expected:e}"
        );
        assert!((0.0..=LARGEST_ROUNDING).contains(&found.rounding_error));
    }
}

/// The expected values are the golden rule with the energy-normalized wave functions of
/// the two diabatic states, parabolic cylinder functions on one side of each well and
/// waves on the other, in 30 digits.
#[test]
fn a_rate_below_the_rounding_limit_is_refused_and_has_a_scattering_rate() {
    for (x0, expected) in [(4.0, 1.959_371_7e-22), (6.0, 2.365_78e-38)] {
        let model = ZarotiadisDoubleHarmonic {
            x0,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        let all_energies = ExactFluxSideOptions::default();
        let error = exact_two_channel_flux_side_rate(&model, 1e-4, &all_energies).unwrap_err();
        assert!(matches!(error, SiError::Runtime(_)), "{error:?}");
        assert!(error.to_string().contains("rounding limit"), "{error}");
        let scattering = ExactScatteringOptions::default();
        let found = exact_two_channel_scattering_rate(&model, 1e-4, &scattering).unwrap();
        assert_close(found / expected, 1.0, 1e-4, &format!("x0 = {x0}"));
    }
}

/// The expected values are from another calculation: scattering at all energies above the
/// minimum of the lower adiabatic surface, whose potentials stay constant behind the two
/// minima. The states of the wells are not bound there, and the plateau is flat. Here they
/// tunnel back, which adds up to 14 % to the value at the last time of the plateau.
#[test]
fn strong_coupling_adds_the_energies_below_the_asymptotes() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for (delta, open_wells, share) in [
        (3.0, 1.131_876e-11, 0.02),
        (4.0, 4.399_995e-10, 0.05),
        (5.0, 3.066_840e-8, 0.09),
        (6.0, 3.559_388e-6, 0.16),
    ] {
        let found = rate(&model, delta, &ExactFluxSideOptions::default());
        let scattering = ExactScatteringOptions::default();
        let above = exact_two_channel_scattering_rate(&model, delta, &scattering).unwrap();
        let what = format!("Delta = {delta}: {found:?}, above the asymptotes {above:e}");
        assert!(
            (found.rate_zr / open_wells - 1.0).abs() < found.plateau_error.min(0.01),
            "{what}"
        );
        assert!(found.plateau_error < 0.16, "{what}");
        assert!(above / found.rate_zr < 1.0 - share, "{what}");
    }
}

/// The exact rate is the same for every dividing surface.
#[test]
fn the_surface_does_not_change_the_rate() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [0.1, 0.5, 3.0, 5.0] {
        let expected = rate(&model, delta, &ExactFluxSideOptions::default());
        for surface in [0.125, 0.1875] {
            let opts = ExactFluxSideOptions {
                surface,
                ..Default::default()
            };
            let found = rate(&model, delta, &opts);
            assert!(
                (found.rate_zr / expected.rate_zr - 1.0).abs() < 2e-3,
                "Delta = {delta}, surface {surface}: {found:?} against {expected:?}"
            );
        }
    }
}

#[test]
fn rate_is_converged_with_box_elements_and_energies() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let base = ExactFluxSideOptions::default();
    for delta in [0.1, 3.0, 6.0] {
        let expected = rate(&model, delta, &base).rate_zr;
        for (name, opts) in [
            ("box", ExactFluxSideOptions { wall: 72.0, ..base }),
            (
                "elements",
                ExactFluxSideOptions {
                    element: 1.0,
                    ..base
                },
            ),
            (
                "energies",
                ExactFluxSideOptions {
                    e_max: 10.0,
                    ..base
                },
            ),
        ] {
            let found = rate(&model, delta, &opts).rate_zr;
            assert_close(
                found / expected,
                1.0,
                1e-5,
                &format!("Delta = {delta}, {name}"),
            );
        }
    }
}

#[test]
fn rate_does_not_depend_on_the_units() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let opts = ExactFluxSideOptions::default();
    for delta in [0.25, 3.0] {
        let expected = rate(&model, delta, &opts).rate_zr;
        for (time, energy) in [(1e4, 1e-8), (1e-6, 1e12)] {
            let scaled = other_units(&model, time, energy);
            let found = time * rate(&scaled, delta * energy, &opts).rate_zr;
            let what = format!("Delta = {delta}, time unit {time:e}");
            assert_close(found / expected, 1.0, 1e-6, &what);
        }
    }
}

/// At `beta = 12` separate code gave 0.77e-12 at the time 4 and 0.90e-12 at 22 for a
/// coupling of 3. At 5 and 6 the value grows two to four times.
#[test]
fn a_value_that_does_not_settle_is_no_rate() {
    let model = ZarotiadisDoubleHarmonic {
        beta: 12.0,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let base = ExactFluxSideOptions::default();
    let found = rate(&model, 3.0, &base);
    for other in [0.77e-12, 0.90e-12] {
        let change = (other / found.rate_zr - 1.0).abs();
        assert!(change < 1.05 * found.plateau_error, "{other}: {found:?}");
    }
    for (delta, largest) in [(1.0, 0.05), (2.0, 0.06), (3.0, 0.14)] {
        let error = rate(&model, delta, &base).plateau_error;
        assert!(error < largest, "Delta = {delta}: {error}");
    }
    for delta in [5.0, 6.0] {
        let error = exact_two_channel_flux_side_rate(&model, delta, &base).unwrap_err();
        assert!(matches!(error, SiError::Runtime(_)), "{error:?}");
        assert!(
            error.to_string().contains("does not settle with time"),
            "{error}"
        );
    }
}

/// The bound states tunnel back and forth so fast that the correlation function changes sign.
#[test]
fn a_negative_correlation_function_is_no_rate() {
    let model = ZarotiadisDoubleHarmonic {
        x0: 6.0,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let opts = ExactFluxSideOptions::default();
    let error = exact_two_channel_flux_side_rate(&model, 15.0, &opts).unwrap_err();
    assert!(error.to_string().contains("no plateau"), "{error}");
}

#[test]
fn a_rate_that_underflows_is_refused() {
    let model = ZarotiadisDoubleHarmonic {
        beta: 1e6,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let opts = ExactFluxSideOptions::default();
    let error = exact_two_channel_flux_side_rate(&model, 1e-4, &opts).unwrap_err();
    assert!(error.to_string().contains("range"), "{error}");
}

#[test]
fn options_that_miss_the_rate_are_an_error() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let base = ExactFluxSideOptions::default();
    let low = ExactFluxSideOptions { e_max: 2.0, ..base };
    let error = exact_two_channel_flux_side_rate(&model, 0.25, &low).unwrap_err();
    assert!(error.to_string().contains("e_max"), "{error}");
    for opts in [
        ExactFluxSideOptions { wall: 0.0, ..base },
        ExactFluxSideOptions {
            element: -1.0,
            ..base
        },
        ExactFluxSideOptions {
            time: f64::NAN,
            ..base
        },
        ExactFluxSideOptions {
            surface: -0.1,
            ..base
        },
    ] {
        let found = exact_two_channel_flux_side_rate(&model, 0.25, &opts);
        assert!(found.is_err(), "{opts:?}: {found:?}");
    }
}

/// With walls at 52 particles are back from them at 19.3 for wells at 6, which changed the
/// last value of the plateau by 10 %.
#[test]
fn no_particle_comes_back_from_the_walls_before_the_plateau_ends() {
    let model = ZarotiadisDoubleHarmonic {
        x0: 6.0,
        beta: 2.0,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let found = rate(&model, 6.0, &ExactFluxSideOptions::default());
    assert!(found.plateau_error < 0.01, "{found:?}");
}

/// Rates of separate code for the same open product: up to a coupling of 4 by scattering and
/// the widths of the levels below the asymptotes, which has no time in it, and at 6 as a
/// mean over the times 10 to 26. At `beta = 12` and a coupling of 1.5 the value at the time
/// 10 is 4 % too low, more than it changes afterwards. At a coupling of 1 the end of the
/// potentials is 0.008 before the well, and a mesh element of this length made the rate
/// three to six times too large.
#[test]
fn the_projected_rate_has_a_plateau_where_the_exact_one_has_none() {
    let opts = ExactFluxSideOptions::default();
    for (beta, delta, expected, largest) in [
        (12.0, 1.0, 5.918e-16, 0.08),
        (12.0, 1.5, 2.941e-15, 0.07),
        (10.0, 3.0, 9.403e-13, 0.05),
        (12.0, 4.0, 9.107e-11, 0.13),
        (12.0, 6.0, 2.12e-5, 0.31),
    ] {
        let model = ZarotiadisDoubleHarmonic {
            beta,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        let found = projected_two_channel_flux_side_rate(&model, delta, &opts).unwrap();
        let change = (found.rate_zr / expected - 1.0).abs();
        assert!(
            change < found.error() && found.error() < largest,
            "beta = {beta}, Delta = {delta}: {change} {found:?}"
        );
        let end = (16.0 - delta * delta / 16.0_f64).sqrt();
        assert!((found.freeze - end).abs() < 1e-12, "{found:?}");
    }
}

#[test]
fn a_surface_without_a_product_minimum_has_no_projected_rate() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for (delta, reason) in [(15.9, "dividing surface"), (16.0, "no product minimum")] {
        let error =
            projected_two_channel_flux_side_rate(&model, delta, &ExactFluxSideOptions::default())
                .unwrap_err();
        assert!(matches!(error, SiError::Value(_)), "{error:?}");
        assert!(error.to_string().contains(reason), "{error}");
    }
}

/// The error of the end compares two ends, and both have to be in the box. A hot rate
/// without an average over the time settles so early that the walls leave no room.
#[test]
fn walls_close_to_the_end_of_the_potentials_have_no_projected_rate() {
    let model = ZarotiadisDoubleHarmonic {
        beta: 0.05,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let opts = ExactFluxSideOptions {
        e_max: 600.0,
        width: 0.0,
        ..ExactFluxSideOptions::at_time(0.05)
    };
    let error = projected_two_channel_flux_side_rate(&model, 0.16, &opts).unwrap_err();
    assert!(matches!(error, SiError::Value(_)), "{error:?}");
    assert!(error.to_string().contains("no room"), "{error}");
}
