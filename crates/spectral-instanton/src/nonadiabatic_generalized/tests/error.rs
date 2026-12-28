//! The estimate of the whole error against exact rates.

use super::super::*;
use super::predissociation::{hydride, instanton, HYDROGEN};

/// Cases whose exact rate is only just inside the estimate, with the exact rate and its own
/// error. The margin is 0.10 in the first one, which has a `next_order` above its limit in the
/// estimate, and 0.01 in the second one. The exact rates of these two are from complex scaling
/// of the bond length.
#[test]
fn the_whole_error_holds_the_exact_rate() {
    let well = |x0: f64, beta: f64, delta: f64| {
        let model = ZarotiadisDoubleHarmonic {
            x0,
            beta,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        lobatto_generalized_na_rate(&model, beta, delta, &GeneralizedLobattoOptions::default())
    };
    let biased = |x0: f64, bias: f64, beta: f64, delta: f64| {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0,
            bias,
        };
        lobatto_generalized_na_rate(&model, beta, delta, &GeneralizedLobattoOptions::default())
    };
    let bond =
        |isotope: f64, kelvin: f64, coupling: f64| instanton(&hydride(isotope), kelvin, coupling);
    for (case, found, exact, exact_error) in [
        (
            "SH, 250 K, 10",
            bond(HYDROGEN, 250.0, 10.0),
            9.519_36e-13,
            0.0001,
        ),
        (
            "SH, 336 K, 30",
            bond(HYDROGEN, 336.0, 30.0),
            4.346_87e-11,
            0.0001,
        ),
        (
            "wells 4, 12, 0.01",
            well(4.0, 12.0, 0.01),
            3.118_260_3e-20,
            0.0003,
        ),
        (
            "wells 3, 10, 1e-4",
            well(3.0, 10.0, 1e-4),
            8.765_514_4e-18,
            0.0003,
        ),
        (
            "wells 2, 6, 0.1",
            well(2.0, 6.0, 0.1),
            1.261_755_5e-6,
            0.0078,
        ),
        (
            "wells 4, 6, 0.5",
            well(4.0, 6.0, 0.5),
            5.513_784_4e-15,
            0.0010,
        ),
        (
            "wells 4, 8, 2",
            well(4.0, 8.0, 2.0),
            6.425_583_3e-14,
            0.0102,
        ),
        (
            "biased wells 2.8, 6.9, 0.65",
            biased(2.79972, 3.85981, 6.94585, 0.646308),
            4.37234e-05,
            0.0052,
        ),
    ] {
        let found = found.unwrap_or_else(|error| panic!("{case}: {error}"));
        let distance = (exact / found.rate_zr - 1.0).abs();
        let error = found.relative_error();
        assert!(
            distance <= error + exact_error,
            "{case}: the exact rate is {distance:.3} from the rate, with an error of {error:.3}"
        );
    }
}

/// Biased wells at weak coupling whose exact rate was outside the estimate. The surface is
/// halfway to the wells, and in the second case the expansion counts too many hops.
#[test]
fn the_known_excess_at_weak_coupling_is_taken_out_of_the_rate() {
    for (x0, bias, beta, delta, exact, exact_error) in [
        (
            3.700_096,
            14.831_215,
            4.990_806,
            0.022_321_53,
            8.8741e-7,
            0.0015,
        ),
        (
            2.114_604,
            -7.270_511,
            4.660_079,
            0.077_068_31,
            8.7006e-19,
            0.0191,
        ),
        (
            4.189_770,
            16.784_265,
            6.588_095,
            0.034_245_59,
            7.1596e-8,
            0.0012,
        ),
        (
            3.570_905,
            8.236_873,
            5.791_857,
            0.020_063_82,
            7.3466e-9,
            0.0033,
        ),
    ] {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0,
            bias,
        };
        let options = GeneralizedLobattoOptions::default();
        let rate = lobatto_generalized_na_rate(&model, beta, delta, &options).unwrap();
        let correction = rate.correction.unwrap();
        let distance = (exact / rate.rate_zr - 1.0).abs();
        let without = (exact * (1.0 + correction) / rate.rate_zr - 1.0).abs();
        assert!(correction < 0.0 && distance < without, "{x0}: {correction}");
        assert!(
            distance < rate.relative_error() + exact_error,
            "{x0}: {distance}"
        );
        assert_eq!(rate.surface_error(), rate.correction_left.map(f64::abs));

        let given = GeneralizedLobattoOptions {
            xa_grid: vec![rate.x_alpha_star],
            refine_xa: false,
            ..options
        };
        let of_surface = lobatto_generalized_na_rate(&model, beta, delta, &given).unwrap();
        assert!(of_surface.correction.is_none());
        let ratio = rate.rate_zr / of_surface.rate_zr;
        assert!((ratio - 1.0 - correction).abs() < 1e-3, "{x0}: {ratio}");
    }
}
