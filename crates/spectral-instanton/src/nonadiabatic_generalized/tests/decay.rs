//! The exact rate of biased wells from the decay widths of the reactant.

use super::super::*;
use super::assert_close;

fn wells(x0: f64, bias: f64) -> BiasedDoubleHarmonic {
    BiasedDoubleHarmonic {
        hbar: 1.0,
        mass: 1.0,
        omega: 1.0,
        x0,
        bias,
    }
}

/// Separate code found the levels with a banded solver and one extrapolation less.
#[test]
fn the_rate_agrees_with_separate_code() {
    for (x0, bias, beta, delta, expected) in [
        (3.7729, 8.9596, 14.4126, 0.7258, 6.2256e-8),
        (3.776, 12.6626, 5.0011, 0.6802, 1.5434e-4),
        (2.8064, -3.0003, 13.3571, 0.3415, 4.1056e-25),
    ] {
        let found = biased_decay_width_rate(&wells(x0, bias), beta, delta).unwrap();
        assert_close(found.rate_zr / expected, 1.0, 2e-3, &format!("x0 = {x0}"));
        assert!(found.mesh_error < 1e-4 && found.error() < 0.03, "{found:?}");
        assert_eq!(found.end < 0.0, bias < 0.0);
        assert!(found.end.abs() < x0 && found.end.abs() > 0.9 * x0);
    }
}

/// The rate falls by 75 orders of magnitude here, and no level loses its width in rounding
/// errors.
#[test]
fn weak_coupling_gives_the_golden_rule() {
    for (x0, bias, beta) in [(4.0, 22.4, 6.0), (4.0, 22.4, 40.0), (5.0, -20.0, 24.0)] {
        let model = wells(x0, bias);
        let found = biased_decay_width_rate(&model, beta, 1e-3).unwrap();
        let expected = biased_golden_rule_rate_zr(&model, beta, 1e-3);
        let what = format!("x0 = {x0}, bias = {bias}, beta = {beta}");
        assert_close(found.rate_zr / expected, 1.0, 0.015, &what);
    }
}

/// Hot levels leave on the upper adiabatic surface too. Without that flux the rate is 0.5 %
/// too small in the first case, and in the second it does not show how it depends on the end
/// of the potentials.
#[test]
fn hot_levels_leave_on_both_surfaces() {
    // From `projected_two_channel_flux_side_rate`, which counts a wide level only once.
    let expected = 7.1672e-3;
    let found = biased_decay_width_rate(&wells(2.0, 0.0), 1.0, 0.3).unwrap();
    let rate = found.rate_zr * (1.0 - found.level_error);
    assert_close(rate / expected, 1.0, 2e-3, "rate without the wide levels");
    let error = biased_decay_width_rate(&wells(2.0, 0.0), 0.8, 0.1).unwrap_err();
    assert!(error.to_string().contains("from the position"), "{error}");
}

#[test]
fn the_rate_does_not_depend_on_the_units() {
    let expected = biased_decay_width_rate(&wells(2.5, 2.6), 5.9, 0.52).unwrap();
    let (hbar, mass, omega) = (0.7_f64, 1.3_f64, 0.9_f64);
    let (length, energy) = ((hbar / (mass * omega)).sqrt(), hbar * omega);
    let model = BiasedDoubleHarmonic {
        hbar,
        mass,
        omega,
        x0: 2.5 * length,
        bias: 2.6 * energy,
    };
    let found = biased_decay_width_rate(&model, 5.9 / energy, 0.52 * energy).unwrap();
    assert_close(
        found.rate_zr / (expected.rate_zr * omega),
        1.0,
        1e-9,
        "rate",
    );
    assert_close(found.end / (expected.end * length), 1.0, 1e-9, "end");
}

#[test]
fn a_rate_without_separate_levels_is_refused() {
    // The coupling leaves one minimum, and the inverted regime has one.
    for (model, delta) in [(wells(1.0, 0.0), 1.5), (wells(2.0, 9.0), 0.1)] {
        let error = biased_decay_width_rate(&model, 5.0, delta).unwrap_err();
        assert!(error.to_string().contains("no two minima"), "{error}");
    }
    let error = biased_decay_width_rate(&wells(2.0, 1.0), 1.0, 1.0).unwrap_err();
    assert!(error.to_string().contains("wide"), "{error}");
    let error = biased_decay_width_rate(&wells(2.0, 1.0), 0.05, 0.1).unwrap_err();
    assert!(error.to_string().contains("more than 150"), "{error}");
    assert!(biased_decay_width_rate(&wells(2.0, 1.0), -1.0, 0.1).is_err());
}

/// The lowest level has most of the rate, and a strong coupling moved it so far that its search
/// lost it. It decays within a vibration here, so these rates are refused, but with the right size.
#[test]
fn a_strong_coupling_keeps_the_lowest_level() {
    // The sum of the widths from complex scaling.
    for (x0, bias, beta, delta, expected) in [
        (4.727, 13.181, 5.993, 8.317, 2.2608e4),
        (4.263, 8.204, 6.73, 7.827, 4.9773e4),
    ] {
        let error = biased_decay_width_rate(&wells(x0, bias), beta, delta).unwrap_err();
        let text = error.to_string();
        let found = text.split_whitespace().find_map(|word| word.parse().ok());
        let found: f64 = found.unwrap();
        assert_close(found / expected, 1.0, 0.01, &text);
        assert!(text.contains("from levels that are wide"), "{text}");
    }
}
