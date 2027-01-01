//! Log-domain forms shared by the transmission, crossover and reweighting
//! modules.
//!
//! `rgsafemath_core` owns the primitives (`log_add_exp_certified`,
//! `log_sum_exp_certified`, `log_sinh_positive`) and callers use those
//! directly. A hand-written `max + ln(e^{a−max} + e^{b−max})` is NaN at
//! `a = b = −∞`, where the sum is zero and its logarithm `−∞`. The two
//! compositions below are the ones the core does not export.

use rgsafemath_core::log_add_exp_certified;

/// `ln cosh x`, finite for every finite `x`.
pub(crate) fn log_cosh(x: f64) -> f64 {
    log_add_exp_certified(x, -x) - std::f64::consts::LN_2
}

/// `ln(1 + eˣ)`, to full relative precision in the tail `x → −∞`.
pub(crate) fn softplus(x: f64) -> f64 {
    log_add_exp_certified(0.0, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::log_sum_exp_certified;

    const INF: f64 = f64::INFINITY;

    /// The limits every caller relies on: an empty channel is `−∞`, not NaN.
    #[test]
    fn an_empty_sum_is_minus_infinity_and_nan_is_not_absorbed() {
        assert_eq!(log_add_exp_certified(-INF, -INF), -INF);
        assert_eq!(log_add_exp_certified(-INF, -3.5), -3.5);
        assert_eq!(log_add_exp_certified(2.25, -INF), 2.25);
        assert_eq!(log_sum_exp_certified(&[]), -INF);
        assert_eq!(log_sum_exp_certified(&[-INF, -INF, -INF]), -INF);
        assert_eq!(log_sum_exp_certified(&[-INF, 1.5]), 1.5);
        assert!(log_add_exp_certified(f64::NAN, -INF).is_nan());
        assert!(log_sum_exp_certified(&[0.0, f64::NAN]).is_nan());
        // `e^{-50}` is far below half an ulp of 10 and must not change it.
        assert_eq!(log_add_exp_certified(10.0, -40.0), 10.0);
    }

    /// `ln cosh x` and `ln(1 + eˣ)` against the direct formulas where those
    /// do not overflow, and against their asymptotes where they do.
    #[test]
    fn the_compositions_match_the_direct_formulas_and_their_asymptotes() {
        for x in [0.0, 1.0e-9, 0.3, 1.0, 4.5, 30.0, 700.0] {
            // The composed form subtracts ln 2, so its error is absolute: a
            // few ulps of the larger of ln 2 and |x|.
            let bound = 4.0 * f64::EPSILON * (1.0 + x);
            assert!((log_cosh(x) - f64::cosh(x).ln()).abs() <= bound, "{x}");
            assert_eq!(log_cosh(x), log_cosh(-x), "{x}");
        }
        assert_eq!(log_cosh(1.0e4), 1.0e4 - std::f64::consts::LN_2);
        for x in [-30.0, -2.5, -0.1, 0.0, 0.1, 2.5, 30.0] {
            let direct = f64::exp(x).ln_1p();
            assert!(
                (softplus(x) - direct).abs() <= 4.0 * f64::EPSILON * direct,
                "{x}"
            );
        }
        assert_eq!(softplus(-INF), 0.0);
        assert_eq!(softplus(1.0e4), 1.0e4);
        // Relative precision in the tail: ln(1 + e^{-700}) = e^{-700}.
        assert_eq!(softplus(-700.0), f64::exp(-700.0).ln_1p());
    }
}
