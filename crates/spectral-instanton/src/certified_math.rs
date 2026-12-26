#[cfg(test)]
use maryada::{EnclosureOps, Interval, IntervalOps};

#[cfg(test)]
use crate::error::SiError;

/// Relative-error steps charged for one elementary evaluation, each a unit
/// roundoff.
///
/// The certified routes take `exp`, `ln`, `ln1p`, `acos` and `atan2` from
/// `rgsafemath-core`. The measured error of the first three stays below
/// [`rgsafemath_core::elem::ELEM_CERTIFIED_MAX_ULP`]. The other two also round
/// the argument of an arctangent, and stay below six steps. The trigonometric,
/// hyperbolic and inverse hyperbolic functions come from the pinned libm,
/// whose sources document worst cases up to two ULP, which is four steps.
/// Eight steps cover them all.
pub(crate) const ELEMENTARY_STEPS: usize = 8;

pub(crate) fn charged_steps(steps: usize) -> Option<usize> {
    steps.checked_mul(ELEMENTARY_STEPS)
}

#[cfg(test)]
fn checked_interval(value: Interval, what: &str) -> Result<Interval, SiError> {
    if !value.inf().is_finite() || !value.sup().is_finite() {
        return Err(SiError::runtime(format!("{what} was not finite")));
    }
    Ok(value)
}

#[cfg(test)]
pub(crate) fn exp(value: Interval, what: &str) -> Result<Interval, SiError> {
    checked_interval(value.exp(), what)
}

#[cfg(test)]
pub(crate) fn log(value: Interval, what: &str) -> Result<Interval, SiError> {
    checked_interval(value.log(), what)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mpmath_oracles_require_multi_ulp_exp_and_log_enclosures() {
        // mpmath 1.4.1 with mp.dps=200 gives adjacent binary64 brackets
        // [0x1.9b8bdcea90086p-73, 0x1.9b8bdcea90087p-73] for exp(-50.125).
        let exp_oracle_lower = f64::from_bits(4_281_156_046_147_879_046);
        let exp_oracle_upper = f64::from_bits(4_281_156_046_147_879_047);
        let exp_enclosure =
            exp(Interval::new(-50.125, -50.125), "the exponential oracle").expect("exp");
        assert!(exp_enclosure.contains(exp_oracle_lower));
        assert!(exp_enclosure.contains(exp_oracle_upper));
        assert!(exp_enclosure.sup().to_bits() - exp_enclosure.inf().to_bits() >= 2);

        // mpmath gives [0x1.fffffffffffffp-53, 0x1.0000000000000p-52]
        // for ln(1 + 2^-52).
        let argument = f64::from_bits(1.0_f64.to_bits() + 1);
        let log_oracle_lower = f64::from_bits(4_372_995_238_176_751_615);
        let log_oracle_upper = f64::from_bits(4_372_995_238_176_751_616);
        let log_enclosure =
            log(Interval::new(argument, argument), "the logarithm oracle").expect("log");
        assert!(log_enclosure.contains(log_oracle_lower));
        assert!(log_enclosure.contains(log_oracle_upper));
        assert!(log_enclosure.sup().to_bits() - log_enclosure.inf().to_bits() >= 2);
    }

    #[test]
    fn certified_routes_charge_elementary_error_without_ballooning() {
        let barrier = crate::quantum_rate::Eckart::from_opacity(20.0, 300.0).expect("barrier");
        let exact =
            crate::quantum_rate::exact_eckart_rate(&barrier, 300.0).expect("exact Eckart rate");
        assert!(exact.bar > 7.5833e-11 && exact.bar < 1.0e-9);

        let gaussian =
            crate::net_saddle::gaussian_actions(4.0, 1.0, 2.0).expect("Gaussian actions");
        assert!(gaussian.bar > 2.0e-11 && gaussian.bar < 1.0e-9);

        let fourth = crate::net_saddle::gaussian_fourth(4.0, 1.0, 2.0).expect("Gaussian fourth");
        assert!(fourth.bar > 1.0e-10 && fourth.bar < 1.0e-8);
    }
}
