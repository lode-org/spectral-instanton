//! One step of outward rounding for the elementary operations.
//!
//! Each function returns a binary64 on the named side of the exact result, at
//! most one step away from it. The step is taken only when the rounding error
//! has the wrong sign, so an exact result is unchanged.
//!
//! A NaN argument produces a NaN. An infinite argument produces the IEEE-754
//! result, so an infinity stays infinite. A finite sum that overflows above
//! [`f64::MAX`] is [`f64::INFINITY`] upward and [`f64::MAX`] downward. A finite
//! sum that overflows below `-f64::MAX` is `-f64::MAX` upward and
//! [`f64::NEG_INFINITY`] downward.
//!
//! Sums take their error from [`rgsafemath_core::eft::two_sum`], which is exact
//! whenever the rounded sum is finite. Products take theirs from
//! [`rgsafemath_core::eft::two_prod`] while that residual is a normal value.
//! [`two_prod`](rgsafemath_core::eft::two_prod) documents the Veltkamp split for
//! unbiased exponents in `[-400, 400]` and an integer residual outside that
//! band; the residual of a product is a binary64 when it does not underflow.
//! The smallest such product is [`EXACT_PRODUCT`], `f64::MIN_POSITIVE /
//! f64::EPSILON.powi(2)`. Below it, and for every quotient and square root, the
//! sign comes from the integer significands: `a * b - p` for a product,
//! `(q * d - n) / d` for a quotient `q = n / d`, and `root^2 - x` for a root.

use rgsafemath_core::eft::{two_prod, two_sum};
use rgsafemath_core::ln1p_certified;

/// Smallest product magnitude whose [`two_prod`] residual cannot underflow.
pub(crate) const EXACT_PRODUCT: f64 = f64::MIN_POSITIVE / (f64::EPSILON * f64::EPSILON);

/// Sum at or above the exact sum.
#[must_use]
pub(crate) fn add_up(left: f64, right: f64) -> f64 {
    directed_sum(left, right, true)
}

/// Difference at or below the exact difference.
#[must_use]
pub(crate) fn sub_down(left: f64, right: f64) -> f64 {
    directed_sum(left, -right, false)
}

/// Product at or above the exact product.
#[must_use]
pub(crate) fn mul_up(left: f64, right: f64) -> f64 {
    directed_product(left, right, true)
}

/// Product at or below the exact product.
#[must_use]
pub(crate) fn mul_down(left: f64, right: f64) -> f64 {
    directed_product(left, right, false)
}

/// Quotient at or above the exact quotient.
#[must_use]
pub(crate) fn div_up(numerator: f64, denominator: f64) -> f64 {
    directed_quotient(numerator, denominator, true)
}

/// Quotient at or below the exact quotient.
#[must_use]
pub(crate) fn div_down(numerator: f64, denominator: f64) -> f64 {
    directed_quotient(numerator, denominator, false)
}

/// Square root at or above the exact root.
#[must_use]
pub(crate) fn sqrt_up(value: f64) -> f64 {
    directed_sqrt(value, true)
}

/// Square root at or below the exact root.
#[must_use]
pub(crate) fn sqrt_down(value: f64) -> f64 {
    directed_sqrt(value, false)
}

/// `-ln(1 - x)` at or above the exact value, for `x` in `[0, 1]`.
///
/// The value is zero at `x = 0`, infinite at `x = 1` and NaN outside the
/// interval. The tests of rgsafemath hold the error of [`ln1p_certified`] under
/// [`rgsafemath_core::elem::ELEM_CERTIFIED_MAX_ULP`], which is less than the
/// one step taken here. That limit is measured and not proved. Unlike the other
/// functions of this module, the step is always taken for `0 < x < 1`, because
/// the sign of that error is unknown.
#[must_use]
pub(crate) fn neg_ln_one_minus_up(x: f64) -> f64 {
    if !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    (-ln1p_certified(-x)).next_up()
}

fn directed_sum(left: f64, right: f64, upward: bool) -> f64 {
    if !left.is_finite() || !right.is_finite() {
        return left + right;
    }
    let (sum, error) = two_sum(left, right);
    if !sum.is_finite() {
        return overflow_step(sum, upward);
    }
    let sign = if error > 0.0 {
        1
    } else if error < 0.0 {
        -1
    } else {
        0
    };
    step(sum, sign, upward)
}

fn directed_product(left: f64, right: f64, upward: bool) -> f64 {
    if !left.is_finite() || !right.is_finite() {
        return left * right;
    }
    let (product, error) = two_prod(left, right);
    if !product.is_finite() {
        return overflow_step(product, upward);
    }
    let sign = if product.abs() >= EXACT_PRODUCT && error.is_finite() {
        if error > 0.0 {
            1
        } else if error < 0.0 {
            -1
        } else {
            0
        }
    } else {
        // A residual below EXACT_PRODUCT can flush to zero. The significands
        // still give the sign of `left * right - product`.
        product_residual_sign(left, right, product)
    };
    step(product, sign, upward)
}

fn directed_quotient(numerator: f64, denominator: f64, upward: bool) -> f64 {
    if !numerator.is_finite() || !denominator.is_finite() || denominator == 0.0 {
        return numerator / denominator;
    }
    let quotient = numerator / denominator;
    if !quotient.is_finite() {
        return overflow_step(quotient, upward);
    }
    // `quotient - exact = (quotient * denominator - numerator) / denominator`.
    let residual = product_residual_sign(quotient, denominator, numerator);
    let denominator_sign = if denominator > 0.0 { 1 } else { -1 };
    let exact_minus_quotient = -residual * denominator_sign;
    step(quotient, exact_minus_quotient, upward)
}

fn directed_sqrt(value: f64, upward: bool) -> f64 {
    if !(value >= 0.0) || !value.is_finite() {
        return value.sqrt();
    }
    let root = value.sqrt();
    if !root.is_finite() {
        return root;
    }
    // A positive `root^2 - value` means the computed root is too large.
    let exact_minus_root = -product_residual_sign(root, root, value);
    step(root, exact_minus_root, upward)
}

/// `sign` is the sign of `exact - rounded`.
fn step(rounded: f64, sign: i32, upward: bool) -> f64 {
    if upward {
        if sign > 0 {
            rounded.next_up()
        } else {
            rounded
        }
    } else if sign < 0 {
        rounded.next_down()
    } else {
        rounded
    }
}

fn overflow_step(rounded: f64, upward: bool) -> f64 {
    if upward {
        rounded.next_up()
    } else {
        rounded.next_down()
    }
}

/// Sign of `left * right - reference` from the integer significands.
fn product_residual_sign(left: f64, right: f64, reference: f64) -> i32 {
    let (left_sig, left_exp) = significand(left);
    let (right_sig, right_exp) = significand(right);
    let (reference_sig, reference_exp) = significand(reference);
    compare_scaled(
        left_sig * right_sig,
        left_exp + right_exp,
        reference_sig,
        reference_exp,
    )
}

/// `value = significand * 2^exponent`, with `significand` an integer of at most 53 bits.
fn significand(value: f64) -> (i128, i32) {
    let bits = value.to_bits();
    let negative = bits >> 63 != 0;
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let fraction = (bits & ((1u64 << 52) - 1)) as i128;
    let (magnitude, exponent) = if raw_exp == 0 {
        (fraction, -1074)
    } else {
        ((1i128 << 52) | fraction, raw_exp - 1023 - 52)
    };
    if negative {
        (-magnitude, exponent)
    } else {
        (magnitude, exponent)
    }
}

/// Sign of `left * 2^left_exp - right * 2^right_exp`.
fn compare_scaled(mut left: i128, mut left_exp: i32, mut right: i128, mut right_exp: i32) -> i32 {
    make_odd(&mut left, &mut left_exp);
    make_odd(&mut right, &mut right_exp);
    if left == right && left_exp == right_exp {
        return 0;
    }
    if left == 0 {
        return -right.signum() as i32;
    }
    if right == 0 {
        return left.signum() as i32;
    }
    if left.signum() != right.signum() {
        return left.signum() as i32;
    }
    let sign = left.signum() as i32;
    let left_mag = left.unsigned_abs();
    let right_mag = right.unsigned_abs();
    let left_log = 127 - left_mag.leading_zeros();
    let right_log = 127 - right_mag.leading_zeros();
    let left_order = i64::from(left_exp) + i64::from(left_log);
    let right_order = i64::from(right_exp) + i64::from(right_log);
    if left_order != right_order {
        return if left_order > right_order {
            sign
        } else {
            -sign
        };
    }
    // The orders match, so the shift that aligns the exponents is the
    // difference of two bit indices and fits in a `u128`.
    let exp_gap = right_exp - left_exp;
    let (left_aligned, right_aligned) = if exp_gap >= 0 {
        (left_mag, right_mag << exp_gap as u32)
    } else {
        (left_mag << (-exp_gap) as u32, right_mag)
    };
    let magnitude = match left_aligned.cmp(&right_aligned) {
        core::cmp::Ordering::Greater => 1,
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
    };
    sign * magnitude
}

fn make_odd(significand: &mut i128, exponent: &mut i32) {
    if *significand == 0 {
        *exponent = 0;
        return;
    }
    let zeros = significand.unsigned_abs().trailing_zeros();
    *significand >>= zeros;
    *exponent += zeros as i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_results_keep_their_bits() {
        assert_eq!(add_up(1.0, 1.0), 2.0);
        assert_eq!(sub_down(1.0, 1.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(mul_up(1.5, 2.0), 3.0);
        assert_eq!(mul_down(1.5, 2.0), 3.0);
        assert_eq!(div_up(3.0, 2.0), 1.5);
        assert_eq!(div_down(3.0, 2.0), 1.5);
        assert_eq!(sqrt_up(4.0), 2.0);
        assert_eq!(sqrt_down(4.0), 2.0);
        assert_eq!(mul_up(0.0, 2.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(div_up(0.0, 2.0).to_bits(), 0.0_f64.to_bits());
        let tiny = f64::from_bits(1);
        assert_eq!(mul_up(tiny, 1.0).to_bits(), tiny.to_bits());
        assert_eq!(mul_down(tiny, 1.0).to_bits(), tiny.to_bits());
        assert_eq!(add_up(-0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn neg_ln_one_minus_up_is_above_the_exact_value_and_at_most_two_steps_away() {
        assert_eq!(neg_ln_one_minus_up(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(neg_ln_one_minus_up(1.0), f64::INFINITY);
        for outside in [-1e-300, 1.0_f64.next_up(), f64::NAN, f64::INFINITY] {
            assert!(neg_ln_one_minus_up(outside).is_nan(), "{outside}");
        }
        // The smallest binary64 at or above `-ln(1 - x)`, from mpmath at 1200 digits.
        for (x, ceiling) in [
            (5e-324, 1e-323),
            (1e-300, 1.0000000000000002e-300),
            (1e-17, 1.0000000000000002e-17),
            (1.1e-16, 1.1000000000000001e-16),
            (1.017e-06, 1.0170005171448507e-06),
            (0.001, 0.0010005003335835337),
            (0.1, 0.10536051565782631),
            (0.25, 0.28768207245178096),
            (0.5, 0.6931471805599454),
            (0.75, 1.3862943611198908),
            (0.999, 6.907755278982137),
            (0.9999999999999999, 36.73680056967711),
        ] {
            let up = neg_ln_one_minus_up(x);
            assert!(up >= ceiling, "{x:e}: {up:e} < {ceiling:e}");
            assert!(up <= ceiling.next_up(), "{x:e}: {up:e} > {ceiling:e}");
        }
    }

    #[test]
    fn nonfinite_inputs_follow_ieee_and_overflowing_sums_step_outward() {
        assert!(add_up(f64::NAN, 1.0).is_nan());
        assert!(add_up(1.0, f64::NAN).is_nan());
        assert!(sub_down(f64::NAN, 1.0).is_nan());
        assert!(mul_up(0.0, f64::NAN).is_nan());
        assert!(mul_up(f64::INFINITY, 0.0).is_nan());
        assert!(mul_down(f64::NAN, 2.0).is_nan());
        assert!(div_up(0.0, 0.0).is_nan());
        assert!(div_up(0.0, f64::NAN).is_nan());
        assert!(div_down(f64::NAN, 1.0).is_nan());
        assert!(sqrt_up(f64::NAN).is_nan());
        assert!(sqrt_up(-1.0).is_nan());
        assert!(sqrt_down(f64::NAN).is_nan());
        assert_eq!(add_up(f64::INFINITY, 1.0), f64::INFINITY);
        assert_eq!(add_up(f64::NEG_INFINITY, -1.0), f64::NEG_INFINITY);
        assert_eq!(sub_down(f64::NEG_INFINITY, 1.0), f64::NEG_INFINITY);
        assert_eq!(mul_up(f64::INFINITY, 2.0), f64::INFINITY);
        assert_eq!(mul_up(f64::NEG_INFINITY, -2.0), f64::INFINITY);
        assert_eq!(mul_down(f64::NEG_INFINITY, 2.0), f64::NEG_INFINITY);
        assert_eq!(div_up(1.0, 0.0), f64::INFINITY);
        assert_eq!(div_up(-1.0, 0.0), f64::NEG_INFINITY);
        assert_eq!(div_down(1.0, f64::INFINITY).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sqrt_up(f64::INFINITY), f64::INFINITY);
        assert_eq!(add_up(f64::MAX, f64::MAX), f64::INFINITY);
        assert_eq!(sub_down(f64::MAX, -f64::MAX), f64::MAX);
        assert_eq!(add_up(-f64::MAX, -f64::MAX), -f64::MAX);
        assert_eq!(sub_down(-f64::MAX, f64::MAX), f64::NEG_INFINITY);
        assert_eq!(mul_up(f64::MAX, 2.0), f64::INFINITY);
        assert_eq!(mul_down(f64::MAX, 2.0), f64::MAX);
        assert_eq!(div_up(f64::MAX, 0.5), f64::INFINITY);
        assert_eq!(div_down(f64::MAX, 0.5), f64::MAX);
    }

    #[test]
    fn random_pairs_stay_on_the_outward_side_of_the_exact_value() {
        let mut state = 0x1234_5678_9abc_def0_u64;
        for _ in 0..4096 {
            let left = random_finite(&mut state);
            let right = random_finite(&mut state);
            assert_outward_sum(left, right);
            assert_outward_product(left, right);
            if right != 0.0 {
                assert_outward_quotient(left, right);
            }
            let square = left.abs();
            assert_outward_root(square);
        }
    }

    #[test]
    fn two_prod_matches_the_integer_residual_above_the_exact_split() {
        let mut state = 0x0fed_cba9_8765_4321_u64;
        let mut checked = 0;
        for _ in 0..4096 {
            let left = random_finite(&mut state);
            let right = random_finite(&mut state);
            if !left.is_finite() || !right.is_finite() || left == 0.0 || right == 0.0 {
                continue;
            }
            let (product, error) = two_prod(left, right);
            if !product.is_finite() || product.abs() < EXACT_PRODUCT || !error.is_finite() {
                continue;
            }
            let sign = product_residual_sign(left, right, product);
            let error_sign = if error > 0.0 {
                1
            } else if error < 0.0 {
                -1
            } else {
                0
            };
            assert_eq!(
                error_sign, sign,
                "left {left:e} right {right:e} product {product:e} error {error:e}"
            );
            checked += 1;
        }
        assert!(checked > 0, "the sample never reached the exact split");
    }

    fn assert_outward_sum(left: f64, right: f64) {
        let up = add_up(left, right);
        let down = sub_down(left, -right);
        let mut oracle = LimbOracle::default();
        check_up(&mut oracle, up, |oracle, probe| {
            oracle.sum_versus(left, right, probe)
        });
        check_down(&mut oracle, down, |oracle, probe| {
            oracle.sum_versus(left, right, probe)
        });
    }

    fn assert_outward_product(left: f64, right: f64) {
        let up = mul_up(left, right);
        let down = mul_down(left, right);
        let mut oracle = LimbOracle::default();
        check_up(&mut oracle, up, |oracle, probe| {
            oracle.product_versus(left, right, probe)
        });
        check_down(&mut oracle, down, |oracle, probe| {
            oracle.product_versus(left, right, probe)
        });
    }

    fn assert_outward_quotient(numerator: f64, denominator: f64) {
        let up = div_up(numerator, denominator);
        let down = div_down(numerator, denominator);
        let mut oracle = LimbOracle::default();
        check_up(&mut oracle, up, |oracle, probe| {
            oracle.quotient_versus(numerator, denominator, probe)
        });
        check_down(&mut oracle, down, |oracle, probe| {
            oracle.quotient_versus(numerator, denominator, probe)
        });
    }

    fn assert_outward_root(value: f64) {
        let up = sqrt_up(value);
        let down = sqrt_down(value);
        let mut oracle = LimbOracle::default();
        check_up(&mut oracle, up, |oracle, probe| {
            oracle.root_versus(value, probe)
        });
        check_down(&mut oracle, down, |oracle, probe| {
            oracle.root_versus(value, probe)
        });
    }

    fn check_up(
        oracle: &mut LimbOracle,
        got: f64,
        exact_minus: impl Fn(&mut LimbOracle, f64) -> i32,
    ) {
        if got.is_nan() {
            return;
        }
        if got == f64::INFINITY {
            assert!(
                exact_minus(oracle, f64::MAX) > 0,
                "infinity is above a finite value"
            );
            return;
        }
        assert!(
            got != f64::NEG_INFINITY,
            "an upward result of finite inputs is not -infinity"
        );
        assert!(
            exact_minus(oracle, got) <= 0,
            "upward {got:e} is below the exact value"
        );
        let previous = got.next_down();
        assert!(
            exact_minus(oracle, previous) > 0,
            "upward {got:e} is more than one step above the exact value"
        );
    }

    fn check_down(
        oracle: &mut LimbOracle,
        got: f64,
        exact_minus: impl Fn(&mut LimbOracle, f64) -> i32,
    ) {
        if got.is_nan() {
            return;
        }
        if got == f64::NEG_INFINITY {
            assert!(
                exact_minus(oracle, -f64::MAX) < 0,
                "-infinity is below a finite value"
            );
            return;
        }
        assert!(
            got != f64::INFINITY,
            "a downward result of finite inputs is not +infinity"
        );
        assert!(
            exact_minus(oracle, got) >= 0,
            "downward {got:e} is above the exact value"
        );
        let next = got.next_up();
        assert!(
            exact_minus(oracle, next) < 0,
            "downward {got:e} is more than one step below the exact value"
        );
    }

    /// Sign of `exact - probe` when `probe` is infinite and `exact` is finite.
    fn infinite_probe(probe: f64) -> Option<i32> {
        if probe == f64::INFINITY {
            Some(-1)
        } else if probe == f64::NEG_INFINITY {
            Some(1)
        } else {
            None
        }
    }

    fn random_finite(state: &mut u64) -> f64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        let exponent = x % 2047;
        let fraction = (x >> 12) & ((1u64 << 52) - 1);
        let sign = x & (1u64 << 63);
        f64::from_bits(sign | (exponent << 52) | fraction)
    }

    /// Independent integer value `± magnitude * 2^exponent`.
    #[derive(Clone, Debug)]
    struct Limbs {
        negative: bool,
        magnitude: Vec<u64>,
        exponent: i32,
    }

    #[derive(Default)]
    struct LimbOracle {
        scratch_a: Vec<u64>,
        scratch_b: Vec<u64>,
        scratch_sum: Vec<u64>,
    }

    impl LimbOracle {
        fn sum_versus(&mut self, left: f64, right: f64, probe: f64) -> i32 {
            if let Some(sign) = infinite_probe(probe) {
                return sign;
            }
            let left = Limbs::from_f64(left);
            let right = Limbs::from_f64(right);
            let sum = self.add(&left, &right);
            sum.compare(&Limbs::from_f64(probe), self)
        }

        fn product_versus(&mut self, left: f64, right: f64, probe: f64) -> i32 {
            if let Some(sign) = infinite_probe(probe) {
                return sign;
            }
            let product = Limbs::from_f64(left).multiply(&Limbs::from_f64(right));
            product.compare(&Limbs::from_f64(probe), self)
        }

        fn quotient_versus(&mut self, numerator: f64, denominator: f64, probe: f64) -> i32 {
            if let Some(sign) = infinite_probe(probe) {
                return sign;
            }
            // `probe - numerator / denominator` has the sign of
            // `(probe * denominator - numerator) / denominator`.
            let crossed = Limbs::from_f64(probe).multiply(&Limbs::from_f64(denominator));
            let gap = self.subtract(&crossed, &Limbs::from_f64(numerator));
            let denominator_sign = if denominator > 0.0 { 1 } else { -1 };
            -gap.signum() * denominator_sign
        }

        fn root_versus(&mut self, value: f64, probe: f64) -> i32 {
            if !probe.is_finite() {
                return if probe.is_sign_positive() { -1 } else { 1 };
            }
            if probe < 0.0 {
                return 1;
            }
            let square = Limbs::from_f64(probe).multiply(&Limbs::from_f64(probe));
            self.subtract(&Limbs::from_f64(value), &square).signum()
        }

        fn add(&mut self, left: &Limbs, right: &Limbs) -> Limbs {
            if left.magnitude.is_empty() {
                return right.clone();
            }
            if right.magnitude.is_empty() {
                return left.clone();
            }
            let exponent = left.exponent.min(right.exponent);
            shift_into(
                &mut self.scratch_a,
                &left.magnitude,
                (left.exponent - exponent) as usize,
            );
            shift_into(
                &mut self.scratch_b,
                &right.magnitude,
                (right.exponent - exponent) as usize,
            );
            let negative = if left.negative == right.negative {
                add_limbs(&mut self.scratch_sum, &self.scratch_a, &self.scratch_b);
                left.negative
            } else {
                match compare_magnitude(&self.scratch_a, &self.scratch_b) {
                    1 => {
                        sub_limbs(&mut self.scratch_sum, &self.scratch_a, &self.scratch_b);
                        left.negative
                    }
                    -1 => {
                        sub_limbs(&mut self.scratch_sum, &self.scratch_b, &self.scratch_a);
                        right.negative
                    }
                    _ => return Limbs::zero(),
                }
            };
            Limbs {
                negative,
                magnitude: trim(&self.scratch_sum),
                exponent,
            }
        }

        fn subtract(&mut self, left: &Limbs, right: &Limbs) -> Limbs {
            let mut flipped = right.clone();
            flipped.negative = !flipped.negative && !flipped.magnitude.is_empty();
            self.add(left, &flipped)
        }
    }

    impl Limbs {
        fn zero() -> Self {
            Self {
                negative: false,
                magnitude: Vec::new(),
                exponent: 0,
            }
        }

        fn from_f64(value: f64) -> Self {
            if value == 0.0 || !value.is_finite() {
                return Self::zero();
            }
            let bits = value.to_bits();
            let negative = bits >> 63 != 0;
            let raw_exp = ((bits >> 52) & 0x7ff) as i32;
            let fraction = bits & ((1u64 << 52) - 1);
            let (magnitude, exponent) = if raw_exp == 0 {
                (fraction, -1074)
            } else {
                ((1u64 << 52) | fraction, raw_exp - 1023 - 52)
            };
            Self {
                negative,
                magnitude: vec![magnitude],
                exponent,
            }
        }

        fn multiply(&self, other: &Self) -> Self {
            if self.magnitude.is_empty() || other.magnitude.is_empty() {
                return Self::zero();
            }
            let mut magnitude = vec![0u64; self.magnitude.len() + other.magnitude.len()];
            for (i, &left) in self.magnitude.iter().enumerate() {
                let mut carry = 0u128;
                for (j, &right) in other.magnitude.iter().enumerate() {
                    let slot = &mut magnitude[i + j];
                    let sum = u128::from(*slot) + u128::from(left) * u128::from(right) + carry;
                    *slot = sum as u64;
                    carry = sum >> 64;
                }
                magnitude[i + other.magnitude.len()] = carry as u64;
            }
            Self {
                negative: self.negative ^ other.negative,
                magnitude: trim(&magnitude),
                exponent: self.exponent + other.exponent,
            }
        }

        fn compare(&self, other: &Self, oracle: &mut LimbOracle) -> i32 {
            oracle.subtract(self, other).signum()
        }

        fn signum(&self) -> i32 {
            if self.magnitude.is_empty() {
                0
            } else if self.negative {
                -1
            } else {
                1
            }
        }
    }

    fn shift_into(out: &mut Vec<u64>, magnitude: &[u64], bits: usize) {
        out.clear();
        if magnitude.is_empty() {
            return;
        }
        let words = bits / 64;
        let rest = bits % 64;
        out.resize(words + magnitude.len() + 1, 0);
        if rest == 0 {
            out[words..words + magnitude.len()].copy_from_slice(magnitude);
        } else {
            let mut carry = 0u64;
            for (index, &word) in magnitude.iter().enumerate() {
                out[words + index] = (word << rest) | carry;
                carry = word >> (64 - rest);
            }
            out[words + magnitude.len()] = carry;
        }
        while out.last() == Some(&0) {
            out.pop();
        }
    }

    fn add_limbs(out: &mut Vec<u64>, left: &[u64], right: &[u64]) {
        out.clear();
        let mut carry = 0u128;
        let n = left.len().max(right.len());
        for index in 0..n {
            let sum = u128::from(*left.get(index).unwrap_or(&0))
                + u128::from(*right.get(index).unwrap_or(&0))
                + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
    }

    fn sub_limbs(out: &mut Vec<u64>, left: &[u64], right: &[u64]) {
        out.clear();
        let mut borrow = 0i128;
        for index in 0..left.len() {
            let difference =
                i128::from(left[index]) - i128::from(*right.get(index).unwrap_or(&0)) - borrow;
            if difference < 0 {
                out.push((difference + (1i128 << 64)) as u64);
                borrow = 1;
            } else {
                out.push(difference as u64);
                borrow = 0;
            }
        }
        while out.last() == Some(&0) {
            out.pop();
        }
    }

    fn compare_magnitude(left: &[u64], right: &[u64]) -> i32 {
        let left = trim_ref(left);
        let right = trim_ref(right);
        if left.len() != right.len() {
            return if left.len() > right.len() { 1 } else { -1 };
        }
        for (&a, &b) in left.iter().rev().zip(right.iter().rev()) {
            if a != b {
                return if a > b { 1 } else { -1 };
            }
        }
        0
    }

    fn trim(words: &[u64]) -> Vec<u64> {
        let mut end = words.len();
        while end > 0 && words[end - 1] == 0 {
            end -= 1;
        }
        words[..end].to_vec()
    }

    fn trim_ref(words: &[u64]) -> &[u64] {
        let mut end = words.len();
        while end > 0 && words[end - 1] == 0 {
            end -= 1;
        }
        &words[..end]
    }
}
