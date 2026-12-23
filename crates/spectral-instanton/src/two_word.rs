//! Quotient and logarithm of a two-word number.
//!
//! `twofloat` 0.8.4 gives up the second word in both. Its quotient forms
//! `1 − b·(1/b)` from a rounded product and is good to `2⁻⁵³` only. Its
//! logarithm corrects a one-word start through `exp(−x)`, whose argument
//! reduction leaves the range of the polynomial for a negative argument: above
//! `√2` the error reaches `1.6e-11`.

use twofloat::TwoFloat;

/// `a / b` to about `16 u²`, `u = 2⁻⁵³`: algorithm 17 of Joldes, Muller and
/// Popescu, ACM Trans. Math. Softw. 44(2), 15 (2017), doi:10.1145/3121432.
pub(crate) fn quotient(a: TwoFloat, b: TwoFloat) -> TwoFloat {
    let high = a.hi() / b.hi();
    let product = b * high;
    let rest = (a.hi() - product.hi()) + (a.lo() - product.lo());
    TwoFloat::new_add(high, rest / b.hi())
}

/// `ln a` for a positive `a`. The exponential behind it is good to `5e-18`
/// for a positive argument, so the logarithm is taken of whichever of `a` and
/// `1/a` lies below one.
pub(crate) fn logarithm(a: TwoFloat) -> TwoFloat {
    if a.hi() > 1.0 {
        -quotient(TwoFloat::from(1.0), a).ln()
    } else {
        a.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::exact_dot_f64;
    use twofloat::consts::{LN_10, LN_2};

    #[test]
    fn a_quotient_keeps_the_second_word() {
        let bound = 16.0 * (0.5 * f64::EPSILON).powi(2);
        for k in 1..400 {
            let a = TwoFloat::from(1.0 + f64::from(k)).sqrt();
            let b = TwoFloat::from(2.0 + 0.37 * f64::from(k)).sqrt();
            for (a, b) in [(a, b), (b, a), (-a, b), (a * b, -b)] {
                let q = quotient(a, b);
                // `a − q b`, rounded once.
                let defect = exact_dot_f64(
                    &[a.hi(), a.lo(), -q.hi(), -q.hi(), -q.lo(), -q.lo()],
                    &[1.0, 1.0, b.hi(), b.lo(), b.hi(), b.lo()],
                );
                assert!(defect.abs() <= bound * a.hi().abs(), "{k}: {defect:e}");
            }
        }
    }

    #[test]
    fn a_logarithm_keeps_the_second_word_on_both_sides_of_one() {
        for k in -40..=40 {
            let exact = LN_2 * f64::from(k);
            let error = logarithm(TwoFloat::from(2.0_f64.powi(k))) - exact;
            assert!(error.hi().abs() < 1e-17, "2^{k}: {:e}", error.hi());
        }
        // Powers of ten up to the last one binary64 holds.
        for k in 0..=22 {
            let power = TwoFloat::from(10.0_f64.powi(k));
            let exact = LN_10 * f64::from(k);
            for error in [
                logarithm(power) - exact,
                logarithm(quotient(TwoFloat::from(1.0), power)) + exact,
            ] {
                assert!(error.hi().abs() < 1e-17, "10^{k}: {:e}", error.hi());
            }
        }
    }
}
