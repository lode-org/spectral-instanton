//! Jointly certified positive moments, scaled derivatives, adjacent ratios,
//! and asymptotic crossover gap of `erfcx(x)` for finite `x >= 0`.
//!
//! Delegated directly to [`rgsafemath_core::erfcx_moments`].

use rgsafemath_core::{Binary128, Binary128Interval, Interval};

pub use rgsafemath_core::{
    ERFCX_MOMENTS_MAX_ORDER, ErfcxGap, ErfcxMomentMethod, ErfcxMoments, erfcx_gap_certified,
    erfcx_moments_certified,
};

/// Evaluate `(-1)^k d^k/db^k [sqrt(pi) / (2 sqrt(a)) * erfcx(b / (2 sqrt(a)))]`
/// for `k = 0..=max_order` using 113-bit outward arithmetic for the reduced
/// coordinate `x = b / (2 sqrt(a))` and scale factors `sqrt(pi) / (2 sqrt(a))^{k+1}`.
pub(crate) fn quartic_radial_sensitivities_wide(
    a: f64,
    b: f64,
    max_order: usize,
) -> Option<Vec<Interval>> {
    if !(a.is_finite()
        && a > 0.0
        && b.is_finite()
        && b >= 0.0
        && max_order <= ERFCX_MOMENTS_MAX_ORDER)
    {
        return None;
    }
    let s_iv = Binary128Interval::TWO.pmul(Binary128Interval::from_f64(a).sqrt());
    let x_iv = Binary128Interval::from_f64(b).pdiv(s_iv);
    let x_lo = x_iv.lo.to_f64_down().max(0.0);
    let x_hi = x_iv.hi.to_f64_up();
    if !x_hi.is_finite() {
        return None;
    }

    let prof_hi = erfcx_moments_certified(x_hi, max_order)?;
    let prof_lo = if x_lo == x_hi {
        None
    } else {
        Some(erfcx_moments_certified(x_lo, max_order)?)
    };
    let upper_moments = match prof_lo {
        Some(ref p) => &p.moments,
        None => &prof_hi.moments,
    };

    let inv_s = Binary128Interval::ONE.pdiv(s_iv);
    let mut scale = inv_s.pdiv(Binary128Interval::INV_SQRT_PI);
    let mut out = Vec::with_capacity(max_order + 1);
    for (k, (lo_m, hi_m)) in prof_hi
        .moments
        .iter()
        .zip(upper_moments.iter())
        .enumerate()
        .take(max_order + 1)
    {
        if !lo_m.lo.is_finite() || !hi_m.hi.is_finite() {
            return None;
        }
        let m_iv =
            Binary128Interval::new(Binary128::from_f64(lo_m.lo), Binary128::from_f64(hi_m.hi));
        let iv = scale.pmul(m_iv).to_f64_interval();
        if !iv.hi.is_finite() {
            return None;
        }
        out.push(iv);
        if k < max_order {
            scale = scale.pmul(inv_s);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_and_wide_range_moments_up_to_order_64() {
        let z = erfcx_moments_certified(0.0, 16).unwrap();
        assert!(z.moments[0].lo <= 1.0 && z.moments[0].hi >= 1.0);
        assert!(z.moments[2].lo <= 2.0 && z.moments[2].hi >= 2.0);
        assert!(z.moments[4].lo <= 12.0 && z.moments[4].hi >= 12.0);

        for &x in &[
            1.0e-12,
            0.1,
            0.5,
            1.0,
            1.0_f64.next_up(),
            2.5,
            8.0,
            14.0,
            26.62,
            100.0,
            1.0e8,
            1.0e50,
            1.0e150,
            1.0e300,
        ] {
            let prof = erfcx_moments_certified(x, 64).unwrap();
            assert_eq!(prof.moments.len(), 65);
            assert_eq!(prof.normalized.len(), 65);
            assert_eq!(prof.ratios.len(), 64);
            for j in 0..=64 {
                assert!(prof.moments[j].lo >= 0.0 && prof.moments[j].lo <= prof.moments[j].hi);
                assert!(
                    prof.normalized[j].lo >= 0.0 && prof.normalized[j].lo <= prof.normalized[j].hi
                );
            }
            if x <= 1.0e150 {
                let y0 = rgsafemath_core::erfcx_certified(x);
                assert!(
                    y0 >= prof.moments[0].lo.next_down().next_down()
                        && y0 <= prof.moments[0].hi.next_up().next_up(),
                    "x={x}: y0={y0:e} vs [{:e}, {:e}]",
                    prof.moments[0].lo,
                    prof.moments[0].hi
                );
            }
            let gap = erfcx_gap_certified(x).unwrap();
            assert!(gap.interval.lo <= gap.interval.hi && gap.interval.hi <= 0.0);
        }
    }

    #[test]
    fn rejects_invalid_arguments() {
        assert!(erfcx_moments_certified(-1.0, 4).is_none());
        assert!(erfcx_moments_certified(f64::NAN, 4).is_none());
        assert!(erfcx_moments_certified(f64::INFINITY, 4).is_none());
        assert!(erfcx_moments_certified(1.0, 65).is_none());
        assert!(erfcx_gap_certified(0.0).is_none());
        assert!(erfcx_gap_certified(-0.5).is_none());
        assert!(erfcx_gap_certified(f64::INFINITY).is_none());
    }
}
