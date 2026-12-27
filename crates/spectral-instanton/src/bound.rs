//! One rounding boundary for every chirp term that enters `ln kappa`.
//!
//! A value is the sum of two binary64 numbers with a bound on its absolute
//! error. Products, sums, and quotients keep that bound rigorous, including
//! cancellation, underflow, and subnormal inputs. The widths meet the cold
//! bar in one place. A
//! non-finite width refuses with [`NumericRefusal::UncertifiedRate`]. A cold
//! bar above [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`] returns that
//! variant when the priced width is the piece over the limit, and
//! [`SiError::Runtime`] when the heuristic sum is over the limit.
//! Positive bar pieces and inexact sums round away from zero (`next_up`)
//! before the comparison with the certification bar. An exact zero sum
//! keeps its bits.

use crate::error::{NumericRefusal, SiError};
#[cfg(test)]
use crate::hill::LN_KAPPA_CERTIFICATION_BAR;
use crate::orbit::COSINE_LIMIT;
use crate::outward::{EXACT_PRODUCT, add_up, sub_down};
use rgsafemath_core::eft::{two_prod_fma, two_sum};

#[cfg(test)]
const NON_FINITE: &str = "a chirp action term";

/// Unit roundoff of binary64: a rounded result `x` is at most `UNIT * |x|` off.
const UNIT: f64 = f64::EPSILON / 2.0;

/// Eight times the largest error of one operation that underflows.
const UNDERFLOW: f64 = f64::from_bits(4);

/// Factor for a computed error sum that keeps it at or above the exact sum. It
/// covers sixteen roundings, and no sum here has more than eight.
const WIDEN: f64 = 1.0 + 16.0 * UNIT;

/// Refuse a cosine count that would pass [`COSINE_LIMIT`] before any
/// allocation that uses it.
pub fn admit_basis(count: usize) -> Result<(), SiError> {
    if count > COSINE_LIMIT {
        return Err(SiError::cosine_limit(count));
    }
    Ok(())
}

/// Native rung `3 * 2^j` at or above `minimum`, refused before allocation
/// when that rung passes [`COSINE_LIMIT`].
pub fn requested_cosines(minimum: usize) -> Result<usize, SiError> {
    if minimum == 0 {
        return Err(SiError::value("minimum_cosines must be greater than zero"));
    }
    let mut k = 3usize;
    while k < minimum {
        k = k
            .checked_mul(2)
            .ok_or_else(|| SiError::value("minimum_cosines exceeds the solver basis range"))?;
    }
    admit_basis(k)?;
    Ok(k)
}

/// A real number at most `error` away from `hi + lo`.
///
/// The two parts carry about 106 bits. [`two_sum`] and [`two_prod_fma`] return
/// the rounding errors of their steps, and each operation adds what it drops
/// to `error`, so an operation without rounding adds nothing. A result that
/// overflows is not finite, and [`Span::bounds`] refuses it.
#[derive(Clone, Copy, Debug)]
struct Span {
    hi: f64,
    lo: f64,
    error: f64,
}

impl Span {
    const ZERO: Self = Self::point(0.0);

    const fn point(value: f64) -> Self {
        Self {
            hi: value,
            lo: 0.0,
            error: 0.0,
        }
    }

    fn is_exact_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0 && self.error == 0.0
    }

    fn plus(self, rhs: Self) -> Self {
        let (high, high_rest) = two_sum(self.hi, rhs.hi);
        let (low, low_rest) = two_sum(self.lo, rhs.lo);
        let (middle, first) = two_sum(high_rest, low);
        let (high, rest) = two_sum(high, middle);
        let (low, second) = two_sum(low_rest, rest);
        let (hi, lo) = two_sum(high, low);
        // `hi + lo + first + second` is the sum of the four parts.
        Self {
            hi,
            lo,
            error: (self.error + rhs.error + first.abs() + second.abs()) * WIDEN,
        }
    }

    fn times(self, factor: f64) -> Self {
        let (high, rest) = two_prod_fma(self.hi, factor);
        let cross = self.lo * factor;
        let low = rest + cross;
        let (hi, lo) = two_sum(high, low);
        let exact = factor == 0.0
            || self.is_exact_zero()
            || (self.lo == 0.0 && self.error == 0.0 && high.abs() >= EXACT_PRODUCT);
        let rounding = if exact {
            0.0
        } else {
            UNIT * (cross.abs() + low.abs()) + UNDERFLOW
        };
        Self {
            hi,
            lo,
            error: (self.error * factor.abs() + rounding) * WIDEN,
        }
    }

    /// Quotient by a divisor that is not zero.
    fn over(self, divisor: f64) -> Self {
        let high = self.hi / divisor;
        let (product, product_rest) = two_prod_fma(high, divisor);
        // The remainder `self - high * divisor`, whose quotient corrects `high`.
        let (rest, first) = two_sum(self.hi, -product);
        let (rest, second) = two_sum(rest, -product_rest);
        let (rest, third) = two_sum(rest, self.lo);
        let low = rest / divisor;
        let (hi, lo) = two_sum(high, low);
        let underflow = if self.is_exact_zero() { 0.0 } else { UNDERFLOW };
        let missed = self.error + first.abs() + second.abs() + third.abs() + underflow;
        Self {
            hi,
            lo,
            error: (missed / divisor.abs() + UNIT * low.abs() + underflow) * WIDEN,
        }
    }

    /// Binary64 numbers at or below and at or above the real number.
    fn bounds(self) -> Result<(f64, f64), SiError> {
        let lo = sub_down(self.hi, add_up(-self.lo, self.error));
        let hi = add_up(self.hi, add_up(self.lo, self.error));
        if !lo.is_finite() || !hi.is_finite() {
            return Err(uncertified());
        }
        Ok((lo, hi))
    }
}

/// The f64 the existing action sum would have produced, and an enclosure
/// of the real value of the same inputs.
#[derive(Clone, Copy, Debug)]
pub struct Priced {
    pub legacy: f64,
    pub lo: f64,
    pub hi: f64,
}

impl Priced {
    #[cfg(test)]
    pub fn contains(self, value: f64) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= value && value <= self.hi
    }

    #[cfg(test)]
    pub fn width(self) -> f64 {
        self.hi - self.lo
    }

    /// Worst-case absolute error of reporting [`Self::legacy`].
    pub fn legacy_error(self) -> Result<f64, SiError> {
        if !self.legacy.is_finite()
            || !self.lo.is_finite()
            || !self.hi.is_finite()
            || self.lo > self.hi
        {
            return Err(uncertified());
        }
        let below = abs_diff(self.legacy, self.lo)?;
        let above = abs_diff(self.legacy, self.hi)?;
        if below > above {
            Ok(below)
        } else {
            Ok(above)
        }
    }
}

/// `weight * (0.5 * density * rate + potential / rate) + extra`.
#[cfg(test)]
pub fn node_action_terms(
    density: f64,
    potential: f64,
    weight: f64,
    rate: f64,
    extra: f64,
) -> Result<Priced, SiError> {
    for value in [density, potential, weight, rate, extra] {
        if !value.is_finite() {
            return Err(SiError::NonFinite {
                quantity: NON_FINITE.into(),
            });
        }
    }
    let real = node_span(Span::point(density), Span::point(potential), weight, rate)
        .plus(Span::point(extra));
    let (lo, hi) = real.bounds()?;
    Ok(Priced {
        legacy: legacy_node(density, potential, weight, rate, extra),
        lo,
        hi,
    })
}

#[cfg(test)]
fn legacy_node(density: f64, potential: f64, weight: f64, rate: f64, extra: f64) -> f64 {
    weight * (0.5 * density * rate + potential / rate) + extra
}

/// `weight * (0.5 * density * rate + potential / rate)`.
fn node_span(density: Span, potential: Span, weight: f64, rate: f64) -> Span {
    // The half comes last, where it cannot underflow before a large rate.
    let kinetic = density.times(rate).times(0.5);
    kinetic.plus(potential.over(rate)).times(weight)
}

/// Left fold of `terms`, with an enclosure of the real sum.
#[cfg(test)]
pub fn density_sum(terms: &[f64]) -> Result<Priced, SiError> {
    let mut wide = Span::ZERO;
    let mut legacy = 0.0;
    for term in terms {
        wide = wide.plus(Span::point(*term));
        legacy += *term;
    }
    let (lo, hi) = wide.bounds()?;
    Ok(Priced { legacy, lo, hi })
}

/// Action of a density that is already an enclosure.
#[cfg(test)]
pub fn action_of_density(
    density: Priced,
    potential: f64,
    weight: f64,
    rate: f64,
    extra: f64,
) -> Result<Priced, SiError> {
    if !density.lo.is_finite()
        || !density.hi.is_finite()
        || density.lo > density.hi
        || !potential.is_finite()
        || !weight.is_finite()
        || !rate.is_finite()
        || !extra.is_finite()
    {
        return Err(
            if potential.is_finite() && weight.is_finite() && rate.is_finite() && extra.is_finite()
            {
                uncertified()
            } else {
                SiError::NonFinite {
                    quantity: NON_FINITE.into(),
                }
            },
        );
    }
    let (sum, rest) = two_sum(density.lo, density.hi);
    let centre = Span {
        hi: 0.5 * sum,
        lo: 0.5 * rest,
        error: 0.5 * add_up(density.hi, -density.lo),
    };
    let real = node_span(centre, Span::point(potential), weight, rate).plus(Span::point(extra));
    let (lo, hi) = real.bounds()?;
    Ok(Priced {
        legacy: legacy_node(density.legacy, potential, weight, rate, extra),
        lo,
        hi,
    })
}

/// The chirped action on a grid of nodes, with an enclosure of its real value.
#[derive(Clone, Copy, Debug)]
pub struct ActionSum {
    /// `Σ_t 2 w_t [½ ρ_t r_t + (V_t − V‡) / r_t]` with `ρ_t = Σ_a m_a x_ta²`.
    pub action: f64,
    /// `Σ_t 2 w_t ρ_t r_t`.
    pub b_int: f64,
    real: Span,
}

impl ActionSum {
    /// Sum over the nodes `t`. `derivative` is `x` with the coordinates of a
    /// node next to each other, `energy` is `V`, `barrier` is `V‡` and `rate`
    /// is `r`.
    ///
    /// The enclosure takes every argument as an exact number.
    pub fn new(
        masses: &[f64],
        derivative: &[f64],
        energy: &[f64],
        barrier: f64,
        weights: &[f64],
        rate: &[f64],
    ) -> Self {
        let mut sum = Self {
            action: 0.0,
            b_int: 0.0,
            real: Span::ZERO,
        };
        let d = masses.len();
        for t in 0..energy.len() {
            let (energy, weight, rate) = (energy[t], 2.0 * weights[t], rate[t]);
            let mut density = 0.0;
            let mut real_density = Span::ZERO;
            for (&mass, &x) in masses.iter().zip(&derivative[t * d..(t + 1) * d]) {
                density += mass * x * x;
                real_density = real_density.plus(Span::point(mass).times(x).times(x));
            }
            sum.b_int += weight * density * rate;
            sum.action += weight * (0.5 * density * rate + (energy - barrier) / rate);
            let potential = Span::point(energy).plus(Span::point(-barrier));
            sum.real = sum
                .real
                .plus(node_span(real_density, potential, weight, rate));
        }
        sum
    }

    /// Adds a part whose action is within `width` of `action`.
    pub fn and(mut self, action: f64, b_int: f64, width: f64) -> Self {
        self.action += action;
        self.b_int += b_int;
        self.real = self.real.plus(Span {
            hi: action,
            lo: 0.0,
            error: width,
        });
        self
    }

    /// Absolute error of reporting [`Self::action`].
    pub fn width(&self) -> Result<f64, SiError> {
        let (lo, hi) = self.real.bounds()?;
        Priced {
            legacy: self.action,
            lo: lo.min(self.action),
            hi: hi.max(self.action),
        }
        .legacy_error()
    }
}

/// Replace the action piece of an already summed roundoff when the priced
/// error is larger. The heuristic piece is returned unchanged when it is at
/// least the priced error. The certification sum then widens every positive
/// piece, so the stored bar is not that unchanged piece.
pub fn charge_action(action_roundoff: f64, priced_error: f64) -> Result<f64, SiError> {
    if !action_roundoff.is_finite()
        || action_roundoff < 0.0
        || !priced_error.is_finite()
        || priced_error < 0.0
    {
        return Err(uncertified());
    }
    if priced_error > action_roundoff {
        Ok(priced_error)
    } else {
        Ok(action_roundoff)
    }
}

/// One bar. Positive pieces and inexact sums round away from zero.
/// A non-finite piece, or a total above the certification bar, is
/// [`NumericRefusal::UncertifiedRate`].
#[cfg(test)]
pub fn commit_cold_bar(
    det_bar: f64,
    orbit_bar: f64,
    roundoff_bar: f64,
    symmetry_bar: f64,
    spectrum_bar: f64,
) -> Result<f64, SiError> {
    let parts = [det_bar, orbit_bar, roundoff_bar, symmetry_bar, spectrum_bar];
    if parts.iter().any(|part| !part.is_finite() || *part < 0.0) {
        return Err(uncertified());
    }
    let bar = sum_bar(&parts);
    if !bar.is_finite() || bar > LN_KAPPA_CERTIFICATION_BAR {
        return Err(uncertified());
    }
    Ok(bar)
}

/// Positive bar piece, rounded away from zero.
///
/// Zero and a non-finite value stay as they are. The comparison with
/// [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`] reads the value after this
/// rounding.
pub(crate) fn widen_bar(value: f64) -> f64 {
    if value > 0.0 && value.is_finite() {
        value.next_up()
    } else {
        value
    }
}

/// Sum of two bar pieces. An inexact sum rounds away from zero.
pub(crate) fn add_bar(left: f64, right: f64) -> f64 {
    let sum = left + right;
    if !sum.is_finite() {
        return sum;
    }
    let up = add_up(left, right);
    if up > 0.0 {
        return up;
    }
    let down = sub_down(left, -right);
    if down < 0.0 {
        down
    } else {
        0.0
    }
}

/// Sum of bar pieces. Each positive piece is widened, then each inexact
/// partial sum rounds away from zero. An exact sum of zeros stays zero.
pub(crate) fn sum_bar(parts: &[f64]) -> f64 {
    let mut total = 0.0;
    for &part in parts {
        total = add_bar(total, widen_bar(part));
    }
    total
}

/// Certified cold bar and the four pieces that reconstruct it.
///
/// `orbit_bar` and `symmetry_bar` stay at the solved values. Positive
/// determinant and roundoff pieces are widened. Any further outward rounding
/// of the sum is carried by one of those two pieces. The left associated sum
/// of the four pieces equals `total`. `total` is at least [`sum_bar`] of the
/// inputs.
pub(crate) struct ColdBarSplit {
    pub total: f64,
    pub det_bar: f64,
    pub orbit_bar: f64,
    pub roundoff_bar: f64,
    pub symmetry_bar: f64,
}

fn neighbors(value: f64) -> [f64; 5] {
    let up = value.next_up();
    let down = value.next_down();
    [value, up, down, up.next_up(), down.next_down()]
}

fn split_chain(det: f64, orbit: f64, roundoff: f64, symmetry: f64) -> f64 {
    ((det + orbit) + roundoff) + symmetry
}

fn solve_roundoff(det: f64, orbit: f64, symmetry: f64, total: f64, floor: f64) -> Option<f64> {
    let head = det + orbit;
    let mids = if symmetry == 0.0 {
        [total; 5]
    } else {
        neighbors(total - symmetry)
    };
    for mid in mids {
        for roundoff in neighbors(mid - head) {
            if roundoff.is_finite()
                && roundoff >= floor
                && split_chain(det, orbit, roundoff, symmetry).to_bits() == total.to_bits()
            {
                return Some(roundoff);
            }
        }
    }
    None
}

fn solve_det(orbit: f64, roundoff: f64, symmetry: f64, total: f64, floor: f64) -> Option<f64> {
    let mids = if symmetry == 0.0 {
        [total; 5]
    } else {
        neighbors(total - symmetry)
    };
    for mid in mids {
        for inner in neighbors(mid - roundoff) {
            for det in neighbors(inner - orbit) {
                if det.is_finite()
                    && det >= floor
                    && split_chain(det, orbit, roundoff, symmetry).to_bits() == total.to_bits()
                {
                    return Some(det);
                }
            }
        }
    }
    None
}

pub(crate) fn publish_cold_split(
    det: f64,
    orbit: f64,
    roundoff: f64,
    symmetry: f64,
) -> ColdBarSplit {
    let base = sum_bar(&[det, orbit, roundoff, symmetry]);
    if !base.is_finite() {
        return ColdBarSplit {
            total: base,
            det_bar: det,
            orbit_bar: orbit,
            roundoff_bar: roundoff,
            symmetry_bar: symmetry,
        };
    }
    let mut total = base;
    let floor_det = widen_bar(det);
    let floor_roundoff = widen_bar(roundoff);
    for _ in 0..8 {
        if let Some(roundoff_bar) =
            solve_roundoff(floor_det, orbit, symmetry, total, floor_roundoff)
        {
            return ColdBarSplit {
                total,
                det_bar: floor_det,
                orbit_bar: orbit,
                roundoff_bar,
                symmetry_bar: symmetry,
            };
        }
        if let Some(det_bar) = solve_det(orbit, floor_roundoff, symmetry, total, floor_det) {
            return ColdBarSplit {
                total,
                det_bar,
                orbit_bar: orbit,
                roundoff_bar: floor_roundoff,
                symmetry_bar: symmetry,
            };
        }
        let grown = total.next_up();
        if grown.to_bits() == total.to_bits() {
            break;
        }
        total = grown;
    }
    ColdBarSplit {
        total: base,
        det_bar: floor_det,
        orbit_bar: orbit,
        roundoff_bar: floor_roundoff,
        symmetry_bar: symmetry,
    }
}

fn uncertified() -> SiError {
    SiError::numeric(NumericRefusal::UncertifiedRate)
}

pub(crate) fn abs_diff(left: f64, right: f64) -> Result<f64, SiError> {
    let gap = left - right;
    if !gap.is_finite() {
        return Err(uncertified());
    }
    let magnitude = if gap < 0.0 { -gap } else { gap };
    if !magnitude.is_finite() {
        return Err(uncertified());
    }
    // A nearest subtraction can land on the certification bar when the real
    // gap sits one rounding above it. An inexact gap steps outward.
    let exact = (gap + right) == left && (left - gap) == right;
    if exact {
        Ok(magnitude)
    } else {
        let outward = magnitude.next_up();
        if outward.is_finite() {
            Ok(outward)
        } else {
            Err(uncertified())
        }
    }
}

/// Refuse to certify `priced` when reporting its legacy value would pass
/// the certification bar or the enclosure is not finite.
#[cfg(test)]
pub fn certify_legacy(priced: Priced) -> Result<(), SiError> {
    let error = priced.legacy_error()?;
    if error > LN_KAPPA_CERTIFICATION_BAR {
        return Err(uncertified());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NumericRefusal;

    fn assert_encloses(priced: Priced, truth: f64) {
        assert!(
            priced.contains(truth),
            "enclosure [{}, {}] missed {truth} (legacy {})",
            priced.lo,
            priced.hi,
            priced.legacy
        );
        assert!(
            priced.width() <= LN_KAPPA_CERTIFICATION_BAR,
            "width {} exceeds the certification bar",
            priced.width()
        );
    }

    #[test]
    fn one_boundary_encloses_or_refuses_the_known_counterexamples() {
        let pi = std::f64::consts::PI;
        // A modest kinetic term plus a potential quotient. Aligning them used
        // to shift the quotient's leading bit out of an i128.
        let mixed = node_action_terms(
            15.757484766080605,
            -0.010674247408756918,
            pi / 12.0,
            0.0013508246934877664,
            0.0,
        )
        .expect("mixed node");
        let mixed_error = mixed.legacy_error().expect("mixed error");
        assert!(
            mixed_error < 1.0e-8 && mixed.width() <= 1.0e-8,
            "mixed legacy error {mixed_error} enclosure [{}, {}]",
            mixed.lo,
            mixed.hi
        );
        let cancel = node_action_terms(70368760954881.0, -347255916409749.25, pi, pi, 0.0)
            .expect("cancellation inputs are finite");
        assert_encloses(cancel, -0.009413612828381875);
        assert!(
            matches!(
                certify_legacy(cancel),
                Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
            ),
            "legacy 0 must not be certified"
        );

        let sub = node_action_terms(f64::from_bits(1), 0.0, 2f64.powi(42), 2f64.powi(1023), 0.0)
            .expect("subnormal inputs are finite");
        assert_encloses(sub, 2f64.powi(-10));
        assert!(matches!(
            certify_legacy(sub),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));

        let mut terms = vec![2f64.powi(32)];
        terms.extend(std::iter::repeat_n(2f64.powi(-22), 1024));
        let sum = density_sum(&terms).expect("density sum");
        let true_sum = 2f64.powi(32) + 2f64.powi(-12);
        assert!(
            sum.contains(true_sum),
            "sum [{}, {}] legacy {} missed {true_sum}",
            sum.lo,
            sum.hi,
            sum.legacy
        );
        assert_ne!(sum.legacy.to_bits(), true_sum.to_bits());
        let small = vec![2f64.powi(-22); 1024];
        let small_sum = density_sum(&small).expect("small density");
        let contrib = action_of_density(small_sum, 0.0, pi, 1.0, 0.0).expect("addend");
        assert_encloses(contrib, pi * 2f64.powi(-13));
        let published = 3.83e-4;
        assert!(
            !contrib.contains(published),
            "published {published} sits in [{}, {}]",
            contrib.lo,
            contrib.hi
        );

        let zero = node_action_terms(0.0, 0.0, 0.0, 1.0, 0.0).expect("zero");
        assert_encloses(zero, 0.0);
        assert_eq!(zero.legacy.to_bits(), 0.0_f64.to_bits());
        assert!(matches!(certify_legacy(zero), Ok(())));

        assert!(matches!(
            node_action_terms(f64::MAX, f64::MAX, f64::MAX, f64::MAX, f64::MAX),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));
        assert!(matches!(
            node_action_terms(f64::INFINITY, 0.0, 1.0, 1.0, 0.0),
            Err(SiError::NonFinite { .. })
        ));
        assert!(matches!(
            node_action_terms(f64::NAN, 0.0, 1.0, 1.0, 0.0),
            Err(SiError::NonFinite { .. })
        ));
        assert!(matches!(
            admit_basis(98304),
            Err(SiError::CosineLimit { count: 98304 })
        ));
        assert!(matches!(
            requested_cosines(65537),
            Err(SiError::CosineLimit { count: 98304 })
        ));
        assert!(matches!(requested_cosines(0), Err(SiError::Value(_))));
        assert!(matches!(
            requested_cosines(usize::MAX),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            commit_cold_bar(0.0, 0.0, 0.0, 0.0, 0.0),
            Ok(bar) if bar.to_bits() == 0.0_f64.to_bits()
        ));
        assert!(matches!(
            commit_cold_bar(0.0, 0.0, 2.0e-4, 0.0, 0.0),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));
        assert!(matches!(
            commit_cold_bar(f64::NAN, 0.0, 0.0, 0.0, 0.0),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));

        // identity_grid(40, 2), mode k = 1. At phi = pi/2 the derivative of
        // cos(k phi) has absolute value 1, so a sample x contributes x^2 to
        // the kinetic density. One centre sample is 2^18. Four hundred
        // samples of 2^-9 contribute 2^-18 each. The density sum is 2^18
        // plus 400 * 2^-18.
        let grid = crate::chirp::ChirpGrid::identity(40, 2.0).expect("identity grid");
        let centre = 20usize;
        let weight = 2.0 * grid.weights[centre];
        let rate = grid.rate[centre];
        let mut samples = vec![2f64.powi(18)];
        samples.extend(std::iter::repeat_n(2f64.powi(-9), 400));
        let mut density_terms = vec![2f64.powi(18)];
        density_terms.extend(samples.iter().skip(1).map(|sample| sample * sample));
        let summed = density_sum(&density_terms).expect("identity density");
        let true_density = 2f64.powi(18) + 400.0 * 2f64.powi(-18);
        assert!(
            summed.contains(true_density),
            "identity density [{}, {}] missed {true_density}",
            summed.lo,
            summed.hi
        );
        let small = vec![2f64.powi(-18); 400];
        let small_sum = density_sum(&small).expect("small squares");
        let addend = action_of_density(small_sum, 0.0, weight, rate, 0.0).expect("identity addend");
        let exact = weight * 0.5 * (400.0 * 2f64.powi(-18)) * rate;
        assert_encloses(addend, exact);
        // The decimal named with this counterexample differs from the centre-node
        // quadrature above. A tight enclosure stays inside its own samples.
        let reported = 3.772036366703098e-4;
        assert!(
            !addend.contains(reported),
            "recorded decimal {reported} is inside [{}, {}]",
            addend.lo,
            addend.hi
        );

        // 1.0000000000000000818e-4 and 1e-4 + 4.4e-22 both round to the f64
        // of the certification bar. The outward sum steps off that f64, so
        // the comparison refuses.
        let on_the_bar: f64 = "1.0000000000000000818e-4".parse().expect("decimal");
        assert_eq!(on_the_bar.to_bits(), 1.0e-4_f64.to_bits());
        assert!(matches!(
            commit_cold_bar(on_the_bar, 0.0, 0.0, 0.0, 0.0),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));
        let nearest_sum: f64 = 1.0e-4 + 4.4e-22;
        assert_eq!(nearest_sum.to_bits(), 1.0e-4_f64.to_bits());
        assert!(matches!(
            commit_cold_bar(1.0e-4, 4.4e-22, 0.0, 0.0, 0.0),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));
        assert!(matches!(
            commit_cold_bar(1.0e-6, 0.0, 0.0, 0.0, 0.0),
            Ok(bar) if bar.to_bits() == (1.0e-6_f64).next_up().to_bits()
        ));
        let orbit = 5.0e-5;
        let det = 1.0e-8;
        let roundoff = 2.387e-6;
        let split = publish_cold_split(det, orbit, roundoff, 0.0);
        assert_eq!(split.orbit_bar.to_bits(), orbit.to_bits());
        assert_eq!(split.symmetry_bar.to_bits(), 0.0_f64.to_bits());
        assert!(split.det_bar >= widen_bar(det));
        assert!(split.roundoff_bar >= widen_bar(roundoff));
        let summed = ((split.det_bar + split.orbit_bar) + split.roundoff_bar) + split.symmetry_bar;
        assert_eq!(summed.to_bits(), split.total.to_bits());
        assert!(split.total.to_bits() >= sum_bar(&[det, orbit, roundoff, 0.0]).to_bits());
        let symmetry = 1.0e-6;
        let split = publish_cold_split(1.0e-6, orbit, 1.0e-6, symmetry);
        assert_eq!(split.orbit_bar.to_bits(), orbit.to_bits());
        assert_eq!(split.symmetry_bar.to_bits(), symmetry.to_bits());
        let summed = ((split.det_bar + split.orbit_bar) + split.roundoff_bar) + split.symmetry_bar;
        assert_eq!(summed.to_bits(), split.total.to_bits());
        assert_ne!(
            summed.to_bits(),
            ((split.det_bar + split.orbit_bar) + split.roundoff_bar).to_bits()
        );
    }

    #[test]
    fn the_action_sum_has_the_tightest_bounds_around_the_rational_value() {
        let barrier = 0.0123456;
        let steps = || (0..9).map(f64::from);
        let mut derivative = Vec::new();
        for k in steps() {
            let sign = if k % 2.0 == 1.0 { -1.0 } else { 1.0 };
            derivative.extend([0.0, 1.0].map(|a| sign * (0.1 + 0.07 * a) / (1.0 + k)));
        }
        let energy: Vec<f64> = steps().map(|k| barrier - 0.01 * k / 3.0).collect();
        let weights: Vec<f64> = steps().map(|k| 0.3 / (k + 2.0)).collect();
        let rate: Vec<f64> = steps().map(|k| 0.002 * (k + 1.0)).collect();
        let masses = [1836.152, 21874.66];
        let sum = ActionSum::new(&masses, &derivative, &energy, barrier, &weights, &rate);
        // The binary64 neighbours of the sum in rational arithmetic.
        let (lo, hi) = (-0.677677089208254, -0.6776770892082539);
        assert_eq!(sum.real.bounds().expect("a finite action"), (lo, hi));
        assert_eq!(sum.action, hi);
        assert_eq!(sum.width().expect("a finite width"), hi - lo);

        let still = ActionSum::new(&masses, &[0.0; 18], &[barrier; 9], barrier, &weights, &rate);
        assert_eq!(still.real.bounds().expect("no action"), (0.0, 0.0));
        assert_eq!(still.width().expect("no width"), 0.0);

        let overflow = ActionSum::new(&masses, &[1e200; 18], &energy, barrier, &weights, &rate);
        assert!(matches!(
            overflow.width(),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));
    }

    #[test]
    fn a_priced_action_width_replaces_only_a_smaller_heuristic() {
        let heuristic = 3.0e-9;
        let priced = 1.0e-12;
        assert!(matches!(
            charge_action(heuristic, priced),
            Ok(piece) if piece.to_bits() == heuristic.to_bits()
        ));
        assert!(matches!(
            charge_action(priced, heuristic),
            Ok(piece) if piece.to_bits() == heuristic.to_bits()
        ));
        assert!(matches!(
            charge_action(heuristic, heuristic),
            Ok(piece) if piece.to_bits() == heuristic.to_bits()
        ));
        for (roundoff, width) in [
            (f64::NAN, priced),
            (heuristic, f64::INFINITY),
            (-1.0, priced),
        ] {
            assert!(matches!(
                charge_action(roundoff, width),
                Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
            ));
        }
    }
}
