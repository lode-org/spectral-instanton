//! One rounding boundary for every chirp term that enters `ln kappa`.
//!
//! A value is a [`Binary128Interval`]. Products, sums, and quotients keep a
//! rigorous absolute width, including cancellation, underflow, and
//! subnormal inputs. The widths meet the cold bar in one place. A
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
use rgsafemath_core::Binary128Interval;
#[cfg(test)]
use rgsafemath_core::Binary128;

const NON_FINITE: &str = "a chirp action term";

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

/// The interval of one finite `f64`.
fn exact(value: f64) -> Result<Binary128Interval, SiError> {
    if !value.is_finite() {
        return Err(SiError::NonFinite {
            quantity: NON_FINITE.into(),
        });
    }
    Ok(Binary128Interval::from_f64(value))
}

/// `value`, refused when an end is infinite or no number.
fn finite(value: Binary128Interval) -> Result<Binary128Interval, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(uncertified())
    }
}

/// The `f64` ends around `value`.
fn bounds(value: Binary128Interval) -> Result<(f64, f64), SiError> {
    let ends = value.to_f64_interval();
    if ends.lo.is_finite() && ends.hi.is_finite() && ends.lo <= ends.hi {
        Ok((ends.lo, ends.hi))
    } else {
        Err(uncertified())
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
    let real = node_span(
        exact(density)?,
        exact(potential)?,
        exact(weight)?,
        exact(rate)?,
        exact(extra)?,
    )?;
    let (lo, hi) = bounds(real)?;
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

fn node_span(
    density: Binary128Interval,
    potential: Binary128Interval,
    weight: Binary128Interval,
    rate: Binary128Interval,
    extra: Binary128Interval,
) -> Result<Binary128Interval, SiError> {
    let kinetic = Binary128Interval::from_f64(0.5) * density * rate;
    // A zero weight would hide a quotient by zero.
    let potential_term = finite(potential / rate)?;
    finite(weight * (kinetic + potential_term) + extra)
}

/// Left fold of `terms`, with an enclosure of the real sum.
#[cfg(test)]
pub fn density_sum(terms: &[f64]) -> Result<Priced, SiError> {
    let mut wide = Binary128Interval::ZERO;
    let mut legacy = 0.0;
    for term in terms {
        wide = wide + exact(*term)?;
        legacy += *term;
    }
    let (lo, hi) = bounds(wide)?;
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
    let real = node_span(
        Binary128Interval::new(
            Binary128::from_f64(density.lo),
            Binary128::from_f64(density.hi),
        ),
        exact(potential)?,
        exact(weight)?,
        exact(rate)?,
        exact(extra)?,
    )?;
    let (lo, hi) = bounds(real)?;
    Ok(Priced {
        legacy: legacy_node(density.legacy, potential, weight, rate, extra),
        lo,
        hi,
    })
}

/// Kinetic density `mass * x * x`, summed on the left.
#[derive(Clone, Copy, Debug)]
pub struct Density {
    wide: Binary128Interval,
    failed: bool,
}

impl Density {
    pub fn zero() -> Self {
        Self {
            wide: Binary128Interval::ZERO,
            failed: false,
        }
    }

    pub fn include(&mut self, mass: f64, sample: f64) -> Result<(), SiError> {
        let term = (|| {
            let sample = exact(sample)?;
            finite(self.wide + exact(mass)? * sample * sample)
        })();
        match term {
            Ok(sum) => {
                self.wide = sum;
                Ok(())
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }
}

/// Running enclosure of the chirped action.
#[derive(Clone, Debug)]
pub struct ActionBound {
    total: Binary128Interval,
    failed: bool,
}

impl ActionBound {
    pub fn new() -> Self {
        Self {
            total: Binary128Interval::ZERO,
            failed: false,
        }
    }

    /// `weight * (0.5 * density * rate + (energy - barrier) / rate)`.
    ///
    /// `energy` and `barrier` enter as exact floating-point values. Their
    /// difference is formed in the enclosure.
    pub fn include_node(
        &mut self,
        density: &Density,
        energy: f64,
        barrier: f64,
        weight: f64,
        rate: f64,
    ) -> Result<(), SiError> {
        if density.failed {
            self.failed = true;
            return Ok(());
        }
        let total = (|| {
            finite(
                self.total
                    + node_span(
                        density.wide,
                        exact(energy)? - exact(barrier)?,
                        exact(weight)?,
                        exact(rate)?,
                        Binary128Interval::ZERO,
                    )?,
            )
        })();
        match total {
            Ok(total) => self.total = total,
            Err(_) => self.failed = true,
        }
        Ok(())
    }

    /// Absolute error of reporting `legacy` as the action.
    pub fn error(&self, legacy: f64) -> Result<f64, SiError> {
        if self.failed || !legacy.is_finite() {
            return Err(uncertified());
        }
        let (lo, hi) = bounds(self.total)?;
        let mut lo = lo;
        let mut hi = hi;
        if legacy < lo {
            lo = legacy;
        }
        if legacy > hi {
            hi = legacy;
        }
        Priced { legacy, lo, hi }.legacy_error()
    }
}

impl Default for ActionBound {
    fn default() -> Self {
        Self::new()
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
    let up = crate::outward::add_up(left, right);
    if up > 0.0 {
        return up;
    }
    let down = crate::outward::sub_down(left, -right);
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
    // A nearest subtraction can land on the certification bar when the real
    // gap sits one rounding above it.
    let magnitude = if left >= right {
        crate::outward::add_up(left, -right)
    } else {
        crate::outward::add_up(right, -left)
    };
    if !magnitude.is_finite() {
        return Err(uncertified());
    }
    Ok(magnitude)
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

    fn action_error(nodes: &[Node], legacy: f64) -> Result<f64, SiError> {
        let mut action = ActionBound::new();
        for node in nodes {
            let mut density = Density::zero();
            for (mass, velocity) in node.density {
                density.include(mass, velocity)?;
            }
            action.include_node(&density, node.energy, 0.0234, node.weight, node.rate)?;
        }
        action.error(legacy)
    }

    struct Node {
        density: [(f64, f64); 2],
        energy: f64,
        weight: f64,
        rate: f64,
    }

    #[test]
    fn the_error_of_a_small_action_keeps_its_bits() {
        let node = |light, heavy, energy, weight, rate| Node {
            density: [(1836.0, light), (29156.0, heavy)],
            energy,
            weight,
            rate,
        };
        let nodes = [
            node(0.013, -0.0021, 0.0123, 0.0245, 0.7),
            node(0.31, -0.017, 0.0191, 0.049, 0.9),
            node(-0.2, 0.04, 0.0229, 0.0245, 1.3),
        ];
        assert_eq!(
            action_error(&nodes, 5.991846419318966).expect("a small action"),
            2.0_f64.powi(-50)
        );
    }

    #[test]
    fn an_action_without_a_finite_enclosure_is_refused() {
        let node = |energy, weight, rate| Node {
            density: [(1.0, 0.5), (1.0, 0.0)],
            energy,
            weight,
            rate,
        };
        // A zero weight does not hide the quotient by a zero rate.
        for (energy, weight, rate, legacy) in [
            (1.0, 1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, f64::from_bits(1), 0.0),
            (f64::MAX, 1.0, 1.0, f64::MAX),
            (f64::MAX, 2.0, 1.0, 0.0),
            (f64::NAN, 1.0, 1.0, 0.0),
            (1.0, f64::INFINITY, 1.0, 0.0),
        ] {
            assert!(
                matches!(
                    action_error(&[node(energy, weight, rate)], legacy),
                    Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
                ),
                "energy {energy}, weight {weight}, rate {rate} got a bound"
            );
        }
        assert_eq!(action_error(&[node(1.0, 0.0, 1.0)], 0.0).unwrap(), 0.0);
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

    /// `1 - (-2^-54)` rounds down to one and `1 - (-(2^-53 + 2^-60))`
    /// rounds up to `1 + 2^-52`. Both upward gaps are `1 + 2^-52`. A
    /// nearest gap that already rounded up stays where it is.
    #[test]
    fn an_inexact_gap_is_the_upward_rounding() {
        let one_up = 1.0_f64.next_up();
        let below = 2.0_f64.powi(-54);
        let above = 2.0_f64.powi(-53) + 2.0_f64.powi(-60);
        assert_eq!(1.0 + below, 1.0);
        assert_eq!(1.0 + above, one_up);
        for (right, name) in [(below, "2^-54"), (above, "2^-53 + 2^-60")] {
            for gap in [abs_diff(1.0, -right), abs_diff(-right, 1.0)] {
                let gap = gap.expect("a finite gap");
                assert_eq!(
                    gap.to_bits(),
                    one_up.to_bits(),
                    "abs_diff of 1 and -({name}) is {gap:e}, the upward gap is {one_up:e}"
                );
            }
        }
        assert_eq!(abs_diff(0.25, 0.25).unwrap().to_bits(), 0.0_f64.to_bits());
        assert!(matches!(
            abs_diff(f64::MAX, -f64::MAX),
            Err(SiError::Numeric(NumericRefusal::UncertifiedRate))
        ));
    }
}
