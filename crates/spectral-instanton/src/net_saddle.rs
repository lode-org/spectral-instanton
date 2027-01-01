//! Next-order uniform microcanonical transmission.
//!
//! Kemble's connection is `N = 1/(1+exp(W0))`. The uniform connection folds
//! in the next phase integral `W2`,
//!
//! `N = sinh²γ / (sinh²γ + cosh²φ)`, `φ = (W_floor + W2)/2`,
//! `γ = (W_floor - W0)/2`,
//!
//! which is `1/(1+exp(W0-δ))`. Deep under a barrier `δ → -W2`. On the
//! symmetric Eckart barrier the next-order integral is the constant
//! `W2 = -π²/(4α)`, so that deep limit is `δ → +π²/(4α)`. That Eckart
//! formula keeps the linear truncation of the comparison phase. The
//! general map is the Miller–Good comparison: the same two integrals
//! identify an Eckart barrier whose exact transmission is used, and
//! `W2` may depend on energy. The unmatched fourth-order piece is
//! `W4 - W2^3/π^2` and it enters the phase exponent. A molecular
//! surface has no canonical complex continuation here, so its
//! next-order term is refused. A bimolecular entrance is an explicit
//! [`Entrance`], not `ColdSystem::molecule`, and is refused before any
//! reactant search.
//!
//! A Maslov index does not enter this exponent. It counts caustics for a
//! bound-state condition. The tunnelling factor uses only the closed
//! branch of the square root. `W2` along the instanton is one `O(ℏ)`
//! term: transverse anharmonicity and curvature of the path are the same
//! order, and the leading cold `ln κ` already contains only the `O(ℏ⁰)`
//! transverse determinant.

use std::cmp::Ordering;
use std::fmt;
use std::sync::{Arc, Mutex};

use maryada::{EnclosureOps, Interval, IntervalOps};
use ndarray::ArrayView1;
use rgsaddle::IndexCheck;
use rgsafemath_core::{log_add_exp_certified, log_sinh_positive};
use rustfft::num_complex::Complex;

use crate::certified_math;
use crate::climb;
use crate::cold::ColdRate;
#[cfg(test)]
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::forcegate::RgpotGate;
use crate::galerkin::{cc_grid, dealias_m};
use crate::index::settled_index;
use crate::pes::Pes;
use crate::log_domain::log_cosh;
pub use crate::quantum_rate::eckart_exact_transmission;
use crate::quantum_rate::{exact_eckart_rate, Eckart};
use crate::spectral::KB_DEFAULT;
use crate::surface::PesPoint;

const PI: f64 = std::f64::consts::PI;

/// Leading and next-order barrier integrals, with the quadrature bar.
#[derive(Debug, Clone, Copy)]
pub struct ActionPair {
    pub w0: f64,
    pub w2: f64,
    pub bar: f64,
}

/// Uniform transmission and the Kemble value it is compared with.
#[derive(Debug, Clone, Copy)]
pub struct Transmission {
    pub probability: f64,
    pub kemble: f64,
    pub delta: f64,
    pub w0: f64,
    pub w2: f64,
    pub gamma: f64,
    pub phi: f64,
    pub bound: f64,
}

/// Thermal Eckart rate from the truncated phase, beside Kemble and the exact rate.
///
/// On the symmetric barrier the comparison potential is the barrier. `log_kappa`
/// replaces `sqrt(1 - π²/(4α²))` by its linear Taylor polynomial, and
/// `quadratic_log_kappa` keeps the next term. The gaps to [`exact_eckart_rate`]
/// are those remainders. They are not a comparison with Kemble or with RPI.
#[derive(Debug, Clone, Copy)]
pub struct NetRate {
    pub log_kappa: f64,
    pub bar: f64,
    pub quadratic_log_kappa: f64,
    pub quadratic_bar: f64,
    pub kemble_log_kappa: f64,
    pub kemble_bar: f64,
    pub exact_log_kappa: f64,
    pub exact_bar: f64,
    pub w2: f64,
    pub w2_bar: f64,
    pub truncation_bound: f64,
    pub quadratic_truncation: f64,
}

/// Why `(W0, W2)` is not a symmetric-Eckart comparison transmission.
///
/// The same predicate is the domain of [`comparison_transmission`],
/// [`phase_corrected_transmission`], and [`comparison_claim`]. A quadrature
/// bar does not open or close it.
#[derive(Debug, Clone, Copy)]
pub enum ComparisonRefusal {
    /// `W2` is not a negative finite integral, so `α = -π²/(4 W2)` is not an opacity.
    Opacity { w2: f64 },
    /// `α ≤ π/2`, so `φ = sqrt(α² - π²/4)` is not real.
    Parabolic { alpha: f64 },
    /// `γ = α - W0/2 ≤ 0`. The map has crossed its fictitious threshold.
    Domain { gamma: f64, alpha: f64, w0: f64 },
    /// An input of the comparison was not finite.
    NotFinite { what: &'static str },
}

impl fmt::Display for ComparisonRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ComparisonRefusal::Opacity { w2 } => {
                write!(f, "comparison opacity is not real: W2 {w2:.16e}")
            }
            ComparisonRefusal::Parabolic { alpha } => {
                write!(f, "comparison opacity {alpha:.16e} is at or below π/2")
            }
            ComparisonRefusal::Domain { gamma, alpha, w0 } => write!(
                f,
                "comparison domain: gamma {gamma:.16e} at alpha {alpha:.16e} W0 {w0:.16e} is not positive"
            ),
            ComparisonRefusal::NotFinite { what } => {
                write!(f, "comparison {what} is not finite")
            }
        }
    }
}

impl std::error::Error for ComparisonRefusal {}

/// Entrance channel of a cold orbit, declared by the caller.
///
/// This is not [`crate::cold::ColdSystem::molecule`]. That flag means a
/// free `3N` Cartesian molecule. A bound unimolecular isomerization is
/// `molecule` and still [`Entrance::Unimolecular`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entrance {
    /// Bound reactant. The zero-point sums every mode above the rigid kernel.
    Unimolecular,
    /// Dissociative asymptote. Refused before [`crate::climb::relax_minimum`].
    Bimolecular,
}

/// A one-dimensional continuum threshold does not apply.
///
/// `Ok` carries this refusal. [`StationError`] is a failed relaxation or
/// a surface error, not a physical refusal.
#[derive(Debug, Clone)]
pub enum ContinuumRefusal {
    /// The caller declared a dissociative entrance.
    Bimolecular,
    /// The relaxed Hessian is not positive on the vibrational complement.
    Dissociative { unbound: usize, bound: usize },
    /// The classical orbit energy lies below the reactant zero-point.
    BelowZeroPoint {
        orbit: f64,
        spread: f64,
        well: f64,
        zero_point: f64,
    },
    /// The orbit is above the zero-point and the surface has no certified continuation.
    NoComplexContinuation { orbit: f64, zero_point: f64 },
}

impl fmt::Display for ContinuumRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContinuumRefusal::Bimolecular => {
                f.write_str("the entrance channel is a bimolecular asymptote")
            }
            ContinuumRefusal::Dissociative { unbound, bound } => write!(
                f,
                "the relaxed reactant is dissociative: {unbound} unbound modes and {bound} bound modes"
            ),
            ContinuumRefusal::BelowZeroPoint {
                orbit,
                spread,
                well,
                zero_point,
            } => write!(
                f,
                "the classical orbit {orbit:.16e} ± {spread:.16e} lies below the reactant zero-point {zero_point:.16e} above the well {well:.16e}"
            ),
            ContinuumRefusal::NoComplexContinuation { orbit, zero_point } => write!(
                f,
                "the molecular next-order term is not enclosed at orbit {orbit:.16e} above the zero-point {zero_point:.16e}"
            ),
        }
    }
}

impl std::error::Error for ContinuumRefusal {}

/// Failure of the reactant relaxation, distinct from a physical refusal.
#[derive(Debug, Clone)]
pub enum StationError {
    Surface(SiError),
    /// `climb::relax_minimum` stopped with `grad_norm > gtol`.
    ///
    /// `rgmin` returns `Ok` in that case unless
    /// `Control::with_require_convergence` asks for an error, which that
    /// session does not.
    NotConverged {
        grad_norm: f64,
        gtol: f64,
    },
}

impl fmt::Display for StationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StationError::Surface(error) => write!(f, "{error}"),
            StationError::NotConverged { grad_norm, gtol } => write!(
                f,
                "relax_minimum stopped at grad_norm {grad_norm:.16e} above gtol {gtol:.16e}"
            ),
        }
    }
}

impl std::error::Error for StationError {}

impl From<SiError> for StationError {
    fn from(error: SiError) -> Self {
        StationError::Surface(error)
    }
}

fn gt(left: f64, right: f64) -> bool {
    left.partial_cmp(&right) == Some(Ordering::Greater)
}

fn lt(left: f64, right: f64) -> bool {
    left.partial_cmp(&right) == Some(Ordering::Less)
}

fn ge(left: f64, right: f64) -> bool {
    matches!(
        left.partial_cmp(&right),
        Some(Ordering::Greater | Ordering::Equal)
    )
}

fn kahan(sum: &mut f64, corr: &mut f64, term: f64) {
    let adjusted = term - *corr;
    let (next, err) = rgsafemath_core::two_sum(*sum, adjusted);
    *corr = -err;
    *sum = next;
}

fn roundoff_of(terms: usize, scale: f64) -> Result<f64, SiError> {
    let charged = certified_math::charged_steps(terms)
        .ok_or_else(|| SiError::runtime("a quadrature roundoff count overflowed"))?;
    let accumulation = charged as f64 * f64::EPSILON;
    if !(lt(accumulation, 1.0) && scale.is_finite() && ge(scale, 0.0)) {
        return Err(SiError::runtime(
            "a quadrature roundoff bound ceased to be finite",
        ));
    }
    require_finite(
        accumulation / (1.0 - accumulation) * scale,
        "a quadrature roundoff bound",
    )
}

fn require_finite(value: f64, what: &str) -> Result<f64, SiError> {
    if !value.is_finite() {
        return Err(SiError::runtime(format!("{what} is not finite")));
    }
    Ok(value)
}

fn exact_interval(value: f64) -> Interval {
    Interval::new(value, value)
}

fn interval_upper(value: Interval, what: &str) -> Result<f64, SiError> {
    require_finite(value.sup(), what)
}

fn pinned_complex_exp(value: Complex<f64>) -> Complex<f64> {
    let magnitude = rgsafemath_core::exp_certified(value.re);
    Complex::new(
        magnitude * rgsafemath_core::cos_certified(value.im),
        magnitude * rgsafemath_core::sin_certified(value.im),
    )
}

fn pinned_complex_sqrt(value: Complex<f64>) -> Complex<f64> {
    if value.re == 0.0 && value.im == 0.0 {
        return Complex::new(0.0, value.im);
    }
    let magnitude = rgsafemath_core::hypot_certified(value.re, value.im);
    if value.re >= 0.0 {
        let real = ((magnitude + value.re) * 0.5).sqrt();
        Complex::new(real, value.im / (2.0 * real))
    } else {
        let imaginary = ((magnitude - value.re) * 0.5).sqrt().copysign(value.im);
        Complex::new(value.im / (2.0 * imaginary), imaginary)
    }
}

fn pinned_complex_log(value: Complex<f64>) -> Complex<f64> {
    Complex::new(
        rgsafemath_core::ln_certified(rgsafemath_core::hypot_certified(value.re, value.im)),
        rgsafemath_core::atan2_certified(value.im, value.re),
    )
}

fn pinned_complex_acosh(value: Complex<f64>) -> Complex<f64> {
    pinned_complex_log(
        value
            + pinned_complex_sqrt(value - Complex::new(1.0, 0.0))
                * pinned_complex_sqrt(value + Complex::new(1.0, 0.0)),
    )
}

fn pinned_complex_sinh_cosh(value: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    let sine = rgsafemath_core::sin_certified(value.im);
    let cosine = rgsafemath_core::cos_certified(value.im);
    (
        Complex::new(
            rgsafemath_core::sinh_certified(value.re) * cosine,
            rgsafemath_core::cosh_certified(value.re) * sine,
        ),
        Complex::new(
            rgsafemath_core::cosh_certified(value.re) * cosine,
            rgsafemath_core::sinh_certified(value.re) * sine,
        ),
    )
}

fn pinned_complex_sin_cos(value: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    let sine = rgsafemath_core::sin_certified(value.re);
    let cosine = rgsafemath_core::cos_certified(value.re);
    let sinh = rgsafemath_core::sinh_certified(value.im);
    let cosh = rgsafemath_core::cosh_certified(value.im);
    (
        Complex::new(sine * cosh, cosine * sinh),
        Complex::new(cosine * cosh, -sine * sinh),
    )
}

fn summed_bar(parts: &[f64], what: &str) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for part in parts {
        if !(part.is_finite() && ge(*part, 0.0)) {
            return Err(SiError::runtime(format!(
                "{what} has a non-finite component"
            )));
        }
        sum = require_finite(sum + part, what)?;
    }
    require_finite(sum.next_up(), what)
}

/// `coth γ = 1 + 2/(e^{2γ}-1)`.
///
/// When `e^{2γ}` overflows, `2/(e^{2γ}-1)` is below every positive finite
/// value, so `coth` is 1 at this precision.
fn coth_positive(gamma: f64) -> Result<f64, SiError> {
    if !(gamma.is_finite() && gamma > 0.0) {
        return Err(SiError::value("the comparison wave is not positive"));
    }
    let twice = 2.0 * gamma;
    if twice >= rgsafemath_core::ln_certified(f64::MAX) {
        return Ok(1.0_f64.next_up());
    }
    let value = 1.0 + 2.0 / (rgsafemath_core::exp_certified(twice) - 1.0);
    require_finite(value, "coth of the comparison wave")
}

fn action_bars(w0_bar: f64, w2_bar: f64) -> Result<(), SiError> {
    if !(w0_bar.is_finite() && ge(w0_bar, 0.0) && w2_bar.is_finite() && ge(w2_bar, 0.0)) {
        return Err(SiError::value("an action bar is not a finite magnitude"));
    }
    Ok(())
}

/// `|ΔN|` from the phase remainder and from the `W0` error.
///
/// `|∂N/∂φ| ≤ 1/2` and a `W2` error moves `φ` by half of that error.
/// `|∂N/∂γ| = 2 N (1-N) coth γ ≤ (1/2) coth γ` and `|Δγ| = |ΔW0|/2`.
/// The two contributions are different inputs, so they add.
pub fn eckart_probability_bound(
    opacity: f64,
    w2_bar: f64,
    gamma: f64,
    w0_bar: f64,
) -> Result<f64, SiError> {
    action_bars(w0_bar, w2_bar)?;
    let phi_gap = eckart_phi_gap(opacity, w2_bar)?;
    let coth = coth_positive(gamma)?;
    let from_phase = 0.5 * (phi_gap + 0.5 * w2_bar);
    let from_action = 0.25 * coth * w0_bar;
    require_finite(from_phase + from_action, "the Eckart probability bound")?;
    Ok((from_phase + from_action).next_up())
}

/// `|Δ ln N|` from the phase remainder and from the `W0` error.
///
/// `|∂ ln N/∂φ| ≤ 2` and `|∂ ln N/∂γ| ≤ 2 coth γ`, with `|Δγ| = |ΔW0|/2`.
pub fn eckart_log_bound(
    opacity: f64,
    w2_bar: f64,
    gamma: f64,
    w0_bar: f64,
) -> Result<f64, SiError> {
    action_bars(w0_bar, w2_bar)?;
    let phi_gap = eckart_phi_gap(opacity, w2_bar)?;
    let coth = coth_positive(gamma)?;
    let bound = 2.0 * phi_gap + w2_bar + coth * w0_bar;
    require_finite(bound, "the Eckart log bound")?;
    Ok(bound.next_up())
}

/// Lagrange remainder of `√(1-u)` after the quadratic term, as `|Δφ|`.
///
/// `φ_quad = α(1 - u/2 - u²/8)` and `φ_exact = α √(1-u)`. The remainder of
/// the Taylor polynomial of degree 2 is `f'''(ξ) u³/6`, and
/// `|f'''(ξ)| ≤ (3/8) (1-u)^{-5/2}`, so
/// `|Δφ| ≤ α u³ / (16 (1-u)^{5/2})`. A quadrature error in `W2` moves
/// `φ = α + W2/2 + W2³/(2π²)` by `1/2 + (3/8) u`.
pub fn eckart_quadratic_phi_gap(opacity: f64, w2_bar: f64) -> Result<f64, SiError> {
    if !gt(opacity, 0.5 * PI) {
        return Err(SiError::value(
            "Eckart opacity must make the barrier parameter real",
        ));
    }
    if !(ge(w2_bar, 0.0) && w2_bar.is_finite()) {
        return Err(SiError::value("the W2 bar is not a finite magnitude"));
    }
    let u = PI * PI / (4.0 * opacity * opacity);
    let base = 1.0 - u;
    if !gt(base, 0.0) {
        return Err(SiError::runtime(
            "the Eckart remainder base is not positive",
        ));
    }
    let lagrange = opacity * u.powi(3) / (16.0 * base.powi(2) * base.sqrt());
    let slope = 0.5 + 0.375 * u;
    require_finite(lagrange + slope * w2_bar, "the quadratic Eckart remainder")
}

/// `|Δ ln N|` from [`eckart_quadratic_phi_gap`] plus the `W0` error.
///
/// `|∂ ln N/∂φ| ≤ 2` and `|∂ ln N/∂γ| ≤ 2 coth γ`, with `|Δγ| = |ΔW0|/2`.
pub fn eckart_quadratic_log_bound(
    opacity: f64,
    w2_bar: f64,
    gamma: f64,
    w0_bar: f64,
) -> Result<f64, SiError> {
    action_bars(w0_bar, w2_bar)?;
    let phi_gap = eckart_quadratic_phi_gap(opacity, w2_bar)?;
    let coth = coth_positive(gamma)?;
    let bound = 2.0 * phi_gap + coth * w0_bar;
    require_finite(bound, "the quadratic Eckart log bound")?;
    Ok(bound.next_up())
}

fn eckart_phi_gap(opacity: f64, w2_bar: f64) -> Result<f64, SiError> {
    if !gt(opacity, 0.5 * PI) {
        return Err(SiError::value(
            "Eckart opacity must make the barrier parameter real",
        ));
    }
    if !(ge(w2_bar, 0.0) && w2_bar.is_finite()) {
        return Err(SiError::value("the W2 bar is not a finite magnitude"));
    }
    let u = PI * PI / (4.0 * opacity * opacity);
    let base = 1.0 - u;
    if !gt(base, 0.0) {
        return Err(SiError::runtime(
            "the Eckart remainder base is not positive",
        ));
    }
    let phi_gap = opacity * u * u / (8.0 * base * base.sqrt());
    require_finite(phi_gap, "the Eckart remainder")
}

fn closer(previous: Complex<f64>, candidate: Complex<f64>) -> Complex<f64> {
    let agree = (candidate - previous).norm();
    let flip = (candidate + previous).norm();
    if !gt(agree, flip) {
        candidate
    } else {
        -candidate
    }
}

/// Relative condition of forming `value - energy`.
///
/// Higham's subtraction bound carries the factor
/// `(abs(value) + abs(energy)) / abs(value - energy)`. It grows near a
/// coalescing turning-point pair and is accumulated pointwise with each
/// contour density rather than hidden in a fixed operation count.
fn subtraction_condition(value: Complex<f64>, energy: f64) -> Result<f64, SiError> {
    let gap = (value - Complex::new(energy, 0.0)).norm();
    if !gt(gap, 0.0) {
        return Err(SiError::runtime(
            "the contour subtraction is singular at a sample",
        ));
    }
    let condition = (value.norm() + energy.abs()) / gap;
    if !(condition.is_finite() && ge(condition, 1.0)) {
        return Err(SiError::runtime(
            "the contour subtraction condition is not finite",
        ));
    }
    Ok(condition.next_up())
}

struct Ellipse {
    center_re: f64,
    a: f64,
    b: f64,
}

fn ellipse_sample(ellipse: &Ellipse, theta: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    let (sine, cosine) = pinned_complex_sin_cos(theta);
    let q = Complex::new(
        ellipse.center_re + ellipse.a * cosine.re - ellipse.b * sine.im,
        ellipse.a * cosine.im + ellipse.b * sine.re,
    );
    let dq = Complex::new(
        -ellipse.a * sine.re - ellipse.b * cosine.im,
        -ellipse.a * sine.im + ellipse.b * cosine.re,
    );
    (q, dq)
}

/// Distance from the real angle axis to the nearest preimage of a limit.
///
/// With `z = exp(i theta)`, the centered ellipse satisfies
/// `(a+b) z² - 2 q z + (a-b) = 0`.  A limit at `q` is therefore reached at
/// imaginary angle distance `|ln |z||`.  Half of the smallest such distance
/// leaves a closed analytic strip between the integration path and every
/// supplied turning point or pole.
fn ellipse_strip_half_width(ellipse: &Ellipse, limits: &[Complex<f64>]) -> Result<f64, SiError> {
    let denominator = require_finite(ellipse.a + ellipse.b, "the ellipse inverse denominator")?;
    if !gt(denominator.abs(), 0.0) {
        return Err(SiError::continuation(
            "the contour has no invertible angle map",
        ));
    }
    let focus_squared = ellipse.a * ellipse.a - ellipse.b * ellipse.b;
    let mut nearest = f64::INFINITY;
    for limit in limits {
        let shifted = *limit - Complex::new(ellipse.center_re, 0.0);
        let radical = pinned_complex_sqrt(shifted * shifted - Complex::new(focus_squared, 0.0));
        for root in [
            (shifted + radical) / denominator,
            (shifted - radical) / denominator,
        ] {
            let modulus = root.norm();
            if gt(modulus, 0.0) && modulus.is_finite() {
                let distance = rgsafemath_core::ln_certified(modulus).abs();
                if gt(distance, 0.0) && lt(distance, nearest) {
                    nearest = distance;
                }
            }
        }
    }
    if !nearest.is_finite() {
        return Err(SiError::continuation(
            "the contour has no finite analytic-strip clearance",
        ));
    }
    lower_formed(0.5 * nearest, 24, "the contour analytic-strip half-width")
}

fn strip_radius(ellipse: &Ellipse, half_width: f64) -> Result<(f64, f64, f64), SiError> {
    let width = exact_interval(half_width);
    let a = exact_interval(ellipse.a.abs());
    let b = exact_interval(ellipse.b.abs());
    let hyperbolic = width.exp();
    let radius = interval_upper((a + b) * hyperbolic, "the strip contour radius")?;
    let imaginary = interval_upper(
        b * width.cosh() + a * width.sinh(),
        "the strip imaginary-coordinate bound",
    )?;
    let derivative = interval_upper((a + b) * hyperbolic, "the strip contour derivative")?;
    Ok((radius, imaginary, derivative))
}

/// Periodic trapezoidal remainder for an integrand analytic in
/// `|Im theta| < half_width`.
///
/// If `|f| <= magnitude` on both strip boundaries, the Fourier-coefficient
/// estimate gives
///
/// `|I - I_N| <= 4 pi magnitude / (exp(N half_width) - 1)`.
///
/// `trap_contour(panels, ..)` uses two `panels`-panel half-turns, hence
/// `N = 2 panels`.  This bound depends only on the precomputed strip and
/// boundary supremum, never on the quadrature output or its reference gap.
fn periodic_trapezoid_bound(
    panels: usize,
    half_width: f64,
    magnitude: f64,
    what: &str,
) -> Result<f64, SiError> {
    let nodes = panels
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("the contour node count overflowed"))?;
    let exponent = lower_formed(
        nodes as f64 * half_width,
        3,
        "the trapezoidal strip exponent",
    )?;
    let decay = interval_upper(
        exact_interval(-exponent).exp(),
        "the trapezoidal strip decay",
    )?;
    let denominator = lower_formed(1.0 - decay, 2, "the trapezoidal strip denominator")?;
    upper_formed(4.0 * PI * magnitude * decay / denominator, 8, what)
}

struct Contour {
    w0: f64,
    w2: f64,
    bar: f64,
    bar0: f64,
    bar2: f64,
    imag: f64,
}

struct ContourSample {
    w0: Complex<f64>,
    w2: Complex<f64>,
    abs_w0: f64,
    abs_w2: f64,
    panels: usize,
}

fn orient_action(sample: &mut ContourSample, below: bool) -> Result<(), SiError> {
    let positive = gt(sample.w0.re, 0.0);
    let negative = lt(sample.w0.re, 0.0);
    if positive == negative {
        return Err(SiError::runtime(
            "the contour action has no real orientation",
        ));
    }
    if positive != below {
        sample.w0 = -sample.w0;
        sample.w2 = -sample.w2;
    }
    Ok(())
}

/// Relative-error step count for one `W2` sample.
///
/// Higham, *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
/// §3.1 and (3.4)–(3.6): a sum of `n` terms, each formed with relative error
/// at most `γ_k`, has absolute error at most `γ_{n+k}` times the sum of
/// absolute values. The absolute sums in [`trap_contour`] are weighted by
/// the pointwise subtraction condition `(abs(V) + E) / abs(V - E)`, so the
/// fixed step count does not assume that forming `V - E` is well conditioned.
/// A power `m` multiplies the upstream step count by `m`
/// (`(1+δ)^m`), and a product adds the factors' counts. One step is one
/// real arithmetic operation or one real elementary function.
///
/// Ellipse 15. `z = q/width` adds 2. `cosh` is four elementary evaluations
/// and two products (6). `sech² = 1/cosh²` doubles that count and adds the
/// product and the reciprocal (12). `tanh` adds 9. The product and the
/// final scale add 8, so the slope has 92 steps. The square doubles the
/// scaled slope and adds its own product. `(V-E)·2m` has 63 steps before
/// the square root halves the relative error and adds 8. `p^5` multiplies
/// that by 5 and adds three products (18). The quotient adds 11, the line
/// element 17, the product 6, and the constant scale 2.
const ELLIPSE_STEPS: usize = 15;
const Z_STEPS: usize = ELLIPSE_STEPS + 2;
const COSH_STEPS: usize = Z_STEPS + 6;
const SECH2_STEPS: usize = 2 * COSH_STEPS + 12;
const TANH_STEPS: usize = Z_STEPS + 9;
const SLOPE_STEPS: usize = SECH2_STEPS + TANH_STEPS + 8;
const SQUARE_STEPS: usize = 2 * (SLOPE_STEPS + 2) + 6;
const VALUE_STEPS: usize = SECH2_STEPS + 2;
const UNDER_STEPS: usize = VALUE_STEPS + 3;
const ROOT_STEPS: usize = UNDER_STEPS.div_ceil(2) + 8;
const POWER5_STEPS: usize = 5 * ROOT_STEPS + 18;
const QUOTIENT_STEPS: usize = SQUARE_STEPS + POWER5_STEPS + 11;
const PHASE_FORMATION: usize = QUOTIENT_STEPS + (ELLIPSE_STEPS + 2) + 6 + 2;

/// Same model for the fourth-order density.
///
/// The denominator is `p^11`, so the momentum count is multiplied by 11
/// and the three products in the binary power are added (30). The numerator
/// is degree 4 in the derivatives: `q^4` doubles twice (78), `level^3`
/// triples the level, and `d1^4` quadruples `d1`, on top of the products
/// that assemble the five terms (the 102 real steps of that expression).
const FOURTH_Q_STEPS: usize = 2 * (2 * ELLIPSE_STEPS + 6) + 6;
const FOURTH_LEVEL_STEPS: usize = 3 * (VALUE_STEPS + 3);
const FOURTH_D1_STEPS: usize = 4 * (SLOPE_STEPS + 2);
const FOURTH_FORMATION: usize =
    11 * ROOT_STEPS + 30 + FOURTH_Q_STEPS + FOURTH_LEVEL_STEPS + FOURTH_D1_STEPS + 102;

fn contour_from_sample(sample: &ContourSample, formation: usize) -> Result<Contour, SiError> {
    let terms = sample
        .panels
        .checked_add(formation)
        .ok_or_else(|| SiError::runtime("contour roundoff count overflowed"))?;
    let bar0 = roundoff_of(terms, sample.abs_w0)?;
    let bar2 = roundoff_of(terms, sample.abs_w2)?;
    let bar = summed_bar(&[bar0, bar2], "the combined contour bar")?;
    let imag = summed_bar(
        &[sample.w0.im.abs(), sample.w2.im.abs()],
        "the contour imaginary residual",
    )?;
    Ok(Contour {
        w0: sample.w0.re,
        w2: sample.w2.re,
        // `bar0` bounds the `W0` integral and `bar2` bounds the `W2`
        // integral. They are independent roundoff contributions, so the
        // stored bar is their sum. The larger of the two would drop the
        // other integral.
        bar,
        bar0,
        bar2,
        // The two imaginary residuals belong to different contour
        // integrals. Keep their sum separate from the real convergence
        // bound; it is added to the returned contour bar.
        imag,
    })
}

/// `root` is the unbranched square root, `measure` is the complex line element
/// already multiplied by the panel weight, `second` is the `W2` density
/// times that measure, evaluated on `root`, and `condition` is the
/// subtraction amplification `(abs(V) + E) / abs(V - E)`.
fn trap_contour<F>(panels: usize, mut integrand: F) -> Result<ContourSample, SiError>
where
    F: FnMut(f64, f64) -> Result<(Complex<f64>, Complex<f64>, Complex<f64>, f64), SiError>,
{
    let (theta, _, weights) = cc_grid(panels, PI)?;
    if theta.len() != weights.len() {
        return Err(SiError::runtime("the trapezoidal grid is not paired"));
    }
    let mut w0 = Complex::new(0.0, 0.0);
    let mut w2 = Complex::new(0.0, 0.0);
    let mut w0_corr = Complex::new(0.0, 0.0);
    let mut w2_corr = Complex::new(0.0, 0.0);
    let mut abs_w0 = 0.0;
    let mut abs_w2 = 0.0;
    let mut previous: Option<Complex<f64>> = None;
    let mut first: Option<Complex<f64>> = None;
    for pass in [0.0, PI] {
        for (angle, weight) in theta.iter().zip(&weights) {
            let theta = angle + pass;
            let (root, measure, second, condition) = integrand(theta, *weight)?;
            if !(condition.is_finite() && ge(condition, 1.0)) {
                return Err(SiError::runtime(
                    "the contour subtraction condition is not finite",
                ));
            }
            let momentum = if let Some(prev) = previous {
                closer(prev, root)
            } else {
                root
            };
            if !gt(momentum.norm(), 0.0) {
                return Err(SiError::runtime("the contour momentum vanished"));
            }
            if first.is_none() {
                first = Some(momentum);
            }
            let flipped = gt((momentum - root).norm(), (momentum + root).norm());
            let dw0 = momentum * measure;
            let dw2 = if flipped { -second } else { second };
            previous = Some(momentum);
            abs_w0 += condition * dw0.norm();
            abs_w2 += condition * dw2.norm();
            let (mut re, mut cre) = (w0.re, w0_corr.re);
            let (mut im, mut cim) = (w0.im, w0_corr.im);
            kahan(&mut re, &mut cre, dw0.re);
            kahan(&mut im, &mut cim, dw0.im);
            w0 = Complex::new(re, im);
            w0_corr = Complex::new(cre, cim);
            let (mut re2, mut cre2) = (w2.re, w2_corr.re);
            let (mut im2, mut cim2) = (w2.im, w2_corr.im);
            kahan(&mut re2, &mut cre2, dw2.re);
            kahan(&mut im2, &mut cim2, dw2.im);
            w2 = Complex::new(re2, im2);
            w2_corr = Complex::new(cre2, cim2);
        }
    }
    let (Some(start), Some(end)) = (first, previous) else {
        return Err(SiError::runtime("the contour had no samples"));
    };
    let agree = (end - start).norm();
    let flip = (end + start).norm();
    if !agree.is_finite() || !flip.is_finite() {
        return Err(SiError::runtime(
            "the square-root branch comparison was not finite",
        ));
    }
    if !lt(agree, flip) {
        return Err(SiError::runtime(
            "the square-root branch did not close on the contour",
        ));
    }
    if !w0.re.is_finite()
        || !w0.im.is_finite()
        || !w2.re.is_finite()
        || !w2.im.is_finite()
        || !abs_w0.is_finite()
        || !abs_w2.is_finite()
    {
        return Err(SiError::runtime(
            "a contour value or absolute sum is not finite",
        ));
    }
    Ok(ContourSample {
        w0,
        w2,
        abs_w0,
        abs_w2,
        // Two half-turns of `panels + 1` nodes, including the identified ends.
        panels: theta
            .len()
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("contour panel count overflowed"))?,
    })
}

struct EckartJet {
    value: Complex<f64>,
    slope: Complex<f64>,
}

fn eckart_analytic(barrier: &Eckart, q: Complex<f64>) -> Result<EckartJet, SiError> {
    let z = q / barrier.width;
    let (sinh, cosh) = pinned_complex_sinh_cosh(z);
    if !gt(cosh.norm(), 0.0) {
        return Err(SiError::runtime("the Eckart potential is at a pole"));
    }
    let sech2 = (cosh * cosh).inv();
    let value = sech2 * barrier.barrier;
    let tanh = sinh / cosh;
    let slope = sech2 * tanh * (-2.0 * barrier.barrier / barrier.width);
    if !value.re.is_finite()
        || !slope.re.is_finite()
        || !value.im.is_finite()
        || !slope.im.is_finite()
    {
        return Err(SiError::continuation(
            "the Eckart continuation is not finite",
        ));
    }
    Ok(EckartJet { value, slope })
}

fn elliptic_mu(focus: Complex<f64>, limit: Complex<f64>) -> Option<f64> {
    if !gt(focus.norm(), 0.0) || !limit.re.is_finite() || !limit.im.is_finite() {
        return None;
    }
    let mu = pinned_complex_acosh(limit / focus).re.abs();
    if mu.is_finite() && gt(mu, 0.0) {
        Some(mu)
    } else {
        None
    }
}

/// Confocal ellipse at half the elliptic distance to the nearest limit.
///
/// The semi-axes are `c cosh(μ/2)` and `c sinh(μ/2)`, where `c` is the
/// turning-point focus and `μ` is the elliptic coordinate of the nearest
/// pole or off-axis turning point. That point stays strictly outside, and
/// the construction does not divide by curvature.
fn clearance_ellipse(focus: Complex<f64>, limits: &[Complex<f64>]) -> Result<Ellipse, SiError> {
    let mut nearest_mu = f64::INFINITY;
    let mut nearest = None;
    for limit in limits {
        if let Some(mu) = elliptic_mu(focus, *limit) {
            if lt(mu, nearest_mu) {
                nearest_mu = mu;
                nearest = Some(*limit);
            }
        }
    }
    let limit = nearest.ok_or_else(|| {
        SiError::runtime("the contour has no pole or complex turning point to clear")
    })?;
    let mu = 0.5 * nearest_mu;
    let semi = focus.norm();
    let long = semi * rgsafemath_core::cosh_certified(mu);
    let short = semi * rgsafemath_core::sinh_certified(mu);
    if !long.is_finite() || !short.is_finite() || !gt(long, semi) || !gt(short, 0.0) {
        return Err(SiError::runtime("the contour semi-axes are not finite"));
    }
    let (a, b) = if gt(focus.re.abs(), focus.im.abs()) {
        (long, short)
    } else {
        (short, long)
    };
    let radius = limit.re * limit.re / (a * a) + limit.im * limit.im / (b * b);
    if !gt(radius, 1.0) {
        return Err(SiError::runtime(
            "the contour ellipse reaches a pole or a complex turning point",
        ));
    }
    Ok(Ellipse {
        center_re: 0.0,
        a,
        b,
    })
}

fn eckart_limits(width: f64, turning: f64, below: bool) -> Vec<Complex<f64>> {
    let pole = 0.5 * PI * width;
    let period = PI * width;
    let mut limits = vec![Complex::new(0.0, pole), Complex::new(0.0, -pole)];
    if below {
        limits.push(Complex::new(turning, period));
        limits.push(Complex::new(-turning, period));
        limits.push(Complex::new(turning, -period));
        limits.push(Complex::new(-turning, -period));
    } else {
        limits.push(Complex::new(0.0, period - turning));
        limits.push(Complex::new(0.0, -(period - turning)));
    }
    limits
}

fn eckart_ellipse(barrier: &Eckart, energy: f64) -> Result<(Ellipse, bool, f64), SiError> {
    if !gt(energy, 0.0) {
        return Err(SiError::value("positive scattering energy"));
    }
    let below = !gt(energy, barrier.barrier);
    let turning = if below {
        let ratio = (barrier.barrier / energy).sqrt();
        barrier.width * rgsafemath_core::acosh_certified(ratio)
    } else {
        let ratio = (barrier.barrier / energy).sqrt();
        barrier.width * rgsafemath_core::acos_certified(ratio)
    };
    if !(turning.is_finite() && ge(turning, 0.0)) {
        return Err(SiError::runtime("the Eckart turning point is not finite"));
    }
    let pole = 0.5 * PI * barrier.width;
    let (a, b) = if below {
        // The real turning points are at `±turning`; the closest poles are
        // at `±i pole`. Midpoint clearance in the imaginary direction keeps
        // the contour finite as the turning points coalesce at the top.
        (turning + 0.5 * pole, 0.5 * pole)
    } else {
        // Above the top the first imaginary turning point lies below the
        // pole. The long semi-axis bisects that gap; the short semi-axis is
        // half the remaining pole clearance. This is circular at the
        // coalescence and narrows smoothly as the turning point approaches
        // the pole at high energy.
        (0.5 * (pole - turning), 0.5 * (pole + turning))
    };
    let ellipse = Ellipse {
        center_re: 0.0,
        a,
        b,
    };
    for limit in eckart_limits(barrier.width, turning, below) {
        let radius = limit.re * limit.re / (a * a) + limit.im * limit.im / (b * b);
        if !gt(radius, 1.0) {
            return Err(SiError::runtime(
                "the Eckart contour reaches a pole or an outer turning point",
            ));
        }
    }
    Ok((ellipse, below, turning))
}

fn eckart_action_reference(barrier: &Eckart, energy: f64) -> Result<(f64, f64, f64, f64), SiError> {
    let alpha = require_finite(barrier.opacity(), "the Eckart opacity")?;
    if !gt(alpha, 0.0) {
        return Err(SiError::runtime("the Eckart opacity is not positive"));
    }
    let fraction = require_finite(energy / barrier.barrier, "the Eckart energy fraction")?;
    if !gt(fraction, 0.0) {
        return Err(SiError::runtime(
            "the Eckart energy fraction is not positive",
        ));
    }
    let root = require_finite(fraction.sqrt(), "the Eckart energy root")?;
    let w0 = require_finite(2.0 * alpha * (1.0 - root), "the exact Eckart W0")?;
    let w2 = require_finite(-(PI * PI) / (4.0 * alpha), "the exact Eckart W2")?;
    // `opacity` contributes eight operations. W0 adds division, square root,
    // subtraction, and two products. Its subtraction is conditioned on the
    // absolute operand sum `1 + sqrt(E/V0)`, not on the possibly tiny result.
    // W2 adds the square, product, and division. These closed forms certify
    // the contour value; they never replace it.
    let w0_scale = require_finite(
        2.0 * alpha.abs() * (1.0 + root),
        "the Eckart W0 reference scale",
    )?;
    let w0_bar = roundoff_of(13, w0_scale)?;
    let w2_bar = roundoff_of(11, w2.abs())?;
    Ok((w0, w2, w0_bar, w2_bar))
}

fn eckart_strip_limits(width: f64, turning: f64, below: bool) -> Vec<Complex<f64>> {
    let mut limits = eckart_limits(width, turning, below);
    if below {
        limits.push(Complex::new(turning, 0.0));
        limits.push(Complex::new(-turning, 0.0));
    } else {
        limits.push(Complex::new(0.0, turning));
        limits.push(Complex::new(0.0, -turning));
    }
    limits
}

fn eckart_local_strip_magnitudes(
    barrier: &Eckart,
    energy: f64,
    ellipse: &Ellipse,
    half_width: f64,
    turning: f64,
    below: bool,
) -> Result<(f64, f64), SiError> {
    let (radius, _, derivative) = strip_radius(ellipse, half_width)?;
    let turn = if below {
        Complex::new(turning / barrier.width, 0.0)
    } else {
        Complex::new(0.0, turning / barrier.width)
    };
    let scale = 2.0 * barrier.mass;
    let mesh = 4096usize;
    let step = 2.0 * PI / mesh as f64;
    let angle_radius = PI / mesh as f64;
    let q_radius = upper_formed(derivative * angle_radius, 4, "the Eckart strip cell radius")?;
    let z_radius = upper_formed(
        q_radius / barrier.width,
        2,
        "the Eckart strip scaled cell radius",
    )?;
    let mut w0_magnitude = 0.0;
    let mut w2_magnitude = 0.0;
    for sign in [-1.0, 1.0] {
        for index in 0..mesh {
            let theta = Complex::new(index as f64 * step, sign * half_width);
            let (q, dq) = ellipse_sample(ellipse, theta);
            let z = q / barrier.width;
            let (_, cosh) = pinned_complex_sinh_cosh(z);
            let cosh_scale = interval_upper(
                (exact_interval(z.re.abs()) + exact_interval(z_radius)).cosh(),
                "the local Eckart cosh scale",
            )?;
            let cosh_margin = summed_bar(
                &[
                    upper_formed(cosh_scale * z_radius, 4, "the local Eckart cosh remainder")?,
                    roundoff_of(128, cosh_scale)?,
                ],
                "the local Eckart cosh margin",
            )?;
            if !gt(cosh.norm(), cosh_margin) {
                return Err(SiError::continuation(
                    "the fixed boundary mesh did not clear an Eckart pole",
                ));
            }
            let cosh_lower = lower_formed(
                cosh.norm() - cosh_margin,
                2,
                "the local Eckart cosh lower bound",
            )?;
            let (left, _) = pinned_complex_sinh_cosh(z - turn);
            let (right, _) = pinned_complex_sinh_cosh(z + turn);
            let left_scale = interval_upper(
                (exact_interval((z - turn).re.abs()) + exact_interval(z_radius)).cosh(),
                "the local Eckart left-factor scale",
            )?;
            let right_scale = interval_upper(
                (exact_interval((z + turn).re.abs()) + exact_interval(z_radius)).cosh(),
                "the local Eckart right-factor scale",
            )?;
            let left_margin = summed_bar(
                &[
                    upper_formed(
                        left_scale * z_radius,
                        4,
                        "the local Eckart left-factor remainder",
                    )?,
                    roundoff_of(128, left_scale)?,
                ],
                "the local Eckart left-factor margin",
            )?;
            let right_margin = summed_bar(
                &[
                    upper_formed(
                        right_scale * z_radius,
                        4,
                        "the local Eckart right-factor remainder",
                    )?,
                    roundoff_of(128, right_scale)?,
                ],
                "the local Eckart right-factor margin",
            )?;
            if !gt(left.norm(), left_margin) || !gt(right.norm(), right_margin) {
                return Err(SiError::continuation(
                    "the fixed boundary mesh did not clear an Eckart turning point",
                ));
            }
            let left_lower = lower_formed(
                left.norm() - left_margin,
                2,
                "the local Eckart left-factor lower bound",
            )?;
            let right_lower = lower_formed(
                right.norm() - right_margin,
                2,
                "the local Eckart right-factor lower bound",
            )?;
            let local_cosh_upper = upper_formed(cosh_scale, 2, "the local Eckart cosh bound")?;
            let gap_lower = lower_formed(
                energy * left_lower * right_lower / (local_cosh_upper * local_cosh_upper),
                6,
                "the local Eckart potential-gap lower bound",
            )?;
            let level_lower =
                lower_formed(scale * gap_lower, 3, "the local Eckart level lower bound")?;
            let value_upper = upper_formed(
                barrier.barrier / (cosh_lower * cosh_lower),
                6,
                "the local Eckart potential bound",
            )?;
            let tanh_upper = upper_formed(
                local_cosh_upper / cosh_lower,
                3,
                "the local Eckart tanh bound",
            )?;
            let slope_upper = upper_formed(
                2.0 * value_upper * tanh_upper / barrier.width,
                7,
                "the local Eckart slope bound",
            )?;
            let level_upper = upper_formed(
                scale * (value_upper + energy.abs()),
                4,
                "the local Eckart level upper bound",
            )?;
            let dq_upper = upper_formed(
                dq.norm() + radius * angle_radius,
                4,
                "the local Eckart contour derivative",
            )?;
            let d1_upper =
                upper_formed(scale * slope_upper, 3, "the local Eckart derivative bound")?;
            let local_w0 = upper_formed(
                dq_upper * level_upper.sqrt(),
                4,
                "the local Eckart W0 integrand bound",
            )?;
            let local_w2 = upper_formed(
                dq_upper * d1_upper * d1_upper / (32.0 * level_lower.powi(2) * level_lower.sqrt()),
                12,
                "the local Eckart W2 integrand bound",
            )?;
            // These are suprema over a partition, not independent error
            // components. Selecting the largest cell bound is the defining
            // operation for the global boundary supremum.
            if gt(local_w0, w0_magnitude) {
                w0_magnitude = local_w0;
            }
            if gt(local_w2, w2_magnitude) {
                w2_magnitude = local_w2;
            }
        }
    }
    Ok((w0_magnitude, w2_magnitude))
}

fn eckart_contour_truncation(
    barrier: &Eckart,
    energy: f64,
    ellipse: &Ellipse,
    turning: f64,
    below: bool,
    panels: usize,
) -> Result<(f64, f64), SiError> {
    let limits = eckart_strip_limits(barrier.width, turning, below);
    let half_width = ellipse_strip_half_width(ellipse, &limits)?;
    let (w0_magnitude, w2_magnitude) =
        eckart_local_strip_magnitudes(barrier, energy, ellipse, half_width, turning, below)?;
    Ok((
        periodic_trapezoid_bound(
            panels,
            half_width,
            w0_magnitude,
            "the Eckart W0 trapezoidal remainder",
        )?,
        periodic_trapezoid_bound(
            panels,
            half_width,
            w2_magnitude,
            "the Eckart W2 trapezoidal remainder",
        )?,
    ))
}

fn eckart_contour(barrier: &Eckart, energy: f64) -> Result<Contour, SiError> {
    let (ellipse, below, turning) = eckart_ellipse(barrier, energy)?;
    let mass = barrier.mass;
    let panels = 128;
    let (truncation0, truncation2) =
        eckart_contour_truncation(barrier, energy, &ellipse, turning, below, panels)?;
    let mut sample = trap_contour(panels, |theta, weight| {
        let (q, dq) = ellipse_sample(&ellipse, Complex::new(theta, 0.0));
        let jet = eckart_analytic(barrier, q)?;
        let condition = subtraction_condition(jet.value, energy)?;
        let under = (jet.value - energy) * (2.0 * mass);
        let root = pinned_complex_sqrt(under);
        let measure = dq * weight;
        let second = (jet.slope * (2.0 * mass)).powi(2) / root.powi(5) * measure / 32.0;
        Ok((root, measure, second, condition))
    })?;
    orient_action(&mut sample, below)?;
    let current = contour_from_sample(&sample, PHASE_FORMATION)?;
    let bar0 = summed_bar(&[truncation0, current.bar0], "the certified Eckart W0 bar")?;
    let bar2 = summed_bar(&[truncation2, current.bar2], "the certified Eckart W2 bar")?;
    let bar = summed_bar(
        &[bar0, bar2, current.imag],
        "the certified Eckart contour bar",
    )?;
    Ok(Contour {
        w0: current.w0,
        w2: current.w2,
        bar,
        bar0,
        bar2,
        imag: current.imag,
    })
}

/// Contour `W0` and `W2` for the symmetric Eckart barrier.
///
/// One analytic-contour method covers energies below, at, and above the
/// barrier top. The ellipse is strictly inside the nearest pole and outer
/// turning point, as checked by [`eckart_ellipse`]. There is no data-dependent
/// switch to a real-axis method and no closed-form replacement.
pub fn eckart_actions(barrier: &Eckart, energy: f64) -> Result<ActionPair, SiError> {
    let contour = eckart_contour(barrier, energy)?;
    Ok(ActionPair {
        w0: contour.w0,
        w2: contour.w2,
        bar: contour.bar,
    })
}

fn connection(w_floor: f64, w0: f64, w2: f64) -> Result<(f64, f64, f64, f64), SiError> {
    let phi = 0.5 * (w_floor + w2);
    let gamma = 0.5 * (w_floor - w0);
    if !gt(phi, 0.0) {
        return Err(SiError::runtime(
            "the uniform connection phase is not positive",
        ));
    }
    if !gt(gamma, 0.0) {
        return Err(SiError::runtime(
            "the uniform connection wave is not positive",
        ));
    }
    let log_sinh = log_sinh_positive(gamma);
    let log_cosh_phi = log_cosh(phi);
    let log_num = 2.0 * log_sinh;
    let log_den = log_add_exp_certified(log_num, 2.0 * log_cosh_phi);
    let probability = rgsafemath_core::exp_certified(log_num - log_den);
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(SiError::runtime(
            "uniform transmission left the probability interval",
        ));
    }
    let ln_n = log_num - log_den;
    let ln_complement = 2.0 * log_cosh_phi - log_den;
    let delta = w0 + ln_n - ln_complement;
    require_finite(delta, "the uniform shift δ")?;
    Ok((probability, delta, gamma, phi))
}

fn kemble_probability(w0: f64) -> Result<f64, SiError> {
    if !w0.is_finite() {
        return Err(SiError::runtime("Kemble action is not finite"));
    }
    let probability = if !lt(w0, 0.0) {
        let decay = rgsafemath_core::exp_certified(-w0);
        decay / (1.0 + decay)
    } else {
        1.0 / (1.0 + rgsafemath_core::exp_certified(w0))
    };
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(SiError::runtime(
            "Kemble transmission left the probability interval",
        ));
    }
    Ok(probability)
}

fn ln_kemble(w0: f64) -> Result<f64, SiError> {
    if !w0.is_finite() {
        return Err(SiError::runtime("Kemble action is not finite"));
    }
    let value = if !lt(w0, 0.0) {
        -w0 - rgsafemath_core::ln1p_certified(rgsafemath_core::exp_certified(-w0))
    } else {
        -rgsafemath_core::ln1p_certified(rgsafemath_core::exp_certified(w0))
    };
    require_finite(value, "Kemble log transmission")
}

fn ln_quadratic(w_floor: f64, w0: f64, w2: f64) -> Result<f64, SiError> {
    // On the symmetric Eckart barrier `W4 = W2³/π²`, so this is
    // `φ = α(1 - u/2 - u²/8)`, the truncation after the quadratic term.
    let w4 = w2.powi(3) / (PI * PI);
    let phi = 0.5 * (w_floor + w2 + w4);
    let gamma = 0.5 * (w_floor - w0);
    if !gt(phi, 0.0) {
        return Err(SiError::runtime(
            "the quadratic connection phase is not positive",
        ));
    }
    if !gt(gamma, 0.0) {
        return Err(SiError::runtime(
            "the quadratic connection wave is not positive",
        ));
    }
    let log_num = 2.0 * log_sinh_positive(gamma);
    let log_den = log_add_exp_certified(log_num, 2.0 * log_cosh(phi));
    require_finite(log_num - log_den, "quadratic log transmission")
}

fn ln_uniform(w_floor: f64, w0: f64, w2: f64) -> Result<f64, SiError> {
    let phi = 0.5 * (w_floor + w2);
    let gamma = 0.5 * (w_floor - w0);
    if !gt(phi, 0.0) {
        return Err(SiError::runtime(
            "the uniform connection phase is not positive",
        ));
    }
    if !gt(gamma, 0.0) {
        return Err(SiError::runtime(
            "the uniform connection wave is not positive",
        ));
    }
    let log_num = 2.0 * log_sinh_positive(gamma);
    let log_den = log_add_exp_certified(log_num, 2.0 * log_cosh(phi));
    require_finite(log_num - log_den, "uniform log transmission")
}

/// Uniform and Kemble transmission for the symmetric Eckart barrier.
///
/// The comparison with the exact Eckart probability is the symmetric
/// barrier only. It is not a statement about a general potential.
pub fn eckart_transmission(barrier: &Eckart, energy: f64) -> Result<Transmission, SiError> {
    let pair = eckart_actions(barrier, energy)?;
    let floor = 2.0 * barrier.opacity();
    let (probability, delta, gamma, phi) = connection(floor, pair.w0, pair.w2)?;
    let bound = eckart_probability_bound(barrier.opacity(), pair.bar, gamma, pair.bar)?;
    Ok(Transmission {
        probability,
        kemble: kemble_probability(pair.w0)?,
        delta,
        w0: pair.w0,
        w2: pair.w2,
        gamma,
        phi,
        bound,
    })
}

fn log_weighted_with_roundoff(terms: &[(f64, f64)]) -> Result<(f64, f64), SiError> {
    let mut peak = f64::NEG_INFINITY;
    for (value, weight) in terms {
        if !(value.is_finite() && weight.is_finite() && gt(*weight, 0.0)) {
            return Err(SiError::runtime("a Boltzmann sample is not finite"));
        }
        peak = peak.max(*value);
    }
    if !peak.is_finite() {
        return Err(SiError::runtime(
            "the Boltzmann integrand has no finite peak",
        ));
    }
    let mut sum = 0.0;
    let mut corr = 0.0;
    for (value, weight) in terms {
        kahan(
            &mut sum,
            &mut corr,
            weight * rgsafemath_core::exp_certified(value - peak),
        );
    }
    if !gt(sum, 0.0) {
        return Err(SiError::runtime("the Boltzmann sum vanished"));
    }
    let value = require_finite(
        peak + rgsafemath_core::ln_certified(sum),
        "the Boltzmann log-sum",
    )?;
    // Each term forms one difference, exponential, and product; Kahan
    // accumulation uses four operations. The final logarithm and addition
    // add two. The logarithm has additive error even at zero, hence the
    // derived `1 + |L|` absolute scale rather than a unit floor.
    let operations = terms
        .len()
        .checked_mul(7)
        .and_then(|count| count.checked_add(2))
        .ok_or_else(|| SiError::runtime("the Boltzmann operation count overflowed"))?;
    let bar = roundoff_of(operations, 1.0 + value.abs())?;
    Ok((value, bar))
}

#[cfg(test)]
fn log_weighted(terms: &[(f64, f64)]) -> Result<f64, SiError> {
    Ok(log_weighted_with_roundoff(terms)?.0)
}

/// `|Δ ln Σ μ_i exp(L_i)|` when each `L_i` moves by at most `bounds[i]`.
///
/// The normalized weights are `p_i = μ_i exp(L_i) / Z` with `Σ p_i = 1`.
/// A perturbation `|δ_i| ≤ b_i` changes the log-sum by `ln(Σ p_i e^{δ_i})`.
/// The exponential is increasing, so the upper value is `δ_i = b_i` and the
/// lower value is `δ_i = -b_i`. Cauchy's form
/// `(Σ p_i e^{b_i})(Σ p_i e^{-b_i}) ≥ (Σ p_i)² = 1` gives
/// `ln(Σ p_i e^{b_i}) ≥ -ln(Σ p_i e^{-b_i})`, and the positive shift covers
/// both directions:
///
/// `|Δ ln Z| ≤ ln(Σ p_i e^{b_i}) = log_weighted(L_i + b_i) - log_weighted(L_i)`.
///
/// `Σ p_i b_i` is the first-order Jensen estimate and is not an upper bound.
/// `max b_i` equals `sup(b) · Σ p_i` because the weights already sum to one.
/// That product is a valid bound and it is larger; it keeps only the worst
/// node. The shift is the quadrature-weighted combination of every node.
fn log_shift_bound(terms: &[(f64, f64)], bounds: &[f64]) -> Result<f64, SiError> {
    if terms.len() != bounds.len() || terms.is_empty() {
        return Err(SiError::runtime("a thermal bound is missing a node"));
    }
    let mut shifted = Vec::with_capacity(terms.len());
    let mut formation_bar = 0.0;
    for ((value, weight), bound) in terms.iter().zip(bounds) {
        if !(bound.is_finite() && ge(*bound, 0.0)) {
            return Err(SiError::runtime("a node log bound is not a magnitude"));
        }
        let shifted_value = require_finite(*value + *bound, "a shifted thermal node")?;
        let addition_bar = roundoff_of(1, value.abs() + *bound)?;
        formation_bar = require_finite(
            formation_bar + addition_bar,
            "the shifted-node formation bar",
        )?;
        shifted.push((shifted_value, *weight));
    }
    let (upper, upper_bar) = log_weighted_with_roundoff(&shifted)?;
    let (base, base_bar) = log_weighted_with_roundoff(terms)?;
    let gap = upper - base;
    let subtraction_bar = roundoff_of(1, upper.abs() + base.abs())?;
    enclose_log_shift(gap, upper_bar, base_bar, formation_bar, subtraction_bar)
}

fn enclose_log_shift(
    gap: f64,
    upper_bar: f64,
    base_bar: f64,
    formation_bar: f64,
    subtraction_bar: f64,
) -> Result<f64, SiError> {
    // The exact shift is nonnegative, but the rounded subtraction can have
    // either sign. `|gap|` plus the two independent log-sum bars, every
    // shifted-node formation error, and subtraction error encloses it in
    // either case.
    summed_bar(
        &[
            gap.abs(),
            upper_bar,
            base_bar,
            formation_bar,
            subtraction_bar,
        ],
        "the thermal log shift",
    )
}

/// `Σ p_i b_i` with `p_i ∝ μ_i exp(L_i)`.
///
/// Each `b_i` bounds the action at one quadrature node. The thermal mean of
/// those actions has error at most the same weighted sum: the nodes are
/// independent contributions to one quadrature, so the errors add with its
/// weights. The maximum would bound the single worst node, which is not the
/// combination the integral uses. This mean is not added again into the log
/// shift; each node's log bound already contains that node's action bar.
fn weighted_action_bar(terms: &[(f64, f64)], bars: &[f64]) -> Result<f64, SiError> {
    if terms.len() != bars.len() || terms.is_empty() {
        return Err(SiError::runtime("a thermal action bar is missing a node"));
    }
    let mut peak = f64::NEG_INFINITY;
    for (value, weight) in terms {
        if !(value.is_finite() && weight.is_finite() && gt(*weight, 0.0)) {
            return Err(SiError::runtime("a Boltzmann sample is not finite"));
        }
        peak = peak.max(*value);
    }
    let mut mass = 0.0;
    let mut mass_corr = 0.0;
    let mut acc = 0.0;
    let mut acc_corr = 0.0;
    for ((value, weight), bar) in terms.iter().zip(bars) {
        if !(bar.is_finite() && ge(*bar, 0.0)) {
            return Err(SiError::runtime("a node action bar is not a magnitude"));
        }
        let weight = weight * rgsafemath_core::exp_certified(*value - peak);
        kahan(&mut mass, &mut mass_corr, weight);
        kahan(&mut acc, &mut acc_corr, weight * bar);
    }
    if !gt(mass, 0.0) {
        return Err(SiError::runtime("the Boltzmann weight vanished"));
    }
    let mean = acc / mass;
    require_finite(mean, "the thermal action bar")?;
    Ok(mean.next_up())
}

struct RateSample {
    uniform: f64,
    quadratic: f64,
    kemble: f64,
}

struct SampledRate {
    rate: RateSample,
    log_bound: f64,
    quadratic_bound: f64,
    bar: f64,
}

struct IntegratedRate {
    uniform: f64,
    quadratic: f64,
    kemble: f64,
    truncation: f64,
    quadratic_truncation: f64,
    action_bar: f64,
    uniform_roundoff: f64,
    quadratic_roundoff: f64,
    kemble_roundoff: f64,
}

fn eckart_rate_sample(barrier: &Eckart, beta: f64, scaled: f64) -> Result<SampledRate, SiError> {
    let energy = scaled / beta;
    if !gt(energy, 0.0) {
        return Err(SiError::runtime("the thermal node sits at zero energy"));
    }
    let floor = 2.0 * barrier.opacity();
    let pair = eckart_actions(barrier, energy)?;
    let (w0, w2, bar) = (pair.w0, pair.w2, pair.bar);
    let gamma = 0.5 * (floor - w0);
    let log_bound = eckart_log_bound(barrier.opacity(), bar, gamma, bar)?;
    let quadratic_bound = eckart_quadratic_log_bound(barrier.opacity(), bar, gamma, bar)?;
    Ok(SampledRate {
        rate: RateSample {
            uniform: ln_uniform(floor, w0, w2)? - scaled,
            quadratic: ln_quadratic(floor, w0, w2)? - scaled,
            kemble: ln_kemble(w0)? - scaled,
        },
        log_bound,
        quadratic_bound,
        bar,
    })
}

fn eckart_log_integral(
    barrier: &Eckart,
    beta: f64,
    upper: f64,
    panels: usize,
) -> Result<IntegratedRate, SiError> {
    let (theta, _, weights) = cc_grid(panels, PI)?;
    let mut uniform_terms = Vec::new();
    let mut quadratic_terms = Vec::new();
    let mut kemble_terms = Vec::new();
    let mut log_bounds = Vec::new();
    let mut quadratic_bounds = Vec::new();
    let mut action_bars = Vec::new();
    for (angle, weight) in theta.iter().zip(&weights) {
        let node = 0.5 * upper * (1.0 - rgsafemath_core::cos_certified(*angle));
        let measure = 0.5 * upper * rgsafemath_core::sin_certified(*angle) * weight;
        if !gt(node, 0.0) || !gt(measure, 0.0) {
            continue;
        }
        let sample = eckart_rate_sample(barrier, beta, node)?;
        uniform_terms.push((sample.rate.uniform, measure));
        quadratic_terms.push((sample.rate.quadratic, measure));
        kemble_terms.push((sample.rate.kemble, measure));
        log_bounds.push(sample.log_bound);
        quadratic_bounds.push(sample.quadratic_bound);
        action_bars.push(sample.bar);
    }
    let (uniform, uniform_roundoff) = log_weighted_with_roundoff(&uniform_terms)?;
    let (quadratic, quadratic_roundoff) = log_weighted_with_roundoff(&quadratic_terms)?;
    let (kemble, kemble_roundoff) = log_weighted_with_roundoff(&kemble_terms)?;
    Ok(IntegratedRate {
        uniform,
        quadratic,
        kemble,
        truncation: log_shift_bound(&uniform_terms, &log_bounds)?,
        quadratic_truncation: log_shift_bound(&quadratic_terms, &quadratic_bounds)?,
        action_bar: weighted_action_bar(&uniform_terms, &action_bars)?,
        uniform_roundoff,
        quadratic_roundoff,
        kemble_roundoff,
    })
}

fn thermal_log_roundoff(panels: usize, logarithm: f64) -> Result<f64, SiError> {
    let terms = panels
        .checked_add(1)
        .ok_or_else(|| SiError::runtime("the thermal roundoff count overflowed"))?;
    // `ln(sum)` has additive formation error as `L -> 0`; scaling only by
    // `|L|` would incorrectly erase it. The absolute model is therefore the
    // sum of that one logarithm scale and the magnitude-dependent scale.
    roundoff_of(terms, 1.0 + logarithm.abs())
}

#[cfg(test)]
fn thermal_roundoffs(
    panels: usize,
    uniform: f64,
    quadratic: f64,
    kemble: f64,
) -> Result<(f64, f64, f64), SiError> {
    Ok((
        thermal_log_roundoff(panels, uniform)?,
        thermal_log_roundoff(panels, quadratic)?,
        thermal_log_roundoff(panels, kemble)?,
    ))
}

#[derive(Clone, Copy)]
enum ThermalMap {
    Uniform,
    Quadratic,
    Kemble,
}

fn eckart_reference_probability(
    barrier: &Eckart,
    beta: f64,
    scaled: f64,
    map: ThermalMap,
) -> Result<f64, SiError> {
    if !gt(scaled, 0.0) {
        return Ok(0.0);
    }
    let energy = scaled / beta;
    let (w0, w2, _, _) = eckart_action_reference(barrier, energy)?;
    let floor = 2.0 * barrier.opacity();
    let logarithm = match map {
        ThermalMap::Uniform => ln_uniform(floor, w0, w2)?,
        ThermalMap::Quadratic => ln_quadratic(floor, w0, w2)?,
        ThermalMap::Kemble => ln_kemble(w0)?,
    };
    let probability = rgsafemath_core::exp_certified(logarithm);
    if !(probability.is_finite() && (0.0..=1.0).contains(&probability)) {
        return Err(SiError::runtime(
            "an Eckart reference probability left its unit interval",
        ));
    }
    Ok(probability)
}

/// A-priori log-integral enclosure from monotonicity, not refinement.
///
/// For every map above, `N(s)` is nondecreasing: `W0` decreases with energy,
/// `gamma = alpha*sqrt(E/V0)` increases, and each map has a constant positive
/// comparison phase. On a panel `[a,b]`,
///
/// `N(a)(exp(-a)-exp(-b)) <= integral N(s)exp(-s) ds
///                            <= N(b)(exp(-a)-exp(-b))`.
///
/// The upper tail is at most `exp(-U)`. The two endpoint sums therefore
/// enclose the complete integral before the runtime quadrature is inspected.
/// The reported bar adds its distance to both enclosure endpoints and its
/// own arithmetic uncertainty. Thus a value outside the interval remains
/// honestly bounded instead of being accepted by a mere interval overlap.
fn monotone_log_quadrature_bar(
    barrier: &Eckart,
    beta: f64,
    upper: f64,
    map: ThermalMap,
    got: f64,
    got_uncertainty: f64,
) -> Result<f64, SiError> {
    let panels = match map {
        ThermalMap::Uniform | ThermalMap::Quadratic => 1_048_576,
        ThermalMap::Kemble => 262_144,
    };
    require_finite(upper / panels as f64, "the enclosure panel width")?;
    let enclosure = gauss_jacobi_quad::monotone_exponential_enclosure(upper, panels, |right| {
        eckart_reference_probability(barrier, beta, right, map)
    })?;
    if !enclosure.monotone {
        return Err(SiError::runtime(
            "an Eckart reference probability is not monotone",
        ));
    }
    let lower = enclosure.lower;
    let upper_sum = require_finite(enclosure.upper, "the upper thermal enclosure")?;
    // Each endpoint and weighted term carries at most gamma_80 relative
    // error. Summing those weighted errors gives gamma_80 times the sum,
    // not `PANELS*gamma_80`; Kahan accumulation and endpoint subtraction add
    // sixteen operations. Independent formation and accumulation components
    // therefore add as gamma_96.
    let arithmetic = roundoff_of(96, upper_sum)?;
    if !gt(lower, arithmetic) {
        return Err(SiError::runtime(
            "the lower thermal enclosure does not clear arithmetic error",
        ));
    }
    let lower = require_finite(lower - arithmetic, "the lower thermal enclosure")?;
    let upper_sum = require_finite(upper_sum + arithmetic, "the upper thermal enclosure")?;
    let log_lower = require_finite(
        rgsafemath_core::ln_certified(lower),
        "the lower log enclosure",
    )?;
    let log_upper = require_finite(
        rgsafemath_core::ln_certified(upper_sum),
        "the upper log enclosure",
    )?;
    let lower_distance =
        require_finite((got - log_lower).abs(), "the lower log-enclosure distance")?;
    let upper_distance =
        require_finite((log_upper - got).abs(), "the upper log-enclosure distance")?;
    summed_bar(
        &[
            lower_distance,
            upper_distance,
            got_uncertainty,
            thermal_log_roundoff(2, log_lower)?,
            thermal_log_roundoff(2, log_upper)?,
        ],
        "the a-priori thermal quadrature bar",
    )
}

/// Thermal truncated-phase Eckart rate, same normalization as [`exact_eckart_rate`].
///
/// [`NetRate::truncation_bound`] is the Boltzmann shift of the per-node log
/// bounds, `ln(Σ p_i e^{b_i})`. [`NetRate::bar`] adds that truncation bound,
/// the independent monotone quadrature enclosure, and log-sum roundoff.
/// Each node uses its own action bar for both the `W0` and the `W2`
/// contributions. [`NetRate::w2_bar`] is the Boltzmann-weighted sum of those
/// action bars, not a second copy of the log shift.
pub fn eckart_net_rate(barrier: &Eckart, temperature: f64) -> Result<NetRate, SiError> {
    if !gt(temperature, 0.0) {
        return Err(SiError::value("Eckart rate temperature"));
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let half = eckart_actions(barrier, 0.5 * barrier.barrier)?;
    let upper = 32.0;
    let panels = 128;
    let integral = eckart_log_integral(barrier, beta, upper, panels)?;
    let uniform_uncertainty = summed_bar(
        &[integral.action_bar, integral.uniform_roundoff],
        "the uniform enclosure check",
    )?;
    let quadratic_uncertainty = summed_bar(
        &[integral.action_bar, integral.quadratic_roundoff],
        "the quadratic enclosure check",
    )?;
    let kemble_uncertainty = summed_bar(
        &[integral.action_bar, integral.kemble_roundoff],
        "the Kemble enclosure check",
    )?;
    let quadrature_u = monotone_log_quadrature_bar(
        barrier,
        beta,
        upper,
        ThermalMap::Uniform,
        integral.uniform,
        uniform_uncertainty,
    )?;
    let quadrature_q = monotone_log_quadrature_bar(
        barrier,
        beta,
        upper,
        ThermalMap::Quadratic,
        integral.quadratic,
        quadratic_uncertainty,
    )?;
    let quadrature_k = monotone_log_quadrature_bar(
        barrier,
        beta,
        upper,
        ThermalMap::Kemble,
        integral.kemble,
        kemble_uncertainty,
    )?;
    let bar = summed_bar(
        &[integral.truncation, quadrature_u, integral.uniform_roundoff],
        "the summed uniform Eckart rate bar",
    )?;
    let quadratic_bar = summed_bar(
        &[
            integral.quadratic_truncation,
            quadrature_q,
            integral.quadratic_roundoff,
        ],
        "the summed quadratic Eckart rate bar",
    )?;
    let kemble_bar = summed_bar(
        &[quadrature_k, integral.kemble_roundoff],
        "the summed Kemble quadrature bar",
    )?;
    let exact = exact_eckart_rate(barrier, temperature)?;
    Ok(NetRate {
        log_kappa: beta * barrier.barrier + integral.uniform,
        bar,
        quadratic_log_kappa: beta * barrier.barrier + integral.quadratic,
        quadratic_bar,
        kemble_log_kappa: beta * barrier.barrier + integral.kemble,
        kemble_bar,
        exact_log_kappa: exact.log_kappa,
        exact_bar: exact.bar,
        w2: half.w2,
        w2_bar: integral.action_bar,
        truncation_bound: integral.truncation,
        quadratic_truncation: integral.quadratic_truncation,
    })
}

/// Thermal integral of the exact comparison map.
///
/// On the symmetric Eckart barrier the comparison potential is the barrier
/// itself, so this integral reproduces [`exact_eckart_rate`] by algebra.
/// The gap is a quadrature identity. It is not an accuracy bar for the
/// linear or quadratic truncation.
pub fn eckart_comparison_rate(barrier: &Eckart, temperature: f64) -> Result<(f64, f64), SiError> {
    let exact = crate::quantum_rate::exact_eckart_rate(barrier, temperature)?;
    Ok((exact.log_kappa, exact.bar))
}

/// Thermal log-rates of the linear Eckart connection and of Kemble.
///
/// `est` and `kemble_est` are `|ln I_{2N} - ln I_N|` from the last midpoint
/// refinement the loop accepted. `log_g_est` is their sum. Each figure is a
/// Richardson-style successive difference. None of them is an enclosure of
/// the integral error.
#[derive(Clone, Debug)]
pub struct UniformEckartFactor {
    pub log_kappa: f64,
    pub est: f64,
    pub kemble_log_kappa: f64,
    pub kemble_est: f64,
    pub log_g: f64,
    pub log_g_est: f64,
    pub samples: u64,
}

fn closed_midpoint_panel_budget(
    opacity: f64,
    beta_barrier: f64,
    upper: f64,
    uniform: bool,
) -> Result<usize, SiError> {
    let target = crate::hill::LN_KAPPA_TARGET;
    if !gt(opacity, 0.0) || !gt(beta_barrier, 0.0) || !gt(upper, 0.0) {
        return Err(SiError::value("positive Eckart refinement budget inputs"));
    }
    let panels = if uniform {
        (upper / target.sqrt()).ceil()
    } else {
        let cusp = opacity / beta_barrier.sqrt();
        if !cusp.is_finite() || !gt(cusp, 0.0) {
            return Err(SiError::runtime(
                "the Kemble boundary-layer slope was not positive",
            ));
        }
        let exponent = 2.0 / 3.0;
        (upper * rgsafemath_core::pow_certified(cusp, exponent)
            / (2.0 * rgsafemath_core::pow_certified(target, exponent)))
        .ceil()
    };
    if !panels.is_finite() || gt(panels, usize::MAX as f64) {
        return Err(SiError::runtime(
            "the Eckart quadrature panel budget was not representable",
        ));
    }
    Ok(panels as usize)
}

fn closed_eckart_log_probability(
    opacity: f64,
    beta_barrier: f64,
    scaled: f64,
    uniform: bool,
) -> Result<f64, SiError> {
    if !gt(scaled, 0.0) || !gt(beta_barrier, 0.0) {
        return Err(SiError::value("positive Eckart scaled energy"));
    }
    let momentum = (scaled / beta_barrier).sqrt();
    let penetration = 2.0 * opacity * (1.0 - momentum);
    if uniform {
        let curvature_phase = -(PI * PI) / (4.0 * opacity);
        ln_uniform(2.0 * opacity, penetration, curvature_phase)
    } else {
        ln_kemble(penetration)
    }
}

fn refined_closed_log(
    opacity: f64,
    beta_barrier: f64,
    uniform: bool,
) -> Result<(f64, f64, u64), SiError> {
    let stage = if uniform {
        "eckart_uniform_midpoint"
    } else {
        "eckart_kemble_midpoint"
    };
    let mut upper = 1.0_f64;
    let mut panels = 2usize;
    let mut evaluations = 0u64;
    let mut coarse = closed_midpoint(opacity, beta_barrier, upper, panels, uniform)?;
    evaluations = evaluations
        .checked_add(panels as u64)
        .ok_or_else(|| SiError::runtime("Eckart energy-evaluation count overflowed"))?;
    let mut last_stop = f64::INFINITY;
    loop {
        let fine_panels = panels
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("Eckart quadrature panel count overflowed"))?;
        let panel_budget = closed_midpoint_panel_budget(opacity, beta_barrier, upper, uniform)?;
        if fine_panels > panel_budget {
            return Err(SiError::gamma2(crate::error::Gamma2Refusal::NonConverged {
                stage: stage.into(),
                error: last_stop,
                tolerance: crate::hill::LN_KAPPA_TARGET,
            }));
        }
        let fine = closed_midpoint(opacity, beta_barrier, upper, fine_panels, uniform)?;
        evaluations = evaluations
            .checked_add(fine_panels as u64)
            .ok_or_else(|| SiError::runtime("Eckart energy-evaluation count overflowed"))?;
        let discretization = require_finite(
            (fine - coarse).abs(),
            "the Eckart midpoint discretization change",
        )?;
        let tail = require_finite(
            rgsafemath_core::exp_certified(-upper),
            "the Eckart upper-tail bound",
        )?;
        let roundoff = roundoff_of(fine_panels, fine)?;
        let relative = require_finite(
            (discretization + tail + roundoff) / fine,
            "the Eckart relative quadrature change",
        )?;
        let log_kappa = require_finite(
            beta_barrier + rgsafemath_core::ln_certified(fine),
            "the Eckart thermal log-rate",
        )?;
        let formation = roundoff_of(8, 1.0 + log_kappa.abs())?;
        let stop = require_finite(
            (rgsafemath_core::ln1p_certified(relative) + formation).next_up(),
            "the Eckart refinement stop criterion",
        )?;
        let successive = require_finite(
            (rgsafemath_core::ln_certified(fine) - rgsafemath_core::ln_certified(coarse)).abs(),
            "the midpoint successive difference",
        )?;
        last_stop = stop;
        if lt(stop, crate::hill::LN_KAPPA_TARGET) || stop == crate::hill::LN_KAPPA_TARGET {
            return Ok((log_kappa, successive, evaluations));
        }
        if gt(formation, crate::hill::LN_KAPPA_TARGET) {
            return Err(SiError::gamma2(crate::error::Gamma2Refusal::NonConverged {
                stage: stage.into(),
                error: stop,
                tolerance: crate::hill::LN_KAPPA_TARGET,
            }));
        }
        if gt(tail, discretization) {
            upper *= 2.0;
            if !upper.is_finite() {
                return Err(SiError::runtime("Eckart quadrature upper limit overflowed"));
            }
            panels = fine_panels;
            coarse = closed_midpoint(opacity, beta_barrier, upper, panels, uniform)?;
            evaluations = evaluations
                .checked_add(panels as u64)
                .ok_or_else(|| SiError::runtime("Eckart energy-evaluation count overflowed"))?;
            continue;
        }
        panels = fine_panels;
        coarse = fine;
    }
}

fn closed_midpoint(
    opacity: f64,
    beta_barrier: f64,
    upper: f64,
    panels: usize,
    uniform: bool,
) -> Result<f64, SiError> {
    if panels == 0 || !gt(upper, 0.0) {
        return Err(SiError::value("Eckart midpoint grid"));
    }
    let width = upper / panels as f64;
    let mut sum = 0.0_f64;
    for index in 0..panels {
        let scaled = (index as f64 + 0.5) * width;
        let log_probability =
            closed_eckart_log_probability(opacity, beta_barrier, scaled, uniform)?;
        sum += rgsafemath_core::exp_certified(log_probability - scaled);
    }
    let integral = require_finite(sum * width, "the closed Eckart thermal integral")?;
    if !gt(integral, 0.0) {
        return Err(SiError::runtime(
            "the closed Eckart thermal integral was not positive",
        ));
    }
    Ok(integral)
}

/// `G(β)` from the linear connection `φ = α − π²/(8α)`.
///
/// The exact Eckart phase is `√(α² − π²/4)`. This factor keeps the linear
/// term only, multiplies neither rate by a fitted constant, and does not
/// switch formulas at crossover. `α` is the barrier opacity. The loop stops
/// at the same `LN_KAPPA_TARGET` comparison as before. The returned
/// differences are the last `|ln I_{2N} - ln I_N|` values, not an enclosure.
pub fn uniform_eckart_factor(
    barrier: &Eckart,
    temperature: f64,
) -> Result<UniformEckartFactor, SiError> {
    if !temperature.is_finite() || !gt(temperature, 0.0) {
        return Err(SiError::value("Eckart uniform temperature"));
    }
    if !barrier.barrier.is_finite() || !gt(barrier.barrier, 0.0) {
        return Err(SiError::value("Eckart barrier height"));
    }
    if !barrier.width.is_finite() || !gt(barrier.width, 0.0) {
        return Err(SiError::value("Eckart barrier width"));
    }
    if !barrier.mass.is_finite() || !gt(barrier.mass, 0.0) {
        return Err(SiError::value("Eckart barrier mass"));
    }
    let opacity = barrier.opacity();
    if !opacity.is_finite() || !gt(opacity, 0.5 * PI) {
        return Err(SiError::value("Eckart opacity must make the phase real"));
    }
    let beta_barrier = barrier.barrier / (KB_DEFAULT * temperature);
    if !beta_barrier.is_finite() || !gt(beta_barrier, 0.0) {
        return Err(SiError::runtime(
            "the Eckart thermal action was not positive",
        ));
    }
    let (log_kappa, est, uniform_samples) = refined_closed_log(opacity, beta_barrier, true)?;
    let (kemble_log_kappa, kemble_est, kemble_samples) =
        refined_closed_log(opacity, beta_barrier, false)?;
    let log_g = require_finite(log_kappa - kemble_log_kappa, "the Eckart log-factor G")?;
    let log_g_est = require_finite(est + kemble_est, "the Eckart log-factor difference")?;
    let samples = uniform_samples
        .checked_add(kemble_samples)
        .ok_or_else(|| SiError::runtime("Eckart energy-evaluation count overflowed"))?;
    Ok(UniformEckartFactor {
        log_kappa,
        est,
        kemble_log_kappa,
        kemble_est,
        log_g,
        log_g_est,
        samples,
    })
}

pub(crate) struct Geometry {
    energy: f64,
    spread: f64,
    ends: Vec<Vec<f64>>,
}

pub(crate) fn geometry<P: Pes>(
    pes: &mut P,
    rate: &ColdRate,
    beta: f64,
    masses: &[f64],
) -> Result<Geometry, SiError> {
    let d = masses.len();
    if rate.k_count == 0 || d == 0 || rate.coeff.len() != rate.k_count * d {
        return Err(SiError::value(
            "cold orbit coefficients do not match the masses",
        ));
    }
    if !gt(beta, 0.0) {
        return Err(SiError::value("cold orbit period"));
    }
    if rate.map != crate::cold::ColdMap::Chirp
        || rate.amplitude_mode != crate::cold::AmplitudeMode::None
    {
        return Err(SiError::RouteUnavailable {
            surface: std::borrow::Cow::Borrowed("cold continuum threshold"),
            detail: std::borrow::Cow::Borrowed(
                "the continuum threshold requires a Chirp/None cold representation",
            ),
        });
    }
    let m = dealias_m(rate.k_count);
    let map = crate::chirp::ChirpMap::new(rate.theta_star, rate.sigma)?;
    let grid = crate::chirp::ChirpGrid::new(map, beta, m)?;
    let path = crate::dct::cc_synthesize(&rate.coeff, rate.k_count, d, m)?;
    let xphi = crate::chirp::phi_derivative(&rate.coeff, rate.k_count, d, m)?;
    let nodes = grid.nodes();
    if nodes < 2 || path.len() != nodes * d || xphi.len() != nodes * d {
        return Err(SiError::runtime("orbit synthesis length"));
    }
    let got = pes.evaluate(&path, nodes, d, 0);
    if got.energy.len() != nodes {
        return Err(SiError::runtime("the orbit potential batch does not match"));
    }
    let mut sum = 0.0;
    let mut corr = 0.0;
    let mut conserved = Vec::with_capacity(nodes);
    for t in 0..nodes {
        let mut weight = 0.0;
        for a in 0..d {
            let slope = xphi[t * d + a];
            weight = require_finite(
                weight + masses[a] * slope * slope,
                "an orbit kinetic-weight sum",
            )?;
        }
        let kinetic = require_finite(
            0.5 * weight * grid.rate[t] * grid.rate[t],
            "an orbit kinetic energy",
        )?;
        let value = got.energy[t] - kinetic;
        require_finite(value, "a conserved orbit energy")?;
        conserved.push(value);
        kahan(&mut sum, &mut corr, value);
    }
    let energy = require_finite(sum / nodes as f64, "the mean conserved orbit energy")?;
    let mut spread = 0.0_f64;
    for value in &conserved {
        spread = spread.max((value - energy).abs());
    }
    require_finite(spread, "the conserved orbit-energy spread")?;
    let ends = vec![path[..d].to_vec(), path[(nodes - 1) * d..].to_vec()];
    Ok(Geometry {
        energy,
        spread,
        ends,
    })
}

struct ReactantSpectrum {
    zero_point: f64,
    bound: usize,
    unbound: usize,
}

fn rigid_rank(
    x: &[f64],
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
) -> Result<usize, SiError> {
    let n = x.len();
    let (basis, _, _) = crate::spectral::projection_basis(x, masses, motion)?;
    if basis.is_empty() {
        Ok(0)
    } else {
        Ok(basis.len() / n)
    }
}

/// Full reactant zero-point, `½ Σ √λ`, over every mode above the rigid kernel.
///
/// The kernel rank comes from the Eckart basis when `motion` is a free
/// molecule, from the translations when it is periodic, and is zero otherwise.
/// A mode is bound
/// when its mass-weighted curvature exceeds `n ε ‖H‖_F`. Any vibrational
/// eigenvalue at or below that floor is an unbound direction.
fn lowest_zero_point<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
) -> Result<ReactantSpectrum, SiError> {
    let n = x.len();
    if n == 0 || n != masses.len() {
        return Err(SiError::value("the reactant Hessian dimension"));
    }
    let mut hess = vec![0.0; n * n];
    for column in 0..n {
        let mut direction = vec![0.0; n];
        direction[column] = 1.0;
        let product = pes.directional(x, &direction)?;
        if product.value.len() != n {
            return Err(SiError::runtime("the reactant Hessian column length"));
        }
        let mass_column = masses[column].sqrt();
        if !gt(mass_column, 0.0) {
            return Err(SiError::value("the reactant mass is not positive"));
        }
        for row in 0..n {
            let mass_row = masses[row].sqrt();
            let entry = product.value[row] / (mass_row * mass_column);
            if !entry.is_finite() {
                return Err(SiError::runtime("the reactant Hessian is not finite"));
            }
            hess[row * n + column] = entry;
        }
    }
    let mut frobenius = 0.0;
    for entry in &hess {
        frobenius += entry * entry;
    }
    let floor = (n as f64) * f64::EPSILON * frobenius.sqrt();
    require_finite(floor, "the reactant curvature floor")?;
    let values = crate::linalg::eigvalsh_values(&hess, n)?;
    let rank = rigid_rank(x, masses, motion)?;
    if rank >= values.len() {
        return Err(SiError::runtime(
            "the Eckart kernel left no vibrational mode",
        ));
    }
    let mut zero_point = 0.0;
    let mut bound = 0usize;
    let mut unbound = 0usize;
    for lambda in values.iter().skip(rank) {
        if gt(*lambda, floor) {
            bound += 1;
            zero_point += 0.5 * lambda.sqrt();
        } else {
            unbound += 1;
        }
    }
    require_finite(zero_point, "the reactant zero-point energy")?;
    Ok(ReactantSpectrum {
        zero_point,
        bound,
        unbound,
    })
}

fn relax_reactant<P: Pes + Send + 'static>(
    pes: P,
    start: &[f64],
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
) -> Result<(f64, ReactantSpectrum), StationError> {
    let shared = Arc::new(Mutex::new(pes));
    let eval_pes = Arc::clone(&shared);
    let gate = RgpotGate::new(move |x: &[f64]| {
        let mut pes = eval_pes
            .lock()
            .map_err(|_| SiError::runtime("the surface lock was poisoned"))?;
        let got = pes.evaluate(x, 1, x.len(), 1);
        let energy = got
            .energy
            .first()
            .copied()
            .ok_or_else(|| SiError::runtime("the surface returned no energy"))?;
        let gradient = got
            .gradient
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        if !energy.is_finite() || gradient.iter().any(|component| !component.is_finite()) {
            return Err(SiError::runtime("the reactant evaluation is not finite"));
        }
        if gradient.len() != x.len() {
            return Err(SiError::runtime("the reactant gradient length"));
        }
        Ok((energy, gradient))
    });
    let (_gate, coords, report, _builds) = match climb::relax_minimum(gate, start, motion) {
        Ok(value) => value,
        Err(SiError::OptimizerNotConverged { grad_norm, gtol }) => {
            return Err(StationError::NotConverged { grad_norm, gtol });
        }
        Err(err) => return Err(StationError::Surface(err)),
    };
    if !report.value.is_finite() || !report.grad_norm.is_finite() {
        return Err(StationError::Surface(SiError::runtime(
            "relax_minimum returned a non-finite well",
        )));
    }
    let gtol = rgmin::Control::default().gtol;
    if gt(report.grad_norm, gtol) {
        return Err(StationError::NotConverged {
            grad_norm: report.grad_norm,
            gtol,
        });
    }
    let mut pes = shared
        .lock()
        .map_err(|_| SiError::runtime("the surface lock was poisoned"))?;
    let spectrum = lowest_zero_point(&mut *pes, &coords, masses, motion)?;
    Ok((report.value, spectrum))
}

/// One-dimensional continuum threshold along a cold orbit.
///
/// [`Entrance::Bimolecular`] is refused before [`climb::relax_minimum`].
/// A unimolecular entrance is that relaxation. The motions that `motion`
/// names are left out when the index of the saddle is counted. The channel is
/// not read from [`crate::cold::ColdSystem::molecule`]. The zero-point is the sum
/// over every bound mode. Below it the continuum threshold does not apply.
/// Above it, the next-order contour is still refused: a molecular surface
/// has no certified complex continuation. Each of those outcomes is
/// [`Ok`]. [`Err`] is a surface failure or a relaxation that missed `gtol`.
pub fn continuum_threshold<P: Pes + Send + 'static>(
    pes: P,
    rate: &ColdRate,
    beta: f64,
    masses: &[f64],
    saddle: &[f64],
    entrance: Entrance,
    motion: crate::spectral::ExternalMotion,
) -> Result<ContinuumRefusal, StationError> {
    if entrance == Entrance::Bimolecular {
        return Ok(ContinuumRefusal::Bimolecular);
    }
    if saddle.is_empty() || saddle.len() != masses.len() {
        return Err(SiError::value("the saddle width does not match the masses").into());
    }
    let point = PesPoint::new(pes);
    let index = settled_index(
        &point,
        ArrayView1::from(saddle),
        IndexCheck::first_order(),
        motion.into(),
    )?;
    if index.negative != 1 {
        return Err(
            SiError::runtime(format!("the saddle index is {}, not 1", index.negative)).into(),
        );
    }
    let mut pes = point.into_pes()?;
    let geo = geometry(&mut pes, rate, beta, masses)?;
    let start = geo
        .ends
        .first()
        .ok_or_else(|| SiError::runtime("the orbit has no endpoint"))?;
    let (well, spectrum) = relax_reactant(pes, start, masses, motion)?;
    if spectrum.unbound > 0 || spectrum.bound == 0 {
        return Ok(ContinuumRefusal::Dissociative {
            unbound: spectrum.unbound,
            bound: spectrum.bound,
        });
    }
    if !gt(geo.energy - geo.spread, well + spectrum.zero_point) {
        return Ok(ContinuumRefusal::BelowZeroPoint {
            orbit: geo.energy,
            spread: geo.spread,
            well,
            zero_point: spectrum.zero_point,
        });
    }
    Ok(ContinuumRefusal::NoComplexContinuation {
        orbit: geo.energy,
        zero_point: spectrum.zero_point,
    })
}

fn comparison_log(w0: f64, w2: f64) -> Result<f64, ComparisonRefusal> {
    if !w0.is_finite() {
        return Err(ComparisonRefusal::NotFinite { what: "W0" });
    }
    if !w2.is_finite() || !lt(w2, 0.0) {
        return Err(ComparisonRefusal::Opacity { w2 });
    }
    let alpha = -(PI * PI) / (4.0 * w2);
    if !alpha.is_finite() || !gt(alpha, PI / 2.0) {
        return Err(ComparisonRefusal::Parabolic { alpha });
    }
    let gamma = alpha - 0.5 * w0;
    if !gamma.is_finite() || !gt(gamma, 0.0) {
        return Err(ComparisonRefusal::Domain { gamma, alpha, w0 });
    }
    let phi = (alpha * alpha - 0.25 * PI * PI).sqrt();
    if !gt(phi, 0.0) {
        return Err(ComparisonRefusal::Parabolic { alpha });
    }
    let log_num = 2.0 * log_sinh_positive(gamma);
    let log_den = log_add_exp_certified(log_num, 2.0 * log_cosh(phi));
    let log_probability = log_num - log_den;
    if !log_probability.is_finite() {
        return Err(ComparisonRefusal::NotFinite {
            what: "log transmission",
        });
    }
    Ok(log_probability)
}

fn probability_from_log(log_probability: f64) -> Result<f64, ComparisonRefusal> {
    let probability = rgsafemath_core::exp_certified(log_probability);
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(ComparisonRefusal::NotFinite {
            what: "transmission",
        });
    }
    Ok(probability)
}

/// Miller–Good transmission identified by `(W0, W2)`.
///
/// The comparison barrier is the symmetric Eckart potential whose
/// next-order integral equals `W2`, so `α = -π²/(4 W2)`. The leading
/// integral then fixes `γ = α - W0/2`. The phase is the exact comparison
/// value `φ = sqrt(α² - π²/4)`. This is not the linear truncation used
/// by the Eckart benchmark. The domain is `W2 < 0`, `α > π/2`, and
/// `γ > 0`, the same predicate as [`phase_corrected_transmission`] and
/// [`comparison_claim`].
pub fn comparison_transmission(w0: f64, w2: f64) -> Result<f64, ComparisonRefusal> {
    probability_from_log(comparison_log(w0, w2)?)
}

/// `W4 - W2³/π²`.
///
/// The comparison Eckart barrier fixed by `W2` already carries
/// `W4 = W2³/π²`. The difference is the unmatched fourth-order phase
/// integral. It has the dimension of `W0` and does not enter `α`.
pub fn fourth_order_discrepancy(w2: f64, w4: f64) -> Result<f64, SiError> {
    if !w2.is_finite() || !lt(w2, 0.0) || !w4.is_finite() {
        return Err(SiError::value(
            "the fourth-order discrepancy needs a negative W2 and a finite W4",
        ));
    }
    let comparison = w2.powi(3) / (PI * PI);
    require_finite(w4 - comparison, "the fourth-order discrepancy")
}

fn phase_shift(w0: f64, w2: f64, w4: f64) -> Result<f64, ComparisonRefusal> {
    if !w4.is_finite() {
        return Err(ComparisonRefusal::NotFinite { what: "W4" });
    }
    let delta = fourth_order_discrepancy(w2, w4).map_err(|_| ComparisonRefusal::Opacity { w2 })?;
    let shifted = w0 + delta;
    if !shifted.is_finite() {
        return Err(ComparisonRefusal::NotFinite {
            what: "shifted action",
        });
    }
    Ok(shifted)
}

/// Mapped transmission with the fourth-order discrepancy in the phase.
///
/// The domain predicate is [`comparison_transmission`]'s, applied to
/// `W0 + (W4 - W2³/π²)`.
pub fn phase_corrected_transmission(w0: f64, w2: f64, w4: f64) -> Result<f64, ComparisonRefusal> {
    // The unshifted map and the shifted map use one predicate. A point
    // outside either image is a domain refusal, so this does not return
    // a probability where [`comparison_transmission`] refuses.
    let _ = comparison_log(w0, w2)?;
    probability_from_log(comparison_log(phase_shift(w0, w2, w4)?, w2)?)
}

/// Phase-corrected transmission under the same domain predicate.
///
/// `bar` is the quadrature magnitude carried by the caller. A non-finite
/// bar is [`ComparisonRefusal::NotFinite`]. The value is not compared with
/// Kemble: Kemble is another approximation, not a validity test.
pub fn comparison_claim(w0: f64, w2: f64, w4: f64, bar: f64) -> Result<f64, ComparisonRefusal> {
    if !bar.is_finite() || !ge(bar, 0.0) {
        return Err(ComparisonRefusal::NotFinite {
            what: "quadrature bar",
        });
    }
    phase_corrected_transmission(w0, w2, w4)
}

/// Comparison transmission where the symmetric-Eckart image is defined.
///
/// The value is that image. A domain, opacity, or parabolic refusal is
/// returned. It is not replaced by another formula, and there is no blend.
/// `sinh²γ / (sinh²γ + cosh²φ)` already lies in `[0, 1]`.
pub fn uniform_transmission(w0: f64, w2: f64) -> Result<f64, ComparisonRefusal> {
    comparison_transmission(w0, w2)
}

/// Bisect until the midpoint no longer lies strictly inside the bracket.
///
/// `probe` is true when the midpoint is inside the comparison domain.
/// The pair is `(outside, inside)`. The stop is the last `f64` split.
/// It is not a count of machine epsilons, and it is not finer than the
/// probe's own action bar.
pub fn comparison_edge<F>(mut lo: f64, mut hi: f64, mut probe: F) -> Result<(f64, f64), SiError>
where
    F: FnMut(f64) -> Result<bool, SiError>,
{
    if hi <= lo || !lo.is_finite() || !hi.is_finite() {
        return Err(SiError::value("comparison edge bracket"));
    }
    loop {
        let mid = lo + 0.5 * (hi - lo);
        if !(mid > lo && mid < hi) {
            return Ok((lo, hi));
        }
        if probe(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
}

#[derive(Debug)]
struct GaussianJet {
    value: Complex<f64>,
    slope: Complex<f64>,
}

fn gaussian_analytic(height: f64, q: Complex<f64>) -> Result<GaussianJet, SiError> {
    let value = height * pinned_complex_exp(-(q * q));
    let slope = value * (-2.0 * q);
    if !value.re.is_finite()
        || !value.im.is_finite()
        || !slope.re.is_finite()
        || !slope.im.is_finite()
    {
        return Err(SiError::continuation(
            "the Gaussian continuation is not finite",
        ));
    }
    Ok(GaussianJet { value, slope })
}

fn gaussian_complex_turns(turning: f64, below: bool) -> Vec<Complex<f64>> {
    let base = if below {
        Complex::new(turning * turning, 0.0)
    } else {
        Complex::new(-(turning * turning), 0.0)
    };
    let mut limits = Vec::with_capacity(4);
    for sign in [1.0_f64, -1.0] {
        let root = pinned_complex_sqrt(base + Complex::new(0.0, sign * 2.0 * PI));
        limits.push(root);
        limits.push(-root);
    }
    limits
}

fn gaussian_ellipse(height: f64, energy: f64) -> Result<(Ellipse, bool, f64), SiError> {
    if !gt(height, 0.0) || !gt(energy, 0.0) {
        return Err(SiError::value("positive Gaussian barrier and energy"));
    }
    let below = lt(energy, height);
    let turning = if below {
        rgsafemath_core::ln_certified(height / energy).sqrt()
    } else if gt(energy, height) {
        rgsafemath_core::ln_certified(energy / height).sqrt()
    } else {
        return Err(SiError::runtime(
            "the contour energy sits on the Gaussian barrier top",
        ));
    };
    if !gt(turning, 0.0) {
        return Err(SiError::runtime("the Gaussian turning point collapsed"));
    }
    let focus = if below {
        Complex::new(turning, 0.0)
    } else {
        Complex::new(0.0, turning)
    };
    let ellipse = clearance_ellipse(focus, &gaussian_complex_turns(turning, below))?;
    Ok((ellipse, below, turning))
}

fn upper_formed(value: f64, steps: usize, what: &str) -> Result<f64, SiError> {
    let value = require_finite(value, what)?;
    summed_bar(&[value, roundoff_of(steps, value.abs())?], what)
}

fn lower_formed(value: f64, steps: usize, what: &str) -> Result<f64, SiError> {
    let value = require_finite(value, what)?;
    let lower = value - roundoff_of(steps, value.abs())?;
    if !gt(lower, 0.0) {
        return Err(SiError::runtime(format!("{what} is not positive")));
    }
    require_finite(lower.next_down(), what)
}

fn gaussian_strip_limits(turning: f64, below: bool) -> Vec<Complex<f64>> {
    let mut limits = gaussian_complex_turns(turning, below);
    if below {
        limits.push(Complex::new(turning, 0.0));
        limits.push(Complex::new(-turning, 0.0));
    } else {
        limits.push(Complex::new(0.0, turning));
        limits.push(Complex::new(0.0, -turning));
    }
    limits
}

struct GaussianStripEnclosure {
    half_width: f64,
    radius: f64,
    derivative: f64,
    value_upper: f64,
    level_lower: f64,
    level_upper: f64,
}

/// Bounds on both boundaries of a certified analytic angle strip.
///
/// The strip ends halfway to the nearest preimage of any Gaussian turning
/// point.  On it, `|Im q|` bounds `|exp(-q²)|`, and a fixed boundary mesh
/// plus the global `|d(V-E)/d theta|` bound encloses the distance from zero.
/// This establishes the supremum and denominator bounds required by the
/// periodic-trapezoid theorem; no computed contour integral enters them.
fn gaussian_strip_enclosure(
    height: f64,
    mass: f64,
    energy: f64,
    ellipse: &Ellipse,
    turning: f64,
    below: bool,
) -> Result<GaussianStripEnclosure, SiError> {
    let half_width = ellipse_strip_half_width(ellipse, &gaussian_strip_limits(turning, below))?;
    let (radius, imaginary, derivative) = strip_radius(ellipse, half_width)?;
    let value_upper = interval_upper(
        exact_interval(height) * exact_interval(imaginary).sqr().exp(),
        "the Gaussian strip potential bound",
    )?;
    let lipschitz = upper_formed(
        2.0 * radius * derivative * value_upper,
        8,
        "the Gaussian strip level Lipschitz bound",
    )?;
    // Complex-angle sin/cos are evaluated by the pinned libm formulas in
    // `ellipse_sample`; their magnitudes grow like cosh(half_width), already
    // carried by `value_upper`. `roundoff_of` charges every operation at the
    // documented elementary-function rate, including the f64 pre-sums.
    let evaluation_bar = roundoff_of(128, value_upper + energy.abs())?;
    let mesh = 131_072usize;
    let gap_lower = {
        let step = 2.0 * PI / mesh as f64;
        let mut minimum = f64::INFINITY;
        for sign in [-1.0, 1.0] {
            for index in 0..mesh {
                let theta = Complex::new(index as f64 * step, sign * half_width);
                let (q, _) = ellipse_sample(ellipse, theta);
                let value = gaussian_analytic(height, q)?.value;
                let gap = (value - Complex::new(energy, 0.0)).norm();
                if lt(gap, minimum) {
                    minimum = gap;
                }
            }
        }
        let mesh_remainder = upper_formed(
            lipschitz * PI / mesh as f64,
            4,
            "the Gaussian strip mesh remainder",
        )?;
        let margin = summed_bar(
            &[mesh_remainder, evaluation_bar],
            "the Gaussian strip gap margin",
        )?;
        if gt(minimum, margin) {
            lower_formed(minimum - margin, 2, "the Gaussian strip gap lower bound")?
        } else {
            return Err(SiError::continuation(
                "the fixed boundary mesh did not certify the Gaussian analytic strip",
            ));
        }
    };
    let scale = 2.0 * mass;
    let level_lower = lower_formed(scale * gap_lower, 2, "the Gaussian strip level lower bound")?;
    let level_upper = upper_formed(
        scale * (value_upper + energy.abs()),
        4,
        "the Gaussian strip level upper bound",
    )?;
    Ok(GaussianStripEnclosure {
        half_width,
        radius,
        derivative,
        value_upper,
        level_lower,
        level_upper,
    })
}

struct GaussianQuadrature<'a> {
    height: f64,
    mass: f64,
    energy: f64,
    ellipse: &'a Ellipse,
    turning: f64,
    below: bool,
    panels: usize,
}

fn gaussian_trapezoid_remainders(
    quadrature: GaussianQuadrature<'_>,
    fourth: bool,
) -> Result<(f64, f64), SiError> {
    let GaussianQuadrature {
        height,
        mass,
        energy,
        ellipse,
        turning,
        below,
        panels,
    } = quadrature;
    let strip = gaussian_strip_enclosure(height, mass, energy, ellipse, turning, below)?;
    let w0_magnitude = upper_formed(
        strip.derivative * strip.level_upper.sqrt(),
        4,
        "the Gaussian strip W0 integrand bound",
    )?;
    let scale = 2.0 * mass;
    let slope = upper_formed(
        2.0 * strip.radius * strip.value_upper * scale,
        5,
        "the Gaussian strip slope bound",
    )?;
    let second_magnitude = if fourth {
        let r2 = strip.radius * strip.radius;
        let r3 = r2 * strip.radius;
        let r4 = r2 * r2;
        let d1 = upper_formed(
            scale * 2.0 * strip.radius * strip.value_upper,
            6,
            "the Gaussian strip first derivative bound",
        )?;
        let d2 = upper_formed(
            scale * (4.0 * r2 + 2.0) * strip.value_upper,
            8,
            "the Gaussian strip second derivative bound",
        )?;
        let d3 = upper_formed(
            scale * (12.0 * strip.radius + 8.0 * r3) * strip.value_upper,
            10,
            "the Gaussian strip third derivative bound",
        )?;
        let d4 = upper_formed(
            scale * (16.0 * r4 + 48.0 * r2 + 12.0) * strip.value_upper,
            12,
            "the Gaussian strip fourth derivative bound",
        )?;
        let numerator = summed_bar(
            &[
                64.0 * strip.level_upper.powi(3) * d4,
                448.0 * strip.level_upper.powi(2) * d1 * d3,
                304.0 * strip.level_upper.powi(2) * d2 * d2,
                1768.0 * strip.level_upper * d1 * d1 * d2,
                1105.0 * d1.powi(4),
            ],
            "the Gaussian strip W4 numerator bound",
        )?;
        upper_formed(
            strip.derivative * numerator
                / (strip.level_lower.powi(5) * strip.level_lower.sqrt() * 2048.0),
            20,
            "the Gaussian strip W4 integrand bound",
        )?
    } else {
        upper_formed(
            strip.derivative * slope * slope
                / (strip.level_lower.powi(2) * strip.level_lower.sqrt() * 32.0),
            12,
            "the Gaussian strip W2 integrand bound",
        )?
    };
    Ok((
        periodic_trapezoid_bound(
            panels,
            strip.half_width,
            w0_magnitude,
            "the Gaussian W0 trapezoidal remainder",
        )?,
        periodic_trapezoid_bound(
            panels,
            strip.half_width,
            second_magnitude,
            if fourth {
                "the Gaussian W4 trapezoidal remainder"
            } else {
                "the Gaussian W2 trapezoidal remainder"
            },
        )?,
    ))
}

fn gaussian_contour(height: f64, mass: f64, energy: f64) -> Result<Contour, SiError> {
    if !gt(mass, 0.0) {
        return Err(SiError::value("positive Gaussian mass"));
    }
    let (ellipse, below, turning) = gaussian_ellipse(height, energy)?;
    let panels = 256;
    let (truncation0, truncation2) = gaussian_trapezoid_remainders(
        GaussianQuadrature {
            height,
            mass,
            energy,
            ellipse: &ellipse,
            turning,
            below,
            panels,
        },
        false,
    )?;
    let mut sample = trap_contour(panels, |theta, weight| {
        let (q, dq) = ellipse_sample(&ellipse, Complex::new(theta, 0.0));
        let jet = gaussian_analytic(height, q)?;
        let condition = subtraction_condition(jet.value, energy)?;
        let under = (jet.value - energy) * (2.0 * mass);
        let root = pinned_complex_sqrt(under);
        let measure = dq * weight;
        let second = (jet.slope * (2.0 * mass)).powi(2) / root.powi(5) * measure / 32.0;
        Ok((root, measure, second, condition))
    })?;
    orient_action(&mut sample, below)?;
    let current = contour_from_sample(&sample, PHASE_FORMATION)?;
    let bar0 = summed_bar(
        &[truncation0, current.bar0],
        "the Gaussian W0 quadrature bar",
    )?;
    let bar2 = summed_bar(
        &[truncation2, current.bar2],
        "the Gaussian W2 quadrature bar",
    )?;
    let bar = summed_bar(
        &[bar0, bar2, current.imag],
        "the combined Gaussian a-priori bar",
    )?;
    Ok(Contour {
        w0: current.w0,
        w2: current.w2,
        bar,
        bar0,
        bar2,
        imag: current.imag,
    })
}

/// Contour `W0` and `W2` for `V(q) = height * exp(-q²)`.
///
/// The potential is entire, so its value off the real axis is the
/// function itself. The same analytic-contour method is used below and above
/// the top; no rounded turning-span test switches methods.
pub fn gaussian_actions(height: f64, mass: f64, energy: f64) -> Result<ActionPair, SiError> {
    let contour = gaussian_contour(height, mass, energy)?;
    Ok(ActionPair {
        w0: contour.w0,
        w2: contour.w2,
        bar: contour.bar,
    })
}

fn gaussian_w4_density(
    height: f64,
    mass: f64,
    q: Complex<f64>,
    energy: f64,
    root: Complex<f64>,
    measure: Complex<f64>,
) -> Result<Complex<f64>, SiError> {
    let value = height * pinned_complex_exp(-(q * q));
    let q2 = q * q;
    let q3 = q2 * q;
    let q4 = q2 * q2;
    let slope = value * (-2.0 * q);
    let curve = value * (4.0 * q2 - 2.0);
    let third = value * (12.0 * q - 8.0 * q3);
    let fourth = value * (16.0 * q4 - 48.0 * q2 + 12.0);
    let scale = 2.0 * mass;
    let level = (value - energy) * scale;
    let d1 = slope * scale;
    let d2 = curve * scale;
    let d3 = third * scale;
    let d4 = fourth * scale;
    let numerator = level.powi(3) * d4 * 64.0
        - level.powi(2) * d1 * d3 * 448.0
        - level.powi(2) * d2.powi(2) * 304.0
        + level * d1.powi(2) * d2 * 1768.0
        - d1.powi(4) * 1105.0;
    let denominator = root.powi(11) * 2048.0;
    if !gt(denominator.norm(), 0.0) {
        return Err(SiError::runtime("the fourth-order density vanished"));
    }
    let density = numerator / denominator * measure;
    if !density.re.is_finite() || !density.im.is_finite() {
        return Err(SiError::runtime("the fourth-order density is not finite"));
    }
    Ok(density)
}

/// Fourth-order contour integral on `V(q) = height * exp(-q²)`.
///
/// `ActionPair::w0` is the leading action and `ActionPair::w2` is `W4`.
/// The leading action must agree with [`gaussian_actions`].
pub fn gaussian_fourth(height: f64, mass: f64, energy: f64) -> Result<ActionPair, SiError> {
    if !gt(mass, 0.0) {
        return Err(SiError::value("positive Gaussian mass"));
    }
    let (ellipse, below, turning) = gaussian_ellipse(height, energy)?;
    let panels = 256;
    let (truncation0, truncation4) = gaussian_trapezoid_remainders(
        GaussianQuadrature {
            height,
            mass,
            energy,
            ellipse: &ellipse,
            turning,
            below,
            panels,
        },
        true,
    )?;
    let mut sample = trap_contour(panels, |theta, weight| {
        let (q, dq) = ellipse_sample(&ellipse, Complex::new(theta, 0.0));
        let jet = gaussian_analytic(height, q)?;
        let condition = subtraction_condition(jet.value, energy)?;
        let under = (jet.value - energy) * (2.0 * mass);
        let root = pinned_complex_sqrt(under);
        let measure = dq * weight;
        let second = gaussian_w4_density(height, mass, q, energy, root, measure)?;
        Ok((root, measure, second, condition))
    })?;
    orient_action(&mut sample, below)?;
    let current = contour_from_sample(&sample, FOURTH_FORMATION)?;
    let bar0 = summed_bar(
        &[truncation0, current.bar0],
        "the Gaussian fourth-order W0 quadrature bar",
    )?;
    let bar4 = summed_bar(
        &[truncation4, current.bar2],
        "the Gaussian W4 quadrature bar",
    )?;
    let bar = summed_bar(
        &[bar0, bar4, current.imag],
        "the Gaussian fourth-order contour bar",
    )?;
    let contour = Contour {
        w0: current.w0,
        w2: current.w2,
        bar,
        bar0,
        bar2: bar4,
        imag: current.imag,
    };
    let pair = gaussian_actions(height, mass, energy)?;
    let gap = (contour.w0 - pair.w0).abs();
    let agreement = summed_bar(
        &[contour.bar, pair.bar],
        "the fourth-order action agreement bar",
    )?;
    if gt(gap, agreement) {
        return Err(SiError::continuation(
            "the independently integrated Gaussian leading actions do not overlap",
        ));
    }
    let bar = summed_bar(
        &[pair.bar, contour.bar],
        "the combined fourth-order action bar",
    )?;
    Ok(ActionPair {
        w0: pair.w0,
        w2: contour.w2,
        // `pair.bar` bounds the leading action and `contour.bar` bounds the
        // independently integrated fourth-order contour. The bars add; the
        // observed agreement gap is checked above and is never itself a bar.
        bar,
    })
}

#[cfg(test)]
struct ProtonRun {
    pes: crate::doublewell::CoupledWell,
    rate: ColdRate,
    beta: f64,
    masses: Vec<f64>,
    saddle: Vec<f64>,
}

/// Cold proton orbit. The certificate comparison stays in the test.
#[cfg(test)]
fn proton_system(temperature: f64) -> Result<ProtonRun, SiError> {
    if !gt(temperature, 0.0) {
        return Err(SiError::value("proton temperature"));
    }
    // These tests compare with pre-CODATA GY referees. Rescale the
    // nominal temperature so CODATA-2018 `KB_DEFAULT` gives the same beta.
    let temperature = crate::spectral::pre_codata_kelvin(temperature);
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let masses = crate::doublewell::coupled_masses();
    let mut pes = crate::doublewell::CoupledWell::new(1.0);
    let saddle = vec![0.0, 0.0];
    let e_ts = pes.evaluate(&saddle, 1, 2, 0).energy[0];
    require_finite(e_ts, "the proton saddle energy")?;
    let system = ColdSystem {
        masses: &masses,
        x_ts: &saddle,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let rate = crate::cold::cold_ln_kappa(&mut pes, &system, beta)?;
    Ok(ProtonRun {
        pes,
        rate,
        beta,
        masses,
        saddle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn barrier() -> Eckart {
        Eckart::from_opacity(12.0, 300.0).expect("opacity")
    }

    // Closed forms generated at 80 digits by
    // `certify/net_saddle.py::eckart_action_references`, before the Rust
    // contour is evaluated. They test the independently derived strip bar;
    // no reference value enters `eckart_contour`.
    const ECKART_ACTION_REFERENCES: &[(f64, f64)] = &[
        (0.001, 23.241_053_361_559_59),
        (0.05, 18.633_436_854_000_505),
        (0.25, 12.0),
        (0.5, 7.029_437_251_522_859),
        (2.0 / 3.0, 4.404_082_057_734_575),
        (0.8, 2.533_747_416_002_019),
        (0.95, 0.607_693_572_458_486_6),
        (0.999, 0.012_003_001_500_938_157),
        (1.0 - 1.0e-10, 1.200_000_000_03e-9),
        (1.0, 0.0),
        (1.0_f64.next_up(), -2.664_535_259_100_375_7e-15),
        (1.0 + 1.0e-14, -1.2e-13),
        (1.1, -1.171_412_356_083_637),
        (1.5, -5.393_876_913_398_137),
        (2.0, -9.941_125_496_954_281),
    ];
    const ECKART_W2_REFERENCE: f64 = -0.205_616_758_356_028_3;
    const GAUSSIAN_ACTION_REFERENCES: &[(f64, f64, f64, f64)] = &[
        (
            0.5,
            4.995_951_434_278_297,
            -0.270_689_521_372_951_56,
            -0.005_923_967_537_214_762,
        ),
        (
            0.35,
            6.833_485_917_408_24,
            -0.309_241_238_008_986_2,
            -0.011_626_250_452_531_745,
        ),
        (
            0.245,
            8.300_846_157_006_952,
            -0.352_949_037_928_933,
            -0.022_308_033_900_114_57,
        ),
        (
            0.1715,
            9.472_284_544_075_39,
            -0.402_542_853_948_735_7,
            -0.042_084_265_959_803_29,
        ),
    ];

    fn dense_fractions(start: f64, stop: f64, step: f64, extra: &[f64]) -> Vec<f64> {
        let mut values = Vec::new();
        let mut fraction = start;
        while lt(fraction, stop) {
            values.push(fraction);
            fraction += step;
        }
        for value in extra {
            values.push(*value);
        }
        values
    }

    #[test]
    fn uniform_factor_beats_kemble_and_rpi_pc_across_crossover() {
        let samples = [
            (6.0, 0.5),
            (6.0, 0.8),
            (6.0, 1.0),
            (6.0, 1.05),
            (6.0, 1.2),
            (6.0, 4.0 / 3.0),
            (6.0, 1.5),
            (6.0, 2.0),
            (6.0, 3.0),
            (6.0, 6.0),
            (6.0, 15.0),
            (12.0, 0.5),
            (12.0, 0.8),
            (12.0, 1.0),
            (12.0, 1.05),
            (12.0, 1.2),
            (12.0, 4.0 / 3.0),
            (12.0, 1.5),
            (12.0, 2.0),
            (12.0, 3.0),
            (12.0, 6.0),
            (12.0, 15.0),
        ];
        for (opacity, reduced) in samples {
            let barrier = Eckart::from_opacity(opacity, 300.0).expect("barrier");
            let temperature = 300.0 / reduced;
            let exact = exact_eckart_rate(&barrier, temperature).expect("exact");
            let factor = uniform_eckart_factor(&barrier, temperature).expect("factor");
            assert!(
                !gt(factor.est, crate::hill::LN_KAPPA_TARGET),
                "uniform successive difference {}",
                factor.est
            );
            assert!(!gt(factor.kemble_est, crate::hill::LN_KAPPA_TARGET));
            assert_eq!(
                factor.log_g.to_bits(),
                (factor.log_kappa - factor.kemble_log_kappa).to_bits()
            );
            assert_eq!(
                factor.log_g_est.to_bits(),
                (factor.est + factor.kemble_est).to_bits()
            );
            assert!(factor.samples > 0);
            let uniform_error = (factor.log_kappa - exact.log_kappa).abs();
            let kemble_error = (factor.kemble_log_kappa - exact.log_kappa).abs();
            assert!(
                gt(kemble_error, uniform_error),
                "opacity {opacity} reduced {reduced}: uniform {uniform_error} kemble {kemble_error}"
            );
            let alpha = barrier.opacity();
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let reduced_beta = beta * barrier.barrier / alpha;
            let mut corrected_error = f64::NAN;
            if let Ok(instanton) =
                crate::quantum_rate::semiclassical_eckart_rate(&barrier, temperature)
            {
                let penetration = crate::gamma2::eckart_penetration(
                    barrier.mass,
                    barrier.width,
                    barrier.barrier,
                    reduced_beta,
                )
                .expect("Eckart penetration below crossover");
                let corrected = instanton + penetration;
                corrected_error = (corrected - exact.log_kappa).abs();
                assert!(
                    gt(corrected_error, uniform_error),
                    "opacity {opacity} reduced {reduced}: uniform {uniform_error} rpi+pc {corrected_error}"
                );
            } else {
                assert!(
                    !gt(reduced, 1.0),
                    "semiclassical refused below crossover at reduced {reduced}"
                );
            }
            assert!(factor.log_g.is_finite());
            eprintln!(
                "opacity={opacity:.1} reduced={reduced:.6} uniform_err={uniform_error:.16e} kemble_err={kemble_error:.16e} pc_err={corrected_error:.16e} log_g={:.16e} log_kappa={:.16e} exact={:.16e} est={:.3e} kemble_est={:.3e} samples={}",
                factor.log_g,
                factor.log_kappa,
                exact.log_kappa,
                factor.est,
                factor.kemble_est,
                factor.samples
            );
        }
    }

    #[test]
    fn uniform_factor_refuses_low_temperature_refinement_overrun() {
        let barrier = Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let converged_60 = uniform_eckart_factor(&barrier, 300.0 / 60.0)
            .expect("reduced 60 converges below LN_KAPPA_TARGET within the panel budget");
        assert!(!gt(converged_60.est, crate::hill::LN_KAPPA_TARGET));
        assert!(!gt(converged_60.kemble_est, crate::hill::LN_KAPPA_TARGET));
        assert!(converged_60.log_g.is_finite());

        for (reduced, expected_stage) in [
            (300.0, "eckart_kemble_midpoint"),
            (500_000.0, "eckart_uniform_midpoint"),
            (1.0e6, "eckart_uniform_midpoint"),
        ] {
            let temperature = 300.0 / reduced;
            let refusal = uniform_eckart_factor(&barrier, temperature)
                .expect_err("low-temperature refinement overrun must refuse");
            assert!(
                matches!(
                    refusal,
                    SiError::Gamma2(crate::error::Gamma2Refusal::NonConverged {
                        ref stage,
                        error,
                        tolerance,
                    }) if stage.as_ref() == expected_stage
                        && error.is_finite()
                        && gt(error, tolerance)
                        && tolerance == crate::hill::LN_KAPPA_TARGET
                ),
                "unexpected low-temperature refusal at reduced {reduced}: {refusal}"
            );
        }

        let kemble_refusal = refined_closed_log(12.0, 12.0 * 1.0e6, false)
            .expect_err("Kemble low-temperature refinement overrun must refuse");
        assert!(
            matches!(
                kemble_refusal,
                SiError::Gamma2(crate::error::Gamma2Refusal::NonConverged {
                    stage: std::borrow::Cow::Borrowed("eckart_kemble_midpoint"),
                    error,
                    tolerance,
                }) if error.is_finite()
                    && gt(error, tolerance)
                    && tolerance == crate::hill::LN_KAPPA_TARGET
            ),
            "unexpected Kemble low-temperature refusal: {kemble_refusal}"
        );

        let nan_budget = closed_midpoint_panel_budget(12.0, f64::NAN, 64.0, true)
            .expect_err("NaN thermal action must not fail open");
        assert!(
            matches!(nan_budget, SiError::Value(_)),
            "unexpected NaN budget error: {nan_budget}"
        );
    }

    #[test]
    fn uniform_factor_refuses_non_positive_midpoint_and_invalid_inputs() {
        let deep = Eckart::from_opacity(389.0, 300.0).expect("deep barrier");
        let underflow = uniform_eckart_factor(&deep, 300.0 * 389.0 / 400.0)
            .expect_err("coarse midpoint underflow to zero must refuse");
        assert!(
            matches!(underflow, SiError::Runtime(ref msg) if msg == "the closed Eckart thermal integral was not positive"),
            "unexpected underflow error: {underflow}"
        );

        for (label, invalid, temp) in [
            ("zero temperature", deep.clone(), 0.0),
            ("negative temperature", deep.clone(), -10.0),
            ("infinite temperature", deep.clone(), f64::INFINITY),
            ("NaN temperature", deep.clone(), f64::NAN),
            (
                "non-positive barrier",
                Eckart {
                    barrier: 0.0,
                    width: 1.0,
                    mass: 1.0,
                },
                300.0,
            ),
            (
                "infinite barrier with huge mass",
                Eckart {
                    barrier: f64::INFINITY,
                    width: 1.0,
                    mass: 1.0e100,
                },
                1.0e300,
            ),
            (
                "zero barrier with negative mass",
                Eckart {
                    barrier: 0.0,
                    width: 1.0,
                    mass: -1.0,
                },
                300.0,
            ),
            (
                "infinite mass with unit barrier",
                Eckart {
                    barrier: 1.0,
                    width: 1.0,
                    mass: f64::INFINITY,
                },
                300.0,
            ),
            (
                "negative mass with zero width",
                Eckart {
                    barrier: 1.0,
                    width: 0.0,
                    mass: -1.0,
                },
                300.0,
            ),
            (
                "NaN barrier",
                Eckart {
                    barrier: f64::NAN,
                    width: 1.0,
                    mass: 1.0,
                },
                300.0,
            ),
            (
                "NaN width",
                Eckart {
                    barrier: 1.0,
                    width: f64::NAN,
                    mass: 1.0,
                },
                300.0,
            ),
            (
                "NaN mass",
                Eckart {
                    barrier: 1.0,
                    width: 1.0,
                    mass: f64::NAN,
                },
                300.0,
            ),
            (
                "negative width",
                Eckart {
                    barrier: 1.0,
                    width: -1.0,
                    mass: 1.0,
                },
                300.0,
            ),
            (
                "infinite width",
                Eckart {
                    barrier: 1.0,
                    width: f64::INFINITY,
                    mass: 1.0,
                },
                300.0,
            ),
            (
                "negative mass",
                Eckart {
                    barrier: 1.0,
                    width: 1.0,
                    mass: -1.0,
                },
                300.0,
            ),
            (
                "infinite mass",
                Eckart {
                    barrier: 1.0,
                    width: 1.0,
                    mass: f64::INFINITY,
                },
                300.0,
            ),
            (
                "negative width and mass",
                Eckart {
                    barrier: 1.0,
                    width: -1.0,
                    mass: -1.0,
                },
                300.0,
            ),
            (
                "infinite barrier with small mass",
                Eckart {
                    barrier: f64::INFINITY,
                    width: 1.0,
                    mass: 1.0e-100,
                },
                1.0e300,
            ),
            (
                "infinite mass with zero width",
                Eckart {
                    barrier: 1.0,
                    width: 0.0,
                    mass: f64::INFINITY,
                },
                300.0,
            ),
            (
                "negative mass with negative barrier",
                Eckart {
                    barrier: -1.0,
                    width: 1.0,
                    mass: -1.0,
                },
                300.0,
            ),
        ] {
            let err = uniform_eckart_factor(&invalid, temp)
                .expect_err("invalid input must return a Value error");
            assert!(
                matches!(err, SiError::Value(ref msg) if msg != "Eckart opacity must make the phase real"),
                "{label} did not return a primary parameter Value error: {err}"
            );
        }

        let phase_threshold = Eckart {
            barrier: 1.0,
            width: 0.5 / (2.0_f64).sqrt(),
            mass: 1.0,
        };
        assert!(matches!(
            uniform_eckart_factor(&phase_threshold, 300.0),
            Err(SiError::Value(ref msg)) if msg == "Eckart opacity must make the phase real"
        ));

        for (label, invalid, temp) in [
            (
                "subnormal barrier underflow",
                Eckart {
                    barrier: 1.0e-100,
                    width: 1.0,
                    mass: 1.0e100,
                },
                1.0e300,
            ),
            (
                "huge barrier overflow",
                Eckart {
                    barrier: 1.0e100,
                    width: 1.0,
                    mass: 1.0e-100,
                },
                1.0e-300,
            ),
        ] {
            let err = uniform_eckart_factor(&invalid, temp).expect_err(
                "non-positive or overflowing thermal action must return a Runtime error",
            );
            assert!(
                matches!(err, SiError::Runtime(_)),
                "{label} did not return SiError::Runtime: {err}"
            );
        }

        let above_threshold =
            Eckart::from_opacity(0.5 * PI + 0.05, 300.0).expect("above threshold barrier");
        let above = uniform_eckart_factor(&above_threshold, 300.0)
            .expect("opacity just above pi/2 must succeed");
        assert!(above.log_g.is_finite());

        assert!(matches!(
            closed_midpoint(12.0, 12.0, 1.0, 0, true),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            closed_midpoint(12.0, 12.0, 0.0, 2, true),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            closed_eckart_log_probability(12.0, 12.0, 0.0, true),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            closed_eckart_log_probability(12.0, 0.0, 1.0, true),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            closed_midpoint_panel_budget(12.0, f64::INFINITY, 1.0, false),
            Err(SiError::Runtime(_))
        ));
        assert!(matches!(
            closed_midpoint_panel_budget(f64::MAX, 1.0, 1.0, false),
            Err(SiError::Runtime(_))
        ));
        assert!(matches!(
            closed_midpoint_panel_budget(12.0, 1.0, f64::MAX, true),
            Err(SiError::Runtime(_))
        ));

        let boundary = refined_closed_log(12.0, 1.0e-7, true)
            .expect("exact 3163-panel budget boundary must not be off by one");
        assert!(boundary.0.is_finite());
        let budget_boundary =
            closed_midpoint_panel_budget(12.0, 1.0, 1.0, true).expect("budget at upper=1");
        assert_eq!(budget_boundary, 3163);
        let budget_exact = closed_midpoint_panel_budget(
            12.0,
            1.0,
            64.0 * crate::hill::LN_KAPPA_TARGET.sqrt(),
            true,
        )
        .expect("exact power-of-two panel budget");
        assert_eq!(budget_exact, 64);
        let cusp_4_opacity = 20.0 * crate::hill::LN_KAPPA_TARGET;
        let budget_4 = closed_midpoint_panel_budget(cusp_4_opacity, 1.0, 1.0, false)
            .expect("exact 4-panel Kemble budget");
        assert_eq!(budget_4, 4);
        let exact_4 = refined_closed_log(cusp_4_opacity, 1.0, false)
            .expect_err("stops right after 4-panel step at the exact 4-panel budget");
        assert!(matches!(
            exact_4,
            SiError::Gamma2(crate::error::Gamma2Refusal::NonConverged { error, .. }) if error.is_finite()
        ));
    }

    #[test]
    fn comparison_reproduces_exact_eckart() {
        for opacity in [8.0, 12.0, 20.0] {
            let barrier = Eckart::from_opacity(opacity, 300.0).expect("opacity");
            for fraction in dense_fractions(0.1, 2.0, 0.1, &[2.0 / 3.0]) {
                let energy = fraction * barrier.barrier;
                let w0 = 2.0 * opacity * (1.0 - fraction.sqrt());
                let w2 = -(PI * PI) / (4.0 * opacity);
                let got = comparison_transmission(w0, w2).expect("comparison");
                let exact = eckart_exact_transmission(&barrier, energy).expect("exact");
                let gap = (got - exact).abs();
                // Both operands are probabilities. Their absolute
                // magnitudes are the roundoff scale; no unit floor is
                // needed for values in `[0, 1]`.
                let scale = got.abs().max(exact.abs());
                let bar = roundoff_of(f64::MANTISSA_DIGITS as usize, scale).expect("roundoff");
                assert!(
                    !gt(gap, bar),
                    "opacity {opacity} fraction {fraction} gap {gap} bar {bar}"
                );
            }
        }
    }

    #[test]
    fn gaussian_domain_edge_is_a_typed_refusal() {
        let height = 4.0;
        let mass = 1.0;
        let inflection = (-0.5_f64).exp();
        let (lo, edge) = comparison_edge(0.05, 0.2, |fraction| {
            let pair = gaussian_actions(height, mass, fraction * height)?;
            Ok(comparison_transmission(pair.w0, pair.w2).is_ok())
        })
        .expect("edge");
        assert!(
            gt(edge, 0.10) && lt(edge, 0.13),
            "derived gamma = 0 edge {edge} is not the Gaussian comparison threshold"
        );
        let below = gaussian_actions(height, mass, lo * height).expect("below");
        let fourth_below = gaussian_fourth(height, mass, lo * height).expect("below fourth");
        let deep = uniform_transmission(below.w0, below.w2).expect_err("uniform below the edge");
        assert!(
            matches!(deep, ComparisonRefusal::Domain { .. }),
            "below the Gaussian edge the map returned {deep}"
        );
        for refusal in [
            comparison_transmission(below.w0, below.w2).expect_err("below transmission"),
            phase_corrected_transmission(below.w0, below.w2, fourth_below.w2)
                .expect_err("below corrected"),
            comparison_claim(below.w0, below.w2, fourth_below.w2, fourth_below.bar)
                .expect_err("below claim"),
            deep,
        ] {
            assert!(
                matches!(refusal, ComparisonRefusal::Domain { .. }),
                "below-edge refusal {refusal}"
            );
        }
        let mut moved = false;
        let mut previous: Option<f64> = None;
        let mut saw_below_kemble = false;
        let mut saw_win = false;
        for fraction in dense_fractions(edge, 0.8, 0.04, &[0.197, 0.209, 0.219, inflection]) {
            let energy = fraction * height;
            let pair = gaussian_actions(height, mass, energy).expect("actions");
            let fourth = gaussian_fourth(height, mass, energy).expect("fourth");
            assert!(lt(fourth.w2, 0.0), "W4 {}", fourth.w2);
            let plain = comparison_transmission(pair.w0, pair.w2).expect("transmission");
            let corrected =
                phase_corrected_transmission(pair.w0, pair.w2, fourth.w2).expect("corrected");
            let kemble = 1.0 / (1.0 + pair.w0.exp());
            let claimed = comparison_claim(pair.w0, pair.w2, fourth.w2, fourth.bar)
                .expect("the claim uses the same domain as the corrected map");
            let uniform = uniform_transmission(pair.w0, pair.w2).expect("uniform");
            let uniform_gap = (uniform - plain).abs();
            assert!(
                !gt(uniform_gap, pair.bar),
                "uniform and the comparison image differ by {uniform_gap}"
            );
            let claim_gap = (claimed - corrected).abs();
            assert!(
                !gt(claim_gap, fourth.bar),
                "claim and corrected differ by {claim_gap}"
            );
            if corrected < kemble && fraction < 0.16 {
                saw_below_kemble = true;
            }
            if gt(fraction, 0.19) {
                saw_win = true;
                assert!(
                    (0.0..=1.0).contains(&plain) && (0.0..=1.0).contains(&kemble),
                    "fraction {fraction} left the probability interval"
                );
            }
            if let Some(before) = previous {
                let motion_bar =
                    roundoff_of(2, pair.w2.abs() + before.abs()).expect("W2 motion roundoff");
                if gt((pair.w2 - before).abs(), motion_bar) {
                    moved = true;
                }
            }
            previous = Some(pair.w2);
        }
        assert!(
            saw_below_kemble,
            "the scan never recorded a map value below Kemble inside the domain"
        );
        assert!(saw_win, "the scan never entered the interval above 0.19");
        assert!(moved, "W2 did not move between energies");
    }

    #[test]
    fn committed_gaussian_action_table_is_certified() {
        for &(fraction, w0, w2, w4) in GAUSSIAN_ACTION_REFERENCES {
            let contour = match gaussian_contour(4.0, 1.0, 4.0 * fraction) {
                Ok(contour) => contour,
                Err(error) => panic!("Gaussian contour {fraction}: {error}"),
            };
            assert!(
                !gt((contour.w0 - w0).abs(), contour.bar0),
                "Gaussian W0 fraction {fraction} gap {} bar {}",
                (contour.w0 - w0).abs(),
                contour.bar0
            );
            assert!(
                !gt((contour.w2 - w2).abs(), contour.bar2),
                "Gaussian W2 fraction {fraction} gap {} bar {}",
                (contour.w2 - w2).abs(),
                contour.bar2
            );
            let fourth = gaussian_fourth(4.0, 1.0, 4.0 * fraction).expect("Gaussian fourth");
            assert!(
                !gt((fourth.w2 - w4).abs(), fourth.bar),
                "Gaussian W4 fraction {fraction} gap {} bar {}",
                (fourth.w2 - w4).abs(),
                fourth.bar
            );
        }
    }

    #[test]
    fn nonfinite_gaussian_continuation_is_typed() {
        let refusal = gaussian_analytic(4.0, Complex::new(0.0, 30.0))
            .expect_err("the extreme Gaussian continuation must refuse");
        assert!(
            matches!(refusal, SiError::Continuation(_)),
            "unexpected Gaussian continuation refusal: {refusal}"
        );
    }

    #[test]
    fn reactant_relaxation_reports_not_converged() {
        // Deliberately inconsistent value/gradient data make every accepted
        // point retain a gradient above rgmin's default gtol. By default
        // rgmin returns an Ok report when its budget is exhausted;
        // `relax_reactant` must turn that report into the typed station error.
        let pes =
            crate::pes::CallbackPes::new(|_xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8| {
                crate::pes::PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: (deriv >= 1).then(|| vec![2.0e-5; n_geom * n_dof]),
                    hessian: (deriv >= 2).then(|| vec![0.0; n_geom * n_dof * n_dof]),
                }
            });
        let refusal =
            match relax_reactant(pes, &[0.0], &[1.0], crate::spectral::ExternalMotion::None) {
                Err(refusal) => refusal,
                Ok(_) => panic!("the gradient stayed above gtol without a station refusal"),
            };
        assert!(
            matches!(refusal, StationError::NotConverged { .. }),
            "unexpected station refusal: {refusal}"
        );
    }

    #[test]
    fn eckart_phase_matches_the_closed_forms() {
        let barrier = barrier();
        for &(fraction, w0_reference) in ECKART_ACTION_REFERENCES {
            let contour = match eckart_contour(&barrier, fraction * barrier.barrier) {
                Ok(contour) => contour,
                Err(error) => panic!("fraction {fraction} contour: {error}"),
            };
            assert!(
                (contour.w0 - w0_reference).abs() <= contour.bar0,
                "W0 {fraction} gap {} bar {}",
                (contour.w0 - w0_reference).abs(),
                contour.bar0
            );
            assert!(
                (contour.w2 - ECKART_W2_REFERENCE).abs() <= contour.bar2,
                "W2 {fraction} got {} target {ECKART_W2_REFERENCE} bar {}",
                contour.w2,
                contour.bar2
            );
        }
        let deep = eckart_contour(&barrier, 1.0e-5 * barrier.barrier)
            .expect("the deep-energy strip is certified");
        assert!(!gt((deep.w0 - 23.924_105_336_155_96).abs(), deep.bar0));
        assert!(!gt((deep.w2 - ECKART_W2_REFERENCE).abs(), deep.bar2));
        let high = eckart_contour(&barrier, 16.0 * barrier.barrier)
            .expect("the high-energy strip is certified");
        assert!(!gt((high.w0 + 72.0).abs(), high.bar0));
        assert!(!gt((high.w2 - ECKART_W2_REFERENCE).abs(), high.bar2));
        let refusal = eckart_actions(&barrier, 1.0e16 * barrier.barrier)
            .expect_err("extreme-energy contour must be refused");
        assert!(
            matches!(&refusal, SiError::Continuation(_)),
            "unexpected extreme-energy refusal: {refusal}"
        );
    }

    #[test]
    fn eckart_thermal_grid_crosses_the_barrier_top() {
        let crossover = Eckart::from_opacity(8.0, 300.0).expect("crossover barrier");
        let rate = eckart_net_rate(&crossover, 300.0).expect("crossover thermal rate");
        assert!(rate.log_kappa.is_finite());
        assert!(rate.bar.is_finite());
    }

    #[test]
    fn high_temperature_log_scales_keep_additive_formation_error() {
        // In the high-temperature limit all three thermal logarithms approach
        // zero. Their log-sum formation error does not. This regression
        // exercises uniform, quadratic, and Kemble separately and kills the
        // invalid replacement `1 + |L| -> |L|`.
        let panels = 8;
        let logarithms = [0.0, f64::EPSILON, -f64::EPSILON];
        let (uniform, quadratic, kemble) =
            thermal_roundoffs(panels, logarithms[0], logarithms[1], logarithms[2])
                .expect("high-temperature roundoff");
        for (name, logarithm, bar) in [
            ("uniform", logarithms[0], uniform),
            ("quadratic", logarithms[1], quadratic),
            ("Kemble", logarithms[2], kemble),
        ] {
            let magnitude_only =
                roundoff_of(panels + 1, logarithm.abs()).expect("magnitude-only scale");
            assert!(
                gt(bar, magnitude_only),
                "{name} high-temperature bar {bar} lost its additive log scale"
            );
        }
    }

    #[test]
    fn contour_roundoff_carries_the_subtraction_condition() {
        let condition = 128.0;
        let sample = trap_contour(8, |_theta, weight| {
            Ok((
                Complex::new(1.0, 0.0),
                Complex::new(weight, 0.0),
                Complex::new(2.0 * weight, 0.0),
                condition,
            ))
        })
        .expect("conditioned contour sample");
        // Both half-contours have measure PI. Even a one-half-measure lower
        // bound therefore exceeds the unconditioned 2*PI total by a factor
        // of 32, while remaining below the required conditioned absolute sum.
        assert!(
            ge(sample.abs_w0, condition * PI),
            "W0 lost its subtraction-condition factor"
        );
        assert!(
            ge(sample.abs_w2, 2.0 * condition * PI),
            "W2 lost its subtraction-condition factor"
        );
        let contour = contour_from_sample(&sample, 0).expect("combined contour bars");
        assert!(
            gt(contour.bar, contour.bar0) && gt(contour.bar, contour.bar2),
            "independent W0 and W2 bars were not added"
        );

        let imaginary = ContourSample {
            w0: Complex::new(1.0, 2.0),
            w2: Complex::new(1.0, 3.0),
            abs_w0: 1.0,
            abs_w2: 1.0,
            panels: 8,
        };
        let imaginary = contour_from_sample(&imaginary, 0).expect("imaginary contour bars");
        assert!(
            ge(imaginary.imag, 5.0),
            "independent imaginary residuals were not added"
        );
        let overflow = summed_bar(&[f64::MAX, f64::MAX], "deliberately overflowing test bar");
        assert!(
            matches!(overflow, Err(SiError::Runtime(_))),
            "an overflowing combined bar did not return a typed runtime refusal"
        );
    }

    #[test]
    fn log_shift_encloses_both_evaluations_and_subtraction() {
        let terms = [(2.0_f64.powi(-52), 0.25), (-2.0_f64.powi(-51), 0.75)];
        let bounds = [2.0_f64.powi(-50), 2.0_f64.powi(-49)];
        let bar = log_shift_bound(&terms, &bounds).expect("log-shift bar");
        let base = log_weighted(&terms).expect("base");
        let upper_terms = [
            (terms[0].0 + bounds[0], terms[0].1),
            (terms[1].0 + bounds[1], terms[1].1),
        ];
        let lower_terms = [
            (terms[0].0 - bounds[0], terms[0].1),
            (terms[1].0 - bounds[1], terms[1].1),
        ];
        let (upper, upper_bar) =
            log_weighted_with_roundoff(&upper_terms).expect("upper and its bar");
        let (base_with_bar, base_bar) =
            log_weighted_with_roundoff(&terms).expect("base and its bar");
        let lower = log_weighted(&lower_terms).expect("lower");
        assert!(!gt((upper - base).abs(), bar));
        assert!(!gt((lower - base).abs(), bar));
        let subtraction_bar =
            roundoff_of(1, upper.abs() + base_with_bar.abs()).expect("subtraction bar");
        let required = summed_bar(
            &[
                (upper - base_with_bar).abs(),
                upper_bar,
                base_bar,
                subtraction_bar,
            ],
            "required two-sided arithmetic enclosure",
        )
        .expect("required enclosure");
        assert!(
            !gt(required, bar),
            "positive log shift omitted an evaluation or subtraction bar"
        );
        let negative = enclose_log_shift(
            -(upper - base_with_bar).abs(),
            upper_bar,
            base_bar,
            0.0,
            subtraction_bar,
        )
        .expect("negative rounded shift enclosure");
        assert!(
            !gt(required, negative),
            "negative log shift omitted an evaluation or subtraction bar"
        );
    }

    #[test]
    fn symmetric_eckart_truncation_stays_inside_its_remainder() {
        let barrier = barrier();
        let mut worst = 0.0_f64;
        let mut fractions = Vec::new();
        for step in 1..80 {
            let fraction = f64::from(step) / 20.0;
            if lt(fraction, 4.0) {
                fractions.push(fraction);
            }
        }
        fractions.push(2.0 / 3.0);
        for fraction in fractions {
            let energy = fraction * barrier.barrier;
            let got = eckart_transmission(&barrier, energy).expect("transmission");
            let exact = eckart_exact_transmission(&barrier, energy).expect("exact");
            let err_n = (got.probability - exact).abs();
            // The probability is the symmetric barrier with `sqrt(1-u)`
            // replaced by its linear polynomial. The gap is that remainder.
            assert!(
                !gt(err_n, got.bound),
                "fraction {fraction} remainder {err_n} bound {}",
                got.bound
            );
            worst = worst.max(err_n);
        }
        assert!(gt(worst, 0.0));
    }

    #[test]
    fn contour_just_below_the_barrier_matches_the_closed_form() {
        let barrier = barrier();
        let energy = 1.140_053_448_421_964_7e-2;
        let fraction = energy / barrier.barrier;
        let contour = eckart_contour(&barrier, energy).expect("contour");
        let formula = 2.0 * barrier.opacity() * (1.0 - fraction.sqrt());
        let gap = (contour.w0 - formula).abs();
        assert!(
            !gt(gap, contour.bar0),
            "near-top W0 gap {gap} bar {}",
            contour.bar0
        );
    }

    #[test]
    fn symmetric_eckart_thermal_gap_is_the_taylor_remainder() {
        let barrier = barrier();
        let alpha = barrier.opacity();
        let u = PI * PI / (4.0 * alpha * alpha);
        let root = (1.0 - u).sqrt();
        let linear = 2.0 * alpha * (1.0 - 0.5 * u - root);
        let quadratic = 2.0 * alpha * (1.0 - 0.5 * u - u * u / 8.0 - root);
        for temperature in [600.0, 450.0, 300.0, 225.0, 150.0, 100.0, 50.0, 20.0] {
            let rate = match eckart_net_rate(&barrier, temperature) {
                Ok(rate) => rate,
                Err(error) => panic!("{temperature} K rate: {error}"),
            };
            let uniform_gap = (rate.log_kappa - rate.exact_log_kappa).abs();
            let quadratic_gap = (rate.quadratic_log_kappa - rate.exact_log_kappa).abs();
            let room = (rate.bar + rate.exact_bar).next_up();
            // The gap is the self-image remainder. It reaches `linear` only
            // when the Boltzmann window is deep. Near the barrier top it is
            // smaller. It is not a comparison with Kemble or with RPI.
            assert!(
                !gt(uniform_gap, room),
                "{temperature} K gap {uniform_gap} exceeds the summed bar {room}"
            );
            let quadratic_room = (rate.quadratic_bar + rate.exact_bar).next_up();
            assert!(
                !gt(quadratic_gap, quadratic_room),
                "{temperature} K gap {quadratic_gap} exceeds the quadratic bar {quadratic_room}"
            );
            assert!(
                !gt(rate.truncation_bound, rate.bar)
                    && !gt(rate.quadratic_truncation, rate.quadratic_bar),
                "{temperature} K reported bars omit their truncation components"
            );
            // The 1048576-panel uniform/quadratic enclosure has log width below
            // 3.8e-4 on this committed grid. Adding the independently
            // certified Taylor remainders gives these a-priori limits,
            // over four orders tighter than the superseded 88--138 bars.
            assert!(
                lt(rate.bar, 1.3e-3) && lt(rate.quadratic_bar, 5.0e-4),
                "{temperature} K bars are vacuous: {} {}",
                rate.bar,
                rate.quadratic_bar
            );
            if temperature == 20.0 {
                assert!(
                    !gt(uniform_gap, room),
                    "{temperature} K gap {uniform_gap} exceeds its computed bar {room}"
                );
                assert!(
                    !gt(quadratic_gap, quadratic_room),
                    "{temperature} K gap {quadratic_gap} exceeds its computed bar {quadratic_room}"
                );
                // The thermal gap interpolates from zero at the barrier top
                // to the deep symmetric-Eckart remainder. Hence its distance
                // from the deep value is bounded by that remainder itself.
                assert!(
                    !gt((uniform_gap - linear).abs(), linear),
                    "{temperature} K gap {uniform_gap} leaves the linear remainder {linear}"
                );
                assert!(
                    !gt((quadratic_gap - quadratic).abs(), quadratic),
                    "{temperature} K gap {quadratic_gap} leaves the quadratic remainder {quadratic}"
                );
            }
        }
    }

    #[test]
    fn committed_interval_reference_table_is_certified() {
        // Generated by `certify/net_saddle.py` with mpmath 1.4.1 at 80
        // decimal digits. The observed interval values are checked against
        // the bounds returned by the Rust implementation, not against a
        // second literal in this test.
        let rows: [(f64, f64, f64); 3] = [
            (8.0, 7.531_859_956_940_723e-4, 3.030_816_265_180_647e-3),
            (12.0, 2.220_769_499_539_643e-4, 8.884_229_160_468_493e-4),
            (20.0, 4.692_373_645_931_447e-5, 1.908_411_883_420_058e-4),
        ];
        for (opacity, probability_observed, log_observed) in rows {
            let probability_bound =
                eckart_probability_bound(opacity, 0.0, opacity, 0.0).expect("probability bound");
            let log_bound = eckart_log_bound(opacity, 0.0, opacity, 0.0).expect("log bound");
            assert!(
                !gt(probability_observed, probability_bound),
                "alpha {opacity} probability {probability_observed} exceeds {probability_bound}"
            );
            assert!(
                !gt(log_observed, log_bound),
                "alpha {opacity} log shift {log_observed} exceeds {log_bound}"
            );
        }
    }

    #[test]
    fn proton_orbits_lie_below_the_full_zero_point() {
        let run = proton_system(150.0).expect("proton 150");
        let ProtonRun {
            pes,
            rate,
            beta,
            masses,
            saddle,
        } = run;
        let gap = (rate.log_kappa - 1114.3970945222).abs();
        assert!(
            !gt(gap, rate.bar),
            "150 K leading gap {gap} bar {}",
            rate.bar
        );
        let refusal = continuum_threshold(
            pes,
            &rate,
            beta,
            &masses,
            &saddle,
            Entrance::Unimolecular,
            crate::spectral::ExternalMotion::None,
        )
        .expect("proton 150 refusal");
        assert!(
            matches!(refusal, ContinuumRefusal::BelowZeroPoint { .. }),
            "{refusal}"
        );

        let run = proton_system(100.0).expect("proton 100");
        let ProtonRun {
            pes,
            rate,
            beta,
            masses,
            saddle,
        } = run;
        let gap = (rate.log_kappa - 2150.6218435448).abs();
        assert!(
            !gt(gap, rate.bar),
            "100 K leading gap {gap} bar {}",
            rate.bar
        );
        let refusal = continuum_threshold(
            pes,
            &rate,
            beta,
            &masses,
            &saddle,
            Entrance::Unimolecular,
            crate::spectral::ExternalMotion::None,
        )
        .expect("proton 100 refusal");
        assert!(
            matches!(refusal, ContinuumRefusal::BelowZeroPoint { .. }),
            "{refusal}"
        );
    }

    /// Atoms on a line in three dimensions that a noisy spring pushes apart.
    struct NoisyPair;

    impl Pes for NoisyPair {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            _: u8,
        ) -> crate::pes::PesDeriv {
            let mut energy = Vec::with_capacity(n_geom);
            let mut gradient = Vec::with_capacity(n_geom * n_dof);
            for x in xs.chunks(n_dof) {
                let u = [x[3] - x[0], x[4] - x[1], x[5] - x[2]];
                let r = u.iter().map(|u| u * u).sum::<f64>().sqrt();
                energy.push(-0.5 * (r - 1.0).powi(2));
                let mut word = x.iter().fold(3u64, |word, x| {
                    (word.rotate_left(7) ^ x.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                });
                for dof in 0..6 {
                    word = (word ^ (word >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let noise = 1e-6 * ((word >> 11) as f64 / (1u64 << 52) as f64 - 1.0);
                    let slope = -(r - 1.0) * u[dof % 3] / r;
                    gradient.push(if dof < 3 { -slope } else { slope } + noise);
                }
            }
            crate::pes::PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }
    }

    #[test]
    fn a_noisy_free_molecule_passes_the_index_check_of_the_threshold() {
        use crate::spectral::ExternalMotion;
        // An orbit of two coordinates: the check of the orbit, which comes after
        // that of the index, refuses it.
        let run = proton_system(150.0).expect("proton 150");
        let refusal = |motion| {
            continuum_threshold(
                NoisyPair,
                &run.rate,
                run.beta,
                &[1.0; 6],
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                Entrance::Unimolecular,
                motion,
            )
            .expect_err("no orbit of this molecule")
            .to_string()
        };
        let free = refusal(ExternalMotion::Molecule { linear: true });
        assert!(free.contains("do not match the masses"), "{free}");
        let held = refusal(ExternalMotion::None);
        assert!(held.contains("unresolved_morse"), "{held}");
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_entrance_is_a_bimolecular_asymptote() {
        let _serial = crate::cbe::cbe_test_guard();
        // Regression pins: the recorded pre-CODATA outputs in
        // `cbe_rates_match_code_outputs`.
        for (temperature, pin) in [(150.0, 11.45022621209), (100.0, 28.543903951198)] {
            let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let mut pes = crate::cbe::CbePes::open_located().expect("libcbe");
            let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
            let mut saddle = Vec::with_capacity(bytes.len() / 8);
            for chunk in bytes.chunks_exact(8) {
                let bytes: [u8; 8] = chunk.try_into().expect("saddle sample");
                saddle.push(f64::from_le_bytes(bytes));
            }
            let masses = crate::cbe::masses();
            let energy = pes.evaluate(&saddle, 1, masses.len(), 0).energy[0];
            // The regression pins were recorded at the pre-CODATA Boltzmann constant.
            let temperature_2018 = crate::spectral::pre_codata_kelvin(temperature);
            let beta = 1.0 / (KB_DEFAULT * temperature_2018);
            let system = ColdSystem {
                masses: &masses,
                x_ts: &saddle,
                e_ts: energy,
                molecule: true,
                periodic: false,
            };
            let rate = crate::cold::cold_ln_kappa(&mut pes, &system, beta).expect("cold");
            let gap = (rate.log_kappa - pin).abs();
            assert!(
                gap <= crate::hill::LN_KAPPA_CERTIFICATION_BAR && !gt(gap, rate.bar),
                "{temperature} K leading gap {gap} bar {}",
                rate.bar
            );
            let refusal = continuum_threshold(
                pes,
                &rate,
                beta,
                &masses,
                &saddle,
                Entrance::Bimolecular,
                crate::spectral::ExternalMotion::Molecule { linear: false },
            )
            .expect("channel");
            assert!(
                matches!(refusal, ContinuumRefusal::Bimolecular),
                "{refusal}"
            );
        }
    }
}
