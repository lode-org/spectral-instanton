//! Shaped phase bases beyond a fixed linear chirp: WKB action-density chirps,
//! two-parameter Gauss–Newton spectral tail fits, cubic-phase + Mobius
//! asymmetric maps, and summed basis truncation diagnostics.
//!
//! An instanton bounce on the half period `θ = 2πτ/β ∈ [0, π]` (`u = cos θ ∈ [-1, 1]`)
//! is expanded in [`crate::chirp`] as `x(φ) = Σ_{k=0}^{K-1} c_k cos(kφ)` under the
//! monotone arcsinh phase map `θ ↦ φ`. In the ultrafast laser pulse-shaping and
//! quantum control literature, Taylor-expanded laser phase modulation for
//! ensemble quantum gates is studied in Debabrata Goswami, Phys. Rev. Lett. 88,
//! 177901 (2002), wave-packet recurrences under modulated
//! pulses are studied in D. Z. Goodson, D. Goswami, H. Rabitz, and W. S. Warren,
//! J. Chem. Phys. 112, 5081 (2000), and gradient ascent pulse engineering
//! on piecewise-constant NMR control amplitudes via forward/backward
//! propagator integration is introduced in N. Khaneja, T. Reiss, C. Kehlet,
//! T. Schulte-Herbrüggen, and S. J. Glaser, J. Magn. Reson. 172, 296 (2005).
//! None of those papers defines the half-period arcsinh cosine map in
//! [`crate::chirp`] or the two-parameter spectral-tail Gauss–Newton fit below.
//! That fit is [`SpectralTailJet`]. It is not the Khaneja propagator iteration.
//!
//! [`fit_basis_map`] selects one of three arcsinh maps. [`PulseBasis::LinearChirp`]
//! is [`chirp::fitted_map`]. The other two are opt-in. This module does not
//! enter the default cold path. It does not build the orbit-modulated recurrence
//! basis recorded as closed in `docs/measurements/orbit-modulated-basis.md`.
//!
//! 1. **WKB action-density chirp ([`PulseBasis::WkbChirp`], [`wkb_fitted_map`])**:
//!    along a classical Euclidean bounce `½ Σ_a m_a ẋ_a² = V(x(τ)) - E_turn`,
//!    the local WKB frequency `ω(τ) = √(2|V(x(τ)) - E_turn|/m)` is proportional
//!    to the mass-weighted speed `√ρ(τ)` with kinetic density
//!    `ρ(τ) = Σ_a m_a ẋ_a(τ)²`. For a kink `x(τ) = x₀ tanh((τ - τ*)/τ₀)`
//!    with complex poles at `τ - τ* = ±i(π/2)τ₀`, the first-order participation
//!    width `w₁ = (∫ρ dτ)² / ∫ρ² dτ = (35/18)τ₀ ≈ 1.944 τ₀` exceeds
//!    `(π/2)τ₀ ≈ 1.571 τ₀`, so for small `ωw` the kink pole at
//!    `Im θ = ω(π/2)τ₀` lies inside the arcsinh branch point `Im θ ≈ ωw₁`.
//!    Weighting by `ρ(τ)⁴` places the phase centre
//!    `τ*_WKB = ∫ρ⁴ τ dτ / ∫ρ⁴ dτ` on the barrier crossing (suppressing slow
//!    post-barrier relaxation on asymmetric surfaces such as CBE) and uses the
//!    geometric participation extrapolation `w_WKB = w₂² / w₁ ≈ 0.887 τ₀ < (π/2)τ₀`
//!    from `w₂ = (∫ρ² dτ)² / ∫ρ⁴ dτ = (1287/980)τ₀ ≈ 1.313 τ₀` to refit `(θ*, σ)`
//!    of [`ChirpMap`].
//!
//! 2. **Two-parameter spectral-tail Gauss–Newton fit ([`PulseBasis::OptimalControl`],
//!    [`optimal_control_map`])**: starting from [`wkb_fitted_map`], refits
//!    `(θ*, ln σ)` of [`ChirpMap`] by minimising the upper-half `H²(φ)`
//!    spectral truncation energy
//!    `J(θ*, ln σ) = ½ Σ_{k=K/2}^{K-1} k⁴ Σ_a m_a c̃_{k,a}(θ*, σ)²` on the
//!    Clenshaw–Curtis grid using the exact forward sensitivities `∂θ/∂θ*` and
//!    `∂θ/∂(ln σ)` (`2 × 2` Gauss–Newton and diagonal Cauchy steps, zero
//!    surface evaluations). The jet is [`SpectralTailJet`].
//!
//! In addition, [`NonlinearChirpMap`] and [`PulseGrid`] provide a standalone
//! four-parameter phase map combining the arcsinh carrier with an entire
//! cubic-phase dispersion `V_η(v) = (1 - η)v + ηv³` and an analytic Mobius
//! asymmetry `α ∈ (-1, 1)` in half-angle form.

use crate::chirp::{self, ChirpGrid, ChirpMap};
use gauss_jacobi_quad::MapPoint;
use crate::counter::CallCounter;
use crate::dct;
use crate::error::SiError;
use crate::pes::Pes;
use crate::spectral::{self, PI};

/// Basis family used to represent and adapt the cold instanton orbit.
///
/// [`PulseBasis::LinearChirp`] calls [`chirp::fitted_map`]. [`PulseBasis::WkbChirp`]
/// and [`PulseBasis::OptimalControl`] are separate fits. The cold solver does
/// not read this enum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PulseBasis {
    /// Fixed moment-fitted arcsinh linear chirp ([`chirp::fitted_map`]).
    #[default]
    LinearChirp,
    /// Opt-in WKB chirp refitting `(θ*, σ)` of [`ChirpMap`] from [`wkb_moments`].
    WkbChirp,
    /// Opt-in two-parameter Gauss–Newton / Cauchy fit of `(θ*, ln σ)` on the
    /// upper-half spectral truncation energy starting from [`wkb_fitted_map`].
    OptimalControl,
}

/// `sinhc h = sinh(h)/h` and `E` with `d sinhc/dh = h E`.
fn sinhc_pair(h: f64) -> Result<(f64, f64), SiError> {
    if !h.is_finite() {
        return Err(SiError::value(format!(
            "sinhc argument {h:.6e} is not finite"
        )));
    }
    let h2 = h * h;
    if !h2.is_finite() {
        return Err(SiError::value(format!(
            "sinhc squared argument {h2:.6e} overflowed"
        )));
    }
    let (value, slope) = rgsafemath_core::sinhc_pair_certified(h);
    if !value.is_finite() || !slope.is_finite() {
        return Err(SiError::runtime(
            "sinhc power series overflowed before settling",
        ));
    }
    Ok((value, slope))
}

/// `asinh(hi) - asinh(lo)` from the exact gap `hi - lo`, for `hi > 0`.
fn asinh_gap(hi: f64, lo: f64, gap: f64) -> f64 {
    let roots = (1.0 + hi * hi).sqrt() + (1.0 + lo * lo).sqrt();
    let bracket = 1.0 + (hi + lo) / roots;
    rgsafemath_core::ln1p_certified(
        gap * bracket * rgsafemath_core::exp_certified(-rgsafemath_core::asinh_certified(lo)),
    )
}

/// Nonlinear WKB cubic-phase + Mobius asymmetric chirp map `θ ↦ φ`.
///
/// With half-angle coordinates `q₊ = sin²(φ/2)`, `q₋ = cos²(φ/2)` and
/// `v = q₋ - q₊ = cos φ`:
///
/// 1. **Cubic-phase WKB dispersion** (`η ∈ [0, 1)`):
///    `V_η(v) = (1 - η)v + ηv³`, which factors in half-angle form as
///    `q₊^(1) = q₊(1 + 2η q₋ v)` and `q₋^(1) = q₋(1 - 2η q₊ v)` with
///    `q₊^(1) + q₋^(1) = 1`.
/// 2. **Asymmetric Mobius barrier warp** (`α ∈ (-1, 1)`):
///    `Q₊ = (1 - α)q₊^(1) / D`, `Q₋ = (1 + α)q₋^(1) / D` with
///    `D = (1 - α)q₊^(1) + (1 + α)q₋^(1) > 0` and `Q₊ + Q₋ = 1`.
/// 3. **Arcsinh carrier**:
///    `h± = ½(s₊ - s₋)Q±`, `1 ∓ u = 2σ cosh(s± ∓ h±) sinh(h±)`, and
///    `θ = 2 atan2(√(1 - u), √(1 + u))`.
///
/// When `η = 0` and `α = 0`, [`forward`](Self::forward) and
/// [`inverse`](Self::inverse) call [`ChirpMap`], including the endpoint
/// rounding that accepts `θ` within `2 ε π` of `0` and `π`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearChirpMap {
    /// Kink centre `θ* ∈ (0, π)`.
    pub theta_star: f64,
    /// Kink half-width in `u = cos θ`.
    pub sigma: f64,
    /// Cubic-phase WKB dispersion `η ∈ [0, 1)`.
    pub eta: f64,
    /// Reactant/product Mobius asymmetry `α ∈ (-1, 1)`.
    pub alpha: f64,
    s_plus: f64,
    s_minus: f64,
}

fn is_positive_finite(x: f64) -> bool {
    x.is_finite() && x.is_sign_positive() && x != 0.0
}

fn require_caller_finite(values: &[f64], what: &str) -> Result<(), SiError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value(format!("{what} is not finite")));
    }
    Ok(())
}

fn require_finite(values: &[f64], what: &str) -> Result<(), SiError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime(format!("{what} is not finite")));
    }
    Ok(())
}

fn checked_product(left: usize, right: usize, what: &str) -> Result<usize, SiError> {
    left.checked_mul(right)
        .ok_or_else(|| SiError::value(format!("{what} dimension overflowed")))
}

fn zeroed(elements: usize, what: &str) -> Result<Vec<f64>, SiError> {
    if elements
        .checked_mul(std::mem::size_of::<f64>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(SiError::value(format!("{what} dimension overflowed")));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| SiError::value(format!("{what} dimension overflowed")))?;
    out.resize(elements, 0.0);
    Ok(out)
}

/// Largest panel count whose index is an exact `f64`, matching [`ChirpGrid`].
const MAX_EXACT_INDEX: u128 = 1_u128 << f64::MANTISSA_DIGITS;

fn require_positive_masses(masses: &[f64]) -> Result<(), SiError> {
    if masses.is_empty() {
        return Err(SiError::value("pulse shaping needs at least one mass"));
    }
    for &mass in masses {
        if !(mass.is_finite() && mass > 0.0) {
            return Err(SiError::value(format!(
                "pulse mass {mass:.6e} is not finite and positive"
            )));
        }
    }
    Ok(())
}

impl NonlinearChirpMap {
    pub fn new(theta_star: f64, sigma: f64, eta: f64, alpha: f64) -> Result<Self, SiError> {
        if !(0.0..PI).contains(&theta_star) || theta_star == 0.0 {
            return Err(SiError::value(format!(
                "nonlinear chirp centre {theta_star:.6e} is not inside (0, π)"
            )));
        }
        if !is_positive_finite(sigma) {
            return Err(SiError::value(format!(
                "nonlinear chirp width {sigma:.6e} is not positive"
            )));
        }
        if !(0.0..1.0).contains(&eta) {
            return Err(SiError::value(format!(
                "nonlinear chirp dispersion {eta:.6e} is not inside [0, 1)"
            )));
        }
        if !(-1.0..1.0).contains(&alpha) || alpha == -1.0 {
            return Err(SiError::value(format!(
                "nonlinear chirp asymmetry {alpha:.6e} is not inside (-1, 1)"
            )));
        }
        let half = 0.5 * theta_star;
        let above = 2.0 * rgsafemath_core::sin_certified(half).powi(2) / sigma;
        let below = 2.0 * rgsafemath_core::cos_certified(half).powi(2) / sigma;
        if !(above.is_finite() && below.is_finite()) {
            return Err(SiError::runtime(
                "nonlinear chirp endpoint arguments are not finite",
            ));
        }
        let s_plus = rgsafemath_core::asinh_certified(above);
        let s_minus = -rgsafemath_core::asinh_certified(below);
        let span = s_plus - s_minus;
        if !(s_plus.is_finite() && s_minus.is_finite() && span.is_normal()) {
            return Err(SiError::runtime("nonlinear chirp span underflowed"));
        }
        let built = Self {
            theta_star,
            sigma,
            eta,
            alpha,
            s_plus,
            s_minus,
        };
        built.require_working_precision()?;
        Ok(built)
    }

    pub fn from_linear(map: ChirpMap) -> Result<Self, SiError> {
        Self::new(map.theta_star, map.sigma, 0.0, 0.0)
    }

    pub fn span(&self) -> f64 {
        self.s_plus - self.s_minus
    }

    /// Round-trip the endpoints and the midpoint. A subnormal span is refused
    /// earlier. A normal span whose image is not monotone at these nodes is
    /// not an invertible map at working precision. The slack is `1e-8` in
    /// `φ`, which covers the half-angle cancellation of the sample maps.
    fn require_working_precision(&self) -> Result<(), SiError> {
        for phi in [0.0, 0.5 * PI, PI] {
            let point = self.inverse(phi)?;
            let back = self.forward(point.theta)?;
            let gap = (back - phi).abs();
            if !point.g.is_normal() || !gap.is_finite() || gap > 1.0e-8 {
                return Err(SiError::runtime(
                    "nonlinear chirp map is not invertible to working precision",
                ));
            }
        }
        Ok(())
    }

    /// `θ`, `G = dθ/dφ`, and `dG/dφ` at `φ ∈ [0, π]` in half-angle form.
    pub fn inverse(&self, phi: f64) -> Result<MapPoint, SiError> {
        if self.eta == 0.0 && self.alpha == 0.0 {
            let linear = ChirpMap::new(self.theta_star, self.sigma)?;
            if !linear.span().is_normal() {
                return Err(SiError::runtime("nonlinear chirp span underflowed"));
            }
            return linear.inverse(phi);
        }
        if !phi.is_finite() || !(0.0..=PI).contains(&phi) {
            return Err(SiError::value(format!(
                "nonlinear chirp phase {phi:.6e} is not inside [0, π]"
            )));
        }
        let span = self.span();
        if !span.is_normal() {
            return Err(SiError::runtime("nonlinear chirp span underflowed"));
        }
        let q_plus = rgsafemath_core::sin_certified(0.5 * phi).powi(2);
        let q_minus = rgsafemath_core::cos_certified(0.5 * phi).powi(2);
        let v = q_minus - q_plus;
        let four_qp_qm = 4.0 * q_plus * q_minus;
        // Cubic-phase WKB factor: q_±^(1) = q_± c_±.
        let c_plus = 1.0 + 2.0 * self.eta * q_minus * v;
        let c_minus = 1.0 - 2.0 * self.eta * q_plus * v;
        let qp1 = q_plus * c_plus;
        let qm1 = q_minus * c_minus;
        let j_cubic = (1.0 - self.eta) * four_qp_qm + (1.0 + 2.0 * self.eta) * v * v;
        // Asymmetric Mobius factor: Q_± = (1 ∓ α) q_±^(1) / denom.
        let one_m_a = 1.0 - self.alpha;
        let one_p_a = 1.0 + self.alpha;
        let denom = one_m_a * qp1 + one_p_a * qm1;
        let w_plus = one_m_a * c_plus / denom;
        let w_minus = one_p_a * c_minus / denom;
        let big_q_plus = q_plus * w_plus;
        let big_q_minus = q_minus * w_minus;
        let j_mobius = (one_m_a * one_p_a) / (denom * denom);
        let j_warp = j_mobius * j_cubic;

        let h_plus = 0.5 * span * big_q_plus;
        let h_minus = 0.5 * span * big_q_minus;
        let s = self.s_plus - 2.0 * h_plus;
        let a_plus = self.s_plus - h_plus;
        let a_minus = self.s_minus + h_minus;
        let one_minus_u = 2.0
            * self.sigma
            * rgsafemath_core::cosh_certified(a_plus)
            * rgsafemath_core::sinh_certified(h_plus);
        let one_plus_u = 2.0
            * self.sigma
            * rgsafemath_core::cosh_certified(a_minus)
            * rgsafemath_core::sinh_certified(h_minus);
        let theta = 2.0 * rgsafemath_core::atan2_certified(one_minus_u.sqrt(), one_plus_u.sqrt());
        let (sc_plus, e_plus) = sinhc_pair(h_plus)?;
        let (sc_minus, e_minus) = sinhc_pair(h_minus)?;
        let product = rgsafemath_core::cosh_certified(a_plus)
            * sc_plus
            * w_plus
            * rgsafemath_core::cosh_certified(a_minus)
            * sc_minus
            * w_minus;
        let g = rgsafemath_core::cosh_certified(s) * j_warp / product.sqrt();

        let sin_phi = rgsafemath_core::sin_certified(phi);
        // Derivatives with respect to q₊ (where dq₊/dφ = ½ sin φ, dq₋/dq₊ = -1, dv/dq₊ = -2).
        let dc_plus_dqp = -2.0 * self.eta * (1.0 + 2.0 * v);
        let dc_minus_dqp = 2.0 * self.eta * (1.0 - 2.0 * v);
        let dj_cubic_dqp = -12.0 * self.eta * v;
        let ddenom_dqp = -2.0 * self.alpha * j_cubic;
        let dlog_j_dqp = dj_cubic_dqp / j_cubic - 2.0 * ddenom_dqp / denom;
        let dlog_wp_dqp = dc_plus_dqp / c_plus - ddenom_dqp / denom;
        let dlog_wm_dqp = dc_minus_dqp / c_minus - ddenom_dqp / denom;

        let dqp_dphi = 0.5 * sin_phi;
        let dh_plus = 0.25 * span * j_warp * sin_phi;
        let dh_minus = -dh_plus;
        let ds = -2.0 * dh_plus;
        let dlog_carrier = rgsafemath_core::tanh_certified(s) * ds
            - 0.5
                * ((h_plus * e_plus / sc_plus - rgsafemath_core::tanh_certified(a_plus)) * dh_plus
                    + (h_minus * e_minus / sc_minus + rgsafemath_core::tanh_certified(a_minus))
                        * dh_minus);
        let dlog_warp = (dlog_j_dqp - 0.5 * (dlog_wp_dqp + dlog_wm_dqp)) * dqp_dphi;
        let g_phi = g * (dlog_carrier + dlog_warp);
        if !theta.is_finite() || !is_positive_finite(g) || !g_phi.is_finite() {
            return Err(SiError::runtime(
                "nonlinear chirp inverse map produced a non-finite point",
            ));
        }
        Ok(MapPoint { theta, g, g_phi })
    }

    /// Exact closed-form forward map `φ(θ)` via half-angle Mobius + hyperbolic Cardano.
    pub fn forward(&self, theta: f64) -> Result<f64, SiError> {
        if self.eta == 0.0 && self.alpha == 0.0 {
            let linear = ChirpMap::new(self.theta_star, self.sigma)?;
            if !linear.span().is_normal() {
                return Err(SiError::runtime("nonlinear chirp span underflowed"));
            }
            return linear.forward(theta);
        }
        if !theta.is_finite() || !(0.0..=PI).contains(&theta) {
            return Err(SiError::value(format!(
                "nonlinear chirp angle {theta:.6e} is not inside [0, π]"
            )));
        }
        if !is_positive_finite(self.sigma) {
            return Err(SiError::value(format!(
                "nonlinear chirp width {:.6e} is not positive",
                self.sigma
            )));
        }
        if !self.span().is_normal() {
            return Err(SiError::runtime("nonlinear chirp span underflowed"));
        }
        let above = 2.0 * rgsafemath_core::sin_certified(0.5 * theta).powi(2) / self.sigma;
        let below = 2.0 * rgsafemath_core::cos_certified(0.5 * theta).powi(2) / self.sigma;
        let a = rgsafemath_core::sinh_certified(self.s_plus);
        let c = -rgsafemath_core::sinh_certified(self.s_minus);
        let b = a - above;
        let upper = asinh_gap(a, b, above);
        let lower = asinh_gap(c, -b, below);
        let total = upper + lower;
        if !is_positive_finite(total) {
            return Err(SiError::runtime(
                "nonlinear chirp forward map total span is not positive and finite",
            ));
        }
        // Normalize Q₊, Q₋ with Q₊ + Q₋ = 1.
        let big_q_plus = upper / total;
        let big_q_minus = lower / total;
        // Invert Mobius asymmetry: q_±^(1) = (1 ± α) Q_± / ((1 + α) Q₊ + (1 - α) Q₋).
        let one_p_a = 1.0 + self.alpha;
        let one_m_a = 1.0 - self.alpha;
        let inv_denom = one_p_a * big_q_plus + one_m_a * big_q_minus;
        if !is_positive_finite(inv_denom) {
            return Err(SiError::runtime(
                "nonlinear chirp forward map Mobius denominator is not positive and finite",
            ));
        }
        let qp1 = one_p_a * big_q_plus / inv_denom;
        let qm1 = one_m_a * big_q_minus / inv_denom;
        if self.eta == 0.0 {
            let phi = 2.0 * rgsafemath_core::atan2_certified(qp1.sqrt(), qm1.sqrt());
            if !phi.is_finite() {
                return Err(SiError::runtime(
                    "nonlinear chirp forward map produced a non-finite phase",
                ));
            }
            return Ok(phi);
        }
        // Invert depressed cubic η v³ + (1 - η) v = V = qm1 - qp1 by hyperbolic Cardano,
        // then recover q₊, q₋ from 1 ∓ V = (1 ∓ v)(1 ± η v (1 ± v)) without cancellation.
        let big_v = qm1 - qp1;
        let one_m_eta = 1.0 - self.eta;
        if !is_positive_finite(self.eta) || !is_positive_finite(one_m_eta) {
            return Err(SiError::value(format!(
                "nonlinear chirp dispersion {:.6e} is not inside (0, 1)",
                self.eta
            )));
        }
        let scale = (4.0 * one_m_eta / (3.0 * self.eta)).sqrt();
        let arg = big_v * (27.0 * self.eta / (4.0 * one_m_eta.powi(3))).sqrt();
        let v =
            scale * rgsafemath_core::sinh_certified(rgsafemath_core::asinh_certified(arg) / 3.0);
        let factor_plus = 1.0 + self.eta * v * (1.0 + v);
        let factor_minus = 1.0 - self.eta * v * (1.0 - v);
        if !is_positive_finite(factor_plus) || !is_positive_finite(factor_minus) {
            return Err(SiError::runtime(
                "nonlinear chirp forward map cubic factors are not positive and finite",
            ));
        }
        let q_plus = qp1 / factor_plus;
        let q_minus = qm1 / factor_minus;
        let phi = 2.0 * rgsafemath_core::atan2_certified(q_plus.sqrt(), q_minus.sqrt());
        if !phi.is_finite() {
            return Err(SiError::runtime(
                "nonlinear chirp forward map produced a non-finite phase",
            ));
        }
        Ok(phi)
    }
}

/// Clenshaw–Curtis nodes in `φ` for [`NonlinearChirpMap`].
#[derive(Debug, Clone)]
pub struct PulseGrid {
    pub m: usize,
    pub beta: f64,
    pub map: NonlinearChirpMap,
    pub phi: Vec<f64>,
    pub tau: Vec<f64>,
    /// `φ̇ = dφ/dτ`.
    pub rate: Vec<f64>,
    /// `π/m`, halved at both ends.
    pub weights: Vec<f64>,
}

impl PulseGrid {
    pub fn new(map: NonlinearChirpMap, beta: f64, m: usize) -> Result<Self, SiError> {
        if m < 2 {
            return Err(SiError::value("the pulse grid needs two panels"));
        }
        if m as u128 > MAX_EXACT_INDEX {
            return Err(SiError::value(
                "the pulse grid node count is not an exact floating-point index",
            ));
        }
        let nodes = m
            .checked_add(1)
            .ok_or_else(|| SiError::value("the pulse grid node count overflowed"))?;
        if !is_positive_finite(beta) {
            return Err(SiError::value("the pulse grid needs a positive period"));
        }
        if map.eta == 0.0 && map.alpha == 0.0 {
            let linear = ChirpMap::new(map.theta_star, map.sigma)?;
            let grid = ChirpGrid::new(linear, beta, m)?;
            return Ok(Self {
                m: grid.m,
                beta: grid.beta,
                map,
                phi: grid.phi,
                tau: grid.tau,
                rate: grid.rate,
                weights: grid.weights,
            });
        }
        let omega = 2.0 * PI / beta;
        let mut phi = zeroed(nodes, "the pulse grid")?;
        let mut tau = zeroed(nodes, "the pulse grid")?;
        let mut rate = zeroed(nodes, "the pulse grid")?;
        let mut weights = zeroed(nodes, "the pulse grid")?;
        let panel = PI / m as f64;
        for value in &mut weights {
            *value = panel;
        }
        weights[0] *= 0.5;
        weights[m] *= 0.5;
        for t in 0..=m {
            let p = PI * t as f64 / m as f64;
            let point = map.inverse(p)?;
            let r = omega / point.g;
            let time = point.theta / omega;
            if !is_positive_finite(r) || !time.is_finite() {
                return Err(SiError::runtime(
                    "the pulse grid produced a non-finite node",
                ));
            }
            phi[t] = p;
            tau[t] = time;
            rate[t] = r;
        }
        require_finite(&weights, "the pulse grid weights")?;
        Ok(Self {
            m,
            beta,
            map,
            phi,
            tau,
            rate,
            weights,
        })
    }

    pub fn nodes(&self) -> usize {
        self.m + 1
    }
}

/// `∂S_kin/∂c` on [`PulseGrid`].
pub fn kinetic_gradient(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &PulseGrid,
) -> Result<Vec<f64>, SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "pulse kinetic coefficients")?;
    let d = masses.len();
    let extent = checked_product(k_count, d, "pulse kinetic")?;
    if coeff.len() != extent {
        return Err(SiError::value(
            "pulse kinetic coefficients do not match the basis",
        ));
    }
    let xphi = chirp::phi_derivative(coeff, k_count, d, grid.m)?;
    require_finite(&xphi, "the pulse phase derivative")?;
    let mut samples = vec![0.0; grid.nodes() * d];
    for t in 0..grid.nodes() {
        for a in 0..d {
            samples[t * d + a] = masses[a] * grid.rate[t] * xphi[t * d + a];
        }
    }
    require_finite(&samples, "the pulse kinetic samples")?;
    let mut out = dct::dst_project(&samples, grid.m, k_count, d, 2.0 * PI)?;
    for k in 0..k_count {
        for a in 0..d {
            out[k * d + a] *= -(k as f64);
        }
    }
    require_finite(&out, "the pulse kinetic gradient")?;
    Ok(out)
}

fn potential_projection(
    samples: &[f64],
    k_count: usize,
    d: usize,
    grid: &PulseGrid,
) -> Result<Vec<f64>, SiError> {
    require_finite(samples, "the pulse potential samples")?;
    let mut scaled = samples.to_vec();
    for t in 0..grid.nodes() {
        if !is_positive_finite(grid.rate[t]) {
            return Err(SiError::runtime(
                "the pulse grid phase rate is not positive and finite",
            ));
        }
        for a in 0..d {
            scaled[t * d + a] /= grid.rate[t];
        }
    }
    let out = dct::cc_project(&scaled, grid.m, k_count, d, 2.0 * PI)?;
    require_finite(&out, "the pulse potential projection")?;
    Ok(out)
}

/// Action, residual, and path on [`PulseGrid`].
pub fn evaluate<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &PulseGrid,
    e_ts: f64,
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<chirp::ChirpEval, SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "pulse action coefficients")?;
    if !e_ts.is_finite() {
        return Err(SiError::value(format!(
            "pulse barrier energy {e_ts:.6e} is not finite"
        )));
    }
    let d = masses.len();
    let extent = checked_product(k_count, d, "pulse action")?;
    if coeff.len() != extent {
        return Err(SiError::value(
            "pulse action coefficients do not match the basis",
        ));
    }
    let nodes = grid.nodes();
    let path = dct::cc_synthesize(coeff, k_count, d, grid.m)?;
    require_finite(&path, "the pulse path")?;
    let got = pes.evaluate(&path, nodes, d, 1);
    counter.add(nodes, 1);
    let gradient = got
        .gradient
        .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
    if got.energy.len() != nodes || gradient.len() != nodes * d {
        return Err(SiError::value(
            "the surface batch does not match the pulse grid",
        ));
    }
    require_finite(&got.energy, "the pulse surface energy")?;
    require_finite(&gradient, "the pulse surface gradient")?;
    let pot = potential_projection(&gradient, k_count, d, grid)?;
    let kin = kinetic_gradient(coeff, k_count, masses, grid)?;
    let xphi = chirp::phi_derivative(coeff, k_count, d, grid.m)?;
    let mut action = 0.0;
    let mut b_int = 0.0;
    let mut priced = crate::bound::ActionBound::new();
    for t in 0..nodes {
        let mut density = 0.0;
        let mut wide_density = crate::bound::Density::zero();
        for a in 0..d {
            let sample = xphi[t * d + a];
            density += masses[a] * sample * sample;
            let _ = wide_density.include(masses[a], sample);
        }
        let w = 2.0 * grid.weights[t];
        b_int += w * density * grid.rate[t];
        action += w * (0.5 * density * grid.rate[t] + (got.energy[t] - e_ts) / grid.rate[t]);
        let _ = priced.include_node(&wide_density, got.energy[t], e_ts, w, grid.rate[t]);
    }
    if !action.is_finite() || !b_int.is_finite() {
        return Err(SiError::runtime("the pulse-shaped action is not finite"));
    }
    // The pulse sum uses the chirp action enclosure. A non-finite action
    // refuses here, so the returned width stays finite.
    let action_width = priced.error(action)?;
    let mut residual = pot.clone();
    let mut residual_log_beta = pot;
    for i in 0..residual.len() {
        residual[i] += kin[i];
        residual_log_beta[i] -= kin[i];
    }
    require_finite(&residual, "the pulse residual")?;
    require_finite(&residual_log_beta, "the pulse beta residual")?;
    Ok(chirp::ChirpEval {
        residual,
        residual_log_beta,
        action,
        b_int,
        path,
        gradient,
        action_width,
    })
}

/// `J v` on [`PulseGrid`], one directional product per node.
pub fn jacobian_matvec<P: Pes>(
    path: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &PulseGrid,
    v: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<Vec<f64>, SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(path, "the pulse Jacobian path")?;
    require_caller_finite(v, "the pulse Jacobian direction")?;
    let d = masses.len();
    let extent = checked_product(k_count, d, "pulse Jacobian")?;
    let nodes = grid.nodes();
    let path_extent = checked_product(nodes, d, "pulse Jacobian")?;
    if v.len() != extent || path.len() != path_extent {
        return Err(SiError::value("pulse Jacobian dimensions"));
    }
    let dx = dct::cc_synthesize(v, k_count, d, grid.m)?;
    require_finite(&dx, "the pulse Jacobian displacement")?;
    let mut hv = zeroed(path_extent, "pulse Jacobian")?;
    for t in 0..nodes {
        let product = pes.product(&path[t * d..(t + 1) * d], &dx[t * d..(t + 1) * d])?;
        if product.len() != d {
            return Err(SiError::value("directional product length"));
        }
        require_finite(&product, "the pulse directional product")?;
        hv[t * d..(t + 1) * d].copy_from_slice(&product);
    }
    counter.hessian += nodes as u64;
    let mut out = potential_projection(&hv, k_count, d, grid)?;
    let kin = kinetic_gradient(v, k_count, masses, grid)?;
    for i in 0..out.len() {
        out[i] += kin[i];
    }
    require_finite(&out, "the pulse Jacobian product")?;
    Ok(out)
}

/// Kinetic and potential Gram matrices on [`PulseGrid`].
pub fn gram_matrices(k_count: usize, grid: &PulseGrid) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let n = checked_product(k_count, k_count, "pulse Gram")?;
    let mut kin = zeroed(n, "pulse Gram")?;
    let mut pot = zeroed(n, "pulse Gram")?;
    for t in 0..grid.nodes() {
        let w = 2.0 * grid.weights[t];
        let p = grid.phi[t];
        for k in 0..k_count {
            let sk = k as f64 * rgsafemath_core::sin_certified(k as f64 * p);
            let ck = rgsafemath_core::cos_certified(k as f64 * p);
            for l in 0..k_count {
                let sl = l as f64 * rgsafemath_core::sin_certified(l as f64 * p);
                let cl = rgsafemath_core::cos_certified(l as f64 * p);
                kin[k * k_count + l] += w * sk * sl * grid.rate[t];
                if !is_positive_finite(grid.rate[t]) {
                    return Err(SiError::runtime(
                        "the pulse grid phase rate is not positive and finite",
                    ));
                }
                pot[k * k_count + l] += w * ck * cl / grid.rate[t];
            }
        }
    }
    require_finite(&kin, "the pulse kinetic Gram matrix")?;
    require_finite(&pot, "the pulse potential Gram matrix")?;
    Ok((kin, pot))
}

/// Re-expand `coeff` from `from` onto `to` without calling the surface.
pub fn reproject_nonlinear(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    from: &NonlinearChirpMap,
    to: &PulseGrid,
) -> Result<Vec<f64>, SiError> {
    let mut old_phi = Vec::with_capacity(to.nodes());
    for t in 0..to.nodes() {
        let point = to.map.inverse(to.phi[t])?;
        old_phi.push(from.forward(point.theta)?);
    }
    let extent = checked_product(k_count, d, "nonlinear reprojection")?;
    if d == 0 || coeff.len() != extent {
        return Err(SiError::value("nonlinear reprojection dimensions"));
    }
    require_caller_finite(coeff, "nonlinear reprojection coefficients")?;
    require_finite(&old_phi, "nonlinear reprojection phases")?;
    let samples = spectral::cosine_at(coeff, k_count, d, &old_phi);
    require_finite(&samples, "nonlinear reprojection samples")?;
    let out = chirp::cosine_coefficients(&samples, k_count, d, to.m)?;
    require_finite(&out, "the re-expanded nonlinear coefficients")?;
    Ok(out)
}

/// Higher-order WKB action-density moments `(τ*_WKB, w_WKB)`:
/// `τ*_WKB = ∫ ρ⁴ τ dτ / ∫ ρ⁴ dτ` and `w_WKB = w₂² / w₁`, the geometric
/// extrapolation of the `ρ` participation width `w₁ = (∫ ρ dτ)² / ∫ ρ² dτ`
/// and the `ρ²` participation width `w₂ = (∫ ρ² dτ)² / ∫ ρ⁴ dτ`, where
/// `ρ(τ) = Σ_a m_a ẋ_a(τ)² = 2(V(x(τ)) - E_turn)`.
pub fn wkb_moments(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<(f64, f64), SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "WKB coefficients")?;
    let d = masses.len();
    let extent = checked_product(k_count, d, "WKB")?;
    if coeff.len() != extent {
        return Err(SiError::value("WKB coefficients do not match the basis"));
    }
    let xphi = chirp::phi_derivative(coeff, k_count, d, grid.m)?;
    let mut m1_0 = 0.0;
    let mut m2_0 = 0.0;
    let mut m4_0 = 0.0;
    let mut m4_1 = 0.0;
    for t in 0..grid.nodes() {
        let mut density = 0.0;
        for a in 0..d {
            density += masses[a] * xphi[t * d + a] * xphi[t * d + a];
        }
        let rho = density * grid.rate[t] * grid.rate[t];
        let rho2 = rho * rho;
        let rho4 = rho2 * rho2;
        let dtau = grid.weights[t] / grid.rate[t];
        m1_0 += rho * dtau;
        m2_0 += rho2 * dtau;
        m4_0 += rho4 * dtau;
        m4_1 += rho4 * grid.tau[t] * dtau;
    }
    if !is_positive_finite(m1_0) || !is_positive_finite(m2_0) || !is_positive_finite(m4_0) {
        return Err(SiError::runtime(
            "the orbit has no WKB action density to place the pulse",
        ));
    }
    let w1 = m1_0 * m1_0 / m2_0;
    let w2 = m2_0 * m2_0 / m4_0;
    let centre = m4_1 / m4_0;
    let width = w2 * w2 / w1;
    if !(centre.is_finite() && is_positive_finite(width)) {
        return Err(SiError::runtime("the WKB centre or width is not finite"));
    }
    Ok((centre, width))
}

/// WKB chirp map whose phase centre and width follow [`wkb_moments`].
pub fn wkb_fitted_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<ChirpMap, SiError> {
    let (centre, width) = wkb_moments(coeff, k_count, masses, grid)?;
    let omega = 2.0 * PI / grid.beta;
    let theta_star = omega * centre;
    let sigma =
        rgsafemath_core::sin_certified(theta_star) * rgsafemath_core::sin_certified(omega * width);
    if !(theta_star.is_finite() && sigma.is_finite()) {
        return Err(SiError::runtime("the WKB chirp parameters are not finite"));
    }
    ChirpMap::new(theta_star, sigma)
}

/// Objective, forward-sensitivity gradient, and `2 × 2` Gauss–Newton matrix of
/// the upper-half spectral truncation functional `J(θ*, ln σ)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralTailJet {
    pub objective: f64,
    pub gradient: [f64; 2],
    pub gauss_newton: [[f64; 2]; 2],
}

/// Exact discrete objective `J(θ*, ln σ) = ½ Σ_{k=K/2}^{K-1} k⁴ Σ_a m_a c̃_{k,a}²`,
/// its forward-sensitivity gradient `∇J = (∂J/∂θ*, ∂J/∂(ln σ))`, and its `2 × 2`
/// Gauss–Newton matrix `G_{ij} = Σ_{k=K/2}^{K-1} k⁴ Σ_a m_a (∂c̃/∂α_i)(∂c̃/∂α_j)`
/// on the Clenshaw–Curtis grid, with zero surface calls.
pub fn spectral_tail_jet(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    from: &ChirpGrid,
    candidate: ChirpMap,
) -> Result<SpectralTailJet, SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "spectral-tail coefficients")?;
    let d = masses.len();
    let extent = checked_product(k_count, d, "spectral-tail")?;
    if k_count < 4 || coeff.len() != extent {
        return Err(SiError::value("spectral-tail pulse-shaping dimensions"));
    }
    let cut = k_count / 2;
    let m = from.m;
    let g_cand = ChirpGrid::new(candidate, from.beta, m)?;
    let nodes = g_cand.nodes();
    let mut old_phi = Vec::with_capacity(nodes);
    let mut dtheta_dth = vec![0.0; nodes];
    let mut dtheta_dls = vec![0.0; nodes];
    let half_ts = 0.5 * candidate.theta_star;
    let sp = rgsafemath_core::asinh_certified(
        2.0 * rgsafemath_core::sin_certified(half_ts).powi(2) / candidate.sigma,
    );
    let sm = -rgsafemath_core::asinh_certified(
        2.0 * rgsafemath_core::cos_certified(half_ts).powi(2) / candidate.sigma,
    );
    let span = sp - sm;
    if !(sp.is_finite() && sm.is_finite() && is_positive_finite(span)) {
        return Err(SiError::runtime(
            "the spectral-tail candidate map span is not finite and positive",
        ));
    }
    let sin_ts = rgsafemath_core::sin_certified(candidate.theta_star);
    if !sin_ts.is_finite() {
        return Err(SiError::runtime(
            "the spectral-tail candidate centre sine is not finite",
        ));
    }
    for t in 0..nodes {
        let phi = g_cand.phi[t];
        let pt = candidate.inverse(phi)?;
        let ph_old = from.map.forward(pt.theta)?;
        old_phi.push(ph_old);
        if t > 0 && t < m {
            let qp = rgsafemath_core::sin_certified(0.5 * phi).powi(2);
            let qm = rgsafemath_core::cos_certified(0.5 * phi).powi(2);
            let s = sp - span * qp;
            let sin_th = rgsafemath_core::sin_certified(pt.theta);
            if !is_positive_finite(sin_th) {
                return Err(SiError::runtime(
                    "interior pulse-shaping node has a non-positive sine",
                ));
            }
            dtheta_dth[t] = (sin_ts / sin_th)
                * (1.0
                    - rgsafemath_core::cosh_certified(s)
                        * (qm / rgsafemath_core::cosh_certified(sp)
                            + qp / rgsafemath_core::cosh_certified(sm)));
            dtheta_dls[t] = -(candidate.sigma / sin_th)
                * (rgsafemath_core::sinh_certified(s)
                    - rgsafemath_core::cosh_certified(s)
                        * (qm * rgsafemath_core::tanh_certified(sp)
                            + qp * rgsafemath_core::tanh_certified(sm)));
            if !dtheta_dth[t].is_finite() || !dtheta_dls[t].is_finite() {
                return Err(SiError::runtime(
                    "the spectral-tail forward sensitivity is not finite",
                ));
            }
        }
    }
    require_finite(&old_phi, "the spectral-tail source phases")?;
    let x_nodes = spectral::cosine_at(coeff, k_count, d, &old_phi);
    require_finite(&x_nodes, "the spectral-tail resampled orbit")?;
    let c_cand = chirp::cosine_coefficients(&x_nodes, k_count, d, m)?;
    require_finite(&c_cand, "the spectral-tail candidate coefficients")?;
    let mut sine = zeroed(extent, "spectral-tail")?;
    for k in 1..k_count {
        for a in 0..d {
            sine[k * d + a] = -(k as f64) * coeff[k * d + a];
        }
    }
    let node_extent = checked_product(nodes, d, "spectral-tail")?;
    let mut s_th = zeroed(node_extent, "spectral-tail")?;
    let mut s_ls = zeroed(node_extent, "spectral-tail")?;
    for t in 1..m {
        let g_old = from.map.inverse(old_phi[t])?.g;
        if !is_positive_finite(g_old) {
            return Err(SiError::runtime(
                "the spectral-tail source map slope is not positive and finite",
            ));
        }
        let ph = old_phi[t];
        for a in 0..d {
            let mut dx_dphi = 0.0;
            for k in 1..k_count {
                dx_dphi += sine[k * d + a] * rgsafemath_core::sin_certified(k as f64 * ph);
            }
            let dx_dtheta = dx_dphi / g_old;
            s_th[t * d + a] = dx_dtheta * dtheta_dth[t];
            s_ls[t * d + a] = dx_dtheta * dtheta_dls[t];
        }
    }
    require_finite(&s_th, "the spectral-tail centre sensitivity")?;
    require_finite(&s_ls, "the spectral-tail width sensitivity")?;
    let dc_dth = chirp::cosine_coefficients(&s_th, k_count, d, m)?;
    let dc_dls = chirp::cosine_coefficients(&s_ls, k_count, d, m)?;
    require_finite(&dc_dth, "the spectral-tail centre coefficient sensitivity")?;
    require_finite(&dc_dls, "the spectral-tail width coefficient sensitivity")?;
    let mut obj = 0.0_f64;
    let mut grad = [0.0_f64; 2];
    let mut hess = [[0.0_f64; 2]; 2];
    for k in cut..k_count {
        let w = (k as f64).powi(4);
        for a in 0..d {
            let wt = w * masses[a];
            let ck = c_cand[k * d + a];
            let j0 = dc_dth[k * d + a];
            let j1 = dc_dls[k * d + a];
            obj += 0.5 * wt * ck * ck;
            grad[0] += wt * ck * j0;
            grad[1] += wt * ck * j1;
            hess[0][0] += wt * j0 * j0;
            hess[0][1] += wt * j0 * j1;
            hess[1][0] += wt * j1 * j0;
            hess[1][1] += wt * j1 * j1;
        }
    }
    if !obj.is_finite()
        || !grad[0].is_finite()
        || !grad[1].is_finite()
        || !hess[0][0].is_finite()
        || !hess[0][1].is_finite()
        || !hess[1][0].is_finite()
        || !hess[1][1].is_finite()
    {
        return Err(SiError::runtime(
            "the spectral-tail objective or sensitivity jet is not finite",
        ));
    }
    Ok(SpectralTailJet {
        objective: obj,
        gradient: grad,
        gauss_newton: hess,
    })
}

/// One damped `(θ*, ln σ)` step that stays a normal positive [`ChirpMap`].
/// A subnormal width, an overflowing exponential, or a centre outside `(0, π)`
/// is not a candidate; the caller keeps damping.
fn spectral_tail_candidate(
    theta_star: f64,
    sigma: f64,
    damp: f64,
    dir: [f64; 2],
) -> Option<ChirpMap> {
    let step_theta = damp * dir[0];
    let step_log = damp * dir[1];
    if !(step_theta.is_finite() && step_log.is_finite() && sigma.is_normal()) {
        return None;
    }
    let new_th = theta_star + step_theta;
    let new_sig = rgsafemath_core::exp_certified(rgsafemath_core::ln_certified(sigma) + step_log);
    if !(new_th.is_finite() && (0.0..PI).contains(&new_th) && new_sig.is_normal()) {
        return None;
    }
    ChirpMap::new(new_th, new_sig).ok()
}

/// Two-parameter spectral fit obtained by scale-invariant Gauss–Newton / Cauchy
/// steps on [`spectral_tail_jet`] starting from [`wkb_fitted_map`].
pub fn optimal_control_map(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    from: &ChirpGrid,
) -> Result<ChirpMap, SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "optimal-control coefficients")?;
    let extent = checked_product(k_count, masses.len(), "optimal control")?;
    if k_count < 4 || coeff.len() != extent {
        return Err(SiError::value("optimal control pulse-shaping dimensions"));
    }
    let mut best_map = wkb_fitted_map(coeff, k_count, masses, from)?;
    let mut jet = spectral_tail_jet(coeff, k_count, masses, from, best_map)?;
    for _iter in 0..6 {
        let grad = jet.gradient;
        let hess = jet.gauss_newton;
        let trace = hess[0][0] + hess[1][1];
        if !trace.is_finite() || trace < 0.0 {
            return Err(SiError::runtime(
                "the spectral-tail Gauss-Newton trace is not finite and non-negative",
            ));
        }
        if trace == 0.0 {
            break;
        }
        let det = hess[0][0] * hess[1][1] - hess[0][1] * hess[1][0];
        let det_bound = (2.0 * f64::EPSILON * trace).powi(2);
        if !(det.is_finite() && det_bound.is_finite()) {
            return Err(SiError::runtime(
                "the spectral-tail Gauss-Newton determinant is not finite",
            ));
        }
        let mut directions: Vec<[f64; 2]> = Vec::with_capacity(2);
        if det > det_bound {
            let gn = [
                -(hess[1][1] * grad[0] - hess[0][1] * grad[1]) / det,
                -(-hess[1][0] * grad[0] + hess[0][0] * grad[1]) / det,
            ];
            if !(gn[0].is_finite() && gn[1].is_finite()) {
                return Err(SiError::runtime(
                    "the spectral-tail Gauss-Newton step is not finite",
                ));
            }
            if grad[0] * gn[0] + grad[1] * gn[1] < 0.0 {
                directions.push(gn);
            }
        }
        // Parameter-free diagonal Cauchy step in the Gauss–Newton metric.
        let d0 = if hess[0][0] > 0.0 {
            -grad[0] / hess[0][0]
        } else {
            0.0
        };
        let d1 = if hess[1][1] > 0.0 {
            -grad[1] / hess[1][1]
        } else {
            0.0
        };
        let gd = grad[0] * d0 + grad[1] * d1;
        let dhd =
            d0 * (hess[0][0] * d0 + hess[0][1] * d1) + d1 * (hess[1][0] * d0 + hess[1][1] * d1);
        if gd < 0.0 && dhd > 0.0 {
            let alpha_c = -gd / dhd;
            let step = [alpha_c * d0, alpha_c * d1];
            if !(alpha_c.is_finite() && step[0].is_finite() && step[1].is_finite()) {
                return Err(SiError::runtime(
                    "the spectral-tail Cauchy step is not finite",
                ));
            }
            directions.push(step);
        }
        let mut improved = false;
        'search: for dir in &directions {
            for damp in [1.0, 0.5, 0.25, 0.125] {
                let Some(cand) =
                    spectral_tail_candidate(best_map.theta_star, best_map.sigma, damp, *dir)
                else {
                    continue;
                };
                let next_jet = spectral_tail_jet(coeff, k_count, masses, from, cand)?;
                if next_jet.objective < jet.objective {
                    best_map = cand;
                    jet = next_jet;
                    improved = true;
                    break 'search;
                }
            }
        }
        if !improved {
            break;
        }
    }
    Ok(best_map)
}

/// Fit the phase map for `basis` to the orbit `coeff` on `grid`.
pub fn fit_basis_map(
    basis: PulseBasis,
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
) -> Result<ChirpMap, SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "pulse basis coefficients")?;
    let extent = checked_product(k_count, masses.len(), "pulse basis")?;
    if k_count == 0 || coeff.len() != extent {
        return Err(SiError::value(
            "pulse basis coefficients do not match the basis",
        ));
    }
    match basis {
        PulseBasis::LinearChirp => chirp::fitted_map(coeff, k_count, masses, grid),
        PulseBasis::WkbChirp => wkb_fitted_map(coeff, k_count, masses, grid),
        PulseBasis::OptimalControl => optimal_control_map(coeff, k_count, masses, grid),
    }
}

/// Highest-mode mass-weighted kinetic residual `‖M^{-1/2} (∇S_kin)_{K-1}‖_∞`
/// of `coeff` when re-expanded onto `map` at `k_count` modes.
pub fn terminal_mode_residual(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    from: &ChirpGrid,
    map: ChirpMap,
) -> Result<(ChirpGrid, Vec<f64>, f64), SiError> {
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "terminal-mode coefficients")?;
    let d = masses.len();
    let extent = checked_product(k_count, d, "terminal-mode")?;
    if k_count == 0 || coeff.len() != extent {
        return Err(SiError::value("terminal-mode dimensions"));
    }
    let grid = ChirpGrid::new(map, from.beta, from.m)?;
    let re_coeff = chirp::reproject(coeff, k_count, d, &from.map, &grid)?;
    require_finite(&re_coeff, "the re-expanded terminal coefficients")?;
    let kin = chirp::kinetic_gradient(&re_coeff, k_count, masses, &grid)?;
    require_finite(&kin, "the terminal kinetic gradient")?;
    let last = k_count - 1;
    let mut last_mode = 0.0_f64;
    for a in 0..d {
        let candidate = (kin[last * d + a] / masses[a].sqrt()).abs();
        if !candidate.is_finite() {
            return Err(SiError::runtime(
                "terminal mode kinetic residual is not finite",
            ));
        }
        if candidate > last_mode {
            last_mode = candidate;
        }
    }
    Ok((grid, re_coeff, last_mode))
}

/// Diagnostic estimate of the orbit and basis truncation terms for a shaped
/// cosine basis.
///
/// Every component is non-negative and `total` is their plain sum:
/// `total = quadrature_action + quadrature_phase + spectral_tail + newton_solve`.
/// This quantity is a diagnostic monitor, not a rigorous a-posteriori error
/// enclosure: `|S_{2K} - S_K|` is a successive-grid difference, the shell term
/// sums retained modes `[3K/4, K)`, the omitted-octave weight `π φ̇_min k²` is
/// the kinetic Gram lower bound without negative potential curvature, and
/// `newton_solve` adds the simplified-Newton contraction monitor.
/// [`TruncationBar::total`] is the sum of the four components. It does not
/// replace an orbit tolerance. The cold rate does not read this value yet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruncationBar {
    /// `|S_{2K}(c) - S_K(c)|` between the `2K`-panel and `4K`-panel grids.
    pub quadrature_action: f64,
    /// `|½ ln(2π B_{2K}) - ½ ln(2π B_K)|` between the `2K`- and `4K`-panel grids.
    pub quadrature_phase: f64,
    /// Basis-rate-weighted omitted-octave kinetic proxy plus the
    /// highest retained quarter-shell kinetic and phase terms and the
    /// `K → 2K` Galerkin residual shift.
    pub spectral_tail: f64,
    /// Fixed-`β` Newton residual norm plus simplified-Newton contraction diagnostic.
    pub newton_solve: f64,
    /// Sum of the four components above.
    pub total: f64,
}

/// Inputs from the coarse (`K`) and doubled (`2K`) orbit evaluations used to
/// derive [`TruncationBar`].
pub struct TruncationInput<'a> {
    pub coeff: &'a [f64],
    pub k_count: usize,
    pub masses: &'a [f64],
    pub coarse_grid: &'a ChirpGrid,
    pub coarse_eval: &'a chirp::ChirpEval,
    pub fine_eval: &'a chirp::ChirpEval,
    pub fine_rq: &'a [f64],
    pub shift: f64,
    pub residual_norm: f64,
    pub contraction_diagnostic: f64,
}

/// Derive the basis truncation bar for `input.coeff` (`k_count × d`) on
/// `input.coarse_grid` from its `coarse_eval`, its lifted `fine_eval` on the
/// doubled grid (`2 * k_count`), the projected `K → 2K` Galerkin residual
/// `shift` and omitted-octave residual `fine_rq`, and the fixed-`β` Newton
/// `residual_norm` and `contraction_diagnostic`.
pub fn derive_truncation_bar(input: &TruncationInput<'_>) -> Result<TruncationBar, SiError> {
    let TruncationInput {
        coeff,
        k_count,
        masses,
        coarse_grid,
        coarse_eval,
        fine_eval,
        fine_rq,
        shift,
        residual_norm,
        contraction_diagnostic,
    } = *input;
    require_positive_masses(masses)?;
    require_caller_finite(coeff, "truncation-bar coefficients")?;
    require_caller_finite(fine_rq, "the truncation-bar fine residual")?;
    let d = masses.len();
    let extent = checked_product(k_count, d, "truncation bar")?;
    let fine_extent = checked_product(extent, 2, "truncation bar")?;
    if k_count < 2 || coeff.len() != extent || fine_rq.len() != fine_extent {
        return Err(SiError::value(
            "truncation bar dimensions do not match the basis",
        ));
    }
    if !(shift.is_finite() && shift >= 0.0) {
        return Err(SiError::runtime(
            "the truncation-bar Galerkin shift is not finite and non-negative",
        ));
    }
    if !(residual_norm.is_finite() && residual_norm >= 0.0) {
        return Err(SiError::runtime(
            "the truncation-bar residual norm is not finite and non-negative",
        ));
    }
    if !(contraction_diagnostic.is_finite() && contraction_diagnostic >= 0.0) {
        return Err(SiError::runtime(
            "the truncation-bar contraction diagnostic is not finite and non-negative",
        ));
    }
    if !is_positive_finite(coarse_eval.b_int) || !is_positive_finite(fine_eval.b_int) {
        return Err(SiError::runtime(
            "the orbit has no positive kinetic weight for the truncation bar",
        ));
    }
    let mut rate_max = 0.0_f64;
    let mut rate_min = f64::INFINITY;
    for &r in &coarse_grid.rate {
        if !is_positive_finite(r) {
            return Err(SiError::runtime(
                "the shaped basis phase rate is not positive and finite",
            ));
        }
        if r > rate_max {
            rate_max = r;
        }
        if r < rate_min {
            rate_min = r;
        }
    }
    if !is_positive_finite(rate_min) || !is_positive_finite(rate_max) {
        return Err(SiError::runtime(
            "the shaped basis phase rate is not positive and finite",
        ));
    }
    let quadrature_action = (fine_eval.action - coarse_eval.action).abs();
    let phase_coarse = spectral::thermal_phase(coarse_eval.b_int)?;
    let phase_fine = spectral::thermal_phase(fine_eval.b_int)?;
    let quadrature_phase = (phase_fine - phase_coarse).abs();

    // Omitted-octave kinetic proxy using K_kk >= π φ̇_min k².
    let mut octave_action = 0.0;
    for k in k_count..(2 * k_count) {
        let k_stiff = PI * rate_min * (k as f64).powi(2);
        let mut r2 = 0.0;
        for a in 0..d {
            let r = fine_rq[k * d + a];
            r2 += r * r;
        }
        octave_action += 0.5 * r2 / k_stiff;
    }

    // Highest retained quarter-shell [3K/4, K) kinetic and phase terms using φ̇_max.
    let shell_start = (3 * k_count) / 4;
    let mut shell_sum = 0.0;
    for k in shell_start..k_count {
        let k2 = (k as f64).powi(2);
        for a in 0..d {
            shell_sum += k2 * masses[a] * coeff[k * d + a].powi(2);
        }
    }
    let shell_action = 0.5 * PI * rate_max * shell_sum;
    let shell_phase = shell_action / coarse_eval.b_int;
    let spectral_tail = octave_action + shell_action + shell_phase + shift;
    let newton_solve = residual_norm + contraction_diagnostic;
    let total = quadrature_action + quadrature_phase + spectral_tail + newton_solve;
    for (name, component) in [
        ("quadrature action", quadrature_action),
        ("quadrature phase", quadrature_phase),
        ("spectral tail", spectral_tail),
        ("Newton solve", newton_solve),
        ("total", total),
    ] {
        if !(component.is_finite() && component >= 0.0) {
            return Err(SiError::runtime(format!(
                "the truncation bar {name} is not finite and non-negative"
            )));
        }
    }
    Ok(TruncationBar {
        quadrature_action,
        quadrature_phase,
        spectral_tail,
        newton_solve,
        total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_value<T: std::fmt::Debug>(result: Result<T, SiError>, message: &str) {
        match result {
            Err(SiError::Value(got)) => assert_eq!(got, message),
            other => panic!("expected Value({message}), got {other:?}"),
        }
    }

    fn assert_runtime<T: std::fmt::Debug>(result: Result<T, SiError>, message: &str) {
        match result {
            Err(SiError::Runtime(got)) => assert_eq!(got, message),
            other => panic!("expected Runtime({message}), got {other:?}"),
        }
    }

    fn sample_maps() -> Vec<NonlinearChirpMap> {
        vec![
            NonlinearChirpMap::new(0.5 * PI, 0.85, 0.0, 0.0).unwrap(),
            NonlinearChirpMap::new(0.5 * PI, 0.12, 0.35, 0.0).unwrap(),
            NonlinearChirpMap::new(0.75, 0.04, 0.25, 0.30).unwrap(),
            NonlinearChirpMap::new(2.35, 1.0e-3, 0.45, -0.25).unwrap(),
        ]
    }

    #[test]
    fn nonlinear_chirp_forward_inverts_inverse_and_matches_linear_limit() {
        let lin = ChirpMap::new(0.8, 5.0e-2).unwrap();
        let nonlin0 = NonlinearChirpMap::from_linear(lin).unwrap();
        let n = 64usize;
        for t in 0..=n {
            let phi = PI * t as f64 / n as f64;
            let p0 = lin.inverse(phi).unwrap();
            let p1 = nonlin0.inverse(phi).unwrap();
            assert!((p0.theta - p1.theta).abs() <= 4.0 * f64::EPSILON);
            assert!((p0.g - p1.g).abs() <= 8.0 * f64::EPSILON * p0.g);
            assert!((p0.g_phi - p1.g_phi).abs() <= 16.0 * f64::EPSILON * (1.0 + p0.g_phi.abs()));
        }
        for map in sample_maps() {
            for t in 0..=n {
                let phi = PI * t as f64 / n as f64;
                let point = map.inverse(phi).unwrap();
                let back = map.forward(point.theta).unwrap();
                let ops = 24.0;
                let tol = ops
                    * map.span()
                    * f64::EPSILON
                    * (phi.min(PI - phi) + point.theta.min(PI - point.theta) / point.g);
                assert!(
                    (back - phi).abs() <= tol,
                    "{map:?} φ {phi} back {back} gap {:.3e} tol {tol:.3e}",
                    (back - phi).abs()
                );
            }
            assert_eq!(map.inverse(0.0).unwrap().theta, 0.0);
            assert!((map.inverse(PI).unwrap().theta - PI).abs() <= 4.0 * f64::EPSILON);
        }
    }

    fn even_integrals(f: impl Fn(f64) -> [f64; 3]) -> ([f64; 3], usize) {
        let sum = |n: usize| {
            let mut s = [0.0; 3];
            for t in 0..=n {
                let w = if t == 0 || t == n { 0.5 } else { 1.0 } * PI / n as f64;
                let v = f(PI * t as f64 / n as f64);
                for i in 0..3 {
                    s[i] += w * v[i];
                }
            }
            s
        };
        let mut n = 4usize;
        let mut last = sum(n);
        loop {
            n *= 2;
            assert!(n <= 1 << 20, "the phase integrals did not settle");
            let next = sum(n);
            let scale = next.iter().fold(PI, |a, v| a.max(v.abs()));
            let gap = (0..3).fold(0.0_f64, |a, i| a.max((next[i] - last[i]).abs()));
            if gap <= (4 * n) as f64 * f64::EPSILON * scale {
                return (next, n);
            }
            last = next;
        }
    }

    #[test]
    fn nonlinear_chirp_rate_and_slope_satisfy_the_exact_integrals() {
        for map in sample_maps() {
            let (s, n) = even_integrals(|phi| {
                let p = map.inverse(phi).unwrap();
                [p.g, p.g_phi * phi.sin(), p.g * phi.cos()]
            });
            let bound = (4 * n) as f64 * f64::EPSILON * s.iter().fold(PI, |a, v| a.max(v.abs()));
            assert!((s[0] - PI).abs() <= bound, "{map:?} ∫G = {} at {n}", s[0]);
            assert!(
                (s[1] + s[2]).abs() <= bound,
                "{map:?} by parts {} vs {}",
                s[1],
                -s[2]
            );
        }
    }

    #[test]
    fn spectral_tail_gradient_matches_centered_finite_differences_and_compresses_tail() {
        // Asymmetric kink profile sampled on a wide initial map.
        let beta = 2000.0;
        let k_count = 24usize;
        let m = 2 * k_count;
        let masses = [1836.0, 1836.0];
        let init_map = ChirpMap::new(1.0, 0.75).unwrap();
        let grid = ChirpGrid::new(init_map, beta, m).unwrap();
        let mut samples = vec![0.0; grid.nodes() * 2];
        let omega = 2.0 * PI / beta;
        for t in 0..grid.nodes() {
            let theta = omega * grid.tau[t];
            let z = (theta - 0.72) / 0.14;
            let x = 4.0 * z.tanh() + 0.3 * (theta.cos() - 1.0);
            let y = 0.2 * x * x;
            samples[2 * t] = x;
            samples[2 * t + 1] = y;
        }
        let coeff = chirp::cosine_coefficients(&samples, k_count, 2, m).unwrap();
        let probe_map = ChirpMap::new(0.82, 0.32).unwrap();
        let jet0 = spectral_tail_jet(&coeff, k_count, &masses, &grid, probe_map).unwrap();
        let grad = jet0.gradient;
        let h = 1.0e-6;
        let th_p = spectral_tail_jet(
            &coeff,
            k_count,
            &masses,
            &grid,
            ChirpMap::new(probe_map.theta_star + h, probe_map.sigma).unwrap(),
        )
        .unwrap()
        .objective;
        let th_m = spectral_tail_jet(
            &coeff,
            k_count,
            &masses,
            &grid,
            ChirpMap::new(probe_map.theta_star - h, probe_map.sigma).unwrap(),
        )
        .unwrap()
        .objective;
        let fd_th = (th_p - th_m) / (2.0 * h);
        let ls_p = spectral_tail_jet(
            &coeff,
            k_count,
            &masses,
            &grid,
            ChirpMap::new(probe_map.theta_star, probe_map.sigma * h.exp()).unwrap(),
        )
        .unwrap()
        .objective;
        let ls_m = spectral_tail_jet(
            &coeff,
            k_count,
            &masses,
            &grid,
            ChirpMap::new(probe_map.theta_star, probe_map.sigma * (-h).exp()).unwrap(),
        )
        .unwrap()
        .objective;
        let fd_ls = (ls_p - ls_m) / (2.0 * h);
        let tol_th = 1.0e-5 * grad[0].abs().max(fd_th.abs());
        let tol_ls = 1.0e-5 * grad[1].abs().max(fd_ls.abs());
        assert!(
            (grad[0] - fd_th).abs() <= tol_th,
            "dJ/dθ* {} vs fd {fd_th}",
            grad[0]
        );
        assert!(
            (grad[1] - fd_ls).abs() <= tol_ls,
            "dJ/d(ln σ) {} vs fd {fd_ls}",
            grad[1]
        );

        // Both WKB and OptimalControl strictly reduce the high-frequency tail objective.
        let init_obj = spectral_tail_jet(&coeff, k_count, &masses, &grid, init_map)
            .unwrap()
            .objective;
        let wkb = wkb_fitted_map(&coeff, k_count, &masses, &grid).unwrap();
        let wkb_obj = spectral_tail_jet(&coeff, k_count, &masses, &grid, wkb)
            .unwrap()
            .objective;
        let opt = optimal_control_map(&coeff, k_count, &masses, &grid).unwrap();
        let opt_obj = spectral_tail_jet(&coeff, k_count, &masses, &grid, opt)
            .unwrap()
            .objective;
        assert!(wkb_obj < init_obj, "wkb {wkb_obj} vs init {init_obj}");
        assert!(
            opt.theta_star.to_bits() != wkb.theta_star.to_bits()
                || opt.sigma.to_bits() != wkb.sigma.to_bits(),
            "optimal control left (θ*, σ) at the WKB map ({}, {})",
            wkb.theta_star,
            wkb.sigma
        );
        assert!(opt_obj < wkb_obj, "opt {opt_obj} vs wkb {wkb_obj}");

        // Verify the exact kink participation width ratios (35/18)τ₀ > (π/2)τ₀ > w_WKB
        // on x(τ) = tanh((τ - τ*)/τ₀).
        let tau0 = 40.0_f64;
        let tau_star = 500.0_f64;
        let kink_k = 64usize;
        let kink_m = 2 * kink_k;
        let kink_map = ChirpMap::new(
            omega * tau_star,
            (omega * tau_star).sin() * (omega * tau0).sin(),
        )
        .unwrap();
        let kink_grid = ChirpGrid::new(kink_map, beta, kink_m).unwrap();
        let kink_samples: Vec<f64> = kink_grid
            .tau
            .iter()
            .map(|&tau| ((tau - tau_star) / tau0).tanh())
            .collect();
        let kink_coeff = chirp::cosine_coefficients(&kink_samples, kink_k, 1, kink_m).unwrap();
        let (_, w1_got) = chirp::kink_moments(&kink_coeff, kink_k, &[1.0], &kink_grid).unwrap();
        let (_, w_wkb_got) = wkb_moments(&kink_coeff, kink_k, &[1.0], &kink_grid).unwrap();
        let w1_exact = (35.0 / 18.0) * tau0;
        let w2_exact = (1287.0 / 980.0) * tau0;
        let w_wkb_exact = w2_exact * w2_exact / w1_exact;
        let pole_im = 0.5 * PI * tau0;
        assert!((w1_got - w1_exact).abs() <= 1.0e-6 * w1_exact);
        assert!((w_wkb_got - w_wkb_exact).abs() <= 1.0e-6 * w_wkb_exact);
        assert!(w1_got > pole_im && pole_im > w_wkb_got);
    }

    #[test]
    fn truncation_bar_sums_all_four_components() {
        let map = ChirpMap::new(0.5 * PI, 0.3).unwrap();
        let k = 8usize;
        let masses = [1.0];
        let coarse_grid = ChirpGrid::new(map, 10.0, 2 * k).unwrap();
        let mut coeff = vec![0.0; k];
        coeff[1] = 1.0;
        coeff[6] = 1.0e-4;
        coeff[7] = 2.0e-5;
        let coarse_eval = chirp::ChirpEval {
            residual: vec![0.0; k],
            residual_log_beta: vec![0.0; k],
            action: 5.0,
            b_int: 4.0,
            path: vec![0.0; coarse_grid.nodes()],
            gradient: vec![0.0; coarse_grid.nodes()],
            action_width: 0.0,
        };
        let fine_eval = chirp::ChirpEval {
            residual: vec![0.0; 2 * k],
            residual_log_beta: vec![0.0; 2 * k],
            action: 5.0 + 1.0e-7,
            b_int: 4.0 + 2.0e-7,
            path: vec![0.0; 4 * k + 1],
            gradient: vec![0.0; 4 * k + 1],
            action_width: 0.0,
        };
        let mut fine_rq = vec![0.0; 2 * k];
        fine_rq[k] = 3.0e-6;
        let bar = derive_truncation_bar(&TruncationInput {
            coeff: &coeff,
            k_count: k,
            masses: &masses,
            coarse_grid: &coarse_grid,
            coarse_eval: &coarse_eval,
            fine_eval: &fine_eval,
            fine_rq: &fine_rq,
            shift: 3.0e-6,
            residual_norm: 1.0e-7,
            contraction_diagnostic: 2.0e-7,
        })
        .unwrap();
        assert!(bar.quadrature_action > 0.0);
        assert!(bar.quadrature_phase > 0.0);
        assert!(bar.spectral_tail > 3.0e-6);
        assert!((bar.newton_solve - 3.0e-7).abs() <= f64::EPSILON);
        let sum =
            bar.quadrature_action + bar.quadrature_phase + bar.spectral_tail + bar.newton_solve;
        assert_eq!(bar.total.to_bits(), sum.to_bits());
        // Verify each sub-term of spectral_tail and newton_solve is independently nonzero and exact.
        let rate_max = coarse_grid.rate.iter().fold(0.0_f64, |a, &r| a.max(r));
        let rate_min = coarse_grid
            .rate
            .iter()
            .fold(f64::INFINITY, |a, &r| a.min(r));
        let expect_octave = 0.5 * (3.0e-6_f64).powi(2) / (PI * rate_min * (k as f64).powi(2));
        let expect_shell_sum =
            (6.0_f64).powi(2) * (1.0e-4_f64).powi(2) + (7.0_f64).powi(2) * (2.0e-5_f64).powi(2);
        let expect_shell_action = 0.5 * PI * rate_max * expect_shell_sum;
        let expect_shell_phase = expect_shell_action / coarse_eval.b_int;
        let expect_tail = expect_octave + expect_shell_action + expect_shell_phase + 3.0e-6;
        assert_eq!(bar.spectral_tail.to_bits(), expect_tail.to_bits());
        assert_eq!(
            bar.quadrature_action.to_bits(),
            (fine_eval.action - coarse_eval.action).abs().to_bits()
        );
        let expect_qphase = (spectral::thermal_phase(fine_eval.b_int).unwrap()
            - spectral::thermal_phase(coarse_eval.b_int).unwrap())
        .abs();
        assert_eq!(bar.quadrature_phase.to_bits(), expect_qphase.to_bits());

        // Refusal checks on invalid inputs.
        assert_value(
            NonlinearChirpMap::new(f64::NAN, 0.3, 0.0, 0.0),
            &format!(
                "nonlinear chirp centre {:.6e} is not inside (0, π)",
                f64::NAN
            ),
        );
        assert_value(
            NonlinearChirpMap::new(1.0, f64::NAN, 0.0, 0.0),
            &format!("nonlinear chirp width {:.6e} is not positive", f64::NAN),
        );
        assert_runtime(
            NonlinearChirpMap::new(1.0, 1.0e-320, 0.0, 0.0),
            "nonlinear chirp endpoint arguments are not finite",
        );
        assert_runtime(
            NonlinearChirpMap::new(1.0, 1.0e308, 0.0, 0.0),
            "nonlinear chirp span underflowed",
        );
        assert_value(
            NonlinearChirpMap::new(0.0, 0.3, 0.0, 0.0),
            &format!("nonlinear chirp centre {:.6e} is not inside (0, π)", 0.0),
        );
        assert_value(
            NonlinearChirpMap::new(PI, 0.3, 0.0, 0.0),
            &format!("nonlinear chirp centre {:.6e} is not inside (0, π)", PI),
        );
        assert_value(
            NonlinearChirpMap::new(1.0, 0.0, 0.0, 0.0),
            &format!("nonlinear chirp width {:.6e} is not positive", 0.0),
        );
        assert_value(
            NonlinearChirpMap::new(1.0, 0.3, -0.1, 0.0),
            &format!(
                "nonlinear chirp dispersion {:.6e} is not inside [0, 1)",
                -0.1
            ),
        );
        assert_value(
            NonlinearChirpMap::new(1.0, 0.3, 1.0, 0.0),
            &format!(
                "nonlinear chirp dispersion {:.6e} is not inside [0, 1)",
                1.0
            ),
        );
        assert_value(
            NonlinearChirpMap::new(1.0, 0.3, 0.0, -1.0),
            &format!(
                "nonlinear chirp asymmetry {:.6e} is not inside (-1, 1)",
                -1.0
            ),
        );
        assert_value(
            NonlinearChirpMap::new(1.0, 0.3, 0.0, 1.0),
            &format!(
                "nonlinear chirp asymmetry {:.6e} is not inside (-1, 1)",
                1.0
            ),
        );
        let valid_nl = NonlinearChirpMap::new(1.0, 0.3, 0.1, 0.1).unwrap();
        assert_value(
            sinhc_pair(f64::NAN).map(|_| ()),
            &format!("sinhc argument {:.6e} is not finite", f64::NAN),
        );
        assert_value(
            sinhc_pair(f64::INFINITY).map(|_| ()),
            &format!("sinhc argument {:.6e} is not finite", f64::INFINITY),
        );
        assert_value(
            sinhc_pair(f64::NEG_INFINITY).map(|_| ()),
            &format!("sinhc argument {:.6e} is not finite", f64::NEG_INFINITY),
        );
        assert_runtime(
            sinhc_pair(800.0).map(|_| ()),
            "sinhc power series overflowed before settling",
        );
        assert_value(
            valid_nl.inverse(f64::NAN).map(|_| ()),
            &format!(
                "nonlinear chirp phase {:.6e} is not inside [0, π]",
                f64::NAN
            ),
        );
        assert_value(
            valid_nl.inverse(-1.0e-6).map(|_| ()),
            &format!("nonlinear chirp phase {:.6e} is not inside [0, π]", -1.0e-6),
        );
        assert_value(
            valid_nl.inverse(PI + 1.0e-6).map(|_| ()),
            &format!(
                "nonlinear chirp phase {:.6e} is not inside [0, π]",
                PI + 1.0e-6
            ),
        );
        assert_value(
            valid_nl.forward(f64::NAN),
            &format!(
                "nonlinear chirp angle {:.6e} is not inside [0, π]",
                f64::NAN
            ),
        );
        assert_value(
            valid_nl.forward(f64::INFINITY),
            &format!(
                "nonlinear chirp angle {:.6e} is not inside [0, π]",
                f64::INFINITY
            ),
        );
        assert_value(
            valid_nl.forward(-1.0e-6),
            &format!("nonlinear chirp angle {:.6e} is not inside [0, π]", -1.0e-6),
        );
        assert_value(
            valid_nl.forward(PI + 1.0e-6),
            &format!(
                "nonlinear chirp angle {:.6e} is not inside [0, π]",
                PI + 1.0e-6
            ),
        );
        let degenerate_nl = NonlinearChirpMap {
            theta_star: 1.0,
            sigma: 0.3,
            eta: 0.1,
            alpha: 0.1,
            s_plus: 0.0,
            s_minus: 0.0,
        };
        assert_runtime(
            degenerate_nl.forward(1.0),
            "nonlinear chirp span underflowed",
        );
        assert_runtime(
            degenerate_nl.inverse(1.0).map(|_| ()),
            "nonlinear chirp span underflowed",
        );
        let overflow_nl = NonlinearChirpMap {
            theta_star: 1.0,
            sigma: 0.3,
            eta: 0.1,
            alpha: 0.1,
            s_plus: 800.0,
            s_minus: -800.0,
        };
        assert_runtime(
            overflow_nl.forward(1.0),
            "nonlinear chirp forward map total span is not positive and finite",
        );
        assert_runtime(
            overflow_nl.inverse(1.0).map(|_| ()),
            "nonlinear chirp inverse map produced a non-finite point",
        );
        assert_value(
            PulseGrid::new(valid_nl, 10.0, 1),
            "the pulse grid needs two panels",
        );
        assert_value(
            PulseGrid::new(valid_nl, 0.0, 4),
            "the pulse grid needs a positive period",
        );
        assert_runtime(
            wkb_moments(&vec![0.0; k], k, &masses, &coarse_grid).map(|_| ()),
            "the orbit has no WKB action density to place the pulse",
        );
        assert_value(
            spectral_tail_jet(&coeff, 2, &masses, &coarse_grid, map),
            "spectral-tail pulse-shaping dimensions",
        );
        assert_value(
            optimal_control_map(&coeff, 2, &masses, &coarse_grid),
            "optimal control pulse-shaping dimensions",
        );
        assert_value(
            derive_truncation_bar(&TruncationInput {
                coeff: &coeff[..k - 1],
                k_count: k,
                masses: &masses,
                coarse_grid: &coarse_grid,
                coarse_eval: &coarse_eval,
                fine_eval: &fine_eval,
                fine_rq: &fine_rq,
                shift: 1.0e-6,
                residual_norm: 1.0e-7,
                contraction_diagnostic: 1.0e-7,
            }),
            "truncation bar dimensions do not match the basis",
        );
        let mut zero_b = coarse_eval.clone();
        zero_b.b_int = 0.0;
        assert_runtime(
            derive_truncation_bar(&TruncationInput {
                coeff: &coeff,
                k_count: k,
                masses: &masses,
                coarse_grid: &coarse_grid,
                coarse_eval: &zero_b,
                fine_eval: &fine_eval,
                fine_rq: &fine_rq,
                shift: 1.0e-6,
                residual_norm: 1.0e-7,
                contraction_diagnostic: 1.0e-7,
            }),
            "the orbit has no positive kinetic weight for the truncation bar",
        );
        assert_runtime(
            derive_truncation_bar(&TruncationInput {
                coeff: &coeff,
                k_count: k,
                masses: &masses,
                coarse_grid: &coarse_grid,
                coarse_eval: &coarse_eval,
                fine_eval: &fine_eval,
                fine_rq: &fine_rq,
                shift: f64::NAN,
                residual_norm: 1.0e-7,
                contraction_diagnostic: 1.0e-7,
            }),
            "the truncation-bar Galerkin shift is not finite and non-negative",
        );
        assert_runtime(
            derive_truncation_bar(&TruncationInput {
                coeff: &coeff,
                k_count: k,
                masses: &masses,
                coarse_grid: &coarse_grid,
                coarse_eval: &coarse_eval,
                fine_eval: &fine_eval,
                fine_rq: &fine_rq,
                shift: -1.0e-8,
                residual_norm: 1.0e-7,
                contraction_diagnostic: 1.0e-7,
            }),
            "the truncation-bar Galerkin shift is not finite and non-negative",
        );
        let mut non_finite_coeff = coeff.clone();
        non_finite_coeff[0] = f64::NAN;
        assert_value(
            wkb_moments(&non_finite_coeff, k, &masses, &coarse_grid).map(|_| ()),
            "WKB coefficients is not finite",
        );
    }

    #[test]
    fn linear_reduction_uses_chirp_map_endpoint_rounding() {
        let linear = ChirpMap::new(1.0, 0.3).unwrap();
        let reduced = NonlinearChirpMap::from_linear(linear).unwrap();
        let above = PI * (1.0 + 2.0 * f64::EPSILON);
        let below = -2.0 * f64::EPSILON * PI;
        assert_eq!(linear.forward(above).unwrap().to_bits(), PI.to_bits());
        assert_eq!(reduced.forward(above).unwrap().to_bits(), PI.to_bits());
        assert_eq!(linear.forward(below).unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(reduced.forward(below).unwrap().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn linear_pulse_grid_copies_chirp_grid() {
        let map = NonlinearChirpMap::new(1.0, 0.3, 0.0, 0.0).unwrap();
        let pulse = PulseGrid::new(map, 12.0, 8).unwrap();
        let linear = ChirpGrid::new(ChirpMap::new(1.0, 0.3).unwrap(), 12.0, 8).unwrap();
        assert_eq!(pulse.m, linear.m);
        assert_eq!(pulse.beta.to_bits(), linear.beta.to_bits());
        assert_eq!(pulse.phi, linear.phi);
        assert_eq!(pulse.tau, linear.tau);
        assert_eq!(pulse.rate, linear.rate);
        assert_eq!(pulse.weights, linear.weights);
    }

    #[test]
    fn fit_basis_map_routes_each_arm_and_refuses_a_short_coefficient() {
        let beta = 20.0;
        let k_count = 8usize;
        let masses = [1.0];
        let seed = ChirpMap::new(1.2, 0.4).unwrap();
        let grid = ChirpGrid::new(seed, beta, 2 * k_count).unwrap();
        let samples: Vec<f64> = grid
            .tau
            .iter()
            .map(|&tau| ((tau - 4.0) / 0.4).tanh())
            .collect();
        let coeff = chirp::cosine_coefficients(&samples, k_count, 1, grid.m).unwrap();
        let linear =
            fit_basis_map(PulseBasis::LinearChirp, &coeff, k_count, &masses, &grid).unwrap();
        let direct = chirp::fitted_map(&coeff, k_count, &masses, &grid).unwrap();
        assert_eq!(linear.theta_star.to_bits(), direct.theta_star.to_bits());
        assert_eq!(linear.sigma.to_bits(), direct.sigma.to_bits());
        let wkb = fit_basis_map(PulseBasis::WkbChirp, &coeff, k_count, &masses, &grid).unwrap();
        let direct_wkb = wkb_fitted_map(&coeff, k_count, &masses, &grid).unwrap();
        assert_eq!(wkb.theta_star.to_bits(), direct_wkb.theta_star.to_bits());
        assert_eq!(wkb.sigma.to_bits(), direct_wkb.sigma.to_bits());
        let opt =
            fit_basis_map(PulseBasis::OptimalControl, &coeff, k_count, &masses, &grid).unwrap();
        let direct_opt = optimal_control_map(&coeff, k_count, &masses, &grid).unwrap();
        assert_eq!(opt.theta_star.to_bits(), direct_opt.theta_star.to_bits());
        assert_eq!(opt.sigma.to_bits(), direct_opt.sigma.to_bits());
        assert_value(
            fit_basis_map(PulseBasis::LinearChirp, &[], 4, &[1.0], &grid),
            "pulse basis coefficients do not match the basis",
        );
        assert_value(
            fit_basis_map(PulseBasis::LinearChirp, &[1.0], 4, &[1.0], &grid),
            "pulse basis coefficients do not match the basis",
        );
        assert_value(
            fit_basis_map(PulseBasis::WkbChirp, &[], 4, &[1.0], &grid),
            "pulse basis coefficients do not match the basis",
        );
        assert_value(
            fit_basis_map(PulseBasis::OptimalControl, &[1.0], 4, &[1.0], &grid),
            "pulse basis coefficients do not match the basis",
        );
    }

    #[test]
    fn refuses_wrapped_products_and_inexact_grids() {
        let map = NonlinearChirpMap::new(1.0, 0.3, 0.0, 0.0).unwrap();
        assert_value(
            PulseGrid::new(map, 1.0, usize::MAX),
            "the pulse grid node count is not an exact floating-point index",
        );
        assert_value(
            PulseGrid::new(map, 1.0, isize::MAX as usize),
            "the pulse grid node count is not an exact floating-point index",
        );
        let pulse = PulseGrid::new(map, 1.0, 4).unwrap();
        assert_value(
            gram_matrices(1 << 31, &pulse).map(|_| ()),
            "pulse Gram dimension overflowed",
        );
        let chirp = ChirpMap::new(1.0, 0.3).unwrap();
        let grid = ChirpGrid::new(chirp, 1.0, 4).unwrap();
        assert_value(
            spectral_tail_jet(&[], 1 << 63, &[1.0, 1.0], &grid, chirp),
            "spectral-tail dimension overflowed",
        );
        assert_value(
            terminal_mode_residual(&[], 1 << 63, &[1.0, 1.0], &grid, chirp).map(|_| ()),
            "terminal-mode dimension overflowed",
        );
        assert_value(
            optimal_control_map(&[], 1 << 63, &[1.0, 1.0], &grid),
            "optimal control dimension overflowed",
        );
        let eval = chirp::ChirpEval {
            residual: vec![0.0; 1],
            residual_log_beta: vec![0.0; 1],
            action: 1.0,
            b_int: 1.0,
            path: vec![0.0; 1],
            gradient: vec![0.0; 1],
            action_width: 0.0,
        };
        assert_value(
            derive_truncation_bar(&TruncationInput {
                coeff: &[],
                k_count: 1 << 63,
                masses: &[1.0, 1.0],
                coarse_grid: &grid,
                coarse_eval: &eval,
                fine_eval: &eval,
                fine_rq: &[],
                shift: 0.0,
                residual_norm: 0.0,
                contraction_diagnostic: 0.0,
            }),
            "truncation bar dimension overflowed",
        );
    }

    #[test]
    fn spectral_tail_candidate_skips_a_subnormal_width() {
        assert!(spectral_tail_candidate(1.0, 1.0e-300, 1.0, [0.0, -40.0]).is_none());
        let kept = spectral_tail_candidate(1.0, 0.3, 0.125, [0.05, -0.1]).unwrap();
        assert!(kept.sigma.is_normal());
        assert!((0.0..PI).contains(&kept.theta_star));
    }

    struct Quadratic {
        a: Vec<f64>,
        d: usize,
    }

    impl Quadratic {
        fn apply(&self, x: &[f64]) -> Vec<f64> {
            (0..self.d)
                .map(|i| (0..self.d).map(|j| self.a[i * self.d + j] * x[j]).sum())
                .collect()
        }
    }

    impl Pes for Quadratic {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            for g in 0..n_geom {
                let x = &xs[g * n_dof..(g + 1) * n_dof];
                let ax = self.apply(x);
                energy[g] = 0.5 * x.iter().zip(&ax).map(|(p, q)| p * q).sum::<f64>();
                gradient[g * n_dof..(g + 1) * n_dof].copy_from_slice(&ax);
            }
            crate::pes::PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct::quadratic(
                self.apply(v),
                (2 * self.d * self.d) as u64,
                1.0,
            ))
        }
    }

    /// Energies `2^45`, `-2^45`, and `0`, barrier `1e-4`, unit rates, and
    /// unit loop weights. The f64 action is `-1e-4`. The enclosure of each
    /// `energy - barrier` covers the two lost copies of the barrier.
    #[test]
    fn a_lost_barrier_subtraction_is_covered_by_the_pulse_action_width() {
        struct Steps;
        impl Pes for Steps {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![2f64.powi(45), -2f64.powi(45), 0.0],
                    gradient: Some(vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }
        }
        let map = NonlinearChirpMap::new(0.5 * PI, 0.85, 0.0, 0.0).unwrap();
        let mut grid = PulseGrid::new(map, 1.0, 2).unwrap();
        assert_eq!(grid.nodes(), 3);
        for rate in &mut grid.rate {
            *rate = 1.0;
        }
        for weight in &mut grid.weights {
            *weight = 0.5;
        }
        let unit = chirp::phi_derivative(&[0.0, 1.0], 2, 1, grid.m).unwrap();
        assert_eq!(unit[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(unit[2].to_bits(), 0.0_f64.to_bits());
        assert!(unit[1].is_finite() && unit[1] != 0.0);
        let coeff = [0.0, 2f64.powi(-20) / unit[1]];
        let xphi = chirp::phi_derivative(&coeff, 2, 1, grid.m).unwrap();
        assert_eq!(xphi[1].to_bits(), 2f64.powi(-20).to_bits());
        let mut counter = CallCounter::default();
        let got = evaluate(&coeff, 2, &[1.0], &grid, 1.0e-4, &mut Steps, &mut counter).unwrap();
        assert_eq!(got.action.to_bits(), (-1.0e-4_f64).to_bits());
        let covered = 2.0e-4 - 2f64.powi(-41);
        assert!(
            got.action_width >= covered,
            "action_width {} bits {:x}",
            got.action_width,
            got.action_width.to_bits()
        );
    }

    #[test]
    fn nonlinear_pulse_grid_matches_gram_operator_on_quadratic_surface() {
        let d = 2usize;
        let k_count = 12usize;
        let masses = vec![3.0, 0.5];
        let a = vec![-0.4, 0.1, 0.1, 0.9];
        let mut pes = Quadratic { a: a.clone(), d };
        let map = NonlinearChirpMap::new(0.8, 5.0e-2, 0.3, 0.2).unwrap();
        let grid = PulseGrid::new(map, 7.0, 2 * k_count).unwrap();
        let coeff: Vec<f64> = (0..k_count * d)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.5)
            .collect();
        let v: Vec<f64> = (0..k_count * d)
            .map(|i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5)
            .collect();
        let (kin, pot) = gram_matrices(k_count, &grid).unwrap();
        let apply_l = |c: &[f64]| {
            let mut out = vec![0.0; k_count * d];
            for k in 0..k_count {
                for l in 0..k_count {
                    for i in 0..d {
                        out[k * d + i] += kin[k * k_count + l] * masses[i] * c[l * d + i];
                        for j in 0..d {
                            out[k * d + i] += pot[k * k_count + l] * a[i * d + j] * c[l * d + j];
                        }
                    }
                }
            }
            out
        };
        let mut counter = CallCounter::default();
        let eval = evaluate(&coeff, k_count, &masses, &grid, 0.0, &mut pes, &mut counter).unwrap();
        assert!(eval.action_width.is_finite() && eval.action_width > 0.0);
        let lc = apply_l(&coeff);
        let jv = jacobian_matvec(
            &eval.path,
            k_count,
            &masses,
            &grid,
            &v,
            &mut pes,
            &mut counter,
        )
        .unwrap();
        let lv = apply_l(&v);
        let scale = lc.iter().chain(&lv).fold(0.0_f64, |s, x| s.max(x.abs()));
        let bound = (grid.nodes() * k_count) as f64 * f64::EPSILON * scale;
        for i in 0..k_count * d {
            assert!((eval.residual[i] - lc[i]).abs() <= bound);
            assert!((jv[i] - lv[i]).abs() <= bound);
        }
        let half: f64 = 0.5 * coeff.iter().zip(&lc).map(|(c, l)| c * l).sum::<f64>();
        assert!((eval.action - half).abs() <= bound * coeff.len() as f64);
        let same_reproj = reproject_nonlinear(&coeff, k_count, d, &map, &grid).unwrap();
        let c_scale = coeff.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
        for (got, want) in same_reproj.iter().zip(&coeff) {
            assert!((got - want).abs() <= 64.0 * map.span() * f64::EPSILON * c_scale);
        }
    }
}
