//! Chirped cosine Hill operator, desingularized turning-point quadrature,
//! deep-tunnelling endpoint tails and the fixed-energy Goswami factor.
//!
//! A chirp schedule `u -> tau(u)` reparametrises the half orbit so that the
//! cosine basis resolves the slow approach to the turning points. The Hill
//! operator of the fluctuation determinant is evaluated on that grid, and the
//! Goswami factor corrects the fixed-energy rate from the action and period of
//! a family of orbits.

use crate::harmonics;
use crate::linalg;
use crate::log_domain::softplus;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::{
    cosh_certified, exact_sum_f64, exp_certified, expm1_certified, hypot_certified, ln1p_certified,
    ln_certified, log1mexp, log_sinh_positive, pow_certified, sin_certified, sincospi_certified,
    sinh_certified, sinhcosh_certified,
};
use std::f64::consts::{PI, SQRT_2};
use std::fmt;

/// Errors of the chirped Hill operator and the Goswami factor.
#[derive(Clone, Debug, PartialEq)]
pub enum SaddleError {
    /// An array or geometry has the wrong dimensions.
    Shape(String),
    /// A named input or computed quantity is NaN or infinite.
    NonFinite(&'static str),
    /// A parameter is outside its documented domain.
    Invalid(String),
    /// An iteration stopped without converging.
    Stalled(String),
}

impl fmt::Display for SaddleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(s) => write!(f, "shape mismatch: {s}"),
            Self::NonFinite(s) => write!(f, "non-finite value in {s}"),
            Self::Invalid(s) => write!(f, "invalid parameter: {s}"),
            Self::Stalled(s) => write!(f, "iteration did not converge: {s}"),
        }
    }
}

impl std::error::Error for SaddleError {}

/// A point potential: energy and gradient at one configuration.
pub trait PointSurface {
    /// Energy and gradient at `x`.
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError>;
}

// ============================================================================
// Chirped Cosine Hill Fluctuation Operator
// ============================================================================

/// Strictly monotone time-warping diffeomorphism `u ∈ [0, 1] ↦ τ(u) ∈ [0, T_half]`
/// with positive Jacobian `J(u) = dτ/du > 0`.
///
/// Includes the dual-domain deformed-cosine schedule (`DeformedCosineSinh`)
/// motivated by D. Goswami and W. S. Warren, J. Chem. Phys. 99, 4509 (1993)
/// (doi:10.1063/1.466050), D. Goswami and W. S. Warren, Phys. Rev. A 50, 5190
/// (1994) (doi:10.1103/PhysRevA.50.5190), and D. Goswami, Phys. Rep. 374, 385
/// (2003) (doi:10.1016/S0370-1573(02)00480-5). The specific harmonic
/// deformation followed by a sinh map is a numerical choice for this grid.
#[derive(Clone, Copy, Debug)]
pub enum ChirpSchedule {
    /// Uniform map `τ(u) = T_half · u`, `J(u) = T_half`.
    Uniform { half_period: f64 },
    /// Sinh barrier chirp clustering resolution near the barrier turn `u = 0`:
    /// `τ(u) = T_half · sinh(α u) / sinh(α)` for `α > 0`.
    BarrierSinh { half_period: f64, alpha: f64 },
    /// Shifted sinh chirp clustering resolution around `center ∈ [0, 1]`:
    /// `τ(u) = T_half · (sinh(α(u − u_c)) + sinh(α u_c)) / (sinh(α(1 − u_c)) + sinh(α u_c))`.
    CenteredSinh {
        half_period: f64,
        alpha: f64,
        center: f64,
    },
    /// Dual-domain Goswami deformed-cosine + hyperbolic sinh chirp:
    /// `u ∈ [0, 1] ↦ θ(u) = u − (δ_1/π) sin(π u) − (δ_2 / 2π) sin(2π u) ∈ [0, 1]`
    /// followed by `θ ↦ τ(θ) = T_half · sinh(α θ) / sinh(α)`.
    DeformedCosineSinh {
        half_period: f64,
        alpha: f64,
        delta1: f64,
        delta2: f64,
    },
    /// Three-harmonic Goswami deformed-cosine + hyperbolic sinh chirp:
    /// `u ∈ [0, 1] ↦ θ(u) = u − (δ_1/π) sin(π u) − (δ_2 / 2π) sin(2π u) − (δ_3 / 3π) sin(3π u)`
    /// followed by `θ ↦ τ(θ) = T_half · sinh(α θ) / sinh(α)`. The phase has
    /// core slope `θ'(0) = 1 − δ_1 − δ_2 − δ_3`, wing slope
    /// `θ'(1) = 1 + δ_1 − δ_2 + δ_3`, and mid-transit slope `θ'(1/2) = 1 + δ_2`.
    /// Varying δ_1 and δ_3 at fixed sum changes the shape between these points.
    DeformedCosineSinh3 {
        half_period: f64,
        alpha: f64,
        delta1: f64,
        delta2: f64,
        delta3: f64,
    },
}

/// Invert `sinh(α) / α` on the schedule interval `0 ≤ α ≤ 50`.
/// Targets outside its range select the closest endpoint. At zero the
/// ratio is defined by continuity. A NaN target propagates to validation.
pub fn solve_sinh_over_alpha(target: f64) -> f64 {
    if target.is_nan() {
        return f64::NAN;
    }
    if target <= 1.0 {
        return 0.0;
    }
    if target >= sinh_certified(50.0) / 50.0 {
        return 50.0;
    }
    // Revert 1 + α²/6 + α⁴/120 + α⁶/5040. Near one the residual in
    // Newton's equation rounds to zero while α is still poorly resolved.
    let t = target - 1.0;
    if t <= 1e-5 {
        return (6.0 * t).sqrt() * (1.0 + t * (-3.0 / 20.0 + t * (321.0 / 5600.0)));
    }
    let mut alpha = ln_certified(2.0 * target);
    alpha += ln_certified(alpha.max(1.0));
    for _ in 0..24 {
        let (sh, ch) = sinhcosh_certified(alpha);
        let f = sh / alpha - target;
        let fp = (alpha * ch - sh) / (alpha * alpha);
        if fp <= 0.0 || !fp.is_finite() {
            break;
        }
        let step = f / fp;
        alpha -= step;
        if step.abs() <= 1e-14 * alpha.abs() {
            break;
        }
    }
    alpha.clamp(0.0, 50.0)
}

impl ChirpSchedule {
    /// Construct a Goswami `DeformedCosineSinh` schedule whose chirp parameter `α_G`
    /// is automatically matched to the instanton barrier-core width
    /// `τ_core = π √3 / ω_ref` where attainable. Otherwise the closest
    /// slope uses the endpoint of the allowed α interval, as in [`solve_sinh_over_alpha`].
    pub fn goswami(
        half_period: f64,
        omega_ref: f64,
        delta1: f64,
        delta2: f64,
    ) -> Result<Self, SaddleError> {
        if !(half_period.is_finite()
            && half_period > 0.0
            && omega_ref.is_finite()
            && omega_ref > 0.0
            && delta1.is_finite()
            && delta2.is_finite()
            && delta1.abs() + delta2.abs() <= 0.95)
        {
            return Err(SaddleError::Invalid(
                "goswami schedule requires positive half_period, omega_ref, and |delta1| + |delta2| <= 0.95"
                    .into(),
            ));
        }
        let tau_core = std::f64::consts::PI * 3.0_f64.sqrt() / omega_ref;
        let theta_prime_0 = 1.0 - delta1 - delta2;
        let target = (half_period / tau_core) * theta_prime_0;
        let alpha = solve_sinh_over_alpha(target);
        let schedule = Self::DeformedCosineSinh {
            half_period,
            alpha,
            delta1,
            delta2,
        };
        schedule.validate()?;
        Ok(schedule)
    }

    /// Construct a 3-harmonic Goswami `DeformedCosineSinh3` schedule matched to
    /// the requested `J(0) = π √3 / ω_ref` within the range of [`solve_sinh_over_alpha`].
    pub fn goswami_harmonic3(
        half_period: f64,
        omega_ref: f64,
        delta1: f64,
        delta2: f64,
        delta3: f64,
    ) -> Result<Self, SaddleError> {
        if !(half_period.is_finite()
            && half_period > 0.0
            && omega_ref.is_finite()
            && omega_ref > 0.0
            && delta1.is_finite()
            && delta2.is_finite()
            && delta3.is_finite()
            && delta1.abs() + delta2.abs() + delta3.abs() <= 0.95)
        {
            return Err(SaddleError::Invalid(
                "goswami_harmonic3 schedule requires positive half_period, omega_ref, and |delta1| + |delta2| + |delta3| <= 0.95"
                    .into(),
            ));
        }
        let tau_core = std::f64::consts::PI * 3.0_f64.sqrt() / omega_ref;
        let theta_prime_0 = 1.0 - delta1 - delta2 - delta3;
        let target = (half_period / tau_core) * theta_prime_0;
        let alpha = solve_sinh_over_alpha(target);
        let schedule = Self::DeformedCosineSinh3 {
            half_period,
            alpha,
            delta1,
            delta2,
            delta3,
        };
        schedule.validate()?;
        Ok(schedule)
    }

    /// Construct an undeformed `BarrierSinh` schedule (`δ_1 = δ_2 = 0`) matched
    /// to `J(0) = π √3 / ω_ref` within the range of [`solve_sinh_over_alpha`].
    pub fn barrier_sinh_matched(half_period: f64, omega_ref: f64) -> Result<Self, SaddleError> {
        if !(half_period.is_finite()
            && half_period > 0.0
            && omega_ref.is_finite()
            && omega_ref > 0.0)
        {
            return Err(SaddleError::Invalid(
                "barrier_sinh_matched requires positive half_period and omega_ref".into(),
            ));
        }
        let tau_core = std::f64::consts::PI * 3.0_f64.sqrt() / omega_ref;
        let alpha = solve_sinh_over_alpha(half_period / tau_core);
        let schedule = Self::BarrierSinh { half_period, alpha };
        schedule.validate()?;
        Ok(schedule)
    }

    /// Evaluate the deformed-cosine intermediate domain coordinate `(θ(u), θ'(u), θ''(u))`.
    pub fn deformed_cosine_phase(u: f64, delta1: f64, delta2: f64) -> (f64, f64, f64) {
        Self::deformed_cosine_phase3(u, delta1, delta2, 0.0)
    }

    /// Evaluate the 3-harmonic deformed-cosine intermediate domain coordinate `(θ(u), θ'(u), θ''(u))`.
    pub fn deformed_cosine_phase3(
        u: f64,
        delta1: f64,
        delta2: f64,
        delta3: f64,
    ) -> (f64, f64, f64) {
        let (s1, c1) = sincospi_certified(u);
        let (s2, c2) = sincospi_certified(2.0 * u);
        let (s3, c3) = sincospi_certified(3.0 * u);
        let theta =
            u - (delta1 / PI) * s1 - (delta2 / (2.0 * PI)) * s2 - (delta3 / (3.0 * PI)) * s3;
        let dtheta = 1.0 - delta1 * c1 - delta2 * c2 - delta3 * c3;
        let d2theta = PI * delta1 * s1 + 2.0 * PI * delta2 * s2 + 3.0 * PI * delta3 * s3;
        (theta, dtheta, d2theta)
    }

    /// Half-period duration `T_half = βℏ / 2`.
    pub fn half_period(self) -> f64 {
        match self {
            Self::Uniform { half_period }
            | Self::BarrierSinh { half_period, .. }
            | Self::CenteredSinh { half_period, .. }
            | Self::DeformedCosineSinh { half_period, .. }
            | Self::DeformedCosineSinh3 { half_period, .. } => half_period,
        }
    }

    /// Validate that the schedule defines a strictly increasing diffeomorphism.
    pub fn validate(self) -> Result<(), SaddleError> {
        let half = self.half_period();
        if !(half.is_finite() && half > 0.0) {
            return Err(SaddleError::Invalid(
                "chirp schedule requires a finite positive half_period".into(),
            ));
        }
        match self {
            Self::Uniform { .. } => Ok(()),
            Self::BarrierSinh { alpha, .. } => {
                if !(alpha.is_finite() && alpha >= 0.0 && alpha <= 50.0) {
                    return Err(SaddleError::Invalid(
                        "chirp alpha must be finite and in [0, 50]".into(),
                    ));
                }
                Ok(())
            }
            Self::CenteredSinh { alpha, center, .. } => {
                if !(alpha.is_finite()
                    && alpha >= 0.0
                    && alpha <= 50.0
                    && center.is_finite()
                    && (0.0..=1.0).contains(&center))
                {
                    return Err(SaddleError::Invalid(
                        "centered sinh chirp requires finite alpha in [0, 50] and center in [0, 1]"
                            .into(),
                    ));
                }
                Ok(())
            }
            Self::DeformedCosineSinh {
                alpha,
                delta1,
                delta2,
                ..
            } => {
                if !(alpha.is_finite()
                    && alpha >= 0.0
                    && alpha <= 50.0
                    && delta1.is_finite()
                    && delta2.is_finite()
                    && delta1.abs() + delta2.abs() <= 0.95)
                {
                    return Err(SaddleError::Invalid(
                        "deformed-cosine sinh chirp requires alpha in [0, 50] and |delta1| + |delta2| <= 0.95"
                            .into(),
                    ));
                }
                Ok(())
            }
            Self::DeformedCosineSinh3 {
                alpha,
                delta1,
                delta2,
                delta3,
                ..
            } => {
                if !(alpha.is_finite()
                    && alpha >= 0.0
                    && alpha <= 50.0
                    && delta1.is_finite()
                    && delta2.is_finite()
                    && delta3.is_finite()
                    && delta1.abs() + delta2.abs() + delta3.abs() <= 0.95)
                {
                    return Err(SaddleError::Invalid(
                        "3-harmonic deformed-cosine sinh chirp requires alpha in [0, 50] and |delta1| + |delta2| + |delta3| <= 0.95"
                            .into(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Physical Euclidean time `τ(u) ∈ [0, T_half]`.
    pub fn tau(self, u: f64) -> f64 {
        match self {
            Self::Uniform { half_period } => half_period * u,
            Self::BarrierSinh { half_period, alpha } => {
                if alpha.abs() < 1e-12 {
                    half_period * u
                } else {
                    half_period * sinh_certified(alpha * u) / sinh_certified(alpha)
                }
            }
            Self::CenteredSinh {
                half_period,
                alpha,
                center,
            } => {
                if alpha.abs() < 1e-12 {
                    half_period * u
                } else {
                    let s0 = sinh_certified(alpha * center);
                    let s1 = sinh_certified(alpha * (1.0 - center));
                    half_period * (sinh_certified(alpha * (u - center)) + s0) / (s1 + s0)
                }
            }
            Self::DeformedCosineSinh {
                half_period,
                alpha,
                delta1,
                delta2,
            } => {
                let (theta, _, _) = Self::deformed_cosine_phase(u, delta1, delta2);
                if alpha.abs() < 1e-12 {
                    half_period * theta
                } else {
                    half_period * sinh_certified(alpha * theta) / sinh_certified(alpha)
                }
            }
            Self::DeformedCosineSinh3 {
                half_period,
                alpha,
                delta1,
                delta2,
                delta3,
            } => {
                let (theta, _, _) = Self::deformed_cosine_phase3(u, delta1, delta2, delta3);
                if alpha.abs() < 1e-12 {
                    half_period * theta
                } else {
                    half_period * sinh_certified(alpha * theta) / sinh_certified(alpha)
                }
            }
        }
    }

    /// First derivative `J(u) = dτ/du > 0`.
    pub fn jacobian(self, u: f64) -> f64 {
        match self {
            Self::Uniform { half_period } => half_period,
            Self::BarrierSinh { half_period, alpha } => {
                if alpha.abs() < 1e-12 {
                    half_period
                } else {
                    half_period * alpha * cosh_certified(alpha * u) / sinh_certified(alpha)
                }
            }
            Self::CenteredSinh {
                half_period,
                alpha,
                center,
            } => {
                if alpha.abs() < 1e-12 {
                    half_period
                } else {
                    let s0 = sinh_certified(alpha * center);
                    let s1 = sinh_certified(alpha * (1.0 - center));
                    half_period * alpha * cosh_certified(alpha * (u - center)) / (s1 + s0)
                }
            }
            Self::DeformedCosineSinh {
                half_period,
                alpha,
                delta1,
                delta2,
            } => {
                let (theta, dtheta, _) = Self::deformed_cosine_phase(u, delta1, delta2);
                let dt_dtheta = if alpha.abs() < 1e-12 {
                    half_period
                } else {
                    half_period * alpha * cosh_certified(alpha * theta) / sinh_certified(alpha)
                };
                dt_dtheta * dtheta
            }
            Self::DeformedCosineSinh3 {
                half_period,
                alpha,
                delta1,
                delta2,
                delta3,
            } => {
                let (theta, dtheta, _) = Self::deformed_cosine_phase3(u, delta1, delta2, delta3);
                let dt_dtheta = if alpha.abs() < 1e-12 {
                    half_period
                } else {
                    half_period * alpha * cosh_certified(alpha * theta) / sinh_certified(alpha)
                };
                dt_dtheta * dtheta
            }
        }
    }

    /// Second derivative `J'(u) = d²τ/du²`.
    pub fn jacobian_prime(self, u: f64) -> f64 {
        match self {
            Self::Uniform { .. } => 0.0,
            Self::BarrierSinh { half_period, alpha } => {
                if alpha.abs() < 1e-12 {
                    0.0
                } else {
                    half_period * alpha * alpha * sinh_certified(alpha * u) / sinh_certified(alpha)
                }
            }
            Self::CenteredSinh {
                half_period,
                alpha,
                center,
            } => {
                if alpha.abs() < 1e-12 {
                    0.0
                } else {
                    let s0 = sinh_certified(alpha * center);
                    let s1 = sinh_certified(alpha * (1.0 - center));
                    half_period * alpha * alpha * sinh_certified(alpha * (u - center)) / (s1 + s0)
                }
            }
            Self::DeformedCosineSinh {
                half_period,
                alpha,
                delta1,
                delta2,
            } => {
                let (theta, dtheta, d2theta) = Self::deformed_cosine_phase(u, delta1, delta2);
                if alpha.abs() < 1e-12 {
                    half_period * d2theta
                } else {
                    let (sinh, cosh) = sinhcosh_certified(alpha * theta);
                    let scale = half_period * alpha / sinh_certified(alpha);
                    let dt_dtheta = scale * cosh;
                    let d2t_dtheta2 = scale * alpha * sinh;
                    d2t_dtheta2 * dtheta * dtheta + dt_dtheta * d2theta
                }
            }
            Self::DeformedCosineSinh3 {
                half_period,
                alpha,
                delta1,
                delta2,
                delta3,
            } => {
                let (theta, dtheta, d2theta) =
                    Self::deformed_cosine_phase3(u, delta1, delta2, delta3);
                if alpha.abs() < 1e-12 {
                    half_period * d2theta
                } else {
                    let (sinh, cosh) = sinhcosh_certified(alpha * theta);
                    let scale = half_period * alpha / sinh_certified(alpha);
                    let dt_dtheta = scale * cosh;
                    let d2t_dtheta2 = scale * alpha * sinh;
                    d2t_dtheta2 * dtheta * dtheta + dt_dtheta * d2theta
                }
            }
        }
    }

    /// Ratio `J_max / J_min` of the maximum to minimum Jacobian `dτ/du` across `u ∈ [0, 1]`.
    #[must_use]
    pub fn jacobian_aspect_ratio(&self, samples: usize) -> f64 {
        let n = samples.max(2);
        let mut j_min = f64::INFINITY;
        let mut j_max = 0.0_f64;
        for i in 0..=n {
            let u = i as f64 / n as f64;
            let j = self.jacobian(u);
            j_min = j_min.min(j);
            j_max = j_max.max(j);
        }
        j_max / j_min
    }
}

/// Boundary-condition sector on the half-period interval `u ∈ [0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HillSector {
    /// Even (Neumann) bounce sector: `ξ'(0) = ξ'(1) = 0`, spanned by
    /// `φ_0(u) = 1`, `φ_k(u) = √2 cos(k π u)` (`k = 1, ..., N − 1`).
    EvenNeumann,
    /// Odd (Dirichlet / separation) sector: `ξ(0) = ξ(1) = 0`, spanned by
    /// `ψ_k(u) = √2 sin(k π u)` (`k = 1, ..., N`).
    OddDirichlet,
}

impl HillSector {
    /// Calls `visit(k, φ_k(u), φ_k'(u))` for the first `n_modes` functions of
    /// the sector, counted from 0.
    pub(crate) fn for_each_mode(
        self,
        u: f64,
        n_modes: usize,
        mut visit: impl FnMut(usize, f64, f64),
    ) {
        let slope = |order: usize| SQRT_2 * order as f64 * PI;
        match self {
            Self::EvenNeumann => harmonics::for_each(u, n_modes, |order, sine, cosine| {
                if order == 0 {
                    visit(0, 1.0, 0.0);
                } else {
                    visit(order, SQRT_2 * cosine, -slope(order) * sine);
                }
            }),
            Self::OddDirichlet => harmonics::for_each(u, n_modes + 1, |order, sine, cosine| {
                if order > 0 {
                    visit(order - 1, SQRT_2 * sine, slope(order) * cosine);
                }
            }),
        }
    }
}

/// The first `N` basis functions of a [`HillSector`] on the `2N + 1` Lobatto
/// nodes `u_m = m / 2N` of `[0, 1]`, where [`chirped_cosine_hill`] takes the
/// Hessians.
///
/// An orbit is a matrix with one row for each node and one column for each
/// coordinate. Its coefficients have one row for each basis function.
#[derive(Clone, Debug)]
pub struct LobattoBasis {
    /// The nodes `u_m`.
    pub nodes: Vec<f64>,
    /// The quadrature weights. They sum to 1.
    pub weights: Vec<f64>,
    /// `φ_k(u_m)` in row `k` and column `m`.
    pub values: Array2<f64>,
    /// `φ_k'(u_m)` in row `k` and column `m`.
    pub slopes: Array2<f64>,
}

impl LobattoBasis {
    /// The first `n_modes` functions of `sector`, at least one.
    pub fn new(sector: HillSector, n_modes: usize) -> Self {
        let intervals = 2 * n_modes;
        let nodes: Vec<f64> = (0..=intervals)
            .map(|m| m as f64 / intervals as f64)
            .collect();
        let weights = (0..=intervals)
            .map(|m| {
                let share = if m == 0 || m == intervals { 0.5 } else { 1.0 };
                share / intervals as f64
            })
            .collect();
        let mut values = Array2::zeros((n_modes, nodes.len()));
        let mut slopes = Array2::zeros((n_modes, nodes.len()));
        for (m, u) in nodes.iter().enumerate() {
            sector.for_each_mode(*u, n_modes, |k, value, slope| {
                values[(k, m)] = value;
                slopes[(k, m)] = slope;
            });
        }
        Self {
            nodes,
            weights,
            values,
            slopes,
        }
    }

    /// The orbit `Σ_k c_k φ_k(u_m)`.
    pub fn path(&self, coefficients: &[f64], dof: usize) -> Vec<f64> {
        expand(&self.values, coefficients, dof)
    }

    /// The derivative `Σ_k c_k φ_k'(u_m)` of the orbit with respect to `u`.
    pub fn velocity(&self, coefficients: &[f64], dof: usize) -> Vec<f64> {
        expand(&self.slopes, coefficients, dof)
    }

    /// The coefficients `Σ_m w_m φ_k(u_m) q(u_m)` of the orbit `path`.
    pub fn coefficients(&self, path: &[f64], dof: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.values.nrows() * dof];
        for (out, values) in out.chunks_exact_mut(dof.max(1)).zip(self.values.rows()) {
            for (m, (value, weight)) in values.iter().zip(&self.weights).enumerate() {
                harmonics::add_scaled(out, weight * value, harmonics::row(path, dof, m));
            }
        }
        out
    }

    /// The kinetic matrix `∫ φ_k' φ_l' / J du` for the derivative `J` of the
    /// time at every node.
    pub(crate) fn stiffness(&self, jacobian: &[f64]) -> Array2<f64> {
        let weights = self.weights.iter().zip(jacobian).map(|(w, j)| w / j);
        gram(&self.slopes, &weights.collect::<Vec<_>>())
    }

    /// The metric `∫ J φ_k φ_l du` for the derivative `J` of the time at every
    /// node.
    pub(crate) fn metric(&self, jacobian: &[f64]) -> Array2<f64> {
        let weights = self.weights.iter().zip(jacobian).map(|(w, j)| w * j);
        gram(&self.values, &weights.collect::<Vec<_>>())
    }
}

/// `Σ_k c_k f_k(u_m)` with one row of `dof` numbers for each column of `table`.
fn expand(table: &Array2<f64>, coefficients: &[f64], dof: usize) -> Vec<f64> {
    let mut out = vec![0.0; table.ncols() * dof];
    for (k, values) in table.rows().into_iter().enumerate() {
        let coefficient = harmonics::row(coefficients, dof, k);
        for (out, value) in out.chunks_exact_mut(dof.max(1)).zip(values) {
            harmonics::add_scaled(out, *value, coefficient);
        }
    }
    out
}

/// `Σ_m w_m f_k(u_m) f_l(u_m)` for every two rows of `table`.
fn gram(table: &Array2<f64>, weights: &[f64]) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = table.rows().into_iter().map(|row| row.to_vec()).collect();
    let mut gram = Array2::zeros((rows.len(), rows.len()));
    for (k, row) in rows.iter().enumerate() {
        let weighted: Vec<f64> = row.iter().zip(weights).map(|(v, w)| v * w).collect();
        for (l, other) in rows.iter().enumerate().skip(k) {
            let entry = linalg::dot(&weighted, other);
            gram[(k, l)] = entry;
            gram[(l, k)] = entry;
        }
    }
    gram
}

/// Reparameterized Euclidean action and Euler–Lagrange stationarity residual
/// along a chirped half-period trajectory `Q(u_m) = q(τ(u_m))`.
#[derive(Clone, Debug)]
pub struct ChirpedActionResidual {
    /// Half-period Euclidean action `S_half[Q] = T_kin[Q] + V_pot[Q]`.
    pub half_action: f64,
    /// Kinetic half-period action `T_kin[Q] = ∫_0^1 |Q'(u)|² / (2 J(u)) du`.
    pub kinetic_half_action: f64,
    /// Potential half-period action `V_pot[Q] = ∫_0^1 J(u) V(Q(u)) du`.
    pub potential_half_action: f64,
    /// Virial / Legendre half-period imbalance `V_pot[Q] − T_kin[Q] = ½ β (∂S/∂β)|_{Q(u)}`
    /// (vanishes on a zero-energy bounce and equals `T_half · E` at turning-point energy `E`).
    pub virial_half_imbalance: f64,
    /// Abbreviated half-period action `W_half[Q] = 2 T_kin[Q] = ∫_0^1 |Q'(u)|² / J(u) du = ½ B`,
    /// which also equals the physical `L²(dτ)` norm squared of the translation zero mode `q̇ = Q'/J`.
    pub abbreviated_half_action: f64,
    /// Euler–Lagrange residual in the chirped coordinate `u`:
    /// `R_u(u) = −Q''(u)/J(u) + (J'(u)/J(u)²) Q'(u) + J(u) ∇_MW V(Q(u))`.
    pub residual_u: Array2<f64>,
    /// Physical-time Euler–Lagrange residual `R_τ(u) = R_u(u) / J(u)`.
    pub residual_tau: Array2<f64>,
    /// Maximum Euclidean norm of `R_τ(u_m)` across all interior Lobatto nodes.
    pub max_interior_residual_tau: f64,
    /// Maximum Euclidean norm in physical time of the Christoffel chirp drift force
    /// `+(J'(u_m)/J(u_m)³) Q'(u_m)` across all interior Lobatto nodes.
    pub max_interior_drift_force_tau: f64,
}

/// Evaluate the chirped half-period Euclidean action and Euler–Lagrange
/// residual on uniform Lobatto nodes `u_m = m / (M_q − 1)`.
///
/// Explicitly includes the chirp drift force `+(J'(u)/J(u)²) Q'(u)` required
/// by the chain rule `−(d/du)(Q'(u)/J(u)) = −Q''(u)/J(u) + (J'(u)/J(u)²) Q'(u)`.
pub fn chirped_euler_lagrange_residual(
    schedule: ChirpSchedule,
    weighted_path: ArrayView2<f64>,
    energies: ArrayView1<f64>,
    weighted_gradients: ArrayView2<f64>,
) -> Result<ChirpedActionResidual, SaddleError> {
    schedule.validate()?;
    let m_nodes = weighted_path.nrows();
    let dof = weighted_path.ncols();
    if m_nodes < 5
        || energies.len() != m_nodes
        || weighted_gradients.nrows() != m_nodes
        || weighted_gradients.ncols() != dof
    {
        return Err(SaddleError::Shape(
            "chirped residual requires at least 5 Lobatto nodes and matching energy/gradient shapes"
                .into(),
        ));
    }
    let h = 1.0 / (m_nodes - 1) as f64;
    let mut q_prime = Array2::zeros((m_nodes, dof));
    let mut q_second = Array2::zeros((m_nodes, dof));

    for k in 0..dof {
        // 4th-order central differences in the interior, one-sided at the ends.
        q_prime[(0, k)] = (-25.0 * weighted_path[(0, k)] + 48.0 * weighted_path[(1, k)]
            - 36.0 * weighted_path[(2, k)]
            + 16.0 * weighted_path[(3, k)]
            - 3.0 * weighted_path[(4, k)])
            / (12.0 * h);
        q_prime[(1, k)] = (-3.0 * weighted_path[(0, k)] - 10.0 * weighted_path[(1, k)]
            + 18.0 * weighted_path[(2, k)]
            - 6.0 * weighted_path[(3, k)]
            + weighted_path[(4, k)])
            / (12.0 * h);
        for m in 2..m_nodes - 2 {
            q_prime[(m, k)] = (weighted_path[(m - 2, k)] - 8.0 * weighted_path[(m - 1, k)]
                + 8.0 * weighted_path[(m + 1, k)]
                - weighted_path[(m + 2, k)])
                / (12.0 * h);
            q_second[(m, k)] = (-weighted_path[(m - 2, k)] + 16.0 * weighted_path[(m - 1, k)]
                - 30.0 * weighted_path[(m, k)]
                + 16.0 * weighted_path[(m + 1, k)]
                - weighted_path[(m + 2, k)])
                / (12.0 * h * h);
        }
        let last = m_nodes - 1;
        q_prime[(last - 1, k)] = -(-3.0 * weighted_path[(last, k)]
            - 10.0 * weighted_path[(last - 1, k)]
            + 18.0 * weighted_path[(last - 2, k)]
            - 6.0 * weighted_path[(last - 3, k)]
            + weighted_path[(last - 4, k)])
            / (12.0 * h);
        q_prime[(last, k)] = -(-25.0 * weighted_path[(last, k)]
            + 48.0 * weighted_path[(last - 1, k)]
            - 36.0 * weighted_path[(last - 2, k)]
            + 16.0 * weighted_path[(last - 3, k)]
            - 3.0 * weighted_path[(last - 4, k)])
            / (12.0 * h);
        for end in [0, 1, last - 1, last] {
            let m = end.clamp(1, last - 1);
            q_second[(end, k)] = (weighted_path[(m + 1, k)] - 2.0 * weighted_path[(m, k)]
                + weighted_path[(m - 1, k)])
                / (h * h);
        }
    }

    let mut kinetic_half_action = 0.0;
    let mut potential_half_action = 0.0;
    let mut residual_u = Array2::zeros((m_nodes, dof));
    let mut residual_tau = Array2::zeros((m_nodes, dof));
    let mut max_interior_residual_tau = 0.0_f64;
    let mut max_interior_drift_force_tau = 0.0_f64;

    for m in 0..m_nodes {
        let u = m as f64 * h;
        let w = if m == 0 || m + 1 == m_nodes {
            0.5 * h
        } else {
            h
        };
        let jac = schedule.jacobian(u);
        let jac_p = schedule.jacobian_prime(u);
        if !(jac.is_finite() && jac > 0.0 && jac_p.is_finite()) {
            return Err(SaddleError::Invalid(
                "chirp Jacobian must be finite and strictly positive at every Lobatto node".into(),
            ));
        }
        let qp_row = q_prime.row(m);
        let kinetic_sq = qp_row.dot(&qp_row);
        let v = energies[m];
        if !v.is_finite() {
            return Err(SaddleError::NonFinite("chirped path energy"));
        }
        kinetic_half_action += w * (0.5 * kinetic_sq / jac);
        potential_half_action += w * (jac * v);

        let mut res_sq_tau = 0.0_f64;
        let mut drift_sq_tau = 0.0_f64;
        for k in 0..dof {
            let g_mw = weighted_gradients[(m, k)];
            if !g_mw.is_finite() {
                return Err(SaddleError::NonFinite("chirped path gradient"));
            }
            let drift_u = (jac_p / (jac * jac)) * q_prime[(m, k)];
            let drift_tau = drift_u / jac;
            drift_sq_tau += drift_tau * drift_tau;
            let r_u = -q_second[(m, k)] / jac + drift_u + jac * g_mw;
            let r_tau = r_u / jac;
            res_sq_tau += r_tau * r_tau;
            residual_u[(m, k)] = r_u;
            residual_tau[(m, k)] = r_tau;
        }
        if m > 1 && m + 2 < m_nodes {
            max_interior_residual_tau = max_interior_residual_tau.max(res_sq_tau.sqrt());
            max_interior_drift_force_tau = max_interior_drift_force_tau.max(drift_sq_tau.sqrt());
        }
    }

    let half_action = kinetic_half_action + potential_half_action;
    let virial_half_imbalance = potential_half_action - kinetic_half_action;
    let abbreviated_half_action = 2.0 * kinetic_half_action;

    Ok(ChirpedActionResidual {
        half_action,
        kinetic_half_action,
        potential_half_action,
        virial_half_imbalance,
        abbreviated_half_action,
        residual_u,
        residual_tau,
        max_interior_residual_tau,
        max_interior_drift_force_tau,
    })
}

/// Configuration for [`chirped_cosine_hill`].
#[derive(Clone, Copy, Debug)]
pub struct ChirpedHillConfig {
    /// Time-warping schedule `u ∈ [0, 1] ↦ τ(u) ∈ [0, T_half]`.
    pub schedule: ChirpSchedule,
    /// Boundary-condition sector (`EvenNeumann` cosine or `OddDirichlet` sine).
    pub sector: HillSector,
    /// Spectral basis truncation `N` per coordinate. Requires `2N + 1` Lobatto
    /// Hessian samples.
    pub n_modes: usize,
    /// Expected Morse index (number of negative eigenvalues) for certificate
    /// verification (`Some(1)` for an undeflated bounce even sector, `Some(0)`
    /// for the odd sector).
    pub expected_negative_modes: Option<usize>,
    /// Number of smallest-magnitude physical-metric eigenvalues of `H̃` to
    /// deflate as zero modes (e.g. `1` for the time-translation mode `q̇ = Q'/J`
    /// in `OddDirichlet`).
    pub deflate_zero_modes: usize,
    /// Number of high-frequency modes summed in the WKB symbol tail `k ∈ [N, N + wkb_tail_modes)`.
    pub wkb_tail_modes: usize,
}

impl ChirpedHillConfig {
    pub fn new(schedule: ChirpSchedule, sector: HillSector, n_modes: usize) -> Self {
        let expected_negative_modes = match sector {
            HillSector::EvenNeumann => Some(1),
            HillSector::OddDirichlet => Some(0),
        };
        Self {
            schedule,
            sector,
            n_modes,
            expected_negative_modes,
            deflate_zero_modes: 0,
            wkb_tail_modes: 2048,
        }
    }

    /// The basis on the Lobatto nodes, and the derivative `J` of the time at
    /// every node.
    pub(crate) fn lobatto(&self) -> (LobattoBasis, Vec<f64>) {
        let basis = LobattoBasis::new(self.sector, self.n_modes);
        let jacobian = basis
            .nodes
            .iter()
            .map(|u| self.schedule.jacobian(*u))
            .collect();
        (basis, jacobian)
    }

    pub fn with_expected_negative_modes(mut self, expected: Option<usize>) -> Self {
        self.expected_negative_modes = expected;
        self
    }

    pub fn with_deflate_zero_modes(mut self, deflate_zero_modes: usize) -> Self {
        self.deflate_zero_modes = deflate_zero_modes;
        self
    }
}

/// Spectral fluctuation data and Fredholm determinant from [`chirped_cosine_hill`].
#[derive(Clone, Debug)]
pub struct ChirpedHillResult {
    /// Sorted eigenvalues of the whitened physical-time Hill operator
    /// `H̃ = (G_{1D}^{−1/2} ⊗ I_D) A (G_{1D}^{−1/2} ⊗ I_D)`.
    pub eigenvalues: Array1<f64>,
    /// Sorted eigenvalues of the unwhitened stiffness matrix `A`.
    pub stiffness_eigenvalues: Array1<f64>,
    /// Number of strictly negative eigenvalues (shared by `H̃` and `A` by
    /// Sylvester's law of inertia).
    pub negative_modes: usize,
    /// Smallest eigenvalue of the 1D physical-time metric `G_{1D}`.
    pub min_metric_eigenvalue: f64,
    /// Raw truncated log-determinant ratio `ln|det A / det A_0|`.
    pub log_abs_det_ratio_raw: f64,
    /// Truncated discrete trace `Tr(A_0^{−1} (A − A_0))`.
    pub trace_discrete: f64,
    /// Exact continuum Green's function trace `Tr((−d²/dτ² + W_ref)^{−1} ΔW)`
    /// evaluated via Gregory / Euler–Maclaurin Lobatto quadrature.
    pub trace_continuum: f64,
    /// Higher-order WKB pseudodifferential symbol tail `Σ_{k ≥ N} ∫ Tr[ln(I + σ_k) − σ_k] du`.
    pub wkb_tail_order2: f64,
    /// Fredholm-regularized log-determinant ratio:
    /// `ln|det_2(I + T_N)| + Tr(T_exact) + Δ_tail^{(≥2)}(N)`.
    pub log_abs_det_ratio_fredholm: f64,
    /// Signed Fredholm-regularized determinant ratio `(-1)^{negative_modes} exp(log_abs_det_ratio_fredholm)`.
    pub signed_det_ratio_fredholm: f64,
    /// Truncated discrete Hilbert–Schmidt trace `Tr(T_N²) = Tr((A_0^{−1} (A − A_0))²)`.
    pub trace_sq_discrete: f64,
    /// Continuum Hilbert–Schmidt Green's-function trace `Tr(T_exact²)` evaluated with
    /// the Kapur–Rokhlin / Euler–Maclaurin diagonal cusp correction.
    pub trace_sq_continuum: f64,
    /// Third-and-higher-order WKB symbol tail `Σ_{k ≥ N} ∫ Tr[ln(I + σ_k) − σ_k + ½ σ_k²] du`.
    pub wkb_tail_order3: f64,
    /// Higher-order Carleman–Fredholm `det_3`-regularized log-determinant ratio:
    /// `ln|det_3(I + T_N)| + Tr(T_exact) − ½ Tr(T_exact²) + Δ_tail^{(≥3)}(N)`.
    pub log_abs_det_ratio_fredholm_det3: f64,
    /// Signed `det_3`-regularized determinant ratio `(-1)^{negative_modes} exp(log_abs_det_ratio_fredholm_det3)`.
    pub signed_det_ratio_fredholm_det3: f64,
}

/// The symbol at one node in the reference eigenbasis: `B = J² ω²_α` and
/// `A = J² ΔW_αβ`, row-major.
pub(crate) fn node_symbol(
    jacobian: f64,
    reference_values: &Array1<f64>,
    projected: &Array2<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let jac_sq = jacobian * jacobian;
    let dof = reference_values.len();
    let reference: Vec<f64> = reference_values.iter().map(|w| jac_sq * w).collect();
    let mut perturbation = vec![0.0; dof * dof];
    for a in 0..dof {
        for b in 0..dof {
            perturbation[a * dof + b] = jac_sq * projected[(a, b)];
        }
    }
    (reference, perturbation)
}

/// Verify that a potential perturbation `ΔW` sampled on `2N + 1` Lobatto nodes
/// is consistent with midpoint samples `u_{m + 1/2} = (m + 0.5) / (2N)`.
///
/// An aliased perturbation such as `ΔW(u) ∝ sin²(2N π u)` vanishes on every
/// Lobatto node `u_m = m / (2N)` while shifting the true continuum determinant
/// by order one. Checking midpoint samples against the Lobatto interpolant
/// rejects such Nyquist-aliased modes.
pub fn verify_chirped_lobatto_aliasing(
    lobatto_delta_w: &[Array2<f64>],
    midpoint_delta_w: &[Array2<f64>],
    tolerance: f64,
) -> Result<f64, SaddleError> {
    if lobatto_delta_w.len() < 3 || midpoint_delta_w.len() + 1 != lobatto_delta_w.len() {
        return Err(SaddleError::Shape(
            "midpoint aliasing check requires 2N midpoint blocks for 2N + 1 Lobatto blocks".into(),
        ));
    }
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(SaddleError::Invalid(
            "aliasing tolerance must be finite and positive".into(),
        ));
    }
    let mut max_discrepancy = 0.0_f64;
    for m in 0..midpoint_delta_w.len() {
        let left = &lobatto_delta_w[m];
        let right = &lobatto_delta_w[m + 1];
        let mid = &midpoint_delta_w[m];
        if left.dim() != right.dim() || left.dim() != mid.dim() {
            return Err(SaddleError::Shape(
                "Lobatto and midpoint Hessian blocks must have identical dimensions".into(),
            ));
        }
        for ((&l, &r), &c) in left.iter().zip(right.iter()).zip(mid.iter()) {
            if !(l.is_finite() && r.is_finite() && c.is_finite()) {
                return Err(SaddleError::NonFinite("aliasing Hessian sample"));
            }
            let interp = 0.5 * (l + r);
            max_discrepancy = max_discrepancy.max((c - interp).abs());
        }
    }
    if max_discrepancy > tolerance {
        return Err(SaddleError::Invalid(format!(
            "Nyquist aliasing detected on Lobatto grid: midpoint discrepancy {max_discrepancy:.3e} exceeds {tolerance:.3e}"
        )));
    }
    Ok(max_discrepancy)
}

/// Green's function of `-d²/dτ² + ω²` on `[0, half_period]` between `t1` and
/// `t2`, with the boundary condition of `sector` at both ends.
///
/// The factors that vanish with `ω` come from [`expm1_certified`], so a soft
/// mode keeps full relative accuracy. [`chirped_cosine_hill`] and
/// [`crate::hpc::chirped_cosine_hill_hpc`] share this function, because their
/// results have to agree bit for bit.
pub(crate) fn free_green(
    sector: HillSector,
    omega: f64,
    half_period: f64,
    t1: f64,
    t2: f64,
) -> f64 {
    let t_min = t1.min(t2);
    let t_max = t1.max(t2);
    let a = -2.0 * omega * t_min;
    let b = -2.0 * omega * (half_period - t_max).max(0.0);
    let decay = exp_certified(-omega * (t_max - t_min));
    let denom = -2.0 * omega * expm1_certified(-2.0 * omega * half_period);
    let ends = match sector {
        HillSector::EvenNeumann => (1.0 + exp_certified(a)) * (1.0 + exp_certified(b)),
        HillSector::OddDirichlet => expm1_certified(a) * expm1_certified(b),
    };
    decay * ends / denom
}

/// Assemble and diagonalize the chirped cosine/sine Hill fluctuation operator,
/// returning its physical-time whitened spectrum and Fredholm-regularized
/// determinant ratio.
pub fn chirped_cosine_hill(
    config: &ChirpedHillConfig,
    hessians: &[Array2<f64>],
    reference_hessian: ArrayView2<f64>,
) -> Result<ChirpedHillResult, SaddleError> {
    config.schedule.validate()?;
    let n_modes = config.n_modes;
    if n_modes < 2 {
        return Err(SaddleError::Invalid(
            "chirped cosine Hill operator requires at least 2 spectral modes".into(),
        ));
    }
    let m_nodes = 2 * n_modes + 1;
    if hessians.len() != m_nodes {
        return Err(SaddleError::Shape(format!(
            "chirped cosine Hill with N = {n_modes} requires 2N + 1 = {m_nodes} Lobatto Hessians, got {}",
            hessians.len()
        )));
    }
    let dof = reference_hessian.nrows();
    if dof < 1 || reference_hessian.ncols() != dof {
        return Err(SaddleError::Shape(
            "reference_hessian must be a non-empty square matrix".into(),
        ));
    }
    for (m, block) in hessians.iter().enumerate() {
        if block.nrows() != dof || block.ncols() != dof {
            return Err(SaddleError::Shape(format!(
                "Hessian block at Lobatto node {m} does not match reference dimension {dof}"
            )));
        }
        for r in 0..dof {
            for c in 0..dof {
                let v = block[(r, c)];
                if !v.is_finite() {
                    return Err(SaddleError::NonFinite("Lobatto Hessian entry"));
                }
                if (v - block[(c, r)]).abs() > 1e-10 * (1.0 + v.abs()) {
                    return Err(SaddleError::Invalid(format!(
                        "Hessian block at node {m} is not symmetric"
                    )));
                }
            }
        }
    }
    for r in 0..dof {
        for c in 0..dof {
            let v = reference_hessian[(r, c)];
            if !v.is_finite() {
                return Err(SaddleError::NonFinite("reference Hessian entry"));
            }
            if (v - reference_hessian[(c, r)]).abs() > 1e-10 * (1.0 + v.abs()) {
                return Err(SaddleError::Invalid(
                    "reference_hessian must be symmetric".into(),
                ));
            }
        }
    }

    // Diagonalize reference Hessian W_ref = U diag(ω_{0,α}²) Uᵀ and check positive definiteness.
    let (ref_evals, ref_evecs) = symmetric_eigh(reference_hessian)?;
    for &ev in ref_evals.iter() {
        if !(ev.is_finite() && ev > 0.0) {
            return Err(SaddleError::Invalid(
                "reference_hessian must be strictly positive definite".into(),
            ));
        }
    }

    let h = 1.0 / (2 * n_modes) as f64;
    let (basis, jac_nodes) = config.lobatto();
    let tau_nodes: Vec<f64> = basis
        .nodes
        .iter()
        .map(|u| config.schedule.tau(*u))
        .collect();
    if jac_nodes.iter().any(|jac| !(jac.is_finite() && *jac > 0.0))
        || tau_nodes.iter().any(|tau| !tau.is_finite())
    {
        return Err(SaddleError::Invalid(
            "chirp schedule produced a non-positive or non-finite Jacobian".into(),
        ));
    }

    // 1D kinetic matrix K_{kl} = ∫ (φ_k' φ_l' / J) du and physical-time L²(dτ) metric G_{kl} = ∫ J φ_k φ_l du.
    let k_1d = basis.stiffness(&jac_nodes);
    let g_1d = basis.metric(&jac_nodes);
    let weights = &basis.weights;

    // Verify G_{1D} is strictly positive definite and build G_{1D}^{−1/2}.
    let (g_evals, g_evecs) = symmetric_eigh(g_1d.view())?;
    let min_metric_eigenvalue = g_evals[0];
    if !(min_metric_eigenvalue.is_finite() && min_metric_eigenvalue > 0.0) {
        return Err(SaddleError::Invalid(
            "physical-time metric G is not strictly positive definite".into(),
        ));
    }
    let mut g_inv_sqrt = Array2::zeros((n_modes, n_modes));
    for r in 0..n_modes {
        for c in r..n_modes {
            let mut acc = 0.0;
            for j in 0..n_modes {
                acc += g_evecs[(r, j)] * g_evecs[(c, j)] / g_evals[j].sqrt();
            }
            g_inv_sqrt[(r, c)] = acc;
            g_inv_sqrt[(c, r)] = acc;
        }
    }

    // Kronecker–Mercer 1D spectral decomposition of the whitened reference kinetic operator:
    //   K̃_{1D} = G_{1D}^{−1/2} K_{1D} G_{1D}^{−1/2} = Q_{1D} diag(μ_0, ..., μ_{N−1}) Q_{1D}^T,
    //   Φ̃ = G_{1D}^{−1/2} Φ,   Φ̂ = Q_{1D}^T Φ̃.
    // Because A_0 = K_{1D} ⊗ I_D + G_{1D} ⊗ H_ref, in the Kronecker eigenbasis Q_{1D} ⊗ U_ref
    // the whitened reference operator H̃_0 = K̃_{1D} ⊗ I_D + I_N ⊗ H_ref is diagonal with
    // eigenvalues λ_{0,(j,α)} = μ_j + ω_α² and exact discrete Galerkin Green's kernel
    //   G_{N,α}(u_m, u_n) = (Φ^T (K_{1D} + ω_α² G_{1D})^{−1} Φ)_{mn}
    //                     = Σ_{j=0}^{N−1} Φ̂_{jm} Φ̂_{jn} / (μ_j + ω_α²).
    let k_1d_tmp = k_1d.dot(&g_inv_sqrt);
    let mut k_tilde_1d = g_inv_sqrt.dot(&k_1d_tmp);
    for r in 0..n_modes {
        for c in (r + 1)..n_modes {
            let mean = 0.5 * (k_tilde_1d[(r, c)] + k_tilde_1d[(c, r)]);
            k_tilde_1d[(r, c)] = mean;
            k_tilde_1d[(c, r)] = mean;
        }
    }
    let (mu_1d, q_1d) = symmetric_eigh(k_tilde_1d.view())?;
    let phi_tilde = g_inv_sqrt.dot(&basis.values);
    let phi_hat = q_1d.t().dot(&phi_tilde);

    // Assemble the whitened Hill operator H̃ = (G_{1D}^{−1/2} ⊗ I_D) A (G_{1D}^{−1/2} ⊗ I_D)
    // directly in one pass using Φ̃ = G_{1D}^{−1/2} Φ and K̃_{1D}.
    let total_dim = n_modes * dof;
    let mut h_tilde = Array2::zeros((total_dim, total_dim));

    for k in 0..n_modes {
        for l in k..n_modes {
            let kt_val = k_tilde_1d[(k, l)];
            for alpha in 0..dof {
                for beta in 0..dof {
                    let mut vt_sum = 0.0;
                    for m in 0..m_nodes {
                        vt_sum += weights[m]
                            * jac_nodes[m]
                            * hessians[m][(alpha, beta)]
                            * phi_tilde[(k, m)]
                            * phi_tilde[(l, m)];
                    }
                    let kt_kinetic = if alpha == beta { kt_val } else { 0.0 };
                    let h_entry = kt_kinetic + vt_sum;
                    let row = k * dof + alpha;
                    let col = l * dof + beta;
                    h_tilde[(row, col)] = h_entry;
                    h_tilde[(col, row)] = h_entry;
                }
            }
        }
    }
    for r in 0..total_dim {
        for c in r + 1..total_dim {
            let mean_h = 0.5 * (h_tilde[(r, c)] + h_tilde[(c, r)]);
            h_tilde[(r, c)] = mean_h;
            h_tilde[(c, r)] = mean_h;
        }
    }

    let eigenvalues = symmetric_eigenvalues_only(h_tilde.view())?;
    let stiffness_eigenvalues = eigenvalues.clone();

    let mut h0_tilde_evals = Vec::with_capacity(total_dim);
    for &mu in mu_1d.iter() {
        for &w2 in ref_evals.iter() {
            let ev = mu + w2;
            if !(ev.is_finite() && ev > 0.0) {
                return Err(SaddleError::Invalid(
                    "reference stiffness matrix A_0 is not strictly positive definite".into(),
                ));
            }
            h0_tilde_evals.push(ev);
        }
    }
    if config.deflate_zero_modes >= total_dim {
        return Err(SaddleError::Invalid(
            "deflate_zero_modes must be strictly less than total_dim".into(),
        ));
    }
    for &ev in eigenvalues.iter() {
        if !ev.is_finite() {
            return Err(SaddleError::NonFinite("chirped Hill eigenvalue"));
        }
    }

    // Identify the `deflate_zero_modes` smallest-magnitude physical-metric eigenvalues of `H̃`.
    let mut order: Vec<usize> = (0..total_dim).collect();
    order.sort_by(|&i, &j| {
        eigenvalues[i]
            .abs()
            .partial_cmp(&eigenvalues[j].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut is_deflated = vec![false; total_dim];
    for &idx in order.iter().take(config.deflate_zero_modes) {
        is_deflated[idx] = true;
    }

    let mut neg_h = 0usize;
    for i in 0..total_dim {
        if is_deflated[i] {
            continue;
        }
        let ev = eigenvalues[i];
        if ev.abs() <= 1e-14 {
            return Err(SaddleError::Invalid(
                "chirped Hill operator has a vanishing retained eigenvalue".into(),
            ));
        }
        if ev < 0.0 {
            neg_h += 1;
        }
    }

    if let Some(expected) = config.expected_negative_modes {
        if neg_h != expected {
            return Err(SaddleError::Invalid(format!(
                "chirped Hill Morse index mismatch: expected {expected} negative modes, got {neg_h}"
            )));
        }
    }

    // Raw log|det' H̃ / det H̃_0|.
    // Because A = (G_{1D}^{1/2} ⊗ I_D) H̃ (G_{1D}^{1/2} ⊗ I_D) and A_0 = (G_{1D}^{1/2} ⊗ I_D) H̃_0 (G_{1D}^{1/2} ⊗ I_D),
    // det A / det A_0 = det H̃ / det H̃_0 identically.
    let log_det_h0: f64 = h0_tilde_evals.iter().map(|&ev| ln_certified(ev)).sum();
    let log_det_h_kept: f64 = (0..total_dim)
        .filter(|&i| !is_deflated[i])
        .map(|i| ln_certified(eigenvalues[i].abs()))
        .sum();
    let log_abs_det_ratio_raw = log_det_h_kept - log_det_h0;

    // Precompute ΔW(u_m) projected into the W_ref eigenbasis: dw_proj[m][(alpha, beta)].
    let mut dw_proj: Vec<Array2<f64>> = Vec::with_capacity(m_nodes);
    for m in 0..m_nodes {
        let dw_m = &hessians[m] - &reference_hessian;
        let tmp = dw_m.dot(&ref_evecs);
        dw_proj.push(ref_evecs.t().dot(&tmp));
    }

    // Precompute the D discrete Galerkin Green's matrices G_{N,α}(u_m, u_n) = Σ_j Φ̂_{jm} Φ̂_{jn} / (μ_j + ω_α²).
    let mut g_disc: Vec<Array2<f64>> = Vec::with_capacity(dof);
    for alpha in 0..dof {
        let w2 = ref_evals[alpha];
        let mut g_na = Array2::zeros((m_nodes, m_nodes));
        for m in 0..m_nodes {
            for n in m..m_nodes {
                let mut s = 0.0;
                for j in 0..n_modes {
                    s += (phi_hat[(j, m)] * phi_hat[(j, n)]) / (mu_1d[j] + w2);
                }
                g_na[(m, n)] = s;
                g_na[(n, m)] = s;
            }
        }
        g_disc.push(g_na);
    }

    // Discrete truncated traces Tr(T_N) = Tr(A_0^{−1} ΔA) and Tr(T_N²) = Tr((A_0^{−1} ΔA)²)
    // via the exact Kronecker–Mercer Green's identity.
    let mut trace_discrete = 0.0;
    for alpha in 0..dof {
        for m in 0..m_nodes {
            trace_discrete +=
                weights[m] * jac_nodes[m] * g_disc[alpha][(m, m)] * dw_proj[m][(alpha, alpha)];
        }
    }
    let mut trace_sq_discrete = 0.0;
    for m in 0..m_nodes {
        let wm_jm = weights[m] * jac_nodes[m];
        for n in m..m_nodes {
            let wn_jn = weights[n] * jac_nodes[n];
            let pair_weight = if m == n {
                wm_jm * wn_jn
            } else {
                2.0 * wm_jm * wn_jn
            };
            let mut mode_sum = 0.0;
            for alpha in 0..dof {
                let g_a = g_disc[alpha][(m, n)];
                for beta in 0..dof {
                    let g_b = g_disc[beta][(m, n)];
                    mode_sum += g_a * g_b * dw_proj[m][(alpha, beta)] * dw_proj[n][(beta, alpha)];
                }
            }
            trace_sq_discrete += pair_weight * mode_sum;
        }
    }

    // Continuum Green's function trace Tr(T_exact) via 6th-order Gregory / Euler–Maclaurin
    // quadrature on the 2N + 1 Lobatto nodes.
    let half_period = config.schedule.half_period();
    let mut trace_continuum = 0.0;
    for alpha in 0..dof {
        let omega = ref_evals[alpha].sqrt();
        let mut integrand = vec![0.0; m_nodes];
        let mut trap = 0.0;
        for m in 0..m_nodes {
            let dw_aa = dw_proj[m][(alpha, alpha)];
            let g0_diag = free_green(
                config.sector,
                omega,
                half_period,
                tau_nodes[m],
                tau_nodes[m],
            );
            let val = jac_nodes[m] * g0_diag * dw_aa;
            integrand[m] = val;
            trap += weights[m] * val;
        }
        // 6-point Euler–Maclaurin endpoint derivative correction for O(h^6) accuracy.
        let em_correction = if m_nodes >= 6 {
            let d1_0 = (-137.0 * integrand[0] + 300.0 * integrand[1] - 300.0 * integrand[2]
                + 200.0 * integrand[3]
                - 75.0 * integrand[4]
                + 12.0 * integrand[5])
                / (60.0 * h);
            let d1_1 = -(-137.0 * integrand[m_nodes - 1] + 300.0 * integrand[m_nodes - 2]
                - 300.0 * integrand[m_nodes - 3]
                + 200.0 * integrand[m_nodes - 4]
                - 75.0 * integrand[m_nodes - 5]
                + 12.0 * integrand[m_nodes - 6])
                / (60.0 * h);
            let d3_0 = (-17.0 * integrand[0] + 71.0 * integrand[1] - 118.0 * integrand[2]
                + 98.0 * integrand[3]
                - 41.0 * integrand[4]
                + 7.0 * integrand[5])
                / (4.0 * h * h * h);
            let d3_1 = -(-17.0 * integrand[m_nodes - 1] + 71.0 * integrand[m_nodes - 2]
                - 118.0 * integrand[m_nodes - 3]
                + 98.0 * integrand[m_nodes - 4]
                - 41.0 * integrand[m_nodes - 5]
                + 7.0 * integrand[m_nodes - 6])
                / (4.0 * h * h * h);
            -(h * h / 12.0) * (d1_1 - d1_0) + (h.powi(4) / 720.0) * (d3_1 - d3_0)
        } else {
            0.0
        };
        trace_continuum += trap + em_correction;
    }

    // Continuum Hilbert–Schmidt trace Tr(T_exact²) with Kapur–Rokhlin diagonal cusp correction.
    // Precompute the D continuum Green's matrices G_{0,α}(τ_m, τ_n) once (D M² evaluations instead of 2 D² M²).
    let mut g_cont: Vec<Array2<f64>> = Vec::with_capacity(dof);
    for alpha in 0..dof {
        let omega = ref_evals[alpha].sqrt();
        let mut g_0a = Array2::zeros((m_nodes, m_nodes));
        for m in 0..m_nodes {
            for n in m..m_nodes {
                let val = free_green(
                    config.sector,
                    omega,
                    half_period,
                    tau_nodes[m],
                    tau_nodes[n],
                );
                g_0a[(m, n)] = val;
                g_0a[(n, m)] = val;
            }
        }
        g_cont.push(g_0a);
    }

    let mut trace_sq_continuum = 0.0;
    for m in 0..m_nodes {
        let wm = weights[m];
        let jm = jac_nodes[m];
        let jm_cubed = jm * jm * jm;
        let interior = m > 0 && m + 1 < m_nodes;
        for n in m..m_nodes {
            let wn_jn = weights[n] * jac_nodes[n];
            let pair_weight = if m == n {
                wm * jm * wn_jn
            } else {
                2.0 * wm * jm * wn_jn
            };
            let mut mode_sum = 0.0;
            for alpha in 0..dof {
                let g_a = g_cont[alpha][(m, n)];
                for beta in 0..dof {
                    let g_b = g_cont[beta][(m, n)];
                    mode_sum += g_a * g_b * dw_proj[m][(alpha, beta)] * dw_proj[n][(beta, alpha)];
                }
            }
            trace_sq_continuum += pair_weight * mode_sum;
        }
        if interior {
            let mut cusp_sum = 0.0;
            for alpha in 0..dof {
                let g_a_diag = g_cont[alpha][(m, m)];
                for beta in 0..dof {
                    let g_b_diag = g_cont[beta][(m, m)];
                    let dw_ab_m = dw_proj[m][(alpha, beta)];
                    cusp_sum += (g_a_diag + g_b_diag) * jm_cubed * (dw_ab_m * dw_ab_m);
                }
            }
            trace_sq_continuum -= wm * (h * h / 12.0) * cusp_sum;
        }
    }

    // Exact symbol tails for modes k ≥ N with the full projected
    // perturbation, A = J² ΔW and B = J² diag(ω²) in the reference basis:
    //   Δ_tail^{(≥2)}(N) = Σ_{k ≥ N} ∫_0^1 [ln det(I + σ_k(u)) − tr σ_k(u)] du,
    //   Δ_tail^{(≥3)}(N) = Σ_{k ≥ N} ∫_0^1 [… + ½ tr σ_k(u)²] du,
    // σ_k = (π²k² + B)^{−1} A (see `crate::symbol_tail`).
    let mut wkb_tail_order2 = 0.0;
    let mut wkb_tail_order3 = 0.0;
    if config.wkb_tail_modes > 0 {
        let k_start = match config.sector {
            HillSector::EvenNeumann => n_modes,
            HillSector::OddDirichlet => n_modes + 1,
        };
        for m in 0..m_nodes {
            let (reference, perturbation) = node_symbol(jac_nodes[m], &ref_evals, &dw_proj[m]);
            let tail = crate::symbol_tail::symbol_tail(k_start, &reference, &perturbation)
                .map_err(|e| SaddleError::Invalid(format!("symbol tail at node {m}: {e}")))?;
            wkb_tail_order2 += weights[m] * tail.order2;
            wkb_tail_order3 += weights[m] * tail.order3;
        }
    }

    let log_det2 = log_abs_det_ratio_raw - trace_discrete;
    let log_abs_det_ratio_fredholm = log_det2 + trace_continuum + wkb_tail_order2;
    let sign = if neg_h % 2 == 1 { -1.0 } else { 1.0 };
    let signed_det_ratio_fredholm = sign * exp_certified(log_abs_det_ratio_fredholm);

    let log_det3 = log_det2 + 0.5 * trace_sq_discrete;
    let log_abs_det_ratio_fredholm_det3 =
        log_det3 + trace_continuum - 0.5 * trace_sq_continuum + wkb_tail_order3;
    let signed_det_ratio_fredholm_det3 = sign * exp_certified(log_abs_det_ratio_fredholm_det3);

    Ok(ChirpedHillResult {
        eigenvalues,
        stiffness_eigenvalues,
        negative_modes: neg_h,
        min_metric_eigenvalue,
        log_abs_det_ratio_raw,
        trace_discrete,
        trace_continuum,
        wkb_tail_order2,
        log_abs_det_ratio_fredholm,
        signed_det_ratio_fredholm,
        trace_sq_discrete,
        trace_sq_continuum,
        wkb_tail_order3,
        log_abs_det_ratio_fredholm_det3,
        signed_det_ratio_fredholm_det3,
    })
}

/// Self-contained Householder tridiagonalization + Wilkinson-shifted QL
/// symmetric eigensolver (`tred2` + `tql2`), returning ascending eigenvalues
/// and orthonormal eigenvector columns.
pub(crate) fn symmetric_eigh(
    matrix: ArrayView2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SaddleError::Shape(
            "symmetric_eigh requires a non-empty square matrix".into(),
        ));
    }
    let mut z = matrix.to_owned();
    let mut d: Array1<f64> = Array1::zeros(n);
    let mut e: Array1<f64> = Array1::zeros(n);

    // Householder reduction to symmetric tridiagonal form.
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[(i, k)].abs();
            }
            if scale == 0.0 {
                e[i] = z[(i, l)];
            } else {
                for k in 0..=l {
                    z[(i, k)] /= scale;
                    h += z[(i, k)] * z[(i, k)];
                }
                let f = z[(i, l)];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[(i, l)] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    z[(j, i)] = z[(i, j)] / h;
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += z[(j, k)] * z[(i, k)];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[(k, j)] * z[(i, k)];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[(i, j)];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = z[(i, j)];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        z[(j, k)] -= f_j * e[k] + g_j * z[(i, k)];
                    }
                }
            }
        } else {
            e[i] = z[(i, l)];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        let l = i;
        if d[i] != 0.0 {
            for j in 0..l {
                let mut g = 0.0;
                for k in 0..l {
                    g += z[(i, k)] * z[(k, j)];
                }
                for k in 0..l {
                    z[(k, j)] -= g * z[(k, i)];
                }
            }
        }
        d[i] = z[(i, i)];
        z[(i, i)] = 1.0;
        for j in 0..l {
            z[(j, i)] = 0.0;
            z[(i, j)] = 0.0;
        }
    }

    // Implicit QL iteration with Wilkinson shift.
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return Err(SaddleError::Stalled(
                    "symmetric_eigh QL iteration exceeded 60 sweeps".into(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = hypot_certified(g, 1.0);
            let signed_r = if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / (g + signed_r);
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut underflow = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r_i = hypot_certified(f, g);
                e[i + 1] = r_i;
                if r_i == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r_i;
                c = g / r_i;
                g = d[i + 1] - p;
                let r_d = (d[i] - g) * s + 2.0 * c * b;
                p = s * r_d;
                d[i + 1] = g + p;
                g = c * r_d - b;
                for k in 0..n {
                    let f_vec = z[(k, i + 1)];
                    z[(k, i + 1)] = s * z[(k, i)] + c * f_vec;
                    z[(k, i)] = c * z[(k, i)] - s * f_vec;
                }
            }
            if !underflow {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    // Sort eigenvalues ascending and permute eigenvector columns accordingly.
    for i in 0..n {
        let mut p_idx = i;
        let mut p_val = d[i];
        for j in (i + 1)..n {
            if d[j] < p_val {
                p_idx = j;
                p_val = d[j];
            }
        }
        if p_idx != i {
            d[p_idx] = d[i];
            d[i] = p_val;
            for k in 0..n {
                let tmp = z[(k, i)];
                z[(k, i)] = z[(k, p_idx)];
                z[(k, p_idx)] = tmp;
            }
        }
    }

    Ok((d, z))
}

/// Eigenvalues-only Householder tridiagonalization + Wilkinson-shifted QL (`tred1` + `tql1`).
///
/// Omits the `O(n³)` orthogonal eigenvector accumulation and `3 n³` QL eigenvector
/// rotations while executing the exact same floating-point instructions for `(d, e)`
/// as [`symmetric_eigh`], yielding bit-identical ascending eigenvalues in `~6.5×` fewer flops.
pub(crate) fn symmetric_eigenvalues_only(
    matrix: ArrayView2<f64>,
) -> Result<Array1<f64>, SaddleError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SaddleError::Shape(
            "symmetric_eigenvalues_only requires a non-empty square matrix".into(),
        ));
    }
    let mut z = matrix.to_owned();
    let mut d: Array1<f64> = Array1::zeros(n);
    let mut e: Array1<f64> = Array1::zeros(n);

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[(i, k)].abs();
            }
            if scale == 0.0 {
                e[i] = z[(i, l)];
            } else {
                for k in 0..=l {
                    z[(i, k)] /= scale;
                    h += z[(i, k)] * z[(i, k)];
                }
                let f = z[(i, l)];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[(i, l)] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += z[(j, k)] * z[(i, k)];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[(k, j)] * z[(i, k)];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[(i, j)];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = z[(i, j)];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        z[(j, k)] -= f_j * e[k] + g_j * z[(i, k)];
                    }
                }
            }
        } else {
            e[i] = z[(i, l)];
        }
        d[i] = z[(i, i)];
    }
    d[0] = z[(0, 0)];
    e[0] = 0.0;
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return Err(SaddleError::Stalled(
                    "symmetric_eigenvalues_only QL iteration exceeded 60 sweeps".into(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = hypot_certified(g, 1.0);
            let signed_r = if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / (g + signed_r);
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut underflow = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r_i = hypot_certified(f, g);
                e[i + 1] = r_i;
                if r_i == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r_i;
                c = g / r_i;
                g = d[i + 1] - p;
                let r_d = (d[i] - g) * s + 2.0 * c * b;
                p = s * r_d;
                d[i + 1] = g + p;
                g = c * r_d - b;
            }
            if !underflow {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    for i in 0..n {
        let mut p_idx = i;
        let mut p_val = d[i];
        for j in (i + 1)..n {
            if d[j] < p_val {
                p_idx = j;
                p_val = d[j];
            }
        }
        if p_idx != i {
            d[p_idx] = d[i];
            d[i] = p_val;
        }
    }

    Ok(d)
}

// ============================================================================
// Goswami Factor for Fixed-Energy LI-NEB & Instanton Paths
// ============================================================================

/// Semiclassical orbit family classified by the Goswami factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrbitFamily {
    /// `E ≤ V_R`: below the reactant zero-point/electronic floor; closed channel.
    BelowThreshold,
    /// Deep-tunnelling regime (`E` near the reactant well bottom or large `S_0 / ℏ`).
    DeepTunnelling,
    /// Intermediate curved-barrier tunnelling governed by Dunham anharmonicity.
    ShallowCurvedTunnelling,
    /// Near-top barrier regime (`ΔE_‡ = V_‡ − E ≪ ΔV_‡`) where primitive WKB
    /// overpredicts transmission by up to `2×` and Kemble+Dunham saturates smoothly.
    NearTopThreshold,
    /// `E ≥ V_‡`: above-barrier regime.
    AboveBarrier,
}

/// Desingularized turning-point quadrature result on `[s_L, s_R]`.
#[derive(Clone, Copy, Debug)]
pub struct TurningQuadrature {
    /// One-way abbreviated action `W(E) = ∫_{s_L}^{s_R} √(2(V(s) − E)) ds`.
    pub one_way_action: f64,
    /// Round-trip bounce action `S_0(E) = 2 W(E)`.
    pub bounce_action: f64,
    /// Half period `τ_half(E) = −∂W/∂E = ∫_{s_L}^{s_R} ds / √(2(V(s) − E))`.
    pub half_period: f64,
    /// Second-order Abel–WKB action moment `I_3(E) = ∫_{s_L}^{s_R} [2(V(s) − E)]^{3/2} ds`,
    /// satisfying the exact differential hierarchy `dI_3/dE = −3 W(E)`.
    pub moment_i3: f64,
    /// Third-order Abel–WKB action moment `I_5(E) = ∫_{s_L}^{s_R} [2(V(s) − E)]^{5/2} ds`,
    /// satisfying `dI_5/dE = −5 I_3(E)`.
    pub moment_i5: f64,
}

/// Evaluate `W(E)`, `τ_half(E)`, `I_3(E)`, and `I_5(E)` across a turning bracket `[s_left, s_right]`
/// (`V(s_left) = V(s_right) = E`) using the midpoint trigonometric substitution
/// `s(ϑ) = ½(s_L + s_R) − ½(s_R − s_L) cos ϑ`, `ds = ½(s_R − s_L) sin ϑ dϑ`,
/// which analytically cancels the `1/√(V − E) ∝ 1/sin ϑ` turning-point singularity
/// and yields geometric (`O(e^{−2ρ M})`) midpoint-rule convergence for all moments
/// at zero extra potential evaluations. The sums are those of
/// [`rginstanton::desingularized_turning_quadrature`].
pub fn desingularized_turning_quadrature(
    s_left: f64,
    s_right: f64,
    energy: f64,
    samples: usize,
    potential: impl Fn(f64) -> f64,
) -> Result<TurningQuadrature, SaddleError> {
    let quad =
        rginstanton::desingularized_turning_quadrature(s_left, s_right, energy, samples, potential)
            .map_err(|error| match error {
                rginstanton::SaddleError::NonFinite(name) => SaddleError::NonFinite(name),
                rginstanton::SaddleError::Invalid(reason) => SaddleError::Invalid(reason),
                other => SaddleError::Invalid(other.to_string()),
            })?;
    Ok(TurningQuadrature {
        one_way_action: quad.one_way_action,
        bounce_action: quad.bounce_action,
        half_period: quad.half_period,
        moment_i3: quad.moment_i3,
        moment_i5: quad.moment_i5,
    })
}

/// Analytical regularized action and half-period tail `(ΔW_tail, Δτ_half_tail)`
/// for an endpoint that terminates at `V_end > E` (e.g. near a deep-tunnelling
/// well bottom or finite-tolerance endpoint).
///
/// Exact on a linear turning ramp (`ΔW = √2 / (3 |g_∥|) δV^{3/2}`,
/// `Δτ_half = √(2 δV) / |g_∥|`) and smoothly bounded when `|g_∥| → 0` at a
/// stationary reactant minimum via `g_eff = √(g_∥² + (4/9) κ_well δV + g_floor²)`.
pub fn deep_tunnelling_endpoint_tail(
    end_energy_gap: f64,
    parallel_force: f64,
    well_curvature: f64,
    floor_gradient: f64,
) -> Result<(f64, f64), SaddleError> {
    if !(end_energy_gap.is_finite()
        && parallel_force.is_finite()
        && well_curvature.is_finite()
        && floor_gradient.is_finite()
        && floor_gradient >= 0.0)
    {
        return Err(SaddleError::Invalid(
            "endpoint tail parameters must be finite with non-negative floor_gradient".into(),
        ));
    }
    if end_energy_gap <= 0.0 {
        return Ok((0.0, 0.0));
    }
    let curv_term = (4.0 / 9.0) * well_curvature.max(0.0) * end_energy_gap;
    let g_eff =
        (parallel_force * parallel_force + curv_term + floor_gradient * floor_gradient).sqrt();
    if !(g_eff.is_finite() && g_eff > 0.0) {
        return Err(SaddleError::Invalid(
            "effective endpoint slope vanishes without a positive floor or curvature".into(),
        ));
    }
    let dw_tail = (2.0_f64.sqrt() / 3.0) * pow_certified(end_energy_gap, 1.5) / g_eff;
    let dtau_tail = (2.0 * end_energy_gap).sqrt() / g_eff;
    Ok((dw_tail, dtau_tail))
}

/// Inputs to [`goswami_factor`].
#[derive(Clone, Copy, Debug)]
pub struct GoswamiInput {
    /// Tunnelling energy `E`.
    pub energy: f64,
    /// Barrier top (saddle) energy `V_‡`.
    pub barrier_energy: f64,
    /// Reactant well minimum energy `V_R`.
    pub reactant_energy: f64,
    /// Measured one-way abbreviated action `W_raw(E) = ∫ √(2(V − E)) ds`.
    pub one_way_action: f64,
    /// Measured half period `τ_half_raw(E) = −∂W/∂E`.
    pub half_period: f64,
    /// Optional second-order Abel–WKB action moment `I_3(E) = ∫ [2(V(s) − E)]^{3/2} ds`.
    /// When provided, activates the two-moment conformal Abel–Dunham reconstruction
    /// that eliminates `O(ε)` non-Eckart anharmonicity errors for arbitrary `(a_4, a_6)`.
    pub moment_i3: Option<f64>,
    /// Reduced Planck constant `ℏ`.
    pub hbar: f64,
    /// Optional endpoint energy gaps `δV_end = max(V_end − E, 0)` at the two ends.
    pub endpoint_gaps: [f64; 2],
    /// Parallel gradient magnitudes `|g_∥|` at the two ends.
    pub endpoint_parallel_forces: [f64; 2],
    /// Local well curvatures `κ_well` at the two ends.
    pub endpoint_curvatures: [f64; 2],
    /// Deep-tunnelling gradient floor `g_floor = 0.1 |f_neighbour|`.
    pub floor_gradient: f64,
}

impl GoswamiInput {
    pub fn new(
        energy: f64,
        barrier_energy: f64,
        reactant_energy: f64,
        one_way_action: f64,
        half_period: f64,
        hbar: f64,
    ) -> Self {
        Self {
            energy,
            barrier_energy,
            reactant_energy,
            one_way_action,
            half_period,
            moment_i3: None,
            hbar,
            endpoint_gaps: [0.0; 2],
            endpoint_parallel_forces: [1.0; 2],
            endpoint_curvatures: [0.0; 2],
            floor_gradient: 0.0,
        }
    }

    /// Construct a [`GoswamiInput`] directly from a [`TurningQuadrature`], including
    /// the higher-order Abel–WKB moment `I_3(E)` for two-moment Dunham reconstruction.
    pub fn from_turning_quadrature(
        energy: f64,
        barrier_energy: f64,
        reactant_energy: f64,
        quad: &TurningQuadrature,
        hbar: f64,
    ) -> Self {
        Self::new(
            energy,
            barrier_energy,
            reactant_energy,
            quad.one_way_action,
            quad.half_period,
            hbar,
        )
        .with_moment_i3(quad.moment_i3)
    }

    /// Attach the second-order Abel–WKB moment `I_3(E) = ∫ [2(V − E)]^{3/2} ds`.
    pub fn with_moment_i3(mut self, moment_i3: f64) -> Self {
        self.moment_i3 = Some(moment_i3);
        self
    }

    pub fn with_endpoint_tails(
        mut self,
        endpoint_gaps: [f64; 2],
        endpoint_parallel_forces: [f64; 2],
        endpoint_curvatures: [f64; 2],
        floor_gradient: f64,
    ) -> Self {
        self.endpoint_gaps = endpoint_gaps;
        self.endpoint_parallel_forces = endpoint_parallel_forces;
        self.endpoint_curvatures = endpoint_curvatures;
        self.floor_gradient = floor_gradient;
        self
    }
}

/// Non-parametric Goswami factor `G(E) = exp(ln G(E))` and associated invariants.
///
/// Multiplying the primitive WKB transmission `exp(−2 W_raw(E) / ℏ)` by `G(E)`
/// gives the uniform anharmonic transmission probability
/// `P_Goswami(E) = exp(−2 W_raw(E) / ℏ) · G(E) = 1 / (1 + exp(σ_eff(E)))`.
#[derive(Clone, Copy, Debug)]
pub struct GoswamiFactor {
    /// Dimensionless log correction `ln G(E) = S_0^raw / ℏ − ln(1 + exp(σ_eff))`.
    pub log_g: f64,
    /// Multiplicative Goswami factor `G(E) = exp(ln G(E))`.
    pub g: f64,
    /// Uniform anharmonic transmission probability `P_Goswami(E) = 1 / (1 + exp(σ_eff))`.
    pub transmission: f64,
    /// Primitive WKB transmission `exp(−S_0^raw / ℏ)`.
    pub primitive_wkb: f64,
    /// Raw round-trip bounce action `S_0^raw = 2 W_raw`.
    pub bounce_action_raw: f64,
    /// Endpoint-tail-corrected round-trip bounce action `S_0^corr = 2 (W_raw + ΔW_tail)`.
    pub bounce_action_corrected: f64,
    /// Endpoint-tail-corrected half period `τ_half^corr = τ_half_raw + Δτ_tail`.
    pub half_period_corrected: f64,
    /// Dimensionless shape invariant `η_shape = S_0^corr / (2 ΔE_‡ τ_half^corr)`
    /// (`1/2` for a parabolic top, `< 1/2` for softening barriers such as Eckart/Gaussian).
    pub eta_shape: f64,
    /// Optional second-order dimensionless Abel–WKB shape invariant
    /// `η_2 = I_3 / (3 ΔE_‡ W)` (`1/2` on a parabola, `(2r + 1)/(3(r + 1))` on Eckart).
    pub eta2_shape: Option<f64>,
    /// Eckart-null two-moment residual `d_1 − 3 d_2 = ((17 a_4² + 20 a_6)/128) ε² + O(ε³)`,
    /// which vanishes identically to all orders in `ε` on both Parabolic and Eckart barriers.
    pub eckart_null_residual: f64,
    /// Effective barrier shape exponent `p_eff = 2 η_shape / (1 − η_shape)`.
    pub effective_exponent: f64,
    /// Derivative-free anharmonicity weight `w_anh` (`0` on a parabola,
    /// `1` on an Eckart barrier, `3/4` on a Gaussian barrier near the top).
    pub anharmonic_weight: f64,
    /// Dunham / Eckart exponent shift `Δσ_Dunham(E)`.
    pub delta_sigma_dunham: f64,
    /// Effective reduced barrier action `σ_eff(E) = S_0^corr / ℏ + Δσ_Dunham(E)`.
    pub sigma_eff: f64,
    /// Classified semiclassical orbit family.
    pub orbit_family: OrbitFamily,
    /// Whether `action_consistency` passed all Legendre and convexity bounds.
    pub action_consistency: bool,
}

/// Compute the Goswami factor `G(E) = exp(ln G(E))` and verify `action_consistency`.
pub fn goswami_factor(input: &GoswamiInput) -> Result<GoswamiFactor, SaddleError> {
    if !(input.energy.is_finite()
        && input.barrier_energy.is_finite()
        && input.reactant_energy.is_finite()
        && input.one_way_action.is_finite()
        && input.half_period.is_finite()
        && input.hbar.is_finite()
        && input.hbar > 0.0)
    {
        return Err(SaddleError::Invalid(
            "goswami_factor requires finite energies, action, half_period, and positive hbar"
                .into(),
        ));
    }
    let delta_v_barrier = input.barrier_energy - input.reactant_energy;
    if !(delta_v_barrier > 0.0) {
        return Err(SaddleError::Invalid(
            "goswami_factor requires barrier_energy > reactant_energy".into(),
        ));
    }
    if input.one_way_action < 0.0 || input.half_period <= 0.0 {
        return Err(SaddleError::Invalid(
            "goswami action_consistency failed: negative action or non-positive half_period".into(),
        ));
    }

    // Handle closed channel (E ≤ V_R) and above-barrier (E ≥ V_‡) limits cleanly.
    if input.energy <= input.reactant_energy {
        return Err(SaddleError::Invalid(
            "goswami action_consistency failed: energy lies at or below reactant_energy".into(),
        ));
    }
    if input.energy >= input.barrier_energy {
        return Err(SaddleError::Invalid(
            "goswami action_consistency failed: sub-barrier path requires energy < barrier_energy"
                .into(),
        ));
    }

    let mut dw_tail_total = 0.0;
    let mut dtau_tail_total = 0.0;
    for end in 0..2 {
        if input.endpoint_gaps[end] > 0.0 {
            let (dw, dt) = deep_tunnelling_endpoint_tail(
                input.endpoint_gaps[end],
                input.endpoint_parallel_forces[end],
                input.endpoint_curvatures[end],
                input.floor_gradient,
            )?;
            dw_tail_total += dw;
            dtau_tail_total += dt;
        }
    }

    let one_way_action_corr = input.one_way_action + dw_tail_total;
    let bounce_action_raw = 2.0 * input.one_way_action;
    let bounce_action_corrected = 2.0 * one_way_action_corr;
    let half_period_corrected = input.half_period + dtau_tail_total;
    let delta_e_top = input.barrier_energy - input.energy;
    let delta_e_reactant = input.energy - input.reactant_energy;
    let eps = (delta_e_top / delta_v_barrier).clamp(1e-15, 1.0);

    // Dimensionless shape index η_shape = S_0 / (2 ΔE_‡ τ_full) = W / (2 ΔE_‡ τ_half).
    let eta_shape = bounce_action_corrected / (4.0 * delta_e_top * half_period_corrected);
    // By Cauchy–Schwarz and barrier convexity, η_shape ∈ (0, 1) for any single-peaked barrier.
    if !(eta_shape.is_finite() && eta_shape > 0.05 && eta_shape < 0.98) {
        return Err(SaddleError::Invalid(format!(
            "goswami action_consistency failed: shape invariant eta_shape = {eta_shape:.4} is outside the physical convexity window (0.05, 0.98)"
        )));
    }
    let effective_exponent = 2.0 * eta_shape / (1.0 - eta_shape);

    // Derivative-free Dunham / Eckart invariants (with full bounce period τ_full = 2 τ_half):
    // r = √(ΔE_R / ΔV_‡), α_E = ΔE_R τ_full / ℏ = 2 ΔE_R τ_half / ℏ, B_0 = S_0 / (2ℏ) + α_E.
    let r = (delta_e_reactant / delta_v_barrier).clamp(0.0, 1.0).sqrt();
    let alpha_e = 2.0 * delta_e_reactant * half_period_corrected / input.hbar;
    let b0 = 0.5 * bounce_action_corrected / input.hbar + alpha_e;
    let d1 = 1.0 - 2.0 * eta_shape;
    // (1 − r)/(1 + r) without the cancellation of 1 − r at the top.
    let zeta = delta_e_top / delta_v_barrier / ((1.0 + r) * (1.0 + r));

    let (eta2_shape, eckart_null_residual, anharmonic_weight) = if let Some(i3) = input.moment_i3 {
        if !(i3.is_finite() && i3 > 0.0 && one_way_action_corr > 0.0) {
            return Err(SaddleError::Invalid(
                "goswami_factor requires finite positive moment_i3 and action".into(),
            ));
        }
        let eta2 = i3 / (3.0 * delta_e_top * one_way_action_corr);
        if !(eta2.is_finite() && eta2 > 0.05 && eta2 < 0.98) {
            return Err(SaddleError::Invalid(format!(
                "goswami action_consistency failed: second shape invariant eta2_shape = {eta2:.4} is outside (0.05, 0.98)"
            )));
        }
        let d2 = 1.0 - 2.0 * eta2;
        let eckart_null = d1 - 3.0 * d2;
        if zeta > 1e-12 {
            // Two-moment conformal Abel–Dunham reconstruction:
            //   q_1 = 3(4 d_2 − d_1) = x + 2 x² + O(ε³) with x = (3/8) a_4 ε,
            //   ζ = (1 − r)/(1 + r) = z_0 + 2 z_0² + O(ε³) with z_0 = (1/4) ε,
            //   d_1 − 3 d_2 = ((17 a_4² + 20 a_6)/128) ε² + O(ε³) (identically 0 on Parabola & Eckart).
            let q1 = 3.0 * (4.0 * d2 - d1);
            let x_inv = ((1.0 + 8.0 * q1).max(0.0).sqrt() - 1.0) / 4.0;
            let z0_inv = ((1.0 + 8.0 * zeta).max(0.0).sqrt() - 1.0) / 4.0;
            let w_2mom = if z0_inv > f64::EPSILON {
                // Exact ratio (5/16) / (1/128) = 40 canceling (17 a_4^2 + 20 a_6)
                const TWO_MOMENT_SEXTIC_RATIO: f64 = (5.0 / 16.0) / (1.0 / 128.0);
                (x_inv / z0_inv) + TWO_MOMENT_SEXTIC_RATIO * (eckart_null / eps)
            } else {
                0.0
            };
            (Some(eta2), eckart_null, w_2mom.clamp(0.0, 4.0))
        } else {
            (Some(eta2), eckart_null, 0.0)
        }
    } else {
        // The weight multiplies a relative error of the action or the half
        // period by 1 / ζ. At this cut the rounding of exact inputs reaches 1e-3.
        let w_1mom = if zeta > 1e-12 {
            (d1 / zeta).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (None, 0.0, w_1mom)
    };

    // The Eckart shift ln[cosh²(½√(4 b_0² − π²)) / sinh²(α_E)] − S_0/ℏ.
    let delta_sigma_dunham = if alpha_e > 0.0 && anharmonic_weight > 0.0 {
        let pi = std::f64::consts::PI;
        let disc = 4.0 * b0 * b0 - pi * pi;
        let shift = if disc >= 0.0 {
            let d_eff = disc.sqrt();
            exact_sum_f64(&[
                -(pi * pi) / (d_eff + 2.0 * b0),
                2.0 * ln1p_certified(exp_certified(-d_eff)),
                -2.0 * log1mexp(2.0 * alpha_e),
            ])
        } else {
            // cosh becomes the cosine of ½√(π² − 4 b_0²). The sine of the
            // complement keeps its digits as b_0 → 0, where the cosine cancels.
            let cosine = sin_certified(2.0 * b0 * b0 / (pi + (-disc).sqrt()));
            exact_sum_f64(&[
                2.0 * ln_certified(cosine),
                -2.0 * log_sinh_positive(alpha_e),
                -bounce_action_corrected / input.hbar,
            ])
        };
        anharmonic_weight * shift
    } else {
        0.0
    };

    let s0_raw_over_hbar = bounce_action_raw / input.hbar;
    let s0_corr_over_hbar = bounce_action_corrected / input.hbar;
    let sigma_eff = s0_corr_over_hbar + delta_sigma_dunham;

    let log_one_plus_exp = softplus(sigma_eff);

    let log_g = s0_raw_over_hbar - log_one_plus_exp;
    let g = exp_certified(log_g);
    let transmission = exp_certified(-log_one_plus_exp);
    let primitive_wkb = exp_certified(-s0_raw_over_hbar);

    let orbit_family = if delta_e_top <= 0.1 * delta_v_barrier || sigma_eff <= 1.5 {
        OrbitFamily::NearTopThreshold
    } else if delta_e_reactant <= 0.15 * delta_v_barrier || dw_tail_total > 0.0 || sigma_eff >= 12.0
    {
        OrbitFamily::DeepTunnelling
    } else {
        OrbitFamily::ShallowCurvedTunnelling
    };

    Ok(GoswamiFactor {
        log_g,
        g,
        transmission,
        primitive_wkb,
        bounce_action_raw,
        bounce_action_corrected,
        half_period_corrected,
        eta_shape,
        eta2_shape,
        eckart_null_residual,
        effective_exponent,
        anharmonic_weight,
        delta_sigma_dunham,
        sigma_eff,
        orbit_family,
        action_consistency: true,
    })
}

/// Evaluate the two-moment Abel–Dunham Goswami factor directly from a
/// [`TurningQuadrature`] that includes `W(E)`, `τ_half(E)`, and `I_3(E)`.
pub fn goswami_factor_two_moment(
    energy: f64,
    barrier_energy: f64,
    reactant_energy: f64,
    quad: &TurningQuadrature,
    hbar: f64,
) -> Result<GoswamiFactor, SaddleError> {
    let input =
        GoswamiInput::from_turning_quadrature(energy, barrier_energy, reactant_energy, quad, hbar);
    goswami_factor(&input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lobatto_basis_is_orthonormal_and_gives_back_the_coefficients() {
        let (n_modes, dof) = (9, 2);
        for (sector, first) in [(HillSector::EvenNeumann, 0), (HillSector::OddDirichlet, 1)] {
            let schedule = ChirpSchedule::Uniform { half_period: 1.0 };
            let (basis, jacobian) = ChirpedHillConfig::new(schedule, sector, n_modes).lobatto();
            assert_eq!(basis.nodes.len(), 2 * n_modes + 1);
            assert_eq!((basis.nodes[0], basis.nodes[2 * n_modes]), (0.0, 1.0));
            assert!((basis.weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
            let (metric, stiffness) = (basis.metric(&jacobian), basis.stiffness(&jacobian));
            for k in 0..n_modes {
                for l in 0..n_modes {
                    let (unit, rate) = if k == l {
                        (1.0, (std::f64::consts::PI * (k + first) as f64).powi(2))
                    } else {
                        (0.0, 0.0)
                    };
                    assert!((metric[(k, l)] - unit).abs() < 1e-14, "{sector:?} {k} {l}");
                    assert!(
                        (stiffness[(k, l)] - rate).abs() < 1e-11,
                        "{sector:?} {k} {l}"
                    );
                }
            }
            let given: Vec<f64> = (0..n_modes * dof)
                .map(|i| ((5 * i + 2) % 7) as f64 / 7.0 - 0.4)
                .collect();
            let path = basis.path(&given, dof);
            for (found, given) in basis.coefficients(&path, dof).iter().zip(&given) {
                assert!((found - given).abs() < 1e-14, "{sector:?} {found} {given}");
            }
            // The derivative of the orbit from its values at close points.
            let (step, m) = (1e-6, 5);
            let at = |u: f64| {
                let mut sum = 0.0;
                sector.for_each_mode(u, n_modes, |k, value, _| sum += given[k * dof] * value);
                sum
            };
            let slope = (at(basis.nodes[m] + step) - at(basis.nodes[m] - step)) / (2.0 * step);
            assert!((basis.velocity(&given, dof)[m * dof] - slope).abs() < 1e-7);
        }
    }

    #[test]
    fn hyperbolic_match_resolves_small_exponents_and_saturates_at_both_ends() {
        let t = f64::EPSILON;
        let small = solve_sinh_over_alpha(1.0 + t);
        assert!(small > 0.0);
        assert!((small / (6.0 * t).sqrt() - 1.0).abs() <= t);
        for target in [1.000001, 1.0001, 1.01, 2.0, 100.0, 1.0e18] {
            let a = solve_sinh_over_alpha(target);
            assert!((a.sinh() / (a * target) - 1.0).abs() < 32.0 * t);
        }
        assert_eq!(solve_sinh_over_alpha(1.0), 0.0);
        assert_eq!(solve_sinh_over_alpha(f64::INFINITY), 50.0);
        assert!(solve_sinh_over_alpha(f64::NAN).is_nan());
        let short = ChirpSchedule::goswami(1.0, 1.0, 0.25, 0.05).unwrap();
        assert_eq!(short.jacobian(0.0), 0.7);
        let (_, mid, _) = ChirpSchedule::deformed_cosine_phase3(0.5, 0.2, 0.1, 0.3);
        assert!((mid - 1.1).abs() < 2.0 * t);
    }

    #[test]
    fn chirped_cosine_hill_matches_cubic_bounce_gelfand_yaglom_and_spectrum() {
        // 1D cubic bounce V(x) = ½ x² − ⅓ x³, bounce q_B(τ) = (3/2) sech²(τ/2),
        // W(τ) = 1 − 3 sech²(τ/2), W_ref = [1], β = 160 (T_half = 80), N = 64 (129 Lobatto nodes).
        // Exact continuum spectrum of −d²/dτ² + 1 − 3 sech²(τ/2) in the even sector:
        //   λ_0 = −5/4 = −1.25,  λ_1 = +3/4 = +0.75.
        // Exact Gel'fand–Yaglom Neumann determinant ratio: −1/8 = −0.125.
        // Exact continuum trace: −12 + 12 ln 2 ≈ −3.682233833280657.
        let schedule = ChirpSchedule::BarrierSinh {
            half_period: 80.0,
            alpha: 5.0,
        };
        let n_modes = 64;
        let m_nodes = 2 * n_modes + 1;
        let mut hessians = Vec::with_capacity(m_nodes);
        for m in 0..m_nodes {
            let u = m as f64 / (2 * n_modes) as f64;
            let tau = schedule.tau(u);
            let sech = 1.0 / (0.5 * tau).cosh();
            let w = 1.0 - 3.0 * sech * sech;
            hessians.push(Array2::from_elem((1, 1), w));
        }
        let w_ref = Array2::from_elem((1, 1), 1.0);
        let cfg = ChirpedHillConfig::new(schedule, HillSector::EvenNeumann, n_modes);
        let result = chirped_cosine_hill(&cfg, &hessians, w_ref.view()).unwrap();

        assert_eq!(result.negative_modes, 1);
        assert!(result.min_metric_eigenvalue > 0.0);
        assert!(
            (result.eigenvalues[0] - (-1.25)).abs() < 1e-11,
            "lambda_0 = {}",
            result.eigenvalues[0]
        );
        assert!(
            (result.eigenvalues[1] - 0.75).abs() < 1e-11,
            "lambda_1 = {}",
            result.eigenvalues[1]
        );
        let exact_trace = -12.0 + 12.0 * std::f64::consts::LN_2;
        assert!(
            (result.trace_continuum - exact_trace).abs() < 1e-8,
            "trace_continuum {} vs exact {exact_trace}",
            result.trace_continuum
        );
        let exact_det = -0.125_f64;
        let rel_err = (result.signed_det_ratio_fredholm - exact_det).abs() / exact_det.abs();
        let rate_prefactor_rel_err =
            (result.signed_det_ratio_fredholm.abs().powf(-0.5) - exact_det.abs().powf(-0.5)).abs()
                / exact_det.abs().powf(-0.5);
        assert!(
            rel_err < 1.5e-7 && rate_prefactor_rel_err < 1e-7,
            "Fredholm det {} vs exact {exact_det} (rel_err {rel_err:.3e}, rate_err {rate_prefactor_rel_err:.3e})",
            result.signed_det_ratio_fredholm
        );
        // Verify Fredholm regularization improves over raw truncated determinant by > 1000x.
        let raw_det = -result.log_abs_det_ratio_raw.exp();
        let raw_rel_err = (raw_det - exact_det).abs() / exact_det.abs();
        assert!(rel_err * 1000.0 < raw_rel_err);
    }

    #[test]
    fn free_green_keeps_full_accuracy_for_a_soft_mode() {
        // Half period 8. Columns: ω, τ₁, τ₂, even sector, odd sector, from
        // mpmath at 80 digits.
        let table = [
            (1e-9, 3.0, 5.0, 1.2499999999999998e17, 1.125),
            (1e-9, 0.5, 0.5, 1.2499999999999998e17, 0.46875),
            (1e-5, 3.0, 5.0, 1249999999.7916665, 1.1249999991375),
            (1e-5, 0.5, 0.5, 1250000002.1979165, 0.46874999994140626),
            (1.0, 3.0, 5.0, 0.06800352766335728, 0.06733260233204956),
            (1.0, 0.5, 0.5, 0.6839400067717769, 0.3160602182985978),
            (50.0, 0.5, 0.5, 0.01, 0.01),
        ];
        for (omega, t1, t2, even, odd) in table {
            for (sector, exact) in [
                (HillSector::EvenNeumann, even),
                (HillSector::OddDirichlet, odd),
            ] {
                let got = free_green(sector, omega, 8.0, t1, t2);
                assert!(
                    (got / exact - 1.0).abs() <= 1e-15,
                    "{sector:?} omega {omega}: {got} vs {exact}"
                );
                assert_eq!(
                    got.to_bits(),
                    free_green(sector, omega, 8.0, t2, t1).to_bits()
                );
            }
        }
    }

    #[test]
    fn the_odd_continuum_trace_keeps_its_accuracy_for_a_soft_reference_mode() {
        // As ω → 0 the odd Green's function is τ(T − τ)/T on the diagonal, so a
        // constant ΔW has the trace ΔW T²/6. The even sector is left to the
        // test above: its lowest reference eigenvalue is ω² itself, far below
        // the rounding error of the eigensolver, so the solver may refuse it.
        let half_period = 8.0;
        let omega = 1e-9_f64;
        let n_modes = 16;
        let hessians = vec![Array2::from_elem((1, 1), 4.0); 2 * n_modes + 1];
        let w_ref = Array2::from_elem((1, 1), omega * omega);
        let schedule = ChirpSchedule::Uniform { half_period };
        let cfg = ChirpedHillConfig::new(schedule, HillSector::OddDirichlet, n_modes);
        let got = chirped_cosine_hill(&cfg, &hessians, w_ref.view())
            .unwrap()
            .trace_continuum;
        let exact = 4.0 * half_period * half_period / 6.0;
        assert!((got / exact - 1.0).abs() < 1e-13, "{got} vs {exact}");
    }

    #[test]
    fn chirped_euler_lagrange_residual_includes_chirp_drift_and_vanishes_on_bounce() {
        let schedule = ChirpSchedule::BarrierSinh {
            half_period: 40.0,
            alpha: 4.5,
        };
        let m_nodes = 129;
        let mut path = Array2::zeros((m_nodes, 1));
        let mut energies = Array1::zeros(m_nodes);
        let mut grads = Array2::zeros((m_nodes, 1));
        for m in 0..m_nodes {
            let u = m as f64 / (m_nodes - 1) as f64;
            let tau = schedule.tau(u);
            let sech = 1.0 / (0.5 * tau).cosh();
            let q = 1.5 * sech * sech;
            path[(m, 0)] = q;
            energies[m] = 0.5 * q * q - (q * q * q) / 3.0;
            grads[(m, 0)] = q - q * q;
        }
        let res =
            chirped_euler_lagrange_residual(schedule, path.view(), energies.view(), grads.view())
                .unwrap();
        // Exact half-period Euclidean action of the unit-frequency cubic bounce is 3/5 = 0.6
        // (half of the full-period bounce action S_B = 6/5 = 1.2).
        assert!(
            (res.half_action - 0.6).abs() < 1e-5,
            "half_action = {}",
            res.half_action
        );
        assert!(
            res.max_interior_residual_tau < 2e-3,
            "max_interior_residual_tau = {}",
            res.max_interior_residual_tau
        );
    }

    #[test]
    fn chirped_cosine_hill_refuses_aliased_grid_and_wrong_morse_index() {
        let n_modes = 16;
        let m_nodes = 2 * n_modes + 1;
        let pi = std::f64::consts::PI;
        // Aliased perturbation ΔW(u) = sin²(2N π u) vanishes at all Lobatto nodes u_m = m/(2N)
        // but equals 1 at every midpoint u_{m + 1/2} = (m + 0.5)/(2N).
        let lobatto: Vec<Array2<f64>> = (0..m_nodes)
            .map(|m| {
                let u = m as f64 / (2 * n_modes) as f64;
                let v = (2.0 * n_modes as f64 * pi * u).sin().powi(2);
                Array2::from_elem((1, 1), v)
            })
            .collect();
        let midpoints: Vec<Array2<f64>> = (0..2 * n_modes)
            .map(|m| {
                let u = (m as f64 + 0.5) / (2 * n_modes) as f64;
                let v = (2.0 * n_modes as f64 * pi * u).sin().powi(2);
                Array2::from_elem((1, 1), v)
            })
            .collect();
        let err = verify_chirped_lobatto_aliasing(&lobatto, &midpoints, 1e-2).unwrap_err();
        assert!(matches!(err, SaddleError::Invalid(_)), "{err}");

        // Wrong expected Morse index must also be refused.
        let schedule = ChirpSchedule::Uniform { half_period: 10.0 };
        let w_ref = Array2::from_elem((1, 1), 1.0);
        let pos_hessians = vec![Array2::from_elem((1, 1), 1.0); m_nodes];
        let cfg = ChirpedHillConfig::new(schedule, HillSector::EvenNeumann, n_modes)
            .with_expected_negative_modes(Some(1));
        let err = chirped_cosine_hill(&cfg, &pos_hessians, w_ref.view()).unwrap_err();
        assert!(matches!(err, SaddleError::Invalid(_)), "{err}");
    }

    #[test]
    fn goswami_factor_is_exact_on_parabola_and_eckart_and_improves_gaussian_barrier() {
        // 1. Parabolic barrier V(s) = V_‡ − ½ ω_‡² s²: η_shape = 1/2, w_anh = 0,
        //    and P_Goswami matches the exact Kemble / Hill–Wheeler transmission 1/(1 + exp(2π ΔE_‡ / ℏω_‡)).
        let v_top = 1.0_f64;
        let v_react = 0.0_f64;
        let e = 0.75_f64;
        let s_turn = (2.0 * (v_top - e)).sqrt();
        let quad =
            desingularized_turning_quadrature(-s_turn, s_turn, e, 64, |s| v_top - 0.5 * s * s)
                .unwrap();
        let gf_par = goswami_factor(&GoswamiInput::new(
            e,
            v_top,
            v_react,
            quad.one_way_action,
            quad.half_period,
            1.0,
        ))
        .unwrap();
        assert!((gf_par.eta_shape - 0.5).abs() < 1e-13);
        assert!(gf_par.anharmonic_weight < 1e-12);
        let exact_kemble = 1.0 / (1.0 + (2.0 * std::f64::consts::PI * (v_top - e)).exp());
        assert!((gf_par.transmission - exact_kemble).abs() < 1e-13);

        // 2. Symmetric Eckart barrier V(x) = V_0 sech²(x/a) with V_0 = 0.5, a = 1.5, m = 1, ℏ = 1:
        //    Goswami transmission matches the exact quantum Eckart formula to < 1e-12!
        let v0 = 0.5_f64;
        let a = 1.5_f64;
        let e_eck = 0.35_f64;
        let x_turn = a * ((v0 / e_eck).sqrt()).acosh();
        let quad_eck = desingularized_turning_quadrature(-x_turn, x_turn, e_eck, 96, |x| {
            let c = (x / a).cosh();
            v0 / (c * c)
        })
        .unwrap();
        let gf_eck = goswami_factor(&GoswamiInput::new(
            e_eck,
            v0,
            0.0,
            quad_eck.one_way_action,
            quad_eck.half_period,
            1.0,
        ))
        .unwrap();
        assert!((gf_eck.anharmonic_weight - 1.0).abs() < 1e-12);
        let alpha_exact = std::f64::consts::PI * a * (2.0 * e_eck).sqrt();
        let d_exact = (8.0 * v0 * a * a - 1.0).sqrt() * std::f64::consts::PI;
        let p_eck_exact = (alpha_exact.sinh().powi(2))
            / (alpha_exact.sinh().powi(2) + (0.5 * d_exact).cosh().powi(2));
        // Exact to machine precision on the full quantum Eckart transmission:
        assert!(
            (gf_eck.transmission - p_eck_exact).abs() < 1e-13,
            "goswami {} vs exact Eckart {p_eck_exact}",
            gf_eck.transmission
        );

        // 3. Gaussian barrier V(x) = V_0 exp(−x²/L²): anharmonic weight approaches 3/4 near the top.
        let e_gauss = 0.495_f64;
        let x_g = ((v0 / e_gauss).ln()).sqrt();
        let quad_g =
            desingularized_turning_quadrature(-x_g, x_g, e_gauss, 96, |x| v0 * (-x * x).exp())
                .unwrap();
        let gf_g = goswami_factor(&GoswamiInput::new(
            e_gauss,
            v0,
            0.0,
            quad_g.one_way_action,
            quad_g.half_period,
            1.0,
        ))
        .unwrap();
        assert!(
            (gf_g.anharmonic_weight - 0.75).abs() < 0.02,
            "Gaussian anharmonic_weight = {}",
            gf_g.anharmonic_weight
        );
    }

    #[test]
    fn goswami_factor_keeps_the_dunham_shift_at_the_ends_of_its_range() {
        // Barriers of height 1 with the reactant at 0. The exact shifts come
        // from the closed form in 80 digits, at these doubles.
        let top = 1.0 - 2.0_f64.powi(-34);
        let cases = [
            // cos² s just above the reactant energy.
            (
                1e-8,
                2.8284269678160765,
                14.985904588987497,
                1.0,
                22.49266937602344,
            ),
            (
                1e-10,
                2.828427122851254,
                18.242251622509265,
                1.0,
                30.872712022204844,
            ),
            (
                1e-14,
                2.8284271247459354,
                24.75494575614921,
                1.0,
                48.13767253408838,
            ),
            // Eckart barriers with b_0 < π/2.
            (
                0.5,
                1.301290284568573,
                std::f64::consts::PI,
                10.0,
                -3.4720402608802087,
            ),
            (
                0.5,
                1.301290284568573,
                std::f64::consts::PI,
                1e8,
                -35.455067152810646,
            ),
            // An Eckart barrier at 2⁻³⁴ below its top.
            (
                top,
                1.293049117731576e-10,
                2.221441469143836,
                1.0,
                -0.5731251797128429,
            ),
        ];
        let mut wrong = Vec::new();
        for (energy, action, half_period, hbar, exact) in cases {
            let input = GoswamiInput::new(energy, 1.0, 0.0, action, half_period, hbar);
            let got = goswami_factor(&input).unwrap().delta_sigma_dunham;
            // The weight at the top is good to 4 ε / 2⁻³⁴.
            let allowed = if energy > 0.9 { 2e-5 } else { 3e-14 };
            if (got - exact).abs() > allowed {
                wrong.push(format!("E = {energy}, hbar = {hbar}: {got} vs {exact}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn goswami_factor_rejects_inconsistent_action_period_pairs() {
        // Violating convexity (η_shape > 1) must be rejected by action_consistency.
        let bad = GoswamiInput::new(0.5, 1.0, 0.0, 5.0, 1.0, 1.0);
        let err = goswami_factor(&bad).unwrap_err();
        assert!(matches!(err, SaddleError::Invalid(_)), "{err}");
    }

    #[test]
    fn goswami_deformed_cosine_outperforms_uniform_and_undeformed_sinh_on_bounce() {
        // Compare on the 1D cubic bounce V(x) = ½ x² − ⅓ x³, q_B(τ) = (3/2) sech²(τ/2),
        // at T_half = 80 (β = 160) with a compact spectral basis N = 24 (M = 49 Lobatto nodes):
        //   1. Uniform schedule (exact cosine in physical τ),
        //   2. Undeformed BarrierSinh matched to J(0) = τ_core = π√3 / ω_ref,
        //   3. Goswami DeformedCosineSinh matched to the same J(0) = τ_core with
        //      (δ_1, δ_2) = (0.35, 0.10).
        let half_period = 80.0;
        let omega_ref = 1.0;
        let n_modes = 24;
        let m_nodes = 2 * n_modes + 1;

        let sched_uniform = ChirpSchedule::Uniform { half_period };
        let sched_sinh = ChirpSchedule::barrier_sinh_matched(half_period, omega_ref).unwrap();
        let sched_gw = ChirpSchedule::goswami(half_period, omega_ref, 0.35, 0.10).unwrap();
        let sched_gw_sym = ChirpSchedule::goswami(half_period, omega_ref, 0.10, 0.25).unwrap();

        // All chirped schedules match the exact same barrier core timescale J(0) = τ_core,
        // while the Goswami deformed cosine uses a smaller hyperbolic exponent α.
        // Moreover, when δ_2 > δ_1 (compressing both turning points u = 0 and u = 1 relative
        // to the mid-transit inflection u = 1/2), J_max / J_min is strictly smaller than
        // undeformed BarrierSinh.
        assert!((sched_sinh.jacobian(0.0) - sched_gw.jacobian(0.0)).abs() < 1e-12);
        assert!((sched_sinh.jacobian(0.0) - sched_gw_sym.jacobian(0.0)).abs() < 1e-12);
        let (alpha_sinh, alpha_gw) = match (sched_sinh, sched_gw) {
            (
                ChirpSchedule::BarrierSinh { alpha: a0, .. },
                ChirpSchedule::DeformedCosineSinh { alpha: a1, .. },
            ) => (a0, a1),
            _ => unreachable!(),
        };
        assert!(
            alpha_gw < alpha_sinh,
            "alpha_gw {alpha_gw} vs alpha_sinh {alpha_sinh}"
        );
        assert!(
            sched_gw_sym.jacobian_aspect_ratio(512) < sched_sinh.jacobian_aspect_ratio(512),
            "GW sym aspect {} vs sinh aspect {}",
            sched_gw_sym.jacobian_aspect_ratio(512),
            sched_sinh.jacobian_aspect_ratio(512)
        );

        let eval_bounce = |sched: ChirpSchedule| {
            let mut path = Array2::zeros((m_nodes, 1));
            let mut energies = Array1::zeros(m_nodes);
            let mut grads = Array2::zeros((m_nodes, 1));
            let mut hessians = Vec::with_capacity(m_nodes);
            for m in 0..m_nodes {
                let u = m as f64 / (m_nodes - 1) as f64;
                let tau = sched.tau(u);
                let sech = 1.0 / (0.5 * tau).cosh();
                let q = 1.5 * sech * sech;
                path[(m, 0)] = q;
                energies[m] = 0.5 * q * q - (q * q * q) / 3.0;
                grads[(m, 0)] = q - q * q;
                hessians.push(Array2::from_elem((1, 1), 1.0 - 2.0 * q));
            }
            let act =
                chirped_euler_lagrange_residual(sched, path.view(), energies.view(), grads.view())
                    .unwrap();
            let w_ref = Array2::from_elem((1, 1), 1.0);
            let cfg_even = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
            let hill_even = chirped_cosine_hill(&cfg_even, &hessians, w_ref.view());
            (act, hill_even, hessians)
        };

        let (act_uni, hill_uni, _) = eval_bounce(sched_uniform);
        let (act_gw, hill_gw, hess_gw) = eval_bounce(sched_gw);
        let hill_gw = hill_gw.unwrap();

        // Exact half-period bounce action S_half = 3/5 = 0.6, kinetic = potential = 0.3,
        // virial imbalance V_pot − T_kin = 0, abbreviated action W_half = B/2 = 0.6.
        let err_s_uni = (act_uni.half_action - 0.6).abs();
        let err_s_gw = (act_gw.half_action - 0.6).abs();
        assert!(
            err_s_gw < 2e-5 && err_s_uni > 5e-2 && err_s_uni / err_s_gw > 5_000.0,
            "err_s_gw = {err_s_gw:.3e}, err_s_uni = {err_s_uni:.3e}"
        );
        assert!(act_gw.virial_half_imbalance.abs() < 2e-5);
        assert!((act_gw.abbreviated_half_action - 0.6).abs() < 4e-5);
        // The Christoffel chirp drift force +(J'/J³) Q' is O(1) in physical time, while
        // the total physical Euler–Lagrange residual cancels to O(h⁴).
        assert!(act_gw.max_interior_drift_force_tau > 0.15);
        assert!(act_gw.max_interior_residual_tau < 3e-3);

        // Even-sector Pöschl–Teller eigenvalues (λ_0 = −1.25, λ_1 = +0.75) and Fredholm det (−0.125):
        let err_l0_gw = (hill_gw.eigenvalues[0] - (-1.25)).abs();
        assert!(err_l0_gw < 5e-7, "err_l0_gw = {err_l0_gw:.3e}");
        let err_det_gw = (hill_gw.signed_det_ratio_fredholm - (-0.125)).abs() / 0.125;
        assert!(err_det_gw < 1e-5, "err_det_gw = {err_det_gw:.3e}");
        // With N = 24 uniform modes over τ ∈ [0, 80] the bounce core has a
        // symbol π²k² + J² W(u) below zero well past k = N, so the modes
        // left to the tail are not yet high-frequency. The exact tail
        // refuses that node instead of returning a determinant that is
        // wrong by tens of percent.
        match hill_uni {
            Err(SaddleError::Invalid(message)) => assert!(
                message.contains("is not positive"),
                "uniform refusal: {message}"
            ),
            Err(other) => panic!("uniform refusal of the wrong kind: {other:?}"),
            Ok(result) => panic!(
                "the uniform schedule passed with det {}",
                result.signed_det_ratio_fredholm
            ),
        }

        // Odd Dirichlet sector with 1 deflated zero mode (the time-translation velocity mode q̇_B):
        // Exact half-period reduced Dirichlet ratio is R_o = 2/15, so the combined
        // even × odd bounce determinant ratio is |R_e · R_o| = (1/8)(2/15) = 1/60
        // (the exact Callan–Coleman / Caldeira–Leggett prefactor).
        let w_ref = Array2::from_elem((1, 1), 1.0);
        let cfg_odd = ChirpedHillConfig::new(sched_gw, HillSector::OddDirichlet, n_modes)
            .with_deflate_zero_modes(1);
        let hill_odd = chirped_cosine_hill(&cfg_odd, &hess_gw, w_ref.view()).unwrap();
        assert_eq!(hill_odd.negative_modes, 0);
        assert!(
            hill_odd.eigenvalues[0].abs() < 1e-6,
            "odd translation eigenvalue = {:.3e}",
            hill_odd.eigenvalues[0]
        );
        let exact_odd_ratio = 2.0 / 15.0;
        let err_odd =
            (hill_odd.signed_det_ratio_fredholm - exact_odd_ratio).abs() / exact_odd_ratio;
        assert!(
            err_odd < 2e-5,
            "odd Fredholm det {} vs exact {exact_odd_ratio} (rel_err {err_odd:.3e})",
            hill_odd.signed_det_ratio_fredholm
        );
        let combined_bounce_det =
            -hill_gw.signed_det_ratio_fredholm * hill_odd.signed_det_ratio_fredholm;
        let exact_combined = 1.0 / 60.0;
        assert!(
            ((combined_bounce_det - exact_combined) / exact_combined).abs() < 2e-5,
            "combined bounce det {combined_bounce_det} vs 1/60"
        );
    }

    #[test]
    fn goswami_schedule_and_det3_accelerates_convergence() {
        // 2. Verify 3-harmonic Goswami schedule properties.
        let sched3 = ChirpSchedule::goswami_harmonic3(40.0, 1.0, 0.28, 0.12, -0.04).unwrap();
        let tau_core = std::f64::consts::PI * 3.0_f64.sqrt();
        assert!((sched3.jacobian(0.0) - tau_core).abs() < 1e-12);
        assert!(sched3.jacobian(0.5) > 0.0 && sched3.jacobian(1.0) > 0.0);

        // 3. Verify Carleman–Fredholm det_3 regularization with Kapur–Rokhlin cusp correction
        //    improves accuracy over det_2 at compact basis sizes N = 12 and N = 16.
        let schedule = ChirpSchedule::BarrierSinh {
            half_period: 4.0,
            alpha: 2.5,
        };
        let w_ref = Array2::from_elem((1, 1), 1.0);
        let run_n = |n_modes: usize| -> ChirpedHillResult {
            let m_nodes = 2 * n_modes + 1;
            let hessians: Vec<Array2<f64>> = (0..m_nodes)
                .map(|m| {
                    let u = m as f64 / (2 * n_modes) as f64;
                    let tau = schedule.tau(u);
                    let w = 1.0 - 1.5 / tau.cosh().powi(2);
                    Array2::from_elem((1, 1), w)
                })
                .collect();
            let cfg = ChirpedHillConfig::new(schedule, HillSector::EvenNeumann, n_modes)
                .with_expected_negative_modes(None);
            chirped_cosine_hill(&cfg, &hessians, w_ref.view()).unwrap()
        };
        let ref_res = run_n(128);
        let res_12 = run_n(12);
        let res_16 = run_n(16);
        let err_det2_12 =
            (res_12.log_abs_det_ratio_fredholm - ref_res.log_abs_det_ratio_fredholm_det3).abs();
        let err_det3_12 = (res_12.log_abs_det_ratio_fredholm_det3
            - ref_res.log_abs_det_ratio_fredholm_det3)
            .abs();
        let err_det2_16 =
            (res_16.log_abs_det_ratio_fredholm - ref_res.log_abs_det_ratio_fredholm_det3).abs();
        let err_det3_16 = (res_16.log_abs_det_ratio_fredholm_det3
            - ref_res.log_abs_det_ratio_fredholm_det3)
            .abs();
        assert!(
            err_det3_12 * 5.0 < err_det2_12,
            "N=12: err_det3 {err_det3_12:.3e} should be >5x smaller than err_det2 {err_det2_12:.3e}"
        );
        assert!(
            err_det3_16 * 5.0 < err_det2_16,
            "N=16: err_det3 {err_det3_16:.3e} should be >5x smaller than err_det2 {err_det2_16:.3e}"
        );
    }

    #[test]
    fn goswami_factor_two_moment_eliminates_non_eckart_anharmonic_error() {
        // 1. Verify differential hierarchy dI_3/dE = -3 W(E) and dI_5/dE = -5 I_3(E).
        let e0 = 0.80_f64;
        let de = 1e-5_f64;
        let v_quartic = |s: f64| 1.0 - s * s + 0.5 * s.powi(4);
        let turning_s = |e: f64| -> f64 {
            let mut s = (1.0 - e).sqrt();
            for _ in 0..25 {
                let f = v_quartic(s) - e;
                let fp = -2.0 * s + 2.0 * s.powi(3);
                s -= f / fp;
            }
            s
        };
        let q0 =
            desingularized_turning_quadrature(-turning_s(e0), turning_s(e0), e0, 64, v_quartic)
                .unwrap();
        let qp = desingularized_turning_quadrature(
            -turning_s(e0 + de),
            turning_s(e0 + de),
            e0 + de,
            64,
            v_quartic,
        )
        .unwrap();
        let qm = desingularized_turning_quadrature(
            -turning_s(e0 - de),
            turning_s(e0 - de),
            e0 - de,
            64,
            v_quartic,
        )
        .unwrap();
        let di3_de = (qp.moment_i3 - qm.moment_i3) / (2.0 * de);
        let di5_de = (qp.moment_i5 - qm.moment_i5) / (2.0 * de);
        assert!((di3_de - (-3.0 * q0.one_way_action)).abs() < 1e-8);
        assert!((di5_de - (-5.0 * q0.moment_i3)).abs() < 1e-8);

        // 2. Verify two-moment Goswami factor is exact on Parabola and Eckart (d_1 - 3 d_2 == 0).
        let s_par = (2.0 * 0.25_f64).sqrt();
        let q_par =
            desingularized_turning_quadrature(-s_par, s_par, 0.75, 64, |s| 1.0 - 0.5 * s * s)
                .unwrap();
        let gf2_par = goswami_factor_two_moment(0.75, 1.0, 0.0, &q_par, 1.0).unwrap();
        assert!(gf2_par.eckart_null_residual.abs() < 1e-13);
        assert!(gf2_par.anharmonic_weight.abs() < 1e-12);

        let s_eck = (1.0_f64 / 0.75_f64).sqrt().acosh();
        let q_eck =
            desingularized_turning_quadrature(-s_eck, s_eck, 0.75, 64, |s| 1.0 / s.cosh().powi(2))
                .unwrap();
        let gf2_eck = goswami_factor_two_moment(0.75, 1.0, 0.0, &q_eck, 1.0).unwrap();
        assert!(gf2_eck.eckart_null_residual.abs() < 1e-12);
        assert!((gf2_eck.anharmonic_weight - 1.0).abs() < 1e-11);

        // 3. Compare 1-moment vs 2-moment Dunham anharmonic weight on Gaussian and Quartic barriers
        //    at E = 0.85 (ε = 0.15) against the exact numerical Dunham phase integral.
        let eps = 0.15_f64;
        let e_test = 1.0 - eps;

        // Gaussian barrier V(s) = exp(-s²): exact Dunham weight = 4 * 0.199478 = 0.797912
        let s_g = (-e_test.ln()).sqrt();
        let q_g =
            desingularized_turning_quadrature(-s_g, s_g, e_test, 64, |s| (-s * s).exp()).unwrap();
        let gf1_g = goswami_factor(&GoswamiInput::new(
            e_test,
            1.0,
            0.0,
            q_g.one_way_action,
            q_g.half_period,
            1.0,
        ))
        .unwrap();
        let gf2_g = goswami_factor_two_moment(e_test, 1.0, 0.0, &q_g, 1.0).unwrap();
        let exact_w_gauss = 4.0 * 0.19947815_f64;
        let err1_g = (gf1_g.anharmonic_weight - exact_w_gauss).abs();
        let err2_g = (gf2_g.anharmonic_weight - exact_w_gauss).abs();
        assert!(
            err2_g * 20.0 < err1_g,
            "Gaussian 2-moment error {err2_g:.3e} should be >20x smaller than 1-moment error {err1_g:.3e}"
        );

        // Quartic barrier V(s) = 1 - s² + ½ s⁴: exact Dunham weight at ε = 0.15 is 4 * 0.257777 = 1.031108
        let s_q = turning_s(e_test);
        let q_q = desingularized_turning_quadrature(-s_q, s_q, e_test, 64, v_quartic).unwrap();
        let gf1_q = goswami_factor(&GoswamiInput::new(
            e_test,
            1.0,
            0.0,
            q_q.one_way_action,
            q_q.half_period,
            1.0,
        ))
        .unwrap();
        let gf2_q = goswami_factor_two_moment(e_test, 1.0, 0.0, &q_q, 1.0).unwrap();
        let exact_w_quartic = 4.0 * 0.25777688_f64;
        let err1_q = (gf1_q.anharmonic_weight - exact_w_quartic).abs();
        let err2_q = (gf2_q.anharmonic_weight - exact_w_quartic).abs();
        assert!(
            err2_q * 100.0 < err1_q,
            "Quartic 2-moment error {err2_q:.3e} should be >100x smaller than 1-moment error {err1_q:.3e}"
        );
    }
}
