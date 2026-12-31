//! Generic prefactor mesh-convergence certificates and deep-temperature tail treatments.
//!
//! This module provides:
//! 1. A generic mesh-convergence certificate ([`certify_prefactor_sequence`]) with
//!    system-derived mesh schedules ([`derive_hill_mesh_schedule`],
//!    [`derive_gy_mesh_schedule`]), Richardson extrapolation with an honest
//!    convergence estimate, and typed refusals ([`PrefactorRefusal`]) when the
//!    tail correction exceeds a derived fraction of the result or the mesh
//!    sequence is non-monotone.
//! 2. Gauss--Jacobi turning-point and kink clustered meshes via the canonical
//!    `gauss_jacobi_quad` crate (`half_period_grid`, `gauss_legendre_two_point`,
//!    `ChirpGrid`) for both non-uniform Hill Fourier projection and fourth-order
//!    symplectic Magnus Gel'fand--Yaglom propagation.
//! 3. Exact Wronskian-factorized parity-separated Gel'fand--Yaglom propagation
//!    ([`gy_clustered_sector_prefactor`]), which resolves exponentially small
//!    deep-temperature negative eigenvalues (`|lambda_-| ~ exp(-omega_low * beta / 2)`)
//!    in `f64` without catastrophic cancellation by combining log-scaled backward
//!    triangular sweeps of the step-wise QR factors with the symplectic identity
//!    `Q_{N,f}^T J Q_{N,b} = C_f^T Omega_D C_b + C_f^T M_fb S_b^T + S_f M_fb C_b - S_f Omega_D S_b^T`.

use std::f64::consts::PI;

use rustfft::num_complex::Complex;
use twofloat::TwoFloat;

use crate::chirp::ChirpMap;
use crate::error::{PrefactorRefusal, SiError};
use crate::hill::{
    action_tolerance, hill_harmonic_tail_from_fourier, hill_log_ratio_bordered,
    hill_log_ratio_harmonic_tail, hill_log_ratio_local_harmonic, logdet_tolerance, HillOrbit,
};
use crate::linalg;
use crate::pes::Pes;
use crate::sector_det::SectorProblem;
use crate::spectral;

fn prefactor_invalid(detail: &'static str) -> SiError {
    SiError::prefactor(PrefactorRefusal::InvalidInput { detail })
}

fn prefactor_numerical(stage: &'static str) -> SiError {
    SiError::prefactor(PrefactorRefusal::NumericalFailure { stage })
}

/// Error-bar classification for Richardson / mesh extrapolation certificates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtrapolationErrorKind {
    /// Asymptotic convergence estimate from observed mesh differences and
    /// Richardson shift; not a rigorous interval enclosure.
    ConvergenceEstimate,
}

/// One mesh rung submitted to [`certify_prefactor_sequence`].
#[derive(Debug, Clone)]
pub struct PrefactorMeshRung {
    /// Mesh resolution (quadrature nodes or half-period panels).
    pub nodes: usize,
    /// Characteristic mesh spacing (strictly decreasing along the sequence).
    pub spacing: f64,
    /// Total prefactor value (`raw`, in `ln kappa` units).
    pub value: f64,
    /// Finite-mesh core value before adding the tail correction.
    pub core_value: f64,
    /// Shift in `raw` (`ln kappa`) contributed by the tail (`value - core_value`).
    pub tail_shift: f64,
    /// Estimated magnitude of the uncomputed tail remainder in `raw`.
    pub tail_remainder_estimate: f64,
    /// Number of negative eigenvalues kept by the fluctuation operator, if tracked.
    pub negative_modes: Option<usize>,
    /// Hessian-vector products spent evaluating this rung.
    pub hvps: u64,
    /// The tail correction was refused and the rung was still submitted.
    /// A mesh difference under the roundoff floor still enters the preasymptotic gate.
    pub tail_refused: bool,
}

/// Certification policy for [`certify_prefactor_sequence`].
#[derive(Debug, Clone, Copy)]
pub struct PrefactorCertPolicy {
    /// Target convergence tolerance in `ln kappa`.
    pub tolerance: f64,
    /// Theoretical discretization convergence order (`h^p`), e.g. `2.0` or `4.0`.
    pub theoretical_order: f64,
    /// Perturbative/asymptotic order `p` of the tail approximation (omitted term `O(f^{(p+1)/p})`).
    pub tail_order: u32,
    /// Required negative-mode count when tracked by the prefactor backend.
    pub expected_negative_modes: Option<usize>,
    /// Minimum number of meshes required to verify monotonicity and Richardson order (`>= 3`).
    pub min_rungs: usize,
}

impl PrefactorCertPolicy {
    /// Standard policy for Hill determinants (second-order perturbative coupling tail).
    pub fn hill(tolerance: f64, expected_negative_modes: Option<usize>) -> Self {
        Self {
            tolerance,
            theoretical_order: 2.0,
            tail_order: 2,
            expected_negative_modes,
            min_rungs: 3,
        }
    }

    /// Standard policy for fourth-order Gauss--Legendre Magnus Gel'fand--Yaglom.
    pub fn gelfand_yaglom_fourth_order(tolerance: f64) -> Self {
        Self {
            tolerance,
            theoretical_order: 4.0,
            tail_order: 4,
            expected_negative_modes: Some(1),
            min_rungs: 4,
        }
    }
}

/// System-derived sequence of mesh sizes (no hardcoded node counts).
#[derive(Debug, Clone)]
pub struct PrefactorMeshSchedule {
    pub base_nodes: usize,
    pub rungs: Vec<usize>,
    pub orbit_bandwidth: usize,
    pub omega_max: f64,
    pub matsubara_scale: usize,
}

/// Certified prefactor estimate from a monotone, refining mesh sequence.
#[derive(Debug, Clone)]
pub struct PrefactorCertificate {
    pub extrapolated_value: f64,
    pub finest_value: f64,
    pub error_bar: f64,
    pub error_kind: ExtrapolationErrorKind,
    pub richardson_shift: f64,
    pub extrapolant_gap: f64,
    pub observed_order: Option<f64>,
    pub effective_order: f64,
    pub finest_tail_shift: f64,
    pub finest_tail_fraction: f64,
    pub max_tail_fraction: f64,
    pub roundoff_floor: f64,
    pub total_hvps: u64,
    pub rungs: Vec<PrefactorMeshRung>,
}

/// Tail treatment selected for certified Hill evaluations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HillTailMode {
    /// Existing mean-curvature `sinh_tail` + second/third-order coupling tail.
    StandardMean,
    /// Turning-point harmonic reference `W_ref = 0.5*(W(0)+W(beta/2))` + closed-form
    /// first-order trace + resonance-free second-order coupling tail.
    TurningPointHarmonic,
    /// Local-harmonic (Seeley--DeWitt / WKB) path-averaged tail + residual cross-coupling.
    LocalHarmonicAsymptotic,
    /// Turning-point harmonic tail fed by canonical `gauss_jacobi_quad` turning-point
    /// and kink clustered Fourier projection.
    GaussJacobiClusteredTurningPoint,
}

/// Mesh clustering strategy for half-period Gel'fand--Yaglom propagation.
#[derive(Debug, Clone, Copy)]
pub enum GaussJacobiMeshKind {
    /// Uniform half-period panels on `[0, tau*]` and `[tau*, beta/2]`.
    UniformHalfPeriod,
    /// Chebyshev--Lobatto / Gauss--Jacobi (`alpha = beta = -1/2`) panel clustering
    /// at both turning points (`0`, `beta/2`) and the kink centre (`tau*`) via
    /// canonical `gauss_jacobi_quad::half_period_grid`.
    TurningPointJacobi,
    /// Smooth chirp-mapped panels on the chirp grid of the given [`ChirpMap`].
    ChirpClustered(ChirpMap),
}

/// Output of one half-period Gel'fand--Yaglom evaluation.
#[derive(Debug, Clone)]
pub struct GyTailPrefactorResult {
    pub raw: f64,
    pub log_det_dirichlet: f64,
    pub log_det_neumann: f64,
    pub log_kink_wronskian: f64,
    pub kink_wronskian_sign: f64,
    /// Parity of the negative-mode count from the signed GY determinants.
    pub negative_mode_parity: usize,
    pub panels: usize,
    pub hvps: u64,
    pub used_wronskian_factorization: bool,
}

/// Ritz-certified interval used to turn a GY parity into a unique count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MorseCountBounds {
    pub certified_negative: usize,
    pub unresolved: usize,
}

/// Resolve a determinant-sign parity against Ritz-certified count bounds.
///
/// Returns `None` when more than one count in the interval has the requested
/// parity; callers must preserve or emit a typed inconclusive-Morse refusal.
pub fn unique_morse_count_from_parity(
    bounds: MorseCountBounds,
    parity: usize,
) -> Result<Option<usize>, SiError> {
    if parity > 1 {
        return Err(prefactor_invalid("GY Morse parity must be zero or one"));
    }
    let upper = bounds
        .certified_negative
        .checked_add(bounds.unresolved)
        .ok_or_else(|| prefactor_numerical("Ritz Morse bound overflowed"))?;
    let mut resolved = None;
    for count in bounds.certified_negative..=upper {
        if count % 2 == parity {
            if resolved.is_some() {
                return Ok(None);
            }
            resolved = Some(count);
        }
    }
    Ok(resolved)
}

/// Derive the maximum allowed relative tail fraction from target `tolerance`,
/// result magnitude `result_scale = 1 + |F|`, and tail asymptotic order `p`.
///
/// For an order-`p` tail approximation whose omitted term scales as
/// `S * f^{(p+1)/p}`, requiring the omitted remainder to stay within `tolerance`
/// gives `f <= (tolerance / S)^{p / (p + 1)}`.
pub fn derived_tail_fraction_limit(
    result_scale: f64,
    tolerance: f64,
    tail_order: u32,
) -> Result<f64, SiError> {
    if !(result_scale.is_finite() && result_scale > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "result_scale must be finite and positive",
        }));
    }
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "tolerance must be finite and positive",
        }));
    }
    if tail_order == 0 {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "tail_order must be at least 1",
        }));
    }
    let exponent = f64::from(tail_order) / f64::from(tail_order + 1);
    let raw = rgsafemath_core::pow_certified(tolerance / result_scale, exponent);
    if !raw.is_finite() || raw <= 0.0 {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "derived tail fraction was not finite and positive",
        }));
    }
    Ok(raw)
}

fn solve_observed_order(
    h0: f64,
    h1: f64,
    h2: f64,
    d1_abs: f64,
    d2_abs: f64,
    upper_hint: f64,
) -> Option<f64> {
    if !(h0 > h1 && h1 > h2 && h2 > 0.0 && d1_abs > d2_abs && d2_abs > 0.0) {
        return None;
    }
    let r01 = h0 / h1;
    let r12 = h1 / h2;
    if (r01 - r12).abs() <= 1.0e-12 * r01 {
        let p = rgsafemath_core::ln_certified(d1_abs / d2_abs) / rgsafemath_core::ln_certified(r12);
        return if p.is_finite() && p > 0.0 {
            Some(p)
        } else {
            None
        };
    }
    let target = d1_abs / d2_abs;
    let eval = |p: f64| -> f64 {
        let num =
            rgsafemath_core::pow_certified(h0 / h2, p) - rgsafemath_core::pow_certified(r12, p);
        let den = rgsafemath_core::pow_certified(r12, p) - 1.0;
        num / den - target
    };
    let mut lo = 1.0e-6;
    let mut hi = upper_hint;
    let f_lo = eval(lo);
    if !(f_lo.is_finite()) {
        return None;
    }
    while eval(hi) < 0.0 && hi < 64.0 {
        hi *= 2.0;
    }
    let f_hi = eval(hi);
    if !(f_hi.is_finite()) || f_lo * f_hi > 0.0 {
        return None;
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let f_mid = eval(mid);
        if !f_mid.is_finite() {
            return None;
        }
        if f_lo * f_mid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mid = 0.5 * (lo + hi);
    if mid.is_finite() && mid > 0.0 {
        Some(mid)
    } else {
        None
    }
}

/// Multiplier on the one-refinement attenuation `p / (q^p - 1)`.
///
/// The proton 10 K chirp pair is at orders 3.49 and 3.79 against theoretical
/// order 4. With the roundoff term included, that pair needs a factor of at
/// least 1.84. A factor of 2 is the window that accepts observed order 0.67
/// at theoretical order 2 on a doubled mesh.
const ORDER_WINDOW_FACTOR: f64 = 1.9;

/// Allowed order defect for one three-rung estimate.
///
/// `q` is the smaller consecutive spacing ratio. The model term is
/// [`ORDER_WINDOW_FACTOR`] times `p / (q^p - 1)`. The numerical term carries
/// the two-sample `roundoff_floor` through `ln(|d_coarse / d_fine|) / ln(q)`.
fn observed_order_tolerance(
    theoretical_order: f64,
    h_coarse: f64,
    h_middle: f64,
    h_fine: f64,
    d_coarse_abs: f64,
    d_fine_abs: f64,
    roundoff_floor: f64,
) -> Option<f64> {
    let q0 = h_coarse / h_middle;
    let q1 = h_middle / h_fine;
    let q = if q0 < q1 { q0 } else { q1 };
    if !(q > 1.0 && q.is_finite() && d_coarse_abs > roundoff_floor && d_fine_abs > roundoff_floor) {
        return None;
    }
    let attenuation = rgsafemath_core::pow_certified(q, theoretical_order) - 1.0;
    if !(attenuation > 0.0 && attenuation.is_finite()) {
        return None;
    }
    let model = ORDER_WINDOW_FACTOR * theoretical_order / attenuation;
    let numerical = roundoff_floor * (d_coarse_abs.recip() + d_fine_abs.recip())
        / rgsafemath_core::ln_certified(q);
    let tolerance = model + numerical;
    if tolerance.is_finite() && tolerance > 0.0 {
        Some(tolerance)
    } else {
        None
    }
}

/// Certify a prefactor mesh sequence with Richardson extrapolation, derived
/// tail-fraction refusal, and strict monotonicity verification.
pub fn certify_prefactor_sequence(
    rungs: &[PrefactorMeshRung],
    policy: &PrefactorCertPolicy,
) -> Result<PrefactorCertificate, SiError> {
    if !(policy.tolerance.is_finite() && policy.tolerance > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "policy tolerance must be finite and positive",
        }));
    }
    if !(policy.theoretical_order.is_finite() && policy.theoretical_order > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "theoretical_order must be finite and positive",
        }));
    }
    if policy.min_rungs < 3 {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "prefactor policy requires at least three rungs",
        }));
    }
    let required = policy.min_rungs;
    if rungs.len() < required {
        return Err(SiError::prefactor(PrefactorRefusal::InsufficientMeshes {
            found: rungs.len(),
            required,
        }));
    }

    let mut total_hvps = 0u64;
    for (idx, rung) in rungs.iter().enumerate() {
        if !(rung.spacing.is_finite()
            && rung.spacing > 0.0
            && rung.value.is_finite()
            && rung.core_value.is_finite()
            && rung.tail_shift.is_finite()
            && rung.tail_remainder_estimate.is_finite()
            && rung.tail_remainder_estimate >= 0.0)
        {
            return Err(SiError::prefactor(PrefactorRefusal::NonFiniteSample {
                rung: idx,
                nodes: rung.nodes,
            }));
        }
        if idx > 0 {
            let prev_spacing = rungs[idx - 1].spacing;
            if !rung.spacing.is_finite() || rung.spacing >= prev_spacing {
                return Err(SiError::prefactor(PrefactorRefusal::NonRefiningMesh {
                    rung: idx,
                    previous_spacing: prev_spacing,
                    current_spacing: rung.spacing,
                }));
            }
        }
        if let (Some(expected), Some(found)) = (policy.expected_negative_modes, rung.negative_modes)
        {
            if found != expected {
                return Err(SiError::prefactor(PrefactorRefusal::LostNegativeMode {
                    rung: idx,
                    nodes: rung.nodes,
                    expected,
                    found,
                }));
            }
        }
        total_hvps = total_hvps
            .checked_add(rung.hvps)
            .ok_or_else(|| prefactor_numerical("prefactor certificate HVP count overflowed"))?;
    }

    let n = rungs.len();
    let finest = &rungs[n - 1];
    let result_scale = 1.0 + finest.value.abs();
    let max_tail_fraction =
        derived_tail_fraction_limit(result_scale, policy.tolerance, policy.tail_order)?;
    let finest_tail_fraction = finest.tail_shift.abs() / result_scale;
    if finest_tail_fraction > max_tail_fraction {
        return Err(SiError::prefactor(
            PrefactorRefusal::ExcessiveTailFraction {
                rung: n - 1,
                nodes: finest.nodes,
                tail_shift: finest.tail_shift,
                result_scale,
                tail_fraction: finest_tail_fraction,
                max_fraction: max_tail_fraction,
            },
        ));
    }

    let roundoff_floor = 16.0 * (finest.nodes as f64) * f64::EPSILON * result_scale;
    let mut deltas = Vec::with_capacity(n - 1);
    for idx in 1..n {
        deltas.push(rungs[idx].value - rungs[idx - 1].value);
    }
    for idx in 1..deltas.len() {
        let prev = deltas[idx - 1];
        let curr = deltas[idx];
        let pair_scale = if prev.abs() > curr.abs() {
            prev.abs()
        } else {
            curr.abs()
        };
        if pair_scale > roundoff_floor && (prev * curr <= 0.0 || curr.abs() >= prev.abs()) {
            return Err(SiError::prefactor(PrefactorRefusal::NonMonotoneSequence {
                rung: idx + 1,
                previous_delta: prev,
                current_delta: curr,
                roundoff_floor,
            }));
        }
    }

    let h0 = rungs[n - 3].spacing;
    let h1 = rungs[n - 2].spacing;
    let h2 = rungs[n - 1].spacing;
    let d1 = deltas[deltas.len() - 2];
    let d2 = deltas[deltas.len() - 1];
    let tail_refused = rungs.iter().any(|rung| rung.tail_refused);
    let check_order = d2.abs() > roundoff_floor || tail_refused;
    let observed_order = if d1.abs() > roundoff_floor && d2.abs() > roundoff_floor {
        solve_observed_order(
            h0,
            h1,
            h2,
            d1.abs(),
            d2.abs(),
            2.0 * policy.theoretical_order + 8.0,
        )
    } else {
        None
    };
    let previous_order =
        if n >= 4 && deltas[deltas.len() - 3].abs() > roundoff_floor && d1.abs() > roundoff_floor {
            solve_observed_order(
                rungs[n - 4].spacing,
                h0,
                h1,
                deltas[deltas.len() - 3].abs(),
                d1.abs(),
                2.0 * policy.theoretical_order + 8.0,
            )
        } else {
            None
        };
    if n >= 4 && check_order {
        let previous_tolerance = observed_order_tolerance(
            policy.theoretical_order,
            rungs[n - 4].spacing,
            h0,
            h1,
            deltas[deltas.len() - 3].abs(),
            d1.abs(),
            roundoff_floor,
        );
        let current_tolerance = observed_order_tolerance(
            policy.theoretical_order,
            h0,
            h1,
            h2,
            d1.abs(),
            d2.abs(),
            roundoff_floor,
        );
        let consistent = match (
            previous_order,
            observed_order,
            previous_tolerance,
            current_tolerance,
        ) {
            (Some(previous), Some(current), Some(previous_tol), Some(current_tol)) => {
                (previous - policy.theoretical_order).abs() <= previous_tol
                    && (current - policy.theoretical_order).abs() <= current_tol
            }
            _ => false,
        };
        if !consistent {
            return Err(SiError::prefactor(PrefactorRefusal::PreasymptoticOrder {
                previous_order,
                current_order: observed_order,
                theoretical_order: policy.theoretical_order,
                previous_tolerance,
                current_tolerance,
            }));
        }
    }
    // A three-rung ladder has one observed order. Disagreement with the
    // theoretical order is `PrefactorRefusal::PreasymptoticOrder`.
    // A refused tail still enters this gate when the mesh difference sits
    // under the roundoff floor.
    if n == 3 && check_order {
        let current_tolerance = observed_order_tolerance(
            policy.theoretical_order,
            h0,
            h1,
            h2,
            d1.abs(),
            d2.abs(),
            roundoff_floor,
        );
        let consistent = match (observed_order, current_tolerance) {
            (Some(current), Some(tol)) => (current - policy.theoretical_order).abs() <= tol,
            _ => false,
        };
        if !consistent {
            return Err(SiError::prefactor(PrefactorRefusal::PreasymptoticOrder {
                previous_order: None,
                current_order: observed_order,
                theoretical_order: policy.theoretical_order,
                previous_tolerance: None,
                current_tolerance,
            }));
        }
    }

    let ratio_finest = rgsafemath_core::pow_certified(h1 / h2, policy.theoretical_order);
    let ratio_previous = rgsafemath_core::pow_certified(h0 / h1, policy.theoretical_order);
    if !(ratio_finest > 1.0
        && ratio_previous > 1.0
        && ratio_finest.is_finite()
        && ratio_previous.is_finite())
    {
        return Err(SiError::prefactor(PrefactorRefusal::NonFiniteSample {
            rung: n - 1,
            nodes: finest.nodes,
        }));
    }
    let shift = d2 / (ratio_finest - 1.0);
    let previous_shift = d1 / (ratio_previous - 1.0);
    let extrapolated_value = finest.value + shift;
    let previous_extrapolated = rungs[n - 2].value + previous_shift;
    let extrapolant_gap = (extrapolated_value - previous_extrapolated).abs();
    let richardson_shift = shift.abs();
    // These terms cover distinct failure modes: the finest-grid truncation
    // shift and disagreement between consecutive extrapolants. Sum them
    // rather than silently treating either as redundant.
    let mesh_error = richardson_shift + extrapolant_gap;
    let effective_order = policy.theoretical_order;
    let error_bar = mesh_error + finest.tail_remainder_estimate + roundoff_floor;
    if !(extrapolated_value.is_finite() && error_bar.is_finite()) {
        return Err(SiError::prefactor(PrefactorRefusal::NonFiniteSample {
            rung: n - 1,
            nodes: finest.nodes,
        }));
    }
    if error_bar > policy.tolerance {
        return Err(SiError::prefactor(PrefactorRefusal::NotConverged {
            finest_nodes: finest.nodes,
            estimated_error: error_bar,
            tolerance: policy.tolerance,
        }));
    }
    Ok(PrefactorCertificate {
        extrapolated_value,
        finest_value: finest.value,
        error_bar,
        error_kind: ExtrapolationErrorKind::ConvergenceEstimate,
        richardson_shift,
        extrapolant_gap,
        observed_order,
        effective_order,
        finest_tail_shift: finest.tail_shift,
        finest_tail_fraction,
        max_tail_fraction,
        roundoff_floor,
        total_hvps,
        rungs: rungs.to_vec(),
    })
}

/// Active cosine harmonic bandwidth of a periodic orbit from its kinetic residual.
pub fn orbit_kinetic_bandwidth(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    tol: f64,
) -> Result<usize, SiError> {
    let d = masses.len();
    if k_count < 2 || d == 0 || coeff.len() < k_count * d {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "orbit coefficient array shape does not match k_count * d",
        }));
    }
    if !(beta.is_finite() && beta > 0.0 && tol.is_finite() && tol > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "beta and tol must be finite and positive",
        }));
    }
    let omega = 2.0 * PI / beta;
    let mut bandwidth = 0usize;
    for mode in 1..k_count {
        let fac = (omega * mode as f64).powi(2) * (0.5 * beta);
        let mut worst = 0.0_f64;
        for a in 0..d {
            let val = 2.0 * masses[a].sqrt() * fac * coeff[mode * d + a].abs();
            if !val.is_finite() {
                return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                    detail: "non-finite orbit coefficient",
                }));
            }
            if val > worst {
                worst = val;
            }
        }
        if worst > tol {
            bandwidth = mode;
        }
    }
    if bandwidth == 0 {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "orbit has no resolved kinetic bandwidth",
        }));
    }
    Ok(bandwidth)
}

fn next_power_of_two_checked(n: usize) -> Result<usize, SiError> {
    let Some(p) = n.checked_next_power_of_two() else {
        return Err(SiError::prefactor(PrefactorRefusal::NumericalFailure {
            stage: "mesh node count overflowed",
        }));
    };
    if p < 2 {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "derived mesh has fewer than two nodes",
        }));
    }
    Ok(p)
}

/// Derive a Hill quadrature ladder strictly from the orbit's bandwidth and
/// maximum curvature frequency `omega_max` (no hardcoded node counts).
///
/// The base mesh satisfies both:
/// - `nq > 8 * bandwidth` (resolves self-coupling Fourier weights `2 * bandwidth`),
/// - `nq > 4 * ceil(beta * omega_max / (2*pi))` (places the Matsubara cutoff
///   above `omega_max` so the asymptotic tail contracts).
pub fn derive_hill_mesh_schedule(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    omega_max: f64,
    tol: f64,
    rung_count: usize,
) -> Result<PrefactorMeshSchedule, SiError> {
    if !(omega_max.is_finite() && omega_max > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "omega_max must be finite and positive",
        }));
    }
    if rung_count < 3 {
        return Err(SiError::prefactor(PrefactorRefusal::InsufficientMeshes {
            found: rung_count,
            required: 3,
        }));
    }
    let bandwidth = orbit_kinetic_bandwidth(coeff, k_count, beta, masses, tol)?;
    let matsubara_raw = (beta * omega_max / (2.0 * PI)).ceil();
    if !(matsubara_raw.is_finite() && matsubara_raw >= 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "Matsubara scale overflowed",
        }));
    }
    let matsubara_scale = matsubara_raw as usize;
    let orbit_modes = bandwidth
        .checked_mul(2)
        .ok_or_else(|| prefactor_numerical("Hill bandwidth overflowed"))?;
    let min_modes = if orbit_modes > matsubara_scale {
        orbit_modes
    } else {
        matsubara_scale
    };
    let need = min_modes
        .checked_mul(4)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| prefactor_numerical("Hill base node count overflowed"))?;
    let base_nodes = next_power_of_two_checked(need)?;
    let mut rungs = Vec::with_capacity(rung_count);
    let mut current = base_nodes;
    for _ in 0..rung_count {
        rungs.push(current);
        current = current
            .checked_mul(2)
            .ok_or_else(|| prefactor_numerical("Hill mesh ladder overflowed"))?;
    }
    Ok(PrefactorMeshSchedule {
        base_nodes,
        rungs,
        orbit_bandwidth: bandwidth,
        omega_max,
        matsubara_scale,
    })
}

/// Derive a half-period Gel'fand--Yaglom panel ladder from the system's
/// spectral bandwidth and curvature frequency.
///
/// For `TurningPointJacobi` / `ChirpClustered`, panels cluster at the turning
/// points and kink, and wide well-dwell panels use exact micro-stepped Magnus
/// exponentials, so the base panel count scales with the kink curvature rather
/// than linearly with `beta`. For `UniformHalfPeriod`, the base panel count
/// scales with `omega_max * beta / 2`.
pub fn derive_gy_mesh_schedule(
    orbit: &HillOrbit<'_>,
    omega_max: f64,
    tol: f64,
    mesh_kind: GaussJacobiMeshKind,
    rung_count: usize,
) -> Result<PrefactorMeshSchedule, SiError> {
    let beta = orbit.beta;
    if !(omega_max.is_finite() && omega_max > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "omega_max must be finite and positive",
        }));
    }
    if rung_count < 3 {
        return Err(SiError::prefactor(PrefactorRefusal::InsufficientMeshes {
            found: rung_count,
            required: 3,
        }));
    }
    let bandwidth = orbit_kinetic_bandwidth(orbit.coeff, orbit.k_count, beta, orbit.masses, tol)?;
    let matsubara_scale = (beta * omega_max / (2.0 * PI)).ceil() as usize;
    let raw_base = match mesh_kind {
        GaussJacobiMeshKind::UniformHalfPeriod => {
            let half_scale = (0.5 * beta * omega_max).ceil() as usize;
            let b2 = bandwidth
                .checked_mul(2)
                .ok_or_else(|| prefactor_numerical("GY base panel overflow"))?;
            if half_scale > b2 {
                half_scale
            } else {
                b2
            }
        }
        GaussJacobiMeshKind::TurningPointJacobi | GaussJacobiMeshKind::ChirpClustered(_) => {
            // Kink-resolved panel count: enough panels across the half-period so
            // the clustered spacing near the kink resolves the kink width
            // `tau_kink ~ beta / (2 * pi * bandwidth)` and curvature `omega_max`.
            let kink_scale = (0.5 * beta * omega_max / (bandwidth as f64).sqrt()).ceil() as usize;
            let mode_scale = (bandwidth as f64).sqrt().ceil() as usize * 4;
            if kink_scale > mode_scale {
                kink_scale
            } else {
                mode_scale
            }
        }
    };
    let base_nodes = next_power_of_two_checked(raw_base)?;
    let mut rungs = Vec::with_capacity(rung_count);
    let mut current = base_nodes;
    for _ in 0..rung_count {
        rungs.push(current);
        current = current
            .checked_mul(2)
            .ok_or_else(|| prefactor_numerical("GY mesh ladder overflowed"))?;
    }
    Ok(PrefactorMeshSchedule {
        base_nodes,
        rungs,
        orbit_bandwidth: bandwidth,
        omega_max,
        matsubara_scale,
    })
}

/// Sample mass-weighted Hessian columns via `Pes::directional` at a single geometry.
fn sample_mass_weighted_hessian<P: Pes>(
    x: &[f64],
    masses: &[f64],
    pes: &mut P,
) -> Result<(Vec<f64>, u64), SiError> {
    let d = masses.len();
    if x.len() != d || d == 0 {
        return Err(prefactor_invalid(
            "Hessian sample geometry dimension mismatch",
        ));
    }
    let mut inv_sqrt_m = Vec::with_capacity(d);
    for &m in masses {
        if !(m.is_finite() && m > 0.0) {
            return Err(prefactor_invalid("mass must be finite and positive"));
        }
        inv_sqrt_m.push(m.sqrt().recip());
    }
    let mut w = vec![0.0; d * d];
    let mut unit = vec![0.0; d];
    for col in 0..d {
        unit[col] = inv_sqrt_m[col];
        let prod = pes.directional(x, &unit)?;
        unit[col] = 0.0;
        if prod.value.len() != d {
            return Err(prefactor_invalid("directional HVP length mismatch"));
        }
        for row in 0..d {
            let val = prod.value[row] * inv_sqrt_m[row];
            if !val.is_finite() {
                return Err(SiError::NonFiniteCurvature);
            }
            w[row * d + col] = val;
        }
    }
    for row in 0..d {
        for col in (row + 1)..d {
            let mean = 0.5 * (w[row * d + col] + w[col * d + row]);
            w[row * d + col] = mean;
            w[col * d + row] = mean;
        }
    }
    Ok((w, d as u64))
}

/// Estimate the maximum curvature frequency `omega_max = sqrt(max |lambda(W(tau))|)`
/// by sampling the mass-weighted Hessian at both turning points and the kink centre.
pub fn estimate_orbit_omega_max<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    tau_star: f64,
    pes: &mut P,
) -> Result<(f64, u64), SiError> {
    let d = masses.len();
    let sample_times = [0.0, tau_star, 0.5 * beta];
    let path = spectral::cosine_path(coeff, k_count, d, beta, &sample_times);
    let mut max_abs = 0.0_f64;
    let mut hvps = 0u64;
    for idx in 0..sample_times.len() {
        let x = &path[idx * d..(idx + 1) * d];
        let (w, count) = sample_mass_weighted_hessian(x, masses, pes)?;
        hvps = hvps
            .checked_add(count)
            .ok_or_else(|| prefactor_numerical("HVP count overflowed"))?;
        let (evals, _) = linalg::eigh(&w, d)?;
        for &val in &evals {
            if !val.is_finite() {
                return Err(SiError::NonFiniteCurvature);
            }
            if val.abs() > max_abs {
                max_abs = val.abs();
            }
        }
    }
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "orbit curvature spectrum vanished",
        }));
    }
    Ok((max_abs.sqrt(), hvps))
}

/// Build left (`0..tau*`) and right (`tau*..beta/2`) half-period panel edge arrays
/// using canonical `gauss_jacobi_quad` rules.
pub fn build_clustered_half_period_edges(
    half: f64,
    tau_star: f64,
    panels: usize,
    kind: GaussJacobiMeshKind,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if !(half.is_finite()
        && half > 0.0
        && tau_star.is_finite()
        && tau_star > 0.0
        && tau_star < half)
    {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "tau_star must lie strictly inside (0, beta/2)",
        }));
    }
    if panels < 2 {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "at least 2 half-period panels are required",
        }));
    }
    match kind {
        GaussJacobiMeshKind::UniformHalfPeriod => {
            let left_count = {
                let raw = ((tau_star / half) * panels as f64).round() as usize;
                if raw == 0 || raw >= panels {
                    return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                        detail: "turning point leaves no panel on one side",
                    }));
                }
                raw
            };
            let right_count = panels - left_count;
            let left: Vec<f64> = (0..=left_count)
                .map(|j| tau_star * j as f64 / left_count as f64)
                .collect();
            let right: Vec<f64> = (0..=right_count)
                .map(|j| tau_star + (half - tau_star) * j as f64 / right_count as f64)
                .collect();
            Ok((left, right))
        }
        GaussJacobiMeshKind::TurningPointJacobi => {
            let left_count = {
                let raw = ((tau_star / half) * panels as f64).round() as usize;
                if raw == 0 || raw >= panels {
                    return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                        detail: "turning point leaves no panel on one side",
                    }));
                }
                raw
            };
            let right_count = panels - left_count;
            // Canonical `gauss_jacobi_quad::half_period_grid` supplies the exact
            // Gauss--Jacobi (alpha = beta = -1/2) Chebyshev--Lobatto angles
            // `theta_j = pi * j / m`, clustering quadratically at both turning
            // points (`0`, `half`) and at the kink centre (`tau_star`).
            let (theta_l, _, _) = gauss_jacobi_quad::half_period_grid(left_count, 2.0 * half)?;
            let mut left = Vec::with_capacity(left_count + 1);
            for &th in &theta_l {
                left.push(0.5 * tau_star * (1.0 - rgsafemath_core::cos_certified(th)));
            }
            left[0] = 0.0;
            left[left_count] = tau_star;

            let (theta_r, _, _) = gauss_jacobi_quad::half_period_grid(right_count, 2.0 * half)?;
            let span_r = half - tau_star;
            let mut right = Vec::with_capacity(right_count + 1);
            for &th in &theta_r {
                right.push(tau_star + 0.5 * span_r * (1.0 - rgsafemath_core::cos_certified(th)));
            }
            right[0] = tau_star;
            right[right_count] = half;
            Ok((left, right))
        }
        GaussJacobiMeshKind::ChirpClustered(map) => {
            let beta = 2.0 * half;
            let grid = crate::chirp::ChirpGrid::new(map, beta, panels)?;
            let mut left = Vec::new();
            let mut right = Vec::new();
            left.push(0.0);
            for &t in grid.tau.iter().skip(1).take(panels.saturating_sub(1)) {
                if t < tau_star {
                    left.push(t);
                } else if t > tau_star {
                    if right.is_empty() {
                        right.push(tau_star);
                    }
                    right.push(t);
                }
            }
            left.push(tau_star);
            if right.is_empty() {
                right.push(tau_star);
            }
            right.push(half);
            if left.len() < 2 || right.len() < 2 {
                return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                    detail: "chirp grid left an empty half-period leg",
                }));
            }
            Ok((left, right))
        }
    }
}

/// Output of [`gauss_jacobi_fourier_blocks`].
#[derive(Debug, Clone)]
pub struct GaussJacobiFourier {
    pub hat: Vec<Complex<f64>>,
    pub w_ref: Vec<f64>,
    pub hvps: u64,
}

/// Project `W(tau)` into Fourier blocks `hat[0..nq*d*d]` using Gauss--Jacobi
/// turning-point and kink clustered panels (`gauss_jacobi_quad::half_period_grid`
/// + `gauss_jacobi_quad::gauss_legendre_two_point`) on `[0, beta/2]`.
///
/// The turning-point piecewise-constant baseline (`W(0)` on `[0, tau*]`,
/// `W(beta/2)` on `[tau*, beta/2]`) is integrated analytically so only the
/// localized kink perturbation `W(tau) - W_endpoint` (which decays exponentially
/// in the wide dwell panels) is integrated numerically.
///
/// Exploits reflection symmetry `W(beta - tau) = W(tau)` so every Fourier block
/// is real (`hat[n] = hat[nq - n]`). Also returns the turning-point average
/// `W_ref = 0.5 * (W(0) + W(beta/2))` and the total HVP count.
pub fn gauss_jacobi_fourier_blocks<P: Pes>(
    orbit: &HillOrbit<'_>,
    tau_star: f64,
    panels: usize,
    nq: usize,
    max_harmonic: usize,
    pes: &mut P,
) -> Result<GaussJacobiFourier, SiError> {
    let coeff = orbit.coeff;
    let k_count = orbit.k_count;
    let beta = orbit.beta;
    let masses = orbit.masses;
    let d = masses.len();
    let half = 0.5 * beta;
    let (left_edges, right_edges) = build_clustered_half_period_edges(
        half,
        tau_star,
        panels,
        GaussJacobiMeshKind::TurningPointJacobi,
    )?;
    let mut quad_points: Vec<(f64, f64, bool)> = Vec::new();
    for (is_left, edges) in [(true, &left_edges), (false, &right_edges)] {
        for pair in edges.windows(2) {
            let h = pair[1] - pair[0];
            let center = 0.5 * (pair[0] + pair[1]);
            for (tau, weight) in gauss_jacobi_quad::gauss_legendre_two_point(center, h)? {
                quad_points.push((tau, weight, is_left));
            }
        }
    }
    let mut taus: Vec<f64> = Vec::with_capacity(quad_points.len() + 2);
    taus.push(0.0);
    taus.push(half);
    for &(tau, _, _) in &quad_points {
        taus.push(tau);
    }
    let path = spectral::cosine_path(coeff, k_count, d, beta, &taus);
    let (w0, c0) = sample_mass_weighted_hessian(&path[0..d], masses, pes)?;
    let (wh, ch) = sample_mass_weighted_hessian(&path[d..2 * d], masses, pes)?;
    let mut hvps = c0
        .checked_add(ch)
        .ok_or_else(|| prefactor_numerical("HVP count overflowed"))?;
    let mut w_ref = vec![0.0; d * d];
    for i in 0..d * d {
        w_ref[i] = 0.5 * (w0[i] + wh[i]);
    }
    let n_half = nq / 2;
    let n_limit = if max_harmonic < n_half {
        max_harmonic
    } else {
        n_half
    };
    let mut hat = vec![Complex::new(0.0, 0.0); nq * d * d];
    let omega = 2.0 * PI / beta;

    // Exact analytical Fourier coefficients of the piecewise-constant baseline:
    // W_0 on [0, tau*] and W_h on [tau*, beta/2].
    let frac_l = 2.0 * tau_star / beta;
    let frac_r = 1.0 - frac_l;
    for i in 0..d * d {
        hat[i].re = frac_l * w0[i] + frac_r * wh[i];
    }
    for n in 1..=n_limit {
        let coeff_step =
            rgsafemath_core::sin_certified(omega * n as f64 * tau_star) / (PI * n as f64);
        let dst = n * d * d;
        for i in 0..d * d {
            hat[dst + i].re = coeff_step * (w0[i] - wh[i]);
        }
    }

    let mut delta_w = vec![0.0; d * d];
    for (idx, &(tau, weight, is_left)) in quad_points.iter().enumerate() {
        let x = &path[(idx + 2) * d..(idx + 3) * d];
        let (w_loc, count) = sample_mass_weighted_hessian(x, masses, pes)?;
        hvps = hvps
            .checked_add(count)
            .ok_or_else(|| prefactor_numerical("HVP count overflowed"))?;
        let base = if is_left { &w0 } else { &wh };
        let mut max_delta = 0.0_f64;
        for i in 0..d * d {
            let diff = w_loc[i] - base[i];
            delta_w[i] = diff;
            if diff.abs() > max_delta {
                max_delta = diff.abs();
            }
        }
        if max_delta == 0.0 {
            continue;
        }
        let norm_w = 2.0 * weight / beta;
        let phi = omega * tau;
        let c1 = rgsafemath_core::cos_certified(phi);
        let two_c1 = 2.0 * c1;
        let mut c_prev = 1.0;
        let mut c_curr = c1;
        for i in 0..d * d {
            hat[i].re += norm_w * delta_w[i];
        }
        if n_limit >= 1 {
            let w1 = norm_w * c_curr;
            for i in 0..d * d {
                hat[d * d + i].re += w1 * delta_w[i];
            }
        }
        for n in 2..=n_limit {
            let c_next = two_c1 * c_curr - c_prev;
            c_prev = c_curr;
            c_curr = c_next;
            let wn = norm_w * c_curr;
            let dst = n * d * d;
            for i in 0..d * d {
                hat[dst + i].re += wn * delta_w[i];
            }
        }
    }
    for n in 1..=n_limit {
        if n < n_half {
            let mirror = nq - n;
            for i in 0..d * d {
                hat[mirror * d * d + i] = hat[n * d * d + i];
            }
        }
    }
    Ok(GaussJacobiFourier { hat, w_ref, hvps })
}

/// Evaluate one Hill mesh rung under the chosen [`HillTailMode`].
pub fn evaluate_hill_rung<P: Pes>(
    orbit: &HillOrbit<'_>,
    nq: usize,
    modes: usize,
    tau_star: f64,
    tail_mode: HillTailMode,
    pes: &mut P,
) -> Result<PrefactorMeshRung, SiError> {
    let d = orbit.masses.len();
    let beta = orbit.beta;
    match tail_mode {
        HillTailMode::StandardMean => {
            let mut counter = crate::counter::CallCounter::default();
            let (w, _) = spectral::fluctuation_samples(
                orbit.coeff,
                orbit.k_count,
                beta,
                orbit.masses,
                pes,
                &mut counter,
                nq,
            )?;
            let hvps = (nq / 2 + 1) as u64 * d as u64;
            let ratio = if orbit.n_remove > 0 {
                hill_log_ratio_bordered(
                    &w,
                    nq,
                    d,
                    beta,
                    orbit.coeff,
                    orbit.k_count,
                    orbit.masses,
                    orbit.n_remove,
                    Some(modes),
                    true,
                )?
            } else {
                crate::hill::hill_log_ratio(&w, nq, d, beta, 0, Some(modes), true)?
            };
            let tail_shift = -0.5 * (ratio.tail + ratio.coupling);
            let core_value = ratio.raw - tail_shift;
            Ok(PrefactorMeshRung {
                nodes: nq,
                spacing: beta / nq as f64,
                value: ratio.raw,
                core_value,
                tail_shift,
                tail_remainder_estimate: 0.5 * ratio.third_order.abs(),
                negative_modes: Some(ratio.n_negative_kept),
                hvps,
                tail_refused: false,
            })
        }
        HillTailMode::TurningPointHarmonic => {
            let mut counter = crate::counter::CallCounter::default();
            let (w, _) = spectral::fluctuation_samples(
                orbit.coeff,
                orbit.k_count,
                beta,
                orbit.masses,
                pes,
                &mut counter,
                nq,
            )?;
            let hvps = (nq / 2 + 1) as u64 * d as u64;
            let ratio = hill_log_ratio_harmonic_tail(&w, nq, orbit, modes, None)?;
            Ok(PrefactorMeshRung {
                nodes: nq,
                spacing: beta / nq as f64,
                value: ratio.raw,
                core_value: ratio.core_raw - 0.5 * ratio.harmonic_tail,
                tail_shift: ratio.perturbative_tail_shift,
                tail_remainder_estimate: ratio.tail_remainder_estimate,
                negative_modes: Some(ratio.n_negative_kept),
                hvps,
                tail_refused: false,
            })
        }
        HillTailMode::LocalHarmonicAsymptotic => {
            let mut counter = crate::counter::CallCounter::default();
            let (w, _) = spectral::fluctuation_samples(
                orbit.coeff,
                orbit.k_count,
                beta,
                orbit.masses,
                pes,
                &mut counter,
                nq,
            )?;
            let hvps = (nq / 2 + 1) as u64 * d as u64;
            let ratio = hill_log_ratio_local_harmonic(&w, nq, orbit, modes, None)?;
            Ok(PrefactorMeshRung {
                nodes: nq,
                spacing: beta / nq as f64,
                value: ratio.raw,
                core_value: ratio.core_raw - 0.5 * ratio.harmonic_tail,
                tail_shift: ratio.perturbative_tail_shift,
                tail_remainder_estimate: ratio.tail_remainder_estimate,
                negative_modes: Some(ratio.n_negative_kept),
                hvps,
                tail_refused: false,
            })
        }
        HillTailMode::GaussJacobiClusteredTurningPoint => {
            // Use `panels = nq / 4` clustered panels (2 GL points each -> `nq / 2` PES samples,
            // matching the half-period cost of uniform `nq`).
            let panels = nq / 4;
            if panels < 2 {
                return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                    detail: "clustered Hill mesh has fewer than two panels",
                }));
            }
            let max_harm = modes.saturating_mul(2);
            let proj = gauss_jacobi_fourier_blocks(orbit, tau_star, panels, nq, max_harm, pes)?;
            let ratio = hill_harmonic_tail_from_fourier(
                &proj.hat,
                &proj.w_ref,
                nq,
                orbit,
                modes,
                logdet_tolerance(),
            )?;
            Ok(PrefactorMeshRung {
                nodes: nq,
                spacing: beta / nq as f64,
                value: ratio.raw,
                core_value: ratio.core_raw - 0.5 * ratio.harmonic_tail,
                tail_shift: ratio.perturbative_tail_shift,
                tail_remainder_estimate: ratio.tail_remainder_estimate,
                negative_modes: Some(ratio.n_negative_kept),
                hvps: proj.hvps,
                tail_refused: false,
            })
        }
    }
}

/// Run the full system-derived Hill mesh ladder and certify it via
/// [`certify_prefactor_sequence`].
pub fn certify_hill_prefactor<P: Pes>(
    orbit: &HillOrbit<'_>,
    tau_star: f64,
    tail_mode: HillTailMode,
    policy: &PrefactorCertPolicy,
    rung_count: usize,
    pes: &mut P,
) -> Result<PrefactorCertificate, SiError> {
    let (omega_max, omega_hvps) = estimate_orbit_omega_max(
        orbit.coeff,
        orbit.k_count,
        orbit.beta,
        orbit.masses,
        tau_star,
        pes,
    )?;
    // Kinetic bandwidth uses the action budget. The ln κ bar is `policy.tolerance`.
    let schedule = derive_hill_mesh_schedule(
        orbit.coeff,
        orbit.k_count,
        orbit.beta,
        orbit.masses,
        omega_max,
        action_tolerance(),
        rung_count,
    )?;
    let mut rungs = Vec::with_capacity(schedule.rungs.len());
    for (idx, &nq) in schedule.rungs.iter().enumerate() {
        let modes = nq / 8;
        if modes < 2 {
            return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                detail: "Hill schedule has fewer than two retained modes",
            }));
        }
        let mut rung = evaluate_hill_rung(orbit, nq, modes, tau_star, tail_mode, pes)?;
        if idx == 0 {
            rung.hvps = rung
                .hvps
                .checked_add(omega_hvps)
                .ok_or_else(|| prefactor_numerical("HVP count overflowed"))?;
        }
        rungs.push(rung);
    }
    certify_prefactor_sequence(&rungs, policy)
}

// ============================================================================
// Exact Wronskian-Factorized Parity-Separated Gel'fand--Yaglom on Clustered
// Gauss--Jacobi / Gauss--Legendre Magnus Panels
// ============================================================================

/// Reduced mass-weighted curvature `E^T M^{-1/2} H(x) M^{-1/2} E` (`dim x dim`).
fn reduced_hessian<P: Pes>(
    x: &[f64],
    masses: &[f64],
    basis: &[f64],
    dim: usize,
    pes: &mut P,
) -> Result<(Vec<f64>, u64), SiError> {
    let d = masses.len();
    let mut inv_sqrt_m = Vec::with_capacity(d);
    for &m in masses {
        if !(m.is_finite() && m > 0.0) {
            return Err(prefactor_invalid("mass must be finite and positive"));
        }
        inv_sqrt_m.push(m.sqrt().recip());
    }
    let mut w = vec![0.0; dim * dim];
    let mut dir = vec![0.0; d];
    for col in 0..dim {
        for a in 0..d {
            dir[a] = basis[a * dim + col] * inv_sqrt_m[a];
        }
        let prod = pes.directional(x, &dir)?;
        if prod.value.len() != d {
            return Err(prefactor_invalid(
                "reduced Hessian directional length mismatch",
            ));
        }
        for row in 0..dim {
            let mut sum = 0.0;
            for a in 0..d {
                sum += basis[a * dim + row] * inv_sqrt_m[a] * prod.value[a];
            }
            if !sum.is_finite() {
                return Err(SiError::NonFiniteCurvature);
            }
            w[row * dim + col] = sum;
        }
    }
    for row in 0..dim {
        for col in (row + 1)..dim {
            let mean = 0.5 * (w[row * dim + col] + w[col * dim + row]);
            w[row * dim + col] = mean;
            w[col * dim + row] = mean;
        }
    }
    Ok((w, dim as u64))
}

/// Exact symplectic propagator for constant curvature `W = V diag(values) V^T`
/// over signed step `dt`.
fn constant_curvature_transfer(
    values: &[f64],
    vectors: &[f64],
    dim: usize,
    dt: f64,
) -> Result<Vec<f64>, SiError> {
    let m = 2 * dim;
    let mut transfer = vec![0.0; m * m];
    for mode in 0..dim {
        let lam = values[mode];
        let (diag, upper, lower) = if lam > 0.0 {
            let rate = lam.sqrt();
            let arg = dt * rate;
            (
                rgsafemath_core::cosh_certified(arg),
                rgsafemath_core::sinh_certified(arg) / rate,
                rate * rgsafemath_core::sinh_certified(arg),
            )
        } else if lam < 0.0 {
            let rate = (-lam).sqrt();
            let arg = dt * rate;
            (
                rgsafemath_core::cos_certified(arg),
                rgsafemath_core::sin_certified(arg) / rate,
                -rate * rgsafemath_core::sin_certified(arg),
            )
        } else {
            (1.0, dt, 0.0)
        };
        for row in 0..dim {
            let vr = vectors[row * dim + mode];
            for col in 0..dim {
                let outer = vr * vectors[col * dim + mode];
                transfer[row * m + col] += diag * outer;
                transfer[row * m + dim + col] += upper * outer;
                transfer[(dim + row) * m + col] += lower * outer;
                transfer[(dim + row) * m + dim + col] += diag * outer;
            }
        }
    }
    for &entry in &transfer {
        if !entry.is_finite() {
            return Err(prefactor_numerical(
                "constant-curvature transfer overflowed",
            ));
        }
    }
    Ok(transfer)
}

/// Apply `(2*dim x 2*dim)` transfer `t` to a `(2*dim x dim)` Lagrangian frame
/// stored as `dim` columns of length `2*dim`.
fn apply_transfer(t: &[f64], frame: &mut [Vec<f64>], dim: usize) {
    let m = 2 * dim;
    let mut tmp = vec![0.0; m];
    for col in frame.iter_mut() {
        for (r, out) in tmp.iter_mut().enumerate() {
            let row_off = r * m;
            let mut sum = 0.0;
            for (c, &val) in col.iter().enumerate() {
                sum += t[row_off + c] * val;
            }
            *out = sum;
        }
        col.copy_from_slice(&tmp);
    }
}

/// Two-pass Modified Gram--Schmidt QR on a `(2*dim x dim)` frame.
///
/// Overwrites `frame` with orthonormal columns `Q` and returns
/// `(R_upper_triangular_row_major, ln |det R|)` such that `frame_old = Q * R`.
fn qr_orthonormalize_with_r(
    frame: &mut [Vec<f64>],
    dim: usize,
) -> Result<(Vec<f64>, TwoFloat), SiError> {
    let m = 2 * dim;
    let mut r = vec![0.0; dim * dim];
    let mut log_det = TwoFloat::from(0.0);
    for j in 0..dim {
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = 0.0;
                for a in 0..m {
                    dot += frame[i][a] * frame[j][a];
                }
                r[i * dim + j] += dot;
                for a in 0..m {
                    frame[j][a] -= dot * frame[i][a];
                }
            }
        }
        let mut norm2 = 0.0;
        for a in 0..m {
            norm2 += frame[j][a] * frame[j][a];
        }
        let norm = norm2.sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(prefactor_numerical("propagated Lagrangian frame collapsed"));
        }
        r[j * dim + j] = norm;
        log_det += rgsafemath_core::ln_certified(TwoFloat::from(norm));
        let inv = norm.recip();
        for a in 0..m {
            frame[j][a] *= inv;
        }
    }
    Ok((r, log_det))
}

struct LegPropagation {
    q_d: Vec<Vec<f64>>,
    q_n: Vec<Vec<f64>>,
    r_d: Vec<Vec<f64>>,
    r_n: Vec<Vec<f64>>,
    ln_d: TwoFloat,
    ln_n: TwoFloat,
    hvps: u64,
}

/// Propagate both Dirichlet and Neumann frames along a sequence of ordered
/// panel edges `edges[0], edges[1], ..., edges[m]` (ascending for forward leg
/// `0 -> tau*`, descending for backward leg `beta/2 -> tau*`) using 4th-order
/// Gauss--Legendre commutator-free Magnus steps with exact micro-stepped QR.
fn propagate_leg<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    edges: &[f64],
    forward: bool,
) -> Result<LegPropagation, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let dim = problem.dim;
    let m = 2 * dim;
    let mut q_d = vec![vec![0.0; m]; dim];
    let mut q_n = vec![vec![0.0; m]; dim];
    let p_sign = if forward { 1.0 } else { -1.0 };
    for j in 0..dim {
        q_d[j][dim + j] = p_sign;
        q_n[j][j] = 1.0;
    }
    let mut r_d: Vec<Vec<f64>> = Vec::new();
    let mut r_n: Vec<Vec<f64>> = Vec::new();
    let mut ln_d = TwoFloat::from(0.0);
    let mut ln_n = TwoFloat::from(0.0);
    let mut hvps = 0u64;

    let root3 = 3.0_f64.sqrt();
    let high = (3.0 + 2.0 * root3) / 6.0;
    let low = (3.0 - 2.0 * root3) / 6.0;
    // Bound transfer growth by `eps^(-1/2)`: `cosh(phase)` then leaves
    // at least a square-root-epsilon relative margin before each QR.
    let max_micro_phase = -0.5 * rgsafemath_core::ln_certified(f64::EPSILON);
    // QR frames stored for one half-step. A larger count is refused before
    // the loop allocates them.
    const MAX_GY_MICRO_STEPS: usize = 1 << 20;

    for pair in edges.windows(2) {
        let t_start = pair[0];
        let t_end = pair[1];
        let signed_h = t_end - t_start;
        let abs_h = signed_h.abs();
        if !(abs_h > 0.0 && abs_h.is_finite()) {
            return Err(prefactor_numerical(
                "degenerate Gel'fand--Yaglom panel width",
            ));
        }
        let center = 0.5 * (t_start + t_end);
        let gl = gauss_jacobi_quad::gauss_legendre_two_point(center, abs_h)?;
        // Order the two Gauss--Legendre nodes along the direction of propagation.
        let (tau_first, tau_second) = if signed_h > 0.0 {
            (gl[0].0, gl[1].0)
        } else {
            (gl[1].0, gl[0].0)
        };
        let x1 = (problem.orbit_at)(tau_first)?;
        let (w1, c1) = reduced_hessian(&x1, problem.masses, problem.basis, dim, pes)?;
        let x2 = (problem.orbit_at)(tau_second)?;
        let (w2, c2) = reduced_hessian(&x2, problem.masses, problem.basis, dim, pes)?;
        hvps = hvps
            .checked_add(c1)
            .and_then(|s| s.checked_add(c2))
            .ok_or_else(|| prefactor_numerical("HVP count overflowed"))?;

        let half_h = 0.5 * signed_h;
        for weights in [[high, low], [low, high]] {
            let mut w_eff = vec![0.0; dim * dim];
            for idx in 0..dim * dim {
                w_eff[idx] = weights[0] * w1[idx] + weights[1] * w2[idx];
            }
            let (values, vectors) = linalg::eigh(&w_eff, dim)?;
            let mut max_abs_lam = 0.0_f64;
            for &lam in &values {
                if !lam.is_finite() {
                    return Err(SiError::NonFiniteCurvature);
                }
                if lam.abs() > max_abs_lam {
                    max_abs_lam = lam.abs();
                }
            }
            let omega_eff = max_abs_lam.sqrt();
            let phase = omega_eff * half_h.abs();
            let sub_steps = if phase > max_micro_phase {
                let ratio = phase / max_micro_phase;
                let over_cap = !ratio.is_finite() || ratio > MAX_GY_MICRO_STEPS as f64;
                if over_cap {
                    let reported = if ratio.is_finite() && ratio <= usize::MAX as f64 {
                        ratio.ceil() as usize
                    } else {
                        usize::MAX
                    };
                    return Err(SiError::prefactor(PrefactorRefusal::ExcessiveMicroSteps {
                        sub_steps: reported,
                        limit: MAX_GY_MICRO_STEPS,
                    }));
                }
                ratio.ceil() as usize
            } else {
                1usize
            };
            let dt = half_h / sub_steps as f64;
            let transfer = constant_curvature_transfer(&values, &vectors, dim, dt)?;
            for _ in 0..sub_steps {
                apply_transfer(&transfer, &mut q_d, dim);
                let (rd, ld) = qr_orthonormalize_with_r(&mut q_d, dim)?;
                r_d.push(rd);
                ln_d += ld;

                apply_transfer(&transfer, &mut q_n, dim);
                let (rn, ln) = qr_orthonormalize_with_r(&mut q_n, dim)?;
                r_n.push(rn);
                ln_n += ln;
            }
        }
    }
    Ok(LegPropagation {
        q_d,
        q_n,
        r_d,
        r_n,
        ln_d,
        ln_n,
        hvps,
    })
}

/// Symplectic inner product `A^T J B` (`dim x dim`, row-major) where
/// `J = [[0, I], [-I, 0]]` and frames are stored as `dim` columns of length `2*dim`.
pub(crate) fn symplectic_wronskian(left: &[Vec<f64>], right: &[Vec<f64>], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut sum = 0.0;
            for a in 0..dim {
                sum += left[i][a] * right[j][dim + a] - left[i][dim + a] * right[j][a];
            }
            out[i * dim + j] = sum;
        }
    }
    out
}

/// Euclidean inner product `A^T B` (`dim x dim`, row-major).
pub(crate) fn frame_inner(left: &[Vec<f64>], right: &[Vec<f64>], dim: usize) -> Vec<f64> {
    let m = 2 * dim;
    let mut out = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut sum = 0.0;
            for a in 0..m {
                sum += left[i][a] * right[j][a];
            }
            out[i * dim + j] = sum;
        }
    }
    out
}

/// Log-scaled backward triangular sweep computing `mathcal{R}^{-1} v = R_1^{-1} ... R_m^{-1} v`.
///
/// Returns `(unit_vector, log_norm)` such that `mathcal{R}^{-1} v = exp(log_norm) * unit_vector`,
/// avoiding underflow even when `log_norm < -1000`.
///
/// A finite zero vector returns `(0, 0)`: `exp(0) * 0 = 0`, and there is no
/// unit direction. A non-finite vector or an overflowed norm is
/// [`SiError::NonFinite`], not a zero.
fn apply_inv_r_chain(
    r_chain: &[Vec<f64>],
    v: &[f64],
    dim: usize,
) -> Result<(Vec<f64>, f64), SiError> {
    if v.iter().any(|entry| !entry.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("inverse R-chain vector"),
        });
    }
    let mut w = v.to_vec();
    let mut init_norm2 = 0.0;
    for &entry in &w {
        init_norm2 += entry * entry;
    }
    let init_norm = init_norm2.sqrt();
    // A finite zero is `exp(0) * 0`. A NaN or an overflowed norm must not
    // take that path: dropping it as a zero lets the prefactor return `Ok`.
    if !init_norm.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("inverse R-chain vector"),
        });
    }
    if init_norm == 0.0 {
        return Ok((vec![0.0; dim], 0.0));
    }
    let mut log_scale = rgsafemath_core::ln_certified(init_norm);
    let inv0 = init_norm.recip();
    for entry in &mut w {
        *entry *= inv0;
    }
    for r in r_chain.iter().rev() {
        // Back-substitution for upper-triangular `R x = w`.
        for i in (0..dim).rev() {
            let mut rhs = w[i];
            for j in (i + 1)..dim {
                rhs -= r[i * dim + j] * w[j];
            }
            let diag = r[i * dim + i];
            if !(diag.is_finite() && diag != 0.0) {
                return Err(prefactor_numerical(
                    "singular QR factor in backward Wronskian sweep",
                ));
            }
            w[i] = rhs / diag;
        }
        let mut n2 = 0.0;
        for &entry in &w {
            n2 += entry * entry;
        }
        let norm = n2.sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(prefactor_numerical(
                "backward Wronskian sweep vector collapsed",
            ));
        }
        log_scale += rgsafemath_core::ln_certified(norm);
        let inv = norm.recip();
        for entry in &mut w {
            *entry *= inv;
        }
    }
    Ok((w, log_scale))
}

/// Signed number represented in log-magnitude form: `sign * exp(log_abs)`.
#[derive(Debug, Clone, Copy)]
struct SignedLog {
    sign: f64,
    log_abs: f64,
}

impl SignedLog {
    fn zero() -> Self {
        Self {
            sign: 0.0,
            log_abs: f64::NEG_INFINITY,
        }
    }

    fn from_scaled(value: f64, log_scale: f64) -> Self {
        if !value.is_finite() || log_scale.is_nan() || log_scale == f64::INFINITY {
            Self {
                sign: f64::NAN,
                log_abs: f64::NAN,
            }
        } else if value == 0.0 || log_scale == f64::NEG_INFINITY {
            Self::zero()
        } else if value > 0.0 {
            Self {
                sign: 1.0,
                log_abs: log_scale + rgsafemath_core::ln_certified(value),
            }
        } else {
            Self {
                sign: -1.0,
                log_abs: log_scale + rgsafemath_core::ln_certified(-value),
            }
        }
    }

    fn add(self, other: Self) -> Self {
        if self.sign == 0.0 {
            return other;
        }
        if other.sign == 0.0 {
            return self;
        }
        if !(self.sign.is_finite()
            && other.sign.is_finite()
            && self.log_abs.is_finite()
            && other.log_abs.is_finite())
        {
            return Self {
                sign: f64::NAN,
                log_abs: f64::NAN,
            };
        }
        let (hi, lo) = if self.log_abs >= other.log_abs {
            (self, other)
        } else {
            (other, self)
        };
        let shift = lo.log_abs - hi.log_abs;
        let combined = hi.sign + lo.sign * rgsafemath_core::exp_certified(shift);
        if combined == 0.0 {
            Self::zero()
        } else if combined > 0.0 {
            Self {
                sign: 1.0,
                log_abs: hi.log_abs + rgsafemath_core::ln_certified(combined),
            }
        } else {
            Self {
                sign: -1.0,
                log_abs: hi.log_abs + rgsafemath_core::ln_certified(-combined),
            }
        }
    }

    fn neg(self) -> Self {
        Self {
            sign: -self.sign,
            log_abs: self.log_abs,
        }
    }

    fn mul(self, other: Self) -> Self {
        if self.sign == 0.0 || other.sign == 0.0 {
            Self::zero()
        } else if !(self.sign.is_finite()
            && other.sign.is_finite()
            && self.log_abs.is_finite()
            && other.log_abs.is_finite())
        {
            Self {
                sign: f64::NAN,
                log_abs: f64::NAN,
            }
        } else {
            Self {
                sign: self.sign * other.sign,
                log_abs: self.log_abs + other.log_abs,
            }
        }
    }

    fn to_f64(self) -> Result<f64, SiError> {
        if self.sign == 0.0 && self.log_abs == f64::NEG_INFINITY {
            return Ok(0.0);
        }
        if !(self.sign.is_finite() && self.log_abs.is_finite()) {
            return Err(SiError::prefactor(PrefactorRefusal::NumericalFailure {
                stage: "non-finite signed-log value",
            }));
        }
        let min_subnormal_log = rgsafemath_core::ln_certified(f64::from_bits(1));
        if self.log_abs < min_subnormal_log {
            return Ok(0.0);
        }
        let value = self.sign * rgsafemath_core::exp_certified(self.log_abs);
        if !value.is_finite() {
            return Err(SiError::prefactor(PrefactorRefusal::NumericalFailure {
                stage: "signed-log conversion overflowed",
            }));
        }
        Ok(value)
    }
}

/// Evaluate `left^T (R_N^{-T} R_D^{-1}) right = (R_N^{-1} left)^T (R_D^{-1} right)` in log-space.
fn bilinear_s_log(
    r_n: &[Vec<f64>],
    r_d: &[Vec<f64>],
    left: &[f64],
    right: &[f64],
    dim: usize,
) -> Result<SignedLog, SiError> {
    let (u, lu) = apply_inv_r_chain(r_n, left, dim)?;
    let (v, lv) = apply_inv_r_chain(r_d, right, dim)?;
    if !(lu.is_finite() && lv.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("inverse R-chain scale"),
        });
    }
    let mut dot = 0.0;
    for i in 0..dim {
        dot += u[i] * v[i];
    }
    Ok(SignedLog::from_scaled(dot, lu + lv))
}

fn mat_vec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    for r in 0..rows {
        let mut sum = 0.0;
        for c in 0..cols {
            sum += a[r * cols + c] * x[c];
        }
        out[r] = sum;
    }
    out
}

fn mat_t_vec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; cols];
    for r in 0..rows {
        let xr = x[r];
        for c in 0..cols {
            out[c] += a[r * cols + c] * xr;
        }
    }
    out
}

fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    out
}

fn mat_transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    out
}

/// Frame coordinates of `r` zero-mode vectors `(psi, psi_dot)` inside an
/// orthonormal `(2*dim x dim)` frame, orthonormalized via 2-pass MGS.
fn frame_coordinates_f64(
    frame: &[Vec<f64>],
    psi: &[f64],
    psi_dot: &[f64],
    dim: usize,
    r: usize,
) -> Result<Vec<Vec<f64>>, SiError> {
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(r);
    for m in 0..r {
        let mut coord = vec![0.0; dim];
        for j in 0..dim {
            let mut sum = 0.0;
            for a in 0..dim {
                sum += frame[j][a] * psi[a * r + m] + frame[j][dim + a] * psi_dot[a * r + m];
            }
            coord[j] = sum;
        }
        cols.push(coord);
    }
    // Orthonormalize the coordinate columns.
    for j in 0..r {
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = 0.0;
                for a in 0..dim {
                    dot += cols[i][a] * cols[j][a];
                }
                for a in 0..dim {
                    let v = cols[i][a];
                    cols[j][a] -= dot * v;
                }
            }
        }
        let mut n2 = 0.0;
        for a in 0..dim {
            n2 += cols[j][a] * cols[j][a];
        }
        let norm = n2.sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(prefactor_numerical("zero-mode frame projection vanished"));
        }
        let inv = norm.recip();
        for a in 0..dim {
            cols[j][a] *= inv;
        }
    }
    Ok(cols)
}

/// Orthonormal complement of `cols` in `R^dim`, returned as `(dim x kept)` row-major.
fn complement_f64(cols: &[Vec<f64>], dim: usize) -> Result<Vec<f64>, SiError> {
    let r = cols.len();
    let kept = dim
        .checked_sub(r)
        .ok_or_else(|| prefactor_invalid("more zero modes than propagated dimensions"))?;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(kept);
    for axis in 0..dim {
        if basis.len() == kept {
            break;
        }
        let mut v = vec![0.0; dim];
        v[axis] = 1.0;
        for _pass in 0..2 {
            for q in cols.iter().chain(&basis) {
                let mut dot = 0.0;
                for a in 0..dim {
                    dot += q[a] * v[a];
                }
                for a in 0..dim {
                    v[a] -= dot * q[a];
                }
            }
        }
        let mut n2 = 0.0;
        for &val in &v {
            n2 += val * val;
        }
        let norm = n2.sqrt();
        let independence_threshold = (dim as f64 * f64::EPSILON).sqrt();
        if norm > independence_threshold {
            let inv = norm.recip();
            for val in &mut v {
                *val *= inv;
            }
            basis.push(v);
        }
    }
    if basis.len() != kept {
        return Err(prefactor_numerical(
            "failed to complete orthonormal complement",
        ));
    }
    let mut out = vec![0.0; dim * kept];
    for a in 0..dim {
        for j in 0..kept {
            out[a * kept + j] = basis[j][a];
        }
    }
    Ok(out)
}

fn log_abs_det_dense(a: &[f64], n: usize) -> Result<f64, SiError> {
    if n == 0 {
        return Ok(0.0);
    }
    if n == 1 {
        let mag = a[0].abs();
        if !(mag > 0.0 && mag.is_finite()) {
            return Err(prefactor_numerical("scalar matched Wronskian vanished"));
        }
        return Ok(rgsafemath_core::ln_certified(mag));
    }
    let sv = linalg::svd_values(a, n, n)?;
    let mut acc = 0.0;
    for &s in &sv {
        if !(s > 0.0 && s.is_finite()) {
            return Err(prefactor_numerical(
                "matched Wronskian lost a nonzero direction",
            ));
        }
        acc += rgsafemath_core::ln_certified(s);
    }
    Ok(acc)
}

fn dense_det_sign(a: &[f64], n: usize) -> Result<f64, SiError> {
    if a.len() != n * n {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "signed determinant dimensions do not match",
        }));
    }
    let mut work = a.to_vec();
    let mut sign = 1.0;
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if work[row * n + col].abs() > work[pivot * n + col].abs() {
                pivot = row;
            }
        }
        let diagonal = work[pivot * n + col];
        if !(diagonal.is_finite() && diagonal != 0.0) {
            return Err(SiError::prefactor(PrefactorRefusal::NumericalFailure {
                stage: "signed determinant is singular",
            }));
        }
        if pivot != col {
            for entry in 0..n {
                work.swap(col * n + entry, pivot * n + entry);
            }
            sign = -sign;
        }
        let pivot_value = work[col * n + col];
        if pivot_value < 0.0 {
            sign = -sign;
        }
        for row in (col + 1)..n {
            let factor = work[row * n + col] / pivot_value;
            for entry in (col + 1)..n {
                work[row * n + entry] -= factor * work[col * n + entry];
            }
        }
    }
    Ok(sign)
}

struct WronskianFactors<'a> {
    c_f: &'a [f64],
    c_b: &'a [f64],
    m_fb: &'a [f64],
    omega_d_clean: &'a [f64],
    fwd: &'a LegPropagation,
    bwd: &'a LegPropagation,
    dim: usize,
}

/// Evaluate the log-scaled perturbation `u^T Delta_Omega v` where
/// `Delta_Omega = C_f^T M_fb S_b^T + S_f M_fb C_b - S_f Omega_D_clean S_b^T`.
fn delta_omega_bilinear_log(
    u: &[f64],
    v: &[f64],
    wf: &WronskianFactors<'_>,
) -> Result<SignedLog, SiError> {
    let dim = wf.dim;
    // Term 2: u^T C_f^T M_fb S_b^T v = (M_fb^T C_f u)^T S_b^T v = v^T S_b (M_fb^T C_f u)
    let cf_u = mat_vec(wf.c_f, dim, dim, u);
    let rhs_b = mat_t_vec(wf.m_fb, dim, dim, &cf_u);
    let term2 = bilinear_s_log(&wf.bwd.r_n, &wf.bwd.r_d, v, &rhs_b, dim)?;

    // Term 3: u^T S_f M_fb C_b v
    let cb_v = mat_vec(wf.c_b, dim, dim, v);
    let rhs_f = mat_vec(wf.m_fb, dim, dim, &cb_v);
    let term3 = bilinear_s_log(&wf.fwd.r_n, &wf.fwd.r_d, u, &rhs_f, dim)?;

    // Term 4: -u^T S_f Omega_D_clean S_b^T v
    //       = -(R_{N,f}^{-1} u)^T (R_{D,f}^{-1} Omega_D_clean R_{D,b}^{-T}) (R_{N,b}^{-1} v)
    let lead = term2.add(term3);
    let mut term4 = SignedLog::zero();
    for j in 0..dim {
        let mut ej = vec![0.0; dim];
        ej[j] = 1.0;
        let sf_j = bilinear_s_log(&wf.fwd.r_n, &wf.fwd.r_d, u, &ej, dim)?;
        if sf_j.sign == 0.0 {
            continue;
        }
        for k in 0..dim {
            let od = wf.omega_d_clean[j * dim + k];
            if od == 0.0 {
                continue;
            }
            let mut ek = vec![0.0; dim];
            ek[k] = 1.0;
            let sb_k = bilinear_s_log(&wf.bwd.r_n, &wf.bwd.r_d, v, &ek, dim)?;
            if sb_k.sign == 0.0 {
                continue;
            }
            let coeff = SignedLog::from_scaled(od, 0.0);
            let piece = sf_j.mul(coeff).mul(sb_k);
            term4 = term4.add(piece);
        }
    }
    Ok(lead.add(term4.neg()))
}

/// Log-scaled Neumann kink Schur correction `row^T a_perp^{-1} col`.
///
/// A canonical zero (`sign == 0` and `log_abs` equal to negative infinity)
/// contributes nothing. A non-finite signed log is [`SiError::NonFinite`].
fn neumann_kink_schur_correction(
    row_logs: &[SignedLog],
    col_logs: &[SignedLog],
    a_perp: &[f64],
    kp: usize,
) -> Result<SignedLog, SiError> {
    if row_logs.len() != kp || col_logs.len() != kp {
        return Err(prefactor_numerical(
            "Neumann kink Schur complement width mismatch",
        ));
    }
    for s in row_logs.iter().chain(col_logs.iter()) {
        let canonical_zero = s.sign == 0.0 && s.log_abs == f64::NEG_INFINITY;
        let signed_zero = s.sign == 0.0 && s.log_abs.is_finite();
        if canonical_zero || signed_zero {
            continue;
        }
        if !(s.sign.is_finite() && s.log_abs.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("Neumann kink Schur complement"),
            });
        }
    }
    let mut max_row_log = f64::NEG_INFINITY;
    let mut max_col_log = f64::NEG_INFINITY;
    for s in row_logs {
        if s.sign != 0.0 && s.log_abs > max_row_log {
            max_row_log = s.log_abs;
        }
    }
    for s in col_logs {
        if s.sign != 0.0 && s.log_abs > max_col_log {
            max_col_log = s.log_abs;
        }
    }
    if !(max_row_log.is_finite() && max_col_log.is_finite()) {
        return Ok(SignedLog::zero());
    }
    let scaled_row: Vec<f64> = row_logs
        .iter()
        .map(|s| {
            if s.sign == 0.0 {
                0.0
            } else {
                s.sign * rgsafemath_core::exp_certified(s.log_abs - max_row_log)
            }
        })
        .collect();
    let scaled_col: Vec<f64> = col_logs
        .iter()
        .map(|s| {
            if s.sign == 0.0 {
                0.0
            } else {
                s.sign * rgsafemath_core::exp_certified(s.log_abs - max_col_log)
            }
        })
        .collect();
    let solved = linalg::solve(a_perp, kp, &scaled_col)?;
    let mut quad = 0.0;
    for j in 0..kp {
        quad += scaled_row[j] * solved[j];
    }
    Ok(SignedLog::from_scaled(quad, max_row_log + max_col_log))
}

/// Evaluate the half-period parity-separated Gel'fand--Yaglom prefactor on a
/// clustered Gauss--Jacobi / Gauss--Legendre Magnus mesh with exact symplectic
/// Wronskian factorization for the exponentially small negative mode.
pub fn gy_clustered_sector_prefactor<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    panels: usize,
    mesh_kind: GaussJacobiMeshKind,
) -> Result<GyTailPrefactorResult, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let d = problem.masses.len();
    let dim = problem.dim;
    if problem.basis.len() != d * dim || dim + problem.free != d {
        return Err(prefactor_invalid(
            "the propagated basis does not fit the coordinates",
        ));
    }
    if !(problem.beta.is_finite() && problem.beta > 0.0) {
        return Err(prefactor_invalid("beta must be finite and positive"));
    }
    let half = 0.5 * problem.beta;
    let (left_edges, right_edges_asc) =
        build_clustered_half_period_edges(half, problem.tau_star, panels, mesh_kind)?;
    let right_edges_desc: Vec<f64> = right_edges_asc.into_iter().rev().collect();

    let fwd = propagate_leg(problem, pes, &left_edges, true)?;
    let bwd = propagate_leg(problem, pes, &right_edges_desc, false)?;
    let hvps = fwd
        .hvps
        .checked_add(bwd.hvps)
        .ok_or_else(|| prefactor_numerical("HVP count overflowed"))?;

    // 1. Dirichlet sector (`Omega_D = Q_{D,f}^T J Q_{D,b}`).
    let omega_d = symplectic_wronskian(&fwd.q_d, &bwd.q_d, dim);
    let r_d = problem.dirichlet.count;
    let kept_d = dim
        .checked_sub(r_d)
        .ok_or_else(|| prefactor_invalid("more Dirichlet zero modes than propagated dimensions"))?;
    let qf_d = frame_coordinates_f64(
        &fwd.q_d,
        &problem.dirichlet.psi,
        &problem.dirichlet.psi_dot,
        dim,
        r_d,
    )?;
    let qb_d = frame_coordinates_f64(
        &bwd.q_d,
        &problem.dirichlet.psi,
        &problem.dirichlet.psi_dot,
        dim,
        r_d,
    )?;
    let uc_d = complement_f64(&qf_d, dim)?;
    let vc_d = complement_f64(&qb_d, dim)?;
    let a_d = mat_mul(
        &mat_transpose(&uc_d, dim, kept_d),
        &mat_mul(&omega_d, &vc_d, dim, dim, kept_d),
        kept_d,
        dim,
        kept_d,
    );
    let dirichlet_determinant_sign = dense_det_sign(&a_d, kept_d)?;
    let ln_sigma_d = log_abs_det_dense(&a_d, kept_d)?;
    let ln_d = f64::from(fwd.ln_d + bwd.ln_d)
        + ln_sigma_d
        + problem.dirichlet.log_ratio(dim)?
        + problem.free as f64 * rgsafemath_core::ln_certified(half);

    // 2. Neumann sector with exact Wronskian factorization.
    let r_n = problem.neumann.count;
    let kept_n = dim
        .checked_sub(r_n)
        .ok_or_else(|| prefactor_invalid("more Neumann zero modes than propagated dimensions"))?;
    let c_f = frame_inner(&fwd.q_d, &fwd.q_n, dim);
    let c_b = frame_inner(&bwd.q_d, &bwd.q_n, dim);
    let m_fb = frame_inner(&fwd.q_d, &bwd.q_d, dim);

    let (
        ln_sigma_n,
        log_kink_wronskian,
        kink_wronskian_sign,
        neumann_determinant_sign,
        used_wronskian_factorization,
    ) = if r_n == 0 && r_d == 1 {
        // Exact symplectic Wronskian factorization (zero cancellation for |lambda_-| -> 0).
        // Remove the discrete Dirichlet kink shift on the (q_f, q_b) direction cleanly:
        //   Omega_D_clean = (I - q_f q_f^T) Omega_D (I - q_b q_b^T).
        let qf = &qf_d[0];
        let qb = &qb_d[0];
        let mut p_left = vec![0.0; dim * dim];
        let mut p_right = vec![0.0; dim * dim];
        for i in 0..dim {
            p_left[i * dim + i] = 1.0;
            p_right[i * dim + i] = 1.0;
            for j in 0..dim {
                p_left[i * dim + j] -= qf[i] * qf[j];
                p_right[i * dim + j] -= qb[i] * qb[j];
            }
        }
        let omega_d_clean = mat_mul(
            &p_left,
            &mat_mul(&omega_d, &p_right, dim, dim, dim),
            dim,
            dim,
            dim,
        );
        let a0 = mat_mul(
            &mat_transpose(&c_f, dim, dim),
            &mat_mul(&omega_d_clean, &c_b, dim, dim, dim),
            dim,
            dim,
            dim,
        );

        // Solve C_f l0 = qf and C_b r0 = qb for the exact left/right nullvectors of A0.
        let mut l0 = linalg::solve(&c_f, dim, qf)?;
        let mut r0 = linalg::solve(&c_b, dim, qb)?;
        let l0_norm = l0.iter().map(|v| v * v).sum::<f64>().sqrt();
        let r0_norm = r0.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(l0_norm > 0.0 && l0_norm.is_finite() && r0_norm > 0.0 && r0_norm.is_finite()) {
            return Err(prefactor_numerical("Neumann kink direction collapsed"));
        }
        for val in &mut l0 {
            *val /= l0_norm;
        }
        for val in &mut r0 {
            *val /= r0_norm;
        }

        let wf = WronskianFactors {
            c_f: &c_f,
            c_b: &c_b,
            m_fb: &m_fb,
            omega_d_clean: &omega_d_clean,
            fwd: &fwd,
            bwd: &bwd,
            dim,
        };
        let kink_00 = delta_omega_bilinear_log(&l0, &r0, &wf)?;

        if dim == 1 {
            if !(kink_00.sign != 0.0 && kink_00.log_abs.is_finite()) {
                return Err(prefactor_numerical("1D Neumann Wronskian vanished"));
            }
            (
                kink_00.log_abs,
                kink_00.log_abs,
                kink_00.sign,
                kink_00.sign,
                true,
            )
        } else {
            let l_perp = complement_f64(&[l0.clone()], dim)?;
            let r_perp = complement_f64(&[r0.clone()], dim)?;
            let kp = dim - 1;
            let mut a_perp = mat_mul(
                &mat_transpose(&l_perp, dim, kp),
                &mat_mul(&a0, &r_perp, dim, dim, kp),
                kp,
                dim,
                kp,
            );
            // Add exact Delta_Omega contribution into the transverse block when non-negligible.
            for i in 0..kp {
                let li: Vec<f64> = (0..dim).map(|a| l_perp[a * kp + i]).collect();
                for j in 0..kp {
                    let rj: Vec<f64> = (0..dim).map(|a| r_perp[a * kp + j]).collect();
                    let entry = delta_omega_bilinear_log(&li, &rj, &wf)?;
                    a_perp[i * kp + j] += entry.to_f64()?;
                }
            }
            let ln_det_perp = log_abs_det_dense(&a_perp, kp)?;
            let det_perp_sign = dense_det_sign(&a_perp, kp)?;

            // Log-scaled Schur complement:
            //   sigma_kink = kink_00 - (l0^T Delta r_perp) * a_perp^{-1} * (l_perp^T Delta r0)
            let mut row_logs = Vec::with_capacity(kp);
            let mut col_logs = Vec::with_capacity(kp);
            for j in 0..kp {
                let rj: Vec<f64> = (0..dim).map(|a| r_perp[a * kp + j]).collect();
                row_logs.push(delta_omega_bilinear_log(&l0, &rj, &wf)?);
                let lj: Vec<f64> = (0..dim).map(|a| l_perp[a * kp + j]).collect();
                col_logs.push(delta_omega_bilinear_log(&lj, &r0, &wf)?);
            }
            let schur_corr = neumann_kink_schur_correction(&row_logs, &col_logs, &a_perp, kp)?;
            let sigma_kink = kink_00.add(schur_corr.neg());
            if !(sigma_kink.sign != 0.0 && sigma_kink.log_abs.is_finite()) {
                return Err(prefactor_numerical(
                    "Neumann kink Schur complement vanished",
                ));
            }
            (
                ln_det_perp + sigma_kink.log_abs,
                sigma_kink.log_abs,
                sigma_kink.sign,
                sigma_kink.sign * det_perp_sign,
                true,
            )
        }
    } else {
        // General sector with Neumann zero modes (e.g. 3D molecule rotations `r_N = 3`).
        let omega_n = symplectic_wronskian(&fwd.q_n, &bwd.q_n, dim);
        let qf_n = frame_coordinates_f64(
            &fwd.q_n,
            &problem.neumann.psi,
            &problem.neumann.psi_dot,
            dim,
            r_n,
        )?;
        let qb_n = frame_coordinates_f64(
            &bwd.q_n,
            &problem.neumann.psi,
            &problem.neumann.psi_dot,
            dim,
            r_n,
        )?;
        let uc_n = complement_f64(&qf_n, dim)?;
        let vc_n = complement_f64(&qb_n, dim)?;
        let mut a_n = mat_mul(
            &mat_transpose(&uc_n, dim, kept_n),
            &mat_mul(&omega_n, &vc_n, dim, dim, kept_n),
            kept_n,
            dim,
            kept_n,
        );
        // Subtract the Dirichlet kink shift projected into the Neumann complement,
        // matching `sector_det::sector_log_det`.
        if r_d > 0 {
            let mut shift = vec![0.0; r_d * r_d];
            for i in 0..r_d {
                for j in 0..r_d {
                    let mut s = 0.0;
                    for k in 0..dim {
                        for l in 0..dim {
                            s += qf_d[i][k] * omega_d[k * dim + l] * qb_d[j][l];
                        }
                    }
                    shift[i * r_d + j] = s;
                }
            }
            let kf_raw = frame_coordinates_f64(
                &fwd.q_n,
                &problem.dirichlet.psi,
                &problem.dirichlet.psi_dot,
                dim,
                r_d,
            )?;
            let kb_raw = frame_coordinates_f64(
                &bwd.q_n,
                &problem.dirichlet.psi,
                &problem.dirichlet.psi_dot,
                dim,
                r_d,
            )?;
            let project_into =
                |cols: &[Vec<f64>], basis: &[f64]| -> Result<Vec<Vec<f64>>, SiError> {
                    let mut out: Vec<Vec<f64>> = cols
                        .iter()
                        .map(|c| {
                            (0..kept_n)
                                .map(|i| {
                                    let mut s = 0.0;
                                    for k in 0..dim {
                                        s += basis[k * kept_n + i] * c[k];
                                    }
                                    s
                                })
                                .collect()
                        })
                        .collect();
                    for j in 0..out.len() {
                        for _pass in 0..2 {
                            for i in 0..j {
                                let mut dot = 0.0;
                                for a in 0..kept_n {
                                    dot += out[i][a] * out[j][a];
                                }
                                for a in 0..kept_n {
                                    let v = out[i][a];
                                    out[j][a] -= dot * v;
                                }
                            }
                        }
                        let norm = out[j].iter().map(|v| v * v).sum::<f64>().sqrt();
                        if !(norm > 0.0 && norm.is_finite()) {
                            return Err(prefactor_numerical(
                                "projected kink shift direction vanished",
                            ));
                        }
                        let inv = norm.recip();
                        for val in &mut out[j] {
                            *val *= inv;
                        }
                    }
                    Ok(out)
                };
            let kf = project_into(&kf_raw, &uc_n)?;
            let kb = project_into(&kb_raw, &vc_n)?;
            for i in 0..kept_n {
                for j in 0..kept_n {
                    let mut s = 0.0;
                    for m in 0..r_d {
                        for n in 0..r_d {
                            s += kf[m][i] * shift[m * r_d + n] * kb[n][j];
                        }
                    }
                    a_n[i * kept_n + j] -= s;
                }
            }
        }
        let determinant_sign = dense_det_sign(&a_n, kept_n)?;
        let sv = linalg::svd_values(&a_n, kept_n, kept_n)?;
        let mut ln_det = 0.0;
        let mut smallest = f64::INFINITY;
        for &s in &sv {
            if !(s > 0.0 && s.is_finite()) {
                return Err(prefactor_numerical(
                    "Neumann Wronskian lost a nonzero direction",
                ));
            }
            ln_det += rgsafemath_core::ln_certified(s);
            if s < smallest {
                smallest = s;
            }
        }
        (
            ln_det,
            rgsafemath_core::ln_certified(smallest),
            determinant_sign,
            determinant_sign,
            false,
        )
    };

    let ln_n = f64::from(fwd.ln_n + bwd.ln_n)
        + ln_sigma_n
        + problem.neumann.log_ratio(dim)?
        + problem.free as f64 * rgsafemath_core::ln_certified(half);
    let raw = -0.5 * (d as f64 * rgsafemath_core::ln_certified(4.0_f64) + ln_d + ln_n)
        + problem.removed as f64 * rgsafemath_core::ln_certified(problem.beta);
    if !(raw.is_finite() && ln_d.is_finite() && ln_n.is_finite()) {
        return Err(prefactor_numerical(
            "clustered Gel'fand--Yaglom prefactor was not finite",
        ));
    }
    let backward_orientation = if (kept_d + kept_n) % 2 == 0 {
        1.0
    } else {
        -1.0
    };
    Ok(GyTailPrefactorResult {
        raw,
        log_det_dirichlet: ln_d,
        log_det_neumann: ln_n,
        log_kink_wronskian,
        kink_wronskian_sign,
        // Remove the orientation of both backward frames. The sign of the
        // Dirichlet/Neumann product is negative exactly for the odd rate
        // sector, so the GY gate reports the parity as zero or one modes.
        negative_mode_parity: usize::from(
            dirichlet_determinant_sign * neumann_determinant_sign * backward_orientation < 0.0,
        ),
        panels,
        hvps,
        used_wronskian_factorization,
    })
}

/// Run a system-derived mesh ladder of clustered Gel'fand--Yaglom prefactors and
/// certify it with Richardson extrapolation via [`certify_prefactor_sequence`].
pub fn certify_gy_clustered_prefactor<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    panel_schedule: &[usize],
    mesh_kind: GaussJacobiMeshKind,
    morse_bounds: MorseCountBounds,
    policy: &PrefactorCertPolicy,
) -> Result<PrefactorCertificate, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let half = 0.5 * problem.beta;
    let mut rungs = Vec::with_capacity(panel_schedule.len());
    for &panels in panel_schedule {
        let got = gy_clustered_sector_prefactor(problem, pes, panels, mesh_kind)?;
        let negative_modes =
            unique_morse_count_from_parity(morse_bounds, got.negative_mode_parity)?.ok_or_else(
                || {
                    SiError::prefactor(PrefactorRefusal::InconclusiveMorseParity {
                        certified_negative: morse_bounds.certified_negative,
                        unresolved: morse_bounds.unresolved,
                        parity: got.negative_mode_parity,
                    })
                },
            )?;
        // Gel'fand--Yaglom computes the exact infinite-Matsubara determinant directly,
        // so there is zero Matsubara truncation tail (`tail_shift = 0`).
        rungs.push(PrefactorMeshRung {
            nodes: panels,
            spacing: half / panels as f64,
            value: got.raw,
            core_value: got.raw,
            tail_shift: 0.0,
            tail_remainder_estimate: 0.0,
            negative_modes: Some(negative_modes),
            hvps: got.hvps,
            tail_refused: false,
        });
    }
    certify_prefactor_sequence(&rungs, policy)
}

/// Precomputed subspace and zero-mode context for evaluating half-period
/// Gel'fand--Yaglom determinants on any cosine-series periodic orbit.
#[derive(Debug, Clone)]
pub struct CosineSectorContext {
    pub beta: f64,
    pub masses: Vec<f64>,
    pub basis: Vec<f64>,
    pub dim: usize,
    pub free: usize,
    pub tau_star: f64,
    pub dirichlet: crate::sector_det::SectorModes,
    pub neumann: crate::sector_det::SectorModes,
    pub removed: usize,
}

fn eval_cosine_order(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    beta: f64,
    tau: f64,
    order: u32,
) -> Vec<f64> {
    let omega = 2.0 * PI / beta;
    let theta = omega * tau;
    let mut out = vec![0.0; d];
    for k in 0..k_count {
        let kf = k as f64;
        let w = kf * omega;
        let factor = match order {
            0 => rgsafemath_core::cos_certified(kf * theta),
            1 => -w * rgsafemath_core::sin_certified(kf * theta),
            _ => -w * w * rgsafemath_core::cos_certified(kf * theta),
        };
        for a in 0..d {
            out[a] += coeff[k * d + a] * factor;
        }
    }
    out
}

/// Kinetic-energy-weighted kink centre `tau* in (0, beta/2)` of a cosine orbit,
/// integrated via canonical `gauss_jacobi_quad::half_period_grid`.
pub fn cosine_orbit_kink_center(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
) -> Result<f64, SiError> {
    let d = masses.len();
    if k_count < 2 || d == 0 || coeff.len() < k_count * d || !(beta.is_finite() && beta > 0.0) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "invalid orbit parameters for kink-center estimate",
        }));
    }
    let panels = k_count.checked_mul(4).ok_or_else(|| {
        SiError::prefactor(PrefactorRefusal::NumericalFailure {
            stage: "kink-center grid overflowed",
        })
    })?;
    let (_, tau_nodes, weights) = gauss_jacobi_quad::half_period_grid(panels, beta)?;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&tau, &w) in tau_nodes.iter().zip(&weights) {
        let vel = eval_cosine_order(coeff, k_count, d, beta, tau, 1);
        let mut speed2 = 0.0;
        for a in 0..d {
            speed2 += masses[a] * vel[a] * vel[a];
        }
        num += w * tau * speed2;
        den += w * speed2;
    }
    let half = 0.5 * beta;
    if !(den > 0.0 && num.is_finite() && den.is_finite()) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "orbit kinetic norm vanished",
        }));
    }
    let tau_star = num / den;
    if !(tau_star > 0.0 && tau_star < half) {
        return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
            detail: "orbit kink centre fell outside (0, beta/2)",
        }));
    }
    Ok(tau_star)
}

impl CosineSectorContext {
    /// Build the half-period Gel'fand--Yaglom subspace and zero-mode context
    /// from any periodic cosine orbit `(coeff, k_count, beta, masses)`.
    pub fn from_cosine_orbit(
        coeff: &[f64],
        k_count: usize,
        beta: f64,
        masses: &[f64],
        molecule: bool,
    ) -> Result<Self, SiError> {
        let d = masses.len();
        if k_count < 2 || d == 0 || coeff.len() < k_count * d || !(beta.is_finite() && beta > 0.0) {
            return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                detail: "invalid cosine orbit for sector context",
            }));
        }
        if molecule && (d % 3 != 0 || d < 6) {
            return Err(SiError::prefactor(PrefactorRefusal::InvalidInput {
                detail: "molecular sector context needs at least 2 atoms (d >= 6, multiple of 3)",
            }));
        }
        let tau_star = cosine_orbit_kink_center(coeff, k_count, beta, masses)?;
        let (basis, dim, free) = if molecule {
            let nat = d / 3;
            let m_atom: Vec<f64> = (0..nat).map(|a| masses[3 * a]).collect();
            let total: f64 = m_atom.iter().sum();
            let mut proj = vec![0.0; d * d];
            for i in 0..d {
                proj[i * d + i] = 1.0;
            }
            for axis in 0..3 {
                for a in 0..nat {
                    for b in 0..nat {
                        proj[(3 * a + axis) * d + 3 * b + axis] -=
                            (m_atom[a] * m_atom[b]).sqrt() / total;
                    }
                }
            }
            let (_, vecs) = linalg::eigh(&proj, d)?;
            let dim = d - 3;
            let mut basis = vec![0.0; d * dim];
            for r in 0..d {
                for c in 0..dim {
                    basis[r * dim + c] = vecs[r * d + 3 + c];
                }
            }
            (basis, dim, 3usize)
        } else {
            let mut basis = vec![0.0; d * d];
            for i in 0..d {
                basis[i * d + i] = 1.0;
            }
            (basis, d, 0usize)
        };

        let to_basis = |v: &[f64]| -> Vec<f64> {
            (0..dim)
                .map(|i| {
                    let mut s = 0.0;
                    for a in 0..d {
                        s += basis[a * dim + i] * masses[a].sqrt() * v[a];
                    }
                    s
                })
                .collect()
        };

        let x_star = eval_cosine_order(coeff, k_count, d, beta, tau_star, 0);
        let vel_star = eval_cosine_order(coeff, k_count, d, beta, tau_star, 1);
        let acc_star = eval_cosine_order(coeff, k_count, d, beta, tau_star, 2);
        let psi_t = to_basis(&vel_star);
        let psi_t_dot = to_basis(&acc_star);
        let (_, b_int) = spectral::kinetic_integrals(coeff, k_count, d, beta, masses);
        let dirichlet = crate::sector_det::SectorModes {
            psi: psi_t,
            psi_dot: psi_t_dot,
            norm: vec![0.5 * b_int],
            count: 1,
        };

        let neumann = if molecule {
            let nat = d / 3;
            let m_atom: Vec<f64> = (0..nat).map(|a| masses[3 * a]).collect();
            let total: f64 = m_atom.iter().sum();
            let rotation = |x: &[f64], axis: usize| -> Vec<f64> {
                let mut com = [0.0; 3];
                for a in 0..nat {
                    for c in 0..3 {
                        com[c] += m_atom[a] * x[3 * a + c] / total;
                    }
                }
                let e = [
                    if axis == 0 { 1.0 } else { 0.0 },
                    if axis == 1 { 1.0 } else { 0.0 },
                    if axis == 2 { 1.0 } else { 0.0 },
                ];
                let mut out = vec![0.0; d];
                for a in 0..nat {
                    let r = [
                        x[3 * a] - com[0],
                        x[3 * a + 1] - com[1],
                        x[3 * a + 2] - com[2],
                    ];
                    let cross = [
                        e[1] * r[2] - e[2] * r[1],
                        e[2] * r[0] - e[0] * r[2],
                        e[0] * r[1] - e[1] * r[0],
                    ];
                    for c in 0..3 {
                        out[3 * a + c] = cross[c];
                    }
                }
                out
            };
            let mut psi = vec![0.0; dim * 3];
            let mut psi_dot = vec![0.0; dim * 3];
            for axis in 0..3 {
                let p = to_basis(&rotation(&x_star, axis));
                let pd = to_basis(&rotation(&vel_star, axis));
                for i in 0..dim {
                    psi[i * 3 + axis] = p[i];
                    psi_dot[i * 3 + axis] = pd[i];
                }
            }
            let panels = k_count.checked_mul(4).ok_or_else(|| {
                SiError::prefactor(PrefactorRefusal::NumericalFailure {
                    stage: "rotational norm grid overflowed",
                })
            })?;
            let (_, tau_nodes, weights) = gauss_jacobi_quad::half_period_grid(panels, beta)?;
            let mut norm = vec![0.0; 9];
            for (&tau, &w) in tau_nodes.iter().zip(&weights) {
                let x = eval_cosine_order(coeff, k_count, d, beta, tau, 0);
                let cols: Vec<Vec<f64>> =
                    (0..3).map(|axis| to_basis(&rotation(&x, axis))).collect();
                for i in 0..3 {
                    for j in 0..3 {
                        let mut dot = 0.0;
                        for a in 0..dim {
                            dot += cols[i][a] * cols[j][a];
                        }
                        norm[i * 3 + j] += 0.5 * w * dot;
                    }
                }
            }
            crate::sector_det::SectorModes {
                psi,
                psi_dot,
                norm,
                count: 3,
            }
        } else {
            crate::sector_det::SectorModes::none()
        };

        let removed = 1 + if molecule { 6 } else { 0 };
        Ok(Self {
            beta,
            masses: masses.to_vec(),
            basis,
            dim,
            free,
            tau_star,
            dirichlet,
            neumann,
            removed,
        })
    }

    /// Borrow as a [`SectorProblem`] backed by the given cosine-series coefficients.
    pub fn as_problem<'a>(
        &'a self,
        coeff: &'a [f64],
        k_count: usize,
        omega_max: f64,
    ) -> SectorProblem<'a, impl Fn(f64) -> Result<Vec<f64>, SiError> + 'a> {
        let d = self.masses.len();
        let beta = self.beta;
        SectorProblem {
            beta,
            masses: &self.masses,
            basis: &self.basis,
            dim: self.dim,
            free: self.free,
            orbit_at: move |tau: f64| Ok(spectral::cosine_path(coeff, k_count, d, beta, &[tau])),
            tau_star: self.tau_star,
            omega_max,
            dirichlet: self.dirichlet.clone(),
            neumann: self.neumann.clone(),
            removed: self.removed,
            precise: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, PesDeriv};
    use crate::sector_det::SectorModes;

    /// Smooth coupled 2D non-constant curvature test potential to verify the
    /// exact 4-term symplectic Wronskian identity to machine precision.
    struct CoupledOscillatorPes;

    impl Pes for CoupledOscillatorPes {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            let _ = xs;
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let t = x[0];
            let w00 = 0.25 + 0.12 * t.cos();
            let w01 = 0.07 * (2.0 * t).sin();
            let w11 = 0.64 - 0.15 * t.cos();
            let out = vec![w00 * v[0] + w01 * v[1], w01 * v[0] + w11 * v[1]];
            Ok(DirectionalProduct {
                value: out,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 8,
                scale: 1.0,
            })
        }
    }

    #[test]
    fn symplectic_wronskian_four_term_identity_holds_to_machine_precision() {
        let beta = 12.0;
        let half = 0.5 * beta;
        let tau_star = 2.7;
        let masses = [1.0, 1.0];
        let basis = [1.0, 0.0, 0.0, 1.0];
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: |tau: f64| Ok(vec![tau, 0.0]),
            tau_star,
            omega_max: 1.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let mut pes = CoupledOscillatorPes;
        let (left, right_asc) = build_clustered_half_period_edges(
            half,
            tau_star,
            16,
            GaussJacobiMeshKind::TurningPointJacobi,
        )
        .expect("edges");
        let right_desc: Vec<f64> = right_asc.into_iter().rev().collect();
        let fwd = propagate_leg(&problem, &mut pes, &left, true).expect("fwd");
        let bwd = propagate_leg(&problem, &mut pes, &right_desc, false).expect("bwd");

        let direct = symplectic_wronskian(&fwd.q_n, &bwd.q_n, 2);
        let omega_d = symplectic_wronskian(&fwd.q_d, &bwd.q_d, 2);
        let c_f = frame_inner(&fwd.q_d, &fwd.q_n, 2);
        let c_b = frame_inner(&bwd.q_d, &bwd.q_n, 2);
        let m_fb = frame_inner(&fwd.q_d, &bwd.q_d, 2);
        let a0 = mat_mul(
            &mat_transpose(&c_f, 2, 2),
            &mat_mul(&omega_d, &c_b, 2, 2, 2),
            2,
            2,
            2,
        );
        let wf = WronskianFactors {
            c_f: &c_f,
            c_b: &c_b,
            m_fb: &m_fb,
            omega_d_clean: &omega_d,
            fwd: &fwd,
            bwd: &bwd,
            dim: 2,
        };
        for i in 0..2 {
            let mut u = [0.0; 2];
            u[i] = 1.0;
            for j in 0..2 {
                let mut v = [0.0; 2];
                v[j] = 1.0;
                let delta = delta_omega_bilinear_log(&u, &v, &wf).expect("delta");
                let reconstructed = a0[i * 2 + j] + delta.to_f64().expect("finite delta");
                let diff = (direct[i * 2 + j] - reconstructed).abs();
                assert!(
                    diff < 1.0e-13,
                    "entry ({i},{j}): direct={} reconstructed={} diff={diff:.3e}",
                    direct[i * 2 + j],
                    reconstructed
                );
            }
        }
    }

    #[test]
    fn positive_oscillator_gy_reports_zero_negative_modes() {
        let beta = 12.0;
        let masses = [1.0, 1.0];
        let basis = [1.0, 0.0, 0.0, 1.0];
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: |tau: f64| Ok(vec![tau, 0.0]),
            tau_star: 2.7,
            omega_max: 1.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let mut pes = CoupledOscillatorPes;
        let got = gy_clustered_sector_prefactor(
            &problem,
            &mut pes,
            16,
            GaussJacobiMeshKind::TurningPointJacobi,
        )
        .expect("positive oscillator GY");
        assert_eq!(got.negative_mode_parity, 0);
    }

    #[test]
    fn derived_tail_fraction_scales_with_tolerance_and_order() {
        let f_100 = derived_tail_fraction_limit(100.0, 1.0e-4, 2).expect("limit");
        // (1e-4 / 100)^(2/3) = (1e-6)^(2/3) = 1e-4.
        assert!((f_100 - 1.0e-4).abs() < 1.0e-15);
        let f_1000 = derived_tail_fraction_limit(1000.0, 1.0e-4, 2).expect("limit");
        assert!(f_1000 < f_100);
        // A tail of 1.8 on a result of 1000 (factor of 6 in rate) exceeds f_1000 (~2.15e-5).
        assert!(1.8 / 1000.0 > f_1000);
    }

    #[test]
    fn certificate_refuses_excessive_tail_and_non_monotone_sequences() {
        let policy = PrefactorCertPolicy::hill(1.0e-4, Some(1));
        // 1. Excessive tail fraction (moves rate by factor of 6: tail_shift = 1.8 on value = -1000).
        let excessive_tail = vec![
            PrefactorMeshRung {
                nodes: 64,
                spacing: 1.0,
                value: -1001.0,
                core_value: -1003.0,
                tail_shift: 2.0,
                tail_remainder_estimate: 1.0e-6,
                negative_modes: Some(1),
                hvps: 10,
                tail_refused: false,
            },
            PrefactorMeshRung {
                nodes: 128,
                spacing: 0.5,
                value: -1000.25,
                core_value: -1002.1,
                tail_shift: 1.85,
                tail_remainder_estimate: 1.0e-6,
                negative_modes: Some(1),
                hvps: 20,
                tail_refused: false,
            },
            PrefactorMeshRung {
                nodes: 256,
                spacing: 0.25,
                value: -1000.0625,
                core_value: -1001.8625,
                tail_shift: 1.8,
                tail_remainder_estimate: 1.0e-6,
                negative_modes: Some(1),
                hvps: 40,
                tail_refused: false,
            },
        ];
        assert!(matches!(
            certify_prefactor_sequence(&excessive_tail, &policy),
            Err(SiError::Prefactor(
                PrefactorRefusal::ExcessiveTailFraction { .. }
            ))
        ));

        // 2. Non-monotone (oscillating) sequence.
        let oscillating = vec![
            PrefactorMeshRung {
                nodes: 64,
                spacing: 1.0,
                value: -10.0,
                core_value: -10.0,
                tail_shift: 1.0e-6,
                tail_remainder_estimate: 1.0e-8,
                negative_modes: Some(1),
                hvps: 10,
                tail_refused: false,
            },
            PrefactorMeshRung {
                nodes: 128,
                spacing: 0.5,
                value: -10.002,
                core_value: -10.002,
                tail_shift: 1.0e-6,
                tail_remainder_estimate: 1.0e-8,
                negative_modes: Some(1),
                hvps: 20,
                tail_refused: false,
            },
            PrefactorMeshRung {
                nodes: 256,
                spacing: 0.25,
                value: -10.001,
                core_value: -10.001,
                tail_shift: 1.0e-6,
                tail_remainder_estimate: 1.0e-8,
                negative_modes: Some(1),
                hvps: 40,
                tail_refused: false,
            },
        ];
        assert!(matches!(
            certify_prefactor_sequence(&oscillating, &policy),
            Err(SiError::Prefactor(
                PrefactorRefusal::NonMonotoneSequence { .. }
            ))
        ));

        // 3. Clean O(h^4) monotone sequence certifies with accurate Richardson limit.
        let exact = -42.123_456_789;
        let gy_policy = PrefactorCertPolicy::gelfand_yaglom_fourth_order(1.0e-7);
        let clean: Vec<PrefactorMeshRung> = [8usize, 16, 32, 64]
            .into_iter()
            .map(|n| {
                let h = 1.0 / n as f64;
                let val = exact + 0.5 * h.powi(4) - 0.1 * h.powi(6);
                PrefactorMeshRung {
                    nodes: n,
                    spacing: h,
                    value: val,
                    core_value: val,
                    tail_shift: 0.0,
                    tail_remainder_estimate: 0.0,
                    negative_modes: Some(1),
                    hvps: n as u64,
                    tail_refused: false,
                }
            })
            .collect();
        let cert = certify_prefactor_sequence(&clean, &gy_policy).expect("certified");
        assert!((cert.extrapolated_value - exact).abs() <= cert.error_bar);
        assert!(cert.error_bar <= 1.0e-7);
        assert_eq!(cert.error_kind, ExtrapolationErrorKind::ConvergenceEstimate);

        // 4. A contracting but persistently superconvergent ladder is
        // pre-asymptotic, not evidence for a tiny Richardson bar.
        let preasymptotic: Vec<PrefactorMeshRung> = [
            (8usize, 1.0e-2_f64),
            (16usize, 3.90625e-5_f64),
            (32usize, 3.0517578125e-7_f64),
            (64usize, 4.76837158203125e-9_f64),
        ]
        .into_iter()
        .map(|(nodes, error)| PrefactorMeshRung {
            nodes,
            spacing: 1.0 / nodes as f64,
            value: exact + error,
            core_value: exact + error,
            tail_shift: 0.0,
            tail_remainder_estimate: 0.0,
            negative_modes: Some(1),
            hvps: nodes as u64,
            tail_refused: false,
        })
        .collect();
        assert!(matches!(
            certify_prefactor_sequence(&preasymptotic, &gy_policy),
            Err(SiError::Prefactor(
                PrefactorRefusal::PreasymptoticOrder { .. }
            ))
        ));
    }

    fn synthetic_order_ladder(deltas: [f64; 3], finest_error: f64) -> Vec<PrefactorMeshRung> {
        let limit = -42.0;
        let finest = limit + finest_error;
        let third = finest - deltas[2];
        let second = third - deltas[1];
        let first = second - deltas[0];
        [(8usize, first), (16, second), (32, third), (64, finest)]
            .into_iter()
            .map(|(nodes, value)| PrefactorMeshRung {
                nodes,
                spacing: 1.0 / nodes as f64,
                value,
                core_value: value,
                tail_shift: 0.0,
                tail_remainder_estimate: 0.0,
                negative_modes: Some(1),
                hvps: nodes as u64,
                tail_refused: false,
            })
            .collect()
    }

    #[test]
    fn consecutive_order_gate_rejects_straddling_preasymptotic_ladders() {
        let policy = PrefactorCertPolicy::gelfand_yaglom_fourth_order(1.0e-4);
        let x = 1.0e-5;
        for deltas in [
            [-2.0 * x, -x, -x / 128.0],
            [-128.0 * x, -x, -x / 2.0],
            [-(2.0_f64.powf(2.5)) * x, -x, -x / 64.0],
        ] {
            assert!(matches!(
                certify_prefactor_sequence(&synthetic_order_ladder(deltas, x), &policy),
                Err(SiError::Prefactor(
                    PrefactorRefusal::PreasymptoticOrder { .. }
                ))
            ));
        }

        let control = synthetic_order_ladder([-16.0 * x, -x, -x / 16.0], x / 240.0);
        let certificate =
            certify_prefactor_sequence(&control, &policy).expect("fourth-order control");
        assert!((certificate.extrapolated_value + 42.0).abs() <= certificate.error_bar);
        assert_eq!(
            certificate.error_bar,
            certificate.richardson_shift
                + certificate.extrapolant_gap
                + certificate
                    .rungs
                    .last()
                    .expect("control finest rung")
                    .tail_remainder_estimate
                + certificate.roundoff_floor
        );

        let unequal_terms =
            synthetic_order_ladder([-2.0_f64.powf(8.3) * x, -2.0_f64.powf(4.2) * x, -x], 0.0);
        let unequal_certificate =
            certify_prefactor_sequence(&unequal_terms, &policy).expect("near-fourth-order ladder");
        assert!(unequal_certificate.richardson_shift > 0.0);
        assert!(unequal_certificate.extrapolant_gap > 0.0);
        assert_eq!(
            unequal_certificate.error_bar,
            unequal_certificate.richardson_shift
                + unequal_certificate.extrapolant_gap
                + unequal_certificate.roundoff_floor
        );

        let previous_order_only =
            synthetic_order_ladder([-2.0_f64.powf(4.8) * 16.0 * x, -16.0 * x, -x], x / 15.0);
        assert!(matches!(
            certify_prefactor_sequence(&previous_order_only, &policy),
            Err(SiError::Prefactor(
                PrefactorRefusal::PreasymptoticOrder { .. }
            ))
        ));
    }

    #[test]
    fn certificate_kills_negative_mode_and_policy_floor_mutants() {
        let mut policy = PrefactorCertPolicy::gelfand_yaglom_fourth_order(1.0e-4);
        policy.min_rungs = 2;
        let clean = synthetic_order_ladder([-16.0e-5, -1.0e-5, -1.0e-5 / 16.0], 1.0e-5 / 240.0);
        assert!(matches!(
            certify_prefactor_sequence(&clean, &policy),
            Err(SiError::Prefactor(PrefactorRefusal::InvalidInput { .. }))
        ));

        policy.min_rungs = 4;
        let mut lost = clean;
        lost[2].negative_modes = Some(0);
        assert!(matches!(
            certify_prefactor_sequence(&lost, &policy),
            Err(SiError::Prefactor(
                PrefactorRefusal::LostNegativeMode { .. }
            ))
        ));
    }

    #[test]
    fn signed_log_nonfinite_and_zero_bandwidth_refuse() {
        for log_abs in [f64::NAN, f64::INFINITY] {
            assert!(matches!(
                (SignedLog { sign: 1.0, log_abs }).to_f64(),
                Err(SiError::Prefactor(
                    PrefactorRefusal::NumericalFailure { .. }
                ))
            ));
        }

        assert!(matches!(
            orbit_kinetic_bandwidth(&[1.0, 0.0, 0.0, 0.0], 4, 1.0, &[1.0], 1.0e-8),
            Err(SiError::Prefactor(PrefactorRefusal::InvalidInput { .. }))
        ));
    }

    #[test]
    fn non_finite_inverse_r_chain_term_is_refused() {
        let dim = 2;
        let eye = vec![1.0, 0.0, 0.0, 1.0];
        let chain = vec![eye];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let vector = vec![bad, 1.0];
            match apply_inv_r_chain(&chain, &vector, dim) {
                Err(SiError::NonFinite { quantity }) => {
                    assert_eq!(quantity, "inverse R-chain vector");
                }
                other => panic!("non-finite R-chain vector returned {other:?}"),
            }
            match bilinear_s_log(&chain, &chain, &vector, &[1.0, 0.0], dim) {
                Err(SiError::NonFinite { quantity }) => {
                    assert_eq!(quantity, "inverse R-chain vector");
                }
                other => panic!("non-finite bilinear term returned {other:?}"),
            }
        }
        // Squares of these entries overflow, so the norm is infinite.
        let overflow = vec![1.0e300, 1.0e300];
        assert!(matches!(
            apply_inv_r_chain(&chain, &overflow, dim),
            Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("inverse R-chain vector")
            })
        ));
        assert!(matches!(
            bilinear_s_log(&chain, &chain, &overflow, &[1.0, 0.0], dim),
            Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("inverse R-chain vector")
            })
        ));

        let (unit, scale) = apply_inv_r_chain(&chain, &[3.0, 4.0], dim).expect("finite vector");
        assert!((scale - 5.0_f64.ln()).abs() < 1.0e-12);
        assert!((unit[0] - 0.6).abs() < 1.0e-12);
        assert!((unit[1] - 0.8).abs() < 1.0e-12);

        // A finite zero is a zero form. It is not a stand-in for a NaN term.
        let (zero, zero_scale) = apply_inv_r_chain(&chain, &[0.0, 0.0], dim).expect("zero vector");
        assert_eq!(zero, vec![0.0, 0.0]);
        assert!(zero_scale.is_finite());
        let form =
            bilinear_s_log(&chain, &chain, &[0.0, 0.0], &[3.0, 4.0], dim).expect("zero form");
        assert_eq!(form.sign, 0.0);
        assert_eq!(form.log_abs, f64::NEG_INFINITY);
    }

    fn three_rung_ladder(deltas: [f64; 2], finest_error: f64) -> Vec<PrefactorMeshRung> {
        let limit = -42.0;
        let finest = limit + finest_error;
        let middle = finest - deltas[1];
        let coarse = middle - deltas[0];
        [(16usize, coarse), (32, middle), (64, finest)]
            .into_iter()
            .map(|(nodes, value)| PrefactorMeshRung {
                nodes,
                spacing: 1.0 / nodes as f64,
                value,
                core_value: value,
                tail_shift: 0.0,
                tail_remainder_estimate: 0.0,
                negative_modes: Some(1),
                hvps: nodes as u64,
                tail_refused: false,
            })
            .collect()
    }

    #[test]
    fn three_rung_collapsed_difference_is_preasymptotic() {
        let policy = PrefactorCertPolicy::hill(1.0e-4, Some(1));
        assert_eq!(policy.min_rungs, 3);
        assert_eq!(policy.theoretical_order, 2.0);
        let remainder = 2.0e-4;
        let deltas = [-remainder, -remainder / 128.0];
        let ladder = three_rung_ladder(deltas, remainder);
        match certify_prefactor_sequence(&ladder, &policy) {
            Err(SiError::Prefactor(PrefactorRefusal::PreasymptoticOrder {
                previous_order: None,
                current_order: Some(order),
                theoretical_order,
                previous_tolerance: None,
                current_tolerance: Some(current_tolerance),
            })) => {
                assert_eq!(theoretical_order, 2.0);
                assert!(
                    (order - 7.0).abs() < 1.0e-8,
                    "observed order {order} is not 7"
                );
                assert!(current_tolerance.is_finite());
                assert!((order - theoretical_order).abs() > current_tolerance);
            }
            other => panic!("3-rung collapsed ladder returned {other:?}"),
        }
        let ratio = (ladder[1].spacing / ladder[2].spacing).powf(policy.theoretical_order);
        let extrapolated = ladder[2].value + deltas[1] / (ratio - 1.0);
        let true_gap = (extrapolated + 42.0).abs();
        let shift = deltas[1] / (ratio - 1.0);
        let previous_shift = deltas[0] / (ratio - 1.0);
        let extrapolant_gap =
            ((ladder[2].value + shift) - (ladder[1].value + previous_shift)).abs();
        let roundoff =
            16.0 * (ladder[2].nodes as f64) * f64::EPSILON * (1.0 + ladder[2].value.abs());
        let bar = shift.abs() + extrapolant_gap + roundoff;
        assert!(
            bar < policy.tolerance && true_gap > policy.tolerance,
            "bar {bar:.6e} true gap {true_gap:.6e}"
        );

        let step = 1.0e-6;
        let control = three_rung_ladder([-12.0 * step, -3.0 * step], step);
        let certificate =
            certify_prefactor_sequence(&control, &policy).expect("order-2 triple certifies");
        assert!((certificate.extrapolated_value + 42.0).abs() <= certificate.error_bar);
        assert!(certificate.error_bar <= policy.tolerance);
        assert_eq!(certificate.effective_order, 2.0);
    }

    #[test]
    fn non_finite_schur_log_is_refused() {
        let quantity = "Neumann kink Schur complement";
        let finite = SignedLog {
            sign: 1.0,
            log_abs: 0.0,
        };
        let bad = [
            SignedLog {
                sign: 1.0,
                log_abs: f64::NAN,
            },
            SignedLog {
                sign: 1.0,
                log_abs: f64::INFINITY,
            },
            SignedLog {
                sign: 1.0,
                log_abs: f64::NEG_INFINITY,
            },
            SignedLog {
                sign: f64::NAN,
                log_abs: 0.0,
            },
            SignedLog {
                sign: f64::NAN,
                log_abs: f64::NAN,
            },
            SignedLog {
                sign: 0.0,
                log_abs: f64::NAN,
            },
            SignedLog {
                sign: 0.0,
                log_abs: f64::INFINITY,
            },
        ];
        for entry in bad {
            for (rows, cols, site) in [
                (vec![entry, finite], vec![finite, finite], "row"),
                (vec![finite, finite], vec![entry, finite], "column"),
                (vec![entry], vec![entry], "both"),
            ] {
                let width = rows.len();
                let eye: Vec<f64> = (0..width * width)
                    .map(|i| if i % (width + 1) == 0 { 1.0 } else { 0.0 })
                    .collect();
                match neumann_kink_schur_correction(&rows, &cols, &eye, width) {
                    Err(SiError::NonFinite { quantity: got }) => assert_eq!(got, quantity),
                    other => panic!("{site} non-finite Schur log returned {other:?}"),
                }
            }
        }
        let corr = neumann_kink_schur_correction(&[finite], &[finite], &[2.0], 1)
            .expect("finite Schur correction");
        assert_eq!(corr.sign, 1.0);
        assert!((corr.log_abs - 0.5_f64.ln()).abs() < 1.0e-12);
        let zero =
            neumann_kink_schur_correction(&[SignedLog::zero()], &[SignedLog::zero()], &[1.0], 1)
                .expect("canonical zero Schur correction");
        assert_eq!(zero.sign, 0.0);
        assert_eq!(zero.log_abs, f64::NEG_INFINITY);
    }

    /// Constant negative curvature so the Hill ratio keeps one negative mode.
    struct NegativeCurvaturePes;

    impl Pes for NegativeCurvaturePes {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            let _ = xs;
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            // Eigenvalue -1/4. `omega_max` is 1/2, and no Matsubara mode is zero.
            Ok(DirectionalProduct {
                value: v.iter().map(|entry| -0.25 * entry).collect(),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 1.0,
            })
        }
    }

    #[test]
    fn hill_mesh_cutoff_is_the_action_budget() {
        let action = action_tolerance();
        let certify_bar = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
        assert!((action - 5.0e-8).abs() <= 1.0e-18);
        assert_eq!(certify_bar, 1.0e-4);
        let beta = 2.0 * std::f64::consts::PI;
        let masses = [1.0_f64];
        let mode2 = 1.0e-6 / (8.0 * std::f64::consts::PI);
        let coeff = [0.0, 1.0e-3, mode2];
        let k_count = 3usize;
        let weight = |mode: usize, amplitude: f64| {
            let omega = 2.0 * std::f64::consts::PI / beta;
            let fac = (omega * mode as f64).powi(2) * (0.5 * beta);
            2.0 * masses[0].sqrt() * fac * amplitude.abs()
        };
        assert!(weight(1, coeff[1]) > certify_bar);
        let mode2_weight = weight(2, coeff[2]);
        assert!(
            mode2_weight > action && mode2_weight <= certify_bar,
            "mode-2 weight {mode2_weight:.3e}"
        );
        let bw_action = orbit_kinetic_bandwidth(&coeff, k_count, beta, &masses, action)
            .expect("action bandwidth");
        let bw_bar = orbit_kinetic_bandwidth(&coeff, k_count, beta, &masses, certify_bar)
            .expect("bar bandwidth");
        assert_eq!((bw_action, bw_bar), (2, 1));
        let omega_max = 0.5;
        let sched_action =
            derive_hill_mesh_schedule(&coeff, k_count, beta, &masses, omega_max, action, 3)
                .expect("action schedule");
        let sched_bar =
            derive_hill_mesh_schedule(&coeff, k_count, beta, &masses, omega_max, certify_bar, 3)
                .expect("bar schedule");
        assert_eq!(sched_action.rungs, vec![32, 64, 128]);
        assert_eq!(sched_bar.rungs, vec![16, 32, 64]);
        let orbit = HillOrbit {
            coeff: &coeff,
            k_count,
            masses: &masses,
            beta,
            n_remove: 0,
        };
        let policy = PrefactorCertPolicy::hill(certify_bar, None);
        assert_eq!(policy.tolerance, certify_bar);
        let mut pes = NegativeCurvaturePes;
        let result = certify_hill_prefactor(
            &orbit,
            0.4,
            HillTailMode::StandardMean,
            &policy,
            3,
            &mut pes,
        );
        match result {
            Ok(cert) => {
                let got: Vec<usize> = cert.rungs.iter().map(|rung| rung.nodes).collect();
                assert_eq!(got, sched_action.rungs);
                assert_ne!(got, sched_bar.rungs);
            }
            Err(SiError::Prefactor(
                PrefactorRefusal::NotConverged {
                    finest_nodes: nodes,
                    ..
                }
                | PrefactorRefusal::ExcessiveTailFraction { nodes, .. },
            )) => {
                assert_eq!(nodes, sched_action.rungs[sched_action.rungs.len() - 1]);
                assert_ne!(nodes, sched_bar.rungs[sched_bar.rungs.len() - 1]);
            }
            Err(err) => panic!("hill cutoff probe returned {err:?}"),
        }
    }

    #[test]
    fn negative_turning_curvature_refuses_the_harmonic_tail() {
        let beta = 2.0 * PI;
        let modes = 2usize;
        let masses = [1.0];
        let orbit = HillOrbit {
            coeff: &[],
            k_count: 0,
            masses: &masses,
            beta,
            n_remove: 0,
        };
        for nq in [64usize, 128, 256] {
            let samples = vec![-9.0; nq];
            match hill_log_ratio_harmonic_tail(&samples, nq, &orbit, modes, None) {
                Err(SiError::Prefactor(PrefactorRefusal::NegativeTurningCurvature {
                    eigenvalue,
                })) => {
                    assert!(
                        (eigenvalue + 9.0).abs() <= 1.0e-12,
                        "eigenvalue {eigenvalue}"
                    );
                }
                other => panic!("nq={nq} returned {other:?}"),
            }
        }
        let policy = PrefactorCertPolicy::hill(1.0e-4, Some(5));
        let flat: Vec<PrefactorMeshRung> = [64usize, 128, 256]
            .into_iter()
            .map(|nodes| PrefactorMeshRung {
                nodes,
                spacing: beta / nodes as f64,
                value: 0.0,
                core_value: 0.0,
                tail_shift: 0.0,
                tail_remainder_estimate: 0.0,
                negative_modes: Some(5),
                hvps: nodes as u64,
                tail_refused: true,
            })
            .collect();
        match certify_prefactor_sequence(&flat, &policy) {
            Err(SiError::Prefactor(PrefactorRefusal::PreasymptoticOrder {
                previous_order: None,
                current_order: None,
                theoretical_order,
                previous_tolerance: None,
                current_tolerance: None,
            })) => assert_eq!(theoretical_order, 2.0),
            other => panic!("flat refused tail returned {other:?}"),
        }
    }

    /// Constant curvature `1e21` so one half-step of width 1 asks for ~8.8e8 micro-steps.
    struct HugeCurvaturePes;

    impl Pes for HugeCurvaturePes {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            let _ = xs;
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: v.iter().map(|entry| 1.0e21 * entry).collect(),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 1.0e21,
            })
        }
    }

    #[test]
    fn huge_eigenvalue_refuses_before_allocating_micro_steps() {
        let masses = [1.0];
        let basis = [1.0];
        let problem = SectorProblem {
            beta: 4.0,
            masses: &masses,
            basis: &basis,
            dim: 1,
            free: 0,
            orbit_at: |_tau: f64| Ok(vec![0.0]),
            tau_star: 1.0,
            omega_max: 1.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let mut pes = HugeCurvaturePes;
        let lambda: f64 = 1.0e21;
        let half_h = 0.5;
        let phase = lambda.sqrt() * half_h;
        let max_micro_phase = -0.5 * f64::EPSILON.ln();
        let expected = (phase / max_micro_phase).ceil() as usize;
        match propagate_leg(&problem, &mut pes, &[0.0, 1.0], true) {
            Err(SiError::Prefactor(PrefactorRefusal::ExcessiveMicroSteps { sub_steps, limit })) => {
                assert_eq!(sub_steps, expected);
                assert!(limit < sub_steps);
                assert!(sub_steps > 800_000_000);
            }
            Err(err) => panic!("huge curvature returned {err}"),
            Ok(_) => panic!("huge curvature returned Ok"),
        }
    }

    #[test]
    fn fractional_order_on_a_doubled_mesh_is_preasymptotic() {
        let policy = PrefactorCertPolicy::hill(1.0e-4, Some(1));
        let amplitude = 2.294_703_825_378_488_6e-3;
        let ladder: Vec<PrefactorMeshRung> = [16usize, 32, 64]
            .into_iter()
            .map(|n| {
                let spacing = 1.0 / n as f64;
                let value = -42.0 + amplitude * spacing.powf(0.67);
                PrefactorMeshRung {
                    nodes: n,
                    spacing,
                    value,
                    core_value: value,
                    tail_shift: 0.0,
                    tail_remainder_estimate: 0.0,
                    negative_modes: Some(1),
                    hvps: n as u64,
                    tail_refused: false,
                }
            })
            .collect();
        match certify_prefactor_sequence(&ladder, &policy) {
            Err(SiError::Prefactor(PrefactorRefusal::PreasymptoticOrder {
                previous_order: None,
                current_order: Some(order),
                theoretical_order,
                previous_tolerance: None,
                current_tolerance: Some(tolerance),
            })) => {
                assert_eq!(theoretical_order, 2.0);
                assert!((order - 0.67).abs() < 1.0e-8, "{order}");
                assert!((order - theoretical_order).abs() > tolerance);
            }
            other => panic!("h^0.67 ladder returned {other:?}"),
        }
        let d1 = ladder[1].value - ladder[0].value;
        let d2 = ladder[2].value - ladder[1].value;
        let ratio = 4.0;
        let shift = d2 / (ratio - 1.0);
        let previous_shift = d1 / (ratio - 1.0);
        let extrapolated = ladder[2].value + shift;
        let previous = ladder[1].value + previous_shift;
        let roundoff = 16.0 * 64.0 * f64::EPSILON * (1.0 + ladder[2].value.abs());
        let bar = shift.abs() + (extrapolated - previous).abs() + roundoff;
        let true_gap = (extrapolated + 42.0).abs();
        assert!(bar < policy.tolerance && true_gap > policy.tolerance);
        assert!((bar - 9.500e-5).abs() < 1.0e-8, "{bar:.6e}");
        assert!((true_gap - 1.136e-4).abs() < 1.0e-7, "{true_gap:.6e}");
    }
}
