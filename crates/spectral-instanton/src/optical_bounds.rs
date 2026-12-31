//! Passive optical locality, nested wing majorants, nearest-pole quadrature,
//! Cayley–Stein absorption, and signed separator-flux window enclosures for
//! coherent-channel scattering certificates.
//!
//! Each construction here is model-free and pairs with [`crate::coherent_certificate`]:
//!
//! 1. **Positive optical trace tail & Combes–Thomas FD4 locality**:
//!    - [`schur_resolvent_bound`], [`positive_optical_tail_bound`],
//!      [`optical_port_enclosure`]: for passive `L = H - i (F_L F_Lᵀ + F_R F_Rᵀ) / 2`
//!      and `T = F_Rᵀ L⁻¹ F_L`, omitting port columns `F_{L,tail}, F_{R,tail}` gives
//!      `0 ≤ ‖T‖_F² − ‖T_k‖_F² ≤ 2 ‖L⁻¹‖₂ (‖F_{L,tail}‖_F² + ‖F_{R,tail}‖_F²)`.
//!    - [`combes_thomas_fd4_slope`] and [`combes_thomas_fd4_gamma`]: exact
//!      gap-weighted Combes–Thomas exponential weight profile `ϕ` and certified
//!      coercivity margins `γ_i = g_i − Σ_j |t_{ij}| (cosh(ϕ_i − ϕ_j) − 1)` for
//!      fourth-order finite-difference stencils (`|i − j| ∈ {1, 2}`).
//!    - [`ChebMinimaxInverse`]: matrix-free Chebyshev minimax polynomial
//!      preconditioner on `[a, b] ⊂ (0, ∞)` with certified residual bound
//!      `ρ = 1 / cosh(n arccosh((b + a) / (b − a)))`.
//! 2. **Graph-block M-matrix majorant & deterministic energy jets**:
//!    - [`TwoBlockMajorant`], [`nested_optical_trace_enclosure`]: two-block
//!      comparison inverse `M_c⁻¹` (`g₁ g₂ − c² > 0`) for coherent optical trace
//!      enclosures without bounding the global inverse norm.
//!    - [`energy_jet_coefficients`]: deterministic telescoping Taylor response
//!      jets `Z_j = L_w(E₀)⁻⁽ʲ⁺¹⁾ r` satisfying
//!      `r − L_w(E₀ + δ) Σ_{j=0}^n δ^j Z_j = δ^{n+1} Z_n`.
//! 3. **Exact nearest-pole lower-envelope Voronoi metric & quadrature**:
//!    - [`nearest_pole_cells`], [`pole_metric_mesh`], [`pole_metric_quadrature`]:
//!      `O(n log n)` monotone lower envelope of squared distances to off-axis
//!      complex poles `λ_j = x_j ± i y_j` (`y_j > 0`), analytic `arcsinh`
//!      cumulative metric length, exact `sinh` panel edge inversion, and
//!      composite Gauss–Legendre quadrature.
//! 4. **Variable-shift Cayley–Stein absorption & signed separator-flux window**:
//!    - [`cayley_absorption_bracket`]: telescoping contraction identity
//!      `X − U_z* X U_z = 4 η G(z)* W_R G(z)` with `U_z = −I − 2 i η (A − z I)⁻¹`
//!      (`0 ⪯ X ⪯ I`).
//!    - [`signed_hermitian_split`]: exact signed spectral sums `(s_-(M), s_+(M))`
//!      bounding `tr(M Z) ∈ [s_-(M), s_+(M)]` for every contraction `0 ⪯ Z ⪯ I`.
//!    - [`validated_window_contour`]: adaptive three-sided upper-contour
//!      Gauss–Legendre matrix quadrature for
//!      `Φ(A) = ∫_a^b e^{-β (E − a)} (A − E I)⁻¹ dE` with an analytic Cauchy-disk
//!      operator-norm bound.
//!    - [`separator_flux_bracket`]: first signed bracket and twice-contracted
//!      dual ADI residual bracket on the separator flux commutator `C = i [H, P]`.

use faer::linalg::solvers::SolveCore;
use faer::{c64, Mat};

use crate::coherent_certificate::TraceEnclosure;
use crate::error::SiError;

// ---------------------------------------------------------------------------
// 1. Positive optical trace tail, Combes–Thomas FD4 locality, Chebyshev inverse
// ---------------------------------------------------------------------------

/// Upper bound on `‖L⁻¹‖₂` from a Schur split with retained margin `margin`,
/// off-diagonal coupling norm squared `‖B‖₂²`, and omitted coercivity `gamma`:
/// `M = 1 / margin + (1 + ‖B‖₂² / margin²) / gamma`.
///
/// # Errors
///
/// Non-positive `margin` or `gamma`, negative `coupling_norm_sq`, or non-finite inputs.
pub fn schur_resolvent_bound(
    margin: f64,
    coupling_norm_sq: f64,
    gamma: f64,
) -> Result<f64, SiError> {
    if !margin.is_finite() || margin <= 0.0 {
        return Err(SiError::value(
            "schur_resolvent_bound: margin must be positive",
        ));
    }
    if !coupling_norm_sq.is_finite() || coupling_norm_sq < 0.0 {
        return Err(SiError::value(
            "schur_resolvent_bound: coupling_norm_sq must be non-negative",
        ));
    }
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(SiError::value(
            "schur_resolvent_bound: gamma must be positive",
        ));
    }
    Ok(1.0 / margin + (1.0 + coupling_norm_sq / (margin * margin)) / gamma)
}

/// Positive optical trace tail upper bound:
/// `0 ≤ ‖T‖_F² − ‖T_k‖_F² ≤ 2 M (‖F_{L,tail}‖_F² + ‖F_{R,tail}‖_F²)`.
///
/// # Errors
///
/// Non-positive `resolvent_bound`, negative tail squared Frobenius norms, or non-finite inputs.
pub fn positive_optical_tail_bound(
    resolvent_bound: f64,
    left_tail_sq: f64,
    right_tail_sq: f64,
) -> Result<f64, SiError> {
    if !resolvent_bound.is_finite() || resolvent_bound <= 0.0 {
        return Err(SiError::value(
            "positive_optical_tail_bound: resolvent_bound must be positive",
        ));
    }
    if !left_tail_sq.is_finite() || left_tail_sq < 0.0 {
        return Err(SiError::value(
            "positive_optical_tail_bound: left_tail_sq must be non-negative",
        ));
    }
    if !right_tail_sq.is_finite() || right_tail_sq < 0.0 {
        return Err(SiError::value(
            "positive_optical_tail_bound: right_tail_sq must be non-negative",
        ));
    }
    Ok(2.0 * resolvent_bound * (left_tail_sq + right_tail_sq))
}

/// Combine a two-sided high-complement error radius with a one-sided positive
/// optical port tail into an asymmetric [`TraceEnclosure`]:
/// `[max(0, center − high_radius), center + high_radius + optical_tail]`.
///
/// # Errors
///
/// Negative radii/tail or non-finite inputs.
pub fn optical_port_enclosure(
    center: f64,
    high_radius: f64,
    optical_tail: f64,
) -> Result<TraceEnclosure, SiError> {
    if !center.is_finite() || center < 0.0 {
        return Err(SiError::value(
            "optical_port_enclosure: center must be finite and non-negative",
        ));
    }
    if !high_radius.is_finite() || high_radius < 0.0 {
        return Err(SiError::value(
            "optical_port_enclosure: high_radius must be non-negative",
        ));
    }
    if !optical_tail.is_finite() || optical_tail < 0.0 {
        return Err(SiError::value(
            "optical_port_enclosure: optical_tail must be non-negative",
        ));
    }
    Ok(TraceEnclosure {
        rho: high_radius + 0.5 * optical_tail,
        center,
        lower: (center - high_radius).max(0.0),
        upper: center + high_radius + optical_tail,
    })
}

/// Exact Combes–Thomas local decay slope `α > 0` for a fourth-order finite-difference
/// chain (`|i − j| = 1` weight `|t₁|`, `|i − j| = 2` weight `|t₂|`) with local gap
/// `gap > 0` and retained gap fraction `eta ∈ (0, 1)`:
/// solves `2 |t₁| (cosh α − 1) + 2 |t₂| (cosh(2 α) − 1) = (1 − η) gap`
/// identically via `u = cosh α − 1` (`cosh(2 α) − 1 = 2 u² + 4 u`).
///
/// # Errors
///
/// Non-positive `gap`, invalid `eta ∉ (0, 1)`, negative hopping amplitudes, or both
/// hopping amplitudes zero.
pub fn combes_thomas_fd4_slope(
    gap: f64,
    abs_t1: f64,
    abs_t2: f64,
    eta: f64,
) -> Result<f64, SiError> {
    if !gap.is_finite() || gap <= 0.0 {
        return Err(SiError::value(
            "combes_thomas_fd4_slope: gap must be positive",
        ));
    }
    if !abs_t1.is_finite() || abs_t1 < 0.0 || !abs_t2.is_finite() || abs_t2 < 0.0 {
        return Err(SiError::value(
            "combes_thomas_fd4_slope: hopping magnitudes must be non-negative",
        ));
    }
    if abs_t1 == 0.0 && abs_t2 == 0.0 {
        return Err(SiError::value(
            "combes_thomas_fd4_slope: at least one hopping magnitude must be positive",
        ));
    }
    if !eta.is_finite() || !(0.0..1.0).contains(&eta) {
        return Err(SiError::value(
            "combes_thomas_fd4_slope: eta must lie in (0, 1)",
        ));
    }
    let rhs = (1.0 - eta) * gap;
    // 4 |t2| u^2 + (2 |t1| + 8 |t2|) u - rhs = 0
    let a = 4.0 * abs_t2;
    let b = 2.0 * abs_t1 + 8.0 * abs_t2;
    let u = if a == 0.0 {
        rhs / b
    } else {
        // Numerically stable positive root: 2 rhs / (b + sqrt(b^2 + 4 a rhs))
        (2.0 * rhs) / (b + (b * b + 4.0 * a * rhs).sqrt())
    };
    // cosh α = 1 + u, without the sum that drops a small u.
    Ok(2.0 * rgsafemath_core::asinh_certified((0.5 * u).sqrt()))
}

/// `cosh x - 1`, without the cancellation of the two terms for small `x`.
fn cosh_minus_one(x: f64) -> f64 {
    let half = rgsafemath_core::sinh_certified(0.5 * x);
    2.0 * half * half
}

/// Certified Combes–Thomas gap margins along a 1D chain of FD4 blocks
/// (`|i − j| = 1` coupling `|t₁|`, `|i − j| = 2` coupling `|t₂|`) under
/// weight profile `phi`:
/// `γ_i = gaps[i] − Σ_{j ≠ i} |t_{ij}| (cosh(phi[i] − phi[j]) − 1)`.
///
/// # Errors
///
/// Length mismatch, empty slice, negative hopping amplitudes, or any non-positive `γ_i`.
pub fn combes_thomas_fd4_gamma(
    gaps: &[f64],
    abs_t1: f64,
    abs_t2: f64,
    phi: &[f64],
) -> Result<Vec<f64>, SiError> {
    let n = gaps.len();
    if n == 0 || phi.len() != n {
        return Err(SiError::value(
            "combes_thomas_fd4_gamma: gaps and phi must be non-empty and equal length",
        ));
    }
    if !abs_t1.is_finite() || abs_t1 < 0.0 || !abs_t2.is_finite() || abs_t2 < 0.0 {
        return Err(SiError::value(
            "combes_thomas_fd4_gamma: hopping magnitudes must be non-negative",
        ));
    }
    let mut gamma = Vec::with_capacity(n);
    for i in 0..n {
        if !gaps[i].is_finite() || !phi[i].is_finite() {
            return Err(SiError::value("combes_thomas_fd4_gamma: non-finite entry"));
        }
        let mut penalty = 0.0;
        if i >= 1 {
            penalty += abs_t1 * cosh_minus_one(phi[i] - phi[i - 1]);
        }
        if i + 1 < n {
            penalty += abs_t1 * cosh_minus_one(phi[i] - phi[i + 1]);
        }
        if i >= 2 {
            penalty += abs_t2 * cosh_minus_one(phi[i] - phi[i - 2]);
        }
        if i + 2 < n {
            penalty += abs_t2 * cosh_minus_one(phi[i] - phi[i + 2]);
        }
        let g = gaps[i] - penalty;
        if g <= 0.0 {
            return Err(SiError::value(format!(
                "combes_thomas_fd4_gamma: non-positive certified margin {g} at block {i}"
            )));
        }
        gamma.push(g);
    }
    Ok(gamma)
}

/// Matrix-free Chebyshev minimax polynomial approximation to `D⁻¹` on a spectral
/// interval `[a, b] ⊂ (0, ∞)` with target condition factor `kappa > 1`.
///
/// The degree `n = ⌈arccosh((κ + 1)/(κ − 1)) / arccosh((b + a)/(b − a))⌉`
/// satisfies the exact minimax bound `‖I − D P_n(D)‖₂ ≤ ρ = 1 / cosh(n arccosh(d/c))`.
#[derive(Debug, Clone)]
pub struct ChebMinimaxInverse {
    /// Lower spectral endpoint `a > 0`.
    pub a: f64,
    /// Upper spectral endpoint `b > a`.
    pub b: f64,
    /// Interval midpoint `d = (b + a) / 2`.
    pub d: f64,
    /// Interval half-width `c = (b − a) / 2`.
    pub c: f64,
    /// Polynomial degree `n ≥ 1`.
    pub degree: usize,
    /// Certified minimax residual norm bound `ρ = 1 / cosh(n arccosh(d / c))`.
    pub residual_bound: f64,
    /// Three-term recurrence coefficients `(α_k, β_k)` for `k = 1..n`.
    pub ab: Vec<(f64, f64)>,
}

impl ChebMinimaxInverse {
    /// Construct the Chebyshev minimax polynomial preconditioner on `[a, b]`
    /// targeting residual bound `(kappa − 1) / (kappa + 1)`.
    ///
    /// # Errors
    ///
    /// Invalid endpoints (`a ≤ 0` or `b ≤ a`) or `kappa ≤ 1`.
    pub fn new(a: f64, b: f64, kappa: f64) -> Result<Self, SiError> {
        if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= a {
            return Err(SiError::value(
                "ChebMinimaxInverse: require 0 < a < b and finite endpoints",
            ));
        }
        if !kappa.is_finite() || kappa <= 1.0 {
            return Err(SiError::value(
                "ChebMinimaxInverse: kappa must be finite and > 1",
            ));
        }
        let d = 0.5 * (b + a);
        let c = 0.5 * (b - a);
        // `d/c = 1 + 2a/(b − a)`, and the inverse target is `1 + 2/(κ − 1)`. The
        // half angle keeps a small excess over one.
        let excess = a / c;
        let acosh_s = 2.0 * rgsafemath_core::asinh_certified((0.5 * excess).sqrt());
        let degree = (2.0 * rgsafemath_core::asinh_certified((1.0 / (kappa - 1.0)).sqrt())
            / acosh_s)
            .ceil()
            .max(1.0) as usize;
        let residual_bound = 1.0 / rgsafemath_core::cosh_certified((degree as f64) * acosh_s);
        let mut ab = Vec::with_capacity(degree.saturating_sub(1));
        // `T_k(d/c) − 1` and its steps, all positive. The recurrence of `T_k`
        // itself has lost the interval once `d/c` rounds to one.
        let mut step = excess;
        let (mut u0, mut u1) = (0.0, excess);
        for _ in 1..degree {
            step += 2.0 * excess * (1.0 + u1);
            let u2 = u1 + step;
            ab.push((2.0 * (1.0 + u1) / (c * (1.0 + u2)), (1.0 + u0) / (1.0 + u2)));
            (u0, u1) = (u1, u2);
        }
        Ok(Self {
            a,
            b,
            d,
            c,
            degree,
            residual_bound,
            ab,
        })
    }

    /// Apply `P_n(D)` to `rhs` using only matrix-vector products `matvec(x) = D x`.
    pub fn apply<F>(&self, rhs: &[c64], mut matvec: F) -> Vec<c64>
    where
        F: FnMut(&[c64]) -> Vec<c64>,
    {
        let n = rhs.len();
        let mut xm = vec![c64::new(0.0, 0.0); n];
        let inv_d = 1.0 / self.d;
        let mut x: Vec<c64> = rhs.iter().map(|&r| r * inv_d).collect();
        let mut xp = vec![c64::new(0.0, 0.0); n];
        for &(alpha, beta) in &self.ab {
            let dx = matvec(&x);
            for i in 0..n {
                xp[i] = x[i] + (rhs[i] - dx[i]) * alpha + (x[i] - xm[i]) * beta;
            }
            std::mem::swap(&mut xm, &mut x);
            std::mem::swap(&mut x, &mut xp);
        }
        x
    }
}

// ---------------------------------------------------------------------------
// 2. Graph-block two-block M-matrix majorant & deterministic energy jets
// ---------------------------------------------------------------------------

/// Exact two-block comparison M-matrix inverse for
/// `M_c = [[γ₁, −c], [−c, γ₂]]` with `γ₁ > 0, γ₂ > 0, c ≥ 0, γ₁ γ₂ − c² > 0`.
///
/// Whenever `γ₁ x ≤ a + c y` and `γ₂ y ≤ b + c x`, the positive comparison
/// inverse satisfies `x ≤ diag_left · a + offdiag · b` and
/// `y ≤ offdiag · a + diag_right · b`.
#[derive(Debug, Clone, Copy)]
pub struct TwoBlockMajorant {
    /// Diagonal coercivity of block 1 (`γ₁ > 0`).
    pub gamma_left: f64,
    /// Diagonal coercivity of block 2 (`γ₂ > 0`).
    pub gamma_right: f64,
    /// Off-diagonal coupling norm (`c ≥ 0`).
    pub cross: f64,
    /// `(M_c⁻¹)_{11} = γ₂ / (γ₁ γ₂ − c²)`.
    pub diag_left: f64,
    /// `(M_c⁻¹)_{22} = γ₁ / (γ₁ γ₂ − c²)`.
    pub diag_right: f64,
    /// `(M_c⁻¹)_{12} = (M_c⁻¹)_{21} = c / (γ₁ γ₂ − c²)`.
    pub offdiag: f64,
}

impl TwoBlockMajorant {
    /// Construct and certify the two-block M-matrix inverse.
    ///
    /// # Errors
    ///
    /// Non-positive diagonal margins, negative `cross`, or non-positive determinant
    /// `γ₁ γ₂ − c²`.
    pub fn new(gamma_left: f64, gamma_right: f64, cross: f64) -> Result<Self, SiError> {
        if !gamma_left.is_finite() || gamma_left <= 0.0 {
            return Err(SiError::value(
                "TwoBlockMajorant: gamma_left must be positive",
            ));
        }
        if !gamma_right.is_finite() || gamma_right <= 0.0 {
            return Err(SiError::value(
                "TwoBlockMajorant: gamma_right must be positive",
            ));
        }
        if !cross.is_finite() || cross < 0.0 {
            return Err(SiError::value(
                "TwoBlockMajorant: cross must be non-negative",
            ));
        }
        let det = gamma_left * gamma_right - cross * cross;
        if !det.is_finite() || det <= 0.0 {
            return Err(SiError::value(
                "TwoBlockMajorant: M-matrix determinant must be positive",
            ));
        }
        Ok(Self {
            gamma_left,
            gamma_right,
            cross,
            diag_left: gamma_right / det,
            diag_right: gamma_left / det,
            offdiag: cross / det,
        })
    }

    /// Entrywise bilinear majorant bound `lᵀ M_c⁻¹ r` for non-negative block
    /// residual norms `(l_left, l_right)` and `(r_left, r_right)`.
    #[must_use]
    pub fn bilinear_radius(&self, l_left: f64, l_right: f64, r_left: f64, r_right: f64) -> f64 {
        self.diag_left * l_left * r_left
            + self.diag_right * l_right * r_right
            + self.offdiag * (l_left * r_right + l_right * r_left)
    }

    /// Quadratic norm bracket `[(√q₀ − ρ)_+², (√q₀ + ρ)²]` for a squared
    /// Frobenius quantity `q₀ ≥ 0` with additive amplitude error `radius = ρ ≥ 0`.
    #[must_use]
    pub fn bracket_quadratic(q0: f64, radius: f64) -> (f64, f64) {
        let s = q0.max(0.0).sqrt();
        let r = radius.max(0.0);
        let lo = (s - r).max(0.0);
        let hi = s + r;
        (lo * lo, hi * hi)
    }
}

/// Coherent central optical trace enclosure from the three bilinear Frobenius
/// brackets `q_pp = ‖Y_R G Y_L‖_F²`, `q_ep = ‖E_R^{1/2} G Y_L‖_F²`, and
/// `q_pe = ‖Y_R G E_L^{1/2}‖_F²` where `-E_w ⪯ Im(Σ_w − Σ_{w,c}) ⪯ E_w`:
///
/// `T ∈ 4 · [max(0, q_pp.lo − 2 q_ep.hi − 2 q_pe.hi), q_pp.hi]`.
///
/// # Errors
///
/// Inverted or negative interval bounds.
pub fn nested_optical_trace_enclosure(
    q_pp: (f64, f64),
    q_ep: (f64, f64),
    q_pe: (f64, f64),
) -> Result<TraceEnclosure, SiError> {
    for (name, (lo, hi)) in [("q_pp", q_pp), ("q_ep", q_ep), ("q_pe", q_pe)] {
        if !lo.is_finite() || !hi.is_finite() || lo < 0.0 || hi < lo {
            return Err(SiError::value(format!(
                "nested_optical_trace_enclosure: invalid interval {name} = ({lo}, {hi})"
            )));
        }
    }
    let lower = 4.0 * (q_pp.0 - 2.0 * q_ep.1 - 2.0 * q_pe.1).max(0.0);
    let upper = 4.0 * q_pp.1;
    let center = 0.5 * (lower + upper);
    let radius = 0.5 * (upper - lower);
    Ok(TraceEnclosure {
        rho: radius,
        center,
        lower,
        upper,
    })
}

/// Compute deterministic Taylor energy-jet response vectors
/// `Z_0 = L_w(E₀)⁻¹ rhs`, `Z_j = L_w(E₀)⁻¹ Z_{j-1}` for `j = 0..=order`.
///
/// Because `L_w(E₀ + δ) = L_w(E₀) − δ I`, the truncated jet
/// `X_n(δ) = Σ_{j=0}^n δ^j Z_j` satisfies the exact telescoping residual
/// `rhs − L_w(E₀ + δ) X_n(δ) = δ^{n+1} Z_n`.
///
/// # Errors
///
/// Propagates any solver error or length mismatch from `solve_anchor`.
pub fn energy_jet_coefficients<F>(
    rhs: &[c64],
    order: usize,
    mut solve_anchor: F,
) -> Result<Vec<Vec<c64>>, SiError>
where
    F: FnMut(&[c64]) -> Result<Vec<c64>, SiError>,
{
    let n = rhs.len();
    let mut jets = Vec::with_capacity(order + 1);
    let z0 = solve_anchor(rhs)?;
    if z0.len() != n {
        return Err(SiError::value(
            "energy_jet_coefficients: solver output length mismatch",
        ));
    }
    jets.push(z0);
    for _ in 1..=order {
        let next = solve_anchor(jets.last().expect("non-empty"))?;
        if next.len() != n {
            return Err(SiError::value(
                "energy_jet_coefficients: solver output length mismatch",
            ));
        }
        jets.push(next);
    }
    Ok(jets)
}

// ---------------------------------------------------------------------------
// 3. Exact nearest-pole lower-envelope Voronoi metric & quadrature
// ---------------------------------------------------------------------------

/// Active Voronoi cell on `[lo, hi] ⊆ [a, b]` dominated by the nearest complex
/// pole `re ± i abs_im` (`abs_im > 0`), with analytic cumulative metric
/// coordinates `u_lo = arcsinh((lo − re) / abs_im)` and
/// `u_hi = arcsinh((hi − re) / abs_im)`.
#[derive(Debug, Clone, Copy)]
pub struct PoleCell {
    /// Left energy endpoint of the cell.
    pub lo: f64,
    /// Right energy endpoint of the cell.
    pub hi: f64,
    /// Real part of the nearest pole.
    pub re: f64,
    /// Positive distance `|Im λ|` of the nearest pole from the real axis.
    pub abs_im: f64,
    /// `arcsinh((lo − re) / abs_im)`.
    pub u_lo: f64,
    /// `arcsinh((hi − re) / abs_im)`.
    pub u_hi: f64,
}

/// Exact `O(n log n)` monotone lower envelope of squared Euclidean distances
/// `(E − x_j)² + y_j²` from the real interval `[a, b]` to complex poles `poles`.
///
/// # Errors
///
/// Empty `poles`, invalid interval `b ≤ a`, non-finite pole coordinates, or an
/// active pole on the real axis (`|Im λ| == 0`).
pub fn nearest_pole_cells(poles: &[c64], a: f64, b: f64) -> Result<Vec<PoleCell>, SiError> {
    if poles.is_empty() {
        return Err(SiError::value(
            "nearest_pole_cells: poles must be non-empty",
        ));
    }
    if !a.is_finite() || !b.is_finite() || b <= a {
        return Err(SiError::value("nearest_pole_cells: require finite a < b"));
    }
    let mut sorted: Vec<(f64, f64)> = Vec::with_capacity(poles.len());
    for &z in poles {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(SiError::value("nearest_pole_cells: non-finite pole"));
        }
        sorted.push((z.re, z.im.abs()));
    }
    sorted.sort_by(|p, q| p.0.total_cmp(&q.0).then_with(|| p.1.total_cmp(&q.1)));

    let mut hull: Vec<(f64, f64)> = Vec::with_capacity(sorted.len());
    let mut starts: Vec<f64> = Vec::with_capacity(sorted.len());
    for (xi, yi) in sorted {
        if let Some(&(prev_x, _)) = hull.last() {
            if xi == prev_x {
                // Sorted by ascending |Im|, so the first pole at x = xi strictly dominates.
                continue;
            }
        }
        let mut s = f64::NEG_INFINITY;
        while let Some(&(xj, yj)) = hull.last() {
            s = 0.5 * (xi + xj) + (yi * yi - yj * yj) / (2.0 * (xi - xj));
            if s > *starts.last().expect("hull non-empty") {
                break;
            }
            hull.pop();
            starts.pop();
        }
        if hull.is_empty() {
            s = f64::NEG_INFINITY;
        }
        hull.push((xi, yi));
        starts.push(s);
    }

    let mut cells = Vec::new();
    for idx in 0..hull.len() {
        let lo = a.max(starts[idx]);
        let next_start = if idx + 1 < hull.len() {
            starts[idx + 1]
        } else {
            f64::INFINITY
        };
        let hi = b.min(next_start);
        if lo < hi {
            let (xi, yi) = hull[idx];
            if yi == 0.0 {
                return Err(SiError::value(
                    "nearest_pole_cells: real-axis pole requires log-distance branch",
                ));
            }
            let u_lo = rgsafemath_core::asinh_certified((lo - xi) / yi);
            let u_hi = rgsafemath_core::asinh_certified((hi - xi) / yi);
            cells.push(PoleCell {
                lo,
                hi,
                re: xi,
                abs_im: yi,
                u_lo,
                u_hi,
            });
        }
    }
    if cells.is_empty() {
        return Err(SiError::value(
            "nearest_pole_cells: no active cells on interval",
        ));
    }
    Ok(cells)
}

/// Equal-metric-length panel edges `E_0 = a < E_1 < … < E_{n_panels} = b`
/// under the exact nearest-pole metric `du = dE / min_j |E − λ_j|` via analytic
/// `sinh` inversion with no root finding.
///
/// # Errors
///
/// `n_panels == 0` or any error from [`nearest_pole_cells`].
pub fn pole_metric_mesh(
    poles: &[c64],
    a: f64,
    b: f64,
    n_panels: usize,
) -> Result<Vec<f64>, SiError> {
    if n_panels == 0 {
        return Err(SiError::value("pole_metric_mesh: n_panels must be >= 1"));
    }
    let cells = nearest_pole_cells(poles, a, b)?;
    let mut cum = Vec::with_capacity(cells.len() + 1);
    cum.push(0.0);
    for c in &cells {
        cum.push(cum.last().copied().unwrap_or(0.0) + (c.u_hi - c.u_lo));
    }
    let total = *cum.last().expect("non-empty");
    let mut edges = Vec::with_capacity(n_panels + 1);
    edges.push(a);
    let mut cell_idx = 0usize;
    for k in 1..n_panels {
        let u = total * (k as f64) / (n_panels as f64);
        while cell_idx + 1 < cells.len() && cum[cell_idx + 1] <= u {
            cell_idx += 1;
        }
        let c = &cells[cell_idx];
        let e = c.re + c.abs_im * rgsafemath_core::sinh_certified(c.u_lo + (u - cum[cell_idx]));
        edges.push(e);
    }
    edges.push(b);
    Ok(edges)
}

/// Composite Gauss–Legendre nodes and positive weights on `[a, b]` using the
/// exact nearest-pole panel mesh [`pole_metric_mesh`].
///
/// # Errors
///
/// `order == 0` or any error from [`pole_metric_mesh`] or Gauss–Legendre construction.
pub fn pole_metric_quadrature(
    poles: &[c64],
    a: f64,
    b: f64,
    n_panels: usize,
    order: usize,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if order == 0 {
        return Err(SiError::value("pole_metric_quadrature: order must be >= 1"));
    }
    let edges = pole_metric_mesh(poles, a, b, n_panels)?;
    let (phi, w01) = if order == 1 {
        (vec![0.5], vec![1.0])
    } else {
        let q = crate::golden::gauss_legendre(order)?;
        (q.phi, q.weight)
    };
    let mut nodes = Vec::with_capacity(n_panels * order);
    let mut weights = Vec::with_capacity(n_panels * order);
    for w in edges.windows(2) {
        let lo = w[0];
        let h = w[1] - lo;
        for (&t, &wt) in phi.iter().zip(&w01) {
            nodes.push(lo + h * t);
            weights.push(h * wt);
        }
    }
    Ok((nodes, weights))
}

// ---------------------------------------------------------------------------
// 4. Cayley–Stein absorption & signed separator-flux window enclosures
// ---------------------------------------------------------------------------

/// Two-sided enclosure of a quadratic form `u₀* X_R u₀` (`0 ⪯ X_R ⪯ I`) from
/// a finite variable-shift Cayley–Stein trajectory
/// `u₀* X_R u₀ = Σ_j 4 η_j ‖W_R^{1/2} G(z_j) u_j‖₂² + u_N* X_R u_N`.
#[derive(Debug, Clone, Copy)]
pub struct CayleyAbsorptionBracket {
    /// Recorded right-absorber loss `L_R = Σ_j 4 η_j ‖W_R^{1/2} G(z_j) u_j‖₂²`.
    pub recorded_right_loss: f64,
    /// Terminal residual state norm squared `‖u_N‖₂²`.
    pub terminal_norm_sq: f64,
    /// Certified lower bound `(√L_R − ε)_+²`.
    pub lower: f64,
    /// Certified upper bound `(√(L_R + ‖u_N‖₂²) + ε)²`.
    pub upper: f64,
}

/// Certify `u₀* X_R u₀` from the recorded right-absorber loss, terminal norm
/// squared `‖u_N‖₂²`, and cumulative linear-solve amplitude error `solve_error ≥ 0`.
///
/// # Errors
///
/// Negative or non-finite inputs.
pub fn cayley_absorption_bracket(
    recorded_right_loss: f64,
    terminal_norm_sq: f64,
    solve_error: f64,
) -> Result<CayleyAbsorptionBracket, SiError> {
    if !recorded_right_loss.is_finite() || recorded_right_loss < 0.0 {
        return Err(SiError::value(
            "cayley_absorption_bracket: recorded_right_loss must be non-negative",
        ));
    }
    if !terminal_norm_sq.is_finite() || terminal_norm_sq < 0.0 {
        return Err(SiError::value(
            "cayley_absorption_bracket: terminal_norm_sq must be non-negative",
        ));
    }
    if !solve_error.is_finite() || solve_error < 0.0 {
        return Err(SiError::value(
            "cayley_absorption_bracket: solve_error must be non-negative",
        ));
    }
    let lo_amp = (recorded_right_loss.sqrt() - solve_error).max(0.0);
    let hi_amp = (recorded_right_loss + terminal_norm_sq).sqrt() + solve_error;
    Ok(CayleyAbsorptionBracket {
        recorded_right_loss,
        terminal_norm_sq,
        lower: lo_amp * lo_amp,
        upper: hi_amp * hi_amp,
    })
}

/// Signed spectral split `(s_-(M), s_+(M))` of a Hermitian matrix `M`:
/// `s_-(M) = Σ_{λ_i < 0} λ_i ≤ 0` and `s_+(M) = Σ_{λ_i > 0} λ_i ≥ 0`.
///
/// For every positive contraction `0 ⪯ Z ⪯ I`, `s_-(M) ≤ tr(M Z) ≤ s_+(M)`.
#[derive(Debug, Clone, Copy)]
pub struct SignedEigenSplit {
    /// Sum of negative eigenvalues (`≤ 0`).
    pub neg_sum: f64,
    /// Sum of positive eigenvalues (`≥ 0`).
    pub pos_sum: f64,
}

/// Compute the signed spectral split `(s_-(M), s_+(M))` of a Hermitian matrix `M`
/// (symmetrized as `(M + M*) / 2`).
///
/// # Errors
///
/// Non-square matrix or eigensolver failure.
pub fn signed_hermitian_split(m: &Mat<c64>) -> Result<SignedEigenSplit, SiError> {
    let n = m.nrows();
    if n == 0 || m.ncols() != n {
        return Err(SiError::value(
            "signed_hermitian_split: matrix must be non-empty and square",
        ));
    }
    let herm = Mat::<c64>::from_fn(n, n, |i, j| (m[(i, j)] + m[(j, i)].conj()) * 0.5);
    let ev = herm
        .self_adjoint_eigenvalues(faer::Side::Lower)
        .map_err(|_| SiError::value("signed_hermitian_split: eigensolver failed"))?;
    let mut neg_sum = 0.0;
    let mut pos_sum = 0.0;
    for &lam in &ev {
        if lam < 0.0 {
            neg_sum += lam;
        } else if lam > 0.0 {
            pos_sum += lam;
        }
    }
    Ok(SignedEigenSplit { neg_sum, pos_sum })
}

/// Hermitian imaginary part `Im_H(M) = (M − M*) / (2 i)`.
#[must_use]
pub fn hermitian_imag(m: &Mat<c64>) -> Mat<c64> {
    let n = m.nrows();
    debug_assert_eq!(n, m.ncols());
    let inv_2i = c64::new(0.0, -0.5);
    Mat::<c64>::from_fn(n, n, |i, j| (m[(i, j)] - m[(j, i)].conj()) * inv_2i)
}

/// Result of [`validated_window_contour`].
#[derive(Debug, Clone)]
pub struct WindowContourIntegral {
    /// Matrix integral `Φ(A) = ∫_a^b e^{-β (E − a)} (A − E I)⁻¹ dE`.
    pub phi: Mat<c64>,
    /// Analytic Cauchy-disk operator-norm quadrature truncation bound.
    pub norm_bound: f64,
    /// Number of adaptive contour panels used.
    pub panels: usize,
    /// Total number of resolvent evaluations along the three-sided contour.
    pub evals: usize,
    /// Maximum Gauss–Legendre panel order used.
    pub max_order: usize,
}

fn invert_shifted(a_mat: &Mat<c64>, z: c64) -> Result<Mat<c64>, SiError> {
    let n = a_mat.nrows();
    let shifted = Mat::<c64>::from_fn(n, n, |i, j| {
        if i == j {
            a_mat[(i, j)] - z
        } else {
            a_mat[(i, j)]
        }
    });
    let lu = shifted.partial_piv_lu();
    let mut inv = Mat::<c64>::from_fn(n, n, |i, j| {
        if i == j {
            c64::new(1.0, 0.0)
        } else {
            c64::new(0.0, 0.0)
        }
    });
    lu.solve_in_place_with_conj(faer::Conj::No, inv.as_mut());
    Ok(inv)
}

fn spectral_norm(m: &Mat<c64>) -> Result<f64, SiError> {
    let sv = m
        .singular_values()
        .map_err(|_| SiError::value("spectral_norm: SVD failed"))?;
    Ok(sv.into_iter().fold(0.0_f64, f64::max))
}

fn nuclear_norm(m: &Mat<c64>) -> Result<f64, SiError> {
    let sv = m
        .singular_values()
        .map_err(|_| SiError::value("nuclear_norm: SVD failed"))?;
    Ok(sv.into_iter().sum())
}

/// Adaptive three-sided upper-contour Gauss–Legendre quadrature for the
/// Boltzmann-weighted resolvent window integral
/// `Φ(A) = ∫_a^b e^{-β (E − a)} (A − E I)⁻¹ dE`
/// along `(a, a + i h) → (a + i h, b + i h) → (b + i h, b)`, returning an
/// analytic Cauchy-disk operator-norm bound `‖Φ_exact − Φ_quad‖₂ ≤ norm_bound`.
///
/// # Errors
///
/// Non-square `a_mat`, invalid `a ≥ b`, `height ≤ 0`, `tol ≤ 0`, non-finite
/// parameters, or singular resolvent along the contour.
pub fn validated_window_contour(
    a_mat: &Mat<c64>,
    a: f64,
    b: f64,
    beta: f64,
    height: f64,
    tol: f64,
) -> Result<WindowContourIntegral, SiError> {
    let n = a_mat.nrows();
    if n == 0 || a_mat.ncols() != n {
        return Err(SiError::value(
            "validated_window_contour: matrix must be non-empty and square",
        ));
    }
    if !a.is_finite() || !b.is_finite() || b <= a {
        return Err(SiError::value(
            "validated_window_contour: require finite a < b",
        ));
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(SiError::value(
            "validated_window_contour: beta must be finite and non-negative",
        ));
    }
    if !height.is_finite() || height <= 0.0 {
        return Err(SiError::value(
            "validated_window_contour: height must be positive",
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SiError::value(
            "validated_window_contour: tol must be positive",
        ));
    }

    let length = (b - a) + 2.0 * height;
    let za = c64::new(a, 0.0);
    let zah = c64::new(a, height);
    let zbh = c64::new(b, height);
    let zb = c64::new(b, 0.0);
    let mut stack = vec![(zb, zbh), (zbh, zah), (zah, za)];
    // Reverse order so we pop (za, zah), (zah, zbh), (zbh, zb); orient segments properly:
    stack.clear();
    stack.push((zbh, zb));
    stack.push((zah, zbh));
    stack.push((za, zah));

    let mut result = Mat::<c64>::zeros(n, n);
    let mut bound = 0.0;
    let mut panels = 0usize;
    let mut evals = 0usize;
    let mut max_order = 0usize;

    let mut quad_cache: std::collections::BTreeMap<usize, (Vec<f64>, Vec<f64>)> =
        std::collections::BTreeMap::new();

    while let Some((x, y)) = stack.pop() {
        let c = (x + y) * 0.5;
        let diff = y - x;
        let seg_len = diff.norm();
        let delta = 0.5 * seg_len;
        let r_disk = 2.0 * delta;
        let gi = invert_shifted(a_mat, c)?;
        // Residual defect d = ‖I − (A − c I) G_i‖₂
        let shifted = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j {
                a_mat[(i, j)] - c
            } else {
                a_mat[(i, j)]
            }
        });
        let prod = &shifted * &gi;
        let res = Mat::<c64>::from_fn(n, n, |i, j| {
            let eye = if i == j {
                c64::new(1.0, 0.0)
            } else {
                c64::new(0.0, 0.0)
            };
            eye - prod[(i, j)]
        });
        let d_err = spectral_norm(&res)?;
        if d_err >= 0.5 {
            return Err(SiError::value(
                "validated_window_contour: resolvent inverse residual too large",
            ));
        }
        let g_norm = spectral_norm(&gi)? / (1.0 - d_err);
        if r_disk * g_norm > 0.5 {
            if panels + stack.len() > 4096 {
                return Err(SiError::value(
                    "validated_window_contour: panel budget exceeded near singularity",
                ));
            }
            stack.push((c, y));
            stack.push((x, c));
            continue;
        }
        let m_bound = (g_norm / (1.0 - r_disk * g_norm))
            * rgsafemath_core::exp_certified(-beta * (c.re - a - r_disk));
        let ratio = (4.0 * m_bound * length / tol).max(1.0);
        let order = (0.5 * rgsafemath_core::log2_certified(ratio))
            .ceil()
            .max(1.0) as usize;
        let (phi_nodes, w01) = if let Some(pair) = quad_cache.get(&order) {
            pair.clone()
        } else {
            let pair = if order == 1 {
                (vec![0.5], vec![1.0])
            } else {
                let q = crate::golden::gauss_legendre(order)?;
                (q.phi, q.weight)
            };
            quad_cache.insert(order, pair.clone());
            pair
        };
        for (&t01, &w) in phi_nodes.iter().zip(&w01) {
            let z = x + diff * t01;
            let gz = invert_shifted(a_mat, z)?;
            let exp_arg = -(z - za) * beta;
            let exp_r = rgsafemath_core::exp_certified(exp_arg.re);
            let exp_val = c64::new(
                exp_r * rgsafemath_core::cos_certified(exp_arg.im),
                exp_r * rgsafemath_core::sin_certified(exp_arg.im),
            );
            let weight_z = diff * w * exp_val;
            for i in 0..n {
                for j in 0..n {
                    result[(i, j)] += gz[(i, j)] * weight_z;
                }
            }
        }
        bound += 2.0 * seg_len * m_bound * 2.0_f64.powi(1 - 2 * (order as i32));
        panels += 1;
        evals += order;
        max_order = max_order.max(order);
    }

    Ok(WindowContourIntegral {
        phi: result,
        norm_bound: bound,
        panels,
        evals,
        max_order,
    })
}

/// First signed bracket and twice-contracted dual ADI residual bracket for the
/// integrated separator flux `K = 2 Im tr(Y Φ(A) B_L)`.
#[derive(Debug, Clone, Copy)]
pub struct SeparatorFluxBracket {
    /// First-stage point estimate `K_0 = 2 Im tr(Y_k Φ B_L)`.
    pub k0: f64,
    /// Dual-corrected point estimate `K_1 = K_0 + 2 Im tr(D_k Φ Z_k)`.
    pub k1: f64,
    /// First signed bracket `K_0 + [s_-(D_1), s_+(D_1)]`.
    pub first: (f64, f64),
    /// Twice-contracted dual bracket `K_1 − tr(D_2 P_L) + [s_-(D_2), s_+(D_2)] ± qerr`.
    pub dual: (f64, f64),
    /// Quadrature padding `2 ‖Φ − Φ_quad‖₂ (‖B_L Y_k + Z_k D_k‖_* + ‖D_0‖_*)`.
    pub quadrature_padding: f64,
}

fn complex_trace(m: &Mat<c64>) -> c64 {
    let n = m.nrows().min(m.ncols());
    let mut sum = c64::new(0.0, 0.0);
    for i in 0..n {
        sum += m[(i, i)];
    }
    sum
}

/// Compute the first signed separator-flux bracket and the twice-contracted
/// dual residual bracket for an approximate Lyapunov iterate `y_k`, residual
/// `delta = C + i (A* Y_k − Y_k A)`, dual iterate `z_k = I − P − Y_k.conj()`,
/// twice-contracted residual `d0 = V_d* delta V_d`, left projector `p_left = I − P`,
/// left absorber `b_left = 2 (I − P) W`, and window integral `phi` with
/// operator-norm bound `phi_norm_bound ≥ 0`.
///
/// # Errors
///
/// Shape mismatch, negative/non-finite `phi_norm_bound`, or spectral split failure.
#[allow(clippy::too_many_arguments)]
pub fn separator_flux_bracket(
    y_k: &Mat<c64>,
    z_k: &Mat<c64>,
    delta: &Mat<c64>,
    d0: &Mat<c64>,
    p_left: &Mat<c64>,
    b_left: &Mat<c64>,
    phi: &Mat<c64>,
    phi_norm_bound: f64,
) -> Result<SeparatorFluxBracket, SiError> {
    let n = phi.nrows();
    if n == 0
        || phi.ncols() != n
        || y_k.nrows() != n
        || y_k.ncols() != n
        || z_k.nrows() != n
        || z_k.ncols() != n
        || delta.nrows() != n
        || delta.ncols() != n
        || d0.nrows() != n
        || d0.ncols() != n
        || p_left.nrows() != n
        || p_left.ncols() != n
        || b_left.nrows() != n
        || b_left.ncols() != n
    {
        return Err(SiError::value(
            "separator_flux_bracket: all matrices must be square of identical dimension",
        ));
    }
    if !phi_norm_bound.is_finite() || phi_norm_bound < 0.0 {
        return Err(SiError::value(
            "separator_flux_bracket: phi_norm_bound must be non-negative",
        ));
    }

    let k0 = 2.0 * complex_trace(&(y_k * phi * b_left)).im;
    let k1 = k0 + 2.0 * complex_trace(&(delta * phi * z_k)).im;

    let d1_raw = hermitian_imag(&(delta * phi));
    let d1 = Mat::<c64>::from_fn(n, n, |i, j| d1_raw[(i, j)] * 2.0);
    let d2_raw = hermitian_imag(&(d0 * phi));
    let d2 = Mat::<c64>::from_fn(n, n, |i, j| d2_raw[(i, j)] * 2.0);

    let s1 = signed_hermitian_split(&d1)?;
    let s2 = signed_hermitian_split(&d2)?;

    let first = (k0 + s1.neg_sum, k0 + s1.pos_sum);
    let shift = complex_trace(&(&d2 * p_left)).re;

    let qerr = if phi_norm_bound == 0.0 {
        0.0
    } else {
        let term = b_left * y_k + z_k * delta;
        2.0 * phi_norm_bound * (nuclear_norm(&term)? + nuclear_norm(d0)?)
    };

    let dual = (
        k1 - shift + s2.neg_sum - qerr,
        k1 - shift + s2.pos_sum + qerr,
    );

    Ok(SeparatorFluxBracket {
        k0,
        k1,
        first,
        dual,
        quadrature_padding: qerr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_sub_norm(a: &Mat<c64>, b: &Mat<c64>) -> f64 {
        let mut s = 0.0;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                let d = a[(i, j)] - b[(i, j)];
                s += d.norm_sqr();
            }
        }
        s.sqrt()
    }

    #[test]
    fn positive_optical_tail_matches_exact_three_site_rational_check() {
        // Exact fixture from positive_optical_lemma.py:
        // H = [[3, 1/2, 1/4], [1/2, 4, 1/3], [1/4, 1/3, 5]]
        // FL = [[1, 0], [0, 1/3], [0, 0]], FR = [[0, 0], [0, 1/4], [4/5, 0]]
        let h_vals = [
            [3.0, 0.5, 0.25],
            [0.5, 4.0, 1.0 / 3.0],
            [0.25, 1.0 / 3.0, 5.0],
        ];
        let fl = Mat::<f64>::from_fn(3, 2, |i, j| match (i, j) {
            (0, 0) => 1.0,
            (1, 1) => 1.0 / 3.0,
            _ => 0.0,
        });
        let fr = Mat::<f64>::from_fn(3, 2, |i, j| match (i, j) {
            (1, 1) => 0.25,
            (2, 0) => 0.8,
            _ => 0.0,
        });
        let w = (&fl * fl.transpose() + &fr * fr.transpose()) * 0.5;
        let l = Mat::<c64>::from_fn(3, 3, |i, j| c64::new(h_vals[i][j], -w[(i, j)]));
        let g = invert_shifted(&l, c64::new(0.0, 0.0)).unwrap();

        let fl_c = Mat::<c64>::from_fn(3, 2, |i, j| c64::new(fl[(i, j)], 0.0));
        let fr_c = Mat::<c64>::from_fn(3, 2, |i, j| c64::new(fr[(i, j)], 0.0));
        let t = fr_c.transpose() * &g * &fl_c;

        let mut fro_t = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                fro_t += t[(i, j)].norm_sqr();
            }
        }
        let omitted = fro_t - t[(0, 0)].norm_sqr();
        assert!(omitted >= 0.0);

        let m_bound = spectral_norm(&g).unwrap();
        let left_tail_sq = (1.0_f64 / 3.0).powi(2);
        let right_tail_sq = 0.25_f64.powi(2);
        let tail_bound = positive_optical_tail_bound(m_bound, left_tail_sq, right_tail_sq).unwrap();
        assert!(
            omitted <= tail_bound,
            "omitted={omitted} > tail_bound={tail_bound}"
        );

        let enc = optical_port_enclosure(t[(0, 0)].norm_sqr(), 0.0, tail_bound).unwrap();
        assert!(enc.lower <= fro_t && fro_t <= enc.upper);
    }

    #[test]
    fn combes_thomas_fd4_slope_and_gamma_are_exact() {
        let gap = 0.45;
        let abs_t1 = 0.12;
        let abs_t2 = 0.01;
        let eta = 0.25;
        let alpha = combes_thomas_fd4_slope(gap, abs_t1, abs_t2, eta).unwrap();
        let lhs = 2.0 * abs_t1 * (alpha.cosh() - 1.0) + 2.0 * abs_t2 * ((2.0 * alpha).cosh() - 1.0);
        assert!((lhs - (1.0 - eta) * gap).abs() < 1e-14);

        let n = 10;
        let gaps = vec![gap; n];
        let phi: Vec<f64> = (0..n).map(|i| (i as f64) * alpha).collect();
        let gammas = combes_thomas_fd4_gamma(&gaps, abs_t1, abs_t2, &phi).unwrap();
        for &g in &gammas {
            assert!(g >= eta * gap - 1e-13, "g={g}");
        }
    }

    #[test]
    fn combes_thomas_margins_keep_a_small_slope() {
        // `1 - 1e6 (cosh 1e-8 - 1)`, which `cosh` minus one gives as 1.
        let gamma = combes_thomas_fd4_gamma(&[1.0; 2], 1.0e6, 0.0, &[0.0, 1.0e-8]).unwrap();
        for g in gamma {
            assert!((g - 0.999_999_999_95).abs() < 1e-15, "g={g}");
        }
        // `acosh(1 + 5e-13)`.
        let alpha = combes_thomas_fd4_slope(1.0e-12, 1.0, 0.0, 0.0).unwrap();
        assert!(
            (alpha / 9.999_999_999_999_582e-7 - 1.0).abs() < 1e-15,
            "{alpha:e}"
        );
    }

    #[test]
    fn cheb_minimax_inverse_resolves_a_wide_interval() {
        // `1 / cosh(8 acosh((1 + a) / (1 - a)))`.
        let cheb = ChebMinimaxInverse::new(1.0e-12, 1.0, 2.0e10).unwrap();
        assert_eq!(cheb.degree, 8);
        assert!(
            (cheb.residual_bound - 0.999999999872).abs() < 1e-15,
            "{}",
            cheb.residual_bound
        );
    }

    #[test]
    fn cheb_minimax_coefficients_keep_an_endpoint_below_the_rounding_of_one() {
        // `1 - cosh((n - 2) θ) / cosh(n θ)` with `cosh θ = (1 + a) / (1 - a)`.
        let cheb = ChebMinimaxInverse::new(1.0e-17, 1.0, 1.0e11).unwrap();
        assert_eq!(cheb.degree, 1001);
        let (_, beta) = cheb.ab[cheb.degree - 2];
        assert!(
            (1.0 - beta - 7.999999999893014e-14).abs() < 3e-16,
            "{:e}",
            1.0 - beta
        );
    }

    #[test]
    fn cheb_minimax_inverse_achieves_certified_residual_bound() {
        let n = 12;
        let a = 0.5;
        let b = 4.5;
        let diag: Vec<f64> = (0..n)
            .map(|i| a + (b - a) * (i as f64) / ((n - 1) as f64))
            .collect();
        let cheb = ChebMinimaxInverse::new(a, b, 2.0).unwrap();
        assert!(cheb.residual_bound <= 1.0 / 3.0 + 1e-15);

        let rhs: Vec<c64> = (0..n)
            .map(|i| c64::new(((i * 7 + 3) % 11) as f64 - 5.0, ((i * 5 + 1) % 7) as f64))
            .collect();
        let approx = cheb.apply(&rhs, |x| {
            x.iter().zip(&diag).map(|(&xi, &di)| xi * di).collect()
        });
        let r_norm: f64 = rhs.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let err_norm: f64 = rhs
            .iter()
            .zip(&approx)
            .zip(&diag)
            .map(|((&r, &x), &d)| (r - x * d).norm_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(
            err_norm / r_norm <= cheb.residual_bound + 1e-14,
            "rel={} > rho={}",
            err_norm / r_norm,
            cheb.residual_bound
        );
    }

    #[test]
    fn two_block_majorant_and_energy_jets_satisfy_exact_identities() {
        let maj = TwoBlockMajorant::new(0.8, 1.2, 0.3).unwrap();
        let x = 0.7;
        let y = 0.5;
        let a = 0.8 * x - 0.3 * y;
        let b = 1.2 * y - 0.3 * x;
        assert!((maj.diag_left * a + maj.offdiag * b - x).abs() < 1e-14);
        assert!((maj.offdiag * a + maj.diag_right * b - y).abs() < 1e-14);

        let enc =
            nested_optical_trace_enclosure((0.20, 0.22), (0.001, 0.002), (0.001, 0.003)).unwrap();
        assert!((enc.lower - 4.0 * (0.20 - 0.004 - 0.006)).abs() < 1e-15);
        assert!((enc.upper - 4.0 * 0.22).abs() < 1e-15);

        // Telescoping energy-jet residual identity: rhs - (L0 - delta I) sum delta^j Z_j == delta^{n+1} Z_n
        let l0 = Mat::<c64>::from_fn(3, 3, |i, j| {
            if i == j {
                c64::new(1.5 + 0.4 * (i as f64), -0.2 - 0.05 * (i as f64))
            } else if i.abs_diff(j) == 1 {
                c64::new(-0.18, 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let inv_l0 = invert_shifted(&l0, c64::new(0.0, 0.0)).unwrap();
        let rhs = vec![c64::new(1.0, 0.2), c64::new(-0.4, 0.7), c64::new(0.3, -0.5)];
        let order = 4;
        let jets = energy_jet_coefficients(&rhs, order, |v| {
            let mut out = vec![c64::new(0.0, 0.0); 3];
            for i in 0..3 {
                for j in 0..3 {
                    out[i] += inv_l0[(i, j)] * v[j];
                }
            }
            Ok(out)
        })
        .unwrap();
        let delta = 0.07_f64;
        let mut x_n = [c64::new(0.0, 0.0); 3];
        for (j, zj) in jets.iter().enumerate() {
            let scale = delta.powi(j as i32);
            for i in 0..3 {
                x_n[i] += zj[i] * scale;
            }
        }
        for i in 0..3 {
            let mut lx = c64::new(0.0, 0.0);
            for j in 0..3 {
                let entry = if i == j {
                    l0[(i, j)] - c64::new(delta, 0.0)
                } else {
                    l0[(i, j)]
                };
                lx += entry * x_n[j];
            }
            let expected = jets[order][i] * delta.powi((order + 1) as i32);
            assert!((rhs[i] - lx - expected).norm() < 1e-14);
        }
    }

    #[test]
    fn nearest_pole_metric_matches_direct_minimum_distance_to_machine_precision() {
        let poles = vec![
            c64::new(0.15, -0.04),
            c64::new(0.28, -0.015),
            c64::new(0.28, -0.08),
            c64::new(0.45, -0.09),
            c64::new(0.62, -0.02),
            c64::new(0.81, -0.05),
        ];
        let (a, b) = (0.10, 0.90);
        let cells = nearest_pole_cells(&poles, a, b).unwrap();
        let mut max_defect = 0.0_f64;
        for k in 0..=2000 {
            let e = a + (b - a) * (k as f64) / 2000.0;
            let cell = cells
                .iter()
                .find(|c| e >= c.lo - 1e-15 && e <= c.hi + 1e-15)
                .unwrap();
            let env_dist = (e - cell.re).hypot(cell.abs_im);
            let direct = poles
                .iter()
                .map(|z| (e - z.re).hypot(z.im.abs()))
                .fold(f64::INFINITY, f64::min);
            max_defect = max_defect.max((env_dist - direct).abs());
        }
        assert!(max_defect < 1e-14, "max_defect={max_defect}");

        // Integrate a pole-dominated integrand f(E) = 1 / ((E - 0.28)^2 + 0.015^2)
        let (nodes, weights) = pole_metric_quadrature(&poles, a, b, 24, 8).unwrap();
        assert_eq!(nodes.len(), 24 * 8);
        assert!(weights.iter().all(|&w| w > 0.0));
        let got: f64 = nodes
            .iter()
            .zip(&weights)
            .map(|(&e, &w)| w / ((e - 0.28).powi(2) + 0.015_f64.powi(2)))
            .sum();
        let exact = (((b - 0.28) / 0.015).atan() - ((a - 0.28) / 0.015).atan()) / 0.015;
        assert!(
            ((got - exact) / exact).abs() < 1e-12,
            "got={got}, exact={exact}"
        );
    }

    #[test]
    fn cayley_stein_identities_and_separator_dual_bracket_hold() {
        // Exact 2x2 Lyapunov <-> variable-shift Stein check from cayley_identity.py
        let a = Mat::<c64>::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => c64::new(0.5, -0.05),
            (0, 1) | (1, 0) => c64::new(0.2, 0.0),
            _ => c64::new(0.75, -0.10),
        });
        let wr = Mat::<c64>::from_fn(2, 2, |i, j| {
            if i == 1 && j == 1 {
                c64::new(0.10, 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let w = Mat::<c64>::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => c64::new(0.05, 0.0),
            (1, 1) => c64::new(0.10, 0.0),
            _ => c64::new(0.0, 0.0),
        });
        // Solve -i (A* X - X A) = 2 W_R via linear system in 4 real/complex entries:
        // Use vectorized Kronecker system (I ⊗ (-i A*) + (i A^T) ⊗ I) vec(X) = vec(2 W_R)
        let kmat = Mat::<c64>::from_fn(4, 4, |row, col| {
            let (r, c) = (row % 2, row / 2);
            let (p, q) = (col % 2, col / 2);
            let mut v = c64::new(0.0, 0.0);
            if c == q {
                v += c64::new(0.0, -1.0) * a[(p, r)].conj();
            }
            if r == p {
                v += c64::new(0.0, 1.0) * a[(q, c)];
            }
            v
        });
        let rhs = Mat::<c64>::from_fn(4, 1, |row, _| {
            let (r, c) = (row % 2, row / 2);
            wr[(r, c)] * 2.0
        });
        let mut x_vec = rhs.clone();
        kmat.partial_piv_lu()
            .solve_in_place_with_conj(faer::Conj::No, x_vec.as_mut());
        let x = Mat::<c64>::from_fn(2, 2, |r, c| x_vec[(r + 2 * c, 0)]);

        for &(c_re, eta) in &[(1.0 / 3.0, 0.1), (0.6, 0.5)] {
            let g = invert_shifted(&a, c64::new(c_re, eta)).unwrap();
            let u = Mat::<c64>::from_fn(2, 2, |i, j| {
                let eye = if i == j {
                    c64::new(-1.0, 0.0)
                } else {
                    c64::new(0.0, 0.0)
                };
                eye - g[(i, j)] * c64::new(0.0, 2.0 * eta)
            });
            let lhs1 = &x - u.adjoint() * &x * &u;
            let rhs1 = g.adjoint() * &wr * &g * (4.0 * eta);
            assert!(mat_sub_norm(&lhs1, &rhs1) < 1e-14);

            let eye2 = Mat::<c64>::from_fn(2, 2, |i, j| {
                if i == j {
                    c64::new(1.0, 0.0)
                } else {
                    c64::new(0.0, 0.0)
                }
            });
            let lhs2 = &eye2 - u.adjoint() * &u;
            let rhs2 = g.adjoint() * &w * &g * (4.0 * eta);
            assert!(mat_sub_norm(&lhs2, &rhs2) < 1e-14);
        }

        let br = cayley_absorption_bracket(0.42, 0.03, 1e-6).unwrap();
        assert!(br.lower <= 0.42 && br.upper >= 0.45);
    }

    #[test]
    fn separator_window_contour_and_dual_bracket_enclose_real_axis_caroli_flux() {
        // Dense 12-site reciprocal chain mirroring separator_window.py
        let n = 12usize;
        let mid = (n as f64) * 0.5 - 0.5;
        let h = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j {
                let x = i as f64;
                let diag = 0.4 + 0.22 * (-(x - mid).powi(2) / 3.0).exp() + 0.025 * (0.63 * x).cos();
                c64::new(diag, 0.0)
            } else if i.abs_diff(j) == 1 {
                c64::new(-0.18, 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let w_diag: Vec<f64> = (0..n)
            .map(|i| 0.035 + 0.11 * (((i as f64) - mid).abs() / mid).powi(3))
            .collect();
        let a_mat = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j {
                h[(i, j)] - c64::new(0.0, w_diag[i])
            } else {
                h[(i, j)]
            }
        });
        let p_right = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j && (i as f64) > mid {
                c64::new(1.0, 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let p_left = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j && (i as f64) <= mid {
                c64::new(1.0, 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let wr = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j && (i as f64) > mid {
                c64::new(w_diag[i], 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let bl = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j && (i as f64) <= mid {
                c64::new(2.0 * w_diag[i], 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });

        let (ea, eb, beta) = (0.28, 0.65, 2.0);
        let contour = validated_window_contour(&a_mat, ea, eb, beta, 0.08, 1e-12).unwrap();
        assert!(contour.norm_bound < 1e-11, "bound={}", contour.norm_bound);

        // Independent real-axis Caroli reference via composite 16-pt Gauss-Legendre
        let q = crate::golden::gauss_legendre(16).unwrap();
        let n_pan = 48usize;
        let mut ref_flux = 0.0;
        for p in 0..n_pan {
            let xl = ea + (eb - ea) * (p as f64) / (n_pan as f64);
            let xr = ea + (eb - ea) * ((p + 1) as f64) / (n_pan as f64);
            let h_pan = xr - xl;
            for (&t, &wt) in q.phi.iter().zip(&q.weight) {
                let e = xl + h_pan * t;
                let g = invert_shifted(&a_mat, c64::new(e, 0.0)).unwrap();
                let prod = g.adjoint() * &wr * &g * &bl;
                ref_flux += (h_pan * wt) * (-beta * (e - ea)).exp() * 2.0 * complex_trace(&prod).re;
            }
        }

        // Separator flux commutator C = i (H P - P H), rank-2 at the cut!
        let c_mat = Mat::<c64>::from_fn(n, n, |i, j| {
            let hp = (&h * &p_right)[(i, j)];
            let ph = (&p_right * &h)[(i, j)];
            c64::new(0.0, 1.0) * (hp - ph)
        });

        // Perform 18 ADI steps with fixed alternating shifts to contract the rank-2 commutator
        let shifts = [
            c64::new(0.18, 0.10),
            c64::new(0.35, 0.10),
            c64::new(0.55, 0.10),
            c64::new(0.72, 0.10),
            c64::new(0.45, 0.25),
            c64::new(0.25, 0.04),
        ];
        let mut y_k = Mat::<c64>::zeros(n, n);
        let mut delta = c_mat.clone();
        let mut v_d = Mat::<c64>::from_fn(n, n, |i, j| {
            if i == j {
                c64::new(1.0, 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        for step in 0..18 {
            let s = shifts[step % shifts.len()];
            let gs = invert_shifted(&a_mat, s).unwrap();
            let us = Mat::<c64>::from_fn(n, n, |i, j| {
                let eye = if i == j {
                    c64::new(-1.0, 0.0)
                } else {
                    c64::new(0.0, 0.0)
                };
                eye - gs[(i, j)] * c64::new(0.0, 2.0 * s.im)
            });
            // Y_{k+1} = Y_k + 2 Im(s) G(s)* Delta_k G(s)
            let upd = gs.adjoint() * &delta * &gs * (2.0 * s.im);
            for i in 0..n {
                for j in 0..n {
                    y_k[(i, j)] += upd[(i, j)];
                }
            }
            delta = us.adjoint() * &delta * &us;
            v_d = &v_d * &us;
        }

        let z_k = Mat::<c64>::from_fn(n, n, |i, j| p_left[(i, j)] - y_k[(i, j)].conj());
        let d0 = v_d.adjoint() * &delta * &v_d;
        let br = separator_flux_bracket(
            &y_k,
            &z_k,
            &delta,
            &d0,
            &p_left,
            &bl,
            &contour.phi,
            contour.norm_bound,
        )
        .unwrap();

        assert!(
            br.first.0 - 1e-11 <= ref_flux && ref_flux <= br.first.1 + 1e-11,
            "first={:?}, ref={ref_flux}",
            br.first
        );
        assert!(
            br.dual.0 - 1e-11 <= ref_flux && ref_flux <= br.dual.1 + 1e-11,
            "dual={:?}, ref={ref_flux}",
            br.dual
        );
        let w_first = br.first.1 - br.first.0;
        let w_dual = br.dual.1 - br.dual.0;
        assert!(
            w_dual < 0.05 * w_first,
            "dual width {w_dual} should strongly tighten first width {w_first}"
        );
    }
}
