//! A soft mode integrated whole instead of expanded about its Gaussian.
//!
//! Near a crossover the smallest fluctuation eigenvalue of the orbit passes
//! through zero, and the Gaussian width of that mode diverges. Splitting the
//! fluctuation into a soft direction `u` and hard directions `y` with
//! positive Hessian `H_h`, the hard modes relax to `y*(u) = −½ H_h⁻¹ C_h[u,u]
//! + O(u³)` (Lyapunov–Schmidt), and the reduced action along `u` carries the
//! effective quartic
//!
//! ```text
//! Q_eff[u⁴] = Q[u⁴] − 3 C_h[u,u]ᵀ H_h⁻¹ C_h[u,u],
//! ```
//!
//! not the bare one. For a pair of soft modes related by a rotation, the
//! cosine and sine of the first Matsubara harmonic at the crossover, the
//! reduced action is `a r²/2 + b r⁴/4` and its integral over the plane is
//!
//! ```text
//! ∫ exp[−(a r²/2 + b r⁴/4)/ħ] d²x = π √(πħ/b) erfcx(a / (2 √(bħ))),
//! ```
//!
//! finite through `a = 0` and continued to `a < 0`. With `r ~ ħ^{1/4}` near
//! `a = 0`, sextic and octic terms of the action enter at relative orders
//! `ħ^{1/2}` and `ħ`, so a fourth-order expansion about the Gaussian is not
//! uniform there; integrating the reduced action whole is.
//!
//! References: N. Berglund and B. Gentz, Markov Process. Relat. Fields 16,
//! 549 (2010), arXiv:0807.1681; H. Schomerus and M. Sieber, J. Phys. A 30,
//! 4537 (1997), arXiv:chao-dyn/9701022.

use crate::golden::gauss_legendre;
use crate::{linalg, SiError};
use crate::log_jet::LogJet;
use rgsafemath_core::expm1_certified;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// `Q[u⁴] − 3 cᵀ H_h⁻¹ c` with `c = C_h[u,u]` the mixed third derivative
/// `∂³S/∂u∂u∂y_i` and `H_h` the positive hard Hessian (`m × m`).
pub fn effective_quartic(q_uuuu: f64, c: &[f64], h_hard: &[f64]) -> Result<f64, SiError> {
    let m = c.len();
    if h_hard.len() != m * m
        || !q_uuuu.is_finite()
        || c.iter().chain(h_hard).any(|x| !x.is_finite())
    {
        return Err(SiError::value("invalid soft-mode reduction input"));
    }
    if m == 0 {
        return Ok(q_uuuu);
    }
    let w = linalg::eigvalsh(h_hard, m)?;
    if !(w.iter().all(|x| *x > 0.)) {
        return Err(SiError::runtime("the hard Hessian is not positive"));
    }
    let x = linalg::solve(h_hard, m, c)?;
    Ok(q_uuuu - 3. * c.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>())
}

/// `ln erfcx(z)`, `erfcx(z) = exp(z²) erfc(z)`, for every finite `z`.
pub fn ln_erfcx(z: f64) -> Result<f64, SiError> {
    if !z.is_finite() {
        return Err(SiError::value("erfcx argument is not finite"));
    }
    if z < 0. {
        // erfcx(z) = 2 exp(z²) − erfcx(−z), and erfcx(−z) exp(−z²) ≤ 1.
        return Ok(z * z
            + rgsafemath_core::ln_certified(
                2. - rgsafemath_core::exp_certified(-z * z) * erfcx(-z),
            ));
    }
    Ok(rgsafemath_core::ln_certified(erfcx(z)))
}

/// `ln ∫ exp[−(a r²/2 + b r⁴/4)/ħ] d²x` for `b > 0` and `ħ > 0`.
pub fn ln_radial_quartic(a: f64, b: f64, hbar: f64) -> Result<f64, SiError> {
    if !(b > 0. && hbar > 0. && a.is_finite() && b.is_finite() && hbar.is_finite()) {
        return Err(SiError::value(
            "the radial quartic needs b > 0 and hbar > 0",
        ));
    }
    let z = a / (2. * (b * hbar).sqrt());
    Ok(rgsafemath_core::ln_certified(PI)
        + 0.5 * rgsafemath_core::ln_certified(PI * hbar / b)
        + ln_erfcx(z)?)
}

#[allow(clippy::excessive_precision)]
const SQRT_PI: f64 = 1.772_453_850_905_516_027_3;

/// Scaled complementary error function `erfcx(x) = exp(x^2) erfc(x)`.
///
/// Backed by `rgsafemath_core::erfcx_certified` (single-branch, pole-free
/// Möbius `(11, 11)` rational minimax on `t = (x - 3)/(x + 3)`, `< 0.51 ULP`
/// over `[0, 1e150]`, superseding Cody (1969) Tables I–III).
#[inline]
pub fn erfcx(x: f64) -> f64 {
    rgsafemath_core::erfcx_certified(x)
}

/// Result of Lyapunov–Schmidt reduction of a soft mode `u` coupled to a hard
/// subspace `P_h`.
#[derive(Debug, Clone)]
pub struct SoftModeReduction {
    /// Soft curvature `a = uᵀ H u`.
    pub soft_curvature: f64,
    /// Bare quartic `Q[u⁴] = S⁽⁴⁾(u, u, u, u)`.
    pub bare_quartic: f64,
    /// Hard-relaxation cubic shift `−3 C_h[u,u]ᵀ H_h⁻¹ C_h[u,u]`.
    pub cubic_shift: f64,
    /// Effective quartic `Q_eff[u⁴] = bare_quartic + cubic_shift`.
    pub effective_quartic: f64,
    /// Reduced-action quartic coefficient `b = Q_eff[u⁴] / 6` in
    /// `S_red(r) = a r²/2 + b r⁴/4`.
    pub quartic_b: f64,
    /// First-order hard relaxation direction `v_h = −P_h H_h⁻¹ P_hᵀ C[u,u]`
    /// such that `y*(r) = (r² / 2) v_h + O(r⁴)`.
    pub hard_relaxation: Vec<f64>,
    /// Smallest absolute eigenvalue of the hard block `H_h`.
    pub hard_gap: f64,
    /// Number of negative eigenvalues of `H_h` (e.g. `1` when the unstable
    /// `k = 0` Matsubara saddle mode is relaxed along the steepest-descent contour).
    pub hard_negative: usize,
}

/// Compute the Lyapunov–Schmidt effective quartic
/// `Q_eff[u⁴] = Q[u⁴] − 3 C_h[u,u]ᵀ H_h⁻¹ C_h[u,u]`
/// for a unit soft direction `u` (`n`) and an orthonormal hard basis
/// `hard_basis` (`m` columns of length `n`, row-major `n × m`? Here given as
/// a slice of `m` column vectors of length `n`).
///
/// Inputs:
/// - `hess`: full symmetric `n × n` Hessian `H` (row-major),
/// - `u`: unit soft vector of length `n`,
/// - `hard_cols`: orthonormal basis vectors of the hard subspace (each length `n`,
///   orthogonal to `u`),
/// - `cubic_uu`: directional cubic gradient `S⁽³⁾(u, u, ·)` of length `n`,
/// - `quartic_uuuu`: bare quartic scalar `S⁽⁴⁾(u, u, u, u)`.
pub fn lyapunov_schmidt_quartic(
    hess: &[f64],
    n: usize,
    u: &[f64],
    hard_cols: &[Vec<f64>],
    cubic_uu: &[f64],
    quartic_uuuu: f64,
) -> Result<SoftModeReduction, SiError> {
    if n == 0
        || hess.len() != n * n
        || u.len() != n
        || cubic_uu.len() != n
        || !quartic_uuuu.is_finite()
    {
        return Err(SiError::value("invalid Lyapunov-Schmidt input dimensions"));
    }
    if hess.iter().any(|x| !x.is_finite())
        || u.iter().any(|x| !x.is_finite())
        || cubic_uu.iter().any(|x| !x.is_finite())
    {
        return Err(SiError::value("non-finite Lyapunov-Schmidt input"));
    }
    let u_norm: f64 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
    if (u_norm - 1.0).abs() > 1e-8 {
        return Err(SiError::value("soft direction u must be unit-normalized"));
    }
    let m = hard_cols.len();
    for col in hard_cols {
        if col.len() != n || col.iter().any(|x| !x.is_finite()) {
            return Err(SiError::value("invalid hard basis column"));
        }
    }
    // Soft curvature a = uᵀ H u.
    let mut soft_curvature = 0.0;
    for i in 0..n {
        let mut hu_i = 0.0;
        for j in 0..n {
            hu_i += hess[i * n + j] * u[j];
        }
        soft_curvature += u[i] * hu_i;
    }

    if m == 0 {
        return Ok(SoftModeReduction {
            soft_curvature,
            bare_quartic: quartic_uuuu,
            cubic_shift: 0.0,
            effective_quartic: quartic_uuuu,
            quartic_b: quartic_uuuu / 6.0,
            hard_relaxation: vec![0.0; n],
            hard_gap: f64::INFINITY,
            hard_negative: 0,
        });
    }

    // Project H_h = P_hᵀ H P_h and c_h = P_hᵀ S⁽³⁾(u, u, ·).
    let mut h_hard = vec![0.0; m * m];
    let mut c_hard = vec![0.0; m];
    for a in 0..m {
        let ca = &hard_cols[a];
        c_hard[a] = (0..n).map(|i| ca[i] * cubic_uu[i]).sum();
        let mut h_ca = vec![0.0; n];
        for i in 0..n {
            let mut acc = 0.0;
            for j in 0..n {
                acc += hess[i * n + j] * ca[j];
            }
            h_ca[i] = acc;
        }
        for b in 0..=a {
            let cb = &hard_cols[b];
            let v: f64 = (0..n).map(|i| cb[i] * h_ca[i]).sum();
            h_hard[a * m + b] = v;
            h_hard[b * m + a] = v;
        }
    }

    let (evals, evecs) = linalg::eigh(&h_hard, m)?;
    let hard_gap = evals.iter().fold(f64::INFINITY, |g, x| g.min(x.abs()));
    let thresh = 1e-13 * evals.iter().fold(1.0_f64, |acc, x| acc.max(x.abs()));
    if !hard_gap.is_finite() || hard_gap <= thresh {
        return Err(SiError::runtime(
            "hard block H_h is singular in Lyapunov-Schmidt reduction",
        ));
    }
    let hard_negative = evals.iter().filter(|x| **x < 0.0).count();

    // Solve H_h w = c_hard in eigenbasis: w = Σ_k (v_k · c_hard / λ_k) v_k.
    let mut w = vec![0.0; m];
    let mut quad_form = 0.0;
    for k in 0..m {
        let proj: f64 = (0..m).map(|i| evecs[i * m + k] * c_hard[i]).sum();
        let coeff = proj / evals[k];
        quad_form += proj * coeff;
        for i in 0..m {
            w[i] += coeff * evecs[i * m + k];
        }
    }
    // hard_relaxation = -P_h w.
    let mut hard_relaxation = vec![0.0; n];
    for a in 0..m {
        let ca = &hard_cols[a];
        for i in 0..n {
            hard_relaxation[i] -= w[a] * ca[i];
        }
    }
    let cubic_shift = -3.0 * quad_form;
    let effective_quartic = quartic_uuuu + cubic_shift;

    Ok(SoftModeReduction {
        soft_curvature,
        bare_quartic: quartic_uuuu,
        cubic_shift,
        effective_quartic,
        quartic_b: effective_quartic / 6.0,
        hard_relaxation,
        hard_gap,
        hard_negative,
    })
}

/// Demonstrate exact algebraic equivalence between Lyapunov–Schmidt reduction
/// and Gaussian Schur elimination of the hard block in [`LogJet`]: eliminating
/// hard indices `1..n` from `exp(−ξᵀ H ξ / 2 − ε S⁽³⁾/6 − ε² S⁽⁴⁾/24)` puts
/// `−Q_eff[u⁴]` into the retained quartic tensor entry `Q'[0, 0, 0, 0]`.
pub fn lyapunov_schmidt_via_log_jet(
    hess: &[f64],
    n: usize,
    cubic_tensor: &[f64],
    quartic_tensor: &[f64],
) -> Result<f64, SiError> {
    if n == 0 || hess.len() != n * n {
        return Err(SiError::value("invalid dimensions for LogJet reduction"));
    }
    let mut jet = LogJet::zeros(n);
    // exp(-S) carries P_3 = -S^(3) and Q_4 = -S^(4) in LogJet Taylor convention.
    if cubic_tensor.len() != n * n * n || quartic_tensor.len() != n * n * n * n {
        return Err(SiError::value("invalid cubic/quartic tensor length"));
    }
    for (dst, &src) in jet.p[3].iter_mut().zip(cubic_tensor) {
        *dst = -src;
    }
    for (dst, &src) in jet.q[4].iter_mut().zip(quartic_tensor) {
        *dst = -src;
    }
    let elim = jet.eliminate(hess, &[0])?;
    // Retained Q'[0,0,0,0] = -Q_eff[u^4].
    Ok(-elim.jet.q[4][0])
}

/// Exact 2D rotationally invariant crossover pair integral for
/// `S_red(r) = a r² / 2 + b r⁴ / 4`.
#[derive(Debug, Clone, Copy)]
pub struct CrossoverIntegral {
    /// Soft quadratic curvature `a` (positive above `T_c`, zero at `T_c`, negative below).
    pub a: f64,
    /// Effective quartic coefficient `b = Q_eff / 6 > 0`.
    pub b: f64,
    /// Reduced Planck constant `ħ > 0`.
    pub hbar: f64,
    /// Dimensionless crossover argument `z = a / (2 √(b ħ))`.
    pub z: f64,
    /// Derived crossover curvature scale `2 √(b ħ)`.
    pub crossover_scale: f64,
    /// Exact integral `I_2 = π √(π ħ / b) erfcx(z)` (may be `+inf` in deep tunneling;
    /// use `log_integral` there).
    pub integral: f64,
    /// Overflow-safe `ln I_2(a, b, ħ)`.
    pub log_integral: f64,
    /// Ratio `I_2 / (2π ħ / a)` to the 2D Gaussian saddle above `T_c` (`None` if `a ≤ 0`).
    pub gaussian_ratio: Option<f64>,
    /// Ratio `I_2 / (2π √(π ħ / b) exp(a² / (4 b ħ)))` to the bounce saddle below `T_c`
    /// (`None` if `a ≥ 0`).
    pub instanton_ratio: Option<f64>,
}

/// Evaluate the exact 2D crossover integral
/// `I_2(a, b, ħ) = ∫_{ℝ²} exp(−(a r²/2 + b r⁴/4)/ħ) d²r = π √(π ħ / b) erfcx(a / (2 √(b ħ)))`.
pub fn crossover_pair_integral(a: f64, b: f64, hbar: f64) -> Result<CrossoverIntegral, SiError> {
    if !(a.is_finite() && b.is_finite() && hbar.is_finite() && b > 0.0 && hbar > 0.0) {
        return Err(SiError::value(
            "crossover_pair_integral requires finite a, b > 0, and hbar > 0",
        ));
    }
    let crossover_scale = 2.0 * (b * hbar).sqrt();
    let z = a / crossover_scale;
    let pref = PI * (PI * hbar / b).sqrt();
    let log_integral = rgsafemath_core::ln_certified(pref) + ln_erfcx(z)?;
    let integral = pref * erfcx(z);
    let gaussian_ratio = if a > 0.0 {
        // I_2 / (2π ħ / a) = z √π erfcx(z).
        Some(z * SQRT_PI * erfcx(z))
    } else {
        None
    };
    let instanton_ratio = if a < 0.0 {
        // I_2 / (2π √(π ħ / b) exp(z²)) = 1 − ½ exp(−z²) erfcx(|z|).
        let az = -z;
        Some(1.0 - 0.5 * rgsafemath_core::exp_certified(-(az * az)) * erfcx(az))
    } else {
        None
    };
    Ok(CrossoverIntegral {
        a,
        b,
        hbar,
        z,
        crossover_scale,
        integral,
        log_integral,
        gaussian_ratio,
        instanton_ratio,
    })
}

/// One smooth action `S(r, y)` decomposed into a 2D rotationally invariant
/// soft radial amplitude `r >= 0` and `n_hard` hard coordinates `y`.
pub trait SoftHardAction {
    /// Number of hard coordinates `y`.
    fn n_hard(&self) -> usize;

    /// Action `S(r, y)` relative to the saddle `S(0, 0)`.
    fn action(&self, r: f64, y: &[f64]) -> f64;

    /// Hard gradient `∇_y S(r, y)` (length `n_hard`).
    fn hard_grad(&self, r: f64, y: &[f64]) -> Vec<f64>;

    /// Hard Hessian `∇²_{yy} S(r, y)` (row-major `n_hard × n_hard`) used for
    /// Lyapunov–Schmidt relaxation of `y*(r)`.
    fn hard_hess(&self, r: f64, y: &[f64]) -> Vec<f64>;

    /// Dimension and strictly positive hard fluctuation Hessian used for the
    /// Gaussian ratio `|det H_{h,+}(0) / det H_{h,+}(r)|^{1/2}`. Defaults to
    /// `(self.n_hard(), self.hard_hess(r, y))`; models whose hard coordinates
    /// include the unstable `k = 0` saddle centroid override this to keep only
    /// strictly positive hard modes (`k >= 2` and transverse modes), avoiding
    /// spurious inflection-point zeros of `H_0(r)`.
    fn hard_fluct_hess(&self, r: f64, y: &[f64]) -> (usize, Vec<f64>) {
        (self.n_hard(), self.hard_hess(r, y))
    }

    /// Optional hard-mode NLO coefficient `Γ_h(r)` evaluated at the relaxed
    /// point `(r, y*(r))` (default `0.0`).
    fn hard_nlo_gamma(&self, _r: f64, _y: &[f64]) -> Result<f64, SiError> {
        Ok(0.0)
    }
}

/// Result of nonperturbative integration of the relaxed reduced action
/// `S_red(r) = S(r, y*(r))` over the 2D soft pair, carrying hard-mode
/// fluctuation determinants and optional hard-mode NLO jets.
#[derive(Debug, Clone)]
pub struct RelaxedCrossoverResult {
    /// Nonperturbative 2D soft integral without hard-mode NLO (`Γ_h = 0`).
    pub integral_lo: f64,
    /// Nonperturbative 2D soft integral including hard-mode NLO `(1 + ħ Γ_h(r))`.
    pub integral_with_hard_nlo: f64,
    /// Overflow-safe `ln(integral_lo)`.
    pub log_integral_lo: f64,
    /// Overflow-safe `ln(integral_with_hard_nlo)`.
    pub log_integral_with_hard_nlo: f64,
    /// Minimum relaxed reduced action `min_r S_red(r)` sampled on the grid.
    pub min_reduced_action: f64,
    /// Radial coordinate `r_*` of `min_reduced_action`.
    pub min_radius: f64,
    /// Intrinsic radial scale `r_scale = (ħ / b_eff)^{1/4}` used for the map.
    pub r_scale: f64,
    /// Maximum Newton residual across all quadrature nodes.
    pub max_relax_residual: f64,
}

/// Relax `y*(r)` solving `∇_y S(r, y) = 0` by Newton's method starting from `y_init`.
fn relax_hard<A: SoftHardAction>(
    model: &A,
    r: f64,
    y_init: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, f64), SiError> {
    let m = model.n_hard();
    let mut y = y_init.to_vec();
    if m == 0 {
        return Ok((y, vec![], 0.0));
    }
    let mut res = f64::INFINITY;
    for _iter in 0..40 {
        let g = model.hard_grad(r, &y);
        res = g.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
        let h = model.hard_hess(r, &y);
        if res <= 1e-12 {
            return Ok((y, h, res));
        }
        let neg_g: Vec<f64> = g.iter().map(|x| -x).collect();
        let step = linalg::solve_columns(&h, m, &neg_g, 1)?;
        let step_norm = step.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
        // Backtracking on gradient norm so signed (k = 0 saddle) hard blocks converge cleanly.
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..8 {
            let cand: Vec<f64> = y
                .iter()
                .zip(&step)
                .map(|(yi, si)| yi + alpha * si)
                .collect();
            let g_cand = model.hard_grad(r, &cand);
            let res_cand = g_cand.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
            if res_cand.is_finite() && (res_cand < res || step_norm <= 1e-13) {
                y = cand;
                res = res_cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            // Take a conservative damped step if curvature changed sharply.
            for (yi, si) in y.iter_mut().zip(&step) {
                *yi += 0.25 * si;
            }
        }
        if step_norm <= 1e-13 {
            let h_fin = model.hard_hess(r, &y);
            return Ok((y, h_fin, res));
        }
    }
    let h = model.hard_hess(r, &y);
    Ok((y, h, res))
}

fn log_abs_det_sym(h: &[f64], m: usize) -> Result<f64, SiError> {
    if m == 0 {
        return Ok(0.0);
    }
    let ev = linalg::eigvalsh(h, m)?;
    let mut sum = 0.0;
    for &lam in &ev {
        if !(lam.is_finite() && lam.abs() > 1e-15) {
            return Err(SiError::runtime("singular hard Hessian along relaxed path"));
        }
        sum += rgsafemath_core::ln_certified(lam.abs());
    }
    Ok(sum)
}

/// Integrate the relaxed reduced action nonperturbatively over the 2D soft pair:
///
/// `I = 2π ∫_0^∞ r exp(−S_red(r) / ħ) |det H_h(0) / det H_h(r)|^{1/2} (1 + ħ Γ_h(r)) dr`
///
/// using the algebraic map `r(t) = r_scale · t / (1 − t)` on `t ∈ (0, 1)` with
/// `n_quad` Gauss–Legendre nodes and continuation of `y*(r)` across nodes.
/// Because `S_red(r)` is evaluated directly on the relaxed manifold, sextic and
/// octic contributions (`O(√ħ)` and `O(ħ)` near `T_c`) are included automatically
/// without forming sixth or eighth derivatives.
pub fn relaxed_reduced_action_integral<A: SoftHardAction>(
    model: &A,
    hbar: f64,
    b_eff: f64,
    a_soft: f64,
    n_quad: usize,
    include_hard_nlo: bool,
) -> Result<RelaxedCrossoverResult, SiError> {
    if !(hbar.is_finite() && hbar > 0.0 && b_eff.is_finite() && b_eff > 0.0 && a_soft.is_finite()) {
        return Err(SiError::value(
            "relaxed_reduced_action_integral requires finite a_soft, b_eff > 0, hbar > 0",
        ));
    }
    let m = model.n_hard();
    let y0 = vec![0.0; m];
    let (mf0, hf0) = model.hard_fluct_hess(0.0, &y0);
    let ld0 = log_abs_det_sym(&hf0, mf0)?;

    // Derived radial length scale covering both the quartic width (ħ/b)^{1/4}
    // and, below T_c, the instanton radius sqrt(-a/b).
    let r_quartic = rgsafemath_core::pow_certified(hbar / b_eff, 0.25);
    let r_bounce = if a_soft < 0.0 {
        (-a_soft / b_eff).sqrt()
    } else {
        0.0
    };
    let r_scale = r_quartic.max(r_bounce);

    let rule = gauss_legendre(n_quad)?;

    // Evaluate along ascending r so Newton continuation tracks the smooth relaxed branch.
    struct Sample {
        r: f64,
        jac_weight: f64,
        log_weight_lo: f64,
        nlo_factor: f64,
        s_red: f64,
    }
    let mut samples = Vec::with_capacity(n_quad);
    let mut y_prev = y0;
    let mut max_res = 0.0_f64;
    let mut min_s = 0.0_f64;
    let mut min_r = 0.0_f64;

    for (&t, &wt) in rule.phi.iter().zip(&rule.weight) {
        let one_minus_t = 1.0 - t;
        let r = r_scale * t / one_minus_t;
        let dr_dt = r_scale / (one_minus_t * one_minus_t);
        let (y_star, h_r, res) = match relax_hard(model, r, &y_prev) {
            Ok(v) if v.2 <= 1e-8 => v,
            _ => {
                // Far out in the exponential tail, fall back cleanly to zero-shift if needed.
                let s_tail = model.action(r, &y_prev);
                if s_tail > min_s + 60.0 * hbar {
                    continue;
                }
                relax_hard(model, r, &vec![0.0; m])?
            }
        };
        max_res = max_res.max(res);
        let s_red = model.action(r, &y_star);
        if s_red < min_s {
            min_s = s_red;
            min_r = r;
        }
        // Skip exponentially negligible far-tail nodes before determinant evaluation.
        if s_red > min_s + 80.0 * hbar {
            continue;
        }
        let (mf_r, hf_r) = model.hard_fluct_hess(r, &y_star);
        let ld_r = log_abs_det_sym(&hf_r, mf_r)?;
        let log_det_ratio_half = 0.5 * (ld0 - ld_r);
        let _ = h_r;
        let gamma_h = if include_hard_nlo {
            model.hard_nlo_gamma(r, &y_star)?
        } else {
            0.0
        };
        y_prev = y_star;
        samples.push(Sample {
            r,
            jac_weight: 2.0 * PI * r * dr_dt * wt,
            log_weight_lo: -s_red / hbar + log_det_ratio_half,
            nlo_factor: 1.0 + hbar * gamma_h,
            s_red,
        });
    }

    if samples.is_empty() {
        return Err(SiError::runtime(
            "no valid quadrature samples on relaxed path",
        ));
    }

    // Log-sum-exp shift for overflow-safe integration even below T_c.
    let shift = samples
        .iter()
        .map(|s| s.log_weight_lo)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum_lo = 0.0;
    let mut sum_nlo = 0.0;
    for s in &samples {
        let e = rgsafemath_core::exp_certified(s.log_weight_lo - shift);
        let term = s.jac_weight * e;
        sum_lo += term;
        sum_nlo += term * s.nlo_factor;
        let _ = (s.r, s.s_red);
    }
    if !(sum_lo > 0.0 && sum_lo.is_finite()) {
        return Err(SiError::runtime("non-positive relaxed crossover integral"));
    }
    let log_integral_lo = shift + rgsafemath_core::ln_certified(sum_lo);
    let log_integral_with_hard_nlo = if sum_nlo > 0.0 {
        shift + rgsafemath_core::ln_certified(sum_nlo)
    } else {
        log_integral_lo
    };

    Ok(RelaxedCrossoverResult {
        integral_lo: rgsafemath_core::exp_certified(log_integral_lo),
        integral_with_hard_nlo: rgsafemath_core::exp_certified(log_integral_with_hard_nlo),
        log_integral_lo,
        log_integral_with_hard_nlo,
        min_reduced_action: min_s,
        min_radius: min_r,
        r_scale,
        max_relax_residual: max_res,
    })
}

/// Smooth hard-mode Matsubara factor `Π_{k>=2} ω_k² / (ω_k² − ω_b²)` that
/// remains finite and strictly positive across `T_c` (`β ω_b / 2 = π`).
pub fn hard_matsubara_product_1d(beta: f64, omega_b: f64) -> Result<f64, SiError> {
    if !(beta.is_finite() && beta > 0.0 && omega_b.is_finite() && omega_b > 0.0) {
        return Err(SiError::value("beta and omega_b must be positive"));
    }
    let x = 0.5 * beta * omega_b;
    if x >= 2.0 * PI {
        return Err(SiError::value(
            "hard_matsubara_product_1d requires beta < 2 * beta_c (above k=2 crossover)",
        ));
    }
    let dx = x - PI;
    if dx.abs() < 1e-6 {
        // Exact Taylor expansion of (1 - x^2/pi^2) * x / sin(x) around x = pi:
        // sin(pi + dx) = -sin(dx) = -dx (1 - dx^2/6 + dx^4/120),
        // (1 - (pi+dx)^2/pi^2) * (pi+dx) = -dx (2 + dx/pi) (1 + dx/pi)
        // = -dx (2 + 3 dx/pi + dx^2/pi^2).
        let num = 2.0 + 3.0 * dx / PI + (dx / PI).powi(2);
        let den = 1.0 - dx * dx / 6.0 + dx.powi(4) / 120.0;
        return Ok(num / den);
    }
    Ok((1.0 - (x / PI).powi(2)) * x / rgsafemath_core::sin_certified(x))
}

/// 1D Eckart barrier `V(x) = A / (1 + e^{-αx}) + B / (4 cosh²(αx / 2))`
/// shifted to `x = 0` at the barrier top (`V(0) = V‡ = 1`), formulated in the
/// Matsubara cosine basis `{k = 0, 1, 2, ..., K}` for soft-mode Lyapunov–Schmidt
/// reduction and nonperturbative reduced-action crossover integration.
#[derive(Debug, Clone)]
pub struct EckartSoftModeModel {
    /// Product asymptote `A ∈ [0, 1)` (0 = symmetric Eckart).
    pub asymptote: f64,
    /// Barrier opacity `γ = 2π V‡ / (ħ ω_b)` (in `V‡ = 1, ħ = 1` units, `ω_b = 2π / γ`).
    pub opacity: f64,
    /// Inverse temperature `β`.
    pub beta: f64,
    /// Barrier frequency `ω_b = 2π / γ`.
    pub omega_b: f64,
    /// Shape parameter `α`.
    pub alpha: f64,
    /// Shift `x_top` so that `V'(x_top) = 0`.
    pub x_top: f64,
    /// `B` parameter in the Eckart potential.
    pub b_param: f64,
    /// Number of hard cosine harmonics `k ∈ {0, 2, 3, ..., n_hard}` (`n_hard >= 2` includes `k=0,2`).
    pub hard_harmonics: Vec<usize>,
    /// Number of periodic quadrature points on `[0, β)`.
    pub nq: usize,
}

impl EckartSoftModeModel {
    /// Construct the Eckart soft-mode model (`V‡ = 1, ħ = 1`) at inverse
    /// temperature `beta`, retaining hard cosine harmonics `k = 0` and
    /// `k = 2..=k_max`.
    pub fn new(asymptote: f64, opacity: f64, beta: f64, k_max: usize) -> Result<Self, SiError> {
        if !(asymptote.is_finite()
            && (0.0..1.0).contains(&asymptote)
            && opacity.is_finite()
            && opacity > 0.0
            && beta.is_finite()
            && beta > 0.0
            && k_max >= 2)
        {
            return Err(SiError::value("invalid EckartSoftModeModel parameters"));
        }
        // Standard V‡ = 1 Eckart parametrization (matching uniform_crossover.rs):
        // B = (1 + sqrt(1 - A))^2, V(x) = A / (1 + e^{-α x}) + B / (4 cosh^2(α x / 2)),
        // barrier top at e^{-α x_top} = (B - A) / (B + A), V''(x_top) = -α^2 (B^2 - A^2) / (8 B).
        let s = (1.0 - asymptote).sqrt();
        let b_param = (1.0 + s) * (1.0 + s);
        let omega_b = 2.0 * PI / opacity;
        // At x_top: V''(x_top) = -α² (B² − A²)² / (8 B³) = -ω_b².
        let alpha =
            omega_b * (8.0 * b_param.powi(3)).sqrt() / (b_param * b_param - asymptote * asymptote);
        let x_top =
            -rgsafemath_core::ln_certified((b_param - asymptote) / (b_param + asymptote)) / alpha;

        let mut hard_harmonics = Vec::with_capacity(k_max);
        hard_harmonics.push(0);
        for k in 2..=k_max {
            hard_harmonics.push(k);
        }
        let nq = (4 * k_max + 16).max(32);
        Ok(Self {
            asymptote,
            opacity,
            beta,
            omega_b,
            alpha,
            x_top,
            b_param,
            hard_harmonics,
            nq,
        })
    }

    /// Evaluate `(V(x_top + dx) - 1, V'(x_top + dx), V''(x_top + dx), V'''(x_top + dx), V''''(x_top + dx))`.
    pub fn pot_jet(&self, dx: f64) -> (f64, f64, f64, f64, f64) {
        let z = self.alpha * (self.x_top + dx);
        // σ = 1 / (1 + e^{-z}) = 0.5 * (1 + tanh(z/2)), stable for all z.
        let tail = rgsafemath_core::exp_certified(-z.abs());
        let (major, minor) = (1.0 / (1.0 + tail), tail / (1.0 + tail));
        // (σ, 1 - σ), each without a difference.
        let (sig, q) = if z >= 0.0 {
            (major, minor)
        } else {
            (minor, major)
        };
        let pq = sig * q; // σ(1 - σ) = 1 / (4 cosh^2(z/2))
        let d1 = q - sig; // 1 - 2σ

        // Derivatives of σ w.r.t. z:
        let s1 = pq;
        let s2 = pq * d1;
        let s3 = pq * (1.0 - 6.0 * pq);
        let s4 = pq * d1 * (1.0 - 12.0 * pq);

        // Derivatives of p = σ(1 - σ) w.r.t. z:
        let p0 = pq;
        let p1 = s2;
        let p2 = s3;
        let p3 = s4;
        // d/dz [pq d1 (1 - 12 pq)] = s3(1 - 12 pq) + s2(-12 s2) -> let's use exact polynomial in pq:
        // d(s4)/dz = (1 - 24 pq) s3 - 24 s2^2 ... wait:
        // s4 = pq * d1 * (1 - 12 pq). Using d(pq)/dz = pq*d1 and d(d1)/dz = -2 pq:
        // d(s4)/dz = (pq*d1)*d1*(1 - 12 pq) + pq*(-2 pq)*(1 - 12 pq) + pq*d1*(-12 pq*d1)
        //          = pq * [(1 - 4 pq)(1 - 24 pq) - 2 pq (1 - 12 pq)]
        //          = pq * (1 - 30 pq + 120 pq^2).
        let p4 = pq * (1.0 - 30.0 * pq + 120.0 * pq * pq);

        let a = self.asymptote;
        let b = self.b_param;
        let al = self.alpha;
        let al2 = al * al;
        let al3 = al2 * al;
        let al4 = al2 * al2;

        let v0 = a * sig + b * p0 - 1.0;
        let v1 = al * (a * s1 + b * p1);
        let v2 = al2 * (a * s2 + b * p2);
        let v3 = al3 * (a * s3 + b * p3);
        let v4 = al4 * (a * s4 + b * p4);
        (v0, v1, v2, v3, v4)
    }

    /// Exact Lyapunov–Schmidt reduction of the `k = 1` soft cosine mode against
    /// the hard cosine modes `k ∈ {0, 2, ..., k_max}` at the barrier top.
    pub fn lyapunov_schmidt(&self) -> Result<SoftModeReduction, SiError> {
        let (_, _, v2, v3, v4) = self.pot_jet(0.0);
        // Basis ordering: index 0 is k=1 (soft), indices 1..=m are self.hard_harmonics.
        let m = self.hard_harmonics.len();
        let n = 1 + m;
        let omega1 = 2.0 * PI / self.beta;
        let mut hess = vec![0.0; n * n];
        hess[0] = omega1 * omega1 + v2; // a = ω_1² − ω_b²
        for (idx, &k) in self.hard_harmonics.iter().enumerate() {
            let wk = 2.0 * PI * (k as f64) / self.beta;
            hess[(1 + idx) * n + (1 + idx)] = wk * wk + v2;
        }
        let mut u = vec![0.0; n];
        u[0] = 1.0;
        let mut hard_cols = Vec::with_capacity(m);
        for idx in 0..m {
            let mut col = vec![0.0; n];
            col[1 + idx] = 1.0;
            hard_cols.push(col);
        }
        // Cubic directional derivative S^(3)(phi_1, phi_1, phi_h) = v3 ∫ phi_1^2 phi_h dτ:
        // k = 0 -> v3 / sqrt(beta); k = 2 -> v3 / sqrt(2 beta); k >= 3 -> 0.
        let mut cubic_uu = vec![0.0; n];
        for (idx, &k) in self.hard_harmonics.iter().enumerate() {
            if k == 0 {
                cubic_uu[1 + idx] = v3 / self.beta.sqrt();
            } else if k == 2 {
                cubic_uu[1 + idx] = v3 * FRAC_1_SQRT_2 / self.beta.sqrt();
            }
        }
        let quartic_uuuu = 1.5 * v4 / self.beta;
        lyapunov_schmidt_quartic(&hess, n, &u, &hard_cols, &cubic_uu, quartic_uuuu)
    }

    fn basis_val(&self, k: usize, theta: f64) -> f64 {
        if k == 0 {
            1.0 / self.beta.sqrt()
        } else {
            (2.0 / self.beta).sqrt() * rgsafemath_core::cos_certified((k as f64) * theta)
        }
    }

    /// Eckart (1930) transmission probability `T(E)`, zero up to the asymptote:
    /// `sinh(2πa₁) sinh(2πa₂) / (sinh²(π(a₁ + a₂)) + cosh²(πd))` with
    /// `a₁ = √(2E)/α`, `a₂ = √(2(E − A))/α` and `4d² = 8B/α² − 1`. For `d² < 0`
    /// the last term is `cos²(π|d|)`, small when `8B/α²` is. This form keeps the
    /// digits that the ratio of sums of `cosh` loses for small arguments.
    fn transmission(&self, e: f64) -> f64 {
        let a = self.asymptote;
        let al = self.alpha;
        if e <= a {
            return 0.0;
        }
        let depth = 8.0 * self.b_param / (al * al);
        let a1 = 2.0 * PI * (2.0 * e).sqrt() / al;
        let a2 = 2.0 * PI * (2.0 * (e - a)).sqrt() / al;
        let p = a1 + a2;
        let t = if p > 40.0 {
            // Numerator and denominator over `¼ e^p`, which can overflow.
            let num = expm1_certified(-2.0 * a1) * expm1_certified(-2.0 * a2);
            let barrier = if depth >= 1.0 {
                let d_arg = PI * (depth - 1.0).sqrt();
                rgsafemath_core::exp_certified(d_arg - p)
                    + rgsafemath_core::exp_certified(-(p + d_arg))
            } else {
                2.0 * rgsafemath_core::exp_certified(-p)
                    * rgsafemath_core::cos_certified(PI * (1.0 - depth).sqrt())
            };
            num / (1.0 + rgsafemath_core::exp_certified(-2.0 * p) + barrier)
        } else {
            let barrier = if depth >= 1.0 {
                rgsafemath_core::cosh_certified(0.5 * PI * (depth - 1.0).sqrt())
            } else {
                // cos(½π√(1 − x)) = sin(½π (1 − √(1 − x)))
                rgsafemath_core::sin_certified(0.5 * PI * depth / (1.0 + (1.0 - depth).sqrt()))
            };
            rgsafemath_core::sinh_certified(a1) * rgsafemath_core::sinh_certified(a2)
                / (rgsafemath_core::sinh_certified(0.5 * p).powi(2) + barrier * barrier)
        };
        t.clamp(0.0, 1.0)
    }

    /// Exact quantum tunneling factor `κ_exact(β) = β ∫_A^∞ e^{-β(E-1)} T(E) dE`
    /// from the closed-form Eckart (1930) transmission probability `T(E)`.
    pub fn exact_quantum_kappa(&self) -> Result<f64, SiError> {
        let rule = gauss_legendre(96)?;
        let a = self.asymptote;
        let transmission = |e: f64| self.transmission(e);
        // Split integral at E = 1 (barrier top): [A, 1] and [1, inf) via E = 1 + u / beta.
        let mut integral = 0.0;
        let span = 1.0 - a;
        for (&u, &w) in rule.phi.iter().zip(&rule.weight) {
            let e = a + span * u;
            integral += w
                * span
                * self.beta
                * rgsafemath_core::exp_certified(-self.beta * (e - 1.0))
                * transmission(e);
        }
        // [1, inf): substitute E = 1 + t / beta, t = u / (1 - u).
        for (&u, &w) in rule.phi.iter().zip(&rule.weight) {
            let om = 1.0 - u;
            let t = u / om;
            let dt = 1.0 / (om * om);
            if t > 80.0 {
                continue;
            }
            let e = 1.0 + t / self.beta;
            integral += w * dt * rgsafemath_core::exp_certified(-t) * transmission(e);
        }
        Ok(integral)
    }

    /// Evaluate the uniform tunneling factor `κ` from:
    /// 1. Bare quartic `erfcx` (without Lyapunov–Schmidt hard relaxation),
    /// 2. Lyapunov–Schmidt `Q_eff` `erfcx` integral,
    /// 3. Nonperturbative relaxed reduced action integral (LO and with hard-mode NLO).
    pub fn crossover_rates(&self, n_quad: usize) -> Result<EckartCrossoverRates, SiError> {
        let ls = self.lyapunov_schmidt()?;
        let hard_prod = hard_matsubara_product_1d(self.beta, self.omega_b)?;
        let omega1_sq = (2.0 * PI / self.beta).powi(2);
        let prefactor = hard_prod * omega1_sq / (2.0 * PI);

        let bare_b = ls.bare_quartic / 6.0;
        let erfcx_bare = crossover_pair_integral(ls.soft_curvature, bare_b, 1.0)?;
        let erfcx_ls = crossover_pair_integral(ls.soft_curvature, ls.quartic_b, 1.0)?;
        let relaxed = relaxed_reduced_action_integral(
            self,
            1.0,
            ls.quartic_b,
            ls.soft_curvature,
            n_quad,
            true,
        )?;

        Ok(EckartCrossoverRates {
            beta: self.beta,
            beta_over_beta_c: self.beta * self.omega_b / (2.0 * PI),
            reduction: ls,
            kappa_erfcx_bare: prefactor * erfcx_bare.integral,
            kappa_erfcx_ls: prefactor * erfcx_ls.integral,
            kappa_relaxed_lo: rgsafemath_core::exp_certified(
                rgsafemath_core::ln_certified(prefactor) + relaxed.log_integral_lo,
            ),
            kappa_relaxed_hard_nlo: rgsafemath_core::exp_certified(
                rgsafemath_core::ln_certified(prefactor) + relaxed.log_integral_with_hard_nlo,
            ),
            z_ls: erfcx_ls.z,
            max_relax_residual: relaxed.max_relax_residual,
        })
    }
}

/// Summary of soft-mode crossover tunneling factors for an Eckart barrier.
#[derive(Debug, Clone)]
pub struct EckartCrossoverRates {
    pub beta: f64,
    pub beta_over_beta_c: f64,
    pub reduction: SoftModeReduction,
    pub kappa_erfcx_bare: f64,
    pub kappa_erfcx_ls: f64,
    pub kappa_relaxed_lo: f64,
    pub kappa_relaxed_hard_nlo: f64,
    pub z_ls: f64,
    pub max_relax_residual: f64,
}

impl SoftHardAction for EckartSoftModeModel {
    fn n_hard(&self) -> usize {
        self.hard_harmonics.len()
    }

    fn action(&self, r: f64, y: &[f64]) -> f64 {
        let omega1 = 2.0 * PI / self.beta;
        let mut kin = 0.5 * omega1 * omega1 * r * r;
        for (idx, &k) in self.hard_harmonics.iter().enumerate() {
            let wk = 2.0 * PI * (k as f64) / self.beta;
            kin += 0.5 * wk * wk * y[idx] * y[idx];
        }
        let dt = self.beta / (self.nq as f64);
        let mut pot = 0.0;
        for t in 0..self.nq {
            let theta = 2.0 * PI * (t as f64) / (self.nq as f64);
            let mut dx = r * self.basis_val(1, theta);
            for (idx, &k) in self.hard_harmonics.iter().enumerate() {
                dx += y[idx] * self.basis_val(k, theta);
            }
            let (v0, _, _, _, _) = self.pot_jet(dx);
            pot += dt * v0;
        }
        kin + pot
    }

    fn hard_grad(&self, r: f64, y: &[f64]) -> Vec<f64> {
        let m = self.hard_harmonics.len();
        let mut g = vec![0.0; m];
        for (idx, &k) in self.hard_harmonics.iter().enumerate() {
            let wk = 2.0 * PI * (k as f64) / self.beta;
            g[idx] = wk * wk * y[idx];
        }
        let dt = self.beta / (self.nq as f64);
        for t in 0..self.nq {
            let theta = 2.0 * PI * (t as f64) / (self.nq as f64);
            let mut dx = r * self.basis_val(1, theta);
            for (idx, &k) in self.hard_harmonics.iter().enumerate() {
                dx += y[idx] * self.basis_val(k, theta);
            }
            let (_, v1, _, _, _) = self.pot_jet(dx);
            for (idx, &k) in self.hard_harmonics.iter().enumerate() {
                g[idx] += dt * v1 * self.basis_val(k, theta);
            }
        }
        g
    }

    fn hard_hess(&self, r: f64, y: &[f64]) -> Vec<f64> {
        let m = self.hard_harmonics.len();
        let mut h = vec![0.0; m * m];
        for (idx, &k) in self.hard_harmonics.iter().enumerate() {
            let wk = 2.0 * PI * (k as f64) / self.beta;
            h[idx * m + idx] = wk * wk;
        }
        let dt = self.beta / (self.nq as f64);
        let mut phi = vec![0.0; m];
        for t in 0..self.nq {
            let theta = 2.0 * PI * (t as f64) / (self.nq as f64);
            let mut dx = r * self.basis_val(1, theta);
            for (idx, &k) in self.hard_harmonics.iter().enumerate() {
                let p = self.basis_val(k, theta);
                phi[idx] = p;
                dx += y[idx] * p;
            }
            let (_, _, v2, _, _) = self.pot_jet(dx);
            for a in 0..m {
                let w = dt * v2 * phi[a];
                for b in 0..=a {
                    let val = w * phi[b];
                    h[a * m + b] += val;
                    if a != b {
                        h[b * m + a] += val;
                    }
                }
            }
        }
        h
    }

    fn hard_fluct_hess(&self, r: f64, y: &[f64]) -> (usize, Vec<f64>) {
        // Keep BOTH the cosine and sine hard harmonics (k >= 2) for the full
        // periodic fluctuation determinant ratio |det H_{h,+}(0) / det H_{h,+}(r)|^{1/2}.
        // The sine sector has y_sin*(r) = 0 by time-reversal symmetry of the even
        // cosine orbit, and its block Hessian is strictly positive for beta < 2*beta_c.
        let pos_ks: Vec<usize> = self
            .hard_harmonics
            .iter()
            .copied()
            .filter(|&k| k >= 2)
            .collect();
        let mp = pos_ks.len();
        let m_tot = 2 * mp;
        let mut h_tot = vec![0.0; m_tot * m_tot];
        // Diagonal kinetic terms for cosine (0..mp) and sine (mp..2*mp).
        for (idx, &k) in pos_ks.iter().enumerate() {
            let wk2 = (2.0 * PI * (k as f64) / self.beta).powi(2);
            h_tot[idx * m_tot + idx] = wk2;
            h_tot[(mp + idx) * m_tot + (mp + idx)] = wk2;
        }
        let dt = self.beta / (self.nq as f64);
        let mut phi_c = vec![0.0; mp];
        let mut phi_s = vec![0.0; mp];
        let norm = (2.0 / self.beta).sqrt();
        for t in 0..self.nq {
            let theta = 2.0 * PI * (t as f64) / (self.nq as f64);
            let mut dx = r * self.basis_val(1, theta);
            for (idx, &k) in self.hard_harmonics.iter().enumerate() {
                dx += y[idx] * self.basis_val(k, theta);
            }
            let (_, _, v2, _, _) = self.pot_jet(dx);
            for (idx, &k) in pos_ks.iter().enumerate() {
                let ang = (k as f64) * theta;
                phi_c[idx] = norm * rgsafemath_core::cos_certified(ang);
                phi_s[idx] = norm * rgsafemath_core::sin_certified(ang);
            }
            for a in 0..mp {
                let wc = dt * v2 * phi_c[a];
                let ws = dt * v2 * phi_s[a];
                for b in 0..=a {
                    let vc = wc * phi_c[b];
                    let vs = ws * phi_s[b];
                    h_tot[a * m_tot + b] += vc;
                    h_tot[(mp + a) * m_tot + (mp + b)] += vs;
                    if a != b {
                        h_tot[b * m_tot + a] += vc;
                        h_tot[(mp + b) * m_tot + (mp + a)] += vs;
                    }
                }
            }
        }
        (m_tot, h_tot)
    }

    fn hard_nlo_gamma(&self, r: f64, y: &[f64]) -> Result<f64, SiError> {
        // Carry only the strictly positive hard modes (k >= 2) in the hard-mode
        // NLO jet; k = 0 is the unstable barrier translation mode handled along
        // the imaginary contour. For k >= 2 (small m <= 4), evaluate exact LogJet::nlo.
        let pos_indices: Vec<usize> = self
            .hard_harmonics
            .iter()
            .enumerate()
            .filter(|&(_, &k)| k >= 2)
            .map(|(idx, _)| idx)
            .collect();
        let mp = pos_indices.len();
        if mp == 0 {
            return Ok(0.0);
        }
        let full_h = self.hard_hess(r, y);
        let m = self.hard_harmonics.len();
        let mut h_pos = vec![0.0; mp * mp];
        for (ia, &a) in pos_indices.iter().enumerate() {
            for (ib, &b) in pos_indices.iter().enumerate() {
                h_pos[ia * mp + ib] = full_h[a * m + b];
            }
        }
        // Only apply NLO on strictly positive definite hard subblock.
        let ev = linalg::eigvalsh(&h_pos, mp)?;
        if ev.iter().any(|&lam| !lam.is_finite() || lam <= 1e-8) {
            return Ok(0.0);
        }
        let mut jet = LogJet::zeros(mp);
        let dt = self.beta / (self.nq as f64);
        let mut phi = vec![0.0; mp];
        for t in 0..self.nq {
            let theta = 2.0 * PI * (t as f64) / (self.nq as f64);
            let mut dx = r * self.basis_val(1, theta);
            for (idx, &k) in self.hard_harmonics.iter().enumerate() {
                dx += y[idx] * self.basis_val(k, theta);
            }
            for (ia, &a) in pos_indices.iter().enumerate() {
                phi[ia] = self.basis_val(self.hard_harmonics[a], theta);
            }
            let (_, _, _, v3, v4) = self.pot_jet(dx);
            // exp(-S) carries P_3 = -S^(3) and Q_4 = -S^(4).
            for a in 0..mp {
                for b in 0..mp {
                    for c in 0..mp {
                        let p3 = -dt * v3 * phi[a] * phi[b] * phi[c];
                        let idx3 = (a * mp + b) * mp + c;
                        jet.p[3][idx3] += p3;
                        for d_idx in 0..mp {
                            jet.q[4][idx3 * mp + d_idx] +=
                                -dt * v4 * phi[a] * phi[b] * phi[c] * phi[d_idx];
                        }
                    }
                }
            }
        }
        let gamma_r = jet.nlo(&h_pos)?;
        // Subtract the saddle-point hard NLO so the factor normalizes to 1 at high T.
        if r == 0.0 {
            return Ok(0.0);
        }
        let gamma_0 = {
            let mut jet0 = LogJet::zeros(mp);
            let mut h0 = vec![0.0; mp * mp];
            let full_h0 = self.hard_hess(0.0, &vec![0.0; m]);
            for (ia, &a) in pos_indices.iter().enumerate() {
                for (ib, &b) in pos_indices.iter().enumerate() {
                    h0[ia * mp + ib] = full_h0[a * m + b];
                }
            }
            let (_, _, _, v3_0, v4_0) = self.pot_jet(0.0);
            for t in 0..self.nq {
                let theta = 2.0 * PI * (t as f64) / (self.nq as f64);
                for (ia, &a) in pos_indices.iter().enumerate() {
                    phi[ia] = self.basis_val(self.hard_harmonics[a], theta);
                }
                for a in 0..mp {
                    for b in 0..mp {
                        for c in 0..mp {
                            let idx3 = (a * mp + b) * mp + c;
                            jet0.p[3][idx3] += -dt * v3_0 * phi[a] * phi[b] * phi[c];
                            for d_idx in 0..mp {
                                jet0.q[4][idx3 * mp + d_idx] +=
                                    -dt * v4_0 * phi[a] * phi[b] * phi[c] * phi[d_idx];
                            }
                        }
                    }
                }
            }
            jet0.nlo(&h0)?
        };
        Ok(gamma_r - gamma_0)
    }
}

/// Multidimensional coupled saddle benchmark: Eckart reaction coordinate `x`
/// coupled to `n_perp` perpendicular anharmonic oscillators `q_α` via
/// `V(x, q) = V_eckart(x) + Σ_α [½ ω_α² q_α² + c_{3,α} x² q_α + ½ c_{4,α} x² q_α²]`.
///
/// Demonstrates how perpendicular anharmonic coupling shifts the soft-mode
/// effective quartic `Q_eff[u⁴] = Q[u⁴] − 3 C_h[u,u]ᵀ H_h⁻¹ C_h[u,u]` relative
/// to the bare reaction-mode quartic, and verifies exact agreement with
/// [`LogJet::eliminate`].
#[derive(Debug, Clone)]
pub struct CoupledSaddleSoftMode {
    pub eckart: EckartSoftModeModel,
    pub omega_perp: Vec<f64>,
    pub c3_perp: Vec<f64>,
    pub c4_perp: Vec<f64>,
}

impl CoupledSaddleSoftMode {
    /// Compute the exact Lyapunov–Schmidt reduction of the `k = 1` reaction mode
    /// eliminating both the hard longitudinal harmonics (`k = 0, 2`) AND the
    /// coupled perpendicular harmonics (`k = 0, 2` for each perpendicular mode).
    pub fn lyapunov_schmidt(&self) -> Result<SoftModeReduction, SiError> {
        let (_, _, v2, v3, v4) = self.eckart.pot_jet(0.0);
        let n_perp = self.omega_perp.len();
        if self.c3_perp.len() != n_perp || self.c4_perp.len() != n_perp {
            return Err(SiError::value("perpendicular coupling lengths must match"));
        }
        // Modes:
        //   0             : soft reaction k = 1
        //   1             : hard reaction k = 0
        //   2             : hard reaction k = 2
        //   3 + 2*a       : hard perp mode a, k = 0
        //   3 + 2*a + 1   : hard perp mode a, k = 2
        let m = 2 + 2 * n_perp;
        let n = 1 + m;
        let beta = self.eckart.beta;
        let w1 = 2.0 * PI / beta;
        let w2 = 4.0 * PI / beta;

        let mut hess = vec![0.0; n * n];
        hess[0] = w1 * w1 + v2;
        hess[n + 1] = v2;
        hess[2 * n + 2] = w2 * w2 + v2;
        for (a, &wp) in self.omega_perp.iter().enumerate() {
            let wp2 = wp * wp;
            let i0 = 3 + 2 * a;
            let i2 = 4 + 2 * a;
            hess[i0 * n + i0] = wp2;
            hess[i2 * n + i2] = w2 * w2 + wp2;
        }

        let mut u = vec![0.0; n];
        u[0] = 1.0;
        let mut hard_cols = Vec::with_capacity(m);
        for idx in 0..m {
            let mut col = vec![0.0; n];
            col[1 + idx] = 1.0;
            hard_cols.push(col);
        }

        // Cubic directional derivatives S^(3)(phi_{x,1}, phi_{x,1}, phi_h):
        // For c_3 x^2 q_a, ∂^3 V / (∂x^2 ∂q_a) = 2 c_{3,a}.
        let mut cubic_uu = vec![0.0; n];
        cubic_uu[1] = v3 / beta.sqrt();
        cubic_uu[2] = v3 * FRAC_1_SQRT_2 / beta.sqrt();
        for a in 0..n_perp {
            let g3 = 2.0 * self.c3_perp[a];
            cubic_uu[3 + 2 * a] = g3 / beta.sqrt();
            cubic_uu[4 + 2 * a] = g3 * FRAC_1_SQRT_2 / beta.sqrt();
        }
        let quartic_uuuu = 1.5 * v4 / beta;
        lyapunov_schmidt_quartic(&hess, n, &u, &hard_cols, &cubic_uu, quartic_uuuu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_radial(a: f64, b: f64, hbar: f64) -> f64 {
        // π ∫_0^∞ exp[−(a v/2 + b v²/4)/ħ] dv by Simpson's rule on a long
        // grid; the integrand is smooth and decays like exp(−b v²/4ħ).
        let vmax = (a.abs() / b) * 4. + 40. * (hbar / b).sqrt() + 1.;
        let n = 400_000;
        let h = vmax / n as f64;
        let mut s = 0.;
        for i in 0..=n {
            let v = i as f64 * h;
            let w = if i == 0 || i == n {
                1.
            } else if i % 2 == 1 {
                4.
            } else {
                2.
            };
            s += w * (-(a * v / 2. + b * v * v / 4.) / hbar).exp();
        }
        PI * s * h / 3.
    }

    #[test]
    fn eckart_transmission_keeps_its_digits_near_the_threshold() {
        // Energies `2^n` above the asymptote; the values are from mpmath.
        for (asymptote, opacity, n, want) in [
            (0.0, 0.1, -20, 0.0009384521683414598),
            (0.0, 12.0, -34, 1.5560341633776857e-18),
            (0.5, 80.0, -40, 2.178786782112982e-33),
        ] {
            let model = EckartSoftModeModel::new(asymptote, opacity, 1.0, 2).unwrap();
            let got = model.transmission(asymptote + f64::powi(2.0, n));
            assert!(
                (got / want - 1.0).abs() < 1e-13,
                "{opacity}: {got:e} vs {want:e}"
            );
        }
    }

    #[test]
    fn the_eckart_slope_keeps_its_digits_far_from_the_barrier() {
        // `V'` at `α x = ±30` for `A = 0`, from mpmath.
        let model = EckartSoftModeModel::new(0.0, 12.0, 1.0, 2).unwrap();
        for side in [1.0, -1.0] {
            let slope = model.pot_jet(side * 30.0 / model.alpha).1;
            let want = -side * 2.771_654_895_330_885_6e-13;
            assert!((slope / want - 1.0).abs() < 1e-13, "{slope:e} vs {want:e}");
        }
    }

    #[test]
    fn the_radial_integral_matches_quadrature_through_the_crossover() {
        for (a, b, hbar) in [
            (2.0, 0.5, 0.1),
            (0.0, 0.5, 0.1),
            (-0.4, 0.5, 0.1),
            (0.3, 3.0, 0.02),
        ] {
            let got = ln_radial_quartic(a, b, hbar).unwrap();
            let want = quad_radial(a, b, hbar).ln();
            assert!((got - want).abs() < 1e-9, "{a} {b} {hbar}: {got} {want}");
        }
        // Deep on the stable side it is the Gaussian 2πħ/a.
        let g = ln_radial_quartic(50.0, 0.5, 0.01).unwrap();
        assert!((g - (2. * PI * 0.01 / 50.0).ln()).abs() < 1e-3);
    }

    #[test]
    fn ln_erfcx_is_continuous_across_its_branches() {
        for z in [-3.0, -0.5, 0.0, 0.5, 10.0, 26.4, 26.5, 1e3] {
            let v = ln_erfcx(z).unwrap();
            assert!(v.is_finite());
            if z.abs() < 20. {
                let direct = (z * z).exp() * libm::erfc(z);
                assert!((v - direct.ln()).abs() < 1e-12, "{z}");
            }
        }
        let lo = ln_erfcx(25.0 - 1e-9).unwrap();
        let hi = ln_erfcx(25.0 + 1e-9).unwrap();
        assert!((lo - hi).abs() < 1e-8);
    }

    #[test]
    fn relaxing_the_hard_modes_lowers_the_quartic() {
        // S(u, y) = ½ yᵀHy + ½ u² cᵀy + q u⁴/24: minimizing over y leaves
        // q u⁴/24 − u⁴ cᵀH⁻¹c/8 exactly.
        let h = [2.0, 0.3, 0.3, 1.0];
        let c = [0.7, -0.4];
        let q = 1.3;
        let eff = effective_quartic(q, &c, &h).unwrap();
        let x = linalg::solve(&h, 2, &c).unwrap();
        let relaxed = q / 24. - (c[0] * x[0] + c[1] * x[1]) / 8.;
        assert!((eff / 24. - relaxed).abs() < 1e-14);
        assert!(effective_quartic(q, &c, &[1.0, 0.0, 0.0, -1.0]).is_err());
    }

    #[test]
    fn erfcx_matches_quadrature_and_asymptotics() {
        // Check erfcx(x) = (2/sqrt(pi)) ∫_0^∞ exp(-t^2 - 2 x t) dt via Gauss-Legendre
        // on t = u / (1 - u) for positive x, and reflection for negative x.
        let rule = gauss_legendre(96).unwrap();
        for x in [0.0, 0.1, 0.45, 0.5, 1.2, 3.9, 4.1, 10.0, 26.0, 30.0, 200.0] {
            let got = erfcx(x);
            if x <= 30.0 {
                let scale = 1.0 / (1.0 + x);
                let mut quad = 0.0;
                for (&u, &w) in rule.phi.iter().zip(&rule.weight) {
                    let t = scale * u / (1.0 - u);
                    let dt = scale / ((1.0 - u) * (1.0 - u));
                    quad += w * dt * (-(t * t + 2.0 * x * t)).exp();
                }
                quad *= 2.0 / SQRT_PI;
                let rel = (got - quad).abs() / quad.abs().max(1e-30);
                assert!(rel < 1e-13, "x={x}: got={got}, quad={quad}, rel={rel}");
            } else {
                let asymp = (1.0 - 0.5 / (x * x) + 0.75 / x.powi(4)) / (SQRT_PI * x);
                let rel = (got - asymp).abs() / asymp;
                assert!(rel < 1e-12, "x={x}: got={got}, asymp={asymp}, rel={rel}");
            }
        }
        // Negative x: reflection identity and overflow-safe ln_erfcx.
        for x in [-0.5, -2.5, -10.0] {
            let got = erfcx(x);
            let want = 2.0 * (x * x).exp() - erfcx(-x);
            assert!((got - want).abs() <= 1e-14 * want.abs());
            assert!((ln_erfcx(x).unwrap() - got.ln()).abs() <= 1e-13);
        }
        // Deep negative x where exp(x^2) overflows f64: ln_erfcx stays finite and exact.
        let deep = ln_erfcx(-100.0).unwrap();
        assert!(deep.is_finite());
        assert!((deep - (10000.0 + std::f64::consts::LN_2)).abs() < 1e-12);
    }

    #[test]
    fn crossover_pair_integral_matches_direct_2d_quadrature_and_limits() {
        let rule = gauss_legendre(128).unwrap();
        let hbar = 0.7;
        let b = 1.3;
        for a in [-3.5, -1.0, 0.0, 0.8, 4.0] {
            let res = crossover_pair_integral(a, b, hbar).unwrap();
            let scale = (hbar / b)
                .powf(0.25)
                .max(if a < 0.0 { (-a / b).sqrt() } else { 0.0 });
            let mut quad = 0.0;
            for (&t, &w) in rule.phi.iter().zip(&rule.weight) {
                let r = scale * t / (1.0 - t);
                let dr = scale / ((1.0 - t) * (1.0 - t));
                let s = 0.5 * a * r * r + 0.25 * b * r.powi(4);
                quad += 2.0 * PI * r * dr * w * (-s / hbar).exp();
            }
            let rel = (res.integral - quad).abs() / quad;
            assert!(
                rel < 1e-12,
                "a={a}: got={}, quad={quad}, rel={rel}",
                res.integral
            );
            assert!((res.log_integral - res.integral.ln()).abs() < 1e-13);
        }
        // High-T Gaussian limit: gaussian_ratio -> 1.
        let hi = crossover_pair_integral(50.0, 1.0, 0.5).unwrap();
        assert!((hi.gaussian_ratio.unwrap() - 1.0).abs() < 1e-3);
        // Deep-T instanton limit: instanton_ratio -> 1.
        let lo = crossover_pair_integral(-20.0, 1.0, 0.5).unwrap();
        assert!((lo.instanton_ratio.unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn lyapunov_schmidt_matches_log_jet_hard_block_elimination() {
        // Random 4D model with soft mode 0 and hard modes 1, 2, 3.
        let n = 4usize;
        let hess = vec![
            0.15, 0.0, 0.0, 0.0, //
            0.0, -1.2, 0.25, -0.1, //
            0.0, 0.25, 2.8, 0.3, //
            0.0, -0.1, 0.3, 4.1, //
        ];
        let u = vec![1.0, 0.0, 0.0, 0.0];
        let hard_cols = vec![
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        let c_uu = vec![0.0, 0.7, -0.45, 1.1];
        let q_uuuu = 3.6;

        let ls = lyapunov_schmidt_quartic(&hess, n, &u, &hard_cols, &c_uu, q_uuuu).unwrap();
        assert_eq!(ls.hard_negative, 1);

        // Build full symmetric cubic/quartic tensors carrying only S^(3)(u,u,h) and S^(4)(u,u,u,u).
        let mut cubic = vec![0.0; n * n * n];
        for h in 1..n {
            let v = c_uu[h];
            cubic[h] = v; // (0, 0, h)
            cubic[h * n] = v; // (0, h, 0)
            cubic[h * n * n] = v; // (h, 0, 0)
        }
        let mut quartic = vec![0.0; n * n * n * n];
        quartic[0] = q_uuuu;

        let q_eff_jet = lyapunov_schmidt_via_log_jet(&hess, n, &cubic, &quartic).unwrap();
        assert!(
            (ls.effective_quartic - q_eff_jet).abs() < 1e-12,
            "LS={} vs LogJet={}",
            ls.effective_quartic,
            q_eff_jet
        );
    }

    #[test]
    fn eckart_lyapunov_schmidt_matches_analytic_action_opening_and_crosses_tc_smoothly() {
        // Symmetric Eckart (A = 0, γ = 12): Q_eff gives exact bounce opening -a^2/(4b) = -V0 β_c (Δβ/β_c)^2.
        let gamma = 12.0;
        let omega_b = 2.0 * PI / gamma;
        let beta_c = gamma; // since β_c = 2π / ω_b = γ

        let sym = EckartSoftModeModel::new(0.0, gamma, beta_c, 4).unwrap();
        let ls_sym = sym.lyapunov_schmidt().unwrap();
        assert!(ls_sym.soft_curvature.abs() < 1e-13);
        // At β_c for symmetric Eckart: b = Q_eff / 6 = 2 ω_b^2 α^2 / β_c = ω_b^4 / (β_c V‡)
        // since ω_b^2 = 2 α^2 V‡ -> α^2 = ω_b^2 / 2 -> 2 ω_b^2 α^2 = ω_b^4.
        let want_b = omega_b.powi(4) / beta_c;
        assert!(
            (ls_sym.quartic_b - want_b).abs() < 1e-13 * want_b,
            "got={} want={want_b}",
            ls_sym.quartic_b
        );

        // Asymmetric Eckart (A = 0.5, γ = 12): bare quartic differs from LS effective quartic!
        let asym = EckartSoftModeModel::new(0.5, gamma, beta_c, 4).unwrap();
        let ls_asym = asym.lyapunov_schmidt().unwrap();
        assert!(
            ls_asym.cubic_shift.abs() > 1e-4,
            "asymmetric barrier must have nonzero cubic shift"
        );
        // Exact analytical shift at β_c: (5 v_3^2) / (2 ω_b^2 β_c).
        let (_, _, _, v3, _) = asym.pot_jet(0.0);
        let want_shift = 2.5 * v3 * v3 / (omega_b * omega_b * beta_c);
        assert!(
            (ls_asym.cubic_shift - want_shift).abs() < 1e-13 * want_shift.abs(),
            "shift={} want={want_shift}",
            ls_asym.cubic_shift
        );

        // Check smooth crossover across T_c (β/β_c ∈ [0.6, 1.4]) against exact quantum Eckart κ!
        for ratio in [0.6, 0.8, 1.0, 1.2, 1.4] {
            let beta = ratio * beta_c;
            let model = EckartSoftModeModel::new(0.0, gamma, beta, 4).unwrap();
            let rates = model.crossover_rates(64).unwrap();
            let exact = model.exact_quantum_kappa().unwrap();
            let rel_ls = (rates.kappa_erfcx_ls - exact).abs() / exact;
            let rel_rel = (rates.kappa_relaxed_lo - exact).abs() / exact;
            assert!(
                rel_ls < 0.15,
                "ratio={ratio}: erfcx_ls={} exact={exact} rel={rel_ls}",
                rates.kappa_erfcx_ls
            );
            assert!(
                rel_rel < 0.08,
                "ratio={ratio}: relaxed_lo={} exact={exact} rel={rel_rel}",
                rates.kappa_relaxed_lo
            );
            assert!(rates.max_relax_residual < 1e-10);
        }
    }

    #[test]
    fn coupled_saddle_perpendicular_anharmonicity_shifts_effective_quartic() {
        let gamma = 12.0;
        let eckart = EckartSoftModeModel::new(0.25, gamma, gamma, 3).unwrap();
        let uncoupled = CoupledSaddleSoftMode {
            eckart: eckart.clone(),
            omega_perp: vec![1.8, 3.2],
            c3_perp: vec![0.0, 0.0],
            c4_perp: vec![0.0, 0.0],
        };
        let coupled = CoupledSaddleSoftMode {
            eckart,
            omega_perp: vec![1.8, 3.2],
            c3_perp: vec![0.12, -0.08],
            c4_perp: vec![0.05, 0.02],
        };
        let r0 = uncoupled.lyapunov_schmidt().unwrap();
        let r1 = coupled.lyapunov_schmidt().unwrap();
        // Positive-definite perpendicular hard modes always soften Q_eff (negative shift).
        assert!(r1.effective_quartic < r0.effective_quartic);
        assert!(r1.effective_quartic > 0.0);
        assert_eq!(r1.hard_negative, 1); // Only longitudinal k = 0 is negative.
    }
}
