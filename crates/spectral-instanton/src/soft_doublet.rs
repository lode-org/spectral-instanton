//! A symmetry-protected soft doublet integrated whole, with the hard modes
//! eliminated first.
//!
//! An orbit whose spatial stabilizer is `C3v` carries fluctuation modes in
//! the irreducible representations `A1`, `A2` and `E`. A Hessian that
//! commutes with the group is `λ I₂` on a copy of `E`, and an invariant
//! quadratic form cannot couple `E` to `A1`, so no harmonic treatment lifts
//! a soft `E` doublet or mixes it with the unstable mode. On a fixed gauge
//! slice write `q = q₀ + v(z) + y`, `z ∈ R²` in `E` and `y` in the hard
//! complement with signed invertible Hessian `D`. Hard stationarity gives
//! `y(z) = −½ D⁻¹ T[v,v] + O(|z|³)` and the reduced action
//!
//! ```text
//! ΔS = λ r²/2 + T[v,v,v]/6 + (Q₄[v⁴] − 3 ⟨T[v,v], D⁻¹ T[v,v]⟩)/24 + O(r⁵),
//! ```
//!
//! with the signed solve `D⁻¹`, not `|D|⁻¹`. The `C3v` invariants through
//! fourth degree are `r²` and `r³ cos 3θ`, so
//!
//! ```text
//! U(r, θ) = λ r²/2 + γ r³ cos 3θ + κ r⁴,
//! ∫ exp(−U/ħ) d²z = 2π ∫₀^∞ r exp[−(λ r²/2 + κ r⁴)/ħ] I₀(|γ| r³/ħ) dr,
//! ```
//!
//! finite at `λ = 0` for `κ > 0` without a floor ([`C3vDoubletJet`]).
//!
//! A Gaussian uncertainty `λ ~ N(μ, σ²)` shared by `p` replicas adds
//! `σ² (Σ rᵢ²)² / (8ħ²)` to the exponent, so the `p`-th moment of the carrier
//! is finite when `σ² < 8κħ/p` and diverges when the inequality is reversed
//! ([`curvature_moment_is_coercive`], [`C3vDoubletJet::curvature_moments`]).
//!
//! The module also holds the pieces that the hard elimination needs off the
//! centre: the two-sided value bracket of a strongly convex-concave action
//! ([`signed_value_bracket`]), the one-gradient signed completion with a
//! frozen centre inverse ([`frozen_signed_completion`]), the interpolation
//! bound of `ln|det D|` along a chart ([`logdet_interpolation_bound`]), the
//! nearest symmetric Hessian obeying the rigid-motion Ward identity
//! ([`ward_hessian`]), the proper or improper rotation that maps a permuted
//! ring onto itself ([`procrustes_rotation`]), and the explained variance of
//! a second derivative measured by one odd pair of gradients
//! ([`paired_gradient_curvature_gain`]).
//!
//! References: N. Berglund and B. Gentz, Markov Process. Relat. Fields 16,
//! 549 (2010), arXiv:0807.1681, for nonquadratic saddle prefactors;
//! J. Espinosa-García and J. C. Corchado, J. Chem. Phys. 130, 184314 (2009),
//! for the H + CH4 surface on which the doublet was found.

use crate::quad::gauss_legendre_rule;
use crate::soft_mode::erfcx;
use crate::{linalg, SiError};
use std::f64::consts::PI;

/// `exp(−|x|) I₀(x)`, the exponentially scaled modified Bessel function.
///
/// The ascending series below `|x| = 15` and the asymptotic series above,
/// whose smallest term there is under `1e-13` of the sum.
pub fn i0e(x: f64) -> f64 {
    let x = x.abs();
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 15.0 {
        let q = 0.25 * x * x;
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..200 {
            let kf = k as f64;
            term *= q / (kf * kf);
            sum += term;
            if term < 1e-17 * sum {
                break;
            }
        }
        sum * rgsafemath_core::exp_certified(-x)
    } else {
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..60 {
            let kf = k as f64;
            let next = term * (2.0 * kf - 1.0) * (2.0 * kf - 1.0) / (8.0 * x * kf);
            if next >= term || next < 1e-17 * sum {
                break;
            }
            term = next;
            sum += term;
        }
        sum / (2.0 * PI * x).sqrt()
    }
}

/// Action jet of a soft `E` doublet on a `C3v` orbit through fourth degree,
/// `U = λ r²/2 + γ r³ cos 3θ + κ r⁴`, in action units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C3vDoubletJet {
    /// Doublet curvature `λ`.
    pub lambda: f64,
    /// Cubic invariant coefficient `γ`.
    pub gamma: f64,
    /// Isotropic quartic coefficient `κ`, after the hard relaxation.
    pub kappa: f64,
}

/// The carrier integral of a [`C3vDoubletJet`] over the plane.
#[derive(Clone, Copy, Debug)]
pub struct DoubletCarrier {
    /// `ln ∫ exp(−U/ħ) d²z`.
    pub ln_integral: f64,
    /// The integral over the harmonic one `2πħ/λ`, for `λ > 0`.
    pub ratio_to_harmonic: Option<f64>,
    /// Radius at which the radial quadrature stops.
    pub radius: f64,
    /// Bound on the omitted integral beyond `radius`, relative to the
    /// integral inside.
    pub relative_tail: f64,
    /// Relative change of the integral at the last doubling of the panels.
    pub relative_quadrature: f64,
}

/// Mean and standard deviation of the carrier under a Gaussian curvature.
#[derive(Clone, Copy, Debug)]
pub struct CurvatureMoments {
    /// `E Z(λ)`.
    pub mean: f64,
    /// `sqrt(E Z² − (E Z)²)`.
    pub std: f64,
}

/// Whether the `p`-th moment of the carrier under `λ ~ N(μ, σ²)` is finite
/// by strict coercivity, `σ² < 8κħ/p`. Equality is refused: there the
/// lower-degree terms decide, and a nonzero cubic diverges.
pub fn curvature_moment_is_coercive(sigma: f64, kappa: f64, hbar: f64, p: u32) -> bool {
    sigma.is_finite()
        && kappa.is_finite()
        && hbar.is_finite()
        && hbar > 0.0
        && p > 0
        && sigma * sigma < 8.0 * kappa * hbar / f64::from(p)
}

impl C3vDoubletJet {
    /// The jet, refused unless every coefficient is finite and `κ > 0`: a
    /// non-positive quartic does not confine the plane integral.
    pub fn new(lambda: f64, gamma: f64, kappa: f64) -> Result<Self, SiError> {
        if !(lambda.is_finite() && gamma.is_finite() && kappa.is_finite()) {
            return Err(SiError::value("the doublet jet is not finite"));
        }
        if kappa <= 0.0 {
            return Err(SiError::runtime(
                "the relaxed doublet quartic is not positive, so the quartic carrier is not global",
            ));
        }
        Ok(Self {
            lambda,
            gamma,
            kappa,
        })
    }

    /// `U(r, θ)`.
    pub fn action(&self, r: f64, theta: f64) -> f64 {
        let r2 = r * r;
        0.5 * self.lambda * r2
            + self.gamma * r2 * r * rgsafemath_core::cos_certified(3.0 * theta)
            + self.kappa * r2 * r2
    }

    /// Whether the polynomial has a stationary point at positive radius. For
    /// `λ > 0` that needs `9γ² ≥ 16κλ`; for `λ ≤ 0` the centre is not the
    /// minimum and one always exists.
    pub fn has_outer_stationary_point(&self) -> bool {
        self.lambda <= 0.0 || 9.0 * self.gamma * self.gamma >= 16.0 * self.kappa * self.lambda
    }

    /// Radius beyond which `U ≥ κ r⁴/2` for every angle and the tail of the
    /// plane integral is below `tol` of `ħ`-scaled unity.
    fn tail_radius(&self, hbar: f64, tol: f64) -> f64 {
        let g = self.gamma.abs();
        let dominate = if self.lambda >= 0.0 {
            2.0 * g / self.kappa
        } else {
            (g + (g * g - self.kappa * self.lambda).sqrt()) / self.kappa
        };
        let decay = rgsafemath_core::pow_certified(
            2.0 * hbar * rgsafemath_core::ln_certified(1.0 / tol) / self.kappa,
            0.25,
        );
        dominate.max(decay)
    }

    /// `ln` of the radial integrand `r exp[−(λ r²/2 + κ r⁴ − |γ| r³)/ħ]
    /// I₀e(|γ| r³/ħ)`, with `extra r⁴` added to the exponent.
    fn ln_radial(&self, r: f64, hbar: f64, extra: f64) -> f64 {
        let r2 = r * r;
        let x = self.gamma.abs() * r2 * r / hbar;
        rgsafemath_core::ln_certified(r) - (0.5 * self.lambda * r2 + self.kappa * r2 * r2) / hbar
            + x
            + rgsafemath_core::ln_certified(i0e(x))
            + extra * r2 * r2
    }

    /// The plane integral `∫ exp(−U/ħ) d²z` to relative tolerance `tol`.
    ///
    /// Composite 16-point Gauss–Legendre panels on `[0, R]`, doubled until
    /// the integral moves by less than `tol`; `R` is the radius beyond which
    /// the quartic dominates the cubic and the elementary `erfc` tail is
    /// below `tol`.
    pub fn carrier(&self, hbar: f64, tol: f64) -> Result<DoubletCarrier, SiError> {
        if !(hbar.is_finite() && hbar > 0.0 && tol.is_finite() && tol > 0.0 && tol < 1.0) {
            return Err(SiError::value("invalid doublet carrier tolerance or hbar"));
        }
        let radius = self.tail_radius(hbar, tol);
        let rule = gauss_legendre_rule(16)?;
        let integrate = |panels: usize| -> f64 {
            let h = radius / panels as f64;
            let mut sum = 0.0;
            for p in 0..panels {
                let a = p as f64 * h;
                for (xi, wi) in rule.nodes.iter().zip(&rule.weights) {
                    let r = a + 0.5 * h * (xi + 1.0);
                    sum +=
                        0.5 * h * wi * rgsafemath_core::exp_certified(self.ln_radial(r, hbar, 0.0));
                }
            }
            sum
        };
        let mut panels = 8;
        let mut value = integrate(panels);
        let mut change = f64::INFINITY;
        while panels < 1 << 16 {
            panels *= 2;
            let next = integrate(panels);
            change = ((next - value) / next).abs();
            value = next;
            if change < tol {
                break;
            }
        }
        if !(value.is_finite() && value > 0.0) || change >= tol {
            return Err(SiError::runtime(
                "the doublet carrier quadrature did not converge",
            ));
        }
        // ∫_R^∞ r exp(−κ r⁴/(2ħ)) dr = ½ sqrt(πħ/(2κ)) erfc(R² sqrt(κ/(2ħ))).
        let a = (self.kappa / (2.0 * hbar)).sqrt();
        let z = a * radius * radius;
        let tail = 0.25 * PI.sqrt() / a * erfcx(z) * rgsafemath_core::exp_certified(-z * z);
        let total = 2.0 * PI * value;
        Ok(DoubletCarrier {
            ln_integral: rgsafemath_core::ln_certified(total),
            ratio_to_harmonic: (self.lambda > 0.0).then(|| total * self.lambda / (2.0 * PI * hbar)),
            radius,
            relative_tail: tail / value,
            relative_quadrature: change,
        })
    }

    /// Mean and standard deviation of the carrier when `self.lambda` is the
    /// mean of a Gaussian curvature of standard deviation `sigma`, with `γ`
    /// and `κ` fixed.
    ///
    /// The Gaussian average of `p` replicas is analytic and leaves `p`
    /// radial integrals coupled by `σ² (Σ rᵢ²)²/(8ħ²)`. Refused unless the
    /// second moment is coercive ([`curvature_moment_is_coercive`]).
    pub fn curvature_moments(
        &self,
        sigma: f64,
        hbar: f64,
        tol: f64,
    ) -> Result<CurvatureMoments, SiError> {
        if !curvature_moment_is_coercive(sigma, self.kappa, hbar, 2) {
            return Err(SiError::runtime(
                "the curvature variance reaches 4 kappa hbar, so the second moment of the doublet carrier is not finite",
            ));
        }
        let s2 = sigma * sigma;
        let first = Self {
            kappa: self.kappa - s2 / (8.0 * hbar),
            ..*self
        };
        let mean = rgsafemath_core::exp_certified(first.carrier(hbar, tol)?.ln_integral);
        // Both replicas are confined by κ − σ²/(4ħ) > 0.
        let confined = Self {
            kappa: self.kappa - s2 / (4.0 * hbar),
            ..*self
        };
        let radius = confined.tail_radius(hbar, tol);
        let rule = gauss_legendre_rule(16)?;
        let couple = s2 / (8.0 * hbar * hbar);
        let second = |panels: usize| -> f64 {
            let h = radius / panels as f64;
            let mut r = Vec::with_capacity(panels * 16);
            let mut lw = Vec::with_capacity(panels * 16);
            for p in 0..panels {
                let a = p as f64 * h;
                for (xi, wi) in rule.nodes.iter().zip(&rule.weights) {
                    let ri = a + 0.5 * h * (xi + 1.0);
                    r.push(ri);
                    lw.push(
                        rgsafemath_core::ln_certified(0.5 * h * wi)
                            + self.ln_radial(ri, hbar, couple),
                    );
                }
            }
            let mut sum = 0.0;
            for i in 0..r.len() {
                // Symmetric in (i, j): the cross term is 2 σ² r₁² r₂²/(8ħ²).
                let mut row = 0.0;
                for j in 0..i {
                    row += rgsafemath_core::exp_certified(
                        lw[i] + lw[j] + 2.0 * couple * r[i] * r[i] * r[j] * r[j],
                    );
                }
                sum += 2.0 * row
                    + rgsafemath_core::exp_certified(2.0 * lw[i] + 2.0 * couple * r[i].powi(4));
            }
            sum
        };
        let mut panels = 8;
        let mut value = second(panels);
        let mut change = f64::INFINITY;
        while panels < 1 << 10 {
            panels *= 2;
            let next = second(panels);
            change = ((next - value) / next).abs();
            value = next;
            if change < tol {
                break;
            }
        }
        if !(value.is_finite() && value > 0.0) || change >= tol {
            return Err(SiError::runtime(
                "the doublet second-moment quadrature did not converge",
            ));
        }
        let m2 = 4.0 * PI * PI * value;
        Ok(CurvatureMoments {
            mean,
            std: (m2 - mean * mean).max(0.0).sqrt(),
        })
    }
}

/// Two-sided bracket of the saddle value of a strongly convex-concave
/// function from one evaluation.
///
/// Let `F(x, u)` have `F_xx ≥ M₊ > 0` and `−F_uu ≥ M₋ > 0` on an
/// `M = diag(M₊, M₋)` ball about the evaluation point that contains the
/// saddle `y*`. With `f = F(y)`, `stable = g_xᵀ M₊⁻¹ g_x` and
/// `unstable = g_uᵀ M₋⁻¹ g_u`,
///
/// ```text
/// f − stable/2 ≤ F(y*) ≤ f + unstable/2,
/// ```
///
/// whatever the mixed block `F_xu`. The curvature bounds are premises; the
/// function checks none of them.
pub fn signed_value_bracket(f: f64, stable: f64, unstable: f64) -> Result<(f64, f64), SiError> {
    if !(f.is_finite() && stable.is_finite() && unstable.is_finite())
        || stable < 0.0
        || unstable < 0.0
    {
        return Err(SiError::value(
            "the signed bracket needs a finite value and non-negative dual gradient norms",
        ));
    }
    Ok((f - 0.5 * stable, f + 0.5 * unstable))
}

/// The saddle value completed from one gradient with a frozen signed inverse.
#[derive(Clone, Copy, Debug)]
pub struct SignedCompletion {
    /// `f − bᵀ J b / 2`.
    pub value: f64,
    /// `(η + η²) ρ² / 2`, the bound on `|F(y*) − value|`.
    pub bound: f64,
    /// `ρ = ‖b‖ / (1 − η)`, the bound on the normalized distance to `y*`.
    pub radius: f64,
}

/// Saddle value from one evaluation and the spectral inverse of a frozen
/// signed Hessian `D₀`.
///
/// With `A = |D₀|`, `J = A^{-1/2} D₀ A^{-1/2}` and `b = A^{-1/2} g` in the
/// eigenbasis of `D₀`, `signs` holds the diagonal of `J` (`±1`) and `b` the
/// normalized gradient. If the normalized Hessian stays within `η < 1` of
/// `J` on the trust ball, the root lies within `ρ = ‖b‖/(1 − η)` and
///
/// ```text
/// |F(y*) − [F(y) − bᵀ J b / 2]| ≤ (η + η²) ρ² / 2.
/// ```
pub fn frozen_signed_completion(
    f: f64,
    b: &[f64],
    signs: &[f64],
    eta: f64,
) -> Result<SignedCompletion, SiError> {
    if b.len() != signs.len()
        || !f.is_finite()
        || b.iter().any(|v| !v.is_finite())
        || signs.iter().any(|s| s.abs() != 1.0)
    {
        return Err(SiError::value("invalid signed completion input"));
    }
    if !(0.0..1.0).contains(&eta) {
        return Err(SiError::runtime(
            "the normalized Hessian deviation is not below one, so the frozen signed inverse certifies nothing",
        ));
    }
    let norm2: f64 = b.iter().map(|v| v * v).sum();
    let signed: f64 = b.iter().zip(signs).map(|(v, s)| s * v * v).sum();
    let radius = norm2.sqrt() / (1.0 - eta);
    Ok(SignedCompletion {
        value: f - 0.5 * signed,
        bound: 0.5 * (eta + eta * eta) * radius * radius,
        radius,
    })
}

/// Bound on the error of linear interpolation of `ln|det D|` across a chart
/// cell of length `cell`.
///
/// For the normalized signed block `B = A^{-1/2} D A^{-1/2}` with
/// `‖B⁻¹‖ ≤ 1/gap`, `‖B′‖_F ≤ m1` and `‖B″‖_* ≤ m2` on the cell,
/// `|(ln|det D|)″| ≤ m2/gap + (m1/gap)²`, and the interpolation error is at
/// most `cell² (m2/gap + (m1/gap)²) / 8`.
pub fn logdet_interpolation_bound(cell: f64, m1: f64, m2: f64, gap: f64) -> Result<f64, SiError> {
    if !(cell.is_finite() && m1.is_finite() && m2.is_finite() && gap.is_finite())
        || cell < 0.0
        || m1 < 0.0
        || m2 < 0.0
    {
        return Err(SiError::value(
            "invalid log-determinant interpolation input",
        ));
    }
    if gap <= 0.0 {
        return Err(SiError::runtime(
            "the signed block has no spectral gap on the cell",
        ));
    }
    let ratio = m1 / gap;
    Ok(0.125 * cell * cell * (m2 / gap + ratio * ratio))
}

/// Nearest symmetric Hessian that obeys the rigid-motion Ward identity.
///
/// `q` (`n × k`, row-major, orthonormal columns) spans the local rigid
/// directions and `y = H q` holds the columns the identity fixes: zero for a
/// translation and the rotated gradient for a rotation. Among symmetric
/// matrices with `H_W q = y`, the closest to `h` in the Frobenius norm is
///
/// ```text
/// H_W = P h P + y qᵀ + q yᵀ − q (qᵀ y) qᵀ,   P = I − q qᵀ.
/// ```
///
/// Refused when the columns of `q` are not orthonormal or `qᵀ y` is not
/// symmetric to `tol` of the largest column norm of `y`: an invariant potential
/// makes it so.
pub fn ward_hessian(
    h: &[f64],
    n: usize,
    q: &[f64],
    k: usize,
    y: &[f64],
    tol: f64,
) -> Result<Vec<f64>, SiError> {
    if h.len() != n * n || q.len() != n * k || y.len() != n * k || k > n {
        return Err(SiError::value("Ward projection dimensions"));
    }
    if h.iter().chain(q).chain(y).any(|v| !v.is_finite()) {
        return Err(SiError::value("Ward projection input is not finite"));
    }
    let col_dot = |a: &[f64], i: usize, b: &[f64], j: usize| -> f64 {
        (0..n).map(|r| a[r * k + i] * b[r * k + j]).sum()
    };
    let mut qty = vec![0.0; k * k];
    let scale = (0..k)
        .map(|j| col_dot(y, j, y, j).sqrt())
        .fold(f64::MIN_POSITIVE, f64::max);
    for i in 0..k {
        for j in 0..k {
            let gram = col_dot(q, i, q, j);
            let want = if i == j { 1.0 } else { 0.0 };
            if (gram - want).abs() > tol.max(1e-10) {
                return Err(SiError::value("the rigid directions are not orthonormal"));
            }
            qty[i * k + j] = col_dot(q, i, y, j);
        }
    }
    for i in 0..k {
        for j in 0..i {
            if (qty[i * k + j] - qty[j * k + i]).abs() > tol * scale {
                return Err(SiError::runtime(
                    "the Ward columns are not symmetric on the rigid directions",
                ));
            }
        }
    }
    // hq = h q, then P h P = h − hq qᵀ − q hqᵀ + q (qᵀ h q) qᵀ.
    let mut hq = vec![0.0; n * k];
    for r in 0..n {
        for c in 0..n {
            let hrc = 0.5 * (h[r * n + c] + h[c * n + r]);
            for j in 0..k {
                hq[r * k + j] += hrc * q[c * k + j];
            }
        }
    }
    let mut qhq = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            qhq[i * k + j] = col_dot(q, i, &hq, j);
        }
    }
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            let mut v = 0.5 * (h[r * n + c] + h[c * n + r]);
            for j in 0..k {
                v += (y[r * k + j] - hq[r * k + j]) * q[c * k + j]
                    + q[r * k + j] * (y[c * k + j] - hq[c * k + j]);
                for i in 0..k {
                    v += q[r * k + i] * (qhq[i * k + j] - qty[i * k + j]) * q[c * k + j];
                }
            }
            out[r * n + c] = v;
        }
    }
    Ok(out)
}

/// Rotation that best maps the points `a` onto `b` (`n × 3`, row-major):
/// the orthogonal `R` with `det R = +1` (`improper = false`) or `−1` that
/// minimizes `‖a R − b‖_F`. Returns `R` row-major and the residual over
/// `‖b‖_F`.
pub fn procrustes_rotation(
    a: &[f64],
    b: &[f64],
    improper: bool,
) -> Result<([f64; 9], f64), SiError> {
    let n = a.len() / 3;
    if a.len() != b.len() || a.len() != 3 * n || n == 0 {
        return Err(SiError::value("Procrustes point sets differ in shape"));
    }
    if a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err(SiError::value("Procrustes input is not finite"));
    }
    let mut m = vec![0.0; 9];
    for p in 0..n {
        for i in 0..3 {
            for j in 0..3 {
                m[i * 3 + j] += a[p * 3 + i] * b[p * 3 + j];
            }
        }
    }
    // m = u s vᵀ, R = u diag(1, 1, ±1) vᵀ with the sign that fixes det R.
    let (u, _, vt) = linalg::svd_full_thin(&m, 3, 3)?;
    let det3 = |x: &[f64]| -> f64 {
        x[0] * (x[4] * x[8] - x[5] * x[7]) - x[1] * (x[3] * x[8] - x[5] * x[6])
            + x[2] * (x[3] * x[7] - x[4] * x[6])
    };
    let want = if improper { -1.0 } else { 1.0 };
    let last = want * (det3(&u) * det3(&vt)).signum();
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[i * 3 + j] =
                u[i * 3] * vt[j] + u[i * 3 + 1] * vt[3 + j] + last * u[i * 3 + 2] * vt[6 + j];
        }
    }
    let mut res = 0.0;
    let mut norm = 0.0;
    for p in 0..n {
        for j in 0..3 {
            let moved: f64 = (0..3).map(|i| a[p * 3 + i] * r[i * 3 + j]).sum();
            res += (moved - b[p * 3 + j]).powi(2);
            norm += b[p * 3 + j].powi(2);
        }
    }
    if norm == 0.0 {
        return Err(SiError::value("Procrustes target is the origin"));
    }
    Ok((r, (res / norm).sqrt()))
}

/// Explained variance of `f″(0)` from one odd pair of noisy gradients at
/// `±r` under a unit squared-exponential prior, `r` in kernel lengths and
/// `nu` the noise variance over the prior gradient variance:
///
/// ```text
/// 2 r² (3 − r²)² exp(−r²) / [1 − (1 − 4r²) exp(−2r²) + ν].
/// ```
///
/// The prior variance of `f″(0)` is 3, the limit as `r → 0` at `ν = 0`.
pub fn paired_gradient_curvature_gain(r: f64, nu: f64) -> Result<f64, SiError> {
    if !(r.is_finite() && nu.is_finite()) || r <= 0.0 || nu < 0.0 {
        return Err(SiError::value(
            "the paired-gradient gain needs a positive radius and non-negative noise",
        ));
    }
    let r2 = r * r;
    // 1 − (1 − 4r²) e^{−2r²} without cancellation at small r.
    let denom = -rgsafemath_core::expm1_certified(-2.0 * r2)
        + 4.0 * r2 * rgsafemath_core::exp_certified(-2.0 * r2)
        + nu;
    Ok(2.0 * r2 * (3.0 - r2).powi(2) * rgsafemath_core::exp_certified(-r2) / denom)
}

/// Small-noise optimum of [`paired_gradient_curvature_gain`],
/// `r = (3ν/10)^{1/6}`: the truncation loss `5r⁴/6` balances the noise loss
/// `ν/(2r²)`.
pub fn paired_gradient_optimal_radius(nu: f64) -> Result<f64, SiError> {
    if !nu.is_finite() || nu <= 0.0 {
        return Err(SiError::value(
            "the optimal pair radius needs positive noise",
        ));
    }
    Ok(rgsafemath_core::pow_certified(0.3 * nu, 1.0 / 6.0))
}

/// Composite Simpson rule on an odd number of equally spaced samples.
///
/// The weights are those of [`crate::coherent_certificate::simpson_weights`]
/// on the same nodes, and the weighted sum is rounded once.
///
/// # Errors
///
/// An even count, fewer than three samples, or a sample, a spacing or an
/// integral that is not finite.
pub fn simpson_uniform(samples: &[f64], spacing: f64) -> Result<f64, SiError> {
    let n = samples.len();
    if n < 3 || n % 2 == 0 || !spacing.is_finite() {
        return Err(SiError::value(
            "Simpson's rule needs an odd number of at least three samples",
        ));
    }
    rgsafemath_core::simpson_sum_certified(samples, spacing)
        .map_err(|_| SiError::value("Simpson's rule needs finite samples with a finite integral"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The 150 K H + CH4 doublet jet of the 64-bead ring, in atomic units of
    // action with mass-weighted coordinates.
    const LAMBDA: f64 = 6.16325e-5;
    const GAMMA: f64 = 3.13366e-10;
    const KAPPA: f64 = 1.13351e-10;

    #[test]
    fn scaled_bessel_matches_reference_values() {
        assert_eq!(i0e(0.0), 1.0);
        assert!((i0e(1.0) - 0.465_759_607_593_640_4).abs() < 1e-15);
        assert_eq!(i0e(-1.0), i0e(1.0));
        assert!((i0e(10.0) / 0.127_833_337_163_428_62 - 1.0).abs() < 1e-14);
        assert!((i0e(20.0) / 0.089_780_311_884_825_99 - 1.0).abs() < 1e-12);
        // The two branches agree where they meet.
        let below = i0e(15.0);
        let above = i0e(15.0 + 1e-9);
        assert!((below / above - 1.0).abs() < 1e-9);
    }

    #[test]
    fn harmonic_jet_recovers_the_gaussian() {
        // κ → small leaves 2πħ/λ; the first correction is −8κħ/λ².
        let jet = C3vDoubletJet::new(2.0, 0.0, 1e-6).unwrap();
        let c = jet.carrier(1.0, 1e-12).unwrap();
        let ratio = c.ratio_to_harmonic.unwrap();
        assert!((ratio - (1.0 - 8.0 * 1e-6 / 4.0)).abs() < 1e-10);
    }

    #[test]
    fn isotropic_quartic_matches_erfcx_closed_form() {
        // γ = 0: 2π ∫ r exp(−a r²/2 − κ r⁴) dr = π sqrt(π/(4κ)) erfcx(a/(4 sqrt κ)).
        for &(a, k) in &[(1.0, 0.3), (0.0, 0.7), (-0.5, 0.2)] {
            let jet = C3vDoubletJet::new(a, 0.0, k).unwrap();
            let c = jet.carrier(1.0, 1e-12).unwrap();
            let exact = PI * (PI / (4.0 * k)).sqrt() * erfcx(a / (4.0 * k.sqrt()));
            assert!((c.ln_integral.exp() / exact - 1.0).abs() < 1e-11, "{a} {k}");
            assert_eq!(c.ratio_to_harmonic.is_some(), a > 0.0);
        }
    }

    #[test]
    fn cubic_angular_average_matches_direct_plane_quadrature() {
        let jet = C3vDoubletJet::new(1.0, 0.35, 0.4).unwrap();
        let c = jet.carrier(1.0, 1e-12).unwrap();
        // Trapezoid in θ (spectral for a periodic integrand), Simpson in r.
        let nr = 4001;
        let nt = 96;
        let rmax = 6.0;
        let h = rmax / (nr - 1) as f64;
        let radial: Vec<f64> = (0..nr)
            .map(|i| {
                let r = i as f64 * h;
                let ang: f64 = (0..nt)
                    .map(|j| (-jet.action(r, 2.0 * PI * j as f64 / nt as f64)).exp())
                    .sum::<f64>()
                    * 2.0
                    * PI
                    / nt as f64;
                r * ang
            })
            .collect();
        let direct = simpson_uniform(&radial, h).unwrap();
        assert!((c.ln_integral.exp() / direct - 1.0).abs() < 1e-9);
        // The cubic can only raise the integral: I₀ ≥ 1.
        let bare = C3vDoubletJet::new(1.0, 0.0, 0.4)
            .unwrap()
            .carrier(1.0, 1e-12)
            .unwrap();
        assert!(c.ln_integral > bare.ln_integral);
    }

    #[test]
    fn cbe_doublet_quartic_ratio_is_pinned() {
        let jet = C3vDoubletJet::new(LAMBDA, GAMMA, KAPPA).unwrap();
        let c = jet.carrier(1.0, 1e-12).unwrap();
        // Independent adaptive quadrature of the same integrand gives
        // 0.847620613069.
        assert!((c.ratio_to_harmonic.unwrap() - 0.847_620_613_069).abs() < 2e-11);
        assert!(c.relative_tail < 1e-12);
        assert!(!jet.has_outer_stationary_point());
        // Scaled coefficients quoted with the record.
        let rth = 1.0 / LAMBDA.sqrt();
        assert!((GAMMA * rth.powi(3) - 6.4765e-4).abs() < 1e-8);
        assert!((KAPPA * rth.powi(4) - 0.029_840_5).abs() < 1e-7);
    }

    #[test]
    fn negative_quartic_and_nonfinite_jets_are_refused() {
        assert!(C3vDoubletJet::new(1.0, 0.0, 0.0).is_err());
        assert!(C3vDoubletJet::new(1.0, 0.0, -1e-3).is_err());
        assert!(C3vDoubletJet::new(f64::NAN, 0.0, 1.0).is_err());
        let jet = C3vDoubletJet::new(1.0, 0.0, 1.0).unwrap();
        assert!(jet.carrier(0.0, 1e-10).is_err());
        assert!(jet.carrier(1.0, 0.0).is_err());
    }

    #[test]
    fn outer_stationary_point_threshold() {
        // 9γ² = 16κλ at γ = 4/3 for κ = λ = 1.
        assert!(!C3vDoubletJet::new(1.0, 1.3, 1.0)
            .unwrap()
            .has_outer_stationary_point());
        assert!(C3vDoubletJet::new(1.0, 1.34, 1.0)
            .unwrap()
            .has_outer_stationary_point());
        assert!(C3vDoubletJet::new(0.0, 0.0, 1.0)
            .unwrap()
            .has_outer_stationary_point());
    }

    #[test]
    fn moment_coercivity_is_strict() {
        // σ² < 8κħ/p.
        assert!(curvature_moment_is_coercive(1.9, 1.0, 1.0, 2));
        assert!(!curvature_moment_is_coercive(2.0, 1.0, 1.0, 2));
        assert!(curvature_moment_is_coercive(2.0, 1.0, 1.0, 1));
        assert!(!curvature_moment_is_coercive(f64::NAN, 1.0, 1.0, 1));
        assert!(!curvature_moment_is_coercive(0.1, 1.0, 1.0, 0));
        // The H + CH4 thresholds: 2 sqrt(κ) for the second moment.
        let s = 2.0 * KAPPA.sqrt();
        assert!((s - 2.1293e-5).abs() < 1e-9);
        assert!(!curvature_moment_is_coercive(1.51e-4, KAPPA, 1.0, 2));
        assert!(curvature_moment_is_coercive(1.038e-5, KAPPA, 1.0, 2));
    }

    #[test]
    fn curvature_moments_match_sampled_average() {
        let jet = C3vDoubletJet::new(1.0, 0.1, 0.5).unwrap();
        let sigma = 0.6;
        let m = jet.curvature_moments(sigma, 1.0, 1e-10).unwrap();
        // Gauss–Hermite-free check: average the carrier over a fine λ grid.
        let n = 2001;
        let half = 9.0 * sigma;
        let h = 2.0 * half / (n - 1) as f64;
        let mut z1 = Vec::with_capacity(n);
        let mut z2 = Vec::with_capacity(n);
        for i in 0..n {
            let dl = -half + i as f64 * h;
            let w = (-0.5 * dl * dl / (sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt());
            let z = C3vDoubletJet::new(1.0 + dl, 0.1, 0.5)
                .unwrap()
                .carrier(1.0, 1e-11)
                .unwrap()
                .ln_integral
                .exp();
            z1.push(w * z);
            z2.push(w * z * z);
        }
        let mean = simpson_uniform(&z1, h).unwrap();
        let second = simpson_uniform(&z2, h).unwrap();
        assert!((m.mean / mean - 1.0).abs() < 1e-8, "{} {}", m.mean, mean);
        let std = (second - mean * mean).sqrt();
        assert!((m.std / std - 1.0).abs() < 1e-6, "{} {}", m.std, std);
        // Zero variance returns the carrier itself.
        let m0 = jet.curvature_moments(0.0, 1.0, 1e-10).unwrap();
        let z = jet.carrier(1.0, 1e-10).unwrap().ln_integral.exp();
        assert!((m0.mean / z - 1.0).abs() < 1e-9);
        assert!(m0.std < 1e-4 * z);
        // At the threshold the second moment is refused.
        assert!(jet.curvature_moments(2.0f64.sqrt(), 1.0, 1e-10).is_err());
    }

    #[test]
    fn cbe_curvature_moments_are_pinned() {
        // Thermal units of the 150 K H + CH4 doublet (λ = 1 at the reference
        // curvature) at the 57-gradient stage of the archived replay: the
        // posterior curvature is 0.96344 ± 0.16843. An independent
        // 144-point Gauss rule gives mean 0.885373268 and standard deviation
        // 0.119499543 relative to the harmonic doublet integral 2π.
        let jet = C3vDoubletJet::new(
            0.963_435_169_875_226_5,
            0.000_647_645_602_459_065_1,
            0.029_840_430_250_666_336,
        )
        .unwrap();
        let m = jet
            .curvature_moments(0.168_431_685_362_752_46, 1.0, 1e-11)
            .unwrap();
        assert!((m.mean / (2.0 * PI) - 0.885_373_268_371_97).abs() < 1e-9);
        assert!((m.std / (2.0 * PI) - 0.119_499_542_642_277).abs() < 1e-7);
    }

    #[test]
    fn signed_bracket_holds_on_a_quadratic_saddle() {
        // F = ½ a x² − ½ c u² + m x u + p x + s u, saddle value in closed form.
        let (a, c, m, p, s) = (2.0, 3.0, 5.0, 0.7, -0.4);
        let det = -(a * c) - m * m;
        let xs = (-p * (-c) + m * s) / det;
        let us = (-a * s + m * p) / det;
        let f = |x: f64, u: f64| 0.5 * a * x * x - 0.5 * c * u * u + m * x * u + p * x + s * u;
        let star = f(xs, us);
        for &(x, u) in &[(0.0, 0.0), (0.2, -0.1), (-0.3, 0.25)] {
            let gx = a * x + m * u + p;
            let gu = -c * u + m * x + s;
            let (lo, hi) = signed_value_bracket(f(x, u), gx * gx / a, gu * gu / c).unwrap();
            assert!(lo <= star + 1e-14 && star <= hi + 1e-14, "{lo} {star} {hi}");
        }
        assert!(signed_value_bracket(0.0, -1.0, 0.0).is_err());
    }

    #[test]
    fn frozen_completion_is_exact_for_the_frozen_quadratic() {
        // F = f + bᵀe + ½ eᵀJe has the saddle value f − ½ bᵀJb at e = −Jb.
        let b = [0.3, -0.2, 0.5];
        let signs = [1.0, 1.0, -1.0];
        let c = frozen_signed_completion(1.25, &b, &signs, 0.0).unwrap();
        assert!((c.value - (1.25 - 0.5 * (0.09 + 0.04 - 0.25))).abs() < 1e-15);
        assert_eq!(c.bound, 0.0);
        // A deviation η opens the bound (η + η²) ρ²/2.
        let c = frozen_signed_completion(1.25, &b, &signs, 0.2).unwrap();
        let rho = (0.38f64).sqrt() / 0.8;
        assert!((c.radius - rho).abs() < 1e-15);
        assert!((c.bound - 0.5 * 0.24 * rho * rho).abs() < 1e-15);
        // A perturbed quadratic within η stays inside the bound.
        let eta = 0.2;
        let d = [1.0 + eta, 1.0 - eta, -(1.0 - eta)];
        let star: f64 = 1.25 - 0.5 * b.iter().zip(&d).map(|(v, k)| v * v / k).sum::<f64>();
        assert!((star - c.value).abs() <= c.bound);
        assert!(frozen_signed_completion(0.0, &b, &signs, 1.0).is_err());
        assert!(frozen_signed_completion(0.0, &b, &[1.0, 0.5, -1.0], 0.1).is_err());
    }

    #[test]
    fn logdet_interpolation_bound_covers_a_scalar_block() {
        // D(s) = −(1 + s²): ln|D| is convex here, with |(ln|D|)″| ≤ 2 on [0, 0.5].
        let cell = 0.5;
        let exact_mid = (1.0f64 + 0.0625).ln();
        let linear_mid = 0.5 * (1.0f64 + 0.25).ln();
        // B = D, gap 1, |B′| ≤ 1, |B″| = 2.
        let bound = logdet_interpolation_bound(cell, 1.0, 2.0, 1.0).unwrap();
        assert!((linear_mid - exact_mid).abs() <= bound);
        assert!((bound - 0.25 * 3.0 / 8.0).abs() < 1e-15);
        assert!(logdet_interpolation_bound(cell, 1.0, 2.0, 0.0).is_err());
    }

    #[test]
    fn ward_hessian_restores_the_fixed_columns_and_is_nearest() {
        let n = 5;
        let k = 2;
        // Orthonormal q: the first two coordinate axes rotated in a plane.
        let (cs, sn) = (0.6, 0.8);
        let mut q = vec![0.0; n * k];
        q[0] = cs;
        q[k] = sn;
        q[1] = -sn;
        q[k + 1] = cs;
        // A symmetric target that obeys H q = y, and a noisy trial.
        let mut truth = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..=r {
                let v = ((r * 7 + c * 3) % 11) as f64 / 11.0 - 0.4;
                truth[r * n + c] = v;
                truth[c * n + r] = v;
            }
        }
        let mut y = vec![0.0; n * k];
        for r in 0..n {
            for j in 0..k {
                y[r * k + j] = (0..n).map(|c| truth[r * n + c] * q[c * k + j]).sum();
            }
        }
        let mut trial = truth.clone();
        for r in 0..n {
            for c in 0..=r {
                let e = 0.05 * (((r + 2 * c) % 5) as f64 - 2.0);
                trial[r * n + c] += e;
                trial[c * n + r] = trial[r * n + c];
            }
        }
        let hw = ward_hessian(&trial, n, &q, k, &y, 1e-10).unwrap();
        // Symmetric, and the fixed columns are restored.
        for r in 0..n {
            for c in 0..n {
                assert!((hw[r * n + c] - hw[c * n + r]).abs() < 1e-14);
            }
            for j in 0..k {
                let got: f64 = (0..n).map(|c| hw[r * n + c] * q[c * k + j]).sum();
                assert!((got - y[r * k + j]).abs() < 1e-13);
            }
        }
        // A matrix that already obeys the identity is a fixed point.
        let again = ward_hessian(&truth, n, &q, k, &y, 1e-10).unwrap();
        for (a, b) in again.iter().zip(&truth) {
            assert!((a - b).abs() < 1e-13);
        }
        // Nearest: the truth also obeys the identity and is no closer.
        let dist = |a: &[f64]| -> f64 {
            a.iter()
                .zip(&trial)
                .map(|(u, v)| (u - v).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        assert!(dist(&hw) <= dist(&truth) + 1e-14);
        // A non-orthonormal q and a nonsymmetric qᵀy are refused.
        let mut bad = q.clone();
        bad[0] = 1.0;
        assert!(ward_hessian(&trial, n, &bad, k, &y, 1e-10).is_err());
        let mut skew = y.clone();
        skew[1] += 0.3;
        assert!(ward_hessian(&trial, n, &q, k, &skew, 1e-10).is_err());
    }

    #[test]
    fn procrustes_recovers_proper_and_improper_maps() {
        let pts = [
            0.3, -1.2, 0.5, 1.1, 0.4, -0.7, -0.9, 0.8, 0.2, 0.1, 0.1, 1.5, -0.6, -0.3, -1.0,
        ];
        // Rotation by 120° about z, then a mirror in the xz plane.
        let (c, s) = ((2.0 * PI / 3.0).cos(), (2.0 * PI / 3.0).sin());
        let rot = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0];
        let apply = |r: &[f64; 9]| -> Vec<f64> {
            let mut out = vec![0.0; pts.len()];
            for p in 0..pts.len() / 3 {
                for j in 0..3 {
                    out[p * 3 + j] = (0..3).map(|i| pts[p * 3 + i] * r[i * 3 + j]).sum();
                }
            }
            out
        };
        let (r, res) = procrustes_rotation(&pts, &apply(&rot), false).unwrap();
        assert!(res < 1e-14);
        for (a, b) in r.iter().zip(&rot) {
            assert!((a - b).abs() < 1e-13);
        }
        let mirror = [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0];
        let (r, res) = procrustes_rotation(&pts, &apply(&mirror), true).unwrap();
        assert!(res < 1e-14);
        for (a, b) in r.iter().zip(&mirror) {
            assert!((a - b).abs() < 1e-13);
        }
        // A mirror image is not reached by a proper rotation.
        let (_, res) = procrustes_rotation(&pts, &apply(&mirror), false).unwrap();
        assert!(res > 0.1);
    }

    #[test]
    fn paired_gradient_gain_limits_and_optimum() {
        // Zero noise: 3 − 5r⁴/6 + O(r⁶).
        let r: f64 = 0.05;
        let g = paired_gradient_curvature_gain(r, 0.0).unwrap();
        assert!((g - (3.0 - 5.0 * r.powi(4) / 6.0)).abs() < 5.0 * r.powi(6));
        // The small-noise optimum beats its neighbours.
        let nu = 1e-9;
        let ro = paired_gradient_optimal_radius(nu).unwrap();
        let at = |x: f64| paired_gradient_curvature_gain(x, nu).unwrap();
        assert!(at(ro) > at(1.3 * ro) && at(ro) > at(ro / 1.3));
        assert!(at(ro) < 3.0);
        assert!(paired_gradient_curvature_gain(0.0, 0.0).is_err());
        assert!(paired_gradient_optimal_radius(0.0).is_err());
    }

    #[test]
    fn simpson_uniform_matches_the_weight_rule() {
        let h = 0.25_f64;
        let samples: Vec<f64> = (0..9).map(|i| (i as f64 * h).powi(3)).collect();
        let uniform = simpson_uniform(&samples, h).unwrap();
        let weights =
            crate::coherent_certificate::simpson_weights(samples.len(), 0.0, 2.0).unwrap();
        let dotted: f64 = samples.iter().zip(&weights).map(|(v, w)| v * w).sum();
        // The samples are exact multiples of 1/64, so the sum that is rounded
        // once is the integral of the cubic. The dot product rounds each of its
        // nine terms.
        assert_eq!(uniform, 4.0);
        assert!(
            (uniform - dotted).abs() <= 9.0 * f64::EPSILON * uniform,
            "sum {uniform} dot product {dotted}"
        );
        assert!(simpson_uniform(&[0.0, f64::NAN, 0.0], h).is_err());
        assert!(crate::coherent_certificate::simpson_weights(3, 0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn simpson_integrates_cubics_exactly() {
        let h = 0.25;
        let s: Vec<f64> = (0..9).map(|i| (i as f64 * h).powi(3)).collect();
        assert!((simpson_uniform(&s, h).unwrap() - 4.0).abs() < 1e-14);
        assert!(simpson_uniform(&s[..4], h).is_err());
    }
}
