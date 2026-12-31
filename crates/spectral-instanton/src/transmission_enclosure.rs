//! Deterministic positive forbidden-region transfer-matrix enclosures,
//! Boonserm–Visser relative scattering bounds, and amplitude-aware Goswami
//! multiplier envelopes.
//!
//! 1. **Monotone forbidden-region transfer enclosure:** for the real 1D
//!    Schrödinger transfer generator `G(x) = [[0, k], [2(V(x) − E)/(ħ² k), 0]]`
//!    inside a classically forbidden core `E ≤ V⁻(x) ≤ V(x) ≤ V⁺(x)`, every
//!    generator is entrywise nonnegative, so Picard/Volterra iteration
//!    preserves `M⁻ ≤ M ≤ M⁺` entrywise. Using a linear chord enclosure
//!    `± Δ² sup|V''| / 8` per cell and the cancellation-free det-1 identity
//!    `T = 4 / (‖M‖_F² + 2)` yields second-order deterministic transmission
//!    enclosures.
//! 2. **Boonserm–Visser relative scattering bound:**
//!    `sech²(χ_0 + L) ≤ T ≤ sech²(max(0, χ_0 − L))` with
//!    `χ_0 = acosh(1 / √T_0)` and `L = ½ ∫ |Δk²| |ψ_0|² dx`.
//! 3. **Amplitude-aware Goswami multiplier:** for positive interior measure
//!    `I_s(τ) = ∫ exp[(τ d − W(d))/ħ] dd` and `ℓ(d) = ln A(d)` satisfying
//!    `m ≤ ℓ''(d) ≤ M`, the exact multiplier `G_A / G_s = E_{ν_s} exp[ℓ(d) − ℓ(d_*)]`
//!    is sandwiched between quadratic-tilt expectations without fitting.
//!
//! Reference:
//! - P. Boonserm and M. Visser, J. Phys. A: Math. Theor. 42, 045301 (2009),
//!   doi:10.1088/1751-8113/42/4/045301.

use crate::error::SiError;

/// Exact 2×2 real transfer matrix `[[a, b], [c, d]]` (`det = 1` for exact transport).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transfer2x2 {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
}

impl Transfer2x2 {
    pub fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.b * rhs.c,
            b: self.a * rhs.b + self.b * rhs.d,
            c: self.c * rhs.a + self.d * rhs.c,
            d: self.c * rhs.b + self.d * rhs.d,
        }
    }

    /// Frobenius norm squared `‖M‖_F² = a² + b² + c² + d²`.
    pub fn frob_sq(self) -> f64 {
        self.a * self.a + self.b * self.b + self.c * self.c + self.d * self.d
    }

    /// Cancellation-free equal-lead transmission `T = 4 / (‖M‖_F² + 2)` for a
    /// real unimodular transfer matrix in the `(ψ, ψ'/k)` basis.
    pub fn transmission_equal_leads(self) -> f64 {
        4.0 / (self.frob_sq() + 2.0)
    }
}

/// Transfer matrix of a constant forbidden potential `q = 2(V − E) / ħ² ≥ 0`
/// over step `dx` in the `(ψ, ψ'/k)` basis.
pub fn constant_forbidden_transfer(q: f64, dx: f64, k: f64) -> Transfer2x2 {
    if q <= 0.0 {
        return Transfer2x2 {
            a: 1.0,
            b: k * dx,
            c: 0.0,
            d: 1.0,
        };
    }
    let kappa = q.sqrt();
    let theta = kappa * dx;
    let ch = rgsafemath_core::cosh_certified(theta);
    let sh = rgsafemath_core::sinh_certified(theta);
    Transfer2x2 {
        a: ch,
        b: (k / kappa) * sh,
        c: (kappa / k) * sh,
        d: ch,
    }
}

/// Positive Volterra series transfer matrix for a nonnegative linear
/// coefficient `q(t) = q0 + q1 * t ≥ 0` on `[0, dx]` in the `(ψ, ψ'/k)` basis,
/// truncated rigorously with factorial tail majorant `Q^n / (2n)!`.
///
/// Solves `y''(t) = q(t) y(t)` with initial pairs `(1, 0)` and `(0, k)`.
pub fn linear_forbidden_transfer(q0: f64, q1: f64, dx: f64, k: f64) -> Transfer2x2 {
    // Represent polynomial coefficients p_n(t) = Σ c_m t^m for the Volterra iterates:
    // p_{n+1}(t) = ∫_0^t (t - s) (q0 + q1 s) p_n(s) ds.
    let eval_fundamental = |init_const: f64, init_lin: f64| -> (f64, f64) {
        let mut poly = if init_const != 0.0 {
            vec![init_const]
        } else {
            vec![0.0, init_lin]
        };
        let mut val = if init_const != 0.0 {
            init_const
        } else {
            init_lin * dx
        };
        let mut deriv = if init_const != 0.0 { 0.0 } else { init_lin };
        for _iter in 0..14 {
            // Multiply by (q0 + q1 s) and integrate twice from 0 to t.
            let mut next = vec![0.0; poly.len() + 3];
            for (deg, &c) in poly.iter().enumerate() {
                if c == 0.0 {
                    continue;
                }
                let d0 = deg + 2;
                next[d0] += c * q0 / ((deg + 1) * (deg + 2)) as f64;
                let d1 = deg + 3;
                next[d1] += c * q1 / ((deg + 2) * (deg + 3)) as f64;
            }
            let mut term_v = 0.0;
            let mut term_d = 0.0;
            let mut p_dx = 1.0;
            for (deg, &c) in next.iter().enumerate() {
                if deg > 0 {
                    term_d += c * (deg as f64) * p_dx;
                    p_dx *= dx;
                }
                term_v += c * p_dx;
            }
            val += term_v;
            deriv += term_d;
            poly = next;
            if term_v.abs() <= 1e-16 * val.abs().max(1.0)
                && term_d.abs() <= 1e-16 * deriv.abs().max(1.0)
            {
                break;
            }
        }
        (val, deriv)
    };
    let (y1, y1p) = eval_fundamental(1.0, 0.0);
    let (y2, y2p) = eval_fundamental(0.0, k);
    Transfer2x2 {
        a: y1,
        b: y2,
        c: y1p / k,
        d: y2p / k,
    }
}

/// Deterministic forbidden-core transmission enclosure `[T_lo, T_hi]` for a
/// barrier `V(x) ≥ E` on `[x_l, x_r]` using linear cell chords `± Δ² sup|V''| / 8`
/// and entrywise monotone Volterra transfer propagation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForbiddenEnclosure {
    pub t_lo: f64,
    pub t_hi: f64,
    pub t_mid_geom: f64,
    pub rel_width: f64,
}

pub fn forbidden_core_enclosure<F: Fn(f64) -> f64>(
    v_fn: F,
    v2_sup: f64,
    x_l: f64,
    x_r: f64,
    energy: f64,
    hbar: f64,
    n_cells: usize,
) -> Result<ForbiddenEnclosure, SiError> {
    if !(x_r > x_l
        && energy > 0.0
        && hbar > 0.0
        && v2_sup >= 0.0
        && n_cells >= 2
        && v2_sup.is_finite())
    {
        return Err(SiError::value("invalid forbidden_core_enclosure arguments"));
    }
    let k = (2.0 * energy).sqrt() / hbar;
    let dx = (x_r - x_l) / n_cells as f64;
    let chord_pad = 0.125 * dx * dx * v2_sup;
    let scale = 2.0 / (hbar * hbar);

    let mut m_lo = Transfer2x2::identity();
    let mut m_hi = Transfer2x2::identity();
    for i in 0..n_cells {
        let xa = x_l + i as f64 * dx;
        let xb = xa + dx;
        let va = v_fn(xa);
        let vb = v_fn(xb);
        // Linear lower/upper chord bounds on V(x) - E, clipped below at 0 for monotonicity.
        let qa_lo = (scale * (va - chord_pad - energy)).max(0.0);
        let qb_lo = (scale * (vb - chord_pad - energy)).max(0.0);
        let qa_hi = (scale * (va + chord_pad - energy)).max(0.0);
        let qb_hi = (scale * (vb + chord_pad - energy)).max(0.0);

        let cell_lo = linear_forbidden_transfer(qa_lo, (qb_lo - qa_lo) / dx, dx, k);
        let cell_hi = linear_forbidden_transfer(qa_hi, (qb_hi - qa_hi) / dx, dx, k);
        m_lo = cell_lo.mul(m_lo);
        m_hi = cell_hi.mul(m_hi);
    }

    // Monotonicity: M_lo <= M <= M_hi entrywise => ‖M_lo‖_F ≤ ‖M‖_F ≤ ‖M_hi‖_F
    // => T(M_hi) ≤ T(M) ≤ T(M_lo).
    let t_lo = m_hi.transmission_equal_leads();
    let t_hi = m_lo.transmission_equal_leads();
    let t_mid_geom = (t_lo * t_hi).sqrt();
    let rel_width = (t_hi - t_lo) / t_mid_geom;
    Ok(ForbiddenEnclosure {
        t_lo,
        t_hi,
        t_mid_geom,
        rel_width,
    })
}

/// Boonserm–Visser relative scattering enclosure around a reference transmission
/// `t0 ∈ (0, 1]` given `l_int = ½ ∫ |Δk²| |ψ_0|² dx ≥ 0`:
/// `sech²(χ_0 + L) ≤ T ≤ sech²(max(0, χ_0 − L))`, `χ_0 = acosh(1 / √T_0)`.
pub fn boonserm_visser_bound(t0: f64, l_int: f64) -> Result<(f64, f64), SiError> {
    if !(t0.is_finite() && t0 > 0.0 && t0 <= 1.0 && l_int.is_finite() && l_int >= 0.0) {
        return Err(SiError::value("invalid boonserm_visser_bound inputs"));
    }
    // sinh²χ_0 = (1 − T_0) / T_0 keeps the digits of a transmission near one.
    let chi0 = rgsafemath_core::asinh_certified(((1.0 - t0) / t0).sqrt());
    let t_lo = 1.0 / rgsafemath_core::cosh_certified(chi0 + l_int).powi(2);
    let t_hi = 1.0 / rgsafemath_core::cosh_certified((chi0 - l_int).max(0.0)).powi(2);
    Ok((t_lo, t_hi))
}

/// Exact amplitude-aware Goswami multiplier sandwich for a normalized positive
/// interior measure `ν_s` (weights `w_i` summing to 1 at depths `d_i`) when
/// `ℓ(d) = ln A(d)` has slope `c = ℓ'(d_*)` and curvature bounds
/// `m_curv ≤ ℓ''(d) ≤ M_curv`:
/// `E exp[c δ + ½ m δ²] ≤ G_A / G_s ≤ E exp[c δ + ½ M δ²]`, `δ = d − d_*`.
pub fn amplitude_tilt_sandwich(
    depths: &[f64],
    norm_weights: &[f64],
    d_star: f64,
    slope_c: f64,
    m_curv: f64,
    cap_m_curv: f64,
) -> Result<(f64, f64), SiError> {
    if depths.is_empty()
        || depths.len() != norm_weights.len()
        || !(d_star.is_finite()
            && slope_c.is_finite()
            && m_curv.is_finite()
            && cap_m_curv.is_finite()
            && m_curv <= cap_m_curv)
    {
        return Err(SiError::value("invalid amplitude_tilt_sandwich inputs"));
    }
    let (mut lo, mut hi) = (0.0, 0.0);
    for (&d, &w) in depths.iter().zip(norm_weights) {
        let delta = d - d_star;
        lo += w * rgsafemath_core::exp_certified(slope_c * delta + 0.5 * m_curv * delta * delta);
        hi +=
            w * rgsafemath_core::exp_certified(slope_c * delta + 0.5 * cap_m_curv * delta * delta);
    }
    Ok((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forbidden_core_linear_enclosure_refines_at_second_order_and_brackets_gaussian() {
        // Gaussian barrier V(x) = exp(-x²), E = 0.2, ħ = 0.2; turning points ±sqrt(ln 5).
        // Global bound |V''(x)| = |(4 x² - 2) exp(-x²)| <= 2.0.
        let energy = 0.2;
        let hbar = 0.2;
        let x_turn = (1.0_f64 / energy).ln().sqrt();
        let v_fn = |x: f64| (-x * x).exp();

        let enc128 =
            forbidden_core_enclosure(v_fn, 2.0, -x_turn, x_turn, energy, hbar, 128).unwrap();
        let enc512 =
            forbidden_core_enclosure(v_fn, 2.0, -x_turn, x_turn, energy, hbar, 512).unwrap();
        let enc2048 =
            forbidden_core_enclosure(v_fn, 2.0, -x_turn, x_turn, energy, hbar, 2048).unwrap();

        // Nested monotonicity and exact O(n^{-2}) second-order refinement (~16x per 4x cells).
        assert!(enc128.t_lo <= enc512.t_lo && enc512.t_lo <= enc2048.t_lo);
        assert!(enc2048.t_hi <= enc512.t_hi && enc512.t_hi <= enc128.t_hi);
        let ratio = enc512.rel_width / enc2048.rel_width;
        assert!(ratio > 14.0 && ratio < 18.0, "expected ~16x, got {ratio}");
        assert!(enc2048.rel_width < 3e-5, "rel_width={}", enc2048.rel_width);
    }

    #[test]
    fn boonserm_visser_bound_keeps_a_small_reflection() {
        // `sech²(acosh(1 / √T_0) + 0.01)` at `T_0 = 1 - 2^-53`.
        let (lo, _) = boonserm_visser_bound(1.0 - 0.5 * f64::EPSILON, 0.01).unwrap();
        assert!((lo - 0.999_900_006_455_582_6).abs() < 1e-15, "{lo}");
    }

    #[test]
    fn boonserm_visser_and_amplitude_tilt_bounds_hold() {
        let (lo, hi) = boonserm_visser_bound(0.4, 0.05).unwrap();
        assert!(lo < 0.4 && 0.4 < hi && hi <= 1.0);

        // Quadratic ℓ(d) = 0.2 δ - 0.15 δ² + 0.02 δ³ on δ ∈ [-0.5, 0.5] => ℓ'' ∈ [-0.36, -0.24].
        let depths: Vec<f64> = (-20..=20).map(|i| 0.025 * i as f64).collect();
        let raw_w: Vec<f64> = depths.iter().map(|&d| (-4.0 * d * d).exp()).collect();
        let sum_w: f64 = raw_w.iter().sum();
        let w: Vec<f64> = raw_w.iter().map(|x| x / sum_w).collect();
        let exact: f64 = depths
            .iter()
            .zip(&w)
            .map(|(&d, &wi)| wi * (0.2 * d - 0.15 * d * d + 0.02 * d.powi(3)).exp())
            .sum();
        let (alo, ahi) = amplitude_tilt_sandwich(&depths, &w, 0.0, 0.2, -0.36, -0.24).unwrap();
        assert!(alo <= exact && exact <= ahi, "{alo} <= {exact} <= {ahi}");
    }
}
