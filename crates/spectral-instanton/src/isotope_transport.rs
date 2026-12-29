//! Positive spectral isotope transport: deterministic equal-action ray maps,
//! harmonic-whitened nonlinear ray transport, Rao–Blackwell radial elimination,
//! and defensive mixture variance bounds.
//!
//! Scope: positive equilibrium and constraint-preserving reactant path
//! partition ratios `Z_B / Z_A` (and the static factor in Bennett–Chandler
//! rates), **not** signed saddle contours, real-time flux, or coherent
//! transmission.
//!
//! Along a ray `x = r θ` with quartic ray actions `a_A u² + b_A u` and
//! `a_B u² + b_B u` (`u = r²`), setting `t = a_A u² + b_A u` and choosing
//! the positive equal-action root
//!
//! ```text
//! v² = 2 t / (b_B + √(b_B² + 4 a_B t))
//! ```
//!
//! cancels the entire exponential action residual and produces the exact
//! triangular spherical volume Jacobian
//!
//! ```text
//! J = (v² / u)^{d/2 − 1} √((b_A² + 4 a_A t) / (b_B² + 4 a_B t)).
//! ```
//!
//! Pairing with exact harmonic Hill/Schur whitening `x = A_2^{-1/2} z`,
//! `y = B_2^{-1/2} z'` yields `b_A = b_B` and guarantees strictly bounded
//! importance weights (hence finite variance in every finite dimension `d`),
//! even when pure harmonic scaling (`s⁴ < 1/2`) has infinite second moment.
//!
//! References:
//! - C. Jarzynski, Phys. Rev. E 65, 046122 (2002),
//!   doi:10.1103/PhysRevE.65.046122.
//! - T. Hesterberg, Technometrics 37, 185 (1995),
//!   doi:10.1080/00401706.1995.10484303.
//! - M. Ceriotti and T. E. Markland, J. Chem. Phys. 138, 014112 (2013),
//!   doi:10.1063/1.4772676.

use crate::erfcx_moments::{quartic_radial_sensitivities_wide, ERFCX_MOMENTS_MAX_ORDER};
use crate::error::SiError;
use crate::soft_mode::erfcx;
use rgsafemath_core::Interval;
use std::f64::consts::PI;

/// Exact equal-action quartic ray map and triangular spherical volume Jacobian.
///
/// Given `u = r² > 0`, ray quartic/quadratic coefficients `(a_src, b_src)` and
/// `(a_tgt, b_tgt)` (`a >= 0, b > 0`), and chart dimension `d >= 1`, returns
/// `(v_sq, jacobian)` where `a_tgt v⁴ + b_tgt v² = a_src u² + b_src u`.
pub fn equal_action_quartic_ray(
    u: f64,
    a_src: f64,
    b_src: f64,
    a_tgt: f64,
    b_tgt: f64,
    d: usize,
) -> Result<(f64, f64), SiError> {
    if !(u.is_finite()
        && u >= 0.0
        && a_src >= 0.0
        && a_tgt >= 0.0
        && b_src > 0.0
        && b_tgt > 0.0
        && d >= 1)
    {
        return Err(SiError::value(
            "invalid equal_action_quartic_ray parameters",
        ));
    }
    if u == 0.0 {
        return Ok((0.0, (b_src / b_tgt).powf(0.5 * d as f64)));
    }
    let t = a_src * u * u + b_src * u;
    let disc_src = b_src * b_src + 4.0 * a_src * t;
    let disc_tgt = b_tgt * b_tgt + 4.0 * a_tgt * t;
    let v_sq = 2.0 * t / (b_tgt + disc_tgt.sqrt());
    let ratio = v_sq / u;
    let jac = ratio.powf(0.5 * d as f64 - 1.0) * (disc_src / disc_tgt).sqrt();
    Ok((v_sq, jac))
}

/// Deterministic two-sided importance weight bounds for the harmonic-whitened
/// nonlinear ray map (`b_src = b_tgt`, dimension `d >= 2`) given the quartic
/// ray ratio `rho_q = a_src / a_tgt > 0`:
/// `[min(1, √rho_q)^{d/2}, max(1, √rho_q)^{d/2}]`.
pub fn whitened_ray_weight_bounds(rho_q: f64, d: usize) -> Result<(f64, f64), SiError> {
    if !(rho_q.is_finite() && rho_q > 0.0 && d >= 2) {
        return Err(SiError::value(
            "whitened_ray_weight_bounds requires rho_q > 0, d >= 2",
        ));
    }
    let s = rho_q.sqrt();
    let exp = 0.5 * d as f64;
    let lo = s.min(1.0).powf(exp);
    let hi = s.max(1.0).powf(exp);
    Ok((lo, hi))
}

/// Exact analytic radial integral `I(a, b) = ∫_0^∞ exp(−a u² − b u) du = √π / (2 √a) erfcx(b / (2 √a))`
/// used for Rao–Blackwell conditional radial elimination.
pub fn quartic_radial_integral(a: f64, b: f64) -> Result<f64, SiError> {
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b >= 0.0) {
        return Err(SiError::value(
            "quartic_radial_integral requires a > 0, b >= 0",
        ));
    }
    let s = 2.0 * a.sqrt();
    Ok((PI.sqrt() / s) * erfcx(b / s))
}

/// Certified outward enclosures of the signed sensitivity derivatives
/// `(-1)^k ∂^k/∂b^k I(a, b) = √π / (2 √a)^{k+1} F_k(b / (2 √a))` for
/// `k = 0..=max_order` (`max_order <= 64`).
///
/// Uses strict decreasing monotonicity of `F_k(x)` to enclose rounding of the
/// reduced coordinate `x = b / (2 √a)`, avoiding the multi-order accuracy loss
/// of naive forward differentiation at higher derivative orders.
pub fn quartic_radial_integral_sensitivities(
    a: f64,
    b: f64,
    max_order: usize,
) -> Result<Vec<Interval>, SiError> {
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b >= 0.0) {
        return Err(SiError::value(
            "quartic_radial_integral_sensitivities requires a > 0, b >= 0",
        ));
    }
    if max_order > ERFCX_MOMENTS_MAX_ORDER {
        return Err(SiError::value(
            "quartic_radial_integral_sensitivities requires max_order <= 64",
        ));
    }
    quartic_radial_sensitivities_wide(a, b, max_order)
        .ok_or_else(|| SiError::value("quartic_radial_integral_sensitivities failed or overflowed"))
}

/// Defensive mixture deterministic weight ceiling `1 / ε` when mixing fraction
/// `ε ∈ (0, 1]` of the original lighter-mass density with `1 − ε` of a mapped
/// proposal (`B ≥ A`).
pub fn defensive_mixture_weight_ceiling(eps: f64) -> Result<f64, SiError> {
    if !(eps.is_finite() && eps > 0.0 && eps <= 1.0) {
        return Err(SiError::value("defensive mixture eps must lie in (0, 1]"));
    }
    Ok(1.0 / eps)
}

/// Verified three-coordinate Fourier path benchmark (`q = c + √2(a cos νt + b sin νt)`,
/// `τ = 8`, `V = 0.1 q² + 0.03 q⁴`, `m: 1 → 2`) comparing direct FEP, equal-action
/// radial transport, and Rao–Blackwell analytic radial elimination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreeCoordIsotopeBenchmark {
    pub z_ratio: f64,
    pub cv2_direct: f64,
    pub cv2_equal_action_ray: f64,
    pub cv2_rao_blackwell: f64,
    pub ray_variance_reduction: f64,
    pub rb_variance_reduction: f64,
}

pub fn three_coord_fourier_benchmark() -> Result<ThreeCoordIsotopeBenchmark, SiError> {
    // Action: A_m(c, u) = τ (0.1 c² + 0.03 c⁴) + 0.36 u² + b_m(c) u,
    // where u = a² + b² ≥ 0, τ = 8, ν = 2π / τ, b_m(c) = τ (0.5 (m ν² + 0.2) + 0.18 c²).
    let tau = 8.0_f64;
    let nu = 2.0 * PI / tau;
    let a_q = 0.36_f64;
    let b_of = |m: f64, c: f64| tau * (0.5 * (m * nu * nu + 0.2) + 0.18 * c * c);
    let ac_of = |c: f64| tau * (0.1 * c * c + 0.03 * c.powi(4));

    // High-accuracy midpoint quadrature over c ∈ [0, 6] (even symmetry) and fine u ∈ [0, 6].
    let nc = 800usize;
    let nu_grid = 2400usize;
    let c_max = 6.0_f64;
    let u_max = 6.0_f64;
    let dc = c_max / nc as f64;
    let du = u_max / nu_grid as f64;

    let (mut z_a, mut z_b) = (0.0, 0.0);
    let (mut e2_direct, mut e2_ray, mut e2_rb) = (0.0, 0.0, 0.0);

    for ic in 0..nc {
        let c = (ic as f64 + 0.5) * dc;
        let ac = ac_of(c);
        let ba = b_of(1.0, c);
        let bb = b_of(2.0, c);
        let i_a = quartic_radial_integral(a_q, ba)?;
        let i_b = quartic_radial_integral(a_q, bb)?;
        let i_dir2 = quartic_radial_integral(a_q, 2.0 * bb - ba)?;
        let exp_ac = (-ac).exp();

        z_a += 2.0 * dc * exp_ac * i_a;
        z_b += 2.0 * dc * exp_ac * i_b;
        e2_direct += 2.0 * dc * exp_ac * i_dir2;
        e2_rb += 2.0 * dc * exp_ac * (i_b * i_b / i_a);

        // Conditional equal-action ray in u (2D radial plane a, b -> d = 2).
        let mut inner_ray = 0.0;
        for iu in 0..nu_grid {
            let u = (iu as f64 + 0.5) * du;
            let pa = (-a_q * u * u - ba * u).exp();
            let (_, j_ray) = equal_action_quartic_ray(u, a_q, ba, a_q, bb, 2)?;
            inner_ray += du * pa * j_ray * j_ray;
        }
        e2_ray += 2.0 * dc * exp_ac * inner_ray;
    }
    let z_ratio = z_b / z_a;
    let r2 = z_ratio * z_ratio;
    let cv2_direct = (e2_direct / z_a) / r2 - 1.0;
    let cv2_ray = (e2_ray / z_a) / r2 - 1.0;
    let cv2_rb = (e2_rb / z_a) / r2 - 1.0;
    Ok(ThreeCoordIsotopeBenchmark {
        z_ratio,
        cv2_direct,
        cv2_equal_action_ray: cv2_ray,
        cv2_rao_blackwell: cv2_rb,
        ray_variance_reduction: cv2_direct / cv2_ray,
        rb_variance_reduction: cv2_direct / cv2_rb,
    })
}

/// Deterministic higher-dimensional (`d = 2K` zero-centroid Fourier modes)
/// harmonic-whitened nonlinear ray vs unwhitened ray vs direct FEP comparison
/// using exact Box–Muller / rejection draws from the positive quartic Fourier law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HighDimFourierTransport {
    pub k_pairs: usize,
    pub dim: usize,
    pub samples: usize,
    pub log_z_whitened: f64,
    pub cv2_direct: f64,
    pub cv2_unwhitened_ray: f64,
    pub cv2_whitened_ray: f64,
    pub whitened_weight_min: f64,
    pub whitened_weight_max: f64,
}

struct Lcg(u64);
impl Lcg {
    fn next_u01(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_u01();
        let u2 = self.next_u01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Evaluate positive zero-centroid `V(q) = 0.1 q² + 0.03 q⁴` (`τ = 8`, `m: 1 → 2`)
/// across `k_pairs` Fourier sine/cosine pairs (`d = 2 k_pairs` coordinates)
/// using exact trapezoidal quadrature on `4 K + 1` nodes.
pub fn high_dim_fourier_transport_benchmark(
    k_pairs: usize,
    n_samples: usize,
    seed: u64,
) -> Result<HighDimFourierTransport, SiError> {
    if k_pairs == 0 || n_samples < 100 {
        return Err(SiError::value(
            "invalid high_dim_fourier_transport_benchmark args",
        ));
    }
    let tau = 8.0_f64;
    let nu = 2.0 * PI / tau;
    let d = 2 * k_pairs;
    let n_grid = 4 * k_pairs + 1;

    // Harmonic eigenvalues λ_k(m) = τ (m (k ν)² + 0.2) / 2, variance σ_k²(m) = 1 / (2 λ_k(m)).
    let mut lam_a = Vec::with_capacity(k_pairs);
    let mut lam_b = Vec::with_capacity(k_pairs);
    let mut log_det_ratio = 0.0;
    for k in 1..=k_pairs {
        let om2 = (k as f64 * nu).powi(2);
        let la = 0.5 * tau * (1.0 * om2 + 0.2);
        let lb = 0.5 * tau * (2.0 * om2 + 0.2);
        lam_a.push(la);
        lam_b.push(lb);
        // Each pair (a_k, b_k) contributes sqrt(la / lb)^2 = la / lb to det(B_2^{-1/2} A_2^{1/2}).
        log_det_ratio += (la / lb).ln();
    }

    // Precompute cos/sin basis on 4K+1 uniform quadrature nodes.
    let mut cos_tab = vec![0.0; n_grid * k_pairs];
    let mut sin_tab = vec![0.0; n_grid * k_pairs];
    for g in 0..n_grid {
        let theta = 2.0 * PI * g as f64 / n_grid as f64;
        for k in 0..k_pairs {
            let ang = (k + 1) as f64 * theta;
            cos_tab[g * k_pairs + k] = std::f64::consts::SQRT_2 * ang.cos();
            sin_tab[g * k_pairs + k] = std::f64::consts::SQRT_2 * ang.sin();
        }
    }

    let quartic_action = |a_c: &[f64], b_c: &[f64]| -> f64 {
        let mut sum = 0.0;
        for g in 0..n_grid {
            let mut q = 0.0;
            for k in 0..k_pairs {
                q += a_c[k] * cos_tab[g * k_pairs + k] + b_c[k] * sin_tab[g * k_pairs + k];
            }
            let q2 = q * q;
            sum += q2 * q2;
        }
        0.03 * tau * sum / n_grid as f64
    };

    let mut rng = Lcg(seed);
    let mut a_c = vec![0.0; k_pairs];
    let mut b_c = vec![0.0; k_pairs];
    let mut a_wh = vec![0.0; k_pairs];
    let mut b_wh = vec![0.0; k_pairs];

    let mut log_w_dir = Vec::with_capacity(n_samples);
    let mut log_w_ray = Vec::with_capacity(n_samples);
    let mut log_w_wh = Vec::with_capacity(n_samples);
    let mut wh_j_min = f64::INFINITY;
    let mut wh_j_max = 0.0_f64;

    // Exact rejection sampling from source law exp(-Σ λ_{A,k} (a_k² + b_k²) - Q_4).
    let mut accepted = 0usize;
    while accepted < n_samples {
        let mut quad_a = 0.0;
        let mut quad_b = 0.0;
        let mut r2 = 0.0;
        for k in 0..k_pairs {
            let sig = (0.5 / lam_a[k]).sqrt();
            let ak = sig * rng.next_normal();
            let bk = sig * rng.next_normal();
            a_c[k] = ak;
            b_c[k] = bk;
            let p2 = ak * ak + bk * bk;
            r2 += p2;
            quad_a += lam_a[k] * p2;
            quad_b += lam_b[k] * p2;
        }
        let q4_a = quartic_action(&a_c, &b_c);
        if rng.next_u01() <= (-q4_a).exp() {
            accepted += 1;
            // 1. Direct FEP: exp(A - B) = exp(quad_a - quad_b).
            log_w_dir.push(quad_a - quad_b);

            // 2. Unwhitened equal-action ray in physical coordinates:
            //    a_A u² + b_A u = q4_a + quad_a, b_A = quad_a / r2, a_A = q4_a / r2².
            let a_ray = q4_a / (r2 * r2);
            let ba_ray = quad_a / r2;
            let bb_ray = quad_b / r2;
            let (_, j_ray) = equal_action_quartic_ray(r2, a_ray, ba_ray, a_ray, bb_ray, d)?;
            log_w_ray.push(j_ray.ln());

            // 3. Harmonic-whitened nonlinear ray:
            //    z = A_2^{1/2} x -> y_lin = B_2^{-1/2} z = sqrt(la/lb) x has identical quadratic
            //    action `quad_a`, and quartic action q4_b = quartic_action(y_lin).
            for k in 0..k_pairs {
                let s = (lam_a[k] / lam_b[k]).sqrt();
                a_wh[k] = s * a_c[k];
                b_wh[k] = s * b_c[k];
            }
            let q4_b = quartic_action(&a_wh, &b_wh);
            // In whitened radius u = 1: source action is q4_a * 1² + quad_a * 1,
            // target action is q4_b * v⁴ + quad_a * v².
            let (_, j_wh) = equal_action_quartic_ray(1.0, q4_a, quad_a, q4_b, quad_a, d)?;
            wh_j_min = wh_j_min.min(j_wh);
            wh_j_max = wh_j_max.max(j_wh);
            log_w_wh.push(log_det_ratio + j_wh.ln());
        }
    }

    let stats = |lw: &[f64]| -> (f64, f64) {
        let m = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let s1: f64 = lw.iter().map(|&v| (v - m).exp()).sum::<f64>() / lw.len() as f64;
        let s2: f64 = lw.iter().map(|&v| (2.0 * (v - m)).exp()).sum::<f64>() / lw.len() as f64;
        (m + s1.ln(), (s2 / (s1 * s1) - 1.0).max(0.0))
    };
    let (_, cv2_dir) = stats(&log_w_dir);
    let (_, cv2_ray) = stats(&log_w_ray);
    let (log_z_wh, cv2_wh) = stats(&log_w_wh);

    Ok(HighDimFourierTransport {
        k_pairs,
        dim: d,
        samples: n_samples,
        log_z_whitened: log_z_wh,
        cv2_direct: cv2_dir,
        cv2_unwhitened_ray: cv2_ray,
        cv2_whitened_ray: cv2_wh,
        whitened_weight_min: wh_j_min,
        whitened_weight_max: wh_j_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_coord_isotope_transport_reproduces_exact_ratio_and_variance_reductions() {
        let res = three_coord_fourier_benchmark().unwrap();
        assert!((res.z_ratio - 0.617244365822).abs() < 1e-6);
        assert!((res.cv2_direct - 0.1686994).abs() < 5e-4);
        assert!((res.cv2_equal_action_ray - 0.0030147).abs() < 5e-5);
        assert!((res.cv2_rao_blackwell - 0.0022632).abs() < 5e-5);
        assert!(res.ray_variance_reduction > 54.0);
        assert!(res.rb_variance_reduction > 73.0);
    }

    #[test]
    fn high_dim_whitened_ray_crushes_direct_fep_variance_with_bounded_weights() {
        let res = high_dim_fourier_transport_benchmark(8, 2000, 17).unwrap();
        assert!(res.cv2_whitened_ray < res.cv2_unwhitened_ray);
        assert!(res.cv2_unwhitened_ray < 0.05 * res.cv2_direct);
        assert!(res.whitened_weight_min > 0.0 && res.whitened_weight_max.is_finite());
        let (lo, hi) = whitened_ray_weight_bounds(0.5, 16).unwrap();
        assert!(lo > 0.0 && hi == 1.0);
    }

    #[test]
    fn quartic_radial_sensitivities_remain_tight_through_order_8_over_774_profile_points() {
        let tau = 8.0_f64;
        let nu = 2.0 * PI / tau;
        let a_q = 0.36_f64;
        let mut count = 0usize;
        let mut max_rel_width = 0.0_f64;
        for &m in &[1.0_f64, 2.0] {
            for idx in 0..129 {
                let c = 6.0 * (idx as f64) / 128.0;
                let b = tau * (0.5 * (m * nu * nu + 0.2) + 0.18 * c * c);
                let sens = quartic_radial_integral_sensitivities(a_q, b, 8).unwrap();
                let fast_i0 = quartic_radial_integral(a_q, b).unwrap();
                assert!(
                    fast_i0 >= sens[0].lo.next_down().next_down()
                        && fast_i0 <= sens[0].hi.next_up().next_up()
                );
                for &k in &[2usize, 4, 8] {
                    let iv = sens[k];
                    assert!(iv.lo > 0.0 && iv.hi.is_finite() && iv.lo <= iv.hi);
                    let rel = (iv.hi - iv.lo) / iv.lo;
                    if rel > max_rel_width {
                        max_rel_width = rel;
                    }
                    count += 1;
                }
            }
        }
        assert_eq!(count, 774);
        assert!(
            max_rel_width < 6.7e-14,
            "max relative width {max_rel_width:e} exceeded 6.7e-14"
        );
    }
}
