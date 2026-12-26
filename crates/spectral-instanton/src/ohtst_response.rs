//! Finite-temperature geometric relaxation response of the optimal hyperplanar
//! transition state (OH-TST).
//!
//! Let `L(β, θ) = ln Z_plane(β, θ) = ln ∫ exp(−β V(q(θ, y))) dy` on a
//! mass-weighted hyperplane parameterized by offset `s` and unit normal `n`
//! (`θ = (s, φ)` in 2D with `n = (cos φ, sin φ)`). At a smooth nondegenerate
//! local minimum of `L(β, ·)` with positive-definite Hessian `H = ∇²_θ L` and
//! mixed temperature derivative `c = ∂_β ∇_θ L = β Cov(V, ∇_θ V)`:
//!
//! ```text
//! θ'(β) = −H⁻¹ c,
//! L_opt'(β) = −E[V],
//! L_opt''(β) = Var(V) − cᵀ H⁻¹ c.
//! ```
//!
//! The second term `cᵀ H⁻¹ c ≥ 0` is an exact, parameter-free geometric
//! relaxation correction to the frozen-plane thermal curvature `Var(V)`.
//!
//! References:
//! - G. H. Jóhannesson and H. Jónsson, J. Chem. Phys. 115, 9644 (2001),
//!   doi:10.1063/1.1415499.
//! - J. O. Richardson and S. C. Althorpe, J. Chem. Phys. 131, 214106 (2009),
//!   doi:10.1063/1.3267318.

use crate::error::SiError;
use crate::linalg;
use crate::quad::gauss_legendre_rule;
use rgsafemath_core::{atan2_certified, exp_certified, ln_certified, sincos_certified, tanh_certified};

/// Smooth 2D potential energy surface `V(x, y)` with analytical gradient and
/// Hessian used for exact OH-TST hyperplanar integration and geometric response.
pub trait Potential2D {
    /// Returns `(V, [Vx, Vy], [Vxx, Vxy, Vyy])` at `(x, y)`.
    fn eval_jet(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 3]);
}

/// Skewed double-well benchmark from `rgflux` OH-TST documentation:
/// `V(x, y) = (x² − 1)² + 2 (1 + 0.8 tanh(2 x)) (y − x)²`.
#[derive(Debug, Clone, Copy)]
pub struct SkewedDoubleWell {
    pub k_perp: f64,
    pub skew_amp: f64,
    pub skew_rate: f64,
}

impl Default for SkewedDoubleWell {
    fn default() -> Self {
        Self {
            k_perp: 2.0,
            skew_amp: 0.8,
            skew_rate: 2.0,
        }
    }
}

impl Potential2D for SkewedDoubleWell {
    fn eval_jet(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 3]) {
        let u = x * x - 1.0;
        let v1 = u * u;
        let dv1 = 4.0 * x * u;
        let d2v1 = 12.0 * x * x - 4.0;

        let z = self.skew_rate * x;
        let th = tanh_certified(z);
        let sech2 = 1.0 - th * th;
        let g = self.k_perp * (1.0 + self.skew_amp * th);
        let dg = self.k_perp * self.skew_amp * self.skew_rate * sech2;
        let d2g = -2.0 * self.skew_rate * th * dg;

        let d = y - x;
        let d2 = d * d;
        let v = v1 + g * d2;
        let vx = dv1 + dg * d2 - 2.0 * g * d;
        let vy = 2.0 * g * d;
        let vxx = d2v1 + d2g * d2 - 4.0 * dg * d + 2.0 * g;
        let vxy = 2.0 * dg * d - 2.0 * g;
        let vyy = 2.0 * g;
        (v, [vx, vy], [vxx, vxy, vyy])
    }
}

/// Hyperplanar free-energy derivatives and thermal curvature at `(s, phi)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneStats {
    pub beta: f64,
    pub s: f64,
    pub phi: f64,
    pub log_z: f64,
    pub mean_v: f64,
    pub var_v: f64,
    pub grad_theta: [f64; 2],
    /// Row-major `2 × 2` Hessian `H = ∇²_θ L`.
    pub hess_theta: [f64; 4],
    /// Mixed temperature derivative `c = ∂_β ∇_θ L = β Cov(V, ∇_θ V)` at stationarity.
    pub c_beta: [f64; 2],
}

/// Result of optimizing the dividing hyperplane and computing its exact
/// finite-temperature geometric relaxation response.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OhtstResponse {
    pub stats: PlaneStats,
    /// Fixed saddle-plane (`s = 0, phi = 0`) log partition function.
    pub fixed_plane_log_z: f64,
    /// Ratio `Z_opt / Z_fixed = exp(L_opt − L_fixed) ≤ 1`.
    pub flux_ratio: f64,
    /// First-order plane drift `θ'(β) = −H⁻¹ c = [ds/dβ, dφ/dβ]`.
    pub theta_prime: [f64; 2],
    /// Frozen-plane thermal curvature `Var(V)`.
    pub frozen_curvature: f64,
    /// Exact nonnegative geometric relaxation shift `cᵀ H⁻¹ c`.
    pub relaxation_shift: f64,
    /// Optimized thermal curvature `L_opt''(β) = Var(V) − cᵀ H⁻¹ c`.
    pub optimized_curvature: f64,
}

/// Evaluate `L(β, s, φ)` and its exact `(s, φ)` gradient, Hessian, and
/// temperature cross-derivative `c = ∂_β ∇_θ L` on the hyperplane
/// `q(s, φ, y) = s n(φ) + y t(φ)` with `n = (cos φ, sin φ)` and
/// `t = (−sin φ, cos φ)`.
pub fn evaluate_plane_2d<P: Potential2D>(
    pes: &P,
    beta: f64,
    s: f64,
    phi: f64,
    y_half: f64,
    n_quad: usize,
) -> Result<PlaneStats, SiError> {
    if !(beta.is_finite() && beta > 0.0 && y_half.is_finite() && y_half > 0.0 && n_quad >= 16) {
        return Err(SiError::value("invalid evaluate_plane_2d arguments"));
    }
    let rule = gauss_legendre_rule(n_quad)?;
    let (sp, cp) = sincos_certified(phi);
    let n_vec = [cp, sp];
    let t_vec = [-sp, cp];

    // Pre-pass for overflow-safe log-sum-exp shift.
    let mut vals = Vec::with_capacity(n_quad);
    let mut min_v = f64::INFINITY;
    for (&xi, &wi) in rule.nodes.iter().zip(&rule.weights) {
        let y = y_half * xi;
        let w = y_half * wi;
        let qx = s * n_vec[0] + y * t_vec[0];
        let qy = s * n_vec[1] + y * t_vec[1];
        let (v, g, h) = pes.eval_jet(qx, qy);
        if v < min_v {
            min_v = v;
        }
        // Coordinate derivatives along the transported plane chart:
        // ∂q/∂s = n, ∂q/∂φ = s t − y n, ∂²q/∂s∂φ = t, ∂²q/∂φ² = −(s n + y t) = −q.
        let dq_s = n_vec;
        let dq_phi = [s * t_vec[0] - y * n_vec[0], s * t_vec[1] - y * n_vec[1]];
        let d2q_sphi = t_vec;
        let d2q_phiphi = [-qx, -qy];

        let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
        let quad = |a: [f64; 2], b: [f64; 2]| {
            h[0] * a[0] * b[0] + h[1] * (a[0] * b[1] + a[1] * b[0]) + h[2] * a[1] * b[1]
        };

        let vs = dot(g, dq_s);
        let vp = dot(g, dq_phi);
        let vss = quad(dq_s, dq_s);
        let vsp = quad(dq_s, dq_phi) + dot(g, d2q_sphi);
        let vpp = quad(dq_phi, dq_phi) + dot(g, d2q_phiphi);
        vals.push((w, v, vs, vp, vss, vsp, vpp));
    }

    let mut z_shift = 0.0;
    let (mut e_v, mut e_v2) = (0.0, 0.0);
    let (mut e_vs, mut e_vp) = (0.0, 0.0);
    let (mut e_v_vs, mut e_v_vp) = (0.0, 0.0);
    let (mut e_vs2, mut e_vs_vp, mut e_vp2) = (0.0, 0.0, 0.0);
    let (mut e_vss, mut e_vsp, mut e_vpp) = (0.0, 0.0, 0.0);

    for &(w, v, vs, vp, vss, vsp, vpp) in &vals {
        let bw = w * exp_certified(-beta * (v - min_v));
        z_shift += bw;
        e_v += bw * v;
        e_v2 += bw * v * v;
        e_vs += bw * vs;
        e_vp += bw * vp;
        e_v_vs += bw * v * vs;
        e_v_vp += bw * v * vp;
        e_vs2 += bw * vs * vs;
        e_vs_vp += bw * vs * vp;
        e_vp2 += bw * vp * vp;
        e_vss += bw * vss;
        e_vsp += bw * vsp;
        e_vpp += bw * vpp;
    }
    if !(z_shift.is_finite() && z_shift > 0.0) {
        return Err(SiError::runtime("non-positive plane partition integral"));
    }
    let inv_z = 1.0 / z_shift;
    let log_z = ln_certified(z_shift) - beta * min_v;
    let mean_v = e_v * inv_z;
    let var_v = (e_v2 * inv_z - mean_v * mean_v).max(0.0);
    let m_vs = e_vs * inv_z;
    let m_vp = e_vp * inv_z;

    let grad_theta = [-beta * m_vs, -beta * m_vp];
    let b2 = beta * beta;
    let h00 = b2 * (e_vs2 * inv_z - m_vs * m_vs) - beta * (e_vss * inv_z);
    let h01 = b2 * (e_vs_vp * inv_z - m_vs * m_vp) - beta * (e_vsp * inv_z);
    let h11 = b2 * (e_vp2 * inv_z - m_vp * m_vp) - beta * (e_vpp * inv_z);

    // Exact ∂_β ∇_θ L = −E[∇_θ V] + β Cov(V, ∇_θ V) (reduces to β Cov(V, ∇_θ V) at stationarity).
    let cov_v_vs = e_v_vs * inv_z - mean_v * m_vs;
    let cov_v_vp = e_v_vp * inv_z - mean_v * m_vp;
    let c_beta = [-m_vs + beta * cov_v_vs, -m_vp + beta * cov_v_vp];

    Ok(PlaneStats {
        beta,
        s,
        phi,
        log_z,
        mean_v,
        var_v,
        grad_theta,
        hess_theta: [h00, h01, h01, h11],
        c_beta,
    })
}

/// Optimize the 2D dividing hyperplane `θ = (s, φ)` to minimize `L(β, θ)` via
/// damped Newton steps and evaluate the exact finite-temperature geometric
/// relaxation response `θ'(β) = −H⁻¹ c` and `L_opt''(β) = Var(V) − cᵀ H⁻¹ c`.
pub fn optimize_ohtst_plane_2d<P: Potential2D>(
    pes: &P,
    beta: f64,
    s_init: f64,
    phi_init: f64,
    y_half: f64,
    n_quad: usize,
) -> Result<OhtstResponse, SiError> {
    // Fixed harmonic-saddle dividing plane: passes through the saddle (0, 0)
    // with unit normal aligned to the unstable Hessian eigenvector.
    let (_, _, h0) = pes.eval_jet(0.0, 0.0);
    let h0_mat = [h0[0], h0[1], h0[1], h0[2]];
    let (_, h0_vecs) = linalg::eigh(&h0_mat, 2)?;
    let phi_saddle = atan2_certified(h0_vecs[2], h0_vecs[0]);
    let fixed = evaluate_plane_2d(pes, beta, 0.0, phi_saddle, y_half, n_quad)?;
    let mut s = s_init;
    let mut phi = phi_init;
    let mut cur = evaluate_plane_2d(pes, beta, s, phi, y_half, n_quad)?;

    for _ in 0..40 {
        let gnorm = cur.grad_theta[0].abs().max(cur.grad_theta[1].abs());
        if gnorm < 1e-13 {
            break;
        }
        let step = linalg::solve(&cur.hess_theta, 2, &cur.grad_theta)?;
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..16 {
            let ns = s - alpha * step[0];
            let nphi = phi - alpha * step[1];
            if let Ok(cand) = evaluate_plane_2d(pes, beta, ns, nphi, y_half, n_quad) {
                if cand.log_z <= cur.log_z + 1e-14 {
                    s = ns;
                    phi = nphi;
                    cur = cand;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let evals = linalg::eigvalsh(&cur.hess_theta, 2)?;
    if evals.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(SiError::runtime(
            "OH-TST plane Hessian is not positive definite at optimum",
        ));
    }
    let h_inv_c = linalg::solve(&cur.hess_theta, 2, &cur.c_beta)?;
    let theta_prime = [-h_inv_c[0], -h_inv_c[1]];
    let relaxation_shift = cur.c_beta[0] * h_inv_c[0] + cur.c_beta[1] * h_inv_c[1];
    let frozen_curvature = cur.var_v;
    let optimized_curvature = frozen_curvature - relaxation_shift;
    let flux_ratio = exp_certified(cur.log_z - fixed.log_z);

    Ok(OhtstResponse {
        stats: cur,
        fixed_plane_log_z: fixed.log_z,
        flux_ratio,
        theta_prime,
        frozen_curvature,
        relaxation_shift,
        optimized_curvature,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ohtst_geometric_relaxation_matches_reoptimized_finite_differences() {
        let pes = SkewedDoubleWell::default();
        let beta = 2.0;
        let resp = optimize_ohtst_plane_2d(&pes, beta, 0.15, 0.4, 8.0, 256).unwrap();

        // Verify stationarity and published skewed-double-well numbers at beta = 2.
        assert!(resp.stats.grad_theta[0].abs() < 1e-12);
        assert!(resp.stats.grad_theta[1].abs() < 1e-12);
        assert!((resp.stats.s - 0.1646053580).abs() < 1e-8);
        assert!((resp.stats.phi - 0.4060303192).abs() < 1e-8);
        assert!((resp.flux_ratio - 0.825554503).abs() < 1e-7);
        assert!((resp.frozen_curvature - 0.1704847102).abs() < 1e-7);
        assert!((resp.relaxation_shift - 0.04744970985).abs() < 1e-7);
        assert!((resp.optimized_curvature - 0.1230350004).abs() < 1e-7);

        // Compare against independent centered reoptimization at β ± h.
        let h = 1e-4;
        let plus = optimize_ohtst_plane_2d(&pes, beta + h, resp.stats.s, resp.stats.phi, 8.0, 256)
            .unwrap();
        let minus = optimize_ohtst_plane_2d(&pes, beta - h, resp.stats.s, resp.stats.phi, 8.0, 256)
            .unwrap();
        let fd_curv = (plus.stats.log_z - 2.0 * resp.stats.log_z + minus.stats.log_z) / (h * h);
        let fd_ds = (plus.stats.s - minus.stats.s) / (2.0 * h);
        let fd_dphi = (plus.stats.phi - minus.stats.phi) / (2.0 * h);

        assert!(
            (resp.optimized_curvature - fd_curv).abs() < 1e-6,
            "analytic={} vs fd={fd_curv}",
            resp.optimized_curvature
        );
        assert!((resp.theta_prime[0] - fd_ds).abs() < 1e-6);
        assert!((resp.theta_prime[1] - fd_dphi).abs() < 1e-6);
    }
}
