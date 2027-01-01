//! Chirped phase-space and warped imaginary-time Gaussian-process kernels for
//! spectral instantons (`gpridge` + `spectral-instanton` integration).
//!
//! Deep below the crossover temperature ($\beta \gg \beta_c = 2\pi/\omega_b$),
//! an instanton bounce stagnates near the turning points for almost all of its
//! Euclidean period and crosses the barrier inside a localized kink window of
//! width $\Delta\tau \sim \tau_0 = 2/\omega_b \ll \beta$. Standard unwarped
//! circle surrogates (`gpridge.instanton.circle_hess.PathHessianGP` on
//! $\cos(2\pi\tau/\beta)$) compress the entire kink into a boundary layer of
//! width $\Delta(\cos\theta) \sim (\tau_0/\beta)^2$, while unwarped spatial
//! acquisition rules weight turning-point and kink geometries without the
//! reparameterized imaginary-time metric $a(u) = d\tau/du > 0$.
//!
//! This module implements two coupled kernels designed specifically for
//! Goswami deformed-cosine (`ChirpSchedule::goswami`) and
//! hyperbolic (`ChirpSchedule::BarrierSinh`) chirped instantons:
//!
//! 1. [`ChirpedPhaseSpaceKernel`] and [`ChirpedGpPes`]: a metric-warped joint
//!    energy–gradient–Hessian cokriging kernel in mass-weighted saddle residual
//!    coordinates $z = M^{1/2}(q - q_{\mathrm{TS}})$, pulled back through a
//!    kink-anisotropic metric chart $w = \Lambda_{\mathrm{chirp}}^{-1/2} z$
//!    that separates the longitudinal barrier-crossing kink direction
//!    $\hat e_{\mathrm{kink}}$ (lengthscale $\ell_\parallel$) from transverse
//!    vibrational modes (lengthscale $\ell_\perp$). It supports:
//!    - Joint differential observations of residual energy, mass-weighted
//!      gradient, and directional Hessian bilinear forms $u^\top \nabla_z^2 v\,p$
//!      via the exact fourth-order Fréchet polynomial of the squared-exponential
//!      kernel (`cov_hh_form`, `cov_f_hform`, `cov_e_hform`),
//!    - Exact analytical posterior mean energy, gradient, dense Hessian,
//!      directional Hessian-vector products, and fourth-order trace-curvature
//!      posterior variance $\operatorname{Var}[\operatorname{tr}(A\,dH(q))]$,
//!    - Closed-form **Bayesian quadrature** of the chirped potential half-action
//!      $S_V = \int_0^1 a(u)\,V(Q(u))\,du$ and metric-weighted active-learning
//!      acquisition scores at every Gauss–Lobatto node $u_m$.
//!
//! 2. [`ChirpedPathHessianKernel`]: a Goswami warped circle Hessian GP
//!    that generalizes `gpridge.instanton.circle_hess.PathHessianGP` from the
//!    uniform cosine coordinate $\cos(2\pi\tau/\beta)$ to the chirped coordinate
//!    $\xi(\tau) = \cos(\pi u(2\tau/\beta))$, where $u(\sigma)$ is the inverse
//!    of a [`ChirpSchedule`]. By mapping the physical kink width $\tau_0$ onto
//!    an $O(1)$ span in $u \in [0, 1]$, it eliminates the low-temperature
//!    boundary layer while preserving exact reflection symmetry
//!    $\tau \leftrightarrow \beta - \tau$.

use rayon::prelude::*;

use crate::chirped_hill::{ChirpSchedule, ChirpedHillConfig};
use crate::error::SiError;
use crate::linalg;
use crate::pes::{DirectionalProduct, Pes, PesDeriv, Phase};
use rgsafemath_core::{SpdFactor, SpdFactorError, StorageOrder};

/// Exact fourth-order covariance $\operatorname{Cov}(u^\top H_w(w_L) v,\; p^\top H_w(w_R) q)$
/// for the unit squared-exponential kernel $k(\delta) = \exp(-\tfrac{1}{2}\|\delta\|^2)$
/// with $\delta = w_L - w_R$.
pub fn cov_hh_form(delta: &[f64], u: &[f64], v: &[f64], p: &[f64], q: &[f64]) -> f64 {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let r2 = dot(delta, delta);
    let k = rgsafemath_core::exp_certified(-0.5 * r2);
    let du = dot(delta, u);
    let dv = dot(delta, v);
    let dp = dot(delta, p);
    let dq = dot(delta, q);
    let uv = dot(u, v);
    let pq = dot(p, q);
    let up = dot(u, p);
    let uq = dot(u, q);
    let vp = dot(v, p);
    let vq = dot(v, q);
    let poly = du * dv * dp * dq - du * dv * pq - dv * up * dq - dv * dp * uq - uv * dp * dq
        + uv * pq
        - du * vp * dq
        - du * dp * vq
        + up * vq
        + vp * uq;
    k * poly
}

/// Exact third-order covariance $\operatorname{Cov}(s^\top \nabla_w f(w_L),\; p^\top H_w(w_R) q)$
/// for $k(\delta) = \exp(-\tfrac{1}{2}\|\delta\|^2)$ with $\delta = w_L - w_R$.
///
/// Note the sign convention: here $\nabla_w f$ is the gradient (not minus the
/// gradient), so $\partial_{w_{L,i}} k(\delta) = -\delta_i k(\delta)$, opposite
/// to the force channel $F = -\nabla f$ in `gpridge.instanton.cokriging`.
pub fn cov_grad_hform(delta: &[f64], s: &[f64], p: &[f64], q: &[f64]) -> f64 {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let r2 = dot(delta, delta);
    let k = rgsafemath_core::exp_certified(-0.5 * r2);
    let ds = dot(delta, s);
    let dp = dot(delta, p);
    let dq = dot(delta, q);
    let sp = dot(s, p);
    let sq = dot(s, q);
    let pq = dot(p, q);
    k * (-ds * dp * dq + sp * dq + dp * sq + ds * pq)
}

/// Exact second-order covariance $\operatorname{Cov}(f(w_L),\; p^\top H_w(w_R) q)$
/// for $k(\delta) = \exp(-\tfrac{1}{2}\|\delta\|^2)$ with $\delta = w_L - w_R$.
pub fn cov_e_hform(delta: &[f64], p: &[f64], q: &[f64]) -> f64 {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let r2 = dot(delta, delta);
    let k = rgsafemath_core::exp_certified(-0.5 * r2);
    let dp = dot(delta, p);
    let dq = dot(delta, q);
    let pq = dot(p, q);
    k * (dp * dq - pq)
}

/// One directional Hessian bilinear form observation $u^\top \nabla_z^2 v(z_{\text{point}})\,v = \text{value}$
/// in mass-weighted residual coordinates $z = M^{1/2}(q - q_{\mathrm{TS}})$.
#[derive(Debug, Clone)]
pub struct HessianFormObservation {
    pub point_index: usize,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub value: f64,
}

/// Closed-form Bayesian quadrature report for the chirped potential half-action
/// $S_V = \int_0^1 a(u)\,V(Q(u))\,du$ and Lobatto active-learning acquisition.
#[derive(Debug, Clone)]
pub struct ChirpedActionQuadrature {
    /// Posterior mean of the potential half-action $S_V = \int_0^1 a(u) V(Q(u))\,du$.
    pub potential_half_action_mean: f64,
    /// Closed-form posterior variance $\operatorname{Var}[S_V] = w_a^\top \Sigma_{EE,\mathrm{post}} w_a$.
    pub potential_half_action_variance: f64,
    /// Posterior standard deviation $\sqrt{\operatorname{Var}[S_V]}$.
    pub potential_half_action_std: f64,
    /// Per-node posterior energy variance $\sigma_E^2(Q(u_m))$ at the $M$ Lobatto nodes.
    pub node_energy_variance: Vec<f64>,
    /// Per-node RMS posterior gradient variance at the $M$ Lobatto nodes.
    pub node_gradient_variance: Vec<f64>,
    /// Per-node metric-weighted acquisition score
    /// $A(u_m) = (\omega_m a(u_m))^2 \sigma_E^2(u_m) + (\omega_m a(u_m))^2 \|\Delta z_m\|^2 \sigma_{\nabla}^2(u_m)$
    /// measuring each Lobatto node's contribution to the action and Euler–Lagrange uncertainty.
    pub node_acquisition_score: Vec<f64>,
    /// Index of the Lobatto node with the largest metric-weighted acquisition score.
    pub most_uncertain_node: usize,
}

/// Metric-warped joint energy–gradient–Hessian cokriging kernel in mass-weighted
/// coordinates $z = M^{1/2}(q - q_{\mathrm{TS}})$.
///
/// The coordinate chart $w = \Lambda_{\mathrm{chirp}}^{-1/2} z$ applies
/// lengthscale $\ell_\parallel$ along the unit kink mode $\hat e_{\mathrm{kink}}$
/// and $\ell_\perp$ along its orthogonal complement (when $\hat e_{\mathrm{kink}}$
/// is supplied), or isotropic lengthscale $\ell_\parallel$ when $\ell_\perp = \ell_\parallel$.
#[derive(Debug, Clone)]
pub struct ChirpedPhaseSpaceKernel {
    d: usize,
    length_parallel: f64,
    length_transverse: f64,
    kink_direction: Option<Vec<f64>>,
    sigma_e: f64,
    sigma_g: f64,
    sigma_h: f64,
    jitter: f64,
    points_z: Vec<f64>,
    energies: Vec<f64>,
    /// Residual gradients $\nabla_z v(z_a)$ in mass-weighted coordinates.
    gradients: Vec<f64>,
    forms: Vec<HessianFormObservation>,
    /// Factor of the equilibrated covariance. It is absent before a fit and
    /// after every change of the data or of the settings.
    factor: Option<CovarianceFactor>,
    /// Equilibration diagonal $D = \operatorname{diag}(\text{scale})$.
    scale: Vec<f64>,
    /// Unscaled posterior weights $\alpha = K^{-1} y = D^{-1} \alpha_s$.
    alpha: Vec<f64>,
    /// Profiled signal variance $\sigma_{\mathrm{sig}}^2$.
    signal_variance: f64,
    /// Log marginal likelihood at the fitted hyperparameters.
    log_marginal: f64,
    /// Use a GPU factor when one is available and the matrix is large enough.
    gpu: bool,
}

impl ChirpedPhaseSpaceKernel {
    /// Create an untrained chirped phase-space kernel for dimension `d`.
    pub fn new(d: usize, length_parallel: f64, length_transverse: f64) -> Result<Self, SiError> {
        if d == 0 {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel: dimension must be >= 1",
            ));
        }
        if !(length_parallel.is_finite()
            && length_parallel > 0.0
            && length_transverse.is_finite()
            && length_transverse > 0.0)
        {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel: lengthscales must be finite and positive",
            ));
        }
        Ok(Self {
            d,
            length_parallel,
            length_transverse,
            kink_direction: None,
            sigma_e: 1.0e-6,
            sigma_g: 1.0e-6,
            sigma_h: 1.0e-6,
            jitter: 1.0e-10,
            points_z: Vec::new(),
            energies: Vec::new(),
            gradients: Vec::new(),
            forms: Vec::new(),
            factor: None,
            scale: Vec::new(),
            alpha: Vec::new(),
            signal_variance: 1.0,
            log_marginal: f64::NEG_INFINITY,
            gpu: true,
        })
    }

    /// Choose whether [`Self::fit`] may factor the covariance on a GPU.
    pub fn set_gpu(&mut self, enabled: bool) {
        self.gpu = enabled;
    }

    /// Align the longitudinal lengthscale $\ell_\parallel$ with the unit
    /// barrier-crossing kink direction $\hat e_{\mathrm{kink}}$ in mass-weighted
    /// coordinates $z$.
    pub fn with_kink_direction(mut self, direction: &[f64]) -> Result<Self, SiError> {
        if direction.len() != self.d || direction.iter().any(|v| !v.is_finite()) {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel: kink direction must have length d and finite entries",
            ));
        }
        let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel: kink direction must be non-zero",
            ));
        }
        self.kink_direction = Some(direction.iter().map(|v| v / norm).collect());
        self.factor = None;
        Ok(self)
    }

    /// Configure observation noise standard deviations $(\sigma_E, \sigma_G, \sigma_H)$
    /// and numerical jitter.
    pub fn with_noise(
        mut self,
        sigma_e: f64,
        sigma_g: f64,
        sigma_h: f64,
        jitter: f64,
    ) -> Result<Self, SiError> {
        if !(sigma_e.is_finite()
            && sigma_e >= 0.0
            && sigma_g.is_finite()
            && sigma_g >= 0.0
            && sigma_h.is_finite()
            && sigma_h >= 0.0
            && jitter.is_finite()
            && jitter > 0.0)
        {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel: noise and jitter must be finite and non-negative",
            ));
        }
        self.sigma_e = sigma_e;
        self.sigma_g = sigma_g;
        self.sigma_h = sigma_h;
        self.jitter = jitter;
        self.factor = None;
        Ok(self)
    }

    pub fn n_points(&self) -> usize {
        self.energies.len()
    }

    pub fn n_forms(&self) -> usize {
        self.forms.len()
    }

    pub fn dimension(&self) -> usize {
        self.d
    }

    pub fn lengthscales(&self) -> (f64, f64) {
        (self.length_parallel, self.length_transverse)
    }

    pub fn signal_variance(&self) -> f64 {
        self.signal_variance
    }

    pub fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal
    }

    /// Map a vector $z$ in mass-weighted coordinates to $w = \Lambda_{\mathrm{chirp}}^{-1/2} z$.
    /// Since $\Lambda_{\mathrm{chirp}}^{-1/2}$ is symmetric, $J = \partial w/\partial z$
    /// satisfies $J = J^\top$, so $\nabla_z = J \nabla_w$ and $\nabla_w = J^{-1} \nabla_z$.
    fn to_w(&self, z: &[f64]) -> Vec<f64> {
        match &self.kink_direction {
            None => z.iter().map(|&zi| zi / self.length_parallel).collect(),
            Some(e_kink) => {
                let proj: f64 = z.iter().zip(e_kink).map(|(zi, ei)| zi * ei).sum();
                let inv_par = 1.0 / self.length_parallel;
                let inv_perp = 1.0 / self.length_transverse;
                let diff = inv_par - inv_perp;
                z.iter()
                    .zip(e_kink)
                    .map(|(&zi, &ei)| inv_perp * zi + diff * proj * ei)
                    .collect()
            }
        }
    }

    /// Apply $J = \Lambda_{\mathrm{chirp}}^{-1/2}$ to a vector (identical to `to_w` by symmetry).
    fn apply_j(&self, v: &[f64]) -> Vec<f64> {
        self.to_w(v)
    }

    /// Conjugate a $d \times d$ matrix $H_w$ in $w$-space to $H_z = J H_w J$ in $z$-space.
    fn conjugate_hessian_w_to_z(&self, h_w: &[f64]) -> Vec<f64> {
        let d = self.d;
        // First form M = H_w J column by column, then J M row by row.
        let mut hj = vec![0.0; d * d];
        for r in 0..d {
            let row_w = &h_w[r * d..(r + 1) * d];
            let mapped = self.apply_j(row_w);
            hj[r * d..(r + 1) * d].copy_from_slice(&mapped);
        }
        let mut hz = vec![0.0; d * d];
        for c in 0..d {
            let col: Vec<f64> = (0..d).map(|r| hj[r * d + c]).collect();
            let mapped = self.apply_j(&col);
            for r in 0..d {
                hz[r * d + c] = mapped[r];
            }
        }
        hz
    }

    /// Append energy and gradient observations in mass-weighted coordinates $z$.
    /// Duplicate geometries within `1e-8` Euclidean distance in $z$ are skipped.
    pub fn add_energy_gradient(
        &mut self,
        z_batch: &[f64],
        energy_batch: &[f64],
        gradient_batch: &[f64],
    ) -> Result<usize, SiError> {
        let n = energy_batch.len();
        if z_batch.len() != n * self.d || gradient_batch.len() != n * self.d {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::add_energy_gradient: batch shape mismatch",
            ));
        }
        if z_batch
            .iter()
            .chain(energy_batch)
            .chain(gradient_batch)
            .any(|v| !v.is_finite())
        {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::add_energy_gradient: non-finite observation",
            ));
        }
        let mut added = 0;
        for i in 0..n {
            let z = &z_batch[i * self.d..(i + 1) * self.d];
            let duplicate = self.points_z.chunks(self.d).any(|existing| {
                existing
                    .iter()
                    .zip(z)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt()
                    < 1.0e-8
            });
            if duplicate {
                continue;
            }
            self.points_z.extend_from_slice(z);
            self.energies.push(energy_batch[i]);
            self.gradients
                .extend_from_slice(&gradient_batch[i * self.d..(i + 1) * self.d]);
            added += 1;
        }
        if added > 0 {
            self.factor = None;
        }
        Ok(added)
    }

    /// Add one directional Hessian bilinear form observation $u^\top \nabla_z^2 v(z_{\text{index}})\,v = \text{value}$.
    pub fn add_hessian_form(
        &mut self,
        point_index: usize,
        u: &[f64],
        v: &[f64],
        value: f64,
    ) -> Result<(), SiError> {
        if point_index >= self.n_points() {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::add_hessian_form: point_index out of bounds",
            ));
        }
        if u.len() != self.d
            || v.len() != self.d
            || u.iter().chain(v).any(|x| !x.is_finite())
            || !value.is_finite()
        {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::add_hessian_form: invalid direction or value",
            ));
        }
        self.forms.push(HessianFormObservation {
            point_index,
            u: u.to_vec(),
            v: v.to_vec(),
            value,
        });
        self.factor = None;
        Ok(())
    }

    /// Map a direction $u_z$ in $z$-space to $u_w = J^{-1} u_z$ so that
    /// $u_z^\top H_z v_z = u_z^\top (J H_w J) v_z = (J u_z)^\top H_w (J v_z)$.
    /// Notice that because $H_z = J H_w J$, a bilinear form $u_z^\top H_z v_z$
    /// equals $(J u_z)^\top H_w (J v_z)$!
    fn form_dir_to_w(&self, u_z: &[f64]) -> Vec<f64> {
        self.apply_j(u_z)
    }

    /// Assemble the unscaled joint covariance matrix $K$ over all stored
    /// `[E, F_0..F_{d-1}]` rows and Hessian bilinear form rows.
    /// Uses `rayon` parallel row-block assembly when multiple points are stored.
    pub fn assemble_joint_covariance(&self) -> Vec<f64> {
        let nloc = self.n_points();
        let d = self.d;
        let n_ef = nloc * (1 + d);
        let n_forms = self.forms.len();
        let n_total = n_ef + n_forms;
        if n_total == 0 {
            return Vec::new();
        }
        let w_points: Vec<Vec<f64>> = self.points_z.chunks(d).map(|z| self.to_w(z)).collect();
        // Basis vectors e_p in z-space mapped through J: s_w[p] = J e_p.
        // Since F_z,p = -dV/dz_p = -(J grad_w V)_p = (J F_w)_p = s_w[p] . F_w.
        let s_w: Vec<Vec<f64>> = (0..d)
            .map(|p| {
                let mut ep = vec![0.0; d];
                ep[p] = 1.0;
                self.apply_j(&ep)
            })
            .collect();

        // Parallelize across left geometry blocks ia in 0..nloc
        let ef_row_blocks: Vec<Vec<f64>> = (0..nloc)
            .into_par_iter()
            .map(|ia| {
                let mut block = vec![0.0; (1 + d) * n_total];
                let wa = &w_points[ia];
                for ib in 0..nloc {
                    let wb = &w_points[ib];
                    let delta: Vec<f64> = wa.iter().zip(wb).map(|(x, y)| x - y).collect();
                    let r2: f64 = delta.iter().map(|x| x * x).sum();
                    let kk = rgsafemath_core::exp_certified(-0.5 * r2);
                    let col_base = ib * (1 + d);
                    // EE
                    block[col_base] = kk;
                    // EF: cov(f(left), F_z,pb(right)) = kk * (delta . s_w[pb])
                    for pb in 0..d {
                        let d_sb: f64 = delta.iter().zip(&s_w[pb]).map(|(x, y)| x * y).sum();
                        block[col_base + 1 + pb] = kk * d_sb;
                    }
                    // FE and FF
                    for pa in 0..d {
                        let row_off = (1 + pa) * n_total;
                        let d_sa: f64 = delta.iter().zip(&s_w[pa]).map(|(x, y)| x * y).sum();
                        block[row_off + col_base] = -kk * d_sa;
                        for pb in 0..d {
                            let d_sb: f64 = delta.iter().zip(&s_w[pb]).map(|(x, y)| x * y).sum();
                            let sa_sb: f64 = s_w[pa].iter().zip(&s_w[pb]).map(|(x, y)| x * y).sum();
                            block[row_off + col_base + 1 + pb] = kk * (sa_sb - d_sa * d_sb);
                        }
                    }
                }
                for (hi, form) in self.forms.iter().enumerate() {
                    let col = n_ef + hi;
                    let wb = &w_points[form.point_index];
                    let delta: Vec<f64> = wa.iter().zip(wb).map(|(x, y)| x - y).collect();
                    let uw = self.form_dir_to_w(&form.u);
                    let vw = self.form_dir_to_w(&form.v);
                    block[col] = cov_e_hform(&delta, &uw, &vw);
                    for pa in 0..d {
                        let row_off = (1 + pa) * n_total;
                        block[row_off + col] = cov_grad_hform(&delta, &s_w[pa], &uw, &vw);
                    }
                }
                block
            })
            .collect();

        let mut k_mat = vec![0.0; n_total * n_total];
        for (ia, block) in ef_row_blocks.into_iter().enumerate() {
            let row_start = ia * (1 + d) * n_total;
            k_mat[row_start..row_start + (1 + d) * n_total].copy_from_slice(&block);
        }

        // Fill Hessian-form rows
        for (hi, form_i) in self.forms.iter().enumerate() {
            let row = n_ef + hi;
            for col in 0..n_ef {
                k_mat[row * n_total + col] = k_mat[col * n_total + row];
            }
            let uw = self.form_dir_to_w(&form_i.u);
            let vw = self.form_dir_to_w(&form_i.v);
            let wi = &w_points[form_i.point_index];
            for (hj, form_j) in self.forms.iter().enumerate() {
                let col = n_ef + hj;
                if col < row {
                    k_mat[row * n_total + col] = k_mat[col * n_total + row];
                    continue;
                }
                let pw = self.form_dir_to_w(&form_j.u);
                let qw = self.form_dir_to_w(&form_j.v);
                let wj = &w_points[form_j.point_index];
                let delta: Vec<f64> = wi.iter().zip(wj).map(|(x, y)| x - y).collect();
                let c = cov_hh_form(&delta, &uw, &vw, &pw, &qw);
                k_mat[row * n_total + col] = c;
                k_mat[col * n_total + row] = c;
            }
        }
        k_mat
    }

    /// Factor the equilibrated joint covariance and compute the posterior weights
    /// and log marginal likelihood.
    pub fn fit(&mut self) -> Result<f64, SiError> {
        let nloc = self.n_points();
        if nloc == 0 {
            return Err(SiError::runtime(
                "ChirpedPhaseSpaceKernel::fit: no observations stored",
            ));
        }
        let d = self.d;
        let n_ef = nloc * (1 + d);
        let n_total = n_ef + self.forms.len();
        let k_mat = self.assemble_joint_covariance();

        let mut nug = vec![0.0; n_total];
        for i in 0..nloc {
            let base = i * (1 + d);
            nug[base] = self.sigma_e * self.sigma_e;
            for p in 0..d {
                nug[base + 1 + p] = self.sigma_g * self.sigma_g;
            }
        }
        for slot in &mut nug[n_ef..] {
            *slot = self.sigma_h * self.sigma_h;
        }

        let mut scale = vec![0.0; n_total];
        for i in 0..n_total {
            let diag = k_mat[i * n_total + i].max(0.0) + nug[i];
            scale[i] = diag.sqrt().max(1.0e-8);
        }

        let mut ks = vec![0.0; n_total * n_total];
        for i in 0..n_total {
            for j in 0..n_total {
                let mut v = k_mat[i * n_total + j];
                if i == j {
                    v += nug[i];
                }
                ks[i * n_total + j] = v / (scale[i] * scale[j]);
            }
            ks[i * n_total + i] += self.jitter;
        }

        // Assemble targets y in [E, F_0..F_{d-1}, forms] order
        let mut y = Vec::with_capacity(n_total);
        for i in 0..nloc {
            y.push(self.energies[i]);
            y.extend_from_slice(&self.gradients[i * d..(i + 1) * d]);
        }
        for form in &self.forms {
            y.push(form.value);
        }

        let ys: Vec<f64> = y.iter().zip(&scale).map(|(yi, si)| yi / si).collect();
        let factor = CovarianceFactor::new(&ks, n_total, self.gpu)?;
        let alpha_s = factor.solve(&ys, 1)?;
        let alpha: Vec<f64> = alpha_s.iter().zip(&scale).map(|(a, s)| a / s).collect();

        let quad: f64 = ys.iter().zip(&alpha_s).map(|(yi, ai)| yi * ai).sum();
        let logdet_scale: f64 = scale
            .iter()
            .map(|s| rgsafemath_core::ln_certified(*s))
            .sum();
        let logdet = factor.log_det() + 2.0 * logdet_scale;
        let n_f64 = n_total as f64;
        self.signal_variance = (quad / n_f64).max(1.0e-18);
        self.log_marginal = -0.5 * quad
            - 0.5 * logdet
            - 0.5 * n_f64 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI);
        self.factor = Some(factor);
        self.scale = scale;
        self.alpha = alpha;
        Ok(self.log_marginal)
    }

    /// Optimize $(\ell_\parallel, \ell_\perp)$ over a candidate grid by maximizing
    /// the exact log marginal likelihood.
    pub fn fit_lengthscales_grid(
        &mut self,
        parallel_grid: &[f64],
        transverse_grid: &[f64],
    ) -> Result<(f64, f64, f64), SiError> {
        if parallel_grid.is_empty() || transverse_grid.is_empty() {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::fit_lengthscales_grid: empty grid",
            ));
        }
        let mut best_par = self.length_parallel;
        let mut best_perp = self.length_transverse;
        let mut best_score = f64::NEG_INFINITY;
        for &lp in parallel_grid {
            for &lt in transverse_grid {
                if !(lp.is_finite() && lp > 0.0 && lt.is_finite() && lt > 0.0) {
                    continue;
                }
                self.length_parallel = lp;
                self.length_transverse = lt;
                self.factor = None;
                if let Ok(score) = self.fit() {
                    if score > best_score {
                        best_score = score;
                        best_par = lp;
                        best_perp = lt;
                    }
                }
            }
        }
        self.length_parallel = best_par;
        self.length_transverse = best_perp;
        self.factor = None;
        let lml = self.fit()?;
        Ok((best_par, best_perp, lml))
    }

    /// Predict residual energy, gradient $\nabla_z v(z_q)$, and optional dense
    /// Hessian $\nabla_z^2 v(z_q)$ at a single mass-weighted point $z_q$.
    pub fn predict_point(
        &self,
        z_q: &[f64],
        want_hessian: bool,
    ) -> Result<(f64, Vec<f64>, Option<Vec<f64>>), SiError> {
        if self.factor.is_none() {
            return Err(SiError::runtime(
                "ChirpedPhaseSpaceKernel::predict_point: call fit() first",
            ));
        }
        if z_q.len() != self.d || z_q.iter().any(|v| !v.is_finite()) {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::predict_point: invalid query point",
            ));
        }
        let d = self.d;
        let nloc = self.n_points();
        let n_ef = nloc * (1 + d);
        let wq = self.to_w(z_q);
        let s_w: Vec<Vec<f64>> = (0..d)
            .map(|p| {
                let mut ep = vec![0.0; d];
                ep[p] = 1.0;
                self.apply_j(&ep)
            })
            .collect();

        let mut energy = 0.0;
        let mut grad_w = vec![0.0; d];
        let mut hess_w = want_hessian.then(|| vec![0.0; d * d]);

        for idx in 0..nloc {
            let wt = self.to_w(&self.points_z[idx * d..(idx + 1) * d]);
            let dl: Vec<f64> = wq.iter().zip(&wt).map(|(a, b)| a - b).collect();
            let r2: f64 = dl.iter().map(|x| x * x).sum();
            let kk = rgsafemath_core::exp_certified(-0.5 * r2);
            let base = idx * (1 + d);
            let a_e = self.alpha[base];

            // Energy contribution from energy weight a_e
            energy += a_e * kk;
            for i in 0..d {
                grad_w[i] -= a_e * kk * dl[i];
            }
            if let Some(hw) = &mut hess_w {
                let ke = a_e * kk;
                for i in 0..d {
                    for p in 0..d {
                        let diag = if i == p { 1.0 } else { 0.0 };
                        hw[i * d + p] += ke * (dl[i] * dl[p] - diag);
                    }
                }
            }

            // Combined force weight vector a_f_w = sum_{comp} alpha[base+1+comp] * s_w[comp]
            let mut a_fw = vec![0.0; d];
            for comp in 0..d {
                let a_c = self.alpha[base + 1 + comp];
                for i in 0..d {
                    a_fw[i] += a_c * s_w[comp][i];
                }
            }
            let adot: f64 = dl.iter().zip(&a_fw).map(|(x, a)| x * a).sum();
            energy += kk * adot;
            for i in 0..d {
                grad_w[i] += kk * (a_fw[i] - dl[i] * adot);
            }
            if let Some(hw) = &mut hess_w {
                let coeff = kk * adot;
                for i in 0..d {
                    for p in 0..d {
                        let diag = if i == p { 1.0 } else { 0.0 };
                        hw[i * d + p] += coeff * (dl[i] * dl[p] - diag)
                            - kk * (dl[i] * a_fw[p] + dl[p] * a_fw[i]);
                    }
                }
            }
        }

        // Contributions from Hessian bilinear form observations
        for (hi, form) in self.forms.iter().enumerate() {
            let a_h = self.alpha[n_ef + hi];
            let wt = self.to_w(&self.points_z[form.point_index * d..(form.point_index + 1) * d]);
            let dl: Vec<f64> = wq.iter().zip(&wt).map(|(a, b)| a - b).collect();
            let uw = self.form_dir_to_w(&form.u);
            let vw = self.form_dir_to_w(&form.v);
            energy += a_h * cov_e_hform(&dl, &uw, &vw);
            for i in 0..d {
                let mut ei = vec![0.0; d];
                ei[i] = 1.0;
                grad_w[i] += a_h * cov_grad_hform(&dl, &ei, &uw, &vw);
            }
            if let Some(hw) = &mut hess_w {
                for i in 0..d {
                    let mut ei = vec![0.0; d];
                    ei[i] = 1.0;
                    for p in i..d {
                        let mut ep = vec![0.0; d];
                        ep[p] = 1.0;
                        let c = a_h * cov_hh_form(&dl, &ei, &ep, &uw, &vw);
                        hw[i * d + p] += c;
                        if i != p {
                            hw[p * d + i] += c;
                        }
                    }
                }
            }
        }

        // Pull back gradient and Hessian from w to z: grad_z = J grad_w, H_z = J H_w J
        let grad_z = self.apply_j(&grad_w);
        let hess_z = hess_w.map(|hw| self.conjugate_hessian_w_to_z(&hw));
        Ok((energy, grad_z, hess_z))
    }

    /// Parallel batch prediction across `n_queries` points in mass-weighted $z$-space.
    /// Executes across the active Rayon thread pool and returns deterministic
    /// point-ordered `(energies, gradients, optional_hessians)`.
    pub fn predict_batch_parallel(
        &self,
        z_queries: &[f64],
        n_queries: usize,
        want_hessian: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, Option<Vec<f64>>), SiError> {
        if z_queries.len() != n_queries * self.d {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::predict_batch_parallel: query batch length mismatch",
            ));
        }
        let d = self.d;
        let rows: Result<Vec<(f64, Vec<f64>, Option<Vec<f64>>)>, SiError> = (0..n_queries)
            .into_par_iter()
            .map(|q| self.predict_point(&z_queries[q * d..(q + 1) * d], want_hessian))
            .collect();
        let rows = rows?;
        let mut energies = Vec::with_capacity(n_queries);
        let mut gradients = Vec::with_capacity(n_queries * d);
        let mut hessians = want_hessian.then(|| Vec::with_capacity(n_queries * d * d));
        for (e, g, h) in rows {
            energies.push(e);
            gradients.extend_from_slice(&g);
            if let (Some(dst), Some(src)) = (&mut hessians, h) {
                dst.extend_from_slice(&src);
            }
        }
        Ok((energies, gradients, hessians))
    }

    /// Cross-covariance vector $k_*(z_q; \text{channel})$ between a query channel
    /// at $z_q$ (`None` for energy, `Some(c)` for gradient component $\partial/\partial z_c$)
    /// and all training observations.
    fn cross_vector(&self, z_q: &[f64], grad_component: Option<usize>) -> Vec<f64> {
        let d = self.d;
        let nloc = self.n_points();
        let n_ef = nloc * (1 + d);
        let n_total = n_ef + self.forms.len();
        let wq = self.to_w(z_q);
        let s_w: Vec<Vec<f64>> = (0..d)
            .map(|p| {
                let mut ep = vec![0.0; d];
                ep[p] = 1.0;
                self.apply_j(&ep)
            })
            .collect();
        let mut out = vec![0.0; n_total];
        for idx in 0..nloc {
            let wt = self.to_w(&self.points_z[idx * d..(idx + 1) * d]);
            let dl: Vec<f64> = wq.iter().zip(&wt).map(|(a, b)| a - b).collect();
            let r2: f64 = dl.iter().map(|x| x * x).sum();
            let kk = rgsafemath_core::exp_certified(-0.5 * r2);
            let base = idx * (1 + d);
            match grad_component {
                None => {
                    out[base] = kk;
                    for pb in 0..d {
                        let d_sb: f64 = dl.iter().zip(&s_w[pb]).map(|(x, y)| x * y).sum();
                        out[base + 1 + pb] = kk * d_sb;
                    }
                }
                Some(c) => {
                    // Query channel is +grad_z,c(w_q) with dl = w_q - w_t
                    let d_sc: f64 = dl.iter().zip(&s_w[c]).map(|(x, y)| x * y).sum();
                    out[base] = -kk * d_sc;
                    for pb in 0..d {
                        let d_sb: f64 = dl.iter().zip(&s_w[pb]).map(|(x, y)| x * y).sum();
                        let sc_sb: f64 = s_w[c].iter().zip(&s_w[pb]).map(|(x, y)| x * y).sum();
                        out[base + 1 + pb] = kk * (sc_sb - d_sc * d_sb);
                    }
                }
            }
        }
        for (hi, form) in self.forms.iter().enumerate() {
            let wt = self.to_w(&self.points_z[form.point_index * d..(form.point_index + 1) * d]);
            let dl: Vec<f64> = wq.iter().zip(&wt).map(|(a, b)| a - b).collect();
            let uw = self.form_dir_to_w(&form.u);
            let vw = self.form_dir_to_w(&form.v);
            out[n_ef + hi] = match grad_component {
                None => cov_e_hform(&dl, &uw, &vw),
                Some(c) => cov_grad_hform(&dl, &s_w[c], &uw, &vw),
            };
        }
        out
    }

    /// Posterior variance of the residual energy and of each mass-weighted
    /// gradient component at $z_q$.
    pub fn predict_variance_point(&self, z_q: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let Some(factor) = &self.factor else {
            return Err(SiError::runtime(
                "ChirpedPhaseSpaceKernel::predict_variance_point: call fit() first",
            ));
        };
        if z_q.len() != self.d || z_q.iter().any(|v| !v.is_finite()) {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::predict_variance_point: invalid query point",
            ));
        }
        let d = self.d;
        let c_e = self.cross_vector(z_q, None);
        let c_e_scaled: Vec<f64> = c_e.iter().zip(&self.scale).map(|(c, s)| c / s).collect();
        let v_e = factor.half_solve(c_e_scaled)?;
        let quad_e: f64 = v_e.iter().map(|x| x * x).sum();
        let var_e = self.signal_variance * (1.0 - quad_e).max(0.0);

        let mut var_g = Vec::with_capacity(d);
        for c in 0..d {
            let mut ep = vec![0.0; d];
            ep[c] = 1.0;
            let sw = self.apply_j(&ep);
            let prior_gg: f64 = sw.iter().map(|x| x * x).sum();
            let c_g = self.cross_vector(z_q, Some(c));
            let c_g_scaled: Vec<f64> = c_g.iter().zip(&self.scale).map(|(cg, s)| cg / s).collect();
            let v_g = factor.half_solve(c_g_scaled)?;
            let quad_g: f64 = v_g.iter().map(|x| x * x).sum();
            var_g.push(self.signal_variance * (prior_gg - quad_g).max(0.0));
        }
        Ok((var_e, var_g))
    }

    /// Exact analytical posterior variance $\operatorname{Var}[\operatorname{tr}(A\,\nabla_z^2 v(z_q))]$
    /// for a symmetric $d \times d$ matrix $A$, computed from the fourth-order
    /// derivative covariance of the chirped phase-space kernel.
    pub fn hessian_trace_variance(&self, z_q: &[f64], a_matrix: &[f64]) -> Result<f64, SiError> {
        let Some(factor) = &self.factor else {
            return Err(SiError::runtime(
                "ChirpedPhaseSpaceKernel::hessian_trace_variance: call fit() first",
            ));
        };
        let d = self.d;
        if z_q.len() != d
            || a_matrix.len() != d * d
            || z_q.iter().chain(a_matrix).any(|v| !v.is_finite())
        {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::hessian_trace_variance: invalid arguments",
            ));
        }
        // Symmetrize A and spectral-decompose tr(A H_z) = sum_k lambda_k u_k^T H_z u_k
        let mut a_sym = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                a_sym[i * d + j] = 0.5 * (a_matrix[i * d + j] + a_matrix[j * d + i]);
            }
        }
        let (evals, evecs) = linalg::eigh(&a_sym, d)?;
        let nloc = self.n_points();
        let n_ef = nloc * (1 + d);
        let n_total = self.scale.len();
        let wq = self.to_w(z_q);
        let s_w: Vec<Vec<f64>> = (0..d)
            .map(|p| {
                let mut ep = vec![0.0; d];
                ep[p] = 1.0;
                self.apply_j(&ep)
            })
            .collect();

        // Map eigenvectors u_k to w-space: u_w,k = J u_k
        let u_w: Vec<Vec<f64>> = (0..d)
            .map(|k| {
                let uk: Vec<f64> = (0..d).map(|i| evecs[i * d + k]).collect();
                self.form_dir_to_w(&uk)
            })
            .collect();

        // Prior variance of sum_k lambda_k u_w,k^T H_w(w_q) u_w,k at delta = 0
        let zero = vec![0.0; d];
        let mut prior_var = 0.0;
        for k in 0..d {
            for l in 0..d {
                prior_var +=
                    evals[k] * evals[l] * cov_hh_form(&zero, &u_w[k], &u_w[k], &u_w[l], &u_w[l]);
            }
        }

        // Cross-covariance between tr(A H_z(z_q)) and every training observation
        let mut cross = vec![0.0; n_total];
        for idx in 0..nloc {
            let wt = self.to_w(&self.points_z[idx * d..(idx + 1) * d]);
            // Note: cov_e_hform(delta, p, q) is cov(f(left), form(right)) with delta = w_left - w_right.
            // With left = train (wt) and right = query (wq), delta_tq = wt - wq.
            let delta_tq: Vec<f64> = wt.iter().zip(&wq).map(|(t, q)| t - q).collect();
            let base = idx * (1 + d);
            for k in 0..d {
                if evals[k] == 0.0 {
                    continue;
                }
                cross[base] += evals[k] * cov_e_hform(&delta_tq, &u_w[k], &u_w[k]);
                for pb in 0..d {
                    cross[base + 1 + pb] +=
                        evals[k] * cov_grad_hform(&delta_tq, &s_w[pb], &u_w[k], &u_w[k]);
                }
            }
        }
        for (hi, form) in self.forms.iter().enumerate() {
            let wt = self.to_w(&self.points_z[form.point_index * d..(form.point_index + 1) * d]);
            let delta_qt: Vec<f64> = wq.iter().zip(&wt).map(|(q, t)| q - t).collect();
            let pw = self.form_dir_to_w(&form.u);
            let qw = self.form_dir_to_w(&form.v);
            for k in 0..d {
                if evals[k] == 0.0 {
                    continue;
                }
                cross[n_ef + hi] += evals[k] * cov_hh_form(&delta_qt, &u_w[k], &u_w[k], &pw, &qw);
            }
        }

        let cross_scaled: Vec<f64> = cross.iter().zip(&self.scale).map(|(c, s)| c / s).collect();
        let v = factor.half_solve(cross_scaled)?;
        let explained: f64 = v.iter().map(|x| x * x).sum();
        Ok(self.signal_variance * (prior_var - explained).max(0.0))
    }

    /// Closed-form Bayesian quadrature of the chirped potential half-action
    /// $S_V = \int_0^1 a(u)\,V(Q(u))\,du$ on a Gauss–Lobatto grid, together
    /// with the metric-weighted node acquisition scores.
    ///
    /// `z_nodes` is row-major `(M, d)` in mass-weighted residual coordinates
    /// $z(u_m) = M^{1/2}(Q(u_m) - q_{\mathrm{TS}})$, and `quadratic_energies`
    /// is the deterministic saddle quadratic energy at each node.
    pub fn chirped_action_bayesian_quadrature(
        &self,
        config: &ChirpedHillConfig,
        z_nodes: &[f64],
        quadratic_energies: &[f64],
    ) -> Result<ChirpedActionQuadrature, SiError> {
        let Some(factor) = &self.factor else {
            return Err(SiError::runtime(
                "ChirpedPhaseSpaceKernel::chirped_action_bayesian_quadrature: call fit() first",
            ));
        };
        let m_quad = 2 * config.n_modes + 1;
        let d = self.d;
        if z_nodes.len() != m_quad * d || quadratic_energies.len() != m_quad {
            return Err(SiError::value(
                "ChirpedPhaseSpaceKernel::chirped_action_bayesian_quadrature: node count mismatch",
            ));
        }
        let h = 1.0 / (2 * config.n_modes) as f64;
        let u_nodes: Vec<f64> = (0..m_quad).map(|m| (m as f64) * h).collect();
        let u_weights: Vec<f64> = (0..m_quad)
            .map(|m| {
                if m == 0 || m + 1 == m_quad {
                    0.5 * h
                } else {
                    h
                }
            })
            .collect();
        let a_vals: Vec<f64> = u_nodes
            .iter()
            .map(|&u| config.schedule.jacobian(u))
            .collect();
        // Quadrature weights for S_V = int_0^1 a(u) V(Q(u)) du
        let w_quad: Vec<f64> = u_weights
            .iter()
            .zip(&a_vals)
            .map(|(&wu, &au)| wu * au)
            .collect();

        let (res_e, _res_g, _) = self.predict_batch_parallel(z_nodes, m_quad, false)?;
        let mean_sv: f64 = (0..m_quad)
            .map(|m| w_quad[m] * (quadratic_energies[m] + res_e[m]))
            .sum();

        // Compute the full M x M posterior energy covariance Sigma_{EE,post}
        // to integrate Var[S_V] = w_quad^T Sigma_{EE,post} w_quad exactly!
        let w_queries: Vec<Vec<f64>> = (0..m_quad)
            .map(|m| self.to_w(&z_nodes[m * d..(m + 1) * d]))
            .collect();
        let whitened_cross: Vec<Vec<f64>> = (0..m_quad)
            .into_par_iter()
            .map(|m| {
                let c_e = self.cross_vector(&z_nodes[m * d..(m + 1) * d], None);
                let c_scaled: Vec<f64> = c_e.iter().zip(&self.scale).map(|(c, s)| c / s).collect();
                factor.half_solve(c_scaled)
            })
            .collect::<Result<_, SiError>>()?;

        let mut var_sv: f64 = 0.0;
        for m in 0..m_quad {
            for n in 0..m_quad {
                let prior_k = if m == n {
                    1.0
                } else {
                    let r2: f64 = w_queries[m]
                        .iter()
                        .zip(&w_queries[n])
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    rgsafemath_core::exp_certified(-0.5 * r2)
                };
                let dot_v: f64 = whitened_cross[m]
                    .iter()
                    .zip(&whitened_cross[n])
                    .map(|(a, b)| a * b)
                    .sum();
                let cov_mn = self.signal_variance * (prior_k - dot_v);
                var_sv += w_quad[m] * w_quad[n] * cov_mn;
            }
        }
        let var_sv = var_sv.max(0.0);

        let mut node_energy_variance = Vec::with_capacity(m_quad);
        let mut node_gradient_variance = Vec::with_capacity(m_quad);
        let mut node_acquisition_score = Vec::with_capacity(m_quad);
        let mut most_uncertain_node = 0;
        let mut max_score = -1.0;

        for m in 0..m_quad {
            let zm = &z_nodes[m * d..(m + 1) * d];
            let (_, vg) = self.predict_variance_point(zm)?;
            let dot_v: f64 = whitened_cross[m].iter().map(|x| x * x).sum();
            let ve = self.signal_variance * (1.0 - dot_v).max(0.0);
            let vg_mean = vg.iter().sum::<f64>() / (d as f64);

            // Step length in z to adjacent Lobatto nodes
            let mut step_sq = 0.0_f64;
            if m > 0 {
                let prev = &z_nodes[(m - 1) * d..m * d];
                let sq: f64 = zm.iter().zip(prev).map(|(a, b)| (a - b) * (a - b)).sum();
                step_sq = step_sq.max(sq);
            }
            if m + 1 < m_quad {
                let next = &z_nodes[(m + 1) * d..(m + 2) * d];
                let sq: f64 = zm.iter().zip(next).map(|(a, b)| (a - b) * (a - b)).sum();
                step_sq = step_sq.max(sq);
            }
            let grad_energy_var: f64 = if m > 0 || m + 1 < m_quad {
                let neighbour = if m + 1 < m_quad { m + 1 } else { m - 1 };
                let zn = &z_nodes[neighbour * d..(neighbour + 1) * d];
                vg.iter()
                    .zip(zm.iter().zip(zn))
                    .map(|(&vgc, (&za, &zb))| vgc * (za - zb) * (za - zb))
                    .sum::<f64>()
                    .max(vg_mean * step_sq)
            } else {
                0.0
            };

            let score = (w_quad[m] * w_quad[m]) * (ve + grad_energy_var);
            if score > max_score {
                max_score = score;
                most_uncertain_node = m;
            }
            node_energy_variance.push(ve);
            node_gradient_variance.push(vg_mean);
            node_acquisition_score.push(score);
        }

        Ok(ChirpedActionQuadrature {
            potential_half_action_mean: mean_sv,
            potential_half_action_variance: var_sv,
            potential_half_action_std: var_sv.sqrt(),
            node_energy_variance,
            node_gradient_variance,
            node_acquisition_score,
            most_uncertain_node,
        })
    }
}

/// A [`Pes`] surrogate backed by [`ChirpedPhaseSpaceKernel`] around a quadratic
/// saddle expansion $(q_{\mathrm{TS}}, E_{\mathrm{TS}}, H_{\mathrm{TS}})$.
pub struct ChirpedGpPes<O: Pes> {
    oracle: O,
    x_ts: Vec<f64>,
    e_ts: f64,
    h_ts_z: Vec<f64>,
    sqrt_m: Vec<f64>,
    kernel: ChirpedPhaseSpaceKernel,
    phase: Phase,
}

impl<O: Pes> ChirpedGpPes<O> {
    /// Construct a chirped GP PES wrapper around `oracle` with saddle point
    /// `(x_ts, e_ts, h_ts_cartesian)` and atomic/coordinate `masses`.
    pub fn new(
        oracle: O,
        x_ts: &[f64],
        e_ts: f64,
        h_ts_cartesian: &[f64],
        masses: &[f64],
        length_parallel: f64,
        length_transverse: f64,
    ) -> Result<Self, SiError> {
        let d = x_ts.len();
        if d == 0 || masses.len() != d || h_ts_cartesian.len() != d * d {
            return Err(SiError::value(
                "ChirpedGpPes: saddle/mass dimension mismatch",
            ));
        }
        if x_ts
            .iter()
            .chain(h_ts_cartesian)
            .chain(masses)
            .any(|v| !v.is_finite())
            || !e_ts.is_finite()
            || masses.iter().any(|&m| m <= 0.0)
        {
            return Err(SiError::value(
                "ChirpedGpPes: non-finite saddle data or non-positive mass",
            ));
        }
        let sqrt_m: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
        let mut h_ts_z = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let sym = 0.5 * (h_ts_cartesian[i * d + j] + h_ts_cartesian[j * d + i]);
                h_ts_z[i * d + j] = sym / (sqrt_m[i] * sqrt_m[j]);
            }
        }
        // Automatically align the longitudinal lengthscale with the unstable
        // saddle eigenvector when one exists.
        let mut kernel = ChirpedPhaseSpaceKernel::new(d, length_parallel, length_transverse)?;
        if let Ok((evals, evecs)) = linalg::eigh(&h_ts_z, d) {
            if evals[0] < 0.0 {
                let mode: Vec<f64> = (0..d).map(|i| evecs[i * d]).collect();
                kernel = kernel.with_kink_direction(&mode)?;
            }
        }
        Ok(Self {
            oracle,
            x_ts: x_ts.to_vec(),
            e_ts,
            h_ts_z,
            sqrt_m,
            kernel,
            phase: Phase::Saddle,
        })
    }

    pub fn kernel(&self) -> &ChirpedPhaseSpaceKernel {
        &self.kernel
    }

    pub fn kernel_mut(&mut self) -> &mut ChirpedPhaseSpaceKernel {
        &mut self.kernel
    }

    pub fn oracle_mut(&mut self) -> &mut O {
        &mut self.oracle
    }

    /// Map Cartesian geometry $x$ to mass-weighted $z = M^{1/2}(x - x_{\mathrm{TS}})$.
    pub fn to_z(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.x_ts)
            .zip(&self.sqrt_m)
            .map(|((&xi, &x0), &sm)| (xi - x0) * sm)
            .collect()
    }

    fn saddle_quadratic_z(&self, z: &[f64]) -> (f64, Vec<f64>) {
        let d = self.x_ts.len();
        let mut hz = vec![0.0; d];
        for i in 0..d {
            let row = &self.h_ts_z[i * d..(i + 1) * d];
            hz[i] = row.iter().zip(z).map(|(h, zj)| h * zj).sum();
        }
        let e = self.e_ts + 0.5 * z.iter().zip(&hz).map(|(zi, hzi)| zi * hzi).sum::<f64>();
        (e, hz)
    }

    /// Evaluate the true oracle at `xs` (`n_geom` geometries of length `d`),
    /// add the residuals to the chirped phase-space kernel, and refit.
    pub fn observe(&mut self, xs: &[f64], n_geom: usize) -> Result<usize, SiError> {
        let d = self.x_ts.len();
        if xs.len() != n_geom * d {
            return Err(SiError::value(
                "ChirpedGpPes::observe: geometry batch length",
            ));
        }
        let got = self.oracle.try_evaluate(xs, n_geom, d, 1)?;
        let grad = got.gradient.ok_or_else(|| {
            SiError::runtime("ChirpedGpPes::observe: oracle returned no gradient")
        })?;
        let mut z_batch = Vec::with_capacity(n_geom * d);
        let mut e_res = Vec::with_capacity(n_geom);
        let mut g_res = Vec::with_capacity(n_geom * d);
        for m in 0..n_geom {
            let x = &xs[m * d..(m + 1) * d];
            let z = self.to_z(x);
            let (eq, gq_z) = self.saddle_quadratic_z(&z);
            e_res.push(got.energy[m] - eq);
            for i in 0..d {
                let gz_true = grad[m * d + i] / self.sqrt_m[i];
                g_res.push(gz_true - gq_z[i]);
            }
            z_batch.extend_from_slice(&z);
        }
        let added = self.kernel.add_energy_gradient(&z_batch, &e_res, &g_res)?;
        if self.kernel.n_points() > 0 {
            self.kernel.fit()?;
        }
        Ok(added)
    }
}

impl<O: Pes> Pes for ChirpedGpPes<O> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .unwrap_or_else(|e| panic!("ChirpedGpPes::evaluate failed: {e}"))
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        let d = self.x_ts.len();
        if n_dof != d || xs.len() != n_geom * d {
            return Err(SiError::value("ChirpedGpPes::try_evaluate: shape mismatch"));
        }
        let mut z_queries = Vec::with_capacity(n_geom * d);
        for x in xs.chunks(d) {
            z_queries.extend(self.to_z(x));
        }
        let want_hess = deriv >= 2;
        let (res_e, res_gz, res_hz) = if self.kernel.n_points() > 0 {
            self.kernel
                .predict_batch_parallel(&z_queries, n_geom, want_hess)?
        } else {
            (
                vec![0.0; n_geom],
                vec![0.0; n_geom * d],
                want_hess.then(|| vec![0.0; n_geom * d * d]),
            )
        };

        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = (deriv >= 1).then(|| Vec::with_capacity(n_geom * d));
        let mut hessian = want_hess.then(|| Vec::with_capacity(n_geom * d * d));

        for m in 0..n_geom {
            let zm = &z_queries[m * d..(m + 1) * d];
            let (eq, gq_z) = self.saddle_quadratic_z(zm);
            energy.push(eq + res_e[m]);
            if let Some(g_out) = &mut gradient {
                for i in 0..d {
                    g_out.push((gq_z[i] + res_gz[m * d + i]) * self.sqrt_m[i]);
                }
            }
            if let (Some(h_out), Some(rh_z)) = (&mut hessian, &res_hz) {
                let block = &rh_z[m * d * d..(m + 1) * d * d];
                for i in 0..d {
                    for j in 0..d {
                        let hz_ij = self.h_ts_z[i * d + j] + block[i * d + j];
                        h_out.push(hz_ij * self.sqrt_m[i] * self.sqrt_m[j]);
                    }
                }
            }
        }
        Ok(PesDeriv {
            energy,
            gradient,
            hessian,
        })
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let d = self.x_ts.len();
        if x.len() != d || v.len() != d {
            return Err(SiError::value("ChirpedGpPes::directional: length mismatch"));
        }
        let got = self.try_evaluate(x, 1, d, 2)?;
        let h = got.hessian.expect("deriv 2 produces hessian");
        let mut hv = vec![0.0; d];
        for i in 0..d {
            hv[i] = (0..d).map(|j| h[i * d + j] * v[j]).sum();
        }
        let scale = h.iter().map(|val| val.abs()).fold(1.0_f64, f64::max);
        Ok(DirectionalProduct::quadratic(hv, (2 * d * d) as u64, scale))
    }

    fn curvature_without_surface_calls(&self) -> bool {
        true
    }

    fn values_without_surface_calls(&self) -> bool {
        true
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
    }
}

/// Goswami warped circle Hessian Gaussian process along an instanton orbit.
///
/// Generalizes `gpridge.instanton.circle_hess.PathHessianGP` from the uniform
/// circle coordinate $c(\tau) = \cos(2\pi\tau/\beta)$ to the chirp-warped
/// coordinate $\xi(\tau) = \cos(\pi u(\tau))$, where $u(\tau) \in [0, 1]$ is
/// the inverse of a [`ChirpSchedule`] on the half-period $[0, \beta/2]$ (with
/// even reflection $\tau \leftrightarrow \beta - \tau$ on $[\beta/2, \beta]$).
#[derive(Debug, Clone)]
pub struct ChirpedPathHessianKernel {
    schedule: ChirpSchedule,
    half_period: f64,
    d: usize,
    length: f64,
    jitter: f64,
    /// Stored warped angles $\pi u_k \in [0, \pi]$.
    warped_angles: Vec<f64>,
    /// Stored flattened $d \times d$ Hessians, row-major `(n_samples, d * d)`.
    values: Vec<f64>,
    /// Factor of the covariance. It is absent before a fit and after every
    /// change of the data.
    factor: Option<CovarianceFactor>,
    /// Posterior weights `(n_samples, d * d)`.
    alpha: Vec<f64>,
    /// Profiled elementwise signal variance `(d * d,)`.
    sigma2: Vec<f64>,
    /// Use a GPU factor when one is available and the matrix is large enough.
    gpu: bool,
}

impl ChirpedPathHessianKernel {
    pub fn new(schedule: ChirpSchedule, half_period: f64, d: usize) -> Result<Self, SiError> {
        if !(half_period.is_finite() && half_period > 0.0) || d == 0 {
            return Err(SiError::value(
                "ChirpedPathHessianKernel: half_period must be positive and d >= 1",
            ));
        }
        Ok(Self {
            schedule,
            half_period,
            d,
            length: 0.4,
            jitter: 1.0e-10,
            warped_angles: Vec::new(),
            values: Vec::new(),
            factor: None,
            alpha: Vec::new(),
            sigma2: vec![0.0; d * d],
            gpu: true,
        })
    }

    pub fn n_samples(&self) -> usize {
        self.warped_angles.len()
    }

    pub fn lengthscale(&self) -> f64 {
        self.length
    }

    /// Map any physical imaginary time $\tau \in \mathbb{R}$ (with period
    /// $\beta = 2\,\text{half\_period}$) to the warped angle $\phi(\tau) = \pi u(\tau) \in [0, \pi]$.
    pub fn warped_angle_from_tau(&self, tau: f64) -> f64 {
        let beta = 2.0 * self.half_period;
        let wrapped = tau.rem_euclid(beta);
        let folded = if wrapped > self.half_period {
            beta - wrapped
        } else {
            wrapped
        };
        let u = self.invert_tau_to_u(folded);
        std::f64::consts::PI * u.clamp(0.0, 1.0)
    }

    /// Invert the monotone schedule $\tau(u)$ on $u \in [0, 1]$ by safeguarded
    /// Newton–bisection to machine precision.
    pub fn invert_tau_to_u(&self, tau_target: f64) -> f64 {
        if tau_target <= 0.0 {
            return 0.0;
        }
        if tau_target >= self.half_period {
            return 1.0;
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut u = (tau_target / self.half_period).clamp(0.0, 1.0);
        for _ in 0..64 {
            let f = self.schedule.tau(u) - tau_target;
            if f.abs() <= 1.0e-15 * self.half_period {
                break;
            }
            if f < 0.0 {
                lo = u;
            } else {
                hi = u;
            }
            let df = self.schedule.jacobian(u);
            let next = if df > 0.0 {
                u - f / df
            } else {
                0.5 * (lo + hi)
            };
            u = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        }
        u
    }

    /// Add Hessian samples at physical imaginary times `taus` (`n` values) with
    /// row-major `(n, d, d)` matrices `hessians`. Equivalent reflected or
    /// duplicate warped angles within `1e-8` are deduplicated.
    pub fn add_tau_samples(&mut self, taus: &[f64], hessians: &[f64]) -> Result<usize, SiError> {
        let n = taus.len();
        let d2 = self.d * self.d;
        if hessians.len() != n * d2 || taus.iter().chain(hessians).any(|v| !v.is_finite()) {
            return Err(SiError::value(
                "ChirpedPathHessianKernel::add_tau_samples: shape or finiteness error",
            ));
        }
        let mut added = 0;
        for (i, &tau) in taus.iter().enumerate() {
            let phi = self.warped_angle_from_tau(tau);
            if self
                .warped_angles
                .iter()
                .any(|&existing| (existing - phi).abs() < 1.0e-8)
            {
                continue;
            }
            self.warped_angles.push(phi);
            self.values
                .extend_from_slice(&hessians[i * d2..(i + 1) * d2]);
            added += 1;
        }
        if added > 0 {
            self.factor = None;
        }
        Ok(added)
    }

    fn design_matrix(&self, ell: f64) -> Vec<f64> {
        let n = self.n_samples();
        let c: Vec<f64> = self
            .warped_angles
            .iter()
            .map(|&phi| rgsafemath_core::cos_certified(phi))
            .collect();
        let mut kern = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (c[i] - c[j]) / ell;
                kern[i * n + j] = rgsafemath_core::exp_certified(-0.5 * d * d);
            }
            kern[i * n + i] += self.jitter;
        }
        kern
    }

    /// Weights `K⁻¹ Y` of the stored Hessians and `yᵀ K⁻¹ y` for each of their
    /// `d * d` elements.
    fn weights(&self, factor: &CovarianceFactor) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let d2 = self.d * self.d;
        let alpha = factor.solve(&self.values, d2)?;
        let mut quad = vec![0.0; d2];
        for (values, weights) in self.values.chunks_exact(d2).zip(alpha.chunks_exact(d2)) {
            for ((sum, y), a) in quad.iter_mut().zip(values).zip(weights) {
                *sum += y * a;
            }
        }
        Ok((alpha, quad))
    }

    /// Fit the warped cosine lengthscale $\ell_\xi$ by profiled marginal
    /// likelihood over `grid` (or the default geometric grid on $[0.05, 1.5]$).
    pub fn fit(&mut self, grid: Option<&[f64]>) -> Result<f64, SiError> {
        let n = self.n_samples();
        if n == 0 {
            return Err(SiError::runtime(
                "ChirpedPathHessianKernel::fit: no samples added",
            ));
        }
        if n < 2 {
            self.length = 0.5;
            self.factor_at(self.length)?;
            return Ok(self.length);
        }
        let default_grid = [0.05, 0.081, 0.131, 0.212, 0.343, 0.556, 0.900, 1.458];
        let candidates = grid.unwrap_or(&default_grid);
        let mut best_ell = 0.4;
        let mut best_score = f64::NEG_INFINITY;
        for &ell in candidates {
            if !(ell.is_finite() && ell > 0.0) {
                continue;
            }
            let kern = self.design_matrix(ell);
            let Ok(factor) = CovarianceFactor::new(&kern, n, self.gpu) else {
                continue;
            };
            let Ok((_, quad)) = self.weights(&factor) else {
                continue;
            };
            let logdet = factor.log_det();
            let mut score = 0.0;
            for q in quad {
                let s2 = (q / (n as f64)).max(1.0e-18);
                score += -0.5 * (n as f64) * rgsafemath_core::ln_certified(s2) - 0.5 * logdet;
            }
            if score > best_score {
                best_score = score;
                best_ell = ell;
            }
        }
        self.length = best_ell;
        self.factor_at(best_ell)?;
        Ok(best_ell)
    }

    fn factor_at(&mut self, ell: f64) -> Result<(), SiError> {
        let n = self.n_samples();
        let factor = CovarianceFactor::new(&self.design_matrix(ell), n, self.gpu)?;
        let (alpha, quad) = self.weights(&factor)?;
        self.sigma2 = quad.iter().map(|q| (q / (n as f64)).max(0.0)).collect();
        self.alpha = alpha;
        self.factor = Some(factor);
        Ok(())
    }

    /// Predict the interpolated Hessians `(n_queries, d, d)` and the RMS
    /// posterior standard deviation over matrix elements at physical imaginary
    /// times `query_taus`.
    pub fn predict_at_taus(&mut self, query_taus: &[f64]) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        if self.factor.is_none() {
            self.fit(None)?;
        }
        let Some(factor) = &self.factor else {
            return Err(SiError::runtime(
                "ChirpedPathHessianKernel::predict_at_taus: the fit left no factor",
            ));
        };
        let n = self.n_samples();
        let nq = query_taus.len();
        let d2 = self.d * self.d;
        let c_train: Vec<f64> = self
            .warped_angles
            .iter()
            .map(|&phi| rgsafemath_core::cos_certified(phi))
            .collect();

        let results: Vec<(Vec<f64>, f64)> = query_taus
            .par_iter()
            .map(|&tau| {
                let mut phi = self.warped_angle_from_tau(tau);
                for &t_phi in &self.warped_angles {
                    if (phi - t_phi).abs() < 1.0e-8 {
                        phi = t_phi;
                        break;
                    }
                }
                let cq = rgsafemath_core::cos_certified(phi);
                let cross: Vec<f64> = c_train
                    .iter()
                    .map(|&ct| {
                        let delta = (cq - ct) / self.length;
                        rgsafemath_core::exp_certified(-0.5 * delta * delta)
                    })
                    .collect();
                let mut mean = vec![0.0; d2];
                for r in 0..n {
                    let kr = cross[r];
                    let row = &self.alpha[r * d2..(r + 1) * d2];
                    for col in 0..d2 {
                        mean[col] += kr * row[col];
                    }
                }
                let solved = factor.half_solve(cross)?;
                let var_unit = (1.0 - solved.iter().map(|x| x * x).sum::<f64>()).max(0.0);
                let mean_sigma2 = self.sigma2.iter().sum::<f64>() / (d2 as f64);
                let std = (var_unit * mean_sigma2).sqrt();
                Ok((mean, std))
            })
            .collect::<Result<_, SiError>>()?;

        let mut all_means = Vec::with_capacity(nq * d2);
        let mut all_stds = Vec::with_capacity(nq);
        for (m, s) in results {
            all_means.extend_from_slice(&m);
            all_stds.push(s);
        }
        Ok((all_means, all_stds))
    }
}

/// Cholesky factor `A = L Lᵀ` of a covariance, made on the host or on a GPU.
#[derive(Debug, Clone)]
enum CovarianceFactor {
    Host(SpdFactor),
    Gpu(linalg::SpdFactor),
}

impl CovarianceFactor {
    /// With `gpu` a device factors a matrix that is large enough for it. The
    /// host does it when there is no device or when the device fails.
    fn new(a: &[f64], n: usize, gpu: bool) -> Result<Self, SiError> {
        if gpu && n >= crate::gpu::MIN_GPU_DENSE_ORDER && crate::gpu::gpu_available() {
            if let Ok(lower) = crate::gpu::gpu_cholesky_lower(a, n) {
                return Ok(Self::Gpu(linalg::SpdFactor::from_lower(&lower, n)));
            }
        }
        crate::spd_chol::symmetric_part(a, n)
            .map(Self::Host)
            .map_err(|refusal| {
                SiError::runtime(format!(
                    "the covariance matrix is not positive definite: {refusal}"
                ))
            })
    }

    fn log_det(&self) -> f64 {
        match self {
            Self::Host(factor) => factor.log_det(),
            Self::Gpu(factor) => factor.log_det(),
        }
    }

    /// `L⁻¹ b`.
    fn half_solve(&self, mut b: Vec<f64>) -> Result<Vec<f64>, SiError> {
        match self {
            Self::Host(factor) => {
                factor
                    .forward(&mut b, 1, StorageOrder::RowMajor)
                    .map_err(unsolved)?;
                Ok(b)
            }
            Self::Gpu(factor) => {
                linalg::half_solve_spd_columns(factor, &b, 1).map_err(SiError::Spd)
            }
        }
    }

    /// `A⁻¹ B` for a row-major `B` with `columns` columns.
    fn solve(&self, b: &[f64], columns: usize) -> Result<Vec<f64>, SiError> {
        match self {
            Self::Host(factor) => {
                let mut x = b.to_vec();
                factor
                    .solve(&mut x, columns, StorageOrder::RowMajor)
                    .map_err(unsolved)?;
                Ok(x)
            }
            Self::Gpu(factor) => {
                linalg::solve_spd_columns(factor, b, columns).map_err(SiError::Spd)
            }
        }
    }
}

fn unsolved(error: SpdFactorError) -> SiError {
    SiError::runtime(format!(
        "a solve with the covariance factor failed: {error}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirped_hill::ChirpSchedule;

    #[test]
    fn both_arms_of_the_covariance_factor_agree() {
        let n = 12;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let gap = (i as f64 - j as f64) / 2.0;
                a[i * n + j] = (-0.5 * gap * gap).exp();
            }
            a[i * n + i] += 0.05;
        }
        let shared = crate::spd_chol::symmetric_part(&a, n).unwrap();
        let lower = shared.lower(StorageOrder::RowMajor);
        let device = CovarianceFactor::Gpu(linalg::SpdFactor::from_lower(&lower, n));
        let host = CovarianceFactor::Host(shared);
        let b: Vec<f64> = (0..3 * n).map(|k| (0.7 * k as f64).sin()).collect();
        // The eigenvalues lie between 0.05 and 5.1, so two solutions of order
        // 12 differ by less than 12 * 5.1 / 0.05 units of rounding of an entry
        // that stays below 70.
        let close = |left: &[f64], right: &[f64]| {
            assert_eq!(left.len(), right.len());
            for (x, y) in left.iter().zip(right) {
                assert!((x - y).abs() < 1.0e-11, "{x:e} against {y:e}");
            }
        };
        close(&[host.log_det()], &[device.log_det()]);
        close(
            &host.half_solve(b[..n].to_vec()).unwrap(),
            &device.half_solve(b[..n].to_vec()).unwrap(),
        );
        close(&host.solve(&b, 3).unwrap(), &device.solve(&b, 3).unwrap());
        assert!(host.solve(&b, 2).is_err() && device.solve(&b, 2).is_err());
    }

    #[test]
    fn chirped_phase_space_kernel_interpolates_energy_gradient_and_hessian_forms() {
        let d = 2;
        let mut kernel = ChirpedPhaseSpaceKernel::new(d, 0.75, 1.15)
            .unwrap()
            .with_kink_direction(&[1.0, 0.0])
            .unwrap()
            .with_noise(1.0e-8, 1.0e-8, 1.0e-8, 1.0e-10)
            .unwrap();

        let scale = 0.85_f64;
        let truth = |z: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
            let r2 = z[0] * z[0] + z[1] * z[1];
            let e = (-0.5 * r2 / (scale * scale)).exp();
            let g = vec![-e * z[0] / (scale * scale), -e * z[1] / (scale * scale)];
            let s4 = scale.powi(4);
            let s2 = scale * scale;
            let h = vec![
                e * (z[0] * z[0] / s4 - 1.0 / s2),
                e * (z[0] * z[1] / s4),
                e * (z[1] * z[0] / s4),
                e * (z[1] * z[1] / s4 - 1.0 / s2),
            ];
            (e, g, h)
        };

        let samples = [
            [0.0, 0.0],
            [0.25, -0.15],
            [-0.30, 0.20],
            [0.15, 0.25],
            [-0.20, -0.25],
        ];
        for (idx, pt) in samples.iter().enumerate() {
            let (e, g, h) = truth(pt);
            kernel.add_energy_gradient(pt, &[e], &g).unwrap();
            if idx == 0 {
                let u = [1.0, 0.0];
                kernel.add_hessian_form(0, &u, &u, h[0]).unwrap();
            }
        }
        let lml = kernel.fit().unwrap();
        assert!(lml.is_finite());

        // Check interpolation at training points and finite-difference consistency
        let query = [0.12, -0.08];
        let (e_pred, g_pred, h_pred) = kernel.predict_point(&query, true).unwrap();
        let h_pred = h_pred.unwrap();
        let (e_true, g_true, _) = truth(&query);
        assert!((e_pred - e_true).abs() < 5.0e-4, "{e_pred} vs {e_true}");
        assert!((g_pred[0] - g_true[0]).abs() < 5.0e-3);

        // Verify analytic Hessian matches central difference of predicted gradient
        let step = 1.0e-5;
        for col in 0..d {
            let mut qp = query;
            let mut qm = query;
            qp[col] += step;
            qm[col] -= step;
            let (_, gp, _) = kernel.predict_point(&qp, false).unwrap();
            let (_, gm, _) = kernel.predict_point(&qm, false).unwrap();
            for row in 0..d {
                let fd = (gp[row] - gm[row]) / (2.0 * step);
                assert!(
                    (h_pred[row * d + col] - fd).abs() < 1.0e-6,
                    "Hessian ({row},{col}): analytic {} vs fd {}",
                    h_pred[row * d + col],
                    fd
                );
            }
        }

        // Verify trace-curvature variance is non-negative and drops near observed Hessian form
        let a_proj = [1.0, 0.0, 0.0, 0.0];
        let var_at_0 = kernel.hessian_trace_variance(&samples[0], &a_proj).unwrap();
        let var_away = kernel.hessian_trace_variance(&[0.9, 0.9], &a_proj).unwrap();
        assert!(
            var_at_0 >= 0.0 && var_at_0 < 1.0e-4,
            "var_at_0 = {var_at_0}"
        );
        assert!(var_away > var_at_0, "{var_away} <= {var_at_0}");
    }

    #[test]
    fn goswami_chirped_path_hessian_kernel_beats_uniform_circle_on_cold_kink() {
        let half_period = 60.0_f64;
        let tau_0 = 2.0_f64;
        let alpha = 2.0 * crate::chirped_hill::solve_sinh_over_alpha(half_period / (3.0 * tau_0));
        let chirped_sched = ChirpSchedule::CenteredSinh {
            half_period,
            alpha,
            center: 0.5,
        };
        let uniform_sched = ChirpSchedule::Uniform { half_period };

        // True bounce potential curvature W(tau) = 1 - 6 sech^2((tau - P/2)/tau_0)
        let true_w = |tau: f64| -> f64 {
            let x = (tau - 0.5 * half_period) / tau_0;
            1.0 - 6.0 / (x.cosh() * x.cosh())
        };

        // Place 11 training nodes uniformly in the chirp parameter u in [0, 1]
        // for the chirped kernel, and 11 uniform tau nodes for the uniform circle kernel.
        let n_train = 11;
        let mut chirped_gp = ChirpedPathHessianKernel::new(chirped_sched, half_period, 1).unwrap();
        let mut uniform_gp = ChirpedPathHessianKernel::new(uniform_sched, half_period, 1).unwrap();

        let taus_chirped: Vec<f64> = (0..n_train)
            .map(|i| chirped_sched.tau(i as f64 / (n_train - 1) as f64))
            .collect();
        let w_chirped: Vec<f64> = taus_chirped.iter().map(|&t| true_w(t)).collect();
        chirped_gp
            .add_tau_samples(&taus_chirped, &w_chirped)
            .unwrap();
        chirped_gp.fit(None).unwrap();

        let taus_uniform: Vec<f64> = (0..n_train)
            .map(|i| uniform_sched.tau(i as f64 / (n_train - 1) as f64))
            .collect();
        let w_uniform: Vec<f64> = taus_uniform.iter().map(|&t| true_w(t)).collect();
        uniform_gp
            .add_tau_samples(&taus_uniform, &w_uniform)
            .unwrap();
        uniform_gp.fit(None).unwrap();

        // Evaluate across the kink region [P/2 - 2*tau_0, P/2 + 2*tau_0]
        let query_taus: Vec<f64> = (0..41)
            .map(|k| 0.5 * half_period + (-2.0 + 4.0 * (k as f64) / 40.0) * tau_0)
            .collect();
        let (pred_chirped, std_chirped) = chirped_gp.predict_at_taus(&query_taus).unwrap();
        let (pred_uniform, _) = uniform_gp.predict_at_taus(&query_taus).unwrap();

        let err_chirped = query_taus
            .iter()
            .zip(&pred_chirped)
            .map(|(&t, &p)| (p - true_w(t)).abs())
            .fold(0.0_f64, f64::max);
        let err_uniform = query_taus
            .iter()
            .zip(&pred_uniform)
            .map(|(&t, &p)| (p - true_w(t)).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            err_chirped < 0.05 * err_uniform,
            "chirped GP kink error ({err_chirped:.3e}) must be < 5% of uniform circle GP error ({err_uniform:.3e})"
        );
        assert!(std_chirped.iter().all(|s| s.is_finite() && *s >= 0.0));
    }
}
