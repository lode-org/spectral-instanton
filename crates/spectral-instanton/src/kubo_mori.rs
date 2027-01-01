//! Noncommutative Kubo–Mori composition theorem for the Goswami factor and
//! fourth-order positive Gauss–Lobatto reaction-spectrum compression.
//!
//! 1. **Reaction-operator Kubo–Mori composition:** for an energy-dependent
//!    positive reaction operator `exp[K(λ, E)]` with
//!    `K(λ, E) = K_0(E) + Σ_i λ_i A_i(E)` and
//!    `L(λ) = ln ∫ e^{−β E} Tr exp[K(λ, E)] dE`:
//!    - `∂_i L = ⟨A_i⟩` (equilibrium expectation),
//!    - `∂_i ∂_j L = L_{ij}` (Kubo–Mori covariance via the Duhamel logarithmic
//!      mean `(p − q)/(ln p − ln q)`, PSD and bounded by `√(L_{ii} L_{jj})`),
//!    - exact interaction error of multiplying independent factors:
//!      `L(1,1) − L(1,0) − L(0,1) + L(0,0) = ∫_{[0,1]²} L_{12}(λ) dλ₁ dλ₂`,
//!    - exact path-integrated attribution `a_i = ∫_0¹ ∂_i L(t, …, t) dt` with
//!      `Σ_i a_i = L(1) − L(0)` and zero double counting,
//!    - Weyl operator enclosure `e^{−δ} Tr exp K̃ ≤ Tr exp K ≤ e^{δ} Tr exp K̃`
//!      for any Hermitian perturbation `‖K − K̃‖₂ ≤ δ`.
//! 2. **Fourth-order positive Gauss–Lobatto panel compression:** from four
//!    exact panel moments `(m_0, m_1, m_2, m_3)` of any nonnegative reaction
//!    measure on `[a, b]`, the 2-point Gauss rule gives a guaranteed lower
//!    bound and the 3-point Lobatto rule gives a guaranteed upper bound for
//!    every `f` with `f'''' ≥ 0` (including `e^{−β E}` at every temperature
//!    `β` without re-evaluating the spectrum).
//!
//! References:
//! - U. Manthe and W. H. Miller, J. Chem. Phys. 99, 3411 (1993),
//!   doi:10.1063/1.465151.
//! - G. E. Crooks, Phys. Rev. Lett. 99, 100602 (2007),
//!   doi:10.1103/PhysRevLett.99.100602.
//! - J. E. Lawrence and J. O. Richardson, Faraday Discuss. 238, 204 (2022),
//!   doi:10.1039/D2FD00063F.

use crate::error::SiError;
use crate::golden::gauss_legendre;
use crate::linalg;
use crate::quad::gauss_legendre_rule;

/// Logarithmic mean `Λ(p, q) = (p − q) / (ln p − ln q)` for `p, q > 0`,
/// using the exact smooth Taylor limit near `p = q`.
pub fn log_mean(p: f64, q: f64) -> f64 {
    if p <= 0.0 || q <= 0.0 {
        return 0.0;
    }
    let ratio = p / q;
    let eps = ratio - 1.0;
    if eps.abs() < 1e-5 {
        // p / q = 1 + eps => (p - q) / ln(p / q) = q * eps / ln(1 + eps)
        // = q * (1 + eps/2 - eps^2/12 + eps^3/24 - 19 eps^4/720).
        q * (1.0 + eps * (0.5 + eps * (-1.0 / 12.0 + eps * (1.0 / 24.0 - 19.0 * eps / 720.0))))
    } else {
        (p - q) / rgsafemath_core::ln_certified(ratio)
    }
}

/// Evaluate `L(λ)`, its gradient `∂_i L`, and its exact symmetric PSD
/// Kubo–Mori covariance matrix `L_{ij}` on a quadrature grid of real-symmetric
/// `d × d` energy-dependent Hermitian log-operators
/// `K(λ, E_q) = K_0(E_q) + Σ_i λ_i A_i(E_q)` with Boltzmann weights
/// `w_q exp(−β E_q)`.
///
/// Here `k0[q]` and `a_ops[i][q]` are row-major `d × d` real symmetric matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct KuboMoriEval {
    pub log_z: f64,
    pub grad: Vec<f64>,
    /// Row-major `m × m` PSD Kubo–Mori covariance matrix `L_{ij}`.
    pub cov: Vec<f64>,
}

pub fn eval_kubo_mori_real(
    energies: &[f64],
    quad_weights: &[f64],
    beta: f64,
    d: usize,
    k0: &[Vec<f64>],
    a_ops: &[Vec<Vec<f64>>],
    lambda: &[f64],
) -> Result<KuboMoriEval, SiError> {
    let n_e = energies.len();
    let m = a_ops.len();
    if n_e == 0
        || quad_weights.len() != n_e
        || k0.len() != n_e
        || lambda.len() != m
        || d == 0
        || !beta.is_finite()
    {
        return Err(SiError::value("invalid eval_kubo_mori_real dimensions"));
    }

    // First pass: eigendecompose K(λ, E_q) and find maximum exponent for overflow-safe shift.
    let mut eigs = Vec::with_capacity(n_e);
    let mut max_exp = f64::NEG_INFINITY;
    for q in 0..n_e {
        let mut k_mat = k0[q].clone();
        if k_mat.len() != d * d {
            return Err(SiError::value("K0 block has wrong dimension"));
        }
        for (i, &lam_i) in lambda.iter().enumerate() {
            let op = &a_ops[i][q];
            if op.len() != d * d {
                return Err(SiError::value("A_i block has wrong dimension"));
            }
            for idx in 0..d * d {
                k_mat[idx] += lam_i * op[idx];
            }
        }
        let (evals, evecs) = linalg::eigh(&k_mat, d)?;
        for &ev in &evals {
            let ex = -beta * energies[q] + ev;
            if ex > max_exp {
                max_exp = ex;
            }
        }
        eigs.push((evals, evecs));
    }

    let mut z_shift = 0.0;
    let mut first = vec![0.0; m];
    let mut second = vec![0.0; m * m];

    for q in 0..n_e {
        let (ref evals, ref evecs) = eigs[q];
        let wq = quad_weights[q];
        let p: Vec<f64> = evals
            .iter()
            .map(|&ev| rgsafemath_core::exp_certified(-beta * energies[q] + ev - max_exp))
            .collect();
        for &pa in &p {
            z_shift += wq * pa;
        }
        // Transform each A_i(E_q) into the eigenbasis of K(λ, E_q): Â_i = Vᵀ A_i V.
        let mut a_hat = Vec::with_capacity(m);
        for op_list in a_ops {
            let op = &op_list[q];
            let mut tmp = vec![0.0; d * d];
            for i in 0..d {
                for a in 0..d {
                    let mut s = 0.0;
                    for j in 0..d {
                        s += op[i * d + j] * evecs[j * d + a];
                    }
                    tmp[i * d + a] = s;
                }
            }
            let mut hat = vec![0.0; d * d];
            for a in 0..d {
                for b in 0..d {
                    let mut s = 0.0;
                    for i in 0..d {
                        s += evecs[i * d + a] * tmp[i * d + b];
                    }
                    hat[a * d + b] = s;
                }
            }
            a_hat.push(hat);
        }

        for i in 0..m {
            let mut tr_i = 0.0;
            for a in 0..d {
                tr_i += p[a] * a_hat[i][a * d + a];
            }
            first[i] += wq * tr_i;
            for j in i..m {
                let mut km = 0.0;
                for a in 0..d {
                    for b in 0..d {
                        let lm = log_mean(p[a], p[b]);
                        km += lm * a_hat[i][a * d + b] * a_hat[j][b * d + a];
                    }
                }
                second[i * m + j] += wq * km;
            }
        }
    }

    if !(z_shift.is_finite() && z_shift > 0.0) {
        return Err(SiError::runtime("non-positive Kubo-Mori partition sum"));
    }
    let inv_z = 1.0 / z_shift;
    let log_z = rgsafemath_core::ln_certified(z_shift) + max_exp;
    let grad: Vec<f64> = first.iter().map(|&v| v * inv_z).collect();
    let mut cov = vec![0.0; m * m];
    for i in 0..m {
        for j in i..m {
            let c = second[i * m + j] * inv_z - grad[i] * grad[j];
            cov[i * m + j] = c;
            cov[j * m + i] = c;
        }
    }
    Ok(KuboMoriEval { log_z, grad, cov })
}

/// Noncommuting two-channel Pauli benchmark from `composition.py` (`E ∈ [0, 12]`).
/// Uses the exact closed-form `SU(2)` trace identity
/// `Tr exp(c_0 I + v · σ) = 2 exp(c_0) cosh(‖v‖)` and its exact analytical
/// Kubo–Mori derivatives, matching Hermitian 2×2 matrix exponentiation to
/// machine precision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauliCompositionResult {
    pub log_factor_a: f64,
    pub log_factor_b: f64,
    pub log_factor_joint: f64,
    pub naive_product_factor: f64,
    pub joint_factor: f64,
    pub naive_relative_error: f64,
    pub exact_log_interaction: f64,
    pub cov_integral_interaction: f64,
    pub interaction_abs_diff: f64,
    pub path_attribution: [f64; 2],
}

fn pauli_eval_at(e_grid: &[f64], s: f64, t: f64) -> (f64, f64, f64, f64) {
    let n = e_grid.len();
    let h = (e_grid[n - 1] - e_grid[0]) / (n - 1) as f64;
    let (mut zf, mut za, mut zb, mut zab) = (0.0, 0.0, 0.0, 0.0);
    for (idx, &e) in e_grid.iter().enumerate() {
        let w = if idx == 0 || idx == n - 1 {
            1.0
        } else if idx % 2 == 1 {
            4.0
        } else {
            2.0
        } * (h / 3.0);
        let a0 = 0.4 * rgsafemath_core::exp_certified(-0.5 * e);
        let b0 = -0.5 / (1.0 + e);
        let a = [0.8 / (1.0 + e), 0.35, 0.0];
        let b = [-0.65 / (1.0 + e), 0.0, 0.4];
        let v = [
            0.25 * rgsafemath_core::tanh_certified(e - 1.0) + s * a[0] + t * b[0],
            s * a[1] + t * b[1],
            0.35 + s * a[2] + t * b[2],
        ];
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let ra = (v[0] * a[0] + v[1] * a[1] + v[2] * a[2]) / r;
        let rb = (v[0] * b[0] + v[1] * b[1] + v[2] * b[2]) / r;
        let ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let rab = (ab - ra * rb) / r;
        let ex = 2.0
            * rgsafemath_core::exp_certified(
                -1.4 * e - 2.2 + 0.9 * rgsafemath_core::tanh_certified(e - 1.0) + s * a0 + t * b0,
            );
        let ch = rgsafemath_core::cosh_certified(r);
        let sh = rgsafemath_core::sinh_certified(r);
        zf += w * ex * ch;
        za += w * ex * (a0 * ch + ra * sh);
        zb += w * ex * (b0 * ch + rb * sh);
        zab += w * ex * ((a0 * b0 + ra * rb) * ch + (a0 * rb + b0 * ra + rab) * sh);
    }
    let ga = za / zf;
    let gb = zb / zf;
    let cov_ab = zab / zf - ga * gb;
    (rgsafemath_core::ln_certified(zf), ga, gb, cov_ab)
}

/// Run the two-channel noncommuting Pauli composition benchmark, verifying the
/// exact unit-square Kubo–Mori covariance interaction identity and path
/// attribution.
pub fn pauli_composition_benchmark() -> Result<PauliCompositionResult, SiError> {
    let n_e = 2401usize;
    let e_grid: Vec<f64> = (0..n_e)
        .map(|i| 12.0 * i as f64 / (n_e - 1) as f64)
        .collect();
    let l0 = pauli_eval_at(&e_grid, 0.0, 0.0).0;
    let la = pauli_eval_at(&e_grid, 1.0, 0.0).0 - l0;
    let lb = pauli_eval_at(&e_grid, 0.0, 1.0).0 - l0;
    let ljoint = pauli_eval_at(&e_grid, 1.0, 1.0).0 - l0;

    let rule = gauss_legendre(16)?;
    let mut cov_int = 0.0;
    let mut attr = [0.0, 0.0];
    for (&s, &ws) in rule.phi.iter().zip(&rule.weight) {
        let (_, ga, gb, _) = pauli_eval_at(&e_grid, s, s);
        attr[0] += ws * ga;
        attr[1] += ws * gb;
        for (&t, &wt) in rule.phi.iter().zip(&rule.weight) {
            let (_, _, _, cab) = pauli_eval_at(&e_grid, s, t);
            cov_int += ws * wt * cab;
        }
    }
    let exact_inter = ljoint - la - lb;
    let naive_prod = rgsafemath_core::exp_certified(la + lb);
    let joint_val = rgsafemath_core::exp_certified(ljoint);
    Ok(PauliCompositionResult {
        log_factor_a: la,
        log_factor_b: lb,
        log_factor_joint: ljoint,
        naive_product_factor: naive_prod,
        joint_factor: joint_val,
        naive_relative_error: rgsafemath_core::expm1_certified(la + lb - ljoint),
        exact_log_interaction: exact_inter,
        cov_integral_interaction: cov_int,
        interaction_abs_diff: (exact_inter - cov_int).abs(),
        path_attribution: attr,
    })
}

/// Fourth-order positive panel moment compression for a nonnegative measure on
/// `[a, b]` given its four scaled moments `m_k = ∫_a^b ((E − mid)/rad)^k dμ(E)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositivePanelMoments {
    pub mid: f64,
    pub rad: f64,
    pub m0: f64,
    /// Two-point Gauss nodes in `[-1, 1]` and positive weights (sum = `m0`).
    pub gauss_nodes: [f64; 2],
    pub gauss_weights: [f64; 2],
    /// Three-point Lobatto nodes `[-1, c, 1]` and positive weights (sum = `m0`).
    pub lobatto_nodes: [f64; 3],
    pub lobatto_weights: [f64; 3],
}

impl PositivePanelMoments {
    /// Build 2-point Gauss (lower bound) and 3-point Lobatto (upper bound)
    /// rules from raw moments `[m0, m1, m2, m3]` on `[a, b]`.
    pub fn from_moments(a: f64, b: f64, m: [f64; 4]) -> Result<Self, SiError> {
        if !(a.is_finite() && b.is_finite() && b > a && m[0].is_finite() && m[0] >= 0.0) {
            return Err(SiError::value("invalid panel bounds or negative mass"));
        }
        let mid = 0.5 * (a + b);
        let rad = 0.5 * (b - a);
        let m0 = m[0];
        if m0 == 0.0 {
            return Ok(Self {
                mid,
                rad,
                m0: 0.0,
                gauss_nodes: [0.0, 0.0],
                gauss_weights: [0.0, 0.0],
                lobatto_nodes: [-1.0, 0.0, 1.0],
                lobatto_weights: [0.0, 0.0, 0.0],
            });
        }
        let u = m[1] / m0;
        let v = m[2] / m0;
        let w = m[3] / m0;
        let var = v - u * u;
        if var <= 1e-14 {
            // Atomic measure concentrated at u.
            let u_clamped = u.clamp(-1.0, 1.0);
            return Ok(Self {
                mid,
                rad,
                m0,
                gauss_nodes: [u_clamped, u_clamped],
                gauss_weights: [m0, 0.0],
                lobatto_nodes: [-1.0, u_clamped, 1.0],
                lobatto_weights: [0.0, m0, 0.0],
            });
        }
        // 2-point Gauss: roots of x² + A x + B = 0.
        let a_coef = (u * v - w) / var;
        let b_coef = -v - a_coef * u;
        let disc = (a_coef * a_coef - 4.0 * b_coef).max(0.0).sqrt();
        let g0 = 0.5 * (-a_coef - disc);
        let g1 = 0.5 * (-a_coef + disc);
        let p0 = ((g1 - u) / (g1 - g0)).clamp(0.0, 1.0);

        // 3-point Lobatto: endpoints ±1 and interior node c = (w − u)/(v − 1).
        let (c, wl, wc, wr) = if (1.0 - v).abs() <= 1e-14 {
            let wr = 0.5 * (1.0 + u).clamp(0.0, 2.0);
            (0.0, 1.0 - wr, 0.0, wr)
        } else {
            let c = ((w - u) / (v - 1.0)).clamp(-1.0 + 1e-12, 1.0 - 1e-12);
            let wc = ((1.0 - v) / (1.0 - c * c)).clamp(0.0, 1.0);
            let wr = (0.5 * (u + 1.0 - wc * (c + 1.0))).max(0.0);
            let wl = (1.0 - wc - wr).max(0.0);
            (c, wl, wc, wr)
        };

        Ok(Self {
            mid,
            rad,
            m0,
            gauss_nodes: [g0, g1],
            gauss_weights: [m0 * p0, m0 * (1.0 - p0)],
            lobatto_nodes: [-1.0, c, 1.0],
            lobatto_weights: [m0 * wl, m0 * wc, m0 * wr],
        })
    }

    /// Evaluate guaranteed `[lower, upper]` thermal integral enclosure for
    /// `∫_a^b exp(−β E) dμ(E)` using the precomputed moments (zero oracle calls).
    pub fn thermal_enclosure(&self, beta: f64) -> (f64, f64) {
        let lower = self.gauss_weights[0]
            * rgsafemath_core::exp_certified(-beta * (self.mid + self.rad * self.gauss_nodes[0]))
            + self.gauss_weights[1]
                * rgsafemath_core::exp_certified(
                    -beta * (self.mid + self.rad * self.gauss_nodes[1]),
                );
        let upper = self.lobatto_weights[0]
            * rgsafemath_core::exp_certified(-beta * (self.mid + self.rad * self.lobatto_nodes[0]))
            + self.lobatto_weights[1]
                * rgsafemath_core::exp_certified(
                    -beta * (self.mid + self.rad * self.lobatto_nodes[1]),
                )
            + self.lobatto_weights[2]
                * rgsafemath_core::exp_certified(
                    -beta * (self.mid + self.rad * self.lobatto_nodes[2]),
                );
        (lower, upper)
    }
}

/// Compress a nonnegative spectrum `spec(E)` over `[lo, hi]` into `n_panels`
/// 4th-order Gauss–Lobatto moment panels and return `(panels, exact_ref_fn_vals)`
/// for a list of inverse temperatures `betas`.
pub fn compress_positive_spectrum<F: Fn(f64) -> f64>(
    spec: F,
    lo: f64,
    hi: f64,
    n_panels: usize,
) -> Result<Vec<PositivePanelMoments>, SiError> {
    if !(lo.is_finite() && hi.is_finite() && hi > lo && n_panels >= 1) {
        return Err(SiError::value("invalid spectrum compression range"));
    }
    let rule = gauss_legendre_rule(32)?;
    let mut panels = Vec::with_capacity(n_panels);
    let step = (hi - lo) / n_panels as f64;
    for k in 0..n_panels {
        let a = lo + k as f64 * step;
        let b = a + step;
        let mid = 0.5 * (a + b);
        let rad = 0.5 * (b - a);
        let mut m = [0.0; 4];
        for (&x, &w) in rule.nodes.iter().zip(&rule.weights) {
            let dm = rad * w * spec(mid + rad * x);
            m[0] += dm;
            m[1] += dm * x;
            m[2] += dm * x * x;
            m[3] += dm * x * x * x;
        }
        panels.push(PositivePanelMoments::from_moments(a, b, m)?);
    }
    Ok(panels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pauli_noncommutative_composition_matches_kubo_mori_interaction_and_attribution() {
        let res = pauli_composition_benchmark().unwrap();
        assert!((res.naive_product_factor - 1.4775624354).abs() < 1e-6);
        assert!((res.joint_factor - 1.2451782036).abs() < 1e-6);
        assert!((res.naive_relative_error - 0.186627).abs() < 1e-4);
        assert!((res.exact_log_interaction - (-0.17111507178)).abs() < 1e-7);
        assert!(
            res.interaction_abs_diff < 1e-8,
            "interaction diff {}",
            res.interaction_abs_diff
        );
        // Path attribution sums to joint log factor exactly.
        let sum_attr = res.path_attribution[0] + res.path_attribution[1];
        assert!((sum_attr - res.log_factor_joint).abs() < 1e-9);
    }

    #[test]
    fn real_symmetric_kubo_mori_covariance_is_psd_and_matches_finite_differences() {
        let energies = [0.0, 1.0, 2.0];
        let weights = [0.5, 1.0, 0.5];
        let beta = 1.2;
        let k0 = vec![
            vec![0.4, 0.2, 0.2, -0.3],
            vec![0.1, 0.3, 0.3, 0.2],
            vec![-0.2, 0.1, 0.1, 0.5],
        ];
        // Noncommuting real-symmetric perturbations A_0, A_1.
        let a0 = vec![
            vec![0.5, 0.0, 0.0, -0.5],
            vec![0.4, 0.1, 0.1, -0.3],
            vec![0.2, 0.0, 0.0, -0.2],
        ];
        let a1 = vec![
            vec![0.0, 0.6, 0.6, 0.0],
            vec![0.1, 0.5, 0.5, -0.1],
            vec![0.0, 0.3, 0.3, 0.0],
        ];
        let ops = vec![a0, a1];
        let lam = [0.3, 0.4];
        let ev = eval_kubo_mori_real(&energies, &weights, beta, 2, &k0, &ops, &lam).unwrap();
        // PSD check: eigenvalues >= 0 and Cauchy-Schwarz |L_01| <= sqrt(L_00 L_11).
        let cov_eigs = linalg::eigvalsh(&ev.cov, 2).unwrap();
        assert!(cov_eigs.iter().all(|&x| x >= -1e-14));
        assert!(ev.cov[1].abs() <= (ev.cov[0] * ev.cov[3]).sqrt() + 1e-14);

        // Verify gradient & mixed derivative against centered finite differences.
        let h1 = 1e-5;
        let p0 = eval_kubo_mori_real(
            &energies,
            &weights,
            beta,
            2,
            &k0,
            &ops,
            &[lam[0] + h1, lam[1]],
        )
        .unwrap();
        let m0 = eval_kubo_mori_real(
            &energies,
            &weights,
            beta,
            2,
            &k0,
            &ops,
            &[lam[0] - h1, lam[1]],
        )
        .unwrap();
        let h2 = 1e-4;
        let pp = eval_kubo_mori_real(
            &energies,
            &weights,
            beta,
            2,
            &k0,
            &ops,
            &[lam[0] + h2, lam[1] + h2],
        )
        .unwrap();
        let pm = eval_kubo_mori_real(
            &energies,
            &weights,
            beta,
            2,
            &k0,
            &ops,
            &[lam[0] + h2, lam[1] - h2],
        )
        .unwrap();
        let mp = eval_kubo_mori_real(
            &energies,
            &weights,
            beta,
            2,
            &k0,
            &ops,
            &[lam[0] - h2, lam[1] + h2],
        )
        .unwrap();
        let mm = eval_kubo_mori_real(
            &energies,
            &weights,
            beta,
            2,
            &k0,
            &ops,
            &[lam[0] - h2, lam[1] - h2],
        )
        .unwrap();

        let fd_g0 = (p0.log_z - m0.log_z) / (2.0 * h1);
        let fd_l01 = (pp.log_z - pm.log_z - mp.log_z + mm.log_z) / (4.0 * h2 * h2);
        assert!((ev.grad[0] - fd_g0).abs() < 1e-9);
        assert!(
            (ev.cov[1] - fd_l01).abs() < 1e-7,
            "analytic={} vs fd={fd_l01}",
            ev.cov[1]
        );
    }

    #[test]
    fn fourth_order_positive_gauss_lobatto_encloses_spectrum_and_refines_at_fourth_order() {
        let spec = |e: f64| {
            let a0 = 0.4 * (-0.5 * e).exp();
            let b0 = -0.5 / (1.0 + e);
            let r = ((0.25 * (e - 1.0).tanh() + 0.15 / (1.0 + e)).powi(2)
                + 0.35_f64.powi(2)
                + 0.75_f64.powi(2))
            .sqrt();
            2.0 * (-2.2 + 0.9 * (e - 1.0).tanh() + a0 + b0).exp() * r.cosh()
        };
        let betas = [0.5, 1.0, 2.0, 4.0, 8.0];
        let mut prev_w = f64::INFINITY;
        for n in [16usize, 32, 64, 128, 256] {
            let panels = compress_positive_spectrum(spec, 0.0, 12.0, n).unwrap();
            let rule = gauss_legendre(32).unwrap();
            let step = 12.0 / n as f64;
            let mut max_rel = 0.0_f64;
            for &beta in &betas {
                let (mut lo_s, mut hi_s, mut ref_s) = (0.0, 0.0, 0.0);
                for (k, p) in panels.iter().enumerate() {
                    let (l, u) = p.thermal_enclosure(beta);
                    lo_s += l;
                    hi_s += u;
                    let a = k as f64 * step;
                    for (&u01, &w01) in rule.phi.iter().zip(&rule.weight) {
                        let e = a + step * u01;
                        ref_s += step * w01 * spec(e) * (-beta * e).exp();
                    }
                }
                assert!(lo_s <= ref_s * (1.0 + 1e-13) && ref_s <= hi_s * (1.0 + 1e-13));
                max_rel = max_rel.max((hi_s - lo_s) / ref_s);
            }
            if prev_w.is_finite() {
                // O(n^{-4}) convergence: doubling n shrinks width by ~16x (at least 8x).
                assert!(
                    prev_w / max_rel > 8.0,
                    "n={n}: prev={prev_w}, cur={max_rel}"
                );
            }
            prev_w = max_rel;
        }
        assert!(prev_w < 2e-5, "n=256 worst rel width={prev_w}");
    }
}
