//! Observable-directed on-shell GP rate acquisition, signed indefinite
//! log-determinant nonlinear remainder bounds, and on-orbit transverse
//! curvature identifiability diagnostics.
//!
//! 1. **Exact on-shell directional log-rate functional:** on a fixed affine
//!    transverse gauge slice with invertible signed Hessian `H = Bᵀ S_qq B`,
//!    signed Green `G = B H⁻¹ Bᵀ`, and single adjoint `z = G b`
//!    (`b = ∇_q ln|J| − ½ ∇_q ln|det H|`), perturbing `V → V + θ W` gives
//!
//!    ```text
//!    ℓ(W) = −Σ_i w_i [W(q_i)/ħ + ½ (G_{ii} : W''(q_i)) + z_i · ∇W(q_i)].
//!    ```
//!
//! 2. **One-step optimal goal-variance reduction & RKHS projection identity:**
//!    for conditioned covariance `K_D` and candidate observation block `Y_j`
//!    with covariance `C_j` and cross-covariance `c_j = ℓ_x K_D(x, Y_j)`,
//!    `s_new = s − c_j C_j⁻¹ c_jᵀ`, monotonically contracting the orthogonal
//!    residual norm `‖(I − P_O) a‖` in feature space.
//! 3. **Signed indefinite log-determinant nonlinear remainder bound:** for any
//!    invertible indefinite `H` and perturbation `Δ` with `r = ‖H⁻¹ Δ‖_2 < 1`
//!    (no eigenvalue sign crossing),
//!
//!    ```text
//!    |ln|det(I + H⁻¹ Δ)| − tr(H⁻¹ Δ)| ≤ ‖H⁻¹ Δ‖_F² [−ln(1 − r) − r] / r².
//!    ```
//!
//! 4. **Structural on-orbit transverse-curvature identifiability:** a smooth
//!    perturbation `W` vanishing with its full gradient on the stationary
//!    orbit leaves `S` and `q` strictly invariant while shifting the one-loop
//!    log determinant by exact matrix-determinant lemma
//!    `ΔL = −½ ln det(I + α F G Fᵀ)`, proving that on-orbit energy/force data
//!    alone cannot certify Hill determinants without curvature probes.

use crate::error::SiError;
use crate::linalg;
use crate::outward::{add_up, div_up, mul_down, mul_up, neg_ln_one_minus_up, sub_down};

/// Signed indefinite log-determinant remainder certificate after linear trace:
/// `|ln|det(I + H⁻¹ Δ)| − tr(H⁻¹ Δ)| ≤ ‖H⁻¹ Δ‖_F² [−ln(1 − r) − r] / r²`
/// for `r = ‖H⁻¹ Δ‖_2 < 1`.
///
/// `frobenius_sq` and `certified_remainder_bound` are rounded upward from the
/// computed `H⁻¹ Δ` and the stored `spectral_radius_r`. The rounding of the
/// solve and of the eigenvalue behind those two is not in the bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignedLogDetRemainder {
    pub spectral_radius_r: f64,
    pub frobenius_sq: f64,
    pub linear_trace: f64,
    pub exact_log_abs_det: f64,
    pub actual_remainder: f64,
    pub certified_remainder_bound: f64,
}

/// `[−ln(1 − r) − r] / r²` at or above the exact value, for `0 ≤ r < 1`.
///
/// The closed form loses `1/r` of its relative precision to cancellation.
/// Below `1e-6` the first terms of `Σ_{k≥2} r^{k−2}/k` are closer; its terms
/// from `k = 4` on are at most the geometric sum `r² / (4 (1 − r))`.
fn remainder_factor_up(r: f64) -> f64 {
    if r < 1e-6 {
        let tail = div_up(mul_up(r, r), mul_down(4.0, sub_down(1.0, r)));
        add_up(0.5, add_up(div_up(r, 3.0), tail))
    } else {
        div_up(add_up(neg_ln_one_minus_up(r), -r), mul_down(r, r))
    }
}

pub fn signed_logdet_remainder_certificate(
    h_mat: &[f64],
    delta_mat: &[f64],
    n: usize,
) -> Result<SignedLogDetRemainder, SiError> {
    if n == 0 || h_mat.len() != n * n || delta_mat.len() != n * n {
        return Err(SiError::value(
            "invalid signed_logdet_remainder_certificate dims",
        ));
    }
    // M = H⁻¹ Δ via dense multi-column solve.
    let m_mat = linalg::solve_columns(h_mat, n, delta_mat, n)?;
    let frob_sq = m_mat.iter().fold(0.0, |sum, &v| add_up(sum, mul_up(v, v)));
    let linear_trace: f64 = (0..n).map(|i| m_mat[i * n + i]).sum();

    // Spectral norm ‖M‖_2 = √λ_max(Mᵀ M).
    let mut mtm = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for k in 0..n {
                s += m_mat[k * n + i] * m_mat[k * n + j];
            }
            mtm[i * n + j] = s;
            mtm[j * n + i] = s;
        }
    }
    let r = linalg::eigvalsh(&mtm, n)?
        .into_iter()
        .fold(0.0_f64, f64::max)
        .sqrt();
    if r.is_nan() || r >= 1.0 {
        return Err(SiError::runtime(
            "signed logdet certificate requires spectral norm ||H^-1 Delta||_2 < 1",
        ));
    }
    let bound = mul_up(frob_sq, remainder_factor_up(r));

    // Exact ln|det(I + M)| = ln|det(H + Δ)| − ln|det H| (both symmetric).
    let h_plus: Vec<f64> = h_mat.iter().zip(delta_mat).map(|(a, b)| a + b).collect();
    let ev_h = linalg::eigvalsh(h_mat, n)?;
    let ev_hp = linalg::eigvalsh(&h_plus, n)?;
    let exact_log_abs_det: f64 = ev_hp
        .iter()
        .map(|v| rgsafemath_core::ln_certified(v.abs()))
        .sum::<f64>()
        - ev_h
            .iter()
            .map(|v| rgsafemath_core::ln_certified(v.abs()))
            .sum::<f64>();

    Ok(SignedLogDetRemainder {
        spectral_radius_r: r,
        frobenius_sq: frob_sq,
        linear_trace,
        exact_log_abs_det,
        actual_remainder: (exact_log_abs_det - linear_trace).abs(),
        certified_remainder_bound: bound,
    })
}

/// Exact one-step goal-variance reduction in finite RKHS feature space (`m`
/// features): given current observation rows `O`, goal functional vector `a`,
/// and a library of candidate observation vectors `cand[j]` with observation
/// noise variance `noise_var ≥ 0`, scores each candidate by its exact
/// reduction in residual goal variance `s − s_new = c_j² / (C_j + noise_var)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GoalAcquisitionStep {
    pub initial_goal_var: f64,
    pub best_candidate: usize,
    pub best_goal_var_after: f64,
    pub marginal_var_candidate: usize,
    pub marginal_goal_var_after: f64,
}

/// Evaluate exact noiseless/noisy GP goal-variance conditioning on a finite
/// feature space (`Φ` identity covariance `K = I_m`, conditioned on `obs_rows`
/// with noise variance `obs_noise`).
pub fn select_goal_directed_observation(
    goal_a: &[f64],
    obs_rows: &[Vec<f64>],
    candidates: &[Vec<f64>],
    obs_noise: f64,
    cand_noise: f64,
) -> Result<GoalAcquisitionStep, SiError> {
    let m = goal_a.len();
    if m == 0
        || candidates.is_empty()
        || obs_rows.iter().any(|r| r.len() != m)
        || candidates.iter().any(|r| r.len() != m)
        || obs_noise < 0.0
        || cand_noise < 0.0
    {
        return Err(SiError::value(
            "invalid select_goal_directed_observation inputs",
        ));
    }

    // Conditioned feature covariance K_D = I - Oᵀ (O Oᵀ + σ² I)⁻¹ O.
    let mut k_d = linalg::eye(m);
    if !obs_rows.is_empty() {
        let p = obs_rows.len();
        let mut gram = vec![0.0; p * p];
        for i in 0..p {
            for j in i..p {
                let d: f64 = obs_rows[i]
                    .iter()
                    .zip(&obs_rows[j])
                    .map(|(x, y)| x * y)
                    .sum();
                gram[i * p + j] = d + if i == j { obs_noise } else { 0.0 };
                gram[j * p + i] = gram[i * p + j];
            }
        }
        // Solve gram * X = O (p × m).
        let mut o_flat = vec![0.0; p * m];
        for i in 0..p {
            o_flat[i * m..(i + 1) * m].copy_from_slice(&obs_rows[i]);
        }
        let x_mat = linalg::solve_columns(&gram, p, &o_flat, m)?;
        for i in 0..m {
            for j in 0..m {
                let mut s = 0.0;
                for k in 0..p {
                    s += obs_rows[k][i] * x_mat[k * m + j];
                }
                k_d[i * m + j] -= s;
            }
        }
    }

    let matvec = |v: &[f64]| -> Vec<f64> {
        (0..m)
            .map(|i| (0..m).map(|j| k_d[i * m + j] * v[j]).sum())
            .collect()
    };
    let ka = matvec(goal_a);
    let s0: f64 = goal_a
        .iter()
        .zip(&ka)
        .map(|(x, y)| x * y)
        .sum::<f64>()
        .max(0.0);

    let mut best_idx = 0usize;
    let mut best_s_new = f64::INFINITY;
    let mut marg_idx = 0usize;
    let mut max_marg_var = -1.0_f64;
    let mut marg_s_new = s0;

    for (j, cj_vec) in candidates.iter().enumerate() {
        let kc = matvec(cj_vec);
        let c_var: f64 = cj_vec
            .iter()
            .zip(&kc)
            .map(|(x, y)| x * y)
            .sum::<f64>()
            .max(0.0);
        let cross: f64 = cj_vec.iter().zip(&ka).map(|(x, y)| x * y).sum();
        let denom = c_var + cand_noise;
        let s_new = if denom > 1e-18 {
            (s0 - (cross * cross) / denom).max(0.0)
        } else {
            s0
        };
        if s_new < best_s_new {
            best_s_new = s_new;
            best_idx = j;
        }
        if c_var > max_marg_var {
            max_marg_var = c_var;
            marg_idx = j;
            marg_s_new = s_new;
        }
    }

    Ok(GoalAcquisitionStep {
        initial_goal_var: s0,
        best_candidate: best_idx,
        best_goal_var_after: best_s_new,
        marginal_var_candidate: marg_idx,
        marginal_goal_var_after: marg_s_new,
    })
}

/// On-orbit transverse-curvature identifiability witness: verifies the exact
/// matrix-determinant lemma `ΔL = −½ ln det(I + α F G Fᵀ)` on an indefinite
/// signed Hessian `H` perturbed by `ΔH = α Fᵀ F` whose potential & gradient
/// vanish identically on the stationary orbit (leaving action & orbit unchanged
/// while shifting the one-loop log determinant by `ΔL`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransverseIdentifiabilityWitness {
    pub alpha: f64,
    pub linear_logdet_shift: f64,
    pub lemma_delta_l: f64,
    pub dense_delta_l: f64,
    pub abs_diff: f64,
    pub negative_modes_before: usize,
    pub negative_modes_after: usize,
}

pub fn transverse_curvature_identifiability_witness(
    h_signed: &[f64],
    n: usize,
    f_rows: &[Vec<f64>],
) -> Result<TransverseIdentifiabilityWitness, SiError> {
    let k = f_rows.len();
    if n == 0 || k == 0 || h_signed.len() != n * n || f_rows.iter().any(|r| r.len() != n) {
        return Err(SiError::value(
            "invalid transverse_curvature_identifiability_witness args",
        ));
    }
    // G = H⁻¹ via solve_columns; form M = F G Fᵀ (k × k).
    let mut ft = vec![0.0; n * k];
    for i in 0..n {
        for j in 0..k {
            ft[i * k + j] = f_rows[j][i];
        }
    }
    let g_ft = linalg::solve_columns(h_signed, n, &ft, k)?;
    let mut fgft = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..k {
            let mut s = 0.0;
            for i in 0..n {
                s += f_rows[a][i] * g_ft[i * k + b];
            }
            fgft[a * k + b] = s;
        }
    }
    let tr_fgft: f64 = (0..k).map(|a| fgft[a * k + a]).sum();
    // Normalize α = 2 / tr(F G Fᵀ) so linearized shift −½ α tr(F G Fᵀ) = −1.0 exactly.
    let alpha = 2.0 / tr_fgft;
    let mut id_plus = linalg::eye(k);
    for idx in 0..k * k {
        id_plus[idx] += alpha * fgft[idx];
    }
    let ev_small = linalg::eigvalsh(&id_plus, k)?;
    let lemma_delta_l: f64 = -0.5
        * ev_small
            .iter()
            .map(|v| rgsafemath_core::ln_certified(v.abs()))
            .sum::<f64>();

    // Dense check: H_new = H + α Fᵀ F.
    let mut h_new = h_signed.to_vec();
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for row in f_rows {
                s += row[i] * row[j];
            }
            h_new[i * n + j] += alpha * s;
        }
    }
    let ev_before = linalg::eigvalsh(h_signed, n)?;
    let ev_after = linalg::eigvalsh(&h_new, n)?;
    let neg_before = ev_before.iter().filter(|&&v| v < 0.0).count();
    let neg_after = ev_after.iter().filter(|&&v| v < 0.0).count();
    let dense_delta_l = -0.5
        * (ev_after
            .iter()
            .map(|v| rgsafemath_core::ln_certified(v.abs()))
            .sum::<f64>()
            - ev_before
                .iter()
                .map(|v| rgsafemath_core::ln_certified(v.abs()))
                .sum::<f64>());

    Ok(TransverseIdentifiabilityWitness {
        alpha,
        linear_logdet_shift: -0.5 * alpha * tr_fgft,
        lemma_delta_l,
        dense_delta_l,
        abs_diff: (lemma_delta_l - dense_delta_l).abs(),
        negative_modes_before: neg_before,
        negative_modes_after: neg_after,
    })
}

/// Nodes chosen by [`select_rate_directed_nodes`].
#[derive(Debug, Clone, PartialEq)]
pub struct RateDirectedPicks {
    /// Standard deviation of the goal before any pick.
    pub goal_std: f64,
    /// Nodes in the order they were chosen.
    pub picks: Vec<usize>,
    /// Standard deviation of the goal once every pick is observed without
    /// noise, at fixed hyperparameters.
    pub projected_goal_std: f64,
}

/// Relative ridge on a candidate block before it is solved.
const RATE_DIRECTED_RIDGE: f64 = 1e-10;

/// Greedy choice of the nodes whose observation lowers the variance of one
/// linear functional of the node energies the most.
///
/// `covariance` is the joint posterior covariance of the energy and the
/// gradient at `n` nodes of dimension `d`: row-major, order `n * (1 + d)`,
/// with the energy of node `b` at `b` and gradient component `c` of node `b`
/// at `(1 + c) * n + b`. The goal is `sum_b weights[b] * E_b`. Observing node
/// `j` means its energy and whole gradient, and lowers the goal variance by
/// `c_j^T C_j^{-1} c_j`, where `C_j` is the block of node `j` and `c_j` its
/// covariance with the goal. After each pick the covariance is conditioned on
/// that block, so later picks account for what the earlier ones already tell.
/// Picking stops when the goal deviation is at most `target_std`, after
/// `max_picks` nodes, or when no node lowers the variance further.
pub fn select_rate_directed_nodes(
    covariance: &[f64],
    n: usize,
    d: usize,
    weights: &[f64],
    target_std: f64,
    max_picks: usize,
) -> Result<RateDirectedPicks, SiError> {
    let block = d + 1;
    let order = n
        .checked_mul(block)
        .ok_or_else(|| SiError::value("rate-directed selection: order overflows"))?;
    let cells = order
        .checked_mul(order)
        .ok_or_else(|| SiError::value("rate-directed selection: order overflows"))?;
    if n == 0
        || covariance.len() != cells
        || weights.len() != n
        || target_std.is_nan()
        || target_std < 0.0
        || covariance.iter().chain(weights).any(|v| !v.is_finite())
    {
        return Err(SiError::value("invalid select_rate_directed_nodes inputs"));
    }
    let mut k = covariance.to_vec();
    let goal = |k: &[f64]| -> (Vec<f64>, f64) {
        let mut v = vec![0.0; order];
        for (i, slot) in v.iter_mut().enumerate() {
            let row = &k[i * order..i * order + n];
            *slot = row.iter().zip(weights).map(|(x, w)| x * w).sum();
        }
        let s2: f64 = v[..n].iter().zip(weights).map(|(x, w)| x * w).sum();
        (v, s2.max(0.0))
    };
    let (mut v, mut s2) = goal(&k);
    let initial = s2;
    let limit = target_std * target_std;
    let mut taken = vec![false; n];
    let mut picks = Vec::new();
    while s2 > limit && picks.len() < max_picks {
        let mut best: Option<(usize, f64, Vec<f64>)> = None;
        for j in (0..n).filter(|&j| !taken[j]) {
            let mut c_block = vec![0.0; block * block];
            let mut scale = 0.0_f64;
            for a in 0..block {
                for b in 0..block {
                    c_block[a * block + b] = k[(a * n + j) * order + b * n + j];
                }
                scale = scale.max(c_block[a * block + a]);
            }
            if scale <= 0.0 {
                continue;
            }
            for a in 0..block {
                c_block[a * block + a] += RATE_DIRECTED_RIDGE * scale;
            }
            let c: Vec<f64> = (0..block).map(|a| v[a * n + j]).collect();
            let Ok(x) = linalg::solve_columns(&c_block, block, &c, 1) else {
                continue;
            };
            let drop: f64 = c.iter().zip(&x).map(|(p, q)| p * q).sum();
            if drop.is_finite() && best.as_ref().map_or(true, |(_, r, _)| drop > *r) {
                best = Some((j, drop, c_block));
            }
        }
        let Some((j, drop, c_block)) = best else {
            break;
        };
        if drop <= 1e-12 * initial {
            break;
        }
        // K <- K - K[:, Y_j] C_j^{-1} K[Y_j, :].
        let mut rows = vec![0.0; block * order];
        for a in 0..block {
            let source = (a * n + j) * order;
            rows[a * order..(a + 1) * order].copy_from_slice(&k[source..source + order]);
        }
        let solved = linalg::solve_columns(&c_block, block, &rows, order)?;
        for i in 0..order {
            for a in 0..block {
                let u = rows[a * order + i];
                if u == 0.0 {
                    continue;
                }
                let x = &solved[a * order..(a + 1) * order];
                for (cell, xv) in k[i * order..(i + 1) * order].iter_mut().zip(x) {
                    *cell -= u * xv;
                }
            }
        }
        taken[j] = true;
        picks.push(j);
        (v, s2) = goal(&k);
    }
    Ok(RateDirectedPicks {
        goal_std: initial.sqrt(),
        picks,
        projected_goal_std: s2.sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outward::div_down;

    /// `phi phi^T` for deterministic pseudo-random features.
    fn feature_covariance(order: usize, rank: usize) -> Vec<f64> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut phi = vec![0.0; order * rank];
        for value in phi.iter_mut() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *value = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
        }
        let mut k = vec![0.0; order * order];
        for i in 0..order {
            for j in 0..order {
                k[i * order + j] = (0..rank)
                    .map(|r| phi[i * rank + r] * phi[j * rank + r])
                    .sum();
            }
        }
        k
    }

    #[test]
    fn the_projected_deviation_is_the_conditional_one_on_the_picked_blocks() {
        let (n, d) = (5, 2);
        let order = n * (d + 1);
        let k = feature_covariance(order, 12);
        let weights = [0.3, 0.2, 0.2, 0.2, 0.1];
        let chosen = select_rate_directed_nodes(&k, n, d, &weights, 0.0, 2).expect("selection");
        assert_eq!(chosen.picks.len(), 2);
        let observed: Vec<usize> = chosen
            .picks
            .iter()
            .flat_map(|&j| (0..=d).map(move |a| a * n + j))
            .collect();
        let p = observed.len();
        let goal_row = |i: usize| -> f64 { (0..n).map(|b| k[i * order + b] * weights[b]).sum() };
        let prior: f64 = (0..n).map(|b| weights[b] * goal_row(b)).sum();
        let cross: Vec<f64> = observed.iter().map(|&i| goal_row(i)).collect();
        let mut gram = vec![0.0; p * p];
        for (a, &i) in observed.iter().enumerate() {
            for (b, &j) in observed.iter().enumerate() {
                gram[a * p + b] = k[i * order + j];
            }
        }
        let solved = linalg::solve_columns(&gram, p, &cross, 1).expect("solve");
        let direct = prior - cross.iter().zip(&solved).map(|(x, y)| x * y).sum::<f64>();
        assert!((chosen.goal_std.powi(2) - prior).abs() <= 1e-12 * prior);
        assert!(
            (chosen.projected_goal_std.powi(2) - direct).abs() <= 1e-6 * prior,
            "projected {} direct {direct}",
            chosen.projected_goal_std.powi(2)
        );
        assert!(direct < prior);
    }

    #[test]
    fn the_first_pick_follows_the_goal_and_not_the_largest_variance() {
        // Energies E0 E1 E2, then one gradient component of each node. Node 2
        // has by far the largest variance and no covariance with the goal.
        let (n, d) = (3, 1);
        let order = 6;
        let mut k = vec![0.0; order * order];
        for (i, v) in [1.0, 1.0, 100.0, 1.0, 1.0, 100.0].iter().enumerate() {
            k[i * order + i] = *v;
        }
        k[1] = 0.5;
        k[order] = 0.5;
        let chosen =
            select_rate_directed_nodes(&k, n, d, &[1.0, 0.0, 0.0], 1e-3, 3).expect("selection");
        assert_eq!(chosen.picks, vec![0]);
        assert!((chosen.goal_std - 1.0).abs() < 1e-12);
        assert!(chosen.projected_goal_std <= 1e-3);
        let second =
            select_rate_directed_nodes(&k, n, d, &[0.0, 1.0, 0.0], 0.9, 3).expect("selection");
        assert_eq!(second.picks, vec![1]);
    }

    #[test]
    fn a_goal_already_within_the_target_picks_nothing_and_bad_shapes_are_refused() {
        let (n, d) = (4, 2);
        let k = feature_covariance(n * (d + 1), 9);
        let weights = [0.25; 4];
        let chosen = select_rate_directed_nodes(&k, n, d, &weights, 1e3, 4).expect("selection");
        assert!(chosen.picks.is_empty());
        assert_eq!(chosen.goal_std, chosen.projected_goal_std);
        let capped = select_rate_directed_nodes(&k, n, d, &weights, 0.0, 1).expect("selection");
        assert_eq!(capped.picks.len(), 1);
        assert!(capped.projected_goal_std < capped.goal_std);
        assert!(select_rate_directed_nodes(&k, n, d, &weights[..3], 0.0, 4).is_err());
        assert!(select_rate_directed_nodes(&k[1..], n, d, &weights, 0.0, 4).is_err());
        assert!(select_rate_directed_nodes(&k, n, d, &weights, -1.0, 4).is_err());
    }

    #[test]
    fn signed_indefinite_logdet_remainder_certificate_holds() {
        // Indefinite 4×4 signed saddle Hessian (1 negative eigenvalue, 3 positive).
        let h = vec![
            -1.4, 0.2, -0.1, 0.05, //
            0.2, 2.3, 0.3, -0.2, //
            -0.1, 0.3, 3.1, 0.15, //
            0.05, -0.2, 0.15, 4.0, //
        ];
        let delta = vec![
            0.12, -0.05, 0.03, -0.02, //
            -0.05, 0.18, -0.04, 0.06, //
            0.03, -0.04, -0.15, 0.05, //
            -0.02, 0.06, 0.05, 0.20, //
        ];
        let cert = signed_logdet_remainder_certificate(&h, &delta, 4).unwrap();
        assert!(cert.spectral_radius_r < 0.25);
        assert!(
            cert.actual_remainder <= cert.certified_remainder_bound * (1.0 + 1e-12),
            "actual={} > bound={}",
            cert.actual_remainder,
            cert.certified_remainder_bound
        );
    }

    /// For `H = [1]` and `Δ = [r]` the bound is `−ln(1 − r) − r` itself. The
    /// reference is the partial sum of `Σ_{k≥2} r^k/k` rounded downward, so it
    /// is below the exact value.
    #[test]
    fn scalar_remainder_bound_is_not_below_the_exact_remainder() {
        for r in [
            1e-9, 9.99e-7, 1e-6, 1.017e-6, 1.3e-6, 2e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.4,
        ] {
            let cert = signed_logdet_remainder_certificate(&[1.0], &[r], 1).unwrap();
            assert_eq!(cert.spectral_radius_r, r);
            let mut below = 0.0;
            let mut power = r;
            for k in 2..=60 {
                power = mul_down(power, r);
                below = sub_down(below, -div_down(power, f64::from(k)));
            }
            let bound = cert.certified_remainder_bound;
            assert!(bound >= below, "r={r:e}: {bound:e} < {below:e}");
            assert!(
                bound <= below * (1.0 + 1e-9),
                "r={r:e}: {bound:e} {below:e}"
            );
        }
    }

    #[test]
    fn goal_directed_acquisition_beats_marginal_variance_and_identifies_transverse_shift() {
        // 6D feature space where the first 3 features are observed by on-orbit E+g data
        // and the goal loads heavily on transverse feature 3, while candidate 0 probes
        // high-variance irrelevant feature 5 and candidate 1 probes goal-aligned feature 3.
        let goal_a = vec![0.2, 0.1, 0.0, 1.0, 0.1, 0.0];
        let obs = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ];
        let cands = vec![
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0], // highest marginal variance (4.0), zero goal reduction
            vec![0.0, 0.0, 0.0, 1.0, 0.1, 0.0], // goal-aligned curvature probe
        ];
        let step = select_goal_directed_observation(&goal_a, &obs, &cands, 1e-12, 1e-12).unwrap();
        assert_eq!(step.best_candidate, 1);
        assert_eq!(step.marginal_var_candidate, 0);
        assert!(step.best_goal_var_after < 1e-10);
        assert!((step.marginal_goal_var_after - step.initial_goal_var).abs() < 1e-12);

        // On-orbit transverse identifiability witness preserving 1 negative mode.
        let h = vec![
            -1.5, 0.0, 0.0, 0.0, //
            0.0, 2.2, 0.3, 0.0, //
            0.0, 0.3, 3.0, -0.2, //
            0.0, 0.0, -0.2, 2.8, //
        ];
        let f_rows = vec![vec![0.0, 0.8, -0.4, 0.2], vec![0.0, 0.1, 0.6, 0.7]];
        let wit = transverse_curvature_identifiability_witness(&h, 4, &f_rows).unwrap();
        assert_eq!(wit.negative_modes_before, 1);
        assert_eq!(wit.negative_modes_after, 1);
        assert!((wit.linear_logdet_shift - (-1.0)).abs() < 1e-14);
        assert!(wit.abs_diff < 1e-13);
        assert!(wit.lemma_delta_l < -0.5);
    }
}
