//! Nonexpansive Green transfer for the next-order Wick contraction of a
//! block-tridiagonal Hill operator.
//!
//! A discretised periodic path action has a block cyclic tridiagonal Hessian
//! `H` with `d × d` diagonal blocks `A_i` and couplings `K_i` from node `i`
//! to node `i + 1` (`K_{N−1}` closes the cycle). With site-local cubic and
//! quartic vertices `T_i`, `Q_i`, the first correction of a normalised
//! Laplace integral `∫ e^{−S}` is
//!
//! ```text
//! Γ₁ = −Q/8 + U/8 + T/12,
//! Q  = Σ_i Q_i[abcd] G_ii[ab] G_ii[cd],
//! U  = Σ_ij v_iᵀ G_ij v_j,             v_i = T_i[abc] G_ii[bc],
//! T  = Σ_ij T_i[abc] T_j[def] G_ij[ad] G_ij[be] G_ij[cf],
//! ```
//!
//! with `G = H⁻¹`. The double sums are formed without `G`.
//!
//! **Covariance gauge.** Remove node 0 and factor the open chain by forward
//! block elimination: `D_1 = A_1`, `D_{i+1} = A_{i+1} − K_iᵀ D_i⁻¹ K_i`,
//! `R_i = −D_i⁻¹ K_i`. The open inverse has diagonal blocks
//! `g_i = D_i⁻¹ + R_i g_{i+1} R_iᵀ` and, for `i < j`,
//! `G°_ij = R_i ⋯ R_{j−1} g_j`. With `g_i = L_i L_iᵀ` the transfer
//! `P_i = L_i⁻¹ R_i L_{i+1}` satisfies
//!
//! ```text
//! P_i P_iᵀ = I − L_i⁻¹ D_i⁻¹ L_i⁻ᵀ ⪯ I,
//! ```
//!
//! so every transfer is a contraction, from the Schur pivots themselves. The
//! anchor returns as a rank-`d` border: with `B` its couplings,
//! `S = A_0 − Bᵀ H°⁻¹ B` and `W = [I; −H°⁻¹ B]`,
//! `G = diag(0, H°⁻¹) + W S⁻¹ Wᵀ`. A caller's signed low-rank term
//! `V J Vᵀ` (collective coordinates eliminated jointly) joins as further
//! border columns. Each node carries a factor `F_i` (`d × r`) and
//!
//! ```text
//! G_ij = F_i 𝒫_i ⋯ 𝒫_{j−1} Σ F_jᵀ   (i < j),     G_ii = F_i Σ F_iᵀ,
//! 𝒫_i = diag(P_i, I),  Σ = diag(1, …, 1, J).
//! ```
//!
//! With `Z_i = T_i ×₁ F_i ×₂ F_i ×₃ F_i` the sunset is one chronological
//! prefix, `B_{i+1} = (𝒫_iᵀ)^{⊗3} (B_i + Z_i)`,
//! `T = Σ_j [⟨Z_j, Σ^{⊗3} Z_j⟩ + 2 ⟨B_j, Σ^{⊗3} Z_j⟩]`, and the tadpole
//! likewise with `z_i = F_iᵀ v_i`. The cost is `O(N r⁴)` time and `O(r³)`
//! state for `N` nodes, against `O(N² d³)` for the pairwise sum. Because
//! `‖𝒫_i‖ ≤ 1` the prefix never grows: a perturbation of one feature
//! reaches every later node attenuated, so the rounding of the prefix is
//! bounded by the sum of the per-step roundings, at any `N`. The
//! semiseparable split `G(t, s) = L(t) R(s)ᵀ` of [`crate::semiseparable`]
//! has factors that grow and decay as `e^{±ω t}` along a stiff arc; here no
//! factor is larger than `‖G_ii‖^{1/2}`.
//!
//! [`forced_orbit_laplacian`] checks the identity that ties the contraction
//! to the Hill determinant: along the forced orbits `S'(x(j)) = j`,
//! `Δ_H ln det H(x(j)) = Q − U − T`, so `Γ₁ = −Δ_H ln det H / 8 − T/24`
//! when the amplitude is constant.

use crate::SiError;

/// One node of the chain: diagonal block, coupling to the next node, and
/// the symmetric site vertices `S⁽³⁾` (`d³`) and `S⁽⁴⁾` (`d⁴`), row-major.
#[derive(Debug, Clone)]
pub struct ChainNode {
    pub diagonal: Vec<f64>,
    pub coupling: Vec<f64>,
    pub cubic: Vec<f64>,
    pub quartic: Vec<f64>,
}

/// A signed low-rank addition `Σ_c J_c V_c V_cᵀ` to the chain's inverse,
/// `V` given per node as `d × rank` row-major blocks.
#[derive(Debug, Clone)]
pub struct SignedBorder {
    pub rows: Vec<Vec<f64>>,
    pub signs: Vec<f64>,
}

/// A symmetric cubic action vertex as signed rank-one cubes in physical
/// mass-weighted local coordinates. The quartic has already been contracted
/// against the local signed covariance supplied to the site oracle.
#[derive(Debug, Clone)]
pub struct FactoredSite {
    pub quartic_trace: f64,
    pub cubes: Vec<(f64, Vec<f64>)>,
}

impl FactoredSite {
    /// Form an exact cubic carrier and double quartic trace from the first
    /// and second directional derivatives of the local Hessian. The oracle
    /// is called once per eigenvector of the current signed covariance.
    /// It must return symmetric d-by-d matrices D_u H and D_u^2 H.
    /// Derivative provenance and higher-jet error are not inferred here.
    ///
    /// Decompose C[u] into eigenpairs (mu,v). The symmetric cubic
    /// polynomial contains mu (u·x)(v·x)^2, which is exactly
    /// mu[(u+v)^3+(u−v)^3−2u^3]/6. Combine the u^3 weights.
    /// One matrix slice at a time; worst-case dense CP storage is still
    /// cubic when all slice eigenvalues are nonzero.
    pub fn from_hessian_jets<F>(d: usize, covariance: &[f64], mut jet: F) -> Result<Self, SiError>
    where
        F: FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), SiError>,
    {
        if d == 0 || covariance.len() != d * d || covariance.iter().any(|x| !x.is_finite()) {
            return Err(SiError::value("invalid site covariance"));
        }
        let (lambda, u) = crate::linalg::eigh(covariance, d)?;
        let mut cubes = Vec::new();
        let mut quartic_trace = 0.;
        for a in 0..d {
            let dir: Vec<f64> = (0..d).map(|j| u[j * d + a]).collect();
            let (first, second) = jet(&dir)?;
            if first.len() != d * d
                || second.len() != d * d
                || first.iter().chain(&second).any(|x| !x.is_finite())
            {
                return Err(SiError::value("invalid local directional Hessian jet"));
            }
            quartic_trace += lambda[a] * dot(covariance, &second);
            let (mu, v) = crate::linalg::eigh(&first, d)?;
            let mut center = 0.;
            for b in 0..d {
                if mu[b] == 0. {
                    continue;
                }
                let plus: Vec<f64> = (0..d).map(|j| dir[j] + v[j * d + b]).collect();
                let minus: Vec<f64> = (0..d).map(|j| dir[j] - v[j * d + b]).collect();
                cubes.push((mu[b] / 6., plus));
                cubes.push((mu[b] / 6., minus));
                center -= mu[b] / 3.;
            }
            if center != 0. {
                cubes.push((center, dir));
            }
        }
        if !quartic_trace.is_finite() {
            return Err(SiError::value("nonfinite quartic trace"));
        }
        Ok(Self {
            quartic_trace,
            cubes,
        })
    }
}

/// The contracted terms and the transfer's certificate.
#[derive(Debug, Clone, Copy)]
pub struct ChainNlo {
    pub quartic: f64,
    pub tadpole: f64,
    pub sunset: f64,
    /// `−Q/8 + U/8 + T/12`.
    pub gamma: f64,
    /// Largest `‖P_i‖₂²` met, at most one up to rounding.
    pub transfer_norm_sq: f64,
    /// Smallest absolute eigenvalue over largest of the anchor Schur
    /// complement (equilibrated for constrained factorization).
    pub anchor_conditioning: f64,
}

/// Diagnostics from the same projected Hill factorization that supplies
/// the signed covariance. Determinant is in an orthonormal physical
/// tangent basis, independent of the scaling of gauge columns.
#[derive(Debug, Clone, Copy)]
pub struct ProjectedHill {
    pub logabsdet: f64,
    pub negative: usize,
    pub gauge_rank: usize,
    pub anchor_count: usize,
}

/// The node factors and transfers of the covariance gauge.
#[derive(Debug, Clone)]
pub struct GreenTransfer {
    pub d: usize,
    /// Columns: d open, the anchor/gauge Schur columns, then any explicit
    /// signed border. In the legacy positive cycle there are d anchor columns.
    pub r: usize,
    pub factors: Vec<Vec<f64>>,
    /// `P_i` for `i = 0..N−1`; the anchor's and the last node's are unused
    /// on the open block and stored as zero.
    pub transfers: Vec<Vec<f64>>,
    pub signs: Vec<f64>,
    pub transfer_norm_sq: f64,
    pub anchor_conditioning: f64,
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let x = a[i * k + p];
            if x == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += x * b[p * n + j];
            }
        }
    }
    c
}

fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

/// Lower Cholesky factor of a symmetric positive definite `n × n` block.
fn cholesky(a: &[f64], n: usize, what: &str) -> Result<Vec<f64>, SiError> {
    crate::spd_chol::lower(a, n).map_err(|refusal| {
        SiError::runtime(format!(
            "{what} is not positive definite (pivot {:.3e} in column {})",
            refusal.pivot, refusal.column
        ))
    })
}

/// `L⁻¹ B` for lower-triangular `L` (`n × n`) and `B` (`n × m`).
fn lower_solve(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 0..n {
        for c in 0..m {
            let mut s = x[i * m + c];
            for k in 0..i {
                s -= l[i * n + k] * x[k * m + c];
            }
            x[i * m + c] = s / l[i * n + i];
        }
    }
    x
}

/// `L⁻ᵀ B`.
fn upper_solve(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in (0..n).rev() {
        for c in 0..m {
            let mut s = x[i * m + c];
            for k in i + 1..n {
                s -= l[k * n + i] * x[k * m + c];
            }
            x[i * m + c] = s / l[i * n + i];
        }
    }
    x
}

/// `A⁻¹ B` through a Cholesky factor.
fn spd_solve(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    upper_solve(l, &lower_solve(l, b, n, m), n, m)
}

fn symmetric_eig_extremes(a: &[f64], n: usize) -> Result<(f64, f64), SiError> {
    let values = crate::linalg::eigvalsh(a, n)?;
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok((lo, hi))
}

impl GreenTransfer {
    /// Factor a positive definite block cyclic tridiagonal Hessian. With
    /// `cyclic = false` the coupling of the last node is ignored and node 0
    /// is the first node of an open chain.
    pub fn new(
        d: usize,
        nodes: &[ChainNode],
        cyclic: bool,
        border: Option<&SignedBorder>,
    ) -> Result<Self, SiError> {
        Self::new_impl(d, nodes, cyclic, border, None).map(|x| x.0)
    }

    /// Project collective gauge columns U directly, with the signed
    /// bordered inverse of [H,U;U^T,0]. The open complement
    /// is partitioned at nonpositive pivots; the remaining Schur complement
    /// may be indefinite. Exactly gauge_rank + expected_negative negative
    /// eigenvalues are required; an unresolved gap is refused.
    /// Gauge rows are d-by-rank, row-major, across ALL nodes.
    pub fn new_constrained(
        d: usize,
        nodes: &[ChainNode],
        gauge: &[Vec<f64>],
        expected_negative: usize,
    ) -> Result<Self, SiError> {
        Self::new_constrained_hill(d, nodes, gauge, expected_negative).map(|x| x.0)
    }

    /// Return the projected log determinant and inverse from one elimination.
    pub fn new_constrained_hill(
        d: usize,
        nodes: &[ChainNode],
        gauge: &[Vec<f64>],
        expected_negative: usize,
    ) -> Result<(Self, ProjectedHill), SiError> {
        Self::new_impl(d, nodes, true, None, Some((gauge, expected_negative)))
    }

    fn new_impl(
        d: usize,
        nodes: &[ChainNode],
        cyclic: bool,
        border: Option<&SignedBorder>,
        constrained: Option<(&[Vec<f64>], usize)>,
    ) -> Result<(Self, ProjectedHill), SiError> {
        let n = nodes.len();
        if d == 0 || n < 3 {
            return Err(SiError::value(
                "the Green transfer needs d ≥ 1 and three nodes",
            ));
        }
        for (i, node) in nodes.iter().enumerate() {
            if node.diagonal.len() != d * d || node.coupling.len() != d * d {
                return Err(SiError::value(format!(
                    "node {i} has blocks of the wrong size"
                )));
            }
        }
        let (gauge, expected_negative) = if let Some((u, negative)) = constrained {
            if u.len() != n || u.is_empty() || u[0].len() % d != 0 {
                return Err(SiError::value("invalid collective gauge shape"));
            }
            let rank = u[0].len() / d;
            if u.iter()
                .any(|row| row.len() != d * rank || row.iter().any(|x| !x.is_finite()))
            {
                return Err(SiError::value("invalid collective gauge rows"));
            }
            let norms: Vec<f64> = (0..rank)
                .map(|c| {
                    u.iter()
                        .flat_map(|row| (0..d).map(move |a| row[a * rank + c]))
                        .fold(0_f64, |acc, x| acc.hypot(x))
                })
                .collect();
            if norms.iter().any(|x| !x.is_finite() || *x == 0.) {
                return Err(SiError::value("zero or nonfinite collective gauge column"));
            }
            let scaled: Vec<Vec<f64>> = u
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .map(|(j, x)| x / norms[j % rank])
                        .collect()
                })
                .collect();
            (scaled, negative)
        } else {
            (vec![vec![]; n], 0)
        };
        let gauge_rank = gauge[0].len() / d;
        let mut logabsdet = 0.;
        // Bordered determinant identity subtracts log det(U^T U).
        // Gauge rows have already been normalized columnwise.
        if gauge_rank > 0 {
            let mut gram = vec![0.; gauge_rank * gauge_rank];
            for u in &gauge {
                let add = matmul(&transpose(u, d, gauge_rank), u, gauge_rank, d, gauge_rank);
                for (x, y) in gram.iter_mut().zip(add) {
                    *x += y;
                }
            }
            let l = cholesky(&gram, gauge_rank, "collective gauge Gram")?;
            logabsdet -= 2.
                * (0..gauge_rank)
                    .map(|i| l[i * gauge_rank + i].ln())
                    .sum::<f64>();
        }

        let extra = match border {
            Some(b) => {
                if b.rows.len() != n || b.rows.iter().any(|r| r.len() != d * b.signs.len()) {
                    return Err(SiError::value("the signed border does not match the chain"));
                }
                if b.signs.iter().any(|s| s.abs() != 1.0) {
                    return Err(SiError::value("border signs must be ±1"));
                }
                b.signs.len()
            }
            None => 0,
        };
        // Greedy exact-domain partition: each failed positive Schur
        // pivot becomes an additional anchor, not a shifted Hessian.
        // In the constrained case this guarantees a positive complement,
        // though if too many pivots fail the signed border becomes large.
        let start = usize::from(cyclic);
        let mut anchors: Vec<usize> = if cyclic { vec![0] } else { vec![] };
        let mut open: Vec<usize> = Vec::new();
        let mut pivot_chol: Vec<Vec<f64>> = Vec::new();
        let mut reach: Vec<Vec<f64>> = Vec::new();
        for i in start..n {
            let p = open.len();
            let mut dp = nodes[i].diagonal.clone();
            if p > 0 && open[p - 1] + 1 == i {
                let k = &nodes[open[p - 1]].coupling;
                let corr = matmul(&transpose(k, d, d), &reach[p - 1], d, d, d);
                for (a, b) in dp.iter_mut().zip(corr) {
                    *a += b;
                }
            }
            // A square-root roundoff balance for a Schur solve: if the
            // normalized gap is at most sqrt(d eps), elimination may lose
            // more than sqrt(d eps) relatively. Retain that block instead.
            // This is a finite-precision conditioning guard, not a PES fit
            // or a certified forward-error bound.
            let weak = if constrained.is_some() {
                let (lo, hi) = symmetric_eig_extremes(&dp, d)?;
                !(lo > hi * (d as f64 * f64::EPSILON).sqrt() && hi.is_finite())
            } else {
                false
            };
            let l = match if weak {
                Err(SiError::runtime("weak open Schur pivot"))
            } else {
                cholesky(&dp, d, "a Schur pivot of the open chain")
            } {
                Ok(l) => l,
                Err(e) => {
                    if constrained.is_some() {
                        anchors.push(i);
                        if p > 0 && open[p - 1] + 1 == i {
                            reach[p - 1].fill(0.);
                        }
                        continue;
                    } else {
                        return Err(e);
                    }
                }
            };
            if i + 1 < n {
                let k = &nodes[i].coupling;
                reach.push(spd_solve(&l, k, d, d).iter().map(|x| -x).collect());
            } else {
                reach.push(vec![0.; d * d]);
            }
            logabsdet += 2. * (0..d).map(|j| l[j * d + j].ln()).sum::<f64>();
            pivot_chol.push(l);
            open.push(i);
        }
        let m = open.len();
        let mut open_position = vec![None; n];
        let mut anchor_position = vec![None; n];
        for (p, &i) in open.iter().enumerate() {
            open_position[i] = Some(p);
        }
        for (p, &i) in anchors.iter().enumerate() {
            anchor_position[i] = Some(p);
        }
        // Backward covariance g_p and its Cholesky factor.
        let mut g = vec![Vec::new(); m];
        let mut g_chol = vec![Vec::new(); m];
        for p in (0..m).rev() {
            let inv = spd_solve(&pivot_chol[p], &crate::linalg::eye(d), d, d);
            let mut gp = inv;
            if p + 1 < m {
                let rg = matmul(&reach[p], &g[p + 1], d, d, d);
                let rgr = matmul(&rg, &transpose(&reach[p], d, d), d, d, d);
                for (x, y) in gp.iter_mut().zip(&rgr) {
                    *x += y;
                }
            }
            g_chol[p] = cholesky(&gp, d, "an open-chain covariance block")?;
            g[p] = gp;
        }
        // P_p = L_p⁻¹ R_p L_{p+1}.
        let mut open_transfer = vec![vec![0.0; d * d]; m];
        let mut transfer_norm_sq = 0.0_f64;
        for p in 0..m.saturating_sub(1) {
            let rl = matmul(&reach[p], &g_chol[p + 1], d, d, d);
            let pp = lower_solve(&g_chol[p], &rl, d, d);
            let ppt = matmul(&pp, &transpose(&pp, d, d), d, d, d);
            let (_, hi) = symmetric_eig_extremes(&ppt, d)?;
            transfer_norm_sq = transfer_norm_sq.max(hi);
            open_transfer[p] = pp;
        }
        // Anchor/gauge border. Eliminate the positive open chain once.
        let mut anchor_conditioning = 1.;
        let mut border_rows: Vec<Vec<f64>> = vec![Vec::new(); n];
        let physical_anchor_cols = anchors.len() * d;
        let anchor_cols = physical_anchor_cols + gauge_rank;
        let mut anchor_signs = vec![1.; anchor_cols];
        if cyclic {
            let w = anchor_cols;
            let mut rhs = vec![vec![0.; d * w]; m];
            for (p, &i) in open.iter().enumerate() {
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;
                for a in 0..d {
                    if let Some(k) = anchor_position[prev] {
                        for b in 0..d {
                            rhs[p][a * w + k * d + b] += nodes[prev].coupling[b * d + a];
                        }
                    }
                    if let Some(k) = anchor_position[next] {
                        for b in 0..d {
                            rhs[p][a * w + k * d + b] += nodes[i].coupling[a * d + b];
                        }
                    }
                    for b in 0..gauge_rank {
                        rhs[p][a * w + physical_anchor_cols + b] = gauge[i][a * gauge_rank + b];
                    }
                }
            }
            let mut y = rhs.clone();
            for p in 1..m {
                let add = matmul(&transpose(&reach[p - 1], d, d), &y[p - 1], d, d, w);
                for (a, b) in y[p].iter_mut().zip(&add) {
                    *a += b;
                }
            }
            let mut x = vec![vec![0.; d * w]; m];
            for p in (0..m).rev() {
                let mut xp = spd_solve(&pivot_chol[p], &y[p], d, w);
                if p + 1 < m {
                    let add = matmul(&reach[p], &x[p + 1], d, d, w);
                    for (a, b) in xp.iter_mut().zip(&add) {
                        *a += b;
                    }
                }
                x[p] = xp;
            }
            let mut s = vec![0.; w * w];
            for (k, &i) in anchors.iter().enumerate() {
                for a in 0..d {
                    for b in 0..d {
                        s[(k * d + a) * w + k * d + b] = nodes[i].diagonal[a * d + b];
                    }
                    for b in 0..gauge_rank {
                        let z = gauge[i][a * gauge_rank + b];
                        s[(k * d + a) * w + physical_anchor_cols + b] = z;
                        s[(physical_anchor_cols + b) * w + k * d + a] = z;
                    }
                    if let Some(j) = anchor_position[(i + 1) % n] {
                        for b in 0..d {
                            let z = nodes[i].coupling[a * d + b];
                            s[(k * d + a) * w + j * d + b] += z;
                            s[(j * d + b) * w + k * d + a] += z;
                        }
                    }
                }
            }
            // Each open row only touches its adjacent anchor(s) and
            // gauge columns. Skip zero RHS columns without changing algebra.
            for p in 0..m {
                for a in 0..w {
                    for k in 0..d {
                        let z = rhs[p][k * w + a];
                        if z == 0. {
                            continue;
                        }
                        for b in 0..w {
                            s[a * w + b] -= z * x[p][k * w + b];
                        }
                    }
                }
            }
            let st = transpose(&s, w, w);
            for (a, b) in s.iter_mut().zip(st) {
                *a = 0.5 * (*a + b);
            }
            let f = if constrained.is_some() {
                // Symmetric equilibration is a congruence, preserving
                // inertia and allowing the physical inverse to be unscaled.
                let scales: Vec<f64> = (0..w)
                    .map(|i| {
                        s[i * w..(i + 1) * w]
                            .iter()
                            .map(|x| x.abs())
                            .fold(0., f64::max)
                            .sqrt()
                            .recip()
                    })
                    .collect();
                if scales.iter().any(|x| !x.is_finite()) {
                    return Err(SiError::runtime("zero or nonfinite Schur row"));
                }
                let scaled: Vec<f64> = (0..w * w)
                    .map(|i| s[i] * scales[i / w] * scales[i % w])
                    .collect();
                let (ev, v) = crate::linalg::eigh(&scaled, w)?;
                let hi = ev.iter().map(|x| x.abs()).fold(0., f64::max);
                let lo = ev.iter().map(|x| x.abs()).fold(f64::INFINITY, f64::min);
                if lo <= w as f64 * f64::EPSILON * hi || !lo.is_finite() || !hi.is_finite() {
                    return Err(SiError::runtime("unresolved constrained Schur gap"));
                }
                let negative = ev.iter().filter(|x| **x < 0.).count();
                if negative != gauge_rank + expected_negative {
                    return Err(SiError::runtime(format!(
                        "constrained Schur index {negative}, expected {}",
                        gauge_rank + expected_negative
                    )));
                }
                anchor_conditioning = lo / hi;
                logabsdet += ev.iter().map(|x| x.abs().ln()).sum::<f64>()
                    - 2. * scales.iter().map(|x| x.ln()).sum::<f64>();
                anchor_signs = ev.iter().map(|x| x.signum()).collect();
                (0..w * w)
                    .map(|i| scales[i / w] * v[i] / ev[i % w].abs().sqrt())
                    .collect::<Vec<_>>()
            } else {
                let (lo, hi) = symmetric_eig_extremes(&s, w)?;
                anchor_conditioning = lo / hi;
                let cs = cholesky(&s, w, "the anchor Schur complement")?;
                logabsdet += 2. * (0..w).map(|i| cs[i * w + i].ln()).sum::<f64>();
                transpose(&lower_solve(&cs, &crate::linalg::eye(w), w, w), w, w)
            };
            // Only physical anchor rows: gauge multipliers are not integrated.
            for (k, &i) in anchors.iter().enumerate() {
                border_rows[i] = f[k * d * w..(k + 1) * d * w].to_vec();
            }
            for p in 0..m {
                border_rows[open[p]] = matmul(&x[p], &f, d, w, w).iter().map(|v| -v).collect();
            }
        }
        let r = d + anchor_cols + extra;
        let mut factors = vec![vec![0.0; d * r]; n];
        let mut transfers = vec![vec![0.0; r * r]; n];
        for i in 0..n {
            let f = &mut factors[i];
            if let Some(p) = open_position[i] {
                for a in 0..d {
                    for b in 0..d {
                        f[a * r + b] = g_chol[p][a * d + b];
                    }
                }
                for a in 0..d {
                    for b in 0..d {
                        transfers[i][a * r + b] = open_transfer[p][a * d + b];
                    }
                }
            }
            for c in d..r {
                transfers[i][c * r + c] = 1.0;
            }
            if cyclic {
                for a in 0..d {
                    for b in 0..anchor_cols {
                        f[a * r + d + b] = border_rows[i][a * anchor_cols + b];
                    }
                }
            }
            if let Some(bd) = border {
                for a in 0..d {
                    for c in 0..extra {
                        f[a * r + d + anchor_cols + c] = bd.rows[i][a * extra + c];
                    }
                }
            }
        }
        // Open factor and transfer vanish at each anchor, resetting its
        // segment. The signed Schur columns pass through every anchor.
        let mut signs = vec![1.0; r];
        signs[d..d + anchor_cols].copy_from_slice(&anchor_signs);
        if let Some(bd) = border {
            signs[d + anchor_cols..].copy_from_slice(&bd.signs);
        }
        Ok((
            Self {
                d,
                r,
                factors,
                transfers,
                signs,
                transfer_norm_sq,
                anchor_conditioning,
            },
            ProjectedHill {
                logabsdet,
                negative: expected_negative,
                gauge_rank,
                anchor_count: anchors.len(),
            },
        ))
    }

    /// `G_ij` from the factors, for checks.
    pub fn block(&self, i: usize, j: usize) -> Vec<f64> {
        let (d, r) = (self.d, self.r);
        let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
        let mut left = self.factors[lo].clone();
        for k in lo..hi {
            left = matmul(&left, &self.transfers[k], d, r, r);
        }
        let mut right = self.factors[hi].clone();
        for a in 0..d {
            for c in 0..r {
                right[a * r + c] *= self.signs[c];
            }
        }
        let blk = matmul(&left, &transpose(&right, d, r), d, r, d);
        if i <= j {
            blk
        } else {
            transpose(&blk, d, d)
        }
    }

    /// The quartic, tadpole and sunset sums of the chain, in one pass.
    pub fn contract(&self, nodes: &[ChainNode]) -> Result<ChainNlo, SiError> {
        self.contract_chunked(nodes, 1)
    }

    /// The same sums with the chain cut into `chunks` contiguous pieces
    /// contracted in parallel.
    ///
    /// A piece `[s, e)` returns its own sums with an empty incoming prefix,
    /// its outgoing prefix, the composed transfer `𝒯 = 𝒫_s ⋯ 𝒫_{e−1}` and
    /// the suffix tensor `Y = Σ_j (𝒫_s ⋯ 𝒫_{j−1})^{⊗3} Σ^{⊗3} Z_j`. With `B_s` the true prefix at `s`, the piece's missing
    /// cross terms are `2⟨B_s, Y⟩` and `B_e = (𝒯ᵀ)^{⊗3} B_s + B_e^{local}`,
    /// so a sequential pass over the pieces, `O(P r⁴)`, restores the
    /// one-pass sums exactly. A piece forms each node's features once and
    /// carries the suffix forward through its composed transfer, so it does
    /// one more mode product per node than the one-pass sweep. That product
    /// acts on the node's factored vertex (a `d³` core, or rank-one pair
    /// terms) rather than on its `r³` feature, so when `d < r` it costs a
    /// fraction of the prefix update.
    pub fn contract_chunked(
        &self,
        nodes: &[ChainNode],
        chunks: usize,
    ) -> Result<ChainNlo, SiError> {
        let n = nodes.len();
        if n != self.factors.len() {
            return Err(SiError::value("the chain does not match its factorisation"));
        }
        let d = self.d;
        for (i, node) in nodes.iter().enumerate() {
            if node.cubic.len() != d * d * d || node.quartic.len() != d * d * d * d {
                return Err(SiError::value(format!(
                    "node {i} has vertices of the wrong size"
                )));
            }
        }
        Ok(self.contract_features(n, chunks, &|i| self.features(i, &nodes[i])))
    }

    /// The chunked contraction over any source of node features.
    fn contract_features<'a, F>(&'a self, n: usize, chunks: usize, features: &F) -> ChainNlo
    where
        F: Fn(usize) -> NodeFeatures<'a> + Sync,
    {
        use rayon::prelude::*;
        let r = self.r;
        let p = chunks.clamp(1, n);
        let bounds: Vec<(usize, usize)> = (0..p).map(|c| (c * n / p, (c + 1) * n / p)).collect();
        let pieces: Vec<Piece> = if p == 1 {
            vec![self.piece(0, n, false, features)]
        } else {
            bounds
                .par_iter()
                .map(|&(s, e)| self.piece(s, e, true, features))
                .collect()
        };
        let r3 = r * r * r;
        let (mut quartic, mut tadpole, mut sunset) = (0.0, 0.0, 0.0);
        let mut b3 = vec![0.0; r3];
        let mut b1 = vec![0.0; r];
        for piece in &pieces {
            quartic += piece.quartic;
            tadpole += piece.tadpole + 2.0 * dot(&b1, &piece.suffix1);
            sunset += piece.sunset + 2.0 * dot(&b3, &piece.suffix3);
            let tt = transpose(&piece.transfer, r, r);
            b1 = matmul(&b1, &piece.transfer, 1, r, r);
            b3 = apply_cube(&b3, &tt, r, self.d);
            for (x, y) in b1.iter_mut().zip(&piece.prefix1) {
                *x += y;
            }
            for (x, y) in b3.iter_mut().zip(&piece.prefix3) {
                *x += y;
            }
        }
        ChainNlo {
            quartic,
            tadpole,
            sunset,
            gamma: -quartic / 8.0 + tadpole / 8.0 + sunset / 12.0,
            transfer_norm_sq: self.transfer_norm_sq,
            anchor_conditioning: self.anchor_conditioning,
        }
    }

    /// Node `i`'s quartic sum, rank-one feature `z = Fᵀv` and cubic feature.
    fn features<'a>(&'a self, i: usize, node: &'a ChainNode) -> NodeFeatures<'a> {
        let (d, r) = (self.d, self.r);
        let f = &self.factors[i];
        let gii = self.block(i, i);
        let mut quartic = 0.0;
        for a in 0..d {
            for b in 0..d {
                let gab = gii[a * d + b];
                for c in 0..d {
                    for e in 0..d {
                        quartic +=
                            node.quartic[((a * d + b) * d + c) * d + e] * gab * gii[c * d + e];
                    }
                }
            }
        }
        let mut v = vec![0.0; d];
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    v[a] += node.cubic[(a * d + b) * d + c] * gii[b * d + c];
                }
            }
        }
        let z1: Vec<f64> = (0..r)
            .map(|c| (0..d).map(|a| f[a * r + c] * v[a]).sum())
            .collect();
        NodeFeatures {
            quartic,
            z3: cube_features(&node.cubic, f, d, r),
            z1,
            form: CubeForm::Core {
                tensor: &node.cubic,
                factor: f,
            },
        }
    }

    fn signed(&self, z1: &mut [f64], z3: &mut [f64]) {
        let r = self.r;
        for (c, x) in z1.iter_mut().enumerate() {
            *x *= self.signs[c];
        }
        for (idx, x) in z3.iter_mut().enumerate() {
            *x *= self.signs[idx / (r * r)] * self.signs[(idx / r) % r] * self.signs[idx % r];
        }
    }

    fn piece<'a, F>(&'a self, s: usize, e: usize, suffix: bool, features: &F) -> Piece
    where
        F: Fn(usize) -> NodeFeatures<'a>,
    {
        let (d, r) = (self.d, self.r);
        let r3 = r * r * r;
        let mut scratch = CubeScratch::new(r);
        let unsigned = self.signs.iter().all(|&x| x == 1.0);
        let mut prefix3 = vec![0.0; r3];
        let mut prefix1 = vec![0.0; r];
        let mut next3 = vec![0.0; r3];
        let mut moved3 = vec![0.0; r3];
        let mut moved_factor = vec![0.0; d * r];
        let mut moved_vector = vec![0.0; r];
        let (mut quartic, mut tadpole, mut sunset) = (0.0, 0.0, 0.0);
        let mut transfer = crate::linalg::eye(r);
        let (mut suffix1, mut suffix3) = (vec![0.0; r], vec![0.0; r3]);
        for i in s..e {
            let NodeFeatures {
                quartic: q,
                z1,
                z3,
                form,
            } = features(i);
            // Σ-signed copies, needed only when the border has a minus sign.
            let signed_copy;
            let (w1, w3): (&[f64], &[f64]) = if unsigned {
                (&z1, &z3)
            } else {
                let (mut a1, mut a3) = (z1.clone(), z3.clone());
                self.signed(&mut a1, &mut a3);
                signed_copy = (a1, a3);
                (&signed_copy.0, &signed_copy.1)
            };
            quartic += q;
            tadpole += dot(&z1, w1) + 2.0 * dot(&prefix1, w1);
            sunset += dot(&z3, w3) + 2.0 * dot(&prefix3, w3);
            if suffix {
                // Y = Σ_j (𝒫_s ⋯ 𝒫_{j−1})^{⊗3} Σ^{⊗3} Z_j, accumulated
                // forward through the composed transfer 𝒯. The transfer
                // acts on the factored vertex: 𝒯^{⊗3} Σ^{⊗3} (T ×Fᵀ) is
                // T ×(F Σ 𝒯ᵀ)ᵀ, and 𝒯^{⊗3} Σ^{⊗3} Σ w v^{⊗3} is
                // Σ w (𝒯 Σ v)^{⊗3}.
                match form {
                    CubeForm::Core { tensor, factor } if d < r => {
                        for a in 0..d {
                            for b in 0..r {
                                moved_factor[a * r + b] = (0..r)
                                    .map(|c| {
                                        factor[a * r + c] * self.signs[c] * transfer[b * r + c]
                                    })
                                    .sum();
                            }
                        }
                        cube_features_into(tensor, &moved_factor, d, r, &mut scratch, &mut moved3);
                        for (y, x) in suffix3.iter_mut().zip(&moved3) {
                            *y += x;
                        }
                    }
                    CubeForm::RankOne(terms) if terms.len() < 3 * r => {
                        for (w, v) in &terms {
                            for (b, m) in moved_vector.iter_mut().enumerate() {
                                *m = (0..r)
                                    .map(|c| transfer[b * r + c] * self.signs[c] * v[c])
                                    .sum();
                            }
                            add_rank_one(&mut suffix3, *w, &moved_vector, r);
                        }
                    }
                    _ => {
                        apply_cube_into(w3, &transfer, r, d, false, &mut scratch, &mut moved3);
                        for (y, x) in suffix3.iter_mut().zip(&moved3) {
                            *y += x;
                        }
                    }
                }
                for (a, y) in suffix1.iter_mut().enumerate() {
                    *y += (0..r).map(|c| transfer[a * r + c] * w1[c]).sum::<f64>();
                }
                transfer = matmul(&transfer, &self.transfers[i], r, r, r);
            }
            for (p, x) in prefix1.iter_mut().zip(&z1) {
                *p += x;
            }
            for (p, x) in prefix3.iter_mut().zip(&z3) {
                *p += x;
            }
            prefix1 = matmul(&prefix1, &self.transfers[i], 1, r, r);
            apply_cube_into(
                &prefix3,
                &self.transfers[i],
                r,
                d,
                true,
                &mut scratch,
                &mut next3,
            );
            std::mem::swap(&mut prefix3, &mut next3);
        }
        Piece {
            quartic,
            tadpole,
            sunset,
            prefix1,
            prefix3,
            suffix1,
            suffix3,
            transfer,
        }
    }
}

/// A radial pair term `f(s)`, `s = |x_i − x_j|²`, of one node's action, in
/// Cartesian atoms `i ≠ j` of the node's `d = 3·atoms` coordinates.
///
/// `f2`, `f3`, `f4` are `f″`, `f‴`, `f⁗` at the node with its quadrature
/// weight folded in, `displacement` is `x_i − x_j`, and the coordinates of
/// the chain are mass weighted, `q = m^{1/2} x`, so a mode `v` moves the
/// pair by `m_i^{−1/2} v_i − m_j^{−1/2} v_j`.
#[derive(Debug, Clone)]
pub struct RadialPairJet {
    pub i: usize,
    pub j: usize,
    pub displacement: [f64; 3],
    pub inverse_sqrt_mass_i: f64,
    pub inverse_sqrt_mass_j: f64,
    pub f2: f64,
    pub f3: f64,
    pub f4: f64,
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl GreenTransfer {
    /// The quartic, tadpole and sunset sums of a chain whose vertices are
    /// sums of radial pair terms, without forming the `d³` and `d⁴` local
    /// tensors.
    ///
    /// With `D` the pair difference map, `C = D G Dᵀ` the pair covariance,
    /// `a = rᵀCr`, `b = rᵀC²r`, `t = tr C`, `u = tr C²`, the pair's quartic
    /// sum is `16 f⁗ a² + 16 f‴ (a t + 2b) + 4 f″ (t² + 2u)` and its tadpole
    /// vector is `8 f‴ a r + 4 f″ (t r + 2 C r)`. Its cubic vertex
    /// `8 f‴ (r·v)³ + 12 f″ (r·v)|v|²` is exactly five signed cubes along
    /// `n`, `n ± e`, `n ± h` for an orthonormal frame `(n, e, h)`, `n = r/|r|`:
    /// weights `8 f‴ |r|³ + 4 f″ |r|` on `n` and `2 f″ |r|` on the others.
    pub fn contract_radial_pairs(
        &self,
        nodes: &[Vec<RadialPairJet>],
        chunks: usize,
    ) -> Result<ChainNlo, SiError> {
        self.validate_radial_pairs(nodes)?;
        Ok(self.contract_features(nodes.len(), chunks, &|i| {
            self.radial_features(i, &nodes[i], true)
        }))
    }

    fn validate_radial_pairs(&self, nodes: &[Vec<RadialPairJet>]) -> Result<(), SiError> {
        if self.d % 3 != 0 {
            return Err(SiError::value(
                "radial pairs need three Cartesian coordinates per atom",
            ));
        }
        if nodes.len() != self.factors.len() {
            return Err(SiError::value("the chain does not match its factorisation"));
        }
        let atoms = self.d / 3;
        for (k, row) in nodes.iter().enumerate() {
            for p in row {
                let finite = p
                    .displacement
                    .iter()
                    .chain(&[p.f2, p.f3, p.f4])
                    .all(|x| x.is_finite());
                if p.i == p.j
                    || p.i >= atoms
                    || p.j >= atoms
                    || !finite
                    || dot3(p.displacement, p.displacement) <= 0.0
                    || !(p.inverse_sqrt_mass_i > 0.0 && p.inverse_sqrt_mass_i.is_finite())
                    || !(p.inverse_sqrt_mass_j > 0.0 && p.inverse_sqrt_mass_j.is_finite())
                {
                    return Err(SiError::value(format!(
                        "node {k} has a radial pair with invalid atoms, geometry or derivatives"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Tensor-train radial sunset with an absolute truncation-only budget.
    /// Quartic/tadpole are still exact contractions. Returns the component
    /// bound so callers can account for it as bound/12 in Gamma.
    pub fn contract_radial_pairs_tt(
        &self,
        nodes: &[Vec<RadialPairJet>],
        budget: f64,
    ) -> Result<(ChainNlo, crate::tensor_prefix::SunsetBound), SiError> {
        self.validate_radial_pairs(nodes)?;
        let f: Vec<_> = (0..nodes.len())
            .map(|i| self.radial_features(i, &nodes[i], false))
            .collect();
        self.contract_factored_features(f, budget)
    }

    /// General factored cubic carrier, independent of the PES representation.
    /// The local oracle sees the CURRENT signed covariance block and returns
    /// its double quartic trace and a sum of symmetric cubes in physical
    /// coordinates. No array of d^3 or d^4 entries is required. For example,
    /// a Hessian directional derivative D_u H can be diagonalized into
    /// terms (u dot x)(v dot x)^2, each exactly three cubes by polarization.
    /// Derivative and quadrature provenance remain the caller's contract;
    /// the returned bound accounts only for tensor-train truncation.
    pub fn contract_factored_sites_tt<F>(
        &self,
        mut site: F,
        budget: f64,
    ) -> Result<(ChainNlo, crate::tensor_prefix::SunsetBound), SiError>
    where
        F: FnMut(usize, &[f64]) -> Result<FactoredSite, SiError>,
    {
        let (d, r) = (self.d, self.r);
        let mut features = Vec::with_capacity(self.factors.len());
        for i in 0..self.factors.len() {
            let g = self.block(i, i);
            let f = &self.factors[i];
            let FactoredSite {
                quartic_trace,
                cubes,
            } = site(i, &g)?;
            if !quartic_trace.is_finite() {
                return Err(SiError::value("nonfinite factored quartic trace"));
            }
            let mut z1 = vec![0.; r];
            let mut terms = Vec::with_capacity(cubes.len());
            for (w, v) in cubes {
                if v.len() != d || !w.is_finite() || v.iter().any(|x| !x.is_finite()) {
                    return Err(SiError::value("invalid factored cubic"));
                }
                let vv: f64 = (0..d)
                    .map(|a| v[a] * (0..d).map(|b| g[a * d + b] * v[b]).sum::<f64>())
                    .sum();
                let z: Vec<f64> = (0..r)
                    .map(|j| (0..d).map(|a| f[a * r + j] * v[a]).sum())
                    .collect();
                for (a, b) in z1.iter_mut().zip(&z) {
                    *a += w * vv * b;
                }
                terms.push((w, z));
            }
            features.push(NodeFeatures {
                quartic: quartic_trace,
                z1,
                z3: vec![],
                form: CubeForm::RankOne(terms),
            });
        }
        self.contract_factored_features(features, budget)
    }

    fn contract_factored_features(
        &self,
        f: Vec<NodeFeatures<'_>>,
        budget: f64,
    ) -> Result<(ChainNlo, crate::tensor_prefix::SunsetBound), SiError> {
        let n = f.len();
        let r = self.r;
        let (mut quartic, mut tadpole) = (0., 0.);
        let mut prefix = vec![0.; r];
        for (i, node) in f.iter().enumerate() {
            let w: Vec<_> = node
                .z1
                .iter()
                .zip(&self.signs)
                .map(|(x, s)| x * s)
                .collect();
            quartic += node.quartic;
            tadpole += dot(&node.z1, &w) + 2. * dot(&prefix, &w);
            for (a, b) in prefix.iter_mut().zip(&node.z1) {
                *a += b;
            }
            prefix = matmul(&prefix, &self.transfers[i], 1, r, r);
        }
        let rho = self.transfer_norm_sq.max(1.).powf(1.5);
        let mut features = f.into_iter();
        let t = crate::tensor_prefix::cp_sunset(
            n,
            r,
            self.d,
            &self.signs,
            &self.transfers,
            rho,
            budget,
            |_| match features.next().expect("one feature per node").form {
                CubeForm::RankOne(terms) => terms,
                _ => unreachable!(),
            },
        )?;
        let sunset = t.value;
        if !(quartic.is_finite() && tadpole.is_finite()) {
            return Err(SiError::value("nonfinite radial TT contraction"));
        }
        Ok((
            ChainNlo {
                quartic,
                tadpole,
                sunset,
                gamma: -quartic / 8. + tadpole / 8. + sunset / 12.,
                transfer_norm_sq: self.transfer_norm_sq,
                anchor_conditioning: self.anchor_conditioning,
            },
            t,
        ))
    }

    fn radial_features(
        &self,
        node: usize,
        pairs: &[RadialPairJet],
        expand: bool,
    ) -> NodeFeatures<'static> {
        let (d, r) = (self.d, self.r);
        let f = &self.factors[node];
        let g = self.block(node, node);
        let mut quartic = 0.0;
        let mut z1 = vec![0.0; r];
        let mut z3 = if expand {
            vec![0.0; r * r * r]
        } else {
            Vec::new()
        };
        let mut terms = Vec::with_capacity(5 * pairs.len());
        for p in pairs {
            let (a, b) = (3 * p.i, 3 * p.j);
            let (mi, mj) = (p.inverse_sqrt_mass_i, p.inverse_sqrt_mass_j);
            let x = p.displacement;
            let len = dot3(x, x).sqrt();
            // Pair covariance D G Dᵀ and pair response D F.
            let mut c = [[0.0; 3]; 3];
            let mut df = vec![0.0; 3 * r];
            for k in 0..3 {
                for l in 0..3 {
                    c[k][l] = mi * mi * g[(a + k) * d + a + l] + mj * mj * g[(b + k) * d + b + l]
                        - mi * mj * (g[(a + k) * d + b + l] + g[(b + k) * d + a + l]);
                }
                for col in 0..r {
                    df[k * r + col] = mi * f[(a + k) * r + col] - mj * f[(b + k) * r + col];
                }
            }
            let cx: [f64; 3] = std::array::from_fn(|k| dot3(c[k], x));
            let ax = dot3(x, cx);
            let bx = dot3(cx, cx);
            let tr = c[0][0] + c[1][1] + c[2][2];
            let tr2: f64 = c.iter().flatten().map(|v| v * v).sum();
            quartic += 16.0 * p.f4 * ax * ax
                + 16.0 * p.f3 * (ax * tr + 2.0 * bx)
                + 4.0 * p.f2 * (tr * tr + 2.0 * tr2);
            let tad: [f64; 3] = std::array::from_fn(|k| {
                (8.0 * p.f3 * ax + 4.0 * p.f2 * tr) * x[k] + 8.0 * p.f2 * cx[k]
            });
            for (col, z) in z1.iter_mut().enumerate() {
                *z += (0..3).map(|k| tad[k] * df[k * r + col]).sum::<f64>();
            }
            // An orthonormal frame about n; the tensor does not depend on
            // the choice of e and h.
            let n = x.map(|v| v / len);
            let k = (0..3)
                .min_by(|&u, &v| n[u].abs().total_cmp(&n[v].abs()))
                .expect("three components");
            let mut axis = [0.0; 3];
            axis[k] = 1.0;
            let e = cross3(n, axis);
            let e_len = dot3(e, e).sqrt();
            let e = e.map(|v| v / e_len);
            let h = cross3(n, e);
            let side = 2.0 * p.f2 * len;
            let dirs: [([f64; 3], f64); 5] = [
                (n, 8.0 * p.f3 * len.powi(3) + 4.0 * p.f2 * len),
                (std::array::from_fn(|k| n[k] + e[k]), side),
                (std::array::from_fn(|k| n[k] - e[k]), side),
                (std::array::from_fn(|k| n[k] + h[k]), side),
                (std::array::from_fn(|k| n[k] - h[k]), side),
            ];
            for (dir, w) in dirs {
                let v: Vec<f64> = (0..r)
                    .map(|col| (0..3).map(|k| dir[k] * df[k * r + col]).sum())
                    .collect();
                if expand {
                    add_rank_one(&mut z3, w, &v, r);
                }
                terms.push((w, v));
            }
        }
        NodeFeatures {
            quartic,
            z1,
            z3,
            form: CubeForm::RankOne(terms),
        }
    }
}

/// One node's contribution: its quartic sum, rank-one feature `z₁`, cubic
/// feature `z₃`, and the factored form `z₃` was built from.
struct NodeFeatures<'a> {
    quartic: f64,
    z1: Vec<f64>,
    z3: Vec<f64>,
    form: CubeForm<'a>,
}

/// A cubic feature in the form it was built from.
enum CubeForm<'a> {
    /// `Z[abc] = T[ijk] F[ia] F[jb] F[kc]` with a `d³` core `T` and the
    /// node's `d × r` factor `F`.
    Core {
        tensor: &'a [f64],
        factor: &'a [f64],
    },
    /// `Z = Σ w v ⊗ v ⊗ v` over vectors of length `r`.
    RankOne(Vec<(f64, Vec<f64>)>),
}

/// `z += w v ⊗ v ⊗ v`.
fn add_rank_one(z: &mut [f64], w: f64, v: &[f64], r: usize) {
    for i in 0..r {
        for j in 0..r {
            let x = w * v[i] * v[j];
            let row = &mut z[(i * r + j) * r..(i * r + j + 1) * r];
            for (zk, vk) in row.iter_mut().zip(v) {
                *zk += x * vk;
            }
        }
    }
}

/// Two `r³` buffers for the mode products of [`apply_cube_into`].
struct CubeScratch {
    y1: Vec<f64>,
    y2: Vec<f64>,
}

impl CubeScratch {
    fn new(r: usize) -> Self {
        Self {
            y1: vec![0.0; r * r * r],
            y2: vec![0.0; r * r * r],
        }
    }
}

/// `out[abc] = M[aa'] M[bb'] M[cc'] X[a'b'c']`, or with `Mᵀ` when
/// `transposed`, for `M = diag(Q, I)` with `Q` its leading `k × k` block:
/// every transfer and every product of transfers has that form, since the
/// anchor and border columns pass through unchanged. Each mode product is
/// then one GEMM on the leading `k` indices of that mode, `k² r²` work
/// instead of `r⁴`, on the caller's buffers.
fn apply_cube_into(
    x: &[f64],
    m: &[f64],
    r: usize,
    k: usize,
    transposed: bool,
    scratch: &mut CubeScratch,
    out: &mut [f64],
) {
    use ndarray::linalg::general_mat_mul;
    use ndarray::{s, ArrayView2, ArrayViewMut2};
    debug_assert!((0..r).all(|a| (0..r).all(|b| {
        let v = m[a * r + b];
        if a < k && b < k {
            true
        } else if a == b {
            v == 1.0
        } else {
            v == 0.0
        }
    })));
    let rr = r * r;
    let mv = ArrayView2::from_shape((r, r), m).expect("r × r");
    let q = mv.slice(s![..k, ..k]);
    let op = if transposed { q.t() } else { q };
    // Mode 1: rows 0..k of the (r × r²) unfolding.
    let y1 = &mut scratch.y1[..r * rr];
    y1[k * rr..].copy_from_slice(&x[k * rr..r * rr]);
    {
        let xv = ArrayView2::from_shape((k, rr), &x[..k * rr]).expect("k × r²");
        let mut dst = ArrayViewMut2::from_shape((k, rr), &mut y1[..k * rr]).expect("k × r²");
        general_mat_mul(1.0, &op, &xv, 0.0, &mut dst);
    }
    // Mode 2: rows 0..k of each (r × r) slice.
    let y2 = &mut scratch.y2[..r * rr];
    for a in 0..r {
        let src = &scratch.y1[a * rr..(a + 1) * rr];
        let dst = &mut y2[a * rr..(a + 1) * rr];
        dst[k * r..].copy_from_slice(&src[k * r..]);
        let sv = ArrayView2::from_shape((k, r), &src[..k * r]).expect("k × r");
        let mut dv = ArrayViewMut2::from_shape((k, r), &mut dst[..k * r]).expect("k × r");
        general_mat_mul(1.0, &op, &sv, 0.0, &mut dv);
    }
    // Mode 3: columns 0..k of the (r² × r) unfolding.
    let y2v = ArrayView2::from_shape((rr, r), &scratch.y2[..rr * r]).expect("r² × r");
    let mut ov = ArrayViewMut2::from_shape((rr, r), &mut out[..rr * r]).expect("r² × r");
    ov.slice_mut(s![.., k..]).assign(&y2v.slice(s![.., k..]));
    general_mat_mul(
        1.0,
        &y2v.slice(s![.., ..k]),
        &op.t(),
        0.0,
        &mut ov.slice_mut(s![.., ..k]),
    );
}

struct Piece {
    quartic: f64,
    tadpole: f64,
    sunset: f64,
    prefix1: Vec<f64>,
    prefix3: Vec<f64>,
    suffix1: Vec<f64>,
    suffix3: Vec<f64>,
    transfer: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `Z[abc] = T[ijk] F[ia] F[jb] F[kc]`, one index at a time, each step a
/// GEMM.
fn cube_features(t: &[f64], f: &[f64], d: usize, r: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * r * r];
    cube_features_into(t, f, d, r, &mut CubeScratch::new(r), &mut out);
    out
}

/// [`cube_features`] into `out`, with the intermediates in `scratch`
/// (`d ≤ r`, so `d² r` and `d r²` fit in its `r³` buffers).
fn cube_features_into(
    t: &[f64],
    f: &[f64],
    d: usize,
    r: usize,
    scratch: &mut CubeScratch,
    out: &mut [f64],
) {
    use ndarray::linalg::general_mat_mul;
    use ndarray::{ArrayView2, ArrayViewMut2};
    let fv = ArrayView2::from_shape((d, r), f).expect("d × r");
    if scratch.y1.len() < d * d * r || scratch.y2.len() < d * r * r {
        scratch.y1.resize(d * d * r, 0.0);
        scratch.y2.resize(d * r * r, 0.0);
    }
    // s1 (d² × r) = T (d² × d) · F.
    let tv = ArrayView2::from_shape((d * d, d), t).expect("d² × d");
    {
        let mut s1 =
            ArrayViewMut2::from_shape((d * d, r), &mut scratch.y1[..d * d * r]).expect("d² × r");
        general_mat_mul(1.0, &tv, &fv, 0.0, &mut s1);
    }
    // s2_i (r × r) = Fᵀ · s1_i (d × r) for every first index i.
    for i in 0..d {
        let src =
            ArrayView2::from_shape((d, r), &scratch.y1[i * d * r..(i + 1) * d * r]).expect("d × r");
        let mut dst =
            ArrayViewMut2::from_shape((r, r), &mut scratch.y2[i * r * r..(i + 1) * r * r])
                .expect("r × r");
        general_mat_mul(1.0, &fv.t(), &src, 0.0, &mut dst);
    }
    // Z (r × r²) = Fᵀ · s2 (d × r²).
    let s2v = ArrayView2::from_shape((d, r * r), &scratch.y2[..d * r * r]).expect("d × r²");
    let mut ov = ArrayViewMut2::from_shape((r, r * r), out).expect("r × r²");
    general_mat_mul(1.0, &fv.t(), &s2v, 0.0, &mut ov);
}

/// `X[abc] ← M[aa'] M[bb'] M[cc'] X[a'b'c']`.
fn apply_cube(x: &[f64], m: &[f64], r: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * r * r];
    apply_cube_into(x, m, r, k, false, &mut CubeScratch::new(r), &mut out);
    out
}

/// The Hill identity on a dense action with site-local vertices: the
/// Laplacian `Δ_H = H_ab ∂_{j_a} ∂_{j_b}` of `ln det H(x(j))` along forced
/// orbits `S'(x(j)) = j`, at `j = 0`, equals `Q − U − T`. Here it is formed
/// from the implicit orbit jets `x_{,a} = G e_a`, `x_{,ab} = −G S⁽³⁾[x_{,a},
/// x_{,b}]` and Jacobi's formula, without any Wick pairing; the sums run over
/// a dense `G`, so this is a check for small chains, not a solver.
pub fn forced_orbit_laplacian(d: usize, nodes: &[ChainNode], cyclic: bool) -> Result<f64, SiError> {
    let n = nodes.len();
    let dim = n * d;
    let mut h = vec![0.0; dim * dim];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                h[(i * d + a) * dim + i * d + b] = nodes[i].diagonal[a * d + b];
            }
        }
        let next = (i + 1) % n;
        if next == 0 && !cyclic {
            continue;
        }
        for a in 0..d {
            for b in 0..d {
                let k = nodes[i].coupling[a * d + b];
                h[(i * d + a) * dim + next * d + b] += k;
                h[(next * d + b) * dim + i * d + a] += k;
            }
        }
    }
    let lh = cholesky(&h, dim, "the dense Hessian")?;
    let g = spd_solve(&lh, &crate::linalg::eye(dim), dim, dim);
    let cubic = |i: usize, a: usize, b: usize, c: usize| nodes[i].cubic[(a * d + b) * d + c];
    // H_{,a} = S3[x_{,a}] is node-diagonal: (H_{,a})_i[bc] = Σ_e S3_i[bce] G[(i,e), a].
    // H_{,ab} = S4[x_{,a}, x_{,b}] + S3[x_{,ab}], x_{,ab} = −G S3[x_{,a}, x_{,b}].
    // Δ_H L = Σ_ab H_ab [tr(G H_{,ab}) − tr(G H_{,a} G H_{,b})].
    let mut first = 0.0;
    let mut second = 0.0;
    // Σ_ab H_ab x_{,a} ⊗ x_{,b} = G H G = G, so the S4 part is Σ_i S4_i[bcef] G_ii[bc] G_ii[ef],
    // and the S3[x_{,ab}] part is −Σ_k tr(G S3[(G w)_k]) with w = Σ_ab H_ab S3[x_a, x_b] = v.
    let gii = |i: usize, a: usize, b: usize| g[(i * d + a) * dim + i * d + b];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    for e in 0..d {
                        first += nodes[i].quartic[((a * d + b) * d + c) * d + e]
                            * gii(i, a, b)
                            * gii(i, c, e);
                    }
                }
            }
        }
    }
    let mut v = vec![0.0; dim];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    v[i * d + a] += cubic(i, a, b, c) * gii(i, b, c);
                }
            }
        }
    }
    let gv = matmul(&g, &v, dim, dim, 1);
    // tr(G S3[G v]) = Σ_i Σ_bc G_ii[bc] S3_i[bce] (Gv)_{i e} = vᵀ G v.
    let mut tr_gs3 = 0.0;
    for i in 0..n {
        for b in 0..d {
            for c in 0..d {
                for e in 0..d {
                    tr_gs3 += gii(i, b, c) * cubic(i, b, c, e) * gv[i * d + e];
                }
            }
        }
    }
    first -= tr_gs3;
    // Σ_ab H_ab tr(G H_{,a} G H_{,b}) with H_{,a} = S3[G e_a]: the sum over
    // sources contracts the two G e_a legs into G, giving the sunset.
    for i in 0..n {
        for j in 0..n {
            for a in 0..d {
                for b in 0..d {
                    for c in 0..d {
                        let t1 = cubic(i, a, b, c);
                        if t1 == 0.0 {
                            continue;
                        }
                        for a2 in 0..d {
                            let g1 = g[(i * d + a) * dim + j * d + a2];
                            for b2 in 0..d {
                                let g2 = g[(i * d + b) * dim + j * d + b2];
                                for c2 in 0..d {
                                    second += t1
                                        * cubic(j, a2, b2, c2)
                                        * g1
                                        * g2
                                        * g[(i * d + c) * dim + j * d + c2];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(first - second)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        }
    }

    fn symmetric_tensor(rng: &mut Lcg, d: usize, order: usize) -> Vec<f64> {
        let size = d.pow(order as u32);
        let raw: Vec<f64> = (0..size).map(|_| rng.next()).collect();
        let mut out = vec![0.0; size];
        for idx in 0..size {
            let mut digits: Vec<usize> = (0..order).map(|k| (idx / d.pow(k as u32)) % d).collect();
            digits.sort_unstable();
            let canon = digits.iter().rev().fold(0, |acc, &x| acc * d + x);
            out[idx] = raw[canon];
        }
        out
    }

    /// A stiff positive chain: `A_i = (2/h² + ω_i²) I + small`, `K_i = −I/h²`,
    /// the discretised `−ẍ + ω²x` with node-dependent couplings.
    fn chain(rng: &mut Lcg, d: usize, n: usize, h: f64, omega: f64) -> Vec<ChainNode> {
        (0..n)
            .map(|i| {
                let mut diag = vec![0.0; d * d];
                for a in 0..d {
                    for b in 0..d {
                        let x = 0.1 * omega * omega * rng.next();
                        diag[a * d + b] += x;
                        diag[b * d + a] += x;
                    }
                    diag[a * d + a] += 2.0 / (h * h) + omega * omega * (1.0 + a as f64);
                }
                let mut coupling = vec![0.0; d * d];
                for a in 0..d {
                    coupling[a * d + a] = -1.0 / (h * h);
                    for b in 0..d {
                        coupling[a * d + b] += 0.02 * rng.next() / (h * h) * ((i % 3) as f64);
                    }
                }
                ChainNode {
                    diagonal: diag,
                    coupling,
                    cubic: symmetric_tensor(rng, d, 3),
                    quartic: symmetric_tensor(rng, d, 4),
                }
            })
            .collect()
    }

    fn dense(
        d: usize,
        nodes: &[ChainNode],
        cyclic: bool,
        border: Option<&SignedBorder>,
    ) -> ChainNlo {
        let n = nodes.len();
        let dim = n * d;
        let mut h = vec![0.0; dim * dim];
        for i in 0..n {
            for a in 0..d {
                for b in 0..d {
                    h[(i * d + a) * dim + i * d + b] = nodes[i].diagonal[a * d + b];
                }
            }
            let next = (i + 1) % n;
            if next == 0 && !cyclic {
                continue;
            }
            for a in 0..d {
                for b in 0..d {
                    let k = nodes[i].coupling[a * d + b];
                    h[(i * d + a) * dim + next * d + b] += k;
                    h[(next * d + b) * dim + i * d + a] += k;
                }
            }
        }
        let lh = cholesky(&h, dim, "dense").unwrap();
        let mut g = spd_solve(&lh, &crate::linalg::eye(dim), dim, dim);
        if let Some(bd) = border {
            let k = bd.signs.len();
            for i in 0..n {
                for j in 0..n {
                    for a in 0..d {
                        for b in 0..d {
                            let s: f64 = (0..k)
                                .map(|c| {
                                    bd.signs[c] * bd.rows[i][a * k + c] * bd.rows[j][b * k + c]
                                })
                                .sum();
                            g[(i * d + a) * dim + j * d + b] += s;
                        }
                    }
                }
            }
        }
        let gg = |i: usize, a: usize, j: usize, b: usize| g[(i * d + a) * dim + j * d + b];
        let (mut q, mut u, mut t) = (0.0, 0.0, 0.0);
        let mut v = vec![0.0; dim];
        for i in 0..n {
            let nd = &nodes[i];
            for a in 0..d {
                for b in 0..d {
                    for c in 0..d {
                        v[i * d + a] += nd.cubic[(a * d + b) * d + c] * gg(i, b, i, c);
                        for e in 0..d {
                            q += nd.quartic[((a * d + b) * d + c) * d + e]
                                * gg(i, a, i, b)
                                * gg(i, c, i, e);
                        }
                    }
                }
            }
        }
        for i in 0..dim {
            for j in 0..dim {
                u += v[i] * g[i * dim + j] * v[j];
            }
        }
        for i in 0..n {
            for j in 0..n {
                for a in 0..d {
                    for b in 0..d {
                        for c in 0..d {
                            let t1 = nodes[i].cubic[(a * d + b) * d + c];
                            for x in 0..d {
                                for y in 0..d {
                                    for z in 0..d {
                                        t += t1
                                            * nodes[j].cubic[(x * d + y) * d + z]
                                            * gg(i, a, j, x)
                                            * gg(i, b, j, y)
                                            * gg(i, c, j, z);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        ChainNlo {
            quartic: q,
            tadpole: u,
            sunset: t,
            gamma: -q / 8.0 + u / 8.0 + t / 12.0,
            transfer_norm_sq: f64::NAN,
            anchor_conditioning: f64::NAN,
        }
    }

    fn close(a: f64, b: f64, what: &str) {
        assert!(
            (a - b).abs() <= 1e-11 * b.abs().max(1e-30) + 1e-300,
            "{what}: transfer {a} dense {b} relative {:.3e}",
            ((a - b) / b).abs()
        );
    }

    #[test]
    fn the_transfer_matches_the_dense_contraction_on_open_and_cyclic_chains() {
        let mut rng = Lcg(7);
        for (d, n, cyclic) in [(1, 9, false), (2, 11, true), (3, 8, true), (3, 10, false)] {
            let nodes = chain(&mut rng, d, n, 0.4, 1.3);
            let gt = GreenTransfer::new(d, &nodes, cyclic, None).unwrap();
            assert!(
                gt.transfer_norm_sq <= 1.0 + 1e-12,
                "‖P‖² {}",
                gt.transfer_norm_sq
            );
            let fast = gt.contract(&nodes).unwrap();
            let slow = dense(d, &nodes, cyclic, None);
            close(fast.quartic, slow.quartic, "quartic");
            close(fast.tadpole, slow.tadpole, "tadpole");
            close(fast.sunset, slow.sunset, "sunset");
        }
    }

    #[test]
    fn a_signed_border_joins_as_extra_columns() {
        let mut rng = Lcg(11);
        let (d, n) = (2, 9);
        let nodes = chain(&mut rng, d, n, 0.5, 1.0);
        let border = SignedBorder {
            rows: (0..n)
                .map(|_| (0..2 * d).map(|_| 0.3 * rng.next()).collect())
                .collect(),
            signs: vec![1.0, -1.0],
        };
        let gt = GreenTransfer::new(d, &nodes, true, Some(&border)).unwrap();
        let fast = gt.contract(&nodes).unwrap();
        let slow = dense(d, &nodes, true, Some(&border));
        close(fast.tadpole, slow.tadpole, "tadpole");
        close(fast.sunset, slow.sunset, "sunset");
    }

    #[test]
    fn the_hill_laplacian_is_the_wick_combination() {
        let mut rng = Lcg(23);
        for (d, n, cyclic) in [(2, 7, true), (3, 6, false)] {
            let nodes = chain(&mut rng, d, n, 0.6, 0.9);
            let wick = dense(d, &nodes, cyclic, None);
            let hill = forced_orbit_laplacian(d, &nodes, cyclic).unwrap();
            let expected = wick.quartic - wick.tadpole - wick.sunset;
            assert!(
                (hill - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                "Δ_H ln det {hill} vs Q − U − T {expected}"
            );
            // Γ₁ = −Δ_H ln det H / 8 − T / 24.
            let gamma = -hill / 8.0 - wick.sunset / 24.0;
            assert!((gamma - wick.gamma).abs() <= 1e-11 * wick.gamma.abs().max(1.0));
        }
    }

    #[test]
    fn a_long_stiff_cycle_stays_bounded() {
        // ω T = 2 · 1200 · 0.05 = 120: a two-sided factorisation would carry
        // e^{±120}. The transfer stays nonexpansive and the sum is unchanged
        // when the cycle is run from a shifted anchor.
        let mut rng = Lcg(5);
        let (d, n) = (2, 1200);
        let nodes = chain(&mut rng, d, n, 0.05, 2.0);
        let gt = GreenTransfer::new(d, &nodes, true, None).unwrap();
        assert!(gt.transfer_norm_sq <= 1.0 + 1e-12);
        let a = gt.contract(&nodes).unwrap();
        let mut rotated = nodes[17..].to_vec();
        rotated.extend_from_slice(&nodes[..17]);
        let b = GreenTransfer::new(d, &rotated, true, None)
            .unwrap()
            .contract(&rotated)
            .unwrap();
        for (x, y, w) in [
            (a.quartic, b.quartic, "quartic"),
            (a.tadpole, b.tadpole, "tadpole"),
            (a.sunset, b.sunset, "sunset"),
        ] {
            assert!(
                x.is_finite() && (x - y).abs() <= 1e-10 * y.abs(),
                "{w}: {x} vs {y}"
            );
        }
    }

    #[test]
    fn the_chunked_contraction_is_the_one_pass_contraction() {
        let mut rng = Lcg(31);
        let (d, n) = (3, 97);
        let nodes = chain(&mut rng, d, n, 0.3, 1.1);
        let border = SignedBorder {
            rows: (0..n)
                .map(|_| (0..d).map(|_| 0.2 * rng.next()).collect())
                .collect(),
            signs: vec![-1.0],
        };
        let gt = GreenTransfer::new(d, &nodes, true, Some(&border)).unwrap();
        // The cube kernel relies on every transfer being diag(Q, I).
        let r = gt.r;
        for t in &gt.transfers {
            for a in 0..r {
                for b in 0..r {
                    if a >= d || b >= d {
                        assert_eq!(t[a * r + b], if a == b { 1.0 } else { 0.0 });
                    }
                }
            }
        }
        let one = gt.contract(&nodes).unwrap();
        for chunks in [2, 3, 7, 16, 97] {
            let many = gt.contract_chunked(&nodes, chunks).unwrap();
            for (x, y, w) in [
                (many.quartic, one.quartic, "quartic"),
                (many.tadpole, one.tadpole, "tadpole"),
                (many.sunset, one.sunset, "sunset"),
            ] {
                assert!(
                    (x - y).abs() <= 1e-12 * y.abs(),
                    "{chunks} pieces {w}: {x} vs {y}"
                );
            }
        }
    }
    /// Lennard-Jones pair jets `f(s) = 4 w (s⁻⁶ − s⁻³)` on a jittered
    /// tetrahedron per node, with unequal masses, and the dense `d³`, `d⁴`
    /// vertices summed from the pair tensors themselves.
    fn lj_pairs(rng: &mut Lcg, nodes: &mut [ChainNode]) -> Vec<Vec<RadialPairJet>> {
        let atoms = 4;
        let d = 3 * atoms;
        let masses: [f64; 4] = [20.18, 21.0, 22.0, 19.0];
        let base = [
            [0.0, 0.0, 0.0],
            [1.12, 0.0, 0.0],
            [0.56, 0.97, 0.0],
            [0.56, 0.32, 0.91],
        ];
        let mut out = Vec::new();
        for node in nodes.iter_mut() {
            let weight = 0.05 * (1.0 + 0.5 * rng.next());
            let x: Vec<[f64; 3]> = base
                .iter()
                .map(|p| std::array::from_fn(|k| p[k] + 0.05 * rng.next()))
                .collect();
            let (mut cubic, mut quartic) = (vec![0.0; d * d * d], vec![0.0; d * d * d * d]);
            let mut row = Vec::new();
            for i in 0..atoms {
                for j in i + 1..atoms {
                    let r: [f64; 3] = std::array::from_fn(|k| x[i][k] - x[j][k]);
                    let s2 = dot3(r, r);
                    // f^(k)(s) for f = 4 w (s⁻⁶ − s⁻³).
                    let deriv = |k: i32| {
                        let (mut c6, mut c3) = (1.0, 1.0);
                        for m in 0..k {
                            c6 *= -(6.0 + f64::from(m));
                            c3 *= -(3.0 + f64::from(m));
                        }
                        4.0 * weight * (c6 * s2.powi(-6 - k) - c3 * s2.powi(-3 - k))
                    };
                    let (f2, f3, f4) = (deriv(2), deriv(3), deriv(4));
                    let (mi, mj) = (1.0 / masses[i].sqrt(), 1.0 / masses[j].sqrt());
                    row.push(RadialPairJet {
                        i,
                        j,
                        displacement: r,
                        inverse_sqrt_mass_i: mi,
                        inverse_sqrt_mass_j: mj,
                        f2,
                        f3,
                        f4,
                    });
                    // The pair map: displacement component k from coordinate col.
                    let mut map = vec![[0.0; 3]; d];
                    for k in 0..3 {
                        map[3 * i + k][k] = mi;
                        map[3 * j + k][k] = -mj;
                    }
                    let delta = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
                    let c3 = |a: usize, b: usize, c: usize| {
                        8.0 * f3 * r[a] * r[b] * r[c]
                            + 4.0
                                * f2
                                * (r[a] * delta(b, c) + r[b] * delta(a, c) + r[c] * delta(a, b))
                    };
                    let c4 = |a: usize, b: usize, c: usize, e: usize| {
                        16.0 * f4 * r[a] * r[b] * r[c] * r[e]
                            + 8.0
                                * f3
                                * (r[a] * r[b] * delta(c, e)
                                    + r[a] * r[c] * delta(b, e)
                                    + r[a] * r[e] * delta(b, c)
                                    + r[b] * r[c] * delta(a, e)
                                    + r[b] * r[e] * delta(a, c)
                                    + r[c] * r[e] * delta(a, b))
                            + 4.0
                                * f2
                                * (delta(a, b) * delta(c, e)
                                    + delta(a, c) * delta(b, e)
                                    + delta(a, e) * delta(b, c))
                    };
                    let cols: Vec<(usize, usize, f64)> = (0..d)
                        .flat_map(|col| (0..3).map(move |k| (col, k)))
                        .filter_map(|(col, k)| {
                            let m = map[col][k];
                            (m != 0.0).then_some((col, k, m))
                        })
                        .collect();
                    for &(p, a, ma) in &cols {
                        for &(q, b, mb) in &cols {
                            for &(t, c, mc) in &cols {
                                cubic[(p * d + q) * d + t] += ma * mb * mc * c3(a, b, c);
                                for &(u, e, me) in &cols {
                                    quartic[((p * d + q) * d + t) * d + u] +=
                                        ma * mb * mc * me * c4(a, b, c, e);
                                }
                            }
                        }
                    }
                }
            }
            node.cubic = cubic;
            node.quartic = quartic;
            out.push(row);
        }
        out
    }

    #[test]
    fn radial_pairs_contract_as_their_dense_vertices() {
        let mut rng = Lcg(43);
        let (d, n) = (12, 9);
        let mut nodes = chain(&mut rng, d, n, 0.4, 1.0);
        let pairs = lj_pairs(&mut rng, &mut nodes);
        for border in [
            None,
            Some(SignedBorder {
                rows: (0..n)
                    .map(|_| (0..2 * d).map(|_| 0.2 * rng.next()).collect())
                    .collect(),
                signs: vec![1.0, -1.0],
            }),
        ] {
            let gt = GreenTransfer::new(d, &nodes, true, border.as_ref()).unwrap();
            let dense = gt.contract(&nodes).unwrap();
            // Signed contraction, no dense cubic prefix and no rank setting.
            for budget in [1e-4, 1e-8] {
                let (tt, diagnostics) = gt.contract_radial_pairs_tt(&pairs, budget).unwrap();
                let arithmetic = 1e-12 * dense.sunset.abs().max(1.);
                assert!(diagnostics.truncation_bound <= budget);
                assert!(
                    (tt.sunset - dense.sunset).abs() <= diagnostics.truncation_bound + arithmetic
                );
                assert!((tt.quartic - dense.quartic).abs() <= 1e-12 * dense.quartic.abs().max(1.));
                assert!((tt.tadpole - dense.tadpole).abs() <= 1e-12 * dense.tadpole.abs().max(1.));
            }
            assert!(gt.contract_radial_pairs_tt(&pairs, -1.).is_err());
            for chunks in [1, 3, 9] {
                let radial = gt.contract_radial_pairs(&pairs, chunks).unwrap();
                let chunked = gt.contract_chunked(&nodes, chunks).unwrap();
                for (x, y, z, w) in [
                    (radial.quartic, dense.quartic, chunked.quartic, "quartic"),
                    (radial.tadpole, dense.tadpole, chunked.tadpole, "tadpole"),
                    (radial.sunset, dense.sunset, chunked.sunset, "sunset"),
                    (radial.gamma, dense.gamma, chunked.gamma, "gamma"),
                ] {
                    assert!(
                        (x - y).abs() <= 1e-12 * y.abs() && (z - y).abs() <= 1e-12 * y.abs(),
                        "{chunks} pieces {w}: radial {x} chunked {z} dense {y}"
                    );
                }
            }
        }
        let mut bad = pairs.clone();
        bad[2][0].j = bad[2][0].i;
        assert!(gt_refuses(&nodes, &bad));
    }

    #[test]
    fn factored_sites_match_dense_signed_vertices() {
        let mut rng = Lcg(133);
        let (d, n) = (5, 7);
        let mut nodes = chain(&mut rng, d, n, 0.3, 1.0);
        let cubes: Vec<Vec<(f64, Vec<f64>)>> = (0..n)
            .map(|i| {
                (0..i % 4)
                    .map(|_| (rng.next(), (0..d).map(|_| rng.next()).collect()))
                    .collect()
            })
            .collect();
        for (node, terms) in nodes.iter_mut().zip(&cubes) {
            node.cubic.fill(0.);
            for (w, v) in terms {
                for a in 0..d {
                    for b in 0..d {
                        for c in 0..d {
                            node.cubic[(a * d + b) * d + c] += w * v[a] * v[b] * v[c];
                        }
                    }
                }
            }
        }
        let border = SignedBorder {
            rows: (0..n)
                .map(|_| (0..d).map(|_| rng.next()).collect())
                .collect(),
            signs: vec![-1.],
        };
        let gt = GreenTransfer::new(d, &nodes, true, Some(&border)).unwrap();
        let dense = gt.contract(&nodes).unwrap();
        let (tt, t) = gt
            .contract_factored_sites_tt(
                |i, g| {
                    let mut q = 0.;
                    for a in 0..d {
                        for b in 0..d {
                            for c in 0..d {
                                for k in 0..d {
                                    q += nodes[i].quartic[((a * d + b) * d + c) * d + k]
                                        * g[a * d + b]
                                        * g[c * d + k];
                                }
                            }
                        }
                    }
                    Ok(FactoredSite {
                        quartic_trace: q,
                        cubes: cubes[i].clone(),
                    })
                },
                1e-8,
            )
            .unwrap();
        assert!((tt.sunset - dense.sunset).abs() <= t.truncation_bound + 1e-12);
        assert!((tt.tadpole - dense.tadpole).abs() < 1e-12);
        assert!((tt.quartic - dense.quartic).abs() < 1e-12);
    }

    #[test]
    fn hessian_slice_carrier_needs_only_d_calls() {
        let mut rng = Lcg(178);
        let (d, n) = (4, 6);
        let nodes = chain(&mut rng, d, n, 0.5, 1.0);
        let gt = GreenTransfer::new(d, &nodes, true, None).unwrap();
        let dense = gt.contract(&nodes).unwrap();
        let mut calls = 0;
        let (tt, t) = gt
            .contract_factored_sites_tt(
                |i, g| {
                    FactoredSite::from_hessian_jets(d, g, |u| {
                        calls += 1;
                        let mut c = vec![0.; d * d];
                        let mut q = vec![0.; d * d];
                        for a in 0..d {
                            for b in 0..d {
                                for j in 0..d {
                                    c[a * d + b] += nodes[i].cubic[(a * d + b) * d + j] * u[j];
                                    for k in 0..d {
                                        q[a * d + b] += nodes[i].quartic
                                            [((a * d + b) * d + j) * d + k]
                                            * u[j]
                                            * u[k];
                                    }
                                }
                            }
                        }
                        Ok((c, q))
                    })
                },
                1e-8,
            )
            .unwrap();
        assert_eq!(calls, d * n);
        assert!((tt.sunset - dense.sunset).abs() <= t.truncation_bound + 1e-12);
        assert!((tt.tadpole - dense.tadpole).abs() < 1e-12);
        assert!((tt.quartic - dense.quartic).abs() < 1e-12);
    }

    #[test]
    fn constrained_green_matches_signed_fourier_and_removes_collective_mode() {
        let n = 11;
        let d = 2;
        let shift = 2. * (std::f64::consts::PI / (2. * n as f64)).sin().powi(2);
        let nodes: Vec<_> = (0..n)
            .map(|_| ChainNode {
                diagonal: vec![2. - shift, 0., 0., 2.],
                coupling: vec![-1., 0., 0., -1.],
                cubic: vec![],
                quartic: vec![],
            })
            .collect();
        let gauge = vec![vec![0., 1.]; n];
        let (g, hill) = GreenTransfer::new_constrained_hill(d, &nodes, &gauge, 1).unwrap();
        let logdet: f64 = (0..n)
            .map(|k| {
                let z = 4. * (std::f64::consts::PI * k as f64 / n as f64).sin().powi(2);
                (z - shift).abs().ln() + if k > 0 { z.ln() } else { 0. }
            })
            .sum();
        assert!((hill.logabsdet - logdet).abs() < 1e-10);
        assert_eq!(hill.negative, 1);
        let gs = GreenTransfer::new_constrained(d, &nodes, &vec![vec![0., -3.]; n], 1).unwrap();
        for i in 0..n {
            let mut total = 0.;
            for j in 0..n {
                let block = g.block(i, j);
                let scaled = gs.block(i, j);
                let mut a = 0.;
                let mut b = 0.;
                for k in 0..n {
                    let angle = 2. * std::f64::consts::PI * k as f64 / n as f64;
                    let denom = 4. * (angle / 2.).sin().powi(2);
                    let phase = (angle * (i as f64 - j as f64)).cos() / n as f64;
                    a += phase / (denom - shift);
                    if k > 0 {
                        b += phase / denom;
                    }
                }
                assert!((block[0] - a).abs() < 1e-12);
                assert!((block[3] - b).abs() < 1e-12);
                assert!(block[1].abs() < 1e-12 && block[2].abs() < 1e-12);
                assert!(block.iter().zip(scaled).all(|(x, y)| (x - y).abs() < 1e-12));
                total += block[3];
            }
            assert!(total.abs() < 1e-12);
        }
        assert!(GreenTransfer::new_constrained(d, &nodes, &gauge, 0).is_err());
        let dependent = vec![vec![0., 0., 1., 2.]; n];
        assert!(GreenTransfer::new_constrained(d, &nodes, &dependent, 1).is_err());
    }

    fn gt_refuses(nodes: &[ChainNode], pairs: &[Vec<RadialPairJet>]) -> bool {
        GreenTransfer::new(12, nodes, true, None)
            .unwrap()
            .contract_radial_pairs(pairs, 1)
            .is_err()
    }
}
