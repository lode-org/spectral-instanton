//! Hill ratio and Morse index from a spectral-element Dirichlet-to-Neumann
//! reduction of the two half-period panels `[0, τ*]` and `[τ*, T]`, `T = β/2`.
//!
//! As in [`crate::sector_det`], the even orbit splits the periodic
//! fluctuation operator `L = −∂²_τ + Ŵ(τ)` into a Dirichlet (odd) and a
//! Neumann (even) sector on `[0, T]`. Each sector is discretised by
//! Galerkin on elements of length `h ≤ 1/ω_max` with the Lobatto basis of
//! [`rgmin::quadrature`]: vertex hats and integrated-Legendre bubbles.
//! On a bubble `−∂²` has Rayleigh quotient at least `(π/h)²`, above every
//! negative curvature of the orbit, so each element's bubble block is
//! coercive and is condensed onto its two vertices.
//!
//! The vertex chain is then reduced inward, from `0` and from `T` towards
//! `τ*`. With `K` an element's condensed matrix oriented outer→inner and
//! `Λ` the Dirichlet-to-Neumann block of everything already swept, the
//! pivot is `P = Λ + K_oo` and `Λ ← K_ii − K_oiᵀ P⁻¹ K_oi`. A Dirichlet
//! outer end starts from no pivot and a Neumann end from `P = K_oo`. The
//! difference `Δ = Λ_N − Λ_D` obeys
//!
//! ```text
//! Δ ← (P_N⁻¹ K_oi)ᵀ Δ (P_D⁻¹ K_oi),
//! ```
//!
//! a product, so the exponentially small influence of the outer boundary
//! condition on the matching block is carried to full relative precision
//! instead of being read off a difference of two `O(1)` blocks.
//!
//! At the matching node the sectors meet as `S_D = Λ_D^L + Λ_D^R` and
//! `S_N = S_D + Δ^L + Δ^R`. By Haynsworth's inertia additivity the
//! negative inertia of a sector is the sum over its bubble blocks, its
//! pivots and its matching block. The Dirichlet matching block is singular
//! on the kink `ψ = M^{1/2} ẋ(τ*)` by time translation; its complement
//! `M_D⊥` must be positive definite. In the Neumann sector the molecule's
//! rotations are exact zero modes and are removed; on the rest, with the
//! kink `k` and its complement `U`, the Schur complement onto `k` is
//!
//! ```text
//! Σ_N = Σ_D + α − βᵀ(C+Γ)⁻¹β − Bᵀ(C+Γ)⁻¹β − βᵀ(C+Γ)⁻¹B + BᵀC⁻¹Γ(C+Γ)⁻¹B,
//! ```
//!
//! `C = UᵀS_DU`, `B = UᵀS_Dk`, `Γ = UᵀΔU`, `β = UᵀΔk`, `α = kᵀΔk`. In the
//! continuum `Σ_D = 0`; on the grid and on an orbit converged to a finite
//! residual it is the gauge drift, which is many orders larger than the
//! instanton's negative eigenvalue below the crossover. The gauged
//! Neumann Schur complement is the remainder, `Σ_N − Σ_D`, built from the
//! products above only. Its sign is the instanton's negative direction,
//! `M_N⊥ = C + Γ` must be positive definite, and its value enters the
//! determinant in place of `Σ_N`.
//!
//! Determinants are ratios to `−∂² + μ²`, `μ = ω_max`, whose
//! Gelfand–Yaglom values are `sinh(μT)/μ` (Dirichlet) and `μ sinh(μT)`
//! (Neumann). The vertex chain of the reference is swept on the same mesh.
//! Galerkin bubble determinants converge only algebraically in the degree,
//! so each element's interior is referred instead to its own mean curvature
//! `W̄`, whose Dirichlet determinant and Green's function are closed form in
//! the eigenbasis of `W̄`, with the first-order Fredholm term of `W − W̄`
//! added back. Zero modes contribute `ln det N − ln det G` with
//! `N = ∫₀^T ΨᵀΨ` and `G = ΨᵀΨ` at the matching node.
//!
//! The degree is raised until the `p⁻³` extrapolation of the change between
//! two degrees is within `tol`. The gauge is moved to the neighbouring
//! vertices and the spread of the ratio is the gauge drift.
//! [`DtnDet::estimate`] is half their sum. It is an estimate, not an
//! enclosure.
//!
//! The bubble and pivot counts are Haynsworth reductions of the assembled
//! Galerkin matrices. The kink count is not: it is the inertia of the
//! gauged `Σ_N − Σ_D`, which stands in for the assembled Neumann Schur
//! complement. [`DtnInertia::index`] is therefore the Haynsworth inertia of
//! the gauge-corrected operator, not of the uncorrected Galerkin matrix,
//! and it is the continuum index only while `Σ_D` is gauge and
//! discretisation drift. The margins that resolve each eigenvalue's sign
//! are backward-error heuristics, not interval certificates; the gauged
//! Schur margin carries no conditioning or residual bound for the pivot,
//! `C` and `C+Γ` solves.
//!
//! Bubble coercivity needs `ω_max` to bound the curvature over the whole
//! orbit. The caller supplies it; [`crate::cold`] reads it off the saddle
//! and the two turning points, so the mesh argument is empirical, not a
//! global bound. Every bubble block is still inertia-counted, so a bubble
//! that is not coercive enters the index instead of being condensed
//! silently.

use ndarray::Array2;
use rgsafemath_core::{
    blue_norm2, exact_dot_f64, exact_sum_f64, log_sinh_positive, ndarray_ext::gemm_dot2_nd,
};

use crate::error::{DtnRefusal, DtnStage, SiError};
use crate::linalg;
use crate::pes::Pes;
use crate::quad::{gauss_legendre_rule, lobatto_shapes_at};

/// Lowest Lobatto degree of the refinement ladder: an asymptotic start
/// validated on the proton and H + CH4 referees, not derived from the
/// system.
const FIRST_DEGREE: usize = 8;
/// Degree added per refinement level, a schedule choice.
const DEGREE_STEP: usize = 4;
/// Refinement levels before [`DtnRefusal::NotConverged`]; a refusal cap.
const MAX_LEVELS: usize = 4;
/// Gauss–Legendre nodes beyond the degree on each element. `p + 1` nodes
/// integrate the products exactly at constant curvature; the extra nodes
/// oversample a varying curvature against aliasing.
const EXTRA_NODES: usize = 3;
/// Vertices on each side of `τ*` at which the gauge is moved: a five-vertex
/// diagnostic stencil for the drift estimate, not an enclosure radius.
const GAUGE_NEIGHBOURS: usize = 2;

/// Zero modes at one matching time, in the propagated coordinates.
#[derive(Debug, Clone)]
pub struct DtnModes {
    /// Dirichlet zero modes (the kink), `dim × dirichlet_count`, row-major.
    pub dirichlet: Vec<f64>,
    /// Neumann zero modes (rotations), `dim × neumann_count`, row-major.
    pub neumann: Vec<f64>,
}

/// The fluctuation problem for [`dtn_ratio`].
pub struct DtnProblem<'a, X, Z> {
    pub beta: f64,
    pub masses: &'a [f64],
    /// Orthonormal columns (`d × dim`, row-major) of the propagated
    /// mass-weighted subspace; the complement must be free.
    pub basis: &'a [f64],
    pub dim: usize,
    /// Free directions outside `basis`; each adds `ln T` to both sectors.
    pub free: usize,
    /// The orbit at `τ`.
    pub orbit_at: X,
    /// The zero modes at `τ`.
    pub modes_at: Z,
    pub dirichlet_count: usize,
    pub neumann_count: usize,
    /// `∫₀^T ΨᵀΨ dτ` of the Dirichlet modes, `dirichlet_count²`.
    pub dirichlet_norm: Vec<f64>,
    /// `∫₀^T ΨᵀΨ dτ` of the Neumann modes, `neumann_count²`.
    pub neumann_norm: Vec<f64>,
    /// Matching time, inside `(0, T)`.
    pub tau_star: f64,
    /// Largest mass-weighted frequency of the orbit's curvature.
    pub omega_max: f64,
}

impl<X, Z> DtnProblem<'_, X, Z> {
    /// Zero modes the Hill ratio removes: the Dirichlet and Neumann sector
    /// modes plus the `free` directions outside `basis`.
    pub fn removed(&self) -> usize {
        self.dirichlet_count + self.neumann_count + self.free
    }
}

/// Haynsworth inertia of both sectors at the matching node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtnInertia {
    pub bubble_negative: usize,
    pub dirichlet_pivot_negative: usize,
    pub neumann_pivot_negative: usize,
    /// Negative inertia of `M_D⊥`.
    pub dirichlet_complement_negative: usize,
    /// Negative inertia of `M_N⊥`.
    pub neumann_complement_negative: usize,
    /// Negative inertia of the gauged Neumann Schur complement.
    pub gauged_schur_negative: usize,
    /// Morse index of the gauge-corrected periodic second variation off its
    /// zero modes; see the module notes for its link to the Galerkin matrix.
    pub index: usize,
}

/// Gauge diagnostics at the matching node.
#[derive(Debug, Clone, PartialEq)]
pub struct DtnGauge {
    pub tau_star: f64,
    /// `kᵀ Λ_D^L k` and `kᵀ Λ_D^R k` on the unit kink; zero in the continuum
    /// at a centred `τ*`, and their sum is zero at any `τ*`.
    pub d00_left: f64,
    pub d00_right: f64,
    /// Eigenvalues of the Dirichlet Schur complement on the kink, `Σ_D`.
    pub dirichlet_schur: Vec<f64>,
    /// Eigenvalues of the gauged Neumann Schur complement, `Σ_N − Σ_D`.
    pub gauged_schur: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DtnDet {
    /// The Hill ratio of [`crate::hill::hill_log_ratio`].
    pub raw: f64,
    /// Estimate `½ (degree_remainder + gauge_drift)` of the error in `raw`.
    /// Measured from refinement and gauge moves; not an enclosure.
    pub estimate: f64,
    /// `|ln D_B D_C|` change between the last two degrees.
    pub degree_gap: f64,
    /// `p⁻³` extrapolation of `degree_gap` past the last degree.
    pub degree_remainder: f64,
    /// Largest `|ln D_B D_C|` change when the matching vertex moves by up
    /// to `GAUGE_NEIGHBOURS` elements.
    pub gauge_drift: f64,
    pub products: u64,
    pub levels: usize,
    pub degree: usize,
    pub elements: usize,
    /// Zero modes removed from the ratio, `DtnProblem::removed`.
    pub removed: usize,
    pub inertia: DtnInertia,
    pub gauge: DtnGauge,
}

fn square(values: Vec<f64>, n: usize) -> Result<Array2<f64>, SiError> {
    Array2::from_shape_vec((n, n), values)
        .map_err(|_| SiError::runtime("a DtN block does not have its square shape"))
}

fn rect(values: Vec<f64>, rows: usize, cols: usize) -> Result<Array2<f64>, SiError> {
    Array2::from_shape_vec((rows, cols), values)
        .map_err(|_| SiError::runtime("a DtN block does not have its shape"))
}

fn row_major(a: &Array2<f64>) -> Vec<f64> {
    a.iter().copied().collect()
}

fn symmetrized(a: &Array2<f64>) -> Array2<f64> {
    (a + &a.t()) * 0.5
}

fn frobenius(a: &Array2<f64>) -> f64 {
    if let Some(slice) = a.as_slice() {
        blue_norm2(slice)
    } else {
        let buf: Vec<f64> = a.iter().copied().collect();
        blue_norm2(&buf)
    }
}

/// Eigenvalues of a symmetric block, each certified away from zero by
/// `n ε ‖A‖_F`, the backward error of the symmetric eigensolver. Returns
/// the negative count and `ln |det|`.
fn inertia(a: &Array2<f64>, stage: DtnStage) -> Result<(usize, f64), SiError> {
    let n = a.nrows();
    if n == 0 {
        return Ok((0, 0.0));
    }
    let values = linalg::eigvalsh_values(&row_major(a), n)?;
    let margin = n as f64 * linalg::EPS * frobenius(a);
    if !margin.is_finite() {
        return Err(SiError::runtime("a DtN block is not finite"));
    }
    let mut negative = 0usize;
    let mut logs = Vec::with_capacity(n);
    for value in values {
        if !value.is_finite() {
            return Err(SiError::runtime("a DtN eigenvalue is not finite"));
        }
        if value.abs() <= margin {
            return Err(SiError::dtn(DtnRefusal::InertiaUnresolved {
                stage,
                value,
                margin,
            }));
        }
        if value < 0.0 {
            negative += 1;
        }
        logs.push(value.abs().ln());
    }
    let log_abs = exact_sum_f64(&logs);
    Ok((negative, log_abs))
}

/// `A⁻¹ B` for nonsingular `A`, by rgsaddle's dense LU, which refuses a
/// non-finite input or solution and a pivot at its relative zero tolerance.
fn solve(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let (n, nrhs) = (a.nrows(), b.ncols());
    let x = linalg::solve_columns(&row_major(a), n, &row_major(b), nrhs)?;
    rect(x, n, nrhs)
}

/// Orthonormal basis of the column span of `a` (`n × r`, full rank).
fn orthonormal(a: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let (n, r) = a.dim();
    if r == 0 {
        return Ok(Array2::zeros((n, 0)));
    }
    let (q, rank) = linalg::orthonormal_span(&row_major(a), n, r)?;
    if rank != r {
        return Err(SiError::runtime(
            "the zero modes are not independent at the matching node",
        ));
    }
    rect(q, n, r)
}

/// Orthonormal complement of the orthonormal columns `q` in `R^n`.
fn complement(q: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let (n, r) = q.dim();
    let kept = n
        .checked_sub(r)
        .ok_or_else(|| SiError::value("more zero modes than propagated directions"))?;
    let projector = Array2::<f64>::eye(n) - q.dot(&q.t());
    // The projector's spectrum is r zeros and n − r ones; the last n − r
    // eigenvectors span the complement.
    let (_, vectors) = linalg::eigh(&row_major(&symmetrized(&projector)), n)?;
    let vectors = square(vectors, n)?;
    Ok(vectors.slice(ndarray::s![.., n - kept..]).to_owned())
}

/// One element's condensed vertex matrix and its bubble block's inertia.
struct Condensed {
    /// `2 dim × 2 dim`, vertex order left, right.
    k: Array2<f64>,
    bubble_negative: usize,
    bubble_log: f64,
}

/// Lobatto shapes at the element's quadrature nodes.
struct Reference {
    degree: usize,
    weights: Vec<f64>,
    nodes: Vec<f64>,
    values: Vec<Vec<f64>>,
    derivatives: Vec<Vec<f64>>,
}

impl Reference {
    fn new(degree: usize) -> Result<Self, SiError> {
        let rule = gauss_legendre_rule(degree + 1 + EXTRA_NODES)?;
        let mut values = Vec::with_capacity(rule.nodes.len());
        let mut derivatives = Vec::with_capacity(rule.nodes.len());
        for xi in &rule.nodes {
            let shapes = lobatto_shapes_at(degree, *xi)?;
            values.push(shapes.values);
            derivatives.push(shapes.derivatives);
        }
        Ok(Self {
            degree,
            weights: rule.weights,
            nodes: rule.nodes,
            values,
            derivatives,
        })
    }

    /// Galerkin matrix of `−∂² + W` on an element of length `h`, DOF
    /// `shape * dim + axis`, condensed onto the two vertices.
    fn condensed(
        &self,
        h: f64,
        dim: usize,
        curvature: &[Array2<f64>],
    ) -> Result<Condensed, SiError> {
        let shapes = self.degree + 1;
        let n = shapes * dim;
        let mut a = Array2::<f64>::zeros((n, n));
        for (q, w) in self.weights.iter().enumerate() {
            let v = &self.values[q];
            let dv = &self.derivatives[q];
            let wq = &curvature[q];
            for i in 0..shapes {
                for j in 0..shapes {
                    let kinetic = 2.0 / h * w * dv[i] * dv[j];
                    let mass = 0.5 * h * w * v[i] * v[j];
                    for x in 0..dim {
                        a[[i * dim + x, j * dim + x]] += kinetic;
                        for y in 0..dim {
                            a[[i * dim + x, j * dim + y]] += mass * wq[[x, y]];
                        }
                    }
                }
            }
        }
        let a = symmetrized(&a);
        let hats = 2 * dim;
        let a_hh = a.slice(ndarray::s![..hats, ..hats]).to_owned();
        let a_hb = a.slice(ndarray::s![..hats, hats..]).to_owned();
        let a_bb = a.slice(ndarray::s![hats.., hats..]).to_owned();
        let (bubble_negative, bubble_log) = inertia(&a_bb, DtnStage::Bubble)?;
        let x = solve(&a_bb, &a_hb.t().to_owned())?;
        let k = symmetrized(&(a_hh - a_hb.dot(&x)));
        Ok(Condensed {
            k,
            bubble_negative,
            bubble_log,
        })
    }
}

/// The Dirichlet solution `y(t)` of `−y'' + κ y = 0`, `y(0) = 0`,
/// `y'(0) = 1`, as `y(a) y(b) / y(a + b)` (the diagonal of the Green's
/// function) and `ln y(h)`.
fn constant_green(kappa: f64, a: f64, b: f64) -> f64 {
    #[cfg(test)]
    tests::GREEN_CALLS.with(|calls| calls.set(calls.get() + 1));
    if kappa > 0.0 {
        let omega = kappa.sqrt();
        (-(-2.0 * omega * a).exp_m1()) * (-(-2.0 * omega * b).exp_m1())
            / (2.0 * omega * (-(-2.0 * omega * (a + b)).exp_m1()))
    } else if kappa < 0.0 {
        let omega = (-kappa).sqrt();
        (omega * a).sin() * (omega * b).sin() / (omega * (omega * (a + b)).sin())
    } else {
        a * b / (a + b)
    }
}

fn constant_log_dirichlet(kappa: f64, h: f64) -> Result<f64, SiError> {
    let y = if kappa > 0.0 {
        let omega = kappa.sqrt();
        return Ok(log_sinh(omega * h) - omega.ln());
    } else if kappa < 0.0 {
        let omega = (-kappa).sqrt();
        (omega * h).sin() / omega
    } else {
        h
    };
    if !(y > 0.0 && y.is_finite()) {
        return Err(SiError::dtn(DtnRefusal::InertiaUnresolved {
            stage: DtnStage::Bubble,
            value: y,
            margin: 0.0,
        }));
    }
    Ok(y.ln())
}

impl Reference {
    /// `ln det_D(−∂² + W) − ln det_D(−∂² + μ²)` on the element interior,
    /// less the Galerkin bubble term `ln det A_bb` the caller already holds.
    ///
    /// The element mean `W̄` is the intermediate reference: in its eigenbasis
    /// the bubble problem decouples into scalar `−∂² + κ_j`, whose continuum
    /// determinant and Green's function are closed form. The Galerkin ratio
    /// against `W̄` converges only like `1/p`; its first-order Fredholm
    /// term `∫ (W − W̄)_{jj} (G_j − g_j)(τ, τ) dτ` is added back, leaving a
    /// remainder quadratic in the variation of `W` across the element.
    fn bubble_reference(&self, h: f64, mu: f64, curvature: &[Array2<f64>]) -> Result<f64, SiError> {
        if !(mu.is_finite() && mu > 0.0) {
            return Err(SiError::value(
                "the bubble reference frequency must be finite and positive",
            ));
        }
        let dim = curvature
            .first()
            .ok_or_else(|| SiError::value("an element needs curvature samples"))?
            .nrows();
        let mut mean = Array2::<f64>::zeros((dim, dim));
        for (q, w) in self.weights.iter().enumerate() {
            mean = mean + &curvature[q] * (0.5 * w);
        }
        let (kappas, vectors) = linalg::eigh(&row_major(&symmetrized(&mean)), dim)?;
        let vectors = square(vectors, dim)?;
        let bubbles = self.degree - 1;
        let mut shapes = Array2::<f64>::zeros((bubbles, self.nodes.len()));
        for q in 0..self.nodes.len() {
            for i in 0..bubbles {
                shapes[[i, q]] = self.values[q][i + 2];
            }
        }
        let free_log = constant_log_dirichlet(mu * mu, h)?;
        let mut total = 0.0;
        for (j, kappa) in kappas.iter().enumerate() {
            if !kappa.is_finite() {
                return Err(SiError::runtime("a bubble curvature is not finite"));
            }
            // `constant_green` is only meaningful while `y(h) > 0`.
            let mean_log = constant_log_dirichlet(*kappa, h)?;
            let mut a0 = Array2::<f64>::zeros((bubbles, bubbles));
            for (q, w) in self.weights.iter().enumerate() {
                let (v, dv) = (&self.values[q], &self.derivatives[q]);
                for i in 0..bubbles {
                    for k in 0..bubbles {
                        a0[[i, k]] += 2.0 / h * w * dv[i + 2] * dv[k + 2]
                            + 0.5 * h * w * kappa * v[i + 2] * v[k + 2];
                    }
                }
            }
            let a0 = symmetrized(&a0);
            let (negative, galerkin_log) = inertia(&a0, DtnStage::Bubble)?;
            if negative != 0 {
                return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
                    first: negative,
                    second: 0,
                }));
            }
            let projected = solve(&a0, &shapes)?;
            let e = vectors.column(j);
            let mut tail_terms = Vec::with_capacity(self.weights.len());
            for (q, w) in self.weights.iter().enumerate() {
                let s_col: Vec<f64> = shapes.column(q).iter().copied().collect();
                let p_col: Vec<f64> = projected.column(q).iter().copied().collect();
                let galerkin = exact_dot_f64(&s_col, &p_col);
                let tau = 0.5 * (self.nodes[q] + 1.0) * h;
                let exact = constant_green(*kappa, tau, h - tau);
                let variation = e.dot(&curvature[q].dot(&e)) - kappa;
                tail_terms.push(0.5 * h * w * (exact - galerkin) * variation);
            }
            let tail = exact_sum_f64(&tail_terms);
            total += tail - galerkin_log + mean_log - free_log;
        }
        if !total.is_finite() {
            return Err(SiError::runtime("the bubble reference is not finite"));
        }
        Ok(total)
    }
}

/// Condensed blocks oriented from the outer vertex to the inner one.
struct Oriented {
    oo: Array2<f64>,
    oi: Array2<f64>,
    ii: Array2<f64>,
}

fn orient(k: &Array2<f64>, dim: usize, outer_is_left: bool) -> Oriented {
    let left = ndarray::s![..dim, ..dim];
    let cross = ndarray::s![..dim, dim..];
    let right = ndarray::s![dim.., dim..];
    if outer_is_left {
        Oriented {
            oo: k.slice(left).to_owned(),
            oi: k.slice(cross).to_owned(),
            ii: k.slice(right).to_owned(),
        }
    } else {
        Oriented {
            oo: k.slice(right).to_owned(),
            oi: k.slice(cross).t().to_owned(),
            ii: k.slice(left).to_owned(),
        }
    }
}

/// The inward sweep after each element: Dirichlet block, Neumann
/// difference and the pivots eliminated so far.
struct SweepState {
    lambda: Array2<f64>,
    delta: Array2<f64>,
    dirichlet_negative: usize,
    dirichlet_log: f64,
    neumann_negative: usize,
    neumann_log: f64,
}

fn sweep(elements: &[Oriented]) -> Result<Vec<SweepState>, SiError> {
    let mut states: Vec<SweepState> = Vec::with_capacity(elements.len());
    for element in elements {
        let state = match states.last() {
            None => {
                let (negative, log) = inertia(&element.oo, DtnStage::Pivot)?;
                let f = solve(&element.oo, &element.oi)?;
                SweepState {
                    lambda: element.ii.clone(),
                    delta: symmetrized(&(-element.oi.t().dot(&f))),
                    dirichlet_negative: 0,
                    dirichlet_log: 0.0,
                    neumann_negative: negative,
                    neumann_log: log,
                }
            }
            Some(previous) => {
                let p_d = &previous.lambda + &element.oo;
                let p_n = &p_d + &previous.delta;
                let (d_negative, d_log) = inertia(&p_d, DtnStage::Pivot)?;
                let (n_negative, n_log) = inertia(&p_n, DtnStage::Pivot)?;
                let f_d = solve(&p_d, &element.oi)?;
                let f_n = solve(&p_n, &element.oi)?;
                let lambda =
                    symmetrized(&(&element.ii - &gemm_dot2_nd(element.oi.t(), f_d.view())));
                let mid = gemm_dot2_nd(f_n.t(), previous.delta.view());
                let delta = symmetrized(&gemm_dot2_nd(mid.view(), f_d.view()));
                SweepState {
                    lambda,
                    delta,
                    dirichlet_negative: previous.dirichlet_negative + d_negative,
                    dirichlet_log: previous.dirichlet_log + d_log,
                    neumann_negative: previous.neumann_negative + n_negative,
                    neumann_log: previous.neumann_log + n_log,
                }
            }
        };
        states.push(state);
    }
    Ok(states)
}

/// Determinant pieces and inertia of both sectors at one matching vertex.
struct Matched {
    dirichlet_log: f64,
    neumann_log: f64,
    inertia: DtnInertia,
    gauge: DtnGauge,
}

/// `ln det` of a symmetric positive definite Gram matrix.
fn gram_log(a: &Array2<f64>) -> Result<f64, SiError> {
    let (negative, log) = inertia(a, DtnStage::Reference)?;
    if negative != 0 {
        return Err(SiError::runtime(
            "a zero-mode Gram matrix is not positive definite",
        ));
    }
    Ok(log)
}

struct Interface<'s> {
    left: &'s SweepState,
    right: &'s SweepState,
    tau: f64,
}

fn match_sectors(
    at: &Interface<'_>,
    modes: &DtnModes,
    dim: usize,
    dirichlet_count: usize,
    neumann_count: usize,
    dirichlet_norm: &Array2<f64>,
    neumann_norm: &Array2<f64>,
) -> Result<Matched, SiError> {
    let s_d = symmetrized(&(&at.left.lambda + &at.right.lambda));
    let delta = symmetrized(&(&at.left.delta + &at.right.delta));
    let z_d = rect(modes.dirichlet.clone(), dim, dirichlet_count)?;
    let z_n = rect(modes.neumann.clone(), dim, neumann_count)?;

    // Dirichlet: the kink is a zero mode; M_D⊥ is its complement.
    let q_d = orthonormal(&z_d)?;
    let u_d = complement(&q_d)?;
    let m_d = symmetrized(&u_d.t().dot(&s_d).dot(&u_d));
    let (d_negative, d_log) = inertia(&m_d, DtnStage::DirichletComplement)?;
    let d_ratio = gram_log(dirichlet_norm)? - gram_log(&z_d.t().dot(&z_d))?;

    // Neumann: drop the rotations, then gauge the kink against Dirichlet.
    let q_r = orthonormal(&z_n)?;
    let kink = orthonormal(&(&z_d - &q_r.dot(&q_r.t().dot(&z_d))))?;
    let mut taken = Array2::<f64>::zeros((dim, neumann_count + dirichlet_count));
    taken
        .slice_mut(ndarray::s![.., ..neumann_count])
        .assign(&q_r);
    taken
        .slice_mut(ndarray::s![.., neumann_count..])
        .assign(&kink);
    let u_n = complement(&taken)?;
    let c = symmetrized(&u_n.t().dot(&s_d).dot(&u_n));
    let gamma = symmetrized(&u_n.t().dot(&delta).dot(&u_n));
    let b = u_n.t().dot(&s_d).dot(&kink);
    let beta = u_n.t().dot(&delta).dot(&kink);
    let alpha = symmetrized(&kink.t().dot(&delta).dot(&kink));
    let a = symmetrized(&kink.t().dot(&s_d).dot(&kink));
    let m_n = symmetrized(&(&c + &gamma));
    let (n_negative, n_log) = inertia(&m_n, DtnStage::NeumannComplement)?;
    let (c_negative, _) = inertia(&c, DtnStage::DirichletComplement)?;
    if c_negative != 0 {
        return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
            first: c_negative,
            second: 0,
        }));
    }
    let m_n_beta = solve(&m_n, &beta)?;
    let m_n_b = solve(&m_n, &b)?;
    let c_b = solve(&c, &b)?;
    let terms = [
        alpha.clone(),
        -gemm_dot2_nd(beta.t(), m_n_beta.view()),
        -gemm_dot2_nd(b.t(), m_n_beta.view()),
        -gemm_dot2_nd(beta.t(), m_n_b.view()),
        gemm_dot2_nd(gemm_dot2_nd(c_b.t(), gamma.view()).view(), m_n_b.view()),
    ];
    let mut gauged = Array2::<f64>::zeros((dirichlet_count, dirichlet_count));
    let mut scale_terms = Vec::with_capacity(terms.len());
    for i in 0..dirichlet_count {
        for j in 0..dirichlet_count {
            let vals: Vec<f64> = terms.iter().map(|t| t[[i, j]]).collect();
            gauged[[i, j]] = exact_sum_f64(&vals);
        }
    }
    for term in &terms {
        scale_terms.push(frobenius(term));
    }
    let scale = exact_sum_f64(&scale_terms);
    let gauged = symmetrized(&gauged);
    let values = linalg::eigvalsh_values(&row_major(&gauged), dirichlet_count)?;
    // Each term is a product of Δ with blocks of S; relative roundoff of the
    // chain scales with the vertices it crossed, taken here as 2n ε. This is
    // a heuristic: it carries no conditioning or residual bound for the
    // solves with the pivot, C and C+Γ.
    let margin = 2.0 * (dim * (dirichlet_count + 1)) as f64 * linalg::EPS * scale;
    let mut s_negative = 0usize;
    let mut s_log = 0.0;
    for value in &values {
        if !value.is_finite() {
            return Err(SiError::runtime(
                "the gauged Schur complement is not finite",
            ));
        }
        if value.abs() <= margin {
            return Err(SiError::dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::GaugedSchur,
                value: *value,
                margin,
            }));
        }
        if *value < 0.0 {
            s_negative += 1;
        }
        s_log += value.abs().ln();
    }
    let n_ratio = if neumann_count == 0 {
        0.0
    } else {
        gram_log(neumann_norm)? - gram_log(&z_n.t().dot(&z_n))?
    };
    let dirichlet_schur = linalg::eigvalsh_values(
        &row_major(&symmetrized(&(a - b.t().dot(&c_b)))),
        dirichlet_count,
    )?;
    let d00 = |lambda: &Array2<f64>| -> f64 {
        let kink_d = q_d.column(0);
        kink_d.dot(&lambda.dot(&kink_d))
    };
    Ok(Matched {
        dirichlet_log: d_log + d_ratio,
        neumann_log: n_log + s_log + n_ratio,
        inertia: DtnInertia {
            bubble_negative: 0,
            dirichlet_pivot_negative: 0,
            neumann_pivot_negative: 0,
            dirichlet_complement_negative: d_negative,
            neumann_complement_negative: n_negative,
            gauged_schur_negative: s_negative,
            index: 0,
        },
        gauge: DtnGauge {
            tau_star: at.tau,
            d00_left: if dirichlet_count == 0 {
                0.0
            } else {
                d00(&at.left.lambda)
            },
            d00_right: if dirichlet_count == 0 {
                0.0
            } else {
                d00(&at.right.lambda)
            },
            dirichlet_schur,
            gauged_schur: values,
        },
    })
}

/// `ln sinh x` for `x > 0` without overflow, via `rgsafemath_core`.
fn log_sinh(x: f64) -> f64 {
    log_sinh_positive(x)
}

struct Mesh {
    /// Vertices `0 = τ_0 < … < τ_n = T`.
    vertices: Vec<f64>,
    /// Index of the vertex at `τ*`.
    star: usize,
}

fn mesh(tau_star: f64, half: f64, omega_max: f64) -> Result<Mesh, SiError> {
    if !(tau_star > 0.0 && tau_star < half && omega_max.is_finite() && omega_max > 0.0) {
        return Err(SiError::dtn(DtnRefusal::Mesh { tau_star, half }));
    }
    let left = (tau_star * omega_max).ceil();
    let right = ((half - tau_star) * omega_max).ceil();
    if !(left >= 1.0 && right >= 1.0 && left.is_finite() && right.is_finite()) {
        return Err(SiError::dtn(DtnRefusal::Mesh { tau_star, half }));
    }
    let (left, right) = (left as usize, right as usize);
    let capacity = left
        .checked_add(right)
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| SiError::dtn(DtnRefusal::Mesh { tau_star, half }))?;
    let mut vertices = Vec::new();
    vertices
        .try_reserve_exact(capacity)
        .map_err(|_| SiError::dtn(DtnRefusal::Mesh { tau_star, half }))?;
    for j in 0..left {
        vertices.push(tau_star * j as f64 / left as f64);
    }
    vertices.push(tau_star);
    for j in 1..right {
        vertices.push(tau_star + (half - tau_star) * j as f64 / right as f64);
    }
    vertices.push(half);
    Ok(Mesh {
        vertices,
        star: left,
    })
}

struct Level {
    /// `ln D_B + ln D_C` at the centred vertex.
    log_sum: f64,
    drift: f64,
    inertia: DtnInertia,
    gauge: DtnGauge,
    raw: f64,
}

struct Evaluator<'p, 'a, X, Z, P> {
    problem: &'p DtnProblem<'a, X, Z>,
    pes: &'p mut P,
    products: u64,
}

impl<'p, 'a, X, Z, P> Evaluator<'p, 'a, X, Z, P>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    Z: Fn(f64) -> Result<DtnModes, SiError>,
    P: Pes,
{
    /// `Eᵀ M^{-1/2} H(x(τ)) M^{-1/2} E`, one directional product per column.
    fn curvature(&mut self, tau: f64) -> Result<Array2<f64>, SiError> {
        let problem = self.problem;
        let d = problem.masses.len();
        let dim = problem.dim;
        let x = (problem.orbit_at)(tau)?;
        if x.len() != d {
            return Err(SiError::value("the orbit point does not match the masses"));
        }
        let mut w = Array2::<f64>::zeros((dim, dim));
        for column in 0..dim {
            let v: Vec<f64> = (0..d)
                .map(|a| problem.basis[a * dim + column] / problem.masses[a].sqrt())
                .collect();
            let hv = self.pes.product(&x, &v)?;
            if hv.len() != d {
                return Err(SiError::value("directional product length"));
            }
            self.products = self
                .products
                .checked_add(1)
                .ok_or_else(|| SiError::runtime("the HVP count overflowed"))?;
            for row in 0..dim {
                w[[row, column]] = hv
                    .iter()
                    .zip(problem.masses)
                    .enumerate()
                    .map(|(a, (h, m))| problem.basis[a * dim + row] * h / m.sqrt())
                    .sum();
            }
        }
        if w.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        Ok(symmetrized(&w))
    }

    fn level(&mut self, mesh: &Mesh, degree: usize) -> Result<Level, SiError> {
        let problem = self.problem;
        let dim = problem.dim;
        let half = 0.5 * problem.beta;
        let mu = problem.omega_max;
        let reference = Reference::new(degree)?;
        let free = Array2::<f64>::eye(dim) * (mu * mu);
        let count = mesh.vertices.len() - 1;
        let window = GAUGE_NEIGHBOURS;
        let mut tail = 0.0;
        let mut operator = Vec::with_capacity(count);
        let mut free_operator = Vec::with_capacity(count);
        for e in 0..count {
            let (a, b) = (mesh.vertices[e], mesh.vertices[e + 1]);
            let h = b - a;
            let mut samples = Vec::with_capacity(reference.nodes.len());
            for xi in &reference.nodes {
                samples.push(self.curvature(a + 0.5 * (xi + 1.0) * h)?);
            }
            tail += reference.bubble_reference(h, mu, &samples)?;
            operator.push(reference.condensed(h, dim, &samples)?);
            let constant = vec![free.clone(); reference.nodes.len()];
            free_operator.push(reference.condensed(h, dim, &constant)?);
        }
        let mut bubble_negative = 0usize;
        for element in &operator {
            bubble_negative += element.bubble_negative;
        }
        for element in &free_operator {
            if element.bubble_negative != 0 {
                return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
                    first: element.bubble_negative,
                    second: 0,
                }));
            }
        }
        let bubble_log: f64 = operator.iter().map(|o| o.bubble_log).sum::<f64>() + tail;
        // The left sweep runs from 0 past τ* by the window, the right one
        // from T back past τ*.
        let left_end = mesh.star + window;
        let right_end = mesh.star - window;
        let oriented = |set: &[Condensed],
                        range: std::ops::Range<usize>,
                        outer_is_left: bool|
         -> Vec<Oriented> {
            range
                .map(|e| orient(&set[e].k, dim, outer_is_left))
                .collect()
        };
        let left = sweep(&oriented(&operator, 0..left_end, true))?;
        let right = sweep(
            &oriented(&operator, right_end..count, false)
                .into_iter()
                .rev()
                .collect::<Vec<_>>(),
        )?;
        let free_left = sweep(&oriented(&free_operator, 0..left_end, true))?;
        let free_right = sweep(
            &oriented(&free_operator, right_end..count, false)
                .into_iter()
                .rev()
                .collect::<Vec<_>>(),
        )?;
        let dirichlet_norm = square(problem.dirichlet_norm.clone(), problem.dirichlet_count)?;
        let neumann_norm = square(problem.neumann_norm.clone(), problem.neumann_count)?;
        let gy_dirichlet = dim as f64 * (log_sinh(mu * half) - mu.ln());
        let gy_neumann = dim as f64 * (log_sinh(mu * half) + mu.ln());
        let free_log = problem.free as f64 * half.ln();
        let mut rows: Vec<(f64, f64, DtnInertia, DtnGauge)> = Vec::with_capacity(2 * window + 1);
        for vertex in right_end..=left_end {
            // State index k is "after k + 1 elements".
            let l = &left[vertex - 1];
            let r = &right[count - vertex - 1];
            let fl = &free_left[vertex - 1];
            let fr = &free_right[count - vertex - 1];
            let tau = mesh.vertices[vertex];
            let modes = (problem.modes_at)(tau)?;
            let matched = match_sectors(
                &Interface {
                    left: l,
                    right: r,
                    tau,
                },
                &modes,
                dim,
                problem.dirichlet_count,
                problem.neumann_count,
                &dirichlet_norm,
                &neumann_norm,
            )?;
            let s0_d = symmetrized(&(&fl.lambda + &fr.lambda));
            let s0_n = symmetrized(&(&s0_d + &(&fl.delta + &fr.delta)));
            let (f_d_neg, f_d_log) = inertia(&s0_d, DtnStage::Reference)?;
            let (f_n_neg, f_n_log) = inertia(&s0_n, DtnStage::Reference)?;
            let free_pivots = fl.dirichlet_negative
                + fr.dirichlet_negative
                + fl.neumann_negative
                + fr.neumann_negative;
            if f_d_neg + f_n_neg + free_pivots != 0 {
                return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
                    first: f_d_neg + f_n_neg + free_pivots,
                    second: 0,
                }));
            }
            let ln_b = bubble_log + l.dirichlet_log + r.dirichlet_log + matched.dirichlet_log
                - (fl.dirichlet_log + fr.dirichlet_log + f_d_log)
                + gy_dirichlet
                + free_log;
            let ln_c = bubble_log + l.neumann_log + r.neumann_log + matched.neumann_log
                - (fl.neumann_log + fr.neumann_log + f_n_log)
                + gy_neumann
                + free_log;
            let mut inertia = matched.inertia;
            inertia.bubble_negative = bubble_negative;
            inertia.dirichlet_pivot_negative = l.dirichlet_negative + r.dirichlet_negative;
            inertia.neumann_pivot_negative = l.neumann_negative + r.neumann_negative;
            inertia.index = 2 * bubble_negative
                + inertia.dirichlet_pivot_negative
                + inertia.neumann_pivot_negative
                + inertia.dirichlet_complement_negative
                + inertia.neumann_complement_negative
                + inertia.gauged_schur_negative;
            rows.push((vertex as f64, ln_b + ln_c, inertia, matched.gauge));
        }
        let centre = window;
        let (_, log_sum, inertia, gauge) = rows[centre].clone();
        let mut drift = 0.0_f64;
        for (_, value, other, _) in &rows {
            if other.index != inertia.index {
                return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
                    first: inertia.index,
                    second: other.index,
                }));
            }
            let moved = (value - log_sum).abs();
            if !moved.is_finite() {
                return Err(SiError::runtime("a DtN determinant was not finite"));
            }
            if moved > drift {
                drift = moved;
            }
        }
        let d = problem.masses.len();
        let raw = -0.5 * (d as f64 * 4.0_f64.ln() + log_sum)
            + problem.removed() as f64 * problem.beta.ln();
        Ok(Level {
            log_sum,
            drift,
            inertia,
            gauge,
            raw,
        })
    }
}

/// The Hill ratio and the Morse index of the periodic second variation.
///
/// Raises the Lobatto degree until `½ (remainder + drift) ≤ tol`, where
/// `remainder` extrapolates the change between the last two degrees as a
/// `p⁻³` tail and `drift` is the gauge spread. Both are estimates.
pub fn dtn_ratio<X, Z, P>(
    problem: &DtnProblem<'_, X, Z>,
    pes: &mut P,
    tol: f64,
) -> Result<DtnDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    Z: Fn(f64) -> Result<DtnModes, SiError>,
    P: Pes,
{
    let d = problem.masses.len();
    if problem.basis.len() != d * problem.dim || problem.dim + problem.free != d || problem.dim == 0
    {
        return Err(SiError::value(
            "the propagated basis does not fit the coordinates",
        ));
    }
    if problem.dirichlet_norm.len() != problem.dirichlet_count * problem.dirichlet_count
        || problem.neumann_norm.len() != problem.neumann_count * problem.neumann_count
        || problem.dirichlet_count + problem.neumann_count >= problem.dim
    {
        return Err(SiError::value(
            "zero-mode block shapes do not match the sector",
        ));
    }
    if problem.masses.iter().any(|m| !(m.is_finite() && *m > 0.0)) {
        return Err(SiError::value("the masses must be positive"));
    }
    if !(tol.is_finite() && tol > 0.0 && problem.beta.is_finite() && problem.beta > 0.0) {
        return Err(SiError::value(
            "the determinant needs a positive period and tolerance",
        ));
    }
    let half = 0.5 * problem.beta;
    let mesh = mesh(problem.tau_star, half, problem.omega_max)?;
    if mesh.star <= GAUGE_NEIGHBOURS || mesh.vertices.len() - 1 - mesh.star <= GAUGE_NEIGHBOURS {
        return Err(SiError::dtn(DtnRefusal::Mesh {
            tau_star: problem.tau_star,
            half,
        }));
    }
    let mut evaluator = Evaluator {
        problem,
        pes,
        products: 0,
    };
    let mut previous: Option<Level> = None;
    let mut gap = f64::INFINITY;
    let mut drift = f64::INFINITY;
    for level in 0..MAX_LEVELS {
        let degree = FIRST_DEGREE + DEGREE_STEP * level;
        let current = evaluator.level(&mesh, degree)?;
        if let Some(previous) = &previous {
            if previous.inertia.index != current.inertia.index {
                return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
                    first: previous.inertia.index,
                    second: current.inertia.index,
                }));
            }
            gap = (current.log_sum - previous.log_sum).abs();
            if !gap.is_finite() {
                return Err(SiError::runtime("a DtN determinant was not finite"));
            }
            // After the first-order tail the degree error falls like `p⁻³`;
            // the rest of that series beyond `p` is `gap · p₀³ / (p³ − p₀³)`.
            let (now, before) = (
                (degree as f64).powi(3),
                ((degree - DEGREE_STEP) as f64).powi(3),
            );
            let remainder = gap * before / (now - before);
            let estimate = 0.5 * (remainder + current.drift);
            if estimate <= tol {
                return Ok(DtnDet {
                    raw: current.raw,
                    estimate,
                    degree_gap: gap,
                    degree_remainder: remainder,
                    gauge_drift: current.drift,
                    products: evaluator.products,
                    levels: level + 1,
                    degree,
                    elements: mesh.vertices.len() - 1,
                    removed: problem.removed(),
                    inertia: current.inertia,
                    gauge: current.gauge,
                });
            }
        }
        drift = current.drift;
        previous = Some(current);
    }
    Err(SiError::dtn(DtnRefusal::NotConverged {
        levels: MAX_LEVELS,
        gap,
        drift,
        tol,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        pub(super) static GREEN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// `ln |y|` at `T` for the Dirichlet (`y(0) = 0, y'(0) = 1`) and Neumann
    /// (`y(0) = 1, y'(0) = 0`, read as `y'(T)`) solutions of `−y'' + κ y = 0`.
    fn gelfand_yaglom(kappa: f64, t: f64) -> (f64, f64) {
        let omega = kappa.abs().sqrt();
        if kappa > 0.0 {
            (
                log_sinh(omega * t) - omega.ln(),
                log_sinh(omega * t) + omega.ln(),
            )
        } else {
            (
                ((omega * t).sin() / omega).ln(),
                (omega * (omega * t).sin()).ln(),
            )
        }
    }

    /// Sweeps `[0, T]` from the left and returns `ln det_D` and `ln |det_N|`
    /// of `−∂² + κ` relative to `−∂² + μ²`, plus the Neumann negative count.
    fn panels(
        kappa: f64,
        mu: f64,
        t: f64,
        elements: usize,
        degree: usize,
    ) -> Result<(f64, f64, usize), SiError> {
        let reference = Reference::new(degree)?;
        let h = t / elements as f64;
        let samples = vec![Array2::eye(1) * kappa; reference.nodes.len()];
        let free_samples = vec![Array2::eye(1) * (mu * mu); reference.nodes.len()];
        let element = reference.condensed(h, 1, &samples)?;
        let free = reference.condensed(h, 1, &free_samples)?;
        let bubbles =
            elements as f64 * (element.bubble_log + reference.bubble_reference(h, mu, &samples)?);
        let run = |k: &Array2<f64>| sweep(&vec![orient(k, 1, true); elements]);
        let (states, free_states) = (run(&element.k)?, run(&free.k)?);
        let (last, free_last) = (&states[elements - 1], &free_states[elements - 1]);
        let neumann = &last.lambda + &last.delta;
        let free_neumann = &free_last.lambda + &free_last.delta;
        let (n_negative, n_log) = inertia(&neumann, DtnStage::Reference)?;
        let (_, f_log) = inertia(&free_neumann, DtnStage::Reference)?;
        let dirichlet = bubbles + last.dirichlet_log - free_last.dirichlet_log;
        let neumann = bubbles + last.neumann_log + n_log - free_last.neumann_log - f_log;
        Ok((dirichlet, neumann, n_negative + last.neumann_negative))
    }

    impl Clone for Oriented {
        fn clone(&self) -> Self {
            Self {
                oo: self.oo.clone(),
                oi: self.oi.clone(),
                ii: self.ii.clone(),
            }
        }
    }

    #[test]
    fn constant_curvature_panels_reproduce_gelfand_yaglom() -> Result<(), SiError> {
        let (mu, t) = (1.3, 5.0);
        for (kappa, negative) in [(0.3, 0), (-0.2, 1)] {
            let (dirichlet, neumann, found) = panels(kappa, mu, t, 7, 8)?;
            let (gy_d, gy_n) = gelfand_yaglom(kappa, t);
            let (free_d, free_n) = gelfand_yaglom(mu * mu, t);
            assert!(
                (dirichlet - (gy_d - free_d)).abs() < 1e-10,
                "κ {kappa}: {dirichlet} vs {}",
                gy_d - free_d
            );
            assert!(
                (neumann - (gy_n - free_n)).abs() < 1e-10,
                "κ {kappa}: {neumann} vs {}",
                gy_n - free_n
            );
            assert_eq!(found, negative);
        }
        Ok(())
    }

    #[test]
    fn the_constant_green_function_is_continuous_through_zero_curvature() {
        let (a, b) = (0.4, 0.7);
        let flat = constant_green(0.0, a, b);
        for kappa in [1e-9, -1e-9] {
            assert!((constant_green(kappa, a, b) - flat).abs() < 1e-9);
        }
        let omega: f64 = 2.0;
        let sinh = (omega * a).sinh() * (omega * b).sinh() / (omega * (omega * (a + b)).sinh());
        assert!((constant_green(omega * omega, a, b) - sinh).abs() < 1e-15);
    }

    #[test]
    fn the_closed_forms_and_the_dirichlet_count_follow_the_curvature_sign() -> Result<(), SiError> {
        let (a, b) = (0.3, 0.4);
        let sine = 0.6_f64.sin() * 0.8_f64.sin() / (2.0 * 1.4_f64.sin());
        assert!((constant_green(-4.0, a, b) - sine).abs() < 1e-15);
        assert!((sine - a * b / (a + b)).abs() > 1e-2);
        assert_eq!(constant_log_dirichlet(0.0, 0.7)?, 0.7_f64.ln());
        assert_eq!(constant_log_dirichlet(-1.0, 2.0)?, 2.0_f64.sin().ln());
        for (kappa, h, y) in [(-1.0, 4.0, 4.0_f64.sin()), (0.0, 0.0, 0.0)] {
            match constant_log_dirichlet(kappa, h) {
                Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                    stage: DtnStage::Bubble,
                    value,
                    margin,
                })) => {
                    assert_eq!(value, y);
                    assert_eq!(margin, 0.0);
                }
                other => panic!("κ {kappa}, h {h}: {other:?}"),
            }
        }
        // `−∂² − 4` on `[0, 5]` with Dirichlet ends has `(nπ/5)² < 4` for
        // `n = 1, 2, 3`; its elements are too short for a bubble to go negative.
        let (elements, t) = (7, 5.0);
        let reference = Reference::new(8)?;
        let samples = vec![Array2::eye(1) * -4.0; reference.nodes.len()];
        let element = reference.condensed(t / elements as f64, 1, &samples)?;
        assert_eq!(element.bubble_negative, 0);
        let states = sweep(&vec![orient(&element.k, 1, true); elements])?;
        assert_eq!(states[elements - 1].dirichlet_negative, 3);
        Ok(())
    }

    #[test]
    fn the_panel_solve_inverts_an_indefinite_block_and_refuses_a_singular_one(
    ) -> Result<(), SiError> {
        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, -3.0]).expect("shape");
        let b = Array2::from_shape_vec((2, 3), vec![1.0, 0.0, 5.0, 0.0, 1.0, -1.0]).expect("shape");
        let x = solve(&a, &b)?;
        assert_eq!(x.dim(), (2, 3));
        assert!((a.dot(&x) - &b).iter().all(|r| r.abs() < 1e-14), "{x:?}");
        let singular = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 4.0]).expect("shape");
        assert!(solve(&singular, &b).is_err());
        let nan =
            Array2::from_shape_vec((2, 2), vec![1.0, f64::NAN, f64::NAN, 1.0]).expect("shape");
        assert!(solve(&nan, &b).is_err());
        Ok(())
    }

    #[test]
    fn a_varying_curvature_bubble_converges_past_the_first_order_tail() -> Result<(), SiError> {
        let (h, mu) = (0.8, 1.5);
        let mut values = Vec::new();
        for degree in [8, 12, 16] {
            let reference = Reference::new(degree)?;
            let samples: Vec<Array2<f64>> = reference
                .nodes
                .iter()
                .map(|xi| Array2::eye(1) * (2.0 - 1.5 * (0.5 * (xi + 1.0) * h)).powi(2))
                .collect();
            let element = reference.condensed(h, 1, &samples)?;
            values.push(element.bubble_log + reference.bubble_reference(h, mu, &samples)?);
        }
        // The remainder is second order in the variation and falls like `p⁻³`:
        // `(12⁻³ − 16⁻³) / (8⁻³ − 12⁻³) ≈ 0.24`.
        let (first, second) = ((values[1] - values[0]).abs(), (values[2] - values[1]).abs());
        assert!(second < 1e-6 && second < 0.3 * first, "{values:?}");
        Ok(())
    }

    #[test]
    fn the_inertia_margin_scales_with_the_block_norm() -> Result<(), SiError> {
        let graded =
            |last: f64| Array2::from_diag(&ndarray::Array1::from_vec(vec![1e3, 1.0, 1.0, last]));
        let margin = 4.0 * linalg::EPS * (1e6_f64 + 2.0 + 9e-26).sqrt();
        assert!(3e-13 < margin && margin < 3e-12, "{margin:e}");
        match inertia(&graded(3e-13), DtnStage::Bubble) {
            Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::Bubble,
                value,
                margin: reported,
            })) => {
                assert_eq!(value, 3e-13);
                assert_eq!(reported, margin);
            }
            other => panic!("{other:?}"),
        }
        let (negative, log_abs) = inertia(&graded(-3e-12), DtnStage::Bubble)?;
        assert_eq!(negative, 1);
        assert!((log_abs - (1e3_f64.ln() + 3e-12_f64.ln())).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn unresolved_and_malformed_inputs_are_typed_refusals() {
        let singular = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1e-300]).expect("shape");
        assert!(matches!(
            inertia(&singular, DtnStage::Pivot),
            Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::Pivot,
                ..
            }))
        ));
        for (tau_star, half) in [(0.0, 2.0), (2.0, 2.0), (f64::NAN, 2.0)] {
            assert!(matches!(
                mesh(tau_star, half, 1.0),
                Err(SiError::Dtn(DtnRefusal::Mesh { .. }))
            ));
        }
        assert!(matches!(
            mesh(1.0, 2.0, 0.0),
            Err(SiError::Dtn(DtnRefusal::Mesh { .. }))
        ));
    }

    #[test]
    fn the_mesh_puts_ceil_of_tau_omega_elements_on_each_side_of_the_star() -> Result<(), SiError> {
        let Mesh { vertices, star } = mesh(1.0, 2.0, 2.5)?;
        assert_eq!(star, 3);
        assert_eq!(vertices.len(), 7);
        let expected = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0];
        for (v, e) in vertices.iter().zip(expected) {
            assert!((v - e).abs() < 1e-15, "{vertices:?}");
        }
        // τ*·ω overflows while (T/2 − τ*)·ω stays finite: the left count is
        // refused, never cast.
        assert!(((1.01e300 - 1e300) * 1e10_f64).is_finite());
        assert!(matches!(
            mesh(1e300, 1.01e300, 1e10),
            Err(SiError::Dtn(DtnRefusal::Mesh { .. }))
        ));
        assert!(matches!(
            mesh(1.0, 2.0, 1e20),
            Err(SiError::Dtn(DtnRefusal::Mesh { .. }))
        ));
        Ok(())
    }

    fn matching_state(lambda: Vec<f64>, delta: Vec<f64>) -> Result<SweepState, SiError> {
        Ok(SweepState {
            lambda: square(lambda, 4)?,
            delta: square(delta, 4)?,
            dirichlet_negative: 0,
            dirichlet_log: 0.0,
            neumann_negative: 0,
            neumann_log: 0.0,
        })
    }

    /// `vᵀ m⁻¹ v` for a symmetric 2 × 2 `m`.
    fn quad(m: [[f64; 2]; 2], v: [f64; 2]) -> f64 {
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        (m[1][1] * v[0] * v[0] - 2.0 * m[0][1] * v[0] * v[1] + m[0][0] * v[1] * v[1]) / det
    }

    #[test]
    fn the_gauged_schur_is_the_neumann_less_the_dirichlet_kink_schur() -> Result<(), SiError> {
        // Rotation e₄; the kink e₃ + e₄/2 leaves e₃ off the rotation, so the
        // Neumann complement is span{e₁, e₂}. There S_D has blocks C, b, a and
        // Δ has blocks Γ, β, α.
        let left = matching_state(
            vec![
                1.5, 0.5, 0.4, 0.0, 0.5, 2.5, -0.3, 0.0, 0.4, -0.3, 0.5, 0.0, 0.0, 0.0, 0.0, 4.5,
            ],
            vec![
                0.7, 0.2, 0.6, 0.0, 0.2, 0.9, 0.5, 0.0, 0.6, 0.5, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )?;
        let right = matching_state(
            Array2::<f64>::eye(4).iter().map(|v| 0.5 * v).collect(),
            vec![0.0; 16],
        )?;
        let modes = DtnModes {
            dirichlet: vec![0.0, 0.0, 1.0, 0.5],
            neumann: vec![0.0, 0.0, 0.0, 1.0],
        };
        let one = Array2::eye(1);
        let at = Interface {
            left: &left,
            right: &right,
            tau: 1.0,
        };
        let matched = match_sectors(&at, &modes, 4, 1, 1, &one, &one)?;
        let (c, b, a) = ([[2.0, 0.5], [0.5, 3.0]], [0.4, -0.3], 1.0);
        let m = [[2.7, 0.7], [0.7, 3.9]];
        let sigma_d = a - quad(c, b);
        let sigma_n = 1.8 - quad(m, [1.0, 0.2]);
        let gauge = &matched.gauge;
        assert!(
            (gauge.dirichlet_schur[0] - sigma_d).abs() < 1e-14,
            "{gauge:?}"
        );
        assert!(
            (gauge.gauged_schur[0] - (sigma_n - sigma_d)).abs() < 1e-14,
            "{gauge:?}"
        );
        let det_m = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let neumann = det_m.ln() + (sigma_n - sigma_d).abs().ln();
        assert!((matched.neumann_log - neumann).abs() < 1e-14);
        // `kᵀ Λ k` on the unit Dirichlet kink `(e₃ + e₄/2) / √1.25`.
        assert!((gauge.d00_left - (0.5 + 0.25 * 4.5) / 1.25).abs() < 1e-15);
        assert!((gauge.d00_right - 0.5).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn the_gauged_schur_margin_scales_with_its_terms() -> Result<(), SiError> {
        // b = 0 and α = βᵀ M⁻¹ β = 1/3 + 1/4: the gauged Schur is zero and its
        // terms sum in magnitude to 7/6.
        let alpha = 7.0 / 12.0;
        let left = matching_state(
            vec![
                2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0,
            ],
            vec![
                1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, alpha, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )?;
        let right = matching_state(vec![0.0; 16], vec![0.0; 16])?;
        let modes = DtnModes {
            dirichlet: vec![0.0, 0.0, 1.0, 0.0],
            neumann: vec![0.0, 0.0, 0.0, 1.0],
        };
        let one = Array2::eye(1);
        let at = Interface {
            left: &left,
            right: &right,
            tau: 1.0,
        };
        let expected = 2.0 * 4.0 * 2.0 * linalg::EPS * (7.0 / 6.0);
        match match_sectors(&at, &modes, 4, 1, 1, &one, &one) {
            Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::GaugedSchur,
                value,
                margin,
            })) => {
                assert!(value.abs() <= margin, "{value:e} {margin:e}");
                assert!((margin - expected).abs() < 1e-12 * expected, "{margin:e}");
            }
            Err(other) => panic!("{other:?}"),
            Ok(matched) => panic!("{:?}", matched.gauge),
        }
        Ok(())
    }

    /// `W = 3` past `τ = 1`; on `[0, 1]` a cosine dip with the same mean.
    struct Dip;

    impl Pes for Dip {
        fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let tau = x[0];
            let w = if tau < 1.0 {
                3.0 + 30.0 * (2.0 * std::f64::consts::PI * tau).cos()
            } else {
                3.0
            };
            Ok(v.iter().map(|v| w * v).collect())
        }
    }

    #[test]
    fn a_level_counts_a_negative_bubble_its_mean_curvature_misses() -> Result<(), SiError> {
        // ω_max = 1 puts unit elements on [0, 8]. The first element's mean
        // bubble, `π² + 3`, is positive; the dip takes its lowest bubble below
        // zero, and no other element has one.
        let problem = DtnProblem {
            beta: 16.0,
            masses: &[1.0],
            basis: &[1.0],
            dim: 1,
            free: 0,
            orbit_at: |tau: f64| Ok(vec![tau]),
            modes_at: |_: f64| {
                Ok(DtnModes {
                    dirichlet: Vec::new(),
                    neumann: Vec::new(),
                })
            },
            dirichlet_count: 0,
            neumann_count: 0,
            dirichlet_norm: Vec::new(),
            neumann_norm: Vec::new(),
            tau_star: 4.0,
            omega_max: 1.0,
        };
        let mesh = mesh(problem.tau_star, 0.5 * problem.beta, problem.omega_max)?;
        assert_eq!((mesh.vertices.len(), mesh.star), (9, 4));
        let mut pes = Dip;
        let mut evaluator = Evaluator {
            problem: &problem,
            pes: &mut pes,
            products: 0,
        };
        let reference = Reference::new(FIRST_DEGREE)?;
        let samples = reference
            .nodes
            .iter()
            .map(|xi| evaluator.curvature(0.5 * (xi + 1.0)))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(reference.condensed(1.0, 1, &samples)?.bubble_negative, 1);
        let level = evaluator.level(&mesh, FIRST_DEGREE)?;
        assert_eq!(level.inertia.bubble_negative, 1);
        Ok(())
    }

    /// A one-dimensional curvature `w(τ)` with no zero modes.
    struct Curvature<F>(F);

    impl<F: Fn(f64) -> f64> Pes for Curvature<F> {
        fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let w = (self.0)(x[0]);
            Ok(v.iter().map(|v| w * v).collect())
        }
    }

    type Orbit = fn(f64) -> Result<Vec<f64>, SiError>;
    type Modes = fn(f64) -> Result<DtnModes, SiError>;

    fn line_problem(beta: f64, tau_star: f64, omega_max: f64) -> DtnProblem<'static, Orbit, Modes> {
        DtnProblem {
            beta,
            masses: &[1.0],
            basis: &[1.0],
            dim: 1,
            free: 0,
            orbit_at: |tau| Ok(vec![tau]),
            modes_at: |_| {
                Ok(DtnModes {
                    dirichlet: Vec::new(),
                    neumann: Vec::new(),
                })
            },
            dirichlet_count: 0,
            neumann_count: 0,
            dirichlet_norm: Vec::new(),
            neumann_norm: Vec::new(),
            tau_star,
            omega_max,
        }
    }

    /// Negative eigenvalues of the finite-difference `−∂² + w` on `[0, t]`,
    /// Dirichlet or Neumann at both ends, by the LDLᵀ pivots of the
    /// tridiagonal matrix.
    fn sturm_count(w: impl Fn(f64) -> f64, t: f64, cells: usize, neumann: bool) -> usize {
        let h = t / cells as f64;
        let off = 1.0 / (h * h);
        let (n, at): (usize, Box<dyn Fn(usize) -> f64>) = if neumann {
            (cells, Box::new(move |i| (i as f64 + 0.5) * h))
        } else {
            (cells - 1, Box::new(move |i| (i + 1) as f64 * h))
        };
        let mut negative = 0;
        let mut pivot = 0.0;
        for i in 0..n {
            let end = neumann && (i == 0 || i == n - 1);
            let diagonal = if end { off } else { 2.0 * off } + w(at(i));
            pivot = if i == 0 {
                diagonal
            } else {
                diagonal - off * off / pivot
            };
            if pivot < 0.0 {
                negative += 1;
            }
        }
        negative
    }

    #[test]
    fn a_level_index_is_the_dirichlet_and_neumann_counts_of_the_half_period() -> Result<(), SiError>
    {
        // A well of depth 10 on one end holds one Dirichlet and one Neumann
        // mode, both found in that side's pivots; the shallow rest holds the
        // constant-like Neumann mode, which a Dirichlet node at τ* cuts, so
        // only the Neumann complement there finds it. The well sits on each
        // end in turn, so each side's pivot count enters.
        let profiles: [fn(f64) -> f64; 2] = [
            |tau| if tau < 1.0 { -10.0 } else { -0.05 },
            |tau| if tau >= 7.0 { -10.0 } else { -0.05 },
        ];
        let problem = line_problem(16.0, 4.0, 4.0);
        let mesh = mesh(problem.tau_star, 0.5 * problem.beta, problem.omega_max)?;
        for w in profiles {
            let mut pes = Curvature(w);
            let mut evaluator = Evaluator {
                problem: &problem,
                pes: &mut pes,
                products: 0,
            };
            let level = evaluator.level(&mesh, FIRST_DEGREE)?;
            let inertia = &level.inertia;
            let dirichlet = sturm_count(w, 8.0, 8000, false);
            let neumann = sturm_count(w, 8.0, 8000, true);
            assert_eq!(
                inertia.bubble_negative
                    + inertia.dirichlet_pivot_negative
                    + inertia.dirichlet_complement_negative,
                dirichlet,
                "{inertia:?}"
            );
            assert_eq!(
                inertia.bubble_negative
                    + inertia.neumann_pivot_negative
                    + inertia.neumann_complement_negative,
                neumann,
                "{inertia:?}"
            );
            assert_eq!(inertia.index, dirichlet + neumann);
            assert_eq!(
                [
                    inertia.dirichlet_pivot_negative,
                    inertia.neumann_pivot_negative,
                    inertia.neumann_complement_negative,
                ],
                [1, 1, 1]
            );
            assert!(level.drift > 0.0 && level.drift < 1e-6, "{}", level.drift);
        }
        Ok(())
    }

    struct Diagonal([f64; 3]);

    impl Pes for Diagonal {
        fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(self.0.iter().zip(v).map(|(w, v)| w * v).collect())
        }
    }

    #[test]
    fn a_level_index_counts_the_dirichlet_complement_off_the_kink() -> Result<(), SiError> {
        // Decoupled: the kink e₁ and e₃ are stiff; the rotation e₂ has
        // curvature −κ with (π/6)² < κ < (π/5)², so on every gauge row
        // τ ∈ [3, 5] each Neumann–Dirichlet half holds one mode of e₂, no
        // Dirichlet half does, and the one Dirichlet mode on [0, 8] is seen
        // only by M_D⊥, which keeps e₂.
        let problem = DtnProblem {
            beta: 16.0,
            masses: &[1.0; 3],
            basis: &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            dim: 3,
            free: 0,
            orbit_at: |tau: f64| Ok(vec![tau, 0.0, 0.0]),
            modes_at: |_: f64| {
                Ok(DtnModes {
                    dirichlet: vec![1.0, 0.0, 0.0],
                    neumann: vec![0.0, 1.0, 0.0],
                })
            },
            dirichlet_count: 1,
            neumann_count: 1,
            dirichlet_norm: vec![1.0],
            neumann_norm: vec![1.0],
            tau_star: 4.0,
            omega_max: 2.0,
        };
        let mesh = mesh(problem.tau_star, 0.5 * problem.beta, problem.omega_max)?;
        let mut pes = Diagonal([3.0, -0.33, 3.0]);
        let mut evaluator = Evaluator {
            problem: &problem,
            pes: &mut pes,
            products: 0,
        };
        let inertia = evaluator.level(&mesh, FIRST_DEGREE)?.inertia;
        let w = |_: f64| -0.33;
        assert_eq!(sturm_count(w, 8.0, 8000, false), 1);
        assert_eq!(sturm_count(w, 5.0, 5000, false), 0);
        assert_eq!(
            [
                inertia.bubble_negative,
                inertia.dirichlet_pivot_negative,
                inertia.neumann_pivot_negative,
                inertia.dirichlet_complement_negative,
                inertia.neumann_complement_negative,
            ],
            [0, 0, 2, 1, 0],
            "{inertia:?}"
        );
        assert_eq!(inertia.index, 3 + inertia.gauged_schur_negative);
        Ok(())
    }

    #[test]
    fn a_constant_curvature_hill_ratio_is_the_harmonic_one() -> Result<(), SiError> {
        let (beta, kappa) = (16.0, 3.0_f64);
        let problem = line_problem(beta, 4.0, 2.0);
        let det = dtn_ratio(&problem, &mut Curvature(|_| kappa), 1e-8)?;
        let harmonic = -(2.0 * (0.5 * beta * kappa.sqrt()).sinh()).ln();
        assert!(
            (det.raw - harmonic).abs() < 1e-8,
            "{} vs {harmonic}",
            det.raw
        );
        assert_eq!(det.degree, FIRST_DEGREE + DEGREE_STEP * (det.levels - 1));
        assert_eq!(det.inertia.index, 0);
        assert_eq!(det.elements, 16);
        let (now, before) = (
            (det.degree as f64).powi(3),
            ((det.degree - DEGREE_STEP) as f64).powi(3),
        );
        assert!(det.degree_gap > 0.0 && det.gauge_drift > 0.0);
        assert_eq!(
            det.degree_remainder,
            det.degree_gap * before / (now - before)
        );
        assert_eq!(det.estimate, 0.5 * (det.degree_remainder + det.gauge_drift));
        assert!(det.estimate <= 1e-8);
        Ok(())
    }

    #[test]
    fn dtn_ratio_refuses_malformed_problems_before_meshing() {
        // τ* = −1 makes the mesh refuse, so each value refusal below comes
        // from the shape or range check it targets.
        let ratio = |problem: &DtnProblem<'_, Orbit, Modes>, tol: f64| {
            dtn_ratio(problem, &mut Curvature(|_| 1.0), tol)
        };
        let base = || line_problem(16.0, -1.0, 2.0);
        assert!(matches!(
            ratio(&base(), 1e-8),
            Err(SiError::Dtn(DtnRefusal::Mesh { .. }))
        ));
        let mut cases: Vec<(DtnProblem<'_, Orbit, Modes>, f64)> = Vec::new();
        for (masses, basis, dim, free) in [
            (&[1.0, 1.0][..], &[1.0][..], 1, 1),
            (&[1.0][..], &[1.0][..], 1, 1),
            (&[1.0][..], &[][..], 0, 1),
        ] {
            cases.push((
                DtnProblem {
                    masses,
                    basis,
                    dim,
                    free,
                    ..base()
                },
                1e-8,
            ));
        }
        let wide =
            |dirichlet_count, neumann_count, dirichlet_norm: Vec<f64>, neumann_norm| DtnProblem {
                masses: &[1.0, 1.0],
                basis: &[1.0, 0.0, 0.0, 1.0],
                dim: 2,
                dirichlet_count,
                neumann_count,
                dirichlet_norm,
                neumann_norm,
                ..base()
            };
        cases.push((wide(1, 0, Vec::new(), Vec::new()), 1e-8));
        cases.push((wide(0, 1, Vec::new(), Vec::new()), 1e-8));
        cases.push((wide(1, 1, vec![1.0], vec![1.0]), 1e-8));
        let four = DtnProblem {
            masses: &[1.0, 1.0, 1.0, 1.0],
            basis: &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            dim: 4,
            dirichlet_count: 2,
            dirichlet_norm: vec![1.0],
            ..base()
        };
        cases.push((four, 1e-8));
        static MASSES: [[f64; 1]; 4] = [[0.0], [-1.0], [f64::INFINITY], [f64::NAN]];
        for masses in &MASSES {
            cases.push((DtnProblem { masses, ..base() }, 1e-8));
        }
        for tol in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            cases.push((base(), tol));
        }
        for beta in [0.0, -16.0, f64::INFINITY, f64::NAN] {
            cases.push((DtnProblem { beta, ..base() }, 1e-8));
        }
        for (i, (problem, tol)) in cases.iter().enumerate() {
            assert!(
                matches!(ratio(problem, *tol), Err(SiError::Value(_))),
                "case {i}"
            );
        }
        // Too few elements on either side of τ* for the gauge window.
        for tau_star in [2.0, 6.0] {
            let problem = line_problem(16.0, tau_star, 1.0);
            assert!(matches!(
                ratio(&problem, 1e-8),
                Err(SiError::Dtn(DtnRefusal::Mesh { .. }))
            ));
        }
    }

    #[test]
    fn bubble_reference_fails_closed_on_a_bad_frequency() -> Result<(), SiError> {
        let reference = Reference::new(6)?;
        let samples = vec![Array2::eye(1) * 0.3; reference.nodes.len()];
        for mu in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            assert!(matches!(
                reference.bubble_reference(0.5, mu, &samples),
                Err(SiError::Value(_))
            ));
        }
        assert!(reference.bubble_reference(0.5, 1.0, &samples)?.is_finite());
        Ok(())
    }

    #[test]
    fn bubble_reference_refuses_a_nonpositive_dirichlet_end_before_the_green() -> Result<(), SiError>
    {
        let (h, degree) = (0.5, 6);
        let reference = Reference::new(degree)?;
        // `ω h` just past `π` keeps the Galerkin bubble positive while `y(h) < 0`;
        // `1.5 π` also makes the Galerkin bubble indefinite.
        for turns in [1.0 + 1e-9, 1.5] {
            let omega: f64 = turns * std::f64::consts::PI / h;
            let kappa = -omega * omega;
            let y = (omega * h).sin() / omega;
            assert!(y <= 0.0, "y {y}");
            let samples = vec![Array2::eye(1) * kappa; reference.nodes.len()];
            GREEN_CALLS.with(|calls| calls.set(0));
            match reference.bubble_reference(h, 1.0, &samples) {
                Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                    stage: DtnStage::Bubble,
                    value,
                    margin,
                })) => {
                    assert!(
                        value <= 0.0 && (value - y).abs() <= 1e-6 * y.abs(),
                        "{value} {y}"
                    );
                    assert_eq!(margin, 0.0);
                }
                other => panic!("ω h / π {turns}: {other:?}"),
            }
            assert_eq!(GREEN_CALLS.with(|calls| calls.get()), 0, "ω h / π {turns}");
        }
        let samples = vec![Array2::eye(1) * 0.3; reference.nodes.len()];
        GREEN_CALLS.with(|calls| calls.set(0));
        reference.bubble_reference(h, 1.0, &samples)?;
        assert_eq!(GREEN_CALLS.with(|calls| calls.get()), reference.nodes.len());
        Ok(())
    }
}
