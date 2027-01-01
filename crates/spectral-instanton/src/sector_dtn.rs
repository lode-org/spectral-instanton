//! Hill ratio and Morse index from a spectral-element Dirichlet-to-Neumann
//! reduction of the two half-period panels `[0, τ*]` and `[τ*, T]`, `T = β/2`.
//!
//! As in [`crate::sector_det`], the even orbit splits the periodic
//! fluctuation operator `L = −∂²_τ + Ŵ(τ)` into a Dirichlet (odd) and a
//! Neumann (even) sector on `[0, T]`. Each panel is a chain of Lobatto
//! elements of length `h ≤ 1/ω_max`, condensed onto its vertices and swept
//! from its outer end, `0` or `T`, to the matching vertex `τ*`. The module
//! `dtn_chain` has that reduction. It leaves the Dirichlet block `Λ_D` and
//! the difference `Δ = Λ_N − Λ_D`, a product with its own exponent.
//!
//! # Matching
//!
//! The sectors meet as `S_D = Λ_D^L + Λ_D^R` and `S_N = S_D + Δ`,
//! `Δ = Δ^L + Δ^R`. `S_D` vanishes on the kink `ψ = M^{1/2} ẋ(τ*)` by time
//! translation, `S_N` on the molecule's rotations `R`. Let `k` be the unit
//! kink off `R` and `U` an orthonormal basis of the rest. The complements
//! `M_D⊥ = [U R]ᵀ S_D [U R]` and `M_N⊥ = Uᵀ S_N U` are nonsingular. The kink
//! cleared of its coupling to them is
//!
//! ```text
//! V_D = k − [U R] M_D⊥⁻¹ [U R]ᵀ S_D k,    V_N = k − U M_N⊥⁻¹ Uᵀ S_N k,
//! ```
//!
//! and the Schur complements onto it are `Σ_D = kᵀ S_D V_D` and
//! `Σ_N = kᵀ S_N V_N`. In the continuum `Σ_D = 0`. On the grid and on an orbit
//! converged to a finite residual it is the gauge drift, many orders larger
//! than the instanton's negative eigenvalue below the crossover. The gauged
//! Neumann Schur complement
//!
//! ```text
//! Σ_N − Σ_D = V_Dᵀ Δ V_N
//! ```
//!
//! does not contain it and stands in for `Σ_N`. Its sign is the instanton's
//! negative direction. It falls like `exp(−βω/2)`, so it is evaluated at the
//! outer ends, where `Δ` is still of order one, with the exponents of `V_D`
//! and `V_N` kept apart.
//!
//! # Determinants
//!
//! With `K_oi` the coupling of an element's two vertices and `P` the pivots of
//! both sweeps, the Gelfand–Yaglom determinants of the sectors are
//!
//! ```text
//! D_B = Π|det P_D| / Π|det K_oi| · |det M_D⊥| · det N_D / det G_D,
//! D_C = Π|det P_N| / Π|det K_oi| · |det M_N⊥| · |det(Σ_N − Σ_D)| · det N_N / det G_N.
//! ```
//!
//! `N = ∫₀ᵀ ΨᵀΨ` is the norm of a sector's zero modes and `G` the Gram matrix
//! of their values at `τ*`, for the kink of its part off `R`. In the product
//! `D_B D_C` the pivots and couplings of a panel are `1 / |det Δ|` of that panel.
//! No reference operator enters, and no determinant of the eliminated bubbles,
//! whose Galerkin value converges only algebraically in the degree.
//!
//! # Error bar
//!
//! [`DtnDet::raw`] is `−½ ln D_B D_C` plus constants, so its bar
//! [`DtnDet::estimate`] is half the sum of five bounds on the error of
//! `ln D_B D_C`. Two of them use its response to a change `δW` of the curvature,
//! `∫ tr(Γ δW) ≤ ∫ ‖Γ‖_F ‖δW‖_F`, with `Γ` the sum of the sectors' Green
//! functions at equal times. At `τ*` that is `S_D⁻¹ + S_N⁻¹`. The bar takes
//! `g = ‖M_D⊥⁻¹‖_F + ‖M_N⊥⁻¹‖_F` for the whole path and adds for each sector the
//! time `‖G^{-1/2} N G^{-1/2}‖_F` that its zero modes last.
//!
//! - The degree. With exact integrals the condensed matrices converge
//!   monotonically: exponentially for an analytic curvature, like `p⁻³` with a
//!   jump inside an element. If the relative error of a factor of `D_B D_C`
//!   falls by `r` from one degree to the next, a change `g` of its logarithm
//!   leaves at most `−ln(1 − (eᵍ − 1) r/(1 − r))`, which is `g r/(1 − r)` for a
//!   small one. From `g = ln 1/r` on nothing is bounded: the coupling across an
//!   element many decay lengths long is exponentially small, the polynomials
//!   give far more, and the logarithms of two degrees lie closer to each other
//!   than to their limit. The bar adds these bounds over the pivots, the
//!   couplings and the matching blocks. The change of `ln D_B D_C` bounds
//!   nothing by itself, because the couplings divide: on an element of more than
//!   `p²` decay lengths the pivots fall like `p⁻²` and the coupling like `p⁻³`,
//!   and the product of both sectors can lose every power of `p`. The slowest
//!   fall is `(p + 1)⁻²`, that of the Neumann pivot behind such an element; `r`
//!   is its ratio or `1/2`, whichever is larger. `Σ_N − Σ_D` is a quotient of
//!   that kind too, but on a kink that couples to no other direction its error
//!   only cancels errors of pivots and couplings that are counted already.
//! - The samples. The error of a quadrature across a kink changes sign with
//!   the degree, so two degrees can agree by accident. The bar is `g` times the
//!   curvature that the samples of each element leave unresolved.
//! - The gauge. The largest change when `τ*` moves to a neighbouring vertex.
//! - The zero modes. `LΨ = 0` holds on an orbit. On a path that misses it by
//!   `δx` the curvature is off by `δW` and a mode `ψ + δψ` leaves `r = L(ψ + δψ)`,
//!   with `ψ·δW ψ = ψ·r − (ψ·δψ′ − ψ′·δψ)′`. So `P(τ) = ∫₀^τ Ψᵀ(LΨ)` shows how far
//!   the curvature is off along the modes, on average by `ε = ‖N^{-1/2} P N^{-1/2}‖_F`.
//!   `P(T) = Ψᵀ S_D Ψ` misses what is even about the kink and cancels, so `ε` is
//!   the largest value over the vertices, or what `‖S_D ψ‖` and `‖S_N R‖` stand
//!   for if that is larger. The bar is `g T ε`: the modes' own part of `g` takes
//!   the `ε` of their sector, since `Γ` varies slowly along a mode, and the rest
//!   the larger one. The errors also tilt `V_D` and `V_N` into the complements,
//!   where `Δ` can be exponentially larger than on the kink. The bar adds what
//!   that makes of `Σ_N − Σ_D`.
//! - Roundoff. The running error analysis of `dtn_chain`, carried through the
//!   matching.
//!
//! The bar is not an enclosure: each of the first four bounds assumes the
//! convergence or the uniformity it states. An error of the path that leaves
//! its velocity and its rotations zero modes is not seen here.
//!
//! The degree is raised until the bar is within the tolerance. Three of its
//! parts need not fall with the degree and have their own refusals:
//! [`DtnRefusal::ZeroModeResidual`] once the `ε` have stopped falling,
//! [`DtnRefusal::CurvatureUnresolved`] and [`DtnRefusal::Roundoff`].
//!
//! # Inertia
//!
//! By Haynsworth's inertia additivity the negative inertia of a sector is the
//! sum over its bubble blocks, its pivots and its matching block. The bubble,
//! pivot and complement counts reduce the assembled Galerkin matrices. The
//! kink count does not: it is the inertia of `Σ_N − Σ_D`, which stands in for
//! the assembled Neumann Schur complement. [`DtnInertia::index`] is therefore
//! the inertia of the gauge-corrected operator, and the continuum index only
//! while `Σ_D` is gauge and discretisation drift. The margins that resolve
//! each eigenvalue's sign are first-order error bounds, not interval
//! certificates.
//!
//! `ω_max` should bound the curvature over the whole orbit; an element of
//! length `h ≤ 1/ω_max` is then at most one decay length long. The caller
//! supplies it; [`crate::cold`] reads it off the saddle and the two turning
//! points. A lower value costs accuracy, which the bar shows, not correctness:
//! every bubble block is inertia-counted.
//!
//! References:
//! - Gel'fand and Yaglom, J. Math. Phys. 1, 48 (1960),
//!   doi:10.1063/1.1703636.
//! - Forman, Invent. Math. 88, 447 (1987), doi:10.1007/BF01391828.
//! - Burghelea, Friedlander and Kappeler, J. Funct. Anal. 107, 34 (1992),
//!   doi:10.1016/0022-1236(92)90099-5 (gluing through the boundary map).
//! - Haynsworth, Linear Algebra Appl. 1, 73 (1968),
//!   doi:10.1016/0024-3795(68)90050-5 (inertia of a Schur complement).

use ndarray::{concatenate, Array2, Axis};
use rgsafemath_core::{blue_norm2, exact_sum_f64, expm1_certified, gamma};

use crate::dtn_chain::{
    condense, frobenius, rect, resolve, row_major, row_sum, shifted, square, sweep, symmetrized,
    Chain, ChainState, Element, Ends, LobattoRef, Resolved, Share,
};
use crate::error::{DtnRefusal, DtnStage, SiError};
use crate::linalg;
use crate::outward::{add_up, div_up, mul_up, neg_ln_one_minus_up, sub_down};
use crate::pes::Pes;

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
    /// `ψᵀ Λ_D^L ψ` and `ψᵀ Λ_D^R ψ` on the unit kink; zero in the continuum
    /// at a centred `τ*`, and their sum is zero at any `τ*`.
    pub d00_left: f64,
    pub d00_right: f64,
    /// `‖S_D ψ‖_F` on the orthonormalised Dirichlet zero modes.
    pub dirichlet_residual: f64,
    /// `‖S_N R‖_F` on the orthonormalised Neumann zero modes.
    pub neumann_residual: f64,
    /// Mean curvature error `ε` along the Dirichlet zero modes, read off what
    /// they leave of their equation.
    pub dirichlet_curvature_error: f64,
    /// The same along the Neumann zero modes.
    pub neumann_curvature_error: f64,
    /// Eigenvalues of the Dirichlet Schur complement on the kink, `Σ_D`.
    pub dirichlet_schur: Vec<f64>,
    /// `ln |det(Σ_N − Σ_D)|` of the gauged Neumann Schur complement, whose
    /// value leaves binary64 below `βω ≈ 1420`; zero without a Dirichlet zero
    /// mode. Its sign is [`DtnInertia::gauged_schur_negative`].
    pub gauged_schur_ln: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DtnDet {
    /// The Hill ratio of [`crate::hill::hill_log_ratio`].
    pub raw: f64,
    /// Bar of the error in `raw`: half the sum of the five bounds below, which
    /// are for `ln D_B D_C`. Not an enclosure; see the module notes.
    pub estimate: f64,
    /// Change of the logarithms of the factors of `D_B D_C` between the last two
    /// degrees, added without their signs.
    pub degree_gap: f64,
    /// Bound of their change past the last degree, added in the same way.
    pub degree_remainder: f64,
    /// Change that the curvature between the samples can make.
    pub sampling_remainder: f64,
    /// Largest `|ln D_B D_C|` change when the matching vertex moves by up
    /// to `GAUGE_NEIGHBOURS` elements.
    pub gauge_drift: f64,
    /// Change that the curvature errors of the zero modes stand for.
    pub zero_mode_remainder: f64,
    /// Roundoff of the arithmetic that follows the curvature samples.
    pub roundoff: f64,
    pub products: u64,
    pub levels: usize,
    pub degree: usize,
    pub elements: usize,
    /// Zero modes removed from the ratio, `DtnProblem::removed`.
    pub removed: usize,
    pub inertia: DtnInertia,
    pub gauge: DtnGauge,
}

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

/// The columns of `a`, then those of `b`.
fn beside(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    concatenate(Axis(1), &[a.view(), b.view()])
        .map_err(|_| SiError::runtime("the matching columns differ in length"))
}

/// The block `QᵀSQ` of a matching matrix `S` on orthonormal columns `Q`.
struct Projected<'q> {
    columns: &'q Array2<f64>,
    block: Resolved,
    /// Bound of the spectral norm of the roundoff in `QᵀS` and in a solve.
    roundoff: f64,
    /// Bound of the roundoff in `ln |det QᵀSQ|`.
    log_error: f64,
    /// `(QᵀSQ)⁻¹`, and a bound of its spectral norm.
    inverse: Array2<f64>,
    inverse_norm: f64,
}

impl<'q> Projected<'q> {
    /// `majorant` bounds the roundoff in `s`.
    fn new(
        columns: &'q Array2<f64>,
        s: &Array2<f64>,
        majorant: &Array2<f64>,
        stage: DtnStage,
    ) -> Result<Self, SiError> {
        let dim = s.nrows();
        let block = resolve(&symmetrized(&columns.t().dot(s).dot(columns)), stage)?;
        // `‖|Q|‖₂² ≤ ‖Q‖_F² ≤ dim` for the products with `Q`.
        let local = gamma(2 * dim + 2) * dim as f64 * row_sum(s) + block.backward_error();
        let entering = shifted(symmetrized(&columns.t().dot(majorant).dot(columns)), local);
        let (log_error, inverse_norm) = block.sensitivity(&entering)?;
        let inverse = block.solve(&Array2::eye(columns.ncols()))?;
        Ok(Self {
            columns,
            block,
            roundoff: row_sum(majorant) + local,
            log_error,
            inverse,
            inverse_norm,
        })
    }

    /// `v − Q (QᵀSQ)⁻¹ QᵀS v`: `S` maps it off the columns.
    fn clear(&self, s: &Array2<f64>, v: &Array2<f64>) -> Result<Array2<f64>, SiError> {
        let coupling = self.columns.t().dot(&s.dot(v));
        Ok(v - &self.columns.dot(&self.block.solve(&coupling)?))
    }

    /// Bound of the relative error of [`Self::clear`] on a unit column.
    fn clear_error(&self) -> f64 {
        let dim = self.columns.nrows();
        self.inverse_norm * self.roundoff + gamma(dim + 2) * dim as f64
    }

    /// `Q (QᵀSQ)⁻¹`. A change `E` of `S` moves the result `v` of
    /// [`Self::clear`] by minus this times `QᵀE v`, to first order.
    fn pull(&self) -> Array2<f64> {
        self.columns.dot(&self.inverse)
    }

    /// The largest change of `ln |det QᵀSQ|`, to first order, that an `E` of
    /// `QᵀSQ` makes with `E_ij / √(sizes[i] sizes[j])` of unit Frobenius norm.
    fn response(&self, sizes: &[f64]) -> f64 {
        self.inverse
            .indexed_iter()
            .map(|((i, j), v)| sizes[i] * sizes[j] * v * v)
            .sum::<f64>()
            .sqrt()
    }
}

/// `ln det` of a Gram matrix of zero modes and its error, from a bound of the
/// roundoff in the matrix.
fn gram_log(gram: &Array2<f64>, roundoff: f64) -> Result<(f64, f64), SiError> {
    if gram.is_empty() {
        return Ok((0.0, 0.0));
    }
    let resolved = resolve(gram, DtnStage::ZeroModeNorm)?;
    if resolved.negative != 0 {
        return Err(SiError::runtime(
            "a zero-mode Gram matrix is not positive definite",
        ));
    }
    let size = roundoff + resolved.backward_error();
    let (log_error, _) = resolved.sensitivity(&(Array2::eye(gram.nrows()) * size))?;
    Ok((resolved.log_abs, log_error))
}

/// `C⁻ᵀ` of a Gram matrix `C Cᵀ` of zero modes: the modes times it are
/// orthonormal.
fn whitening(gram: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let n = gram.nrows();
    let factor = linalg::factor_spd(&row_major(gram), n).map_err(SiError::Spd)?;
    let eye = Array2::<f64>::eye(n);
    let half =
        linalg::half_solve_spd_columns(&factor, &row_major(&eye), n).map_err(SiError::Spd)?;
    Ok(rect(half, n, n)?.reversed_axes())
}

/// `‖A^{-1/2} B A^{-1/2}‖_F` with `white` the [`whitening`] of `A`.
fn relative(b: &Array2<f64>, white: &Array2<f64>) -> f64 {
    frobenius(&white.t().dot(b).dot(white))
}

/// Mean curvature error along the zero modes of one sector: the largest
/// `‖N^{-1/2} P N^{-1/2}‖_F` of the integrals `P = ∫₀^τ Ψᵀ(LΨ)` that end at a
/// vertex. `modes` holds `Ψ` at every vertex.
///
/// The slopes of the condensed solution through `Ψ` jump at a vertex by the
/// integral of `LΨ` against the shape of that vertex. The jumps up to a vertex
/// therefore add up to `P` with a part of the element past it. Where an outer end
/// holds a mode or its slope at zero, nothing is added.
fn path_error(
    elements: &[Element],
    modes: &[Array2<f64>],
    norm: &Array2<f64>,
) -> Result<f64, SiError> {
    let white = whitening(norm)?;
    let mut partial = Array2::<f64>::zeros(norm.raw_dim());
    let mut largest = 0.0_f64;
    let mut jump = Array2::<f64>::zeros(modes[0].raw_dim());
    let mut add = |at: &Array2<f64>, jump: &Array2<f64>| {
        partial += &at.t().dot(jump);
        largest = largest.max(relative(&partial, &white));
    };
    for (element, ends) in elements.iter().zip(modes.windows(2)) {
        let [left, right] = element.slopes(&ends[0], &ends[1]);
        add(&ends[0], &(jump + left));
        jump = right;
    }
    add(&modes[elements.len()], &jump);
    if largest.is_finite() {
        Ok(largest)
    } else {
        Err(SiError::runtime("a zero mode is not finite on the mesh"))
    }
}

/// What the zero modes of one sector show at the matching vertex.
struct Reading {
    /// `‖G^{-1/2} N G^{-1/2}‖_F`, the time that they last.
    duration: f64,
    /// Mean curvature error along them.
    curvature_error: f64,
}

impl Reading {
    /// From the Gram matrix of the modes there, their norm, the `residual` they
    /// leave in the matching block and the error found on the whole path.
    fn new(
        gram: &Array2<f64>,
        norm: &Array2<f64>,
        residual: f64,
        path: f64,
    ) -> Result<Self, SiError> {
        Ok(Self {
            duration: relative(norm, &whitening(gram)?),
            curvature_error: path.max(residual * relative(gram, &whitening(norm)?)),
        })
    }

    /// Change of the matching block that the error stands for.
    fn change(&self) -> f64 {
        self.curvature_error * self.duration
    }
}

/// Inertia and `ln |det|` of the gauged Schur complement `Σ_N − Σ_D`.
///
/// Row and column `i` are scaled by `exp(−scales[i])`, with twice that the
/// exponent of the larger panel's diagonal entry. The congruence keeps the
/// inertia.
#[derive(Default)]
struct Gauged {
    negative: usize,
    log_abs: f64,
    scales: Vec<f64>,
    /// Eigenvalues of the scaled matrix, and a bound of its roundoff.
    eigenvalues: Vec<f64>,
    margin: f64,
    /// Bound of the roundoff in `log_abs`.
    log_error: f64,
}

impl Gauged {
    /// Bound of the change of `ln |det|` when the scaled matrix moves by
    /// `distance` in norm; infinite where that hides a sign.
    fn log_change(&self, distance: f64) -> f64 {
        self.further_log_change(0.0, distance)
    }

    /// Bound of what the last `distance` of a move adds to that change, after
    /// the matrix has moved by `before`. It is `−ln(1 − distance/(|λ| − before))`
    /// for each eigenvalue, without the difference of two bounds.
    fn further_log_change(&self, before: f64, distance: f64) -> f64 {
        let change = |eigenvalue: &f64| {
            let room = sub_down(eigenvalue.abs(), before);
            if room <= 0.0 {
                return f64::INFINITY;
            }
            let part = div_up(distance, room);
            if part < 1.0 {
                neg_ln_one_minus_up(part)
            } else {
                f64::INFINITY
            }
        };
        self.eigenvalues.iter().map(change).fold(0.0, add_up)
    }
}

/// Adds the panels' parts of `Σ_N − Σ_D`.
fn gauged_schur(shares: &[Share; 2]) -> Result<Gauged, SiError> {
    let modes = shares[0].left.len();
    let scales: Vec<f64> = (0..modes)
        .map(|i| {
            shares
                .iter()
                .map(|share| 0.5 * (share.left[i] + share.right[i]))
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let mut value = Array2::<f64>::zeros((modes, modes));
    let mut error = Array2::<f64>::zeros((modes, modes));
    for share in shares {
        for ((i, j), unit) in share.unit.indexed_iter() {
            let exponents = [share.left[i], share.right[j], -scales[i], -scales[j]];
            let exponent = exact_sum_f64(&exponents);
            let rounding = exponents.iter().map(|v| v.abs()).sum::<f64>() + 2.0;
            let own = share.error[[i, j]] + unit.abs() * linalg::EPS * rounding;
            value[[i, j]] += unit * rgsafemath_core::exp_certified(exponent);
            // A bound past binary64 stays infinite beside a panel that vanishes.
            error[[i, j]] +=
                rgsafemath_core::exp_certified(rgsafemath_core::ln_certified(own) + exponent);
        }
    }
    let value = symmetrized(&value);
    let margin = frobenius(&error) + modes as f64 * linalg::EPS * frobenius(&value);
    let eigenvalues = linalg::eigvalsh_values(&row_major(&value), modes)?;
    let mut negative = 0;
    let mut logs: Vec<f64> = scales.iter().flat_map(|t| [*t, *t]).collect();
    for eigenvalue in &eigenvalues {
        if !eigenvalue.is_finite() || margin.is_nan() {
            return Err(SiError::runtime(
                "the gauged Schur complement is not finite",
            ));
        }
        if eigenvalue.abs() <= margin {
            return Err(SiError::dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::GaugedSchur,
                value: *eigenvalue,
                margin,
            }));
        }
        if *eigenvalue < 0.0 {
            negative += 1;
        }
        logs.push(rgsafemath_core::ln_certified(eigenvalue.abs()));
    }
    let mut gauged = Gauged {
        negative,
        log_abs: exact_sum_f64(&logs),
        scales,
        eigenvalues,
        margin,
        log_error: linalg::EPS * logs.iter().map(|v| v.abs()).sum::<f64>(),
    };
    gauged.log_error += gauged.log_change(margin);
    Ok(gauged)
}

/// How far the scaled `Σ_N − Σ_D` moves when `S_D` and `S_N` change by
/// `distance` in norm, through `V_D` and `V_N`.
///
/// With `B = Q (QᵀSQ)⁻¹` the columns move by `−B_D g` and `−B_N h`, `|g|` and
/// `|h|` at most `distance` times the longer of the two columns, and `V_DᵀΔV_N`
/// by
///
/// ```text
/// −gᵀ (B_DᵀΔV_N) − (V_DᵀΔB_N) h + gᵀ (B_DᵀΔB_N) h.
/// ```
///
/// A direction that `Δ` does not couple to the kink enters by the last term
/// alone, however much larger `Δ` is there. In the continuum `V_D` is a kink
/// and `V_N` the same less its rotations, so what an inexact orbit changes is
/// bounded with the sum of the changes that both kinds of modes show.
fn tilt(
    shares: &[Share; 2],
    states: [&ChainState; 2],
    columns: &Ends<Array2<f64>>,
    pulls: &Ends<Array2<f64>>,
    distance: f64,
    scales: &[f64],
) -> f64 {
    let log_lengths = |a: &Array2<f64>| -> Vec<f64> {
        a.columns()
            .into_iter()
            .map(|column| rgsafemath_core::ln_certified(blue_norm2(&column.to_vec())))
            .collect()
    };
    let moves: Vec<f64> = log_lengths(&columns.dirichlet)
        .iter()
        .zip(log_lengths(&columns.neumann))
        .map(|(dirichlet, neumann)| {
            rgsafemath_core::ln_certified(distance) + dirichlet.max(neumann)
        })
        .collect();
    let mut change = Array2::<f64>::zeros((moves.len(), moves.len()));
    for (share, state) in shares.iter().zip(states) {
        let Ends { dirichlet, neumann } = &share.images;
        let onto_neumann = log_lengths(&pulls.dirichlet.t().dot(&neumann.unit));
        let onto_dirichlet = log_lengths(&pulls.neumann.t().dot(&dirichlet.unit));
        let between = pulls.dirichlet.t().dot(&state.delta.unit);
        let between = rgsafemath_core::ln_certified(frobenius(&between.dot(&pulls.neumann)))
            + state.delta.log_scale;
        for ((i, j), change) in change.indexed_iter_mut() {
            for log in [
                moves[i] + onto_neumann[j] + neumann.logs[j],
                moves[j] + onto_dirichlet[i] + dirichlet.logs[i],
                moves[i] + moves[j] + between,
            ] {
                *change += rgsafemath_core::exp_certified(log - scales[i] - scales[j]);
            }
        }
    }
    frobenius(&change)
}

/// Both panels and the zero modes at their common vertex.
struct Interface<'c> {
    /// Each chain with the index of its state there.
    sides: [(&'c Chain, usize); 2],
    tau: f64,
    /// Values of each sector's modes, `dim × count`.
    modes: Ends<&'c Array2<f64>>,
}

/// Determinant pieces and inertia of both sectors at one matching vertex.
struct Matched {
    dirichlet_log: f64,
    neumann_log: f64,
    /// `ln |det|` of `M_D⊥`, `M_N⊥` and `Σ_N − Σ_D`, what of both logarithms
    /// depends on the degree.
    log_factors: [f64; 3],
    /// Bound of the roundoff in the sum of both.
    roundoff: f64,
    /// Change of that sum per unit of curvature and of time.
    response: f64,
    /// Change of that sum per unit of time from the curvature errors of the zero
    /// modes.
    disturbance: f64,
    /// Change of `ln |det(Σ_N − Σ_D)|` that those errors make through `V_D` and
    /// `V_N`; infinite where they hide its sign.
    tilt: f64,
    dirichlet_complement_negative: usize,
    neumann_complement_negative: usize,
    gauged_schur_negative: usize,
    gauge: DtnGauge,
}

/// `norms` holds `∫₀ᵀ ΨᵀΨ dτ` of the zero modes of each sector and `path` the
/// curvature errors that they show on the whole path.
fn match_sectors(
    at: &Interface<'_>,
    norms: &Ends<Array2<f64>>,
    path: &Ends<f64>,
) -> Result<Matched, SiError> {
    let [left, right] = at.sides.map(|(chain, last)| &chain.states[last]);
    let s_d = symmetrized(&(&left.lambda + &right.lambda));
    let s_n = symmetrized(&(&s_d + &(left.delta.value() + right.delta.value())));
    let (z_d, z_n) = (at.modes.dirichlet, at.modes.neumann);
    let dim = s_d.nrows();

    let rotations = orthonormal(z_n)?;
    let off_rotations = z_d - &rotations.dot(&rotations.t().dot(z_d));
    let kink = orthonormal(&off_rotations)?;
    let taken = beside(&kink, &rotations)?;
    let rest = complement(&taken)?;
    let off_kink = beside(&rest, &rotations)?;
    let frame = beside(&rest, &taken)?;
    let defect = frobenius(&(frame.t().dot(&frame) - Array2::<f64>::eye(dim)));

    let d = Projected::new(
        &off_kink,
        &s_d,
        &(&left.majorant.dirichlet + &right.majorant.dirichlet),
        DtnStage::DirichletComplement,
    )?;
    let n = Projected::new(
        &rest,
        &s_n,
        &(&left.majorant.neumann + &right.majorant.neumann),
        DtnStage::NeumannComplement,
    )?;

    let unit_kink = orthonormal(z_d)?;
    let dirichlet_residual = frobenius(&s_d.dot(&unit_kink));
    let neumann_residual = frobenius(&s_n.dot(&rotations));
    let gram_n = z_n.t().dot(z_n);
    let on_kink = Reading::new(
        &z_d.t().dot(z_d),
        &norms.dirichlet,
        dirichlet_residual,
        path.dirichlet,
    )?;
    let on_rotations = Reading::new(&gram_n, &norms.neumann, neumann_residual, path.neumann)?;

    let columns = Ends {
        dirichlet: d.clear(&s_d, &kink)?,
        neumann: n.clear(&s_n, &kink)?,
    };
    let mut gauged = Gauged::default();
    let mut moved = 0.0;
    if kink.ncols() > 0 {
        let start = Ends {
            dirichlet: d.clear_error(),
            neumann: n.clear_error(),
        };
        let [(outer_left, l), (outer_right, r)] = at.sides;
        let shares = [
            outer_left.share(l, &columns, &start)?,
            outer_right.share(r, &columns, &start)?,
        ];
        gauged = gauged_schur(&shares)?;
        let pulls = Ends {
            dirichlet: d.pull(),
            neumann: n.pull(),
        };
        moved = tilt(
            &shares,
            [left, right],
            &columns,
            &pulls,
            on_kink.change() + on_rotations.change(),
            &gauged.scales,
        );
    }

    // `off_kink` and `rest` begin with the same columns, and `off_kink` ends
    // with the rotations.
    let mut sizes = vec![1.0; off_kink.ncols()];
    let response =
        d.response(&sizes) + n.response(&sizes) + on_kink.duration + on_rotations.duration;
    let (others, own) = sizes.split_at_mut(rest.ncols());
    others.fill(on_kink.curvature_error.max(on_rotations.curvature_error));
    own.fill(on_rotations.curvature_error);
    let disturbance =
        d.response(&sizes) + n.response(&sizes) + on_kink.change() + on_rotations.change();

    // A Gram matrix is off by the products and, for the kink, by its projection.
    let rounding = |from: &Array2<f64>| gamma(4 * dim + 4) * dim as f64 * frobenius(from).powi(2);
    let (n_d, n_d_error) = gram_log(&norms.dirichlet, 0.0)?;
    let (n_n, n_n_error) = gram_log(&norms.neumann, 0.0)?;
    let (g_d, g_d_error) = gram_log(&off_rotations.t().dot(&off_rotations), rounding(z_d))?;
    let (g_n, g_n_error) = gram_log(&gram_n, rounding(z_n))?;

    let sigma_d = symmetrized(&kink.t().dot(&s_d).dot(&columns.dirichlet));
    let d00 = |lambda: &Array2<f64>| match unit_kink.columns().into_iter().next() {
        Some(kink) => kink.dot(&lambda.dot(&kink)),
        None => 0.0,
    };
    Ok(Matched {
        dirichlet_log: exact_sum_f64(&[d.block.log_abs, n_d, -g_d]),
        neumann_log: exact_sum_f64(&[n.block.log_abs, gauged.log_abs, n_n, -g_n]),
        log_factors: [d.block.log_abs, n.block.log_abs, gauged.log_abs],
        // Each sector's frame enters its determinant squared.
        roundoff: [
            d.log_error,
            n.log_error,
            gauged.log_error,
            n_d_error,
            n_n_error,
            g_d_error,
            g_n_error,
            2.0 * (dim as f64).sqrt() * defect,
        ]
        .iter()
        .sum(),
        response,
        disturbance,
        tilt: gauged.further_log_change(gauged.margin, moved),
        dirichlet_complement_negative: d.block.negative,
        neumann_complement_negative: n.block.negative,
        gauged_schur_negative: gauged.negative,
        gauge: DtnGauge {
            tau_star: at.tau,
            d00_left: d00(&left.lambda),
            d00_right: d00(&right.lambda),
            dirichlet_residual,
            neumann_residual,
            dirichlet_curvature_error: on_kink.curvature_error,
            neumann_curvature_error: on_rotations.curvature_error,
            dirichlet_schur: linalg::eigvalsh_values(&row_major(&sigma_d), kink.ncols())?,
            gauged_schur_ln: gauged.log_abs,
        },
    })
}

struct Mesh {
    /// Vertices `0 = τ_0 < … < τ_n = T`.
    vertices: Vec<f64>,
    /// Index of the vertex at `τ*`, which has room for the gauge window on both
    /// sides.
    star: usize,
}

fn mesh(tau_star: f64, half: f64, omega_max: f64) -> Result<Mesh, SiError> {
    if !(tau_star > 0.0 && tau_star < half && omega_max.is_finite() && omega_max > 0.0) {
        return Err(SiError::dtn(DtnRefusal::Mesh { tau_star, half }));
    }
    let left = (tau_star * omega_max).ceil();
    let right = ((half - tau_star) * omega_max).ceil();
    let window = GAUGE_NEIGHBOURS as f64;
    if !(left > window && right > window && left.is_finite() && right.is_finite()) {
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
    raw: f64,
    /// The logarithms of the factors of `D_B D_C` that depend on the degree, at
    /// the centred vertex and in the same order at every degree.
    log_factors: Vec<f64>,
    drift: f64,
    sampling: f64,
    zero_mode: f64,
    roundoff: f64,
    inertia: DtnInertia,
    gauge: DtnGauge,
}

impl Level {
    /// Largest curvature error of the zero modes.
    fn curvature_error(&self) -> f64 {
        self.gauge
            .dirichlet_curvature_error
            .max(self.gauge.neumann_curvature_error)
    }
}

struct Evaluator<'p, 'a, X, Z, P> {
    problem: &'p DtnProblem<'a, X, Z>,
    pes: &'p mut P,
    products: u64,
    mesh: Mesh,
    /// The zero modes at every vertex.
    modes: Ends<Vec<Array2<f64>>>,
    /// `∫₀ᵀ ΨᵀΨ dτ` of the modes.
    norms: Ends<Array2<f64>>,
}

impl<'p, 'a, X, Z, P> Evaluator<'p, 'a, X, Z, P>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    Z: Fn(f64) -> Result<DtnModes, SiError>,
    P: Pes,
{
    fn new(problem: &'p DtnProblem<'a, X, Z>, pes: &'p mut P) -> Result<Self, SiError> {
        let (kinks, rotations) = (problem.dirichlet_count, problem.neumann_count);
        let mesh = mesh(problem.tau_star, 0.5 * problem.beta, problem.omega_max)?;
        let mut modes = Ends::<Vec<_>>::default();
        for tau in &mesh.vertices {
            let at = (problem.modes_at)(*tau)?;
            modes
                .dirichlet
                .push(rect(at.dirichlet, problem.dim, kinks)?);
            modes
                .neumann
                .push(rect(at.neumann, problem.dim, rotations)?);
        }
        let norms = Ends {
            dirichlet: square(problem.dirichlet_norm.clone(), kinks)?,
            neumann: square(problem.neumann_norm.clone(), rotations)?,
        };
        Ok(Self {
            problem,
            pes,
            products: 0,
            mesh,
            modes,
            norms,
        })
    }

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
        let directions: Vec<Vec<f64>> = (0..dim)
            .map(|column| {
                (0..d)
                    .map(|a| problem.basis[a * dim + column] / problem.masses[a].sqrt())
                    .collect()
            })
            .collect();
        let pairs = directions.iter().map(|v| (x.clone(), v.clone()));
        self.pes.expect_products(&mut { pairs });
        for (column, v) in directions.iter().enumerate() {
            let hv = self.pes.product(&x, v)?;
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

    fn level(&mut self, degree: usize) -> Result<Level, SiError> {
        let problem = self.problem;
        let reference = LobattoRef::new(degree, EXTRA_NODES)?;
        let count = self.mesh.vertices.len() - 1;
        let mut elements = Vec::with_capacity(count);
        for e in 0..count {
            let start = self.mesh.vertices[e];
            let h = self.mesh.vertices[e + 1] - start;
            let samples = reference
                .nodes
                .iter()
                .map(|xi| self.curvature(start + 0.5 * (xi + 1.0) * h))
                .collect::<Result<Vec<_>, _>>()?;
            elements.push(condense(&reference, h, problem.dim, &samples)?);
        }
        let (mesh, modes, norms) = (&self.mesh, &self.modes, &self.norms);
        let path = Ends {
            dirichlet: path_error(&elements, &modes.dirichlet, &norms.dirichlet)?,
            neumann: path_error(&elements, &modes.neumann, &norms.neumann)?,
        };
        // Each sweep runs past `τ*` by the gauge window.
        let (first, last) = (mesh.star - GAUGE_NEIGHBOURS, mesh.star + GAUGE_NEIGHBOURS);
        let left: Vec<_> = elements[..last].iter().map(|e| e.link(true)).collect();
        let right: Vec<_> = elements[first..]
            .iter()
            .rev()
            .map(|e| e.link(false))
            .collect();
        let (left, right) = (sweep(&left)?, sweep(&right)?);
        let free = 2.0 * problem.free as f64 * rgsafemath_core::ln_certified(0.5 * problem.beta);
        let bubble_negative = elements.iter().map(|e| e.bubble_negative).sum::<usize>();
        let unresolved = elements.iter().map(|e| e.unresolved).sum::<f64>();

        // State `k` of a chain is the one after `k + 1` elements.
        let sides = |vertex: usize| [(&left, vertex - 1), (&right, count - vertex - 1)];
        let mut rows = Vec::with_capacity(last - first + 1);
        for vertex in first..=last {
            let at = Interface {
                sides: sides(vertex),
                tau: mesh.vertices[vertex],
                modes: Ends {
                    dirichlet: &modes.dirichlet[vertex],
                    neumann: &modes.neumann[vertex],
                },
            };
            let matched = match_sectors(&at, norms, &path)?;
            let mut terms = vec![free, matched.dirichlet_log, matched.neumann_log];
            let mut roundoff = matched.roundoff;
            let mut pivots = Ends {
                dirichlet: 0,
                neumann: 0,
            };
            for (chain, last) in at.sides {
                let (log_delta, error) = chain.log_abs_det_delta(last);
                terms.push(-log_delta);
                roundoff += error;
                let negative = &chain.states[last].negative;
                pivots.dirichlet += negative.dirichlet;
                pivots.neumann += negative.neumann;
            }
            roundoff += linalg::EPS * terms.iter().map(|term| term.abs()).sum::<f64>();
            let inertia = DtnInertia {
                bubble_negative,
                dirichlet_pivot_negative: pivots.dirichlet,
                neumann_pivot_negative: pivots.neumann,
                dirichlet_complement_negative: matched.dirichlet_complement_negative,
                neumann_complement_negative: matched.neumann_complement_negative,
                gauged_schur_negative: matched.gauged_schur_negative,
                index: 2 * bubble_negative
                    + pivots.dirichlet
                    + pivots.neumann
                    + matched.dirichlet_complement_negative
                    + matched.neumann_complement_negative
                    + matched.gauged_schur_negative,
            };
            rows.push((exact_sum_f64(&terms), roundoff, inertia, matched));
        }
        let index = rows[GAUGE_NEIGHBOURS].2.index;
        let centre = rows[GAUGE_NEIGHBOURS].0;
        let mut drift = 0.0_f64;
        for (log_sum, _, inertia, _) in &rows {
            if inertia.index != index {
                return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
                    first: index,
                    second: inertia.index,
                }));
            }
            let moved = (log_sum - centre).abs();
            if !moved.is_finite() {
                return Err(SiError::runtime("a DtN determinant was not finite"));
            }
            drift = drift.max(moved);
        }
        let (log_sum, roundoff, inertia, matched) = rows.swap_remove(GAUGE_NEIGHBOURS);
        let mut log_factors = matched.log_factors.to_vec();
        for (chain, last) in sides(mesh.star) {
            log_factors.extend(chain.log_factors(last));
        }
        let terms = [
            -0.5 * problem.masses.len() as f64 * rgsafemath_core::ln_certified(4.0_f64),
            -0.5 * log_sum,
            problem.removed() as f64 * rgsafemath_core::ln_certified(problem.beta),
        ];
        let rounding = 2.0 * linalg::EPS * terms.iter().map(|term| term.abs()).sum::<f64>();
        Ok(Level {
            raw: exact_sum_f64(&terms),
            log_factors,
            drift,
            sampling: matched.response * unresolved,
            zero_mode: 0.5 * problem.beta * matched.disturbance + matched.tilt,
            roundoff: roundoff + 2.0 * rounding,
            inertia,
            gauge: matched.gauge,
        })
    }
}

/// Bound of the error left at `degree` in the logarithm of one factor that
/// changed by `gap` since the degree before, infinite where that change bounds
/// nothing; see the module notes.
fn degree_remainder(gap: f64, degree: usize) -> f64 {
    let now = ((degree + 1) as f64).powi(2);
    let before = ((degree + 1 - DEGREE_STEP) as f64).powi(2);
    let growth = if gap == 0.0 {
        0.0
    } else {
        expm1_certified(gap).next_up()
    };
    let part = mul_up(div_up(before, now - before).max(1.0), growth);
    if part < 1.0 {
        neg_ln_one_minus_up(part)
    } else {
        f64::INFINITY
    }
}

/// The Hill ratio and the Morse index of the periodic second variation.
///
/// Raises the Lobatto degree until the bar [`DtnDet::estimate`] is within
/// `tol`.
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
    let mut evaluator = Evaluator::new(problem, pes)?;
    let mut previous: Option<Level> = None;
    let (mut gap, mut drift, mut sampling) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    for level in 0..MAX_LEVELS {
        let degree = FIRST_DEGREE + DEGREE_STEP * level;
        let current = evaluator.level(degree)?;
        // A higher degree only adds operations.
        if 0.5 * current.roundoff > tol {
            return Err(SiError::dtn(DtnRefusal::Roundoff {
                bound: 0.5 * current.roundoff,
                tol,
            }));
        }
        if let Some(previous) = &previous {
            if previous.inertia.index != current.inertia.index {
                return Err(SiError::dtn(DtnRefusal::InertiaDisagrees {
                    first: previous.inertia.index,
                    second: current.inertia.index,
                }));
            }
            let changes: Vec<f64> = current
                .log_factors
                .iter()
                .zip(&previous.log_factors)
                .map(|(now, before)| (now - before).abs())
                .collect();
            gap = changes.iter().sum();
            if !gap.is_finite() {
                return Err(SiError::runtime("a DtN determinant was not finite"));
            }
            let remainder = changes
                .iter()
                .map(|change| degree_remainder(*change, degree))
                .sum::<f64>();
            let estimate = 0.5
                * (remainder
                    + current.sampling
                    + current.drift
                    + current.zero_mode
                    + current.roundoff);
            if estimate <= tol {
                return Ok(DtnDet {
                    raw: current.raw,
                    estimate,
                    degree_gap: gap,
                    degree_remainder: remainder,
                    sampling_remainder: current.sampling,
                    gauge_drift: current.drift,
                    zero_mode_remainder: current.zero_mode,
                    roundoff: current.roundoff,
                    products: evaluator.products,
                    levels: level + 1,
                    degree,
                    elements: evaluator.mesh.vertices.len() - 1,
                    removed: problem.removed(),
                    inertia: current.inertia,
                    gauge: current.gauge,
                });
            }
            // What the degree still changes falls by far more than a half.
            if 0.5 * current.zero_mode > tol
                && current.curvature_error() > 0.5 * previous.curvature_error()
            {
                return Err(SiError::dtn(DtnRefusal::ZeroModeResidual {
                    dirichlet: current.gauge.dirichlet_curvature_error,
                    neumann: current.gauge.neumann_curvature_error,
                    remainder: 0.5 * current.zero_mode,
                    tol,
                }));
            }
        }
        (drift, sampling) = (current.drift, current.sampling);
        previous = Some(current);
    }
    if 0.5 * sampling > tol {
        return Err(SiError::dtn(DtnRefusal::CurvatureUnresolved {
            remainder: 0.5 * sampling,
            tol,
        }));
    }
    Err(SiError::dtn(DtnRefusal::NotConverged {
        levels: MAX_LEVELS,
        gap,
        drift,
        tol,
    }))
}

#[cfg(test)]
mod closed_forms;

#[cfg(test)]
mod tests {
    use std::f64::consts::{LN_2, PI};

    use super::*;
    use crate::dtn_chain::Link;

    #[test]
    fn the_logarithm_bounds_are_not_below_their_exact_values() {
        // The smallest binary64 at or above each logarithm, from mpmath.
        for (distance, exact) in [
            (1.017e-6, 1.017_000_517_144_850_7e-6),
            (0.2, 0.223_143_551_314_209_8),
            (0.45, 0.597_837_000_755_620_5),
        ] {
            let gauged = Gauged {
                eigenvalues: vec![-1.0],
                ..Gauged::default()
            };
            let bound = gauged.log_change(distance);
            assert!(bound >= exact, "{distance}: {bound:e} is below {exact:e}");
            assert!(bound <= exact * (1.0 + 1e-15), "{distance}: {bound:e}");
        }
        // A further move by 1e-9 from 0.2, and one where 0.2 hides the sign.
        let mut gauged = Gauged {
            eigenvalues: vec![-1.0],
            ..Gauged::default()
        };
        let bound = gauged.further_log_change(0.2, 1e-9);
        let exact = 1.2500000007812502e-09;
        assert!(
            bound >= exact && bound <= exact * (1.0 + 1e-15),
            "{bound:e}"
        );
        assert_eq!(gauged.further_log_change(0.2, 0.0), 0.0);
        gauged.eigenvalues = vec![0.2];
        assert_eq!(gauged.further_log_change(0.2, 1e-9), f64::INFINITY);
        assert_eq!(degree_remainder(0.0, 12), 0.0);
        for (gap, exact) in [
            (0.001, 0.001001001001084585),
            (0.05, 0.052632186488979014),
            (0.1, 0.11112254886128287),
        ] {
            let bound = degree_remainder(gap, 12);
            assert!(bound >= exact, "{gap}: {bound:e} is below {exact:e}");
            assert!(bound <= exact * (1.0 + 2e-15), "{gap}: {bound:e}");
        }
    }

    #[test]
    fn the_degree_remainder_bounds_what_a_slow_enough_fall_leaves() {
        for degree in [12, 16, 20] {
            let (now, before) = ((degree + 1) as f64, (degree + 1 - DEGREE_STEP) as f64);
            let mut falls: Vec<f64> = [2.0, 3.0, 7.5].map(|s| (before / now).powf(s)).to_vec();
            falls.extend([0.5, 0.1, -0.5, -0.9, 0.0]);
            for fall in falls {
                // The relative error of a factor at the lower degree, and
                // `fall` times that at the higher one.
                for error in [1e-9, 0.2, 1.0, 1e3, -0.2, -0.9] {
                    let left = fall * error;
                    if left <= -1.0 {
                        continue;
                    }
                    let gap = (f64::ln_1p(error) - left.ln_1p()).abs();
                    let remainder = degree_remainder(gap, degree);
                    // The roundoff of the change counts `1 + left` times.
                    let roundoff = 1e-14 * (1.0 + left.abs());
                    assert!(
                        remainder >= left.ln_1p().abs() * (1.0 - roundoff),
                        "degree {degree} fall {fall} error {error}: {remainder}"
                    );
                }
            }
            assert!(degree_remainder(0.1, degree) < 0.9);
            assert_eq!(degree_remainder(1.0, degree), f64::INFINITY);
        }
    }

    #[test]
    fn pivots_and_couplings_are_bounded_by_their_own_change_at_any_length() -> Result<(), SiError> {
        // One element of unit length and constant curvature. Its diagonal entry
        // `φ coth φ` is the first Neumann pivot, `φ tanh φ` its part of the next
        // one, and `φ / sinh φ` its coupling. Returns the logarithms and a bound
        // of their roundoff.
        let factors = |degree: usize, phase: f64| -> Result<[(f64, f64); 3], SiError> {
            let reference = LobattoRef::new(degree, EXTRA_NODES)?;
            let samples = vec![Array2::from_elem((1, 1), phase * phase); reference.nodes.len()];
            let element = condense(&reference, 1.0, 1, &samples)?;
            let (own, coupling) = (element.matrix[[0, 0]], -element.matrix[[0, 1]]);
            let behind = (own - coupling) * ((own + coupling) / own);
            let relative = |value: f64, share: f64| (value.ln(), share * element.roundoff / value);
            Ok([
                relative(own, 1.0),
                relative(behind, 4.0),
                relative(coupling, 1.0),
            ])
        };
        let mut largest = [0.0_f64; 3];
        for step in 0..=100 {
            let phase = 10.0_f64.powf(0.05 * f64::from(step));
            let far = (-2.0 * phase).exp();
            let coth = far.ln_1p() - (-far).ln_1p();
            let exact = [coth, -coth, LN_2 - phase - (-far).ln_1p()].map(|log| log + phase.ln());
            let mut before = factors(FIRST_DEGREE, phase)?;
            for degree in [12, 16, 20] {
                let now = factors(degree, phase)?;
                for kind in 0..3 {
                    let roundoff = now[kind].1 + before[kind].1;
                    let (error, gap) = (now[kind].0 - exact[kind], before[kind].0 - now[kind].0);
                    let name = format!("factor {kind} of {phase} decay lengths, degree {degree}");
                    assert!(
                        error >= -roundoff && gap >= -roundoff,
                        "{name}: {error:e} {gap:e}"
                    );
                    let bound = degree_remainder(gap + roundoff, degree) + roundoff;
                    assert!(error <= bound, "{name}: {error:e} {bound:e}");
                    if bound.is_finite() {
                        largest[kind] = largest[kind].max(error);
                    }
                }
                before = now;
            }
        }
        // The bound of a pivot is finite far beyond `p²` decay lengths, that of a
        // coupling as long as two degrees nearly resolve it.
        assert!(
            largest[0] > 2.0 && largest[1] > 3.0 && largest[2] > 1e-6,
            "{largest:?}"
        );
        Ok(())
    }

    #[test]
    fn a_time_outside_the_half_period_or_a_bad_frequency_has_no_mesh() {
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

    /// A panel of one link with `Λ_D = lambda` and `Δ = −rootᵀ root`.
    fn panel(lambda: Array2<f64>, root: Array2<f64>) -> Result<Chain, SiError> {
        sweep(&[Link {
            oo: Array2::eye(4),
            oi: root,
            ii: lambda,
            coupling_log: 0.0,
            coupling_error: 0.0,
            roundoff: 0.0,
        }])
    }

    /// The minor of some rows and columns, by expansion.
    fn minor(a: &Array2<f64>, rows: &[usize], columns: &[usize]) -> f64 {
        let Some((row, rest)) = rows.split_first() else {
            return 1.0;
        };
        let mut sum = 0.0;
        for (skip, column) in columns.iter().enumerate() {
            let sign = if skip % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign * a[[*row, *column]] * minor(a, rest, &without(columns, skip));
        }
        sum
    }

    fn without(at: &[usize], skip: usize) -> Vec<usize> {
        let mut kept = at.to_vec();
        kept.remove(skip);
        kept
    }

    #[test]
    fn the_matching_blocks_are_those_of_the_assembled_sectors() -> Result<(), SiError> {
        // The rotation is e₄, and the kink e₃ + e₄/2 leaves e₃ off it. S_N
        // vanishes on e₄, which S_D couples to every other direction.
        let roots = [
            [
                0.7, 0.2, 0.6, 0.3, 0.1, 0.9, -0.5, 0.2, 0.0, 0.3, 0.8, -0.4, 0.2, 0.0, 0.1, 0.6,
            ],
            [
                0.5, -0.1, 0.2, 0.1, 0.3, 0.4, 0.1, -0.2, 0.0, 0.2, 0.3, 0.3, 0.1, 0.1, 0.0, 0.5,
            ],
        ]
        .map(|root| Array2::from_shape_fn((4, 4), |(i, j)| root[4 * i + j]));
        let delta = -(roots[0].t().dot(&roots[0]) + roots[1].t().dot(&roots[1]));
        let block = [[4.0, 0.5, 0.4], [0.5, 5.0, -0.3], [0.4, -0.3, 1.0]];
        let s_d = Array2::from_shape_fn((4, 4), |(i, j)| {
            if i < 3 && j < 3 {
                block[i][j]
            } else {
                -delta[[i, j]]
            }
        });
        let s_n = &s_d + &delta;
        let half = Array2::<f64>::eye(4) * 0.5;
        let [first, second] = roots;
        let (left, right) = (panel(&s_d - &half, first)?, panel(half, second)?);
        let norms = Ends {
            dirichlet: Array2::from_elem((1, 1), 2.5),
            neumann: Array2::from_elem((1, 1), 4.0),
        };
        let matched = |kink: [f64; 4], rotation: [f64; 4], path: f64| {
            let column = |v: [f64; 4]| Array2::from_shape_fn((4, 1), |(row, _)| v[row]);
            let at = Interface {
                sides: [(&left, 0), (&right, 0)],
                tau: 1.0,
                modes: Ends {
                    dirichlet: &column(kink),
                    neumann: &column(rotation),
                },
            };
            let path = Ends {
                dirichlet: path,
                neumann: 0.0,
            };
            match_sectors(&at, &norms, &path)
        };
        let (kink, rotation) = ([0.0, 0.0, 1.0, 0.5], [0.0, 0.0, 0.0, 3.0]);
        let found = matched(kink, rotation, 0.0)?;
        let (all, off_kink, rest) = ([0, 1, 2, 3], [0, 1, 3], [0, 1]);
        let principal = |a: &Array2<f64>, at: &[usize]| minor(a, at, at);
        let sigma_d = principal(&s_d, &all) / principal(&s_d, &off_kink);
        let sigma_n = principal(&s_n, &all[..3]) / principal(&s_n, &rest);
        let gauge = &found.gauge;
        assert!((gauge.dirichlet_schur[0] - sigma_d).abs() < 1e-14);
        assert!(sigma_n < sigma_d);
        let schur = (sigma_d - sigma_n).ln();
        assert!((gauge.gauged_schur_ln - schur).abs() < 1e-13);
        assert_eq!(
            [
                found.dirichlet_complement_negative,
                found.neumann_complement_negative,
                found.gauged_schur_negative
            ],
            [0, 0, 1]
        );
        let dirichlet = principal(&s_d, &off_kink).ln() + 2.5_f64.ln();
        let neumann = principal(&s_n, &rest).ln() + schur + 4.0_f64.ln() - 9.0_f64.ln();
        assert!((found.dirichlet_log - dirichlet).abs() < 1e-13);
        assert!((found.neumann_log - neumann).abs() < 1e-13);
        assert!(found.roundoff < 1e-11, "{:e}", found.roundoff);
        // The unit kink is `(e₃ + e₄/2) / √1.25`.
        let unit = [0.0, 0.0, 1.0, 0.5].map(|v| v / 1.25_f64.sqrt());
        let moved: Vec<f64> = s_d
            .outer_iter()
            .map(|row| row.iter().zip(unit).map(|(a, v)| a * v).sum())
            .collect();
        let along: f64 = moved.iter().zip(unit).map(|(a, v)| a * v).sum();
        let norm = moved.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((gauge.d00_right - 0.5).abs() < 1e-15);
        assert!((gauge.d00_left - (along - 0.5)).abs() < 1e-14);
        assert!((gauge.dirichlet_residual - norm).abs() < 1e-14);
        assert!(gauge.neumann_residual < 1e-15);
        // The kink's norm 5/2 over its square 5/4 at the match is the time 2 that
        // it lasts, the rotation's is 4/9. With the norms of the inverse
        // complements they are the response to a curvature.
        let inverse = |a: &Array2<f64>, at: &[usize], kept: usize| -> f64 {
            let mut sum = 0.0;
            for i in 0..kept {
                for j in 0..kept {
                    sum += minor(a, &without(at, i), &without(at, j)).powi(2);
                }
            }
            sum.sqrt() / principal(a, at)
        };
        let others = inverse(&s_n, &rest, 2);
        let response = inverse(&s_d, &off_kink, 3) + others + 2.0 + 4.0 / 9.0;
        assert!((found.response - response).abs() < 1e-13);
        // This kink is no zero mode. Its residual stands for half its size of
        // curvature, on it and on `e₁` and `e₂` but not on the rotation.
        let on_kink = gauge.dirichlet_curvature_error;
        assert!((on_kink - 0.5 * norm).abs() < 1e-14);
        assert!(gauge.neumann_curvature_error < 1e-15);
        let disturbed = inverse(&s_d, &off_kink, 2) + others + 2.0;
        assert!((found.disturbance - on_kink * disturbed).abs() < 1e-13);
        assert!(found.tilt > 0.0);
        // An error on the way to the match takes the place of a smaller one there.
        let hidden = matched(kink, rotation, 7.0)?;
        assert_eq!(hidden.gauge.dirichlet_curvature_error, 7.0);
        assert!((hidden.disturbance - 7.0 * disturbed).abs() < 1e-11);
        assert!(hidden.tilt > found.tilt);

        // `e₄ + e₂/2` is no rotation: its residual counts on its own part and,
        // larger than the kink's, on the rest.
        let leaned = matched([0.0, 0.0, 1.0, 0.0], [0.0, 1.5, 0.0, 3.0], 0.0)?;
        let on_kink = leaned.gauge.dirichlet_residual / 2.5;
        let on_rotation = leaned.gauge.neumann_residual * 11.25 / 4.0;
        assert!(on_rotation > 2.0 * on_kink && on_kink > 0.1);
        let disturbance = on_rotation * (leaned.response - 2.5) + on_kink * 2.5;
        assert!((leaned.disturbance - disturbance).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn a_path_error_is_the_curvature_error_and_does_not_cancel_at_the_match() -> Result<(), SiError>
    {
        // Two modes `sin πτ/T` of the curvature `−(π/T)²`, in units that make
        // their norm a full matrix, and a curvature that is off.
        let (half, count) = (3.0, 60);
        let h = half / count as f64;
        let units = Array2::from_shape_fn((2, 2), |(i, j)| [[2.0, 0.3], [-0.5, 1.5]][i][j]);
        let modes: Vec<Array2<f64>> = (0..=count)
            .map(|v| &units * (PI * v as f64 / count as f64).sin())
            .collect();
        let norm = units.t().dot(&units) * (0.5 * half);
        let reference = LobattoRef::new(8, EXTRA_NODES)?;
        // The error, and what the roundoff of the elements can make of it: at
        // each vertex two of them act on three values of the modes, whose
        // squares add up to `2/h` over the mesh once their norm is one.
        let found = |off: &dyn Fn(f64) -> [f64; 2]| -> Result<(f64, f64), SiError> {
            let elements = (0..count)
                .map(|e| {
                    let samples: Vec<_> = reference
                        .nodes
                        .iter()
                        .map(|xi| {
                            let off = off((e as f64 + 0.5 * (xi + 1.0)) * h);
                            shifted(
                                Array2::from_diag(&ndarray::arr1(&off)),
                                -(PI / half).powi(2),
                            )
                        })
                        .collect();
                    condense(&reference, h, 2, &samples)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let roundoff = elements.iter().map(|e| e.roundoff).fold(0.0, f64::max);
            Ok((path_error(&elements, &modes, &norm)?, 6.0 * roundoff / h))
        };
        let (none, floor) = found(&|_| [0.0, 0.0])?;
        assert!(none <= floor && floor < 1e-10, "{none:e} {floor:e}");
        // The same everywhere: `P(T)` is the error times the norm.
        let size = 1e-6;
        // The modes are not the solutions of the curvature that is off, which
        // changes the error by its square.
        let bound = floor + 10.0 * size * size;
        assert!((found(&|_| [size, 0.0])?.0 - size).abs() < bound);
        let both = 5.0_f64.sqrt() * size;
        assert!((found(&|_| [size, 2.0 * size])?.0 - both).abs() < bound);
        // Of opposite signs on the two halves: `P(T) = 0`, and `P(T/2)` is half
        // the value above up to a part of one element.
        let (odd, _) = found(&|tau| [if tau < 0.5 * half { size } else { -size }, 0.0])?;
        assert!(
            odd <= 0.5 * size && odd > (0.5 - 2.0 / count as f64) * size,
            "{odd:e}"
        );
        Ok(())
    }

    #[test]
    fn a_tilt_covers_every_change_of_the_matching_blocks_and_no_more() -> Result<(), SiError> {
        // The softest direction carries the largest Δ: `e₄` a thousandfold of
        // the kink's, `e₁` a tenth of it, coupled to the kink or not.
        for coupling in [0.0, 0.3] {
            let root = Array2::from_diag(&ndarray::arr1(&[0.3, 0.6, 1.0, 30.0]));
            let mut other = &root * 0.5;
            for at in [[0, 2], [3, 2], [3, 0]] {
                other[at] = coupling;
            }
            let half = Array2::from_diag(&ndarray::arr1(&[2.0, 4.0, 0.0, 700.0]));
            let sides = [panel(half.clone(), root)?, panel(half, other)?];
            let states = [&sides[0].states[0], &sides[1].states[0]];
            let s_d = &states[0].lambda + &states[1].lambda;
            let delta = states[0].delta.value() + states[1].delta.value();
            let s_n = &s_d + &delta;
            let kink = Array2::from_shape_fn((4, 1), |(row, _)| f64::from(u8::from(row == 2)));
            let off_kink = Array2::from_shape_fn((4, 3), |(row, column)| {
                f64::from(u8::from(row == [0, 1, 3][column]))
            });
            let rest = off_kink.slice(ndarray::s![.., ..2]).to_owned();
            let clean = Array2::zeros((4, 4));
            let cleared = |s_d: &Array2<f64>, s_n: &Array2<f64>| -> Result<_, SiError> {
                let d = Projected::new(&off_kink, s_d, &clean, DtnStage::DirichletComplement)?;
                let n = Projected::new(&rest, s_n, &clean, DtnStage::NeumannComplement)?;
                let columns = Ends {
                    dirichlet: d.clear(s_d, &kink)?,
                    neumann: n.clear(s_n, &kink)?,
                };
                let pulls = Ends {
                    dirichlet: d.pull(),
                    neumann: n.pull(),
                };
                Ok((columns, pulls))
            };
            let schur = |columns: &Ends<Array2<f64>>| {
                columns.dirichlet.t().dot(&delta).dot(&columns.neumann)[[0, 0]]
            };
            let (columns, pulls) = cleared(&s_d, &s_n)?;
            let start = Ends {
                dirichlet: 0.0,
                neumann: 0.0,
            };
            let shares = [
                sides[0].share(0, &columns, &start)?,
                sides[1].share(0, &columns, &start)?,
            ];
            let gauged = gauged_schur(&shares)?;
            let scale = (2.0 * gauged.scales[0]).exp();
            assert!((gauged.eigenvalues[0] * scale - schur(&columns)).abs() < 1e-14);
            for distance in [1e-3, 1e-6] {
                let bound = tilt(&shares, states, &columns, &pulls, distance, &gauged.scales);
                let mut largest = 0.0_f64;
                for case in 1..400_u32 {
                    // Unit vectors `u` spread over the sphere: `E = distance u uᵀ`
                    // has that norm.
                    let vector = |seed: f64| {
                        let raw: Vec<f64> = (0..4)
                            .map(|row| (seed * (1.0 + 0.618 * row as f64)).sin())
                            .collect();
                        let raw = Array2::from_shape_fn((4, 1), |(row, _)| raw[row]);
                        &raw / frobenius(&raw)
                    };
                    let (u, v) = (
                        vector(f64::from(case)),
                        vector(0.37 * f64::from(case) + 9.0),
                    );
                    let signs = [1.0, if case % 2 == 0 { 1.0 } else { -1.0 }];
                    let (moved, _) = cleared(
                        &(&s_d + &(u.dot(&u.t()) * (distance * signs[0]))),
                        &(&s_n + &(v.dot(&v.t()) * (distance * signs[1]))),
                    )?;
                    largest = largest.max((schur(&moved) - schur(&columns)).abs() / scale);
                }
                // The exact change has terms past the second order.
                assert!(
                    largest <= bound * (1.0 + 2.0 * distance) && largest > 0.05 * bound,
                    "coupling {coupling} distance {distance:e}: {largest:e} {bound:e}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_gauged_schur_inside_its_error_is_refused() -> Result<(), SiError> {
        // Neither panel couples the kink e₃ to its outer end.
        let root = Array2::from_diag(&ndarray::arr1(&[1.0, 0.5, 0.0, 0.0]));
        let lambda = Array2::from_diag(&ndarray::arr1(&[2.0, 3.0, 0.0, 5.0]));
        let side = panel(lambda, root)?;
        let kink = Array2::from_shape_fn((4, 1), |(row, _)| f64::from(u8::from(row == 2)));
        let norms = Ends {
            dirichlet: Array2::eye(1),
            neumann: Array2::zeros((0, 0)),
        };
        let at = Interface {
            sides: [(&side, 0), (&side, 0)],
            tau: 1.0,
            modes: Ends {
                dirichlet: &kink,
                neumann: &Array2::zeros((4, 0)),
            },
        };
        match match_sectors(&at, &norms, &Ends::default()) {
            Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::GaugedSchur,
                value,
                margin,
            })) => assert!(
                value.abs() <= margin && margin < 1e-12,
                "{value:e} {margin:e}"
            ),
            Err(other) => panic!("{other}"),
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
        let mut pes = Dip;
        let mut evaluator = Evaluator::new(&problem, &mut pes)?;
        let mesh = &evaluator.mesh;
        assert_eq!((mesh.vertices.len(), mesh.star), (9, 4));
        let level = evaluator.level(FIRST_DEGREE)?;
        assert_eq!(level.inertia.bubble_negative, 1);
        assert_eq!(level.inertia.index, 2);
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
        for w in profiles {
            let level = Evaluator::new(&problem, &mut Curvature(w))?.level(FIRST_DEGREE)?;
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
        let mut pes = Diagonal([3.0, -0.33, 3.0]);
        let inertia = Evaluator::new(&problem, &mut pes)?
            .level(FIRST_DEGREE)?
            .inertia;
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
    fn the_bar_is_half_the_sum_of_its_parts() -> Result<(), SiError> {
        let (beta, kappa) = (16.0, 3.0_f64);
        let problem = line_problem(beta, 4.0, 2.0);
        let det = dtn_ratio(&problem, &mut Curvature(|_| kappa), 1e-8)?;
        let harmonic = -(2.0 * (0.5 * beta * kappa.sqrt()).sinh()).ln();
        assert!((det.raw - harmonic).abs() <= det.estimate, "{det:?}");
        assert_eq!(det.degree, FIRST_DEGREE + DEGREE_STEP * (det.levels - 1));
        assert_eq!((det.inertia.index, det.elements), (0, 16));
        // At least what a fall by a half leaves of every change.
        assert!(det.degree_remainder >= det.degree_gap * (1.0 - 1e-12));
        assert_eq!(det.zero_mode_remainder, 0.0);
        assert!(det.gauge_drift > 0.0 && det.roundoff > 0.0);
        // Constant samples leave the roundoff of their Legendre coefficients.
        assert!(det.sampling_remainder < 1e-13, "{det:?}");
        assert_eq!(
            det.estimate,
            0.5 * (det.degree_remainder
                + det.sampling_remainder
                + det.gauge_drift
                + det.zero_mode_remainder
                + det.roundoff)
        );
        assert!(det.estimate <= 1e-8);
        // A tolerance below the roundoff is refused, whatever the degree.
        let tol = 0.1 * det.roundoff;
        match dtn_ratio(&problem, &mut Curvature(|_| kappa), tol) {
            Err(SiError::Dtn(DtnRefusal::Roundoff { bound, tol: asked })) => {
                assert_eq!(asked, tol);
                assert!(bound > tol && bound <= 0.5 * det.roundoff, "{bound:e}");
            }
            other => panic!("{other:?}"),
        }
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
}
