//! Dirichlet-to-Neumann reduction of a chain of Lobatto spectral elements.
//!
//! One panel of a fluctuation operator `−∂² + W(τ)` is a chain of elements.
//! [`condense`] eliminates the interior shapes of one element. [`sweep`]
//! eliminates the vertices from the outer end of the panel inwards, for a
//! Dirichlet and for a Neumann outer end at once. The matching of two panels
//! at their common vertex is the caller's.
//!
//! # One element
//!
//! In the Lobatto basis the stiffness matrix is known: `2/h` on every bubble,
//! `(1/h) [[1, −1], [−1, 1]]` on the two hats, zero between them. Only the
//! curvature is integrated.
//!
//! The exact condensed matrix is the Dirichlet-to-Neumann map of the element.
//! With `−Y″ + W Y = 0`, `Y = 0` and `Y′ = 1` at the left vertex, its coupling
//! block is `K_lr = −Y(h)⁻¹`. The Gelfand–Yaglom determinant of the interior
//! is therefore `|det Y(h)| = 1 / |det K_lr|`, and no bubble determinant is
//! evaluated. A truncated bubble determinant lacks the levels above the degree
//! and converges only like `1/p`. The condensed matrix is a stationary value
//! of the energy, so its error is the square of the shapes' approximation
//! error, which is exponentially small in the degree for an analytic `W`.
//!
//! # The chain
//!
//! `Λ` is the block of everything already swept and `K` the element's matrix
//! from its outer (`o`) to its inner (`i`) vertex. The pivot is `P = Λ + K_oo`,
//! and `Λ ← K_ii − K_oiᵀ P⁻¹ K_oi`. A Dirichlet outer end has no first pivot; a
//! Neumann end starts with `P = K_oo`. Their difference `Δ = Λ_N − Λ_D` obeys
//!
//! ```text
//! Δ ← F_Nᵀ Δ F_D,    F = P⁻¹ K_oi,
//! ```
//!
//! a product, so the exponentially small influence of the outer condition
//! keeps its relative precision instead of being read off two `O(1)` blocks.
//! It decays like `exp(−2ωτ)` and leaves the range of binary64 at `ωτ ≈ 354`,
//! so [`Difference`] carries its exponent separately.
//!
//! # Curvature between the nodes
//!
//! The element sees `W` at its nodes only. [`Element::unresolved`] is the size
//! of the last Legendre coefficients of the samples and stands for the mean of
//! `|W − W_n|`, with `W_n` the interpolant. If the coefficients beyond the last
//! one fall at least like `ℓ^(−1/2)`, as for a function of bounded variation,
//! the mean of the truncated part is at most `a/√2`, with `a` the size where the
//! truncation starts, and interpolation aliases as much again. For an analytic
//! `W` the coefficients reach roundoff; a kink or a noisy surface leaves them
//! above it, whatever the change between two degrees happens to be.
//!
//! # Roundoff
//!
//! Every element matrix carries a bound of its roundoff, and the sweep carries
//! a majorant `H` with `−H ⪯ δΛ ⪯ H` to first order. An elimination maps it to
//! `Fᵀ(H + cI)F + uI`, with `u` the roundoff of the element and `c` that of the
//! pivot and of its factorization. A pivot then contributes at most
//! `tr(|P|⁻¹(H + cI))` to the error of `ln |det P|`.
//!
//! References:
//! - Gel'fand and Yaglom, J. Math. Phys. 1, 48 (1960),
//!   doi:10.1063/1.1703636 (the determinant as a solution's end value).
//! - Burghelea, Friedlander and Kappeler, J. Funct. Anal. 107, 34 (1992),
//!   doi:10.1016/0022-1236(92)90099-5 (gluing through the boundary map).
//! - Babuška, Szabó and Katz, SIAM J. Numer. Anal. 18, 515 (1981),
//!   doi:10.1137/0718033 (convergence in the degree).
//! - Rump, BIT 46, 433 (2006), doi:10.1007/s10543-006-0056-1 (definiteness
//!   from one shifted Cholesky factorization).
//! - Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed. (2002),
//!   doi:10.1137/1.9780898718027 (backward errors).

use std::borrow::Cow;
use std::f64::consts::PI;

use ndarray::{s, Array2, ArrayView2};
use rgsafemath_core::{blue_norm2, exact_sum_f64, gamma, unit_roundoff, Neumaier};

use crate::error::{DtnRefusal, DtnStage, SiError};
use crate::linalg::{self, SpdFactor};
use crate::quad::{gauss_legendre_rule, legendre_p_and_deriv, lobatto_shapes_at};

/// Legendre coefficients that measure the unresolved part of the curvature.
/// They oscillate for a kink inside the element, and an even or odd curvature
/// has every other one zero.
const LAST_COEFFICIENTS: usize = 3;

pub(crate) fn rect(values: Vec<f64>, rows: usize, cols: usize) -> Result<Array2<f64>, SiError> {
    Array2::from_shape_vec((rows, cols), values)
        .map_err(|_| SiError::runtime("a DtN block does not have its shape"))
}

pub(crate) fn square(values: Vec<f64>, n: usize) -> Result<Array2<f64>, SiError> {
    rect(values, n, n)
}

/// The entries in row-major order.
pub(crate) fn row_major(a: &Array2<f64>) -> Cow<'_, [f64]> {
    match a.as_slice() {
        Some(entries) => Cow::Borrowed(entries),
        None => Cow::Owned(a.iter().copied().collect()),
    }
}

pub(crate) fn symmetrized(a: &Array2<f64>) -> Array2<f64> {
    (a + &a.t()) * 0.5
}

pub(crate) fn frobenius(a: &Array2<f64>) -> f64 {
    blue_norm2(&row_major(a))
}

/// Largest absolute row sum, a bound of the spectral norm of a symmetric block.
pub(crate) fn row_sum(a: &Array2<f64>) -> f64 {
    a.outer_iter()
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// `a + c I`.
pub(crate) fn shifted(mut a: Array2<f64>, c: f64) -> Array2<f64> {
    a.diag_mut().iter_mut().for_each(|v| *v += c);
    a
}

/// `A⁻¹ B` for nonsingular `A`, by rgsaddle's dense LU, which refuses a
/// non-finite input or solution and a pivot at its relative zero tolerance.
pub(crate) fn solve(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let (n, nrhs) = (a.nrows(), b.ncols());
    let x = linalg::solve_columns(&row_major(a), n, &row_major(b), nrhs)?;
    rect(x, n, nrhs)
}

/// One value for each condition at the outer end of a panel.
#[derive(Debug, Clone, Default)]
pub(crate) struct Ends<T> {
    pub dirichlet: T,
    pub neumann: T,
}

/// Lobatto shapes of one degree at Gauss–Legendre nodes on `[−1, 1]`.
#[derive(Debug, Clone)]
pub struct LobattoRef {
    pub(crate) degree: usize,
    pub(crate) nodes: Vec<f64>,
    /// `w_q φ_i(ξ_q) φ_j(ξ_q)`: a row per pair `i ≤ j`, a column per node.
    pairs: Array2<f64>,
    /// `(ℓ + 1/2) w_q P_ℓ(ξ_q)` for the last degrees `ℓ` below the node count.
    last_coefficients: Array2<f64>,
}

impl LobattoRef {
    pub fn new(degree: usize, extra_quad_nodes: usize) -> Result<Self, SiError> {
        if degree < 2 {
            return Err(SiError::value(
                "Lobatto spectral-element degree must be at least 2",
            ));
        }
        let n_quad = degree
            .checked_add(1)
            .and_then(|v| v.checked_add(extra_quad_nodes))
            .ok_or_else(|| SiError::value("quadrature order overflow"))?;
        let rule = gauss_legendre_rule(n_quad)?;
        let count = degree + 1;
        let mut pairs = Array2::zeros((count * (count + 1) / 2, n_quad));
        for (q, &xi) in rule.nodes.iter().enumerate() {
            let at = lobatto_shapes_at(degree, xi)?;
            let mut pair = 0;
            for i in 0..count {
                for j in i..count {
                    pairs[[pair, q]] = rule.weights[q] * at.values[i] * at.values[j];
                    pair += 1;
                }
            }
        }
        let last_coefficients = Array2::from_shape_fn((LAST_COEFFICIENTS, n_quad), |(row, q)| {
            let l = n_quad - LAST_COEFFICIENTS + row;
            (l as f64 + 0.5) * rule.weights[q] * legendre_p_and_deriv(l, rule.nodes[q]).0
        });
        Ok(Self {
            degree,
            nodes: rule.nodes,
            pairs,
            last_coefficients,
        })
    }
}

/// A symmetric block whose inertia is resolved, with a factorization.
pub(crate) struct Resolved {
    pub negative: usize,
    /// `ln |det A|`.
    pub log_abs: f64,
    factor: Factor,
}

enum Factor {
    /// `A = ± L Lᵀ`.
    Definite { sign: f64, cholesky: SpdFactor },
    /// Solved by LU; the eigenvalues carry the inertia.
    Indefinite {
        block: Array2<f64>,
        /// Smallest `|λ|`.
        gap: f64,
        /// `Σ 1/|λ|`.
        inverse_trace: f64,
    },
}

/// Inertia, `ln |det|` and a factorization of the symmetric block `a`.
///
/// Each eigenvalue is certified away from zero by `n ε ‖A‖_F`, the backward
/// error of the symmetric eigensolver. A definite block needs no eigenvalues:
/// if `|A| − c I` has a Cholesky factorization in floating point and `c` is
/// that margin plus `(n + 3) u tr |A|`, no eigenvalue of `|A|` lies below the
/// margin (Rump 2006).
pub(crate) fn resolve(a: &Array2<f64>, stage: DtnStage) -> Result<Resolved, SiError> {
    resolve_above(a, stage, 0.0)
}

/// [`resolve`] for a block whose `|λ|` are known to be at least `floor` if the
/// block is definite. A floor above the shift saves its factorization.
pub(crate) fn resolve_above(
    a: &Array2<f64>,
    stage: DtnStage,
    floor: f64,
) -> Result<Resolved, SiError> {
    let n = a.nrows();
    let margin = n as f64 * linalg::EPS * frobenius(a);
    if !margin.is_finite() {
        return Err(SiError::runtime("a DtN block is not finite"));
    }
    let sign = if n > 0 && a[[0, 0]] < 0.0 { -1.0 } else { 1.0 };
    if a.diag().iter().all(|v| sign * v > 0.0) {
        let trace: f64 = a.diag().iter().map(|v| v.abs()).sum();
        let shift = margin + (n + 3) as f64 * unit_roundoff() * trace;
        let magnitude = a * sign;
        let certified = floor > shift
            || linalg::factor_spd(&row_major(&shifted(magnitude.clone(), -shift)), n).is_ok();
        if certified {
            if let Ok(cholesky) = linalg::factor_spd(&row_major(&magnitude), n) {
                return Ok(Resolved {
                    negative: if sign < 0.0 { n } else { 0 },
                    log_abs: cholesky.log_det(),
                    factor: Factor::Definite { sign, cholesky },
                });
            }
        }
    }
    let mut negative = 0;
    let mut gap = f64::INFINITY;
    let mut logs = Vec::with_capacity(n);
    let mut inverses = Vec::with_capacity(n);
    for value in linalg::eigvalsh_values(&row_major(a), n)? {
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
        gap = gap.min(value.abs());
        logs.push(rgsafemath_core::ln_certified(value.abs()));
        inverses.push(value.abs().recip());
    }
    Ok(Resolved {
        negative,
        log_abs: exact_sum_f64(&logs),
        factor: Factor::Indefinite {
            block: a.clone(),
            gap,
            inverse_trace: exact_sum_f64(&inverses),
        },
    })
}

impl Resolved {
    /// `A⁻¹ B`.
    pub fn solve(&self, b: &Array2<f64>) -> Result<Array2<f64>, SiError> {
        match &self.factor {
            Factor::Definite { sign, cholesky } => {
                let (n, nrhs) = b.dim();
                let x = linalg::solve_spd_columns(cholesky, &row_major(b), nrhs)
                    .map_err(SiError::Spd)?;
                Ok(rect(x, n, nrhs)? * *sign)
            }
            Factor::Indefinite { block, .. } => solve(block, b),
        }
    }

    /// `Bᵀ A⁻¹ B` and the size `s` of its evaluation: the products of the
    /// inner factors have Frobenius norms that multiply to `s`.
    pub fn form(&self, b: &Array2<f64>) -> Result<(Array2<f64>, f64), SiError> {
        match &self.factor {
            Factor::Definite { sign, cholesky } => {
                let (n, nrhs) = b.dim();
                let half = linalg::half_solve_spd_columns(cholesky, &row_major(b), nrhs)
                    .map_err(SiError::Spd)?;
                let half = rect(half, n, nrhs)?;
                Ok((half.t().dot(&half) * *sign, frobenius(&half).powi(2)))
            }
            Factor::Indefinite { block, .. } => {
                let x = solve(block, b)?;
                Ok((b.t().dot(&x), frobenius(b) * frobenius(&x)))
            }
        }
    }

    /// Spectral norm of the perturbation of `A` that the factorization and a
    /// solve with it amount to. The LU branch takes unit pivot growth.
    pub fn backward_error(&self) -> f64 {
        match &self.factor {
            Factor::Definite { cholesky, .. } => {
                gamma(3 * cholesky.order() + 1) * cholesky.growth()
            }
            Factor::Indefinite { block, .. } => {
                let n = block.nrows();
                gamma(3 * n + 1) * n as f64 * row_sum(block)
            }
        }
    }

    /// Bounds, to first order in a perturbation `−H ⪯ δA ⪯ H`, of the change
    /// of `ln |det A|`, by `tr(|A|⁻¹ H)`, and a bound of `‖A⁻¹‖₂`.
    pub fn sensitivity(&self, majorant: &Array2<f64>) -> Result<(f64, f64), SiError> {
        match &self.factor {
            Factor::Definite { sign, .. } => {
                let inverse = self.solve(&Array2::eye(majorant.nrows()))? * *sign;
                let trace = (&inverse * majorant).sum();
                Ok((trace, row_sum(&inverse)))
            }
            Factor::Indefinite {
                gap, inverse_trace, ..
            } => Ok((inverse_trace * row_sum(majorant), gap.recip())),
        }
    }
}

/// One element with its interior shapes eliminated.
#[derive(Debug, Clone)]
pub(crate) struct Element {
    /// `2 dim × 2 dim`, left vertex first.
    pub matrix: Array2<f64>,
    dim: usize,
    /// Negative eigenvalues of the eliminated block.
    pub bubble_negative: usize,
    /// `ln |det K_lr|`: minus the logarithm of the interior's Gelfand–Yaglom
    /// determinant.
    pub coupling_log: f64,
    /// First-order roundoff bound of `coupling_log`.
    pub coupling_error: f64,
    /// First-order bound of the spectral norm of the roundoff in `matrix`.
    pub roundoff: f64,
    /// `h` times the mean norm of the curvature that the samples miss.
    pub unresolved: f64,
}

/// Galerkin matrix of `−∂² + W` on an element of length `h`, condensed onto its
/// two vertices. `curvature` holds the symmetric `W` at the nodes of `reference`.
pub(crate) fn condense(
    reference: &LobattoRef,
    h: f64,
    dim: usize,
    curvature: &[Array2<f64>],
) -> Result<Element, SiError> {
    let nodes = reference.nodes.len();
    if !(h.is_finite() && h > 0.0) {
        return Err(SiError::value("an element needs a finite positive length"));
    }
    if dim == 0 || curvature.len() != nodes || curvature.iter().any(|w| w.dim() != (dim, dim)) {
        return Err(SiError::value(
            "the curvature samples do not fit the element",
        ));
    }
    // Gershgorin bounds of −λ_min(W) and of ‖W‖ over the nodes.
    let (mut well, mut largest) = (0.0_f64, 0.0_f64);
    let mut samples = Vec::with_capacity(nodes * dim * dim);
    for w in curvature {
        samples.extend(w.iter().copied());
        for (x, row) in w.outer_iter().enumerate() {
            let rest = row.iter().map(|v| v.abs()).sum::<f64>() - row[x].abs();
            well = well.max(rest - row[x]);
            largest = largest.max(rest + row[x].abs());
        }
    }
    let samples = rect(samples, nodes, dim * dim)?;
    let mass = reference.pairs.dot(&samples) * (0.5 * h);
    let unresolved = reference
        .last_coefficients
        .dot(&samples)
        .outer_iter()
        .map(|coefficient| h * coefficient.iter().map(|v| v * v).sum::<f64>().sqrt())
        .fold(0.0, f64::max);

    let shapes = reference.degree + 1;
    let hats = 2 * dim;
    let bubbles = (shapes - 2) * dim;
    let mut vertex = Array2::<f64>::zeros((hats, hats));
    let mut cross = Array2::<f64>::zeros((bubbles, hats));
    let mut interior = Array2::<f64>::zeros((bubbles, bubbles));
    let mut pair = 0;
    for i in 0..shapes {
        for j in i..shapes {
            let block = mass.row(pair);
            pair += 1;
            for x in 0..dim {
                for y in 0..dim {
                    let value = block[x * dim + y];
                    let (row, column) = (i * dim + x, j * dim + y);
                    if j < 2 {
                        vertex[[row, column]] = value;
                        vertex[[column, row]] = value;
                    } else if i < 2 {
                        cross[[column - hats, row]] = value;
                    } else {
                        interior[[row - hats, column - hats]] = value;
                        interior[[column - hats, row - hats]] = value;
                    }
                }
            }
        }
    }
    for x in 0..dim {
        vertex[[x, x]] += h.recip();
        vertex[[dim + x, dim + x]] += h.recip();
        vertex[[x, dim + x]] -= h.recip();
        vertex[[dim + x, x]] -= h.recip();
    }
    let interior = shifted(interior, 2.0 / h);

    // A field that vanishes at both vertices has ∫|u′|² ≥ (π/h)² ∫|u|², and
    // the rule integrates |u|² exactly, so with W ≥ −w the eliminated block is
    // at least (2/h)(1 − w h²/π²).
    let floor = 2.0 / h * (1.0 - well * (h / PI).powi(2));
    let eliminated = resolve_above(&interior, DtnStage::Bubble, floor)?;
    let (form, size) = eliminated.form(&cross)?;
    let matrix = symmetrized(&(vertex - form));

    // Each entry is a sum over the nodes. The bound of the vertex block also
    // covers the other two, whose shapes have a smaller L² norm than a hat.
    let assembly = gamma(nodes + 4) * (2.0 / h + h * largest);
    let solution = if floor > 0.0 {
        (size / floor).sqrt()
    } else {
        frobenius(&eliminated.solve(&cross)?)
    };
    let roundoff = assembly * (1.0 + solution).powi(2)
        + eliminated.backward_error() * solution.powi(2)
        + gamma(bubbles + 2) * size;

    let coupling = matrix.slice(s![..dim, dim..]).to_owned();
    let coupling_log = linalg::log_abs_det_qr(&row_major(&coupling), dim)?;
    let inverse = frobenius(&solve(&coupling, &Array2::eye(dim))?);
    let local = roundoff + gamma(4 * dim + 4) * frobenius(&coupling);
    Ok(Element {
        matrix,
        dim,
        bubble_negative: eliminated.negative,
        coupling_log,
        coupling_error: (dim as f64).sqrt() * inverse * local,
        roundoff,
        unresolved,
    })
}

impl Element {
    /// The condensed matrix on the vertex values `left` and `right`. For a
    /// solution of `−Y″ + W Y = 0` that is `−Y′` at the left and `Y′` at the
    /// right vertex.
    pub fn slopes(&self, left: &Array2<f64>, right: &Array2<f64>) -> [Array2<f64>; 2] {
        let dim = self.dim;
        [s![..dim, ..], s![dim.., ..]].map(|rows| {
            let rows = self.matrix.slice(rows);
            rows.slice(s![.., ..dim]).dot(left) + rows.slice(s![.., dim..]).dot(right)
        })
    }

    /// The blocks from the outer vertex to the inner one.
    pub fn link(&self, outer_is_left: bool) -> Link {
        let dim = self.dim;
        let left = self.matrix.slice(s![..dim, ..dim]);
        let right = self.matrix.slice(s![dim.., dim..]);
        let cross = self.matrix.slice(s![..dim, dim..]);
        let (oo, oi, ii) = if outer_is_left {
            (left, cross, right)
        } else {
            (right, cross.reversed_axes(), left)
        };
        Link {
            oo: oo.to_owned(),
            oi: oi.as_standard_layout().into_owned(),
            ii: ii.to_owned(),
            coupling_log: self.coupling_log,
            coupling_error: self.coupling_error,
            roundoff: self.roundoff,
        }
    }
}

/// One element's blocks from its outer to its inner vertex.
#[derive(Debug, Clone)]
pub(crate) struct Link {
    pub oo: Array2<f64>,
    pub oi: Array2<f64>,
    pub ii: Array2<f64>,
    pub coupling_log: f64,
    pub coupling_error: f64,
    pub roundoff: f64,
}

/// `exp(log_scale) · unit` with `‖unit‖_F = 1`.
#[derive(Debug, Clone)]
pub(crate) struct Difference {
    pub unit: Array2<f64>,
    pub log_scale: f64,
}

impl Difference {
    pub fn new(a: &Array2<f64>, log_scale: f64) -> Result<Self, SiError> {
        let norm = frobenius(a);
        if !(norm.is_finite() && norm > 0.0) {
            return Err(SiError::runtime(
                "the difference of the outer conditions is zero or not finite",
            ));
        }
        Ok(Self {
            unit: a / norm,
            log_scale: log_scale + rgsafemath_core::ln_certified(norm),
        })
    }

    /// The matrix itself, zero once the exponent leaves binary64.
    pub fn value(&self) -> Array2<f64> {
        &self.unit * rgsafemath_core::exp_certified(self.log_scale)
    }
}

/// The sweep after one link.
#[derive(Debug, Clone)]
pub(crate) struct ChainState {
    /// `Λ_D` at the link's inner vertex.
    pub lambda: Array2<f64>,
    /// `Λ_N − Λ_D`.
    pub delta: Difference,
    /// `H` with `−H ⪯ δΛ ⪯ H` to first order in the roundoff.
    pub majorant: Ends<Array2<f64>>,
    /// Negative eigenvalues of the pivots so far.
    pub negative: Ends<usize>,
    /// Bound of `ln (|y|²_out / |y|²_in)` in the metric `−Δ` for a Neumann
    /// solution `y` from the link's inner vertex to the first link. It holds
    /// while no Neumann pivot is negative.
    stretch: f64,
}

/// `F = P⁻¹ K_oi` of one link, from its inner to its outer vertex.
struct Transfer {
    dirichlet: Array2<f64>,
    /// `None` where both pivots are the same floating-point matrix.
    neumann: Option<Array2<f64>>,
    /// Bound of `‖δF‖₂`.
    error: Ends<f64>,
}

impl Transfer {
    fn neumann(&self) -> &Array2<f64> {
        self.neumann.as_ref().unwrap_or(&self.dirichlet)
    }
}

/// Every state of an inward sweep, with the pivots it eliminated.
pub(crate) struct Chain {
    pub states: Vec<ChainState>,
    /// Entry `e` belongs to link `e + 1`; the first link transfers nothing.
    transfers: Vec<Transfer>,
    /// `ln |det P|` of each link. The first Dirichlet entry is zero.
    pivot_logs: Ends<Vec<f64>>,
    /// `ln |det K_oi|` of each link.
    coupling_logs: Vec<f64>,
    /// First-order roundoff bound of what each link adds to `ln |det Δ|`.
    log_errors: Vec<f64>,
    /// Bound of `‖δΔ‖₂ / ‖Δ‖_F` after the first link.
    outer_error: f64,
}

/// What one pivot leaves behind.
struct Elimination {
    transfer: Array2<f64>,
    transfer_error: f64,
    /// `K_oiᵀ P⁻¹ K_oi`.
    schur: Array2<f64>,
    majorant: Array2<f64>,
    log_error: f64,
}

fn eliminate(
    pivot: &Resolved,
    size: f64,
    link: &Link,
    majorant: &Array2<f64>,
) -> Result<Elimination, SiError> {
    let n = majorant.nrows();
    let local = link.roundoff + gamma(2) * size + pivot.backward_error();
    let entering = shifted(majorant.clone(), local);
    let (log_error, inverse) = pivot.sensitivity(&entering)?;
    let transfer = pivot.solve(&link.oi)?;
    let (schur, products) = pivot.form(&link.oi)?;
    let leaving = link.roundoff + gamma(n + 2) * products + gamma(2) * row_sum(&link.ii);
    let majorant = shifted(
        symmetrized(&transfer.t().dot(&entering).dot(&transfer)),
        leaving,
    );
    // The last term covers a product with the transfer and its normalization.
    let reach = frobenius(&transfer);
    let transfer_error =
        inverse * (row_sum(&entering) * reach + link.roundoff) + gamma(n + 2) * reach;
    Ok(Elimination {
        transfer,
        transfer_error,
        schur,
        majorant,
        log_error,
    })
}

/// What one link adds to a sweep.
struct Step {
    state: ChainState,
    /// `None` at the first link.
    transfer: Option<Transfer>,
    /// `ln |det P|`. The first Dirichlet value is zero.
    pivot_logs: Ends<f64>,
    /// `ln |det K_oi|`.
    coupling_log: f64,
    /// First-order roundoff bound of what the link adds to `ln |det Δ|`.
    log_error: f64,
}

/// The step at the outer end, and [`Chain::outer_error`].
fn first_step(first: &Link) -> Result<(Step, f64), SiError> {
    let n = first.oo.nrows();
    let clean = Array2::<f64>::zeros((n, n));
    let end = resolve(&first.oo, DtnStage::Pivot)?;
    let neumann = eliminate(&end, row_sum(&first.oo), first, &clean)?;
    let delta = Difference::new(&symmetrized(&-neumann.schur), 0.0)?;
    let reach = frobenius(&neumann.transfer);
    let outer_error = (neumann.transfer_error * frobenius(&first.oi) + first.roundoff * reach)
        / rgsafemath_core::exp_certified(delta.log_scale)
        + gamma(n + 2) * frobenius(&first.oi) * reach
            / rgsafemath_core::exp_certified(delta.log_scale);
    let step = Step {
        state: ChainState {
            lambda: symmetrized(&first.ii),
            delta,
            majorant: Ends {
                dirichlet: shifted(clean, first.roundoff),
                neumann: neumann.majorant,
            },
            negative: Ends {
                dirichlet: 0,
                neumann: end.negative,
            },
            stretch: 0.0,
        },
        transfer: None,
        pivot_logs: Ends {
            dirichlet: 0.0,
            neumann: end.log_abs,
        },
        coupling_log: first.coupling_log,
        log_error: 2.0 * first.coupling_error + neumann.log_error,
    };
    Ok((step, outer_error))
}

impl ChainState {
    /// The step from this state over the next link inwards.
    fn step(&self, link: &Link) -> Result<Step, SiError> {
        let difference = self.delta.value();
        let p_d = &self.lambda + &symmetrized(&link.oo);
        let p_n = symmetrized(&(&p_d + &difference));
        let pivot_d = resolve(&p_d, DtnStage::Pivot)?;
        // Once Δ drops below the last bit of P_D the two ends share a pivot.
        let own = if p_n == p_d {
            None
        } else {
            Some(resolve(&p_n, DtnStage::Pivot)?)
        };
        let pivot_n = own.as_ref().unwrap_or(&pivot_d);
        let d = eliminate(&pivot_d, row_sum(&p_d), link, &self.majorant.dirichlet)?;
        let n = eliminate(pivot_n, row_sum(&p_n), link, &self.majorant.neumann)?;
        let delta = n.transfer.t().dot(&self.delta.unit).dot(&d.transfer);
        // With `M = −Δ`, `|F_N y|²_M` exceeds the length of `y` in the next
        // metric by at most the largest eigenvalue of `P_N⁻¹ P_D = I + P_N⁻¹ M`.
        let excess = match &own {
            Some(pivot) => -pivot.solve(&difference)?.diag().sum(),
            None => 0.0,
        };
        Ok(Step {
            state: Self {
                lambda: symmetrized(&(&link.ii - &d.schur)),
                delta: Difference::new(&symmetrized(&delta), self.delta.log_scale)?,
                majorant: Ends {
                    dirichlet: d.majorant,
                    neumann: n.majorant,
                },
                negative: Ends {
                    dirichlet: self.negative.dirichlet + pivot_d.negative,
                    neumann: self.negative.neumann + pivot_n.negative,
                },
                stretch: self.stretch + rgsafemath_core::ln1p_certified(excess.max(0.0)),
            },
            pivot_logs: Ends {
                dirichlet: pivot_d.log_abs,
                neumann: pivot_n.log_abs,
            },
            coupling_log: link.coupling_log,
            log_error: 2.0 * link.coupling_error + d.log_error + n.log_error,
            transfer: Some(Transfer {
                dirichlet: d.transfer,
                neumann: own.is_some().then_some(n.transfer),
                error: Ends {
                    dirichlet: d.transfer_error,
                    neumann: n.transfer_error,
                },
            }),
        })
    }
}

/// The logarithms of one link in `|det(−Δ)| = Π (det K_oi)² / Π |det P_N det P_D|`.
fn link_factors(coupling: f64, dirichlet: f64, neumann: f64) -> [f64; 4] {
    [coupling, coupling, -dirichlet, -neumann]
}

/// Sum of the logarithms of [`link_factors`], and a first-order bound of its roundoff
/// with that of the links.
fn log_sum(factors: &[f64], link_errors: &[f64]) -> (f64, f64) {
    let rounding = linalg::EPS * factors.iter().map(|term| term.abs()).sum::<f64>();
    (
        exact_sum_f64(factors),
        exact_sum_f64(link_errors) + rounding,
    )
}

/// Reduces the links, outer end first, onto the inner vertex of each in turn.
pub(crate) fn sweep(links: &[Link]) -> Result<Chain, SiError> {
    let first = links
        .first()
        .ok_or_else(|| SiError::value("a panel needs at least one element"))?;
    let (step, outer_error) = first_step(first)?;
    let mut chain = Chain {
        states: Vec::with_capacity(links.len()),
        transfers: Vec::with_capacity(links.len() - 1),
        pivot_logs: Ends::default(),
        coupling_logs: Vec::with_capacity(links.len()),
        log_errors: Vec::with_capacity(links.len()),
        outer_error,
    };
    chain.push(step);
    for link in &links[1..] {
        chain.push(chain.states[chain.states.len() - 1].step(link)?);
    }
    Ok(chain)
}

/// A [`sweep`] that keeps the state at its last link only.
///
/// A chain of `n` elements in `dim` coordinates has about `10 n dim²` numbers, and with many
/// elements and coordinates they are most of the memory of a determinant.
pub(crate) struct ChainEnd {
    pub state: ChainState,
    log_factors: Vec<f64>,
    log_errors: Vec<f64>,
}

impl ChainEnd {
    /// The sweep up to `link`, which follows `before`. The first one has nothing before it.
    pub fn after(before: Option<Self>, link: &Link) -> Result<Self, SiError> {
        let (step, mut log_factors, mut log_errors) = match before {
            None => (first_step(link)?.0, Vec::new(), Vec::new()),
            Some(end) => (end.state.step(link)?, end.log_factors, end.log_errors),
        };
        let Ends { dirichlet, neumann } = step.pivot_logs;
        log_factors.extend(link_factors(step.coupling_log, dirichlet, neumann));
        log_errors.push(step.log_error);
        Ok(Self {
            state: step.state,
            log_factors,
            log_errors,
        })
    }

    /// [`Chain::log_abs_det_delta`] after the last link.
    pub fn log_abs_det_delta(&self) -> (f64, f64) {
        log_sum(&self.log_factors, &self.log_errors)
    }
}

impl Chain {
    fn push(&mut self, step: Step) {
        self.pivot_logs.dirichlet.push(step.pivot_logs.dirichlet);
        self.pivot_logs.neumann.push(step.pivot_logs.neumann);
        self.coupling_logs.push(step.coupling_log);
        self.log_errors.push(step.log_error);
        self.transfers.extend(step.transfer);
        self.states.push(step.state);
    }

    /// The logarithms of the factors of
    /// `|det(−Δ)| = Π (det K_oi)² / Π |det P_N det P_D|` after link `last`.
    pub fn log_factors(&self, last: usize) -> Vec<f64> {
        let Ends { dirichlet, neumann } = &self.pivot_logs;
        (0..=last)
            .flat_map(|link| link_factors(self.coupling_logs[link], dirichlet[link], neumann[link]))
            .collect()
    }

    /// `ln |det(−Δ)|` after link `last`, and a first-order bound of its roundoff.
    pub fn log_abs_det_delta(&self, last: usize) -> (f64, f64) {
        log_sum(&self.log_factors(last), &self.log_errors[..=last])
    }

    /// The panel's part of `V_Dᵀ Δ V_N` after link `last`.
    ///
    /// The product form of `Δ` moves both blocks out to the first link, `V_D`
    /// with the Dirichlet and `V_N` with the Neumann transfers, each column
    /// with its own exponent, and only `Δ` of the first link remains. A column
    /// that decays faster than the softest direction therefore keeps its
    /// relative precision until the roundoff admixture of that direction,
    /// which decays more slowly, has caught up with it.
    ///
    /// `start` bounds the relative error of the columns. With `e_k` and `f_k`
    /// the errors that a Dirichlet column `x` and a Neumann column `y` pick up
    /// at vertex `k`, the error of `xᵀ Δ y` is exactly
    ///
    /// ```text
    /// Σ e_k·(Δy)_k + Σ f_k·(Δx)_k − (Σ e)ᵀ Δ (Σ f)
    /// ```
    ///
    /// with the computed columns in the first two sums. There an admixture
    /// that `Δ` does not couple to the other column drops out. The last term is
    /// of second order. While the swept part has no negative Neumann pivot,
    /// `−Δ` is a metric in which a Dirichlet solution shortens on its way out
    /// and a Neumann solution lengthens by at most `exp(stretch / 2)`, which
    /// bounds it. Past a negative pivot the same expression is an estimate.
    ///
    /// The first two sums carry `ΔV_D` and `ΔV_N` back to the matching vertex,
    /// where they are returned as well.
    pub fn share(
        &self,
        last: usize,
        columns: &Ends<Array2<f64>>,
        start: &Ends<f64>,
    ) -> Result<Share, SiError> {
        let mut d = Shot::new(&columns.dirichlet, start.dirichlet)?;
        let mut n = Shot::new(&columns.neumann, start.neumann)?;
        let mut added = vec![(d.added.clone(), n.added.clone())];
        for transfer in self.transfers[..last].iter().rev() {
            d.advance(transfer.dirichlet.view(), transfer.error.dirichlet)?;
            n.advance(transfer.neumann().view(), transfer.error.neumann)?;
            added.push((d.added.clone(), n.added.clone()));
        }
        let outer = &self.states[0].delta;
        let modes = d.columns.ncols();
        let (left, right) = (d.logs(), n.logs());
        let magnitude = |a: &Array2<f64>| a.mapv(f64::abs);
        let unit = d.columns.t().dot(&outer.unit).dot(&n.columns);
        let sizes = magnitude(&d.columns)
            .t()
            .dot(&magnitude(&outer.unit))
            .dot(&magnitude(&n.columns));
        let mut error = sizes * gamma(2 * outer.unit.nrows() + 2) + self.outer_error;

        // `Δx` and `Δy` of the unit columns, from the outer end back to the
        // matching vertex. A column that `Δ` does not couple has length zero.
        let mut dx = Shot::covector(outer.unit.dot(&d.columns))?;
        let mut dy = Shot::covector(outer.unit.dot(&n.columns))?;
        let mut total = Ends {
            dirichlet: vec![0.0; modes],
            neumann: vec![0.0; modes],
        };
        for (at, (from_d, from_n)) in added.iter().rev().enumerate() {
            if at > 0 {
                let transfer = &self.transfers[at - 1];
                dx.advance(transfer.neumann().t(), 0.0)?;
                dy.advance(transfer.dirichlet.t(), 0.0)?;
            }
            let half = 0.5 * (self.states[at].delta.log_scale - outer.log_scale);
            let (dx, dy) = (dx.logs(), dy.logs());
            for i in 0..modes {
                total.dirichlet[i] += rgsafemath_core::exp_certified(from_d[i] - left[i] + half);
                total.neumann[i] += rgsafemath_core::exp_certified(from_n[i] - right[i] + half);
                for j in 0..modes {
                    error[[i, j]] += rgsafemath_core::exp_certified(from_d[i] - left[i] + dy[j])
                        + rgsafemath_core::exp_certified(from_n[j] - right[j] + dx[i]);
                }
            }
        }
        let stretch = rgsafemath_core::exp_certified(0.5 * self.states[last].stretch);
        for ((i, j), bound) in error.indexed_iter_mut() {
            *bound += total.dirichlet[i] * total.neumann[j] * stretch
                + unit[[i, j]].abs() * (d.log_errors[i] + n.log_errors[j]);
        }
        let half = 0.5 * outer.log_scale;
        Ok(Share {
            unit,
            error,
            left: left.iter().map(|log| log + half).collect(),
            right: right.iter().map(|log| log + half).collect(),
            images: Ends {
                dirichlet: dx.scaled(&left, outer.log_scale),
                neumann: dy.scaled(&right, outer.log_scale),
            },
        })
    }
}

/// Columns on their way through the chain, each of unit length times an
/// exponential.
struct Shot {
    columns: Array2<f64>,
    /// Length taken for a zero column; zero refuses one.
    floor: f64,
    lengths: Vec<Neumaier>,
    /// Roundoff bound of each entry of `lengths`.
    log_errors: Vec<f64>,
    /// `ln` of the bound of the error that the last step added to each column.
    added: Vec<f64>,
}

impl Shot {
    fn start(columns: Array2<f64>, floor: f64) -> Result<Self, SiError> {
        let modes = columns.ncols();
        let mut shot = Self {
            columns,
            floor,
            lengths: vec![Neumaier::new(); modes],
            log_errors: vec![0.0; modes],
            added: Vec::new(),
        };
        shot.normalize()?;
        Ok(shot)
    }

    fn new(columns: &Array2<f64>, relative_error: f64) -> Result<Self, SiError> {
        let mut shot = Self::start(columns.clone(), 0.0)?;
        let start = rgsafemath_core::ln_certified(relative_error + linalg::EPS);
        shot.added = shot.logs().iter().map(|log| start + log).collect();
        Ok(shot)
    }

    fn covector(columns: Array2<f64>) -> Result<Self, SiError> {
        Self::start(columns, f64::MIN_POSITIVE)
    }

    fn logs(&self) -> Vec<f64> {
        self.lengths.iter().map(Neumaier::total).collect()
    }

    /// Column `j` times `exp(starts[j] + log_scale)`.
    fn scaled(self, starts: &[f64], log_scale: f64) -> Scaled {
        let logs = self.logs();
        Scaled {
            logs: logs
                .iter()
                .zip(starts)
                .map(|(log, start)| log + start + log_scale)
                .collect(),
            unit: self.columns,
        }
    }

    fn advance(&mut self, transfer: ArrayView2<'_, f64>, error: f64) -> Result<(), SiError> {
        self.added = self
            .logs()
            .iter()
            .map(|log| rgsafemath_core::ln_certified(error) + log)
            .collect();
        self.columns = transfer.dot(&self.columns);
        self.normalize()
    }

    fn normalize(&mut self) -> Result<(), SiError> {
        for (j, mut column) in self.columns.columns_mut().into_iter().enumerate() {
            let norm = blue_norm2(&column.to_vec()).max(self.floor);
            if !(norm.is_finite() && norm > 0.0) {
                return Err(SiError::runtime(
                    "a matching column vanished or is not finite",
                ));
            }
            column.mapv_inplace(|v| v / norm);
            self.lengths[j].add(rgsafemath_core::ln_certified(norm));
            self.log_errors[j] += linalg::EPS * (rgsafemath_core::ln_certified(norm).abs() + 2.0);
        }
        Ok(())
    }
}

/// Columns `unit[·, j] · exp(logs[j])`. A column of `unit` has length one, or is
/// zero.
#[derive(Debug, Clone)]
pub(crate) struct Scaled {
    pub unit: Array2<f64>,
    pub logs: Vec<f64>,
}

/// One panel's part of `V_Dᵀ Δ V_N`: entry `(i, j)` is
/// `unit[i, j] · exp(left[i] + right[j])`.
#[derive(Debug, Clone)]
pub(crate) struct Share {
    pub unit: Array2<f64>,
    /// Bound of the error of each entry of `unit`.
    pub error: Array2<f64>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    /// `Δ V_D` and `Δ V_N` at the matching vertex.
    pub images: Ends<Scaled>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::log_sinh_positive;

    type Curvature = Box<dyn Fn(f64) -> f64>;

    /// One element of `−∂² + W(τ)` on `[0, h]`.
    fn element(
        degree: usize,
        h: f64,
        dim: usize,
        w: &dyn Fn(f64) -> Array2<f64>,
    ) -> Result<Element, SiError> {
        let reference = LobattoRef::new(degree, 3)?;
        let samples: Vec<_> = reference
            .nodes
            .iter()
            .map(|xi| w(0.5 * (xi + 1.0) * h))
            .collect();
        condense(&reference, h, dim, &samples)
    }

    fn scalar(w: f64) -> Array2<f64> {
        Array2::from_elem((1, 1), w)
    }

    fn matrix<const R: usize, const C: usize>(rows: [[f64; C]; R]) -> Array2<f64> {
        Array2::from_shape_fn((R, C), |(i, j)| rows[i][j])
    }

    fn largest(a: &Array2<f64>) -> f64 {
        a.iter().fold(0.0, |m, v| m.max(v.abs()))
    }

    #[test]
    fn the_lobatto_stiffness_is_the_closed_form() -> Result<(), SiError> {
        for degree in [2, 5, 12, 20] {
            let rule = gauss_legendre_rule(degree + 4)?;
            let mut shapes = Vec::new();
            for &xi in &rule.nodes {
                shapes.push(lobatto_shapes_at(degree, xi)?);
            }
            for i in 0..=degree {
                for j in 0..=degree {
                    let integral: f64 = shapes
                        .iter()
                        .zip(&rule.weights)
                        .map(|(at, w)| w * at.derivatives[i] * at.derivatives[j])
                        .sum();
                    let exact = match (i, j) {
                        (0, 0) | (1, 1) => 0.5,
                        (0, 1) | (1, 0) => -0.5,
                        _ if i == j => 1.0,
                        _ => 0.0,
                    };
                    assert!(
                        (integral - exact).abs() < 1e-13,
                        "degree {degree} ({i}, {j}): {integral}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn an_element_is_the_boundary_map_of_its_operator() -> Result<(), SiError> {
        // With `y(0) = 0` and `y′(0) = 1` the coupling is `−1/y(h)` and the
        // right diagonal entry `y′(h)/y(h)`. `τ exp(cτ²)` solves the equation
        // for `W = 6c + 4c²τ²`.
        let (h, c): (f64, f64) = (0.8, 1.3);
        let varying = move |t: f64| 6.0 * c + 4.0 * c * c * t * t;
        let cases: [(&str, Curvature, f64, f64, usize); 5] = [
            ("flat", Box::new(|_| 0.0), h, 1.0, 0),
            (
                "barrier",
                Box::new(|_| 9.0),
                (3.0 * h).sinh() / 3.0,
                (3.0 * h).cosh(),
                0,
            ),
            (
                "well",
                Box::new(|_| -9.0),
                (3.0 * h).sin() / 3.0,
                (3.0 * h).cos(),
                0,
            ),
            // `π < 5h < 2π`: one bubble lies below zero and `y(h) < 0`.
            (
                "deep well",
                Box::new(|_| -25.0),
                (5.0 * h).sin() / 5.0,
                (5.0 * h).cos(),
                1,
            ),
            (
                "varying",
                Box::new(varying),
                h * (c * h * h).exp(),
                (1.0 + 2.0 * c * h * h) * (c * h * h).exp(),
                0,
            ),
        ];
        for (name, w, y, slope, negative) in cases {
            let element = element(20, h, 1, &|t| scalar(w(t)))?;
            let bound = element.roundoff;
            assert!(bound < 1e-11, "{name}: {bound:e}");
            assert_eq!(element.bubble_negative, negative, "{name}");
            let k = &element.matrix;
            assert!((k[[0, 1]] + 1.0 / y).abs() <= bound, "{name}: {k:?}");
            assert!((k[[1, 1]] - slope / y).abs() <= bound, "{name}: {k:?}");
            let log_error = (element.coupling_log + y.abs().ln()).abs();
            assert!(log_error <= element.coupling_error, "{name}: {log_error:e}");
            let (right, left) = (element.link(true), element.link(false));
            assert_eq!(right.ii, left.oo);
            assert_eq!(right.oo, left.ii);
            assert_eq!(right.oi, left.oi.t());
        }
        Ok(())
    }

    /// `Y(h)` and `Y′(h)` of `Y″ = W Y`, `Y(0) = 0`, `Y′(0) = 1`, by the
    /// classical Runge–Kutta rule.
    fn integrate(
        w: &dyn Fn(f64) -> Array2<f64>,
        h: f64,
        steps: usize,
    ) -> (Array2<f64>, Array2<f64>) {
        let n = w(0.0).nrows();
        let (mut y, mut v) = (Array2::<f64>::zeros((n, n)), Array2::<f64>::eye(n));
        let dt = h / steps as f64;
        for step in 0..steps {
            let t = step as f64 * dt;
            let (start, middle, end) = (w(t), w(t + 0.5 * dt), w(t + dt));
            let (y1, v1) = (v.clone(), start.dot(&y));
            let (y2, v2) = (
                &v + &(&v1 * (0.5 * dt)),
                middle.dot(&(&y + &(&y1 * (0.5 * dt)))),
            );
            let (y3, v3) = (
                &v + &(&v2 * (0.5 * dt)),
                middle.dot(&(&y + &(&y2 * (0.5 * dt)))),
            );
            let (y4, v4) = (&v + &(&v3 * dt), end.dot(&(&y + &(&y3 * dt))));
            y = y + (y1 + (y2 + y3) * 2.0 + y4) * (dt / 6.0);
            v = v + (v1 + (v2 + v3) * 2.0 + v4) * (dt / 6.0);
        }
        (y, v)
    }

    #[test]
    fn a_coupled_element_matches_an_integrated_solution() -> Result<(), SiError> {
        let h = 0.9;
        let w = |t: f64| {
            let cross = 0.5 * (3.0 * t).sin();
            matrix([[1.0 + t, cross], [cross, 2.0 - t * t]])
        };
        let element = element(14, h, 2, &w)?;
        let (y, slope) = integrate(&w, h, 4000);
        let inverse = solve(&y, &Array2::eye(2))?;
        let link = element.link(true);
        assert!(largest(&(&link.oi + &inverse)) < 1e-12, "{:?}", link.oi);
        assert!(largest(&(&link.ii - &slope.dot(&inverse))) < 1e-12);
        let det = y[[0, 0]] * y[[1, 1]] - y[[0, 1]] * y[[1, 0]];
        assert!((element.coupling_log + det.ln()).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn the_unresolved_part_vanishes_on_polynomials_and_covers_a_jump_or_a_cusp(
    ) -> Result<(), SiError> {
        let h = 0.7;
        for degree in [8, 12, 16, 20] {
            // The nodes of `element`.
            let nodes = degree + 4;
            let rule = gauss_legendre_rule(nodes)?;
            let last = (nodes - LAST_COEFFICIENTS - 1) as i32;
            let smooth = element(degree, h, 1, &|t| {
                scalar(1.0 + (2.0 * t / h - 1.0).powi(last))
            })?;
            assert!(smooth.unresolved < 1e-13, "{:e}", smooth.unresolved);
            // The interpolant at Gauss nodes is the sum of the discrete
            // Legendre coefficients.
            let mean = |w: &dyn Fn(f64) -> f64| -> f64 {
                let coefficients: Vec<f64> = (0..nodes)
                    .map(|l| {
                        (l as f64 + 0.5)
                            * (0..nodes)
                                .map(|q| {
                                    let xi = rule.nodes[q];
                                    rule.weights[q]
                                        * legendre_p_and_deriv(l, xi).0
                                        * w(0.5 * (xi + 1.0) * h)
                                })
                                .sum::<f64>()
                    })
                    .collect();
                let cells = 4000;
                (0..cells)
                    .map(|cell| {
                        let xi = (2 * cell + 1) as f64 / cells as f64 - 1.0;
                        let interpolant: f64 = (0..nodes)
                            .map(|l| coefficients[l] * legendre_p_and_deriv(l, xi).0)
                            .sum();
                        (w(0.5 * (xi + 1.0) * h) - interpolant).abs() / cells as f64
                    })
                    .sum()
            };
            for step in 1..40 {
                let at = h * f64::from(step) / 40.0;
                let shapes: [(&str, Curvature); 3] = [
                    ("jump", Box::new(move |t| if t < at { 1.0 } else { 3.0 })),
                    ("cusp", Box::new(move |t| 1.0 + 5.0 * (t - at).abs())),
                    ("bend", Box::new(move |t| t * t + 4.0 * (t - at).max(0.0))),
                ];
                for (shape, w) in shapes {
                    let unresolved = element(degree, h, 1, &|t| scalar(w(t)))?.unresolved;
                    let missed = h * mean(&w);
                    assert!(
                        unresolved >= missed && unresolved < 40.0 * missed,
                        "{shape} at {at} degree {degree}: {unresolved:e} {missed:e}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn malformed_elements_are_refused() -> Result<(), SiError> {
        assert!(matches!(LobattoRef::new(1, 3), Err(SiError::Value(_))));
        assert!(LobattoRef::new(4, usize::MAX).is_err());
        let reference = LobattoRef::new(4, 3)?;
        let samples = vec![scalar(1.0); reference.nodes.len()];
        for h in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                condense(&reference, h, 1, &samples),
                Err(SiError::Value(_))
            ));
        }
        for (dim, samples) in [(0, &samples[..]), (2, &samples[..]), (1, &samples[1..])] {
            assert!(matches!(
                condense(&reference, 0.5, dim, samples),
                Err(SiError::Value(_))
            ));
        }
        let nan = vec![scalar(f64::NAN); reference.nodes.len()];
        assert!(condense(&reference, 0.5, 1, &nan).is_err());
        assert!(matches!(sweep(&[]), Err(SiError::Value(_))));
        Ok(())
    }

    #[test]
    fn the_inertia_margin_scales_with_the_block_norm() -> Result<(), SiError> {
        let graded =
            |last: f64| Array2::from_diag(&ndarray::Array1::from_vec(vec![1e3, 1.0, 1.0, last]));
        let margin = 4.0 * linalg::EPS * (1e6_f64 + 2.0 + 9e-26).sqrt();
        assert!(3e-13 < margin && margin < 3e-12, "{margin:e}");
        match resolve(&graded(3e-13), DtnStage::Bubble) {
            Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::Bubble,
                value,
                margin: reported,
            })) => {
                assert_eq!(value, 3e-13);
                assert_eq!(reported, margin);
            }
            other => panic!("{:?}", other.map(|r| r.log_abs)),
        }
        for (last, count) in [(3e-12, 0), (-3e-12, 1)] {
            let resolved = resolve(&graded(last), DtnStage::Bubble)?;
            assert_eq!(resolved.negative, count);
            assert!((resolved.log_abs - (1e3_f64.ln() + 3e-12_f64.ln())).abs() < 1e-12);
        }
        let singular = matrix([[1.0, 0.0], [0.0, 1e-300]]);
        assert!(matches!(
            resolve(&singular, DtnStage::Pivot),
            Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                stage: DtnStage::Pivot,
                ..
            }))
        ));
        assert!(resolve(&scalar(f64::NAN), DtnStage::Pivot).is_err());
        Ok(())
    }

    #[test]
    fn a_resolved_block_solves_and_bounds_its_sensitivity_in_every_signature() -> Result<(), SiError>
    {
        let definite = matrix([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]);
        let mixed = matrix([[1.0, 2.0, 0.3], [2.0, -3.0, 0.1], [0.3, 0.1, 5.0]]);
        let b = matrix([[1.0, 0.0], [0.0, 1.0], [5.0, -1.0]]);
        let shift = matrix([[0.3, -0.1, 0.2], [-0.1, 0.1, 0.0], [0.2, 0.0, 0.4]]) * 1e-6;
        let bound = Array2::<f64>::eye(3) * row_sum(&shift);
        for (a, negative) in [(definite.clone(), 0), (-&definite, 3), (mixed, 1)] {
            let resolved = resolve(&a, DtnStage::Pivot)?;
            assert_eq!(resolved.negative, negative);
            let x = resolved.solve(&b)?;
            assert!(largest(&(a.dot(&x) - &b)) < 1e-14, "{x:?}");
            let (form, size) = resolved.form(&b)?;
            assert!(largest(&(&form - &b.t().dot(&x))) < 1e-14, "{form:?}");
            assert!(size >= frobenius(&form));
            // The first-order bound covers an actual perturbation, and its
            // norm of the inverse covers the smallest eigenvalue's.
            let moved = resolve(&(&a + &shift), DtnStage::Pivot)?;
            let (log_error, inverse) = resolved.sensitivity(&bound)?;
            let change = (moved.log_abs - resolved.log_abs).abs();
            assert!(
                change > 0.0 && change <= log_error,
                "{change:e} {log_error:e}"
            );
            let gap = linalg::eigvalsh_values(&row_major(&a), 3)?
                .iter()
                .fold(f64::INFINITY, |m, v| m.min(v.abs()));
            assert!(inverse >= (1.0 - 1e-12) / gap, "{inverse} {gap}");
            assert!(resolved.backward_error() >= gamma(10) * 3.0);
        }
        Ok(())
    }

    #[test]
    fn the_solve_inverts_an_indefinite_block_and_refuses_a_singular_one() -> Result<(), SiError> {
        let a = matrix([[1.0, 2.0], [2.0, -3.0]]);
        let b = matrix([[1.0, 0.0, 5.0], [0.0, 1.0, -1.0]]);
        let x = solve(&a, &b)?;
        assert_eq!(x.dim(), (2, 3));
        assert!((a.dot(&x) - &b).iter().all(|r| r.abs() < 1e-14), "{x:?}");
        assert!(solve(&matrix([[1.0, 2.0], [2.0, 4.0]]), &b).is_err());
        assert!(solve(&matrix([[1.0, f64::NAN], [f64::NAN, 1.0]]), &b).is_err());
        Ok(())
    }

    /// `count` equal elements of constant curvature.
    fn uniform(kappa: f64, h: f64, count: usize) -> Result<Chain, SiError> {
        let element = element(16, h, 1, &|_| scalar(kappa))?;
        assert_eq!(element.bubble_negative, 0);
        sweep(&vec![element.link(true); count])
    }

    #[test]
    fn the_difference_keeps_its_exponent_over_fifty_thousand_decay_lengths() -> Result<(), SiError>
    {
        // `Λ_N − Λ_D = μ tanh μt − μ coth μt = −2μ / sinh 2μt`, here with one
        // decay length per element. It leaves binary64 after 372 of them.
        let (mu, count) = (2.0, 50_000);
        let chain = uniform(mu * mu, 1.0 / mu, count)?;
        for last in [0, 9, 371, 999, 9_999, count - 1] {
            let exact = (2.0 * mu).ln() - log_sinh_positive(2.0 * (last + 1) as f64);
            let delta = &chain.states[last].delta;
            assert_eq!(delta.unit[[0, 0]], -1.0);
            let (log_det, bound) = chain.log_abs_det_delta(last);
            assert!(
                bound < 1e-13 * (last + 1) as f64 + 1e-12,
                "{last}: {bound:e}"
            );
            for log in [delta.log_scale, log_det] {
                assert!((log - exact).abs() <= bound, "{last}: {log} vs {exact}");
            }
        }
        assert_eq!(chain.states[count - 1].delta.value()[[0, 0]], 0.0);
        Ok(())
    }

    #[test]
    fn the_determinants_and_counts_of_a_chain_are_the_closed_ones() -> Result<(), SiError> {
        // Dirichlet at the inner end: `sinh(ωT)/ω` and `cosh ωT`, or their
        // trigonometric counterparts, whose zeros inside the chain are its
        // negative eigenvalues.
        for kappa in [7.3, 1.0, 1e-6, -0.4, -3.1, -7.7] {
            for h in [0.05, 0.31, 0.57] {
                let chain = uniform(kappa, h, 90)?;
                for last in [0, 1, 6, 29, 89] {
                    let omega = f64::abs(kappa).sqrt();
                    let x = omega * h * (last + 1) as f64;
                    let (dirichlet, neumann, counts) = if kappa > 0.0 {
                        let cosh = x + (0.5 + 0.5 * (-2.0 * x).exp()).ln();
                        (log_sinh_positive(x) - omega.ln(), cosh, (0, 0))
                    } else {
                        let turns = x / PI;
                        (
                            (x.sin() / omega).abs().ln(),
                            x.cos().abs().ln(),
                            (turns.floor() as usize, (turns + 0.5).floor() as usize),
                        )
                    };
                    let coupling: f64 = chain.coupling_logs[..=last].iter().sum();
                    let found = [&chain.pivot_logs.dirichlet, &chain.pivot_logs.neumann]
                        .map(|logs| logs[..=last].iter().sum::<f64>() - coupling);
                    let (_, bound) = chain.log_abs_det_delta(last);
                    let error = (found[0] - dirichlet).abs() + (found[1] - neumann).abs();
                    assert!(
                        error <= bound && bound < 1e-8,
                        "κ {kappa} h {h} n {}: {error:e} {bound:e}",
                        last + 1
                    );
                    let negative = &chain.states[last].negative;
                    assert_eq!((negative.dirichlet, negative.neumann), counts);
                }
            }
        }
        Ok(())
    }

    /// A coupled chain of three coordinates; `depth` lowers its curvature.
    fn coupled(depth: f64, count: usize) -> Result<Chain, SiError> {
        let h = 0.4;
        let links = (0..count)
            .map(|e| {
                let start = e as f64 * h;
                let w = move |t: f64| {
                    let t = start + t;
                    let (a, b) = (0.6 * (0.9 * t).sin(), 0.3 * (0.4 * t).cos());
                    matrix([
                        [3.0 - depth + b, a, 0.2],
                        [a, 1.5 - depth, b],
                        [0.2, b, 5.0 + a - depth],
                    ])
                };
                Ok(element(10, h, 3, &w)?.link(true))
            })
            .collect::<Result<Vec<_>, SiError>>()?;
        sweep(&links)
    }

    #[test]
    fn a_share_is_the_product_with_the_difference() -> Result<(), SiError> {
        let columns = Ends {
            dirichlet: matrix([[1.0, 0.2], [-0.4, 0.9], [0.3, -0.5]]),
            neumann: matrix([[0.8, -0.1], [-0.2, 1.1], [0.6, 0.4]]),
        };
        for (depth, metric) in [(0.0, true), (3.5, false)] {
            let chain = coupled(depth, 8)?;
            let exact = Ends {
                dirichlet: 0.0,
                neumann: 0.0,
            };
            for last in 0..8 {
                let state = &chain.states[last];
                let share = chain.share(last, &columns, &exact)?;
                let direct = columns
                    .dirichlet
                    .t()
                    .dot(&state.delta.value())
                    .dot(&columns.neumann);
                let size = frobenius(&direct);
                for ((i, j), unit) in share.unit.indexed_iter() {
                    let scale = (share.left[i] + share.right[j]).exp();
                    let error = (unit * scale - direct[[i, j]]).abs();
                    let bound = share.error[[i, j]] * scale;
                    assert!(error <= bound + 1e-13 * size, "{last} {error:e} {bound:e}");
                    assert!(bound < 1e-8 * size, "{last} {bound:e} {size:e}");
                }
                for (image, columns) in [
                    (&share.images.dirichlet, &columns.dirichlet),
                    (&share.images.neumann, &columns.neumann),
                ] {
                    let direct = state.delta.value().dot(columns);
                    let found = Array2::from_shape_fn((3, 2), |(row, j)| {
                        image.unit[[row, j]] * image.logs[j].exp()
                    });
                    assert!(largest(&(&found - &direct)) < 1e-12 * frobenius(&direct));
                }
                // `det(−Δ)` has the parity of its negative eigenvalues.
                let (negative, log) = {
                    let resolved = resolve(&-state.delta.value(), DtnStage::Pivot)?;
                    (resolved.negative, resolved.log_abs)
                };
                assert!((chain.log_abs_det_delta(last).0 - log).abs() < 1e-9);
                let pivots = state.negative.dirichlet + state.negative.neumann;
                assert_eq!(negative % 2, pivots % 2);
            }
            assert_eq!(chain.states[7].negative.neumann == 0, metric);
        }
        Ok(())
    }

    #[test]
    fn a_fast_mode_keeps_its_precision_until_its_bound_gives_it_up() -> Result<(), SiError> {
        // Two rotated constant modes. The part of the fast one alone is
        // `−2ω/sinh 2ωt`, while the slow one dominates `Δ` by `e^{2(ω−ω_s)t}`.
        let (slow, fast, angle) = (0.7_f64, 2.0_f64, 0.6_f64);
        let (c, s) = (angle.cos(), angle.sin());
        let w = matrix([
            [
                c * c * slow * slow + s * s * fast * fast,
                c * s * (slow * slow - fast * fast),
            ],
            [
                c * s * (slow * slow - fast * fast),
                s * s * slow * slow + c * c * fast * fast,
            ],
        ]);
        let (h, count) = (0.5, 100);
        let element = element(14, h, 2, &|_| w.clone())?;
        let chain = sweep(&vec![element.link(true); count])?;
        let columns = Ends {
            dirichlet: matrix([[-s], [c]]),
            neumann: matrix([[-s], [c]]),
        };
        let start = Ends {
            dirichlet: linalg::EPS,
            neumann: linalg::EPS,
        };
        let mut resolved = 0.0;
        for last in 0..count {
            let t = h * (last + 1) as f64;
            let share = chain.share(last, &columns, &start)?;
            let exact = (2.0 * fast).ln() - log_sinh_positive(2.0 * fast * t);
            let truth = -(exact - share.left[0] - share.right[0]).exp();
            let (unit, error) = (share.unit[[0, 0]], share.error[[0, 0]]);
            assert!(
                (unit - truth).abs() <= error,
                "t {t}: {unit} {truth} {error:e}"
            );
            if error < 1e-3 * unit.abs() {
                resolved = (fast - slow) * t;
            }
        }
        // An admixture `ε` of the slow mode in both columns enters by its
        // square, which grows by `e^{2(ω−ω_s)t}` relative to the fast mode. From
        // ε = 2⁻⁵³ it reaches 1e-3 at 33.3, a first-order bound at 23.0.
        assert!((24.0..33.3).contains(&resolved), "{resolved}");
        Ok(())
    }
}
