//! Pluggable linear algebra for the bordered continuation corrector.
//!
//! [`crate::cold_ln_kappa_with_solver`] solves each arclength Newton step
//! `[J, R_λ; wᵀ, t_λ] (δq, δλ) = (r, c)` by one Krylov run. [`BorderedSolver`]
//! chooses that run: a right preconditioner, a restart, the forcing term and
//! a per-iteration observer. Its default is the unpreconditioned, unrestarted
//! GMRES of [`crate::cold_ln_kappa`], bit for bit, and an observer alone keeps
//! that GMRES.
//!
//! A preconditioner or a restart moves the run to [`rgmin::fgmres`], with the
//! preconditioner applied on the right. The minimised residual is then the
//! residual of the corrector's own equilibrated system, so the stopping test,
//! the certified merit decrease `rel · ‖b‖` and the Newton target read the
//! same norm with or without a preconditioner. A left preconditioner would
//! minimise `‖M⁻¹(b − A x)‖` and certify a different quantity. The flexible
//! variant also lets the preconditioner change between iterations.
//!
//! The flexible run accepts a correction only on a recomputed `‖b − A y‖`,
//! one bordered product per restart cycle, never on its Givens estimate. The
//! Newton record marks such a step's linear residual as true. The default
//! GMRES keeps its estimate and its record says so.

use std::num::NonZeroUsize;

use crate::error::SiError;
use crate::linalg::{self, SpdFactor};
use crate::pes::Pes;

/// The bordered Jacobian of one arclength Newton step in mass-weighted
/// cosine coefficients, index `k · d + a` for mode `k` and coordinate `a`.
///
/// The orbit block is `J = Π (K ⊗ I + Σ_t ω_t c_t c_tᵀ ⊗ M^{-1/2} H(x_t) M^{-1/2}) Π`:
/// `K` is the kinetic Gram matrix, `ω_t` and `c_t = (cos kφ_t)_k` are the
/// quadrature weight and cosines at node `t`, `H(x_t)` is the Cartesian
/// Hessian at the node geometry and `Π` removes the orthonormal `rigid`
/// basis. The border is `column = R_λ`, `row = w` and `corner = t_λ`.
pub struct BorderedOperator<'a> {
    /// The orbit solve this operator belongs to. Every call of
    /// [`crate::cold_ln_kappa_with_solver`] draws a value no other call in
    /// the process has, so state a preconditioner keeps for one solve is
    /// never taken for another.
    pub run: u64,
    /// Count of corrector calls before this one in the run. Operators with
    /// the same `run` and `corrector` are the Newton steps of one corrector.
    pub corrector: usize,
    /// Newton step inside the corrector, from zero.
    pub newton_step: usize,
    pub k_count: usize,
    pub masses: &'a [f64],
    /// `K`, `k_count × k_count` row-major.
    pub kinetic: &'a [f64],
    /// `ω_t`, one per node.
    pub node_weights: &'a [f64],
    /// `cos kφ_t`, `nodes × k_count` row-major.
    pub node_cosines: &'a [f64],
    /// Cartesian `x_t`, `nodes × d` row-major.
    pub node_geometry: &'a [f64],
    pub rigid: &'a [Vec<f64>],
    pub column: &'a [f64],
    pub row: &'a [f64],
    pub corner: f64,
}

/// An approximate inverse of a [`BorderedOperator`], applied on the right.
///
/// `prepare` is called before every bordered Krylov run with that run's
/// operator; `apply` then maps `(top, border)` to an approximation of
/// `[J, R_λ; wᵀ, t_λ]⁻¹ (top, border)`. Neither may call the surface: the
/// corrector counts every Hessian product it makes and the preconditioner is
/// outside that count. A preconditioner that keeps state between runs must
/// key it on the operator data it depends on.
pub trait BorderedPreconditioner {
    fn prepare(&mut self, operator: &BorderedOperator<'_>) -> Result<(), SiError>;
    fn apply(&mut self, top: &[f64], border: f64) -> Result<(Vec<f64>, f64), SiError>;
}

impl<T: BorderedPreconditioner + ?Sized> BorderedPreconditioner for &mut T {
    fn prepare(&mut self, operator: &BorderedOperator<'_>) -> Result<(), SiError> {
        (**self).prepare(operator)
    }

    fn apply(&mut self, top: &[f64], border: f64) -> Result<(Vec<f64>, f64), SiError> {
        (**self).apply(top, border)
    }
}

/// Inexact-Newton forcing for the corrector's linear solves.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Forcing {
    /// The quadratic-model rule of [`crate::cold_ln_kappa`].
    #[default]
    Derived,
    /// [`rgmin::EisenstatWalker`] choice 2 after the first Newton step of
    /// each corrector. Both residuals of its ratio belong to one corrector,
    /// so it is never carried across correctors, and its oversolving bound
    /// reads the Newton target `τ`. The first step, and any step where the
    /// rule leaves `(0, 1)`, keeps the derived rule. The Newton target is
    /// never changed.
    EisenstatWalker(rgmin::EisenstatWalker),
}

impl Forcing {
    /// The relative tolerance of a linear solve at residual `g`. `previous`
    /// is `(‖F_{k−1}‖, η_{k−1})` of the same corrector and `derived` the
    /// default rule's value.
    pub(crate) fn tolerance(
        &self,
        g: f64,
        previous: Option<(f64, f64)>,
        target: f64,
        derived: f64,
    ) -> Result<f64, SiError> {
        Ok(match self {
            Forcing::Derived => derived,
            Forcing::EisenstatWalker(rule) => rule.forcing(g, previous, target)?.unwrap_or(derived),
        })
    }
}

/// One residual of one bordered Krylov run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BorderedIteration {
    /// Bordered runs before this one in the orbit solve.
    pub solve: usize,
    pub corrector: usize,
    pub newton_step: usize,
    /// Arnoldi steps so far in this run. Zero is the starting residual,
    /// after the recycled correction.
    pub iteration: usize,
    /// `‖b − A y‖` in the equilibrated norm the stopping test reads.
    pub residual: f64,
    /// `residual` was recomputed from `b − A y`: the starting residual and
    /// the close of every flexible cycle. Otherwise it is a Givens estimate.
    pub exact: bool,
    /// `residual / ‖b‖`.
    pub relative: f64,
    /// The relative residual this run stops at.
    pub tolerance: f64,
    /// Orbit Hessian products of the solve so far, all corrector work included.
    pub hvps: u64,
}

/// Restart of the bordered flexible GMRES.
///
/// Every `length` Arnoldi steps a cycle closes on its recomputed residual,
/// one bordered product, and the next cycle starts from it. The run stops
/// after `products` products in total, the closing ones included, or after
/// `stagnation` consecutive cycles that do not lower the residual; the
/// corrector then refuses the step. The budget is the caller's: a restarted
/// Krylov run has no dimension bound on its products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Restart {
    pub length: usize,
    pub products: usize,
    /// `None` stops a run that does not converge only at `products`.
    pub stagnation: Option<NonZeroUsize>,
}

/// Controls of the bordered corrector. [`Default`] is the production solve.
#[derive(Default)]
pub struct BorderedSolver<'a> {
    pub preconditioner: Option<Box<dyn BorderedPreconditioner + 'a>>,
    /// Restart of the flexible GMRES. `None` runs one cycle as long as the
    /// system has unknowns, then its closing residual.
    pub restart: Option<Restart>,
    pub forcing: Forcing,
    pub observer: Option<BorderedObserver<'a>>,
}

/// Receives every [`BorderedIteration`] of the corrector's linear solves.
pub type BorderedObserver<'a> = Box<dyn FnMut(&BorderedIteration) + 'a>;

impl BorderedSolver<'_> {
    /// No option changes the Krylov run, so the production GMRES runs.
    pub(crate) fn plain(&self) -> bool {
        self.preconditioner.is_none() && self.restart.is_none()
    }
}

/// A Cartesian geometry and the dense `d × d` Hessian there.
#[derive(Clone, Debug)]
pub struct Anchor {
    pub geometry: Vec<f64>,
    pub hessian: Vec<f64>,
}

/// How a node takes its Hessian from the anchors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnchorRule {
    /// The anchor nearest in the mass-weighted distance.
    #[default]
    Nearest,
    /// The two nearest anchors, weighted linearly by the distance to the other.
    Interpolated,
}

/// The operator family a factor was built for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Family {
    run: u64,
    corrector: usize,
    k_count: usize,
}

struct Factored {
    family: Family,
    factor: SpdFactor,
}

struct Border {
    solved_column: Vec<f64>,
    row: Vec<f64>,
    schur: f64,
}

/// Block preconditioner from dense Hessians at a few anchor geometries.
///
/// Each anchor Hessian `H_a` is symmetrised and mass-weighted,
/// `W_a = M^{-1/2} ½(H_a + H_aᵀ) M^{-1/2}`, and replaced by its modulus
/// `|W_a| = V |Λ| Vᵀ`. A node at `x_t` takes `|W_a|` of its nearest anchor or
/// the distance-weighted mix of its two nearest. The orbit block is then
/// `Ĵ = K ⊗ I + Σ_a G_a ⊗ |W_a|`, `G_a = Σ_t ω_t ω_{t,a} c_t c_tᵀ`, the
/// structure of [`BorderedOperator`] with one reflected Hessian per node.
///
/// The modulus is the shift: every negative curvature is replaced by its own
/// magnitude, the reflection the saddle preconditioner of
/// [`crate::cold_ln_kappa`] applies to `|Λ|`, so no constant floor enters and
/// a zero curvature stays zero.
///
/// `K`, every `G_a` and every `|W_a|` are positive semidefinite, so each
/// Kronecker term and their sum `Ĵ` are too. `K` vanishes only on the
/// constant mode `e₀`, and `G_a e₀` has the positive first entry
/// `Σ_t ω_t ω_{t,a}` for an anchor some node weights, so the kernel of `Ĵ` is
/// `e₀ ⊗ ⋂_a ker W_a` over those anchors. Rigid directions are closed by
/// `Π Ĵ Π + σ Q Qᵀ` with `σ` the largest diagonal entry of `Π Ĵ Π`, which
/// carries the matrix's own scale. That closed matrix is definite exactly when
/// the kernel of `Ĵ` meets the range of `Π` only at zero; a curvature that
/// every weighted anchor lacks outside the rigid span, such as a floppy mode,
/// leaves it singular. Definiteness is therefore not assumed but checked: the
/// matrix is Cholesky-factored and a factorization that fails is a refusal.
///
/// The border is eliminated by its Schur complement
/// `s = t_λ − wᵀ Ĵ⁻¹ R_λ`, refused when it is zero or not finite. Applying the
/// preconditioner is two triangular solves and no Hessian product.
///
/// `Ĵ` is factored at the first Newton step of a corrector and reused by its
/// later steps, whose nodes have moved: a lagged preconditioner, which the
/// flexible run's recomputed residual keeps out of the certificate. The
/// factor is keyed on [`BorderedOperator::run`], the corrector and the basis
/// size, and a change of masses discards it, so an operator of another solve,
/// corrector or system is never preconditioned with it. The border solve
/// `Ĵ⁻¹ R_λ` is redone for every run.
pub struct AnchorBlockPreconditioner {
    anchors: Vec<Anchor>,
    rule: AnchorRule,
    reflected: Option<(Vec<f64>, Vec<Vec<f64>>)>,
    factored: Option<Factored>,
    border: Option<Border>,
    factorizations: usize,
}

impl AnchorBlockPreconditioner {
    pub fn new(anchors: Vec<Anchor>, rule: AnchorRule) -> Result<Self, SiError> {
        let Some(first) = anchors.first() else {
            return Err(SiError::value(
                "the block preconditioner needs at least one anchor",
            ));
        };
        let d = first.geometry.len();
        if d == 0 {
            return Err(SiError::value("an anchor geometry is empty"));
        }
        for anchor in &anchors {
            if anchor.geometry.len() != d || anchor.hessian.len() != d * d {
                return Err(SiError::value(
                    "every anchor needs a d-geometry and a d × d Hessian",
                ));
            }
            if anchor
                .geometry
                .iter()
                .chain(&anchor.hessian)
                .any(|v| !v.is_finite())
            {
                return Err(SiError::value(
                    "an anchor geometry or Hessian is not finite",
                ));
            }
        }
        Ok(Self {
            anchors,
            rule,
            reflected: None,
            factored: None,
            border: None,
            factorizations: 0,
        })
    }

    /// Dense factorizations of `Ĵ` so far, one per corrector that used it.
    pub fn factorizations(&self) -> usize {
        self.factorizations
    }

    /// Discard the factor and the border, so the next `prepare` rebuilds both.
    pub fn invalidate(&mut self) {
        self.factored = None;
        self.border = None;
    }

    fn reflect(&mut self, masses: &[f64]) -> Result<(), SiError> {
        if matches!(&self.reflected, Some((m, _)) if m.as_slice() == masses) {
            return Ok(());
        }
        self.invalidate();
        let d = masses.len();
        if self.anchors[0].geometry.len() != d {
            return Err(SiError::value(
                "the anchors do not match the system's coordinates",
            ));
        }
        if masses.iter().any(|m| !(*m > 0.0 && m.is_finite())) {
            return Err(SiError::value("a mass is not finite and positive"));
        }
        let mut blocks = Vec::with_capacity(self.anchors.len());
        for anchor in &self.anchors {
            let mut w = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..d {
                    let h = 0.5 * (anchor.hessian[i * d + j] + anchor.hessian[j * d + i]);
                    w[i * d + j] = h / (masses[i] * masses[j]).sqrt();
                }
            }
            let (values, vectors) = linalg::eigh(&w, d)?;
            let mut modulus = vec![0.0; d * d];
            for (m, value) in values.iter().enumerate() {
                let size = value.abs();
                for i in 0..d {
                    let left = size * vectors[i * d + m];
                    for j in 0..d {
                        modulus[i * d + j] += left * vectors[j * d + m];
                    }
                }
            }
            blocks.push(modulus);
        }
        self.reflected = Some((masses.to_vec(), blocks));
        Ok(())
    }

    /// `(anchor, weight)` pairs of one node.
    fn weights(&self, masses: &[f64], x: &[f64]) -> Vec<(usize, f64)> {
        let mut distances: Vec<(usize, f64)> = self
            .anchors
            .iter()
            .enumerate()
            .map(|(a, anchor)| {
                let s: f64 = x
                    .iter()
                    .zip(&anchor.geometry)
                    .zip(masses)
                    .map(|((xi, ai), m)| m * (xi - ai) * (xi - ai))
                    .sum();
                (a, s.sqrt())
            })
            .collect();
        distances.sort_by(|l, r| l.1.total_cmp(&r.1));
        let (near, d_near) = distances[0];
        match (self.rule, distances.get(1)) {
            (AnchorRule::Interpolated, Some(&(far, d_far))) if d_near > 0.0 => {
                let total = d_near + d_far;
                vec![(near, d_far / total), (far, d_near / total)]
            }
            _ => vec![(near, 1.0)],
        }
    }

    fn assemble(&self, op: &BorderedOperator<'_>) -> Result<Vec<f64>, SiError> {
        let (k_count, d) = (op.k_count, op.masses.len());
        let n = k_count * d;
        let nodes = op.node_weights.len();
        if op.kinetic.len() != k_count * k_count
            || op.node_cosines.len() != nodes * k_count
            || op.node_geometry.len() != nodes * d
            || op.column.len() != n
            || op.row.len() != n
        {
            return Err(SiError::value(
                "the bordered operator data do not match its basis",
            ));
        }
        let Some((_, blocks)) = &self.reflected else {
            return Err(SiError::runtime("the anchor blocks were not reflected"));
        };
        let mut grams = vec![vec![0.0; k_count * k_count]; self.anchors.len()];
        for t in 0..nodes {
            let c = &op.node_cosines[t * k_count..(t + 1) * k_count];
            for (a, share) in self.weights(op.masses, &op.node_geometry[t * d..(t + 1) * d]) {
                let w = op.node_weights[t] * share;
                let gram = &mut grams[a];
                for k in 0..k_count {
                    let left = w * c[k];
                    for l in 0..k_count {
                        gram[k * k_count + l] += left * c[l];
                    }
                }
            }
        }
        let mut matrix = vec![0.0; n * n];
        for k in 0..k_count {
            for l in 0..k_count {
                let kin = op.kinetic[k * k_count + l];
                for a in 0..d {
                    matrix[(k * d + a) * n + l * d + a] += kin;
                }
                for (gram, block) in grams.iter().zip(blocks) {
                    let g = gram[k * k_count + l];
                    if g == 0.0 {
                        continue;
                    }
                    for a in 0..d {
                        let row = (k * d + a) * n + l * d;
                        for b in 0..d {
                            matrix[row + b] += g * block[a * d + b];
                        }
                    }
                }
            }
        }
        if op.rigid.is_empty() {
            return Ok(matrix);
        }
        if op.rigid.iter().any(|q| q.len() != n) {
            return Err(SiError::value(
                "a rigid direction does not match the bordered operator",
            ));
        }
        let mut projected = project_symmetric(&matrix, n, op.rigid);
        let mut sigma = 0.0_f64;
        for i in 0..n {
            sigma = sigma.max(projected[i * n + i].abs());
        }
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(SiError::runtime(
                "the projected block preconditioner has no positive scale",
            ));
        }
        for q in op.rigid {
            for i in 0..n {
                let left = sigma * q[i];
                for j in 0..n {
                    projected[i * n + j] += left * q[j];
                }
            }
        }
        Ok(projected)
    }

    fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, SiError> {
        let factored = self.factored.as_ref().ok_or_else(|| {
            SiError::runtime("the block preconditioner was applied before it was prepared")
        })?;
        linalg::solve_positive_definite(&factored.factor, rhs)
    }
}

impl BorderedPreconditioner for AnchorBlockPreconditioner {
    fn prepare(&mut self, op: &BorderedOperator<'_>) -> Result<(), SiError> {
        self.border = None;
        self.reflect(op.masses)?;
        let family = Family {
            run: op.run,
            corrector: op.corrector,
            k_count: op.k_count,
        };
        if !matches!(&self.factored, Some(f) if f.family == family) {
            self.factored = None;
            let matrix = self.assemble(op)?;
            let factor = linalg::factor_positive_definite(&matrix, op.k_count * op.masses.len())?;
            self.factored = Some(Factored { family, factor });
            self.factorizations += 1;
        }
        let solved_column = self.solve(op.column)?;
        let coupling: f64 = op.row.iter().zip(&solved_column).map(|(w, z)| w * z).sum();
        let schur = op.corner - coupling;
        if !(schur.is_finite() && schur != 0.0) {
            return Err(SiError::runtime(
                "the bordered preconditioner's Schur complement vanished",
            ));
        }
        self.border = Some(Border {
            solved_column,
            row: op.row.to_vec(),
            schur,
        });
        Ok(())
    }

    fn apply(&mut self, top: &[f64], border: f64) -> Result<(Vec<f64>, f64), SiError> {
        let mut z = self.solve(top)?;
        let b = self
            .border
            .as_ref()
            .ok_or_else(|| SiError::runtime("the block preconditioner has no border"))?;
        let coupling: f64 = b.row.iter().zip(&z).map(|(w, v)| w * v).sum();
        let last = (border - coupling) / b.schur;
        for (slot, column) in z.iter_mut().zip(&b.solved_column) {
            *slot -= last * column;
        }
        Ok((z, last))
    }
}

/// `P A P`, with `P = I − BBᵀ` for orthonormal `B`, then symmetrized.
fn project_symmetric(matrix: &[f64], n: usize, basis: &[Vec<f64>]) -> Vec<f64> {
    let rank = basis.len();
    let mut image = vec![0.0; rank * n];
    for (r, q) in basis.iter().enumerate() {
        for i in 0..n {
            image[r * n + i] = (0..n).map(|j| matrix[i * n + j] * q[j]).sum();
        }
    }
    let mut gram = vec![0.0; rank * rank];
    for l in 0..rank {
        for r in 0..rank {
            gram[l * rank + r] = (0..n).map(|i| basis[l][i] * image[r * n + i]).sum();
        }
    }
    let mut out = matrix.to_vec();
    for i in 0..n {
        for j in 0..n {
            let mut value = out[i * n + j];
            for l in 0..rank {
                value -= basis[l][i] * image[l * n + j] + image[l * n + i] * basis[l][j];
                for r in 0..rank {
                    value += basis[l][i] * gram[l * rank + r] * basis[r][j];
                }
            }
            out[i * n + j] = value;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (out[i * n + j] + out[j * n + i]);
            out[i * n + j] = mean;
            out[j * n + i] = mean;
        }
    }
    out
}

/// Central-difference Hessian from `2d` gradients in one batch, symmetrised.
///
/// `step` is the Cartesian displacement of every coordinate; the caller
/// chooses it for its surface's gradient noise. The batch is one
/// [`Pes::evaluate`] call, so it costs `2d` gradients and no Hessian product.
pub fn central_difference_hessian<P: Pes>(
    pes: &mut P,
    x: &[f64],
    step: f64,
) -> Result<Vec<f64>, SiError> {
    let d = x.len();
    if d == 0 {
        return Err(SiError::value("the Hessian geometry is empty"));
    }
    if !(step.is_finite() && step > 0.0) {
        return Err(SiError::value(
            "the difference step is not finite and positive",
        ));
    }
    let mut batch = Vec::with_capacity(2 * d * d);
    for j in 0..d {
        for sign in [1.0, -1.0] {
            let mut y = x.to_vec();
            y[j] += sign * step;
            batch.extend_from_slice(&y);
        }
    }
    let gradient = pes
        .evaluate(&batch, 2 * d, d, 1)
        .gradient
        .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
    if gradient.len() != 2 * d * d {
        return Err(SiError::value("the gradient batch has the wrong length"));
    }
    let mut hessian = vec![0.0; d * d];
    for j in 0..d {
        let plus = &gradient[(2 * j) * d..(2 * j + 1) * d];
        let minus = &gradient[(2 * j + 1) * d..(2 * j + 2) * d];
        for i in 0..d {
            hessian[i * d + j] = (plus[i] - minus[i]) / (2.0 * step);
        }
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let mean = 0.5 * (hessian[i * d + j] + hessian[j * d + i]);
            hessian[i * d + j] = mean;
            hessian[j * d + i] = mean;
        }
    }
    if hessian.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime("the difference Hessian is not finite"));
    }
    Ok(hessian)
}
