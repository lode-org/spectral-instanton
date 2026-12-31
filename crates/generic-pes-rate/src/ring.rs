//! Finite-bead ring action, its Hessian, and a stationary-point search.
//!
//! The cosine spectral orbit is a different discretization. Bead positions
//! here are varied until the projected action gradient is small. A path that
//! only samples a cosine series is not accepted as an instanton.

use ndarray::{ArrayView1, ArrayView2};
use rgmin::vecops::{dot_slice, nrm2_slice};
use rgsaddle::eigensolve::{relative_zero_tolerance, solve_dense};
use rgsaddle::SaddleError;

use crate::logdet::{assemble_cyclic, jacobi_sym, Spectrum};
use crate::pes::Pes;
use crate::GenericPesError;

#[derive(Clone, Debug)]
pub struct Ring {
    pub beads: usize,
    pub dof: usize,
    pub beta: f64,
    pub masses: Vec<f64>,
    pub x: Vec<f64>,
}

impl Ring {
    pub fn beta_n(&self) -> f64 {
        self.beta / self.beads as f64
    }

    pub fn index(&self, bead: usize, dof: usize) -> usize {
        bead * self.dof + dof
    }

    /// Kinetic invariant `S0 = Σ m |Δx|^2 / β_N`.
    ///
    /// This is the bead form of `∫ m xdot^2 dτ`. It is not the total action.
    pub fn kinetic_s0(&self) -> f64 {
        let bn = self.bead_bn();
        bn / self.beta_n()
    }

    pub fn bead_bn(&self) -> f64 {
        let mut bn = 0.0;
        for bead in 0..self.beads {
            let nxt = (bead + 1) % self.beads;
            for a in 0..self.dof {
                let dx = self.x[self.index(nxt, a)] - self.x[self.index(bead, a)];
                bn += self.masses[a] * dx * dx;
            }
        }
        bn
    }

    pub fn action<P: Pes>(&self, pes: &mut P, v_ref: f64) -> f64 {
        let beta_n = self.beta_n();
        let spring = 0.5 * self.bead_bn() / beta_n;
        let mut pot = 0.0;
        let out = pes.evaluate(&self.x, self.beads, self.dof, 0);
        for e in out.energy {
            pot += e - v_ref;
        }
        spring + beta_n * pot
    }

    /// Action gradient, dS/dx. The potential piece uses dV/dx.
    pub fn gradient<P: Pes>(&self, pes: &mut P) -> Vec<f64> {
        let beta_n = self.beta_n();
        let out = pes.evaluate(&self.x, self.beads, self.dof, 1);
        let mut g = vec![0.0; self.beads * self.dof];
        for bead in 0..self.beads {
            let prv = (bead + self.beads - 1) % self.beads;
            let nxt = (bead + 1) % self.beads;
            for a in 0..self.dof {
                let m = self.masses[a];
                let x = self.x[self.index(bead, a)];
                let xp = self.x[self.index(prv, a)];
                let xn = self.x[self.index(nxt, a)];
                let spring = (m / beta_n) * (2.0 * x - xp - xn);
                let pot = beta_n * out.gradient[self.index(bead, a)];
                g[self.index(bead, a)] = spring + pot;
            }
        }
        g
    }

    /// [`Ring::gradient`] without its part along `vectors`, which are
    /// orthonormal in the mass-weighted coordinates `√m x`, as
    /// [`global_translations`] and [`time_shift_vector`] are.
    ///
    /// A gradient there is `dS/dx / √m`. The result is `dS/dx` again.
    pub fn projected_gradient<P: Pes>(&self, pes: &mut P, vectors: &[Vec<f64>]) -> Vec<f64> {
        let roots: Vec<f64> = self.masses.iter().map(|m| m.sqrt()).collect();
        let weighted: Vec<f64> = self
            .gradient(pes)
            .iter()
            .zip(roots.iter().cycle())
            .map(|(g, root)| g / root)
            .collect();
        project_gradient(&weighted, vectors)
            .iter()
            .zip(roots.iter().cycle())
            .map(|(g, root)| g * root)
            .collect()
    }

    /// Mass-weighted ring dynamical matrix used by the bead fluctuation formula.
    ///
    /// Diagonal block `i` is `H_i / sqrt(m m) + 2 spring I`, with the symmetric
    /// part of the Hessian `H_i`.
    /// Neighbor blocks are `-spring I`, with `spring = 1/β_N^2`.
    /// Mass weighting is applied once.
    pub fn dynamical_matrix<P: Pes>(&self, pes: &mut P) -> (Vec<Vec<f64>>, f64) {
        let n = self.dof;
        let spring = 1.0 / self.beta_n().powi(2);
        let out = pes.evaluate(&self.x, self.beads, n, 2);
        let mut diag = Vec::with_capacity(self.beads);
        for bead in 0..self.beads {
            let mut block = vec![0.0; n * n];
            for a in 0..n {
                for b in 0..n {
                    let h = 0.5
                        * (out.hessian[(bead * n + a) * n + b]
                            + out.hessian[(bead * n + b) * n + a]);
                    block[a * n + b] = h / (self.masses[a] * self.masses[b]).sqrt();
                }
                block[a * n + a] += 2.0 * spring;
            }
            diag.push(block);
        }
        (diag, spring)
    }
}

/// Which rigid motions belong to the coordinates.
///
/// [`RigidFrame::Internal`] is a non-Cartesian surface or an anchored block.
/// A coordinate count divisible by three does not select a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigidFrame {
    Internal,
    /// Free molecule. Two atoms, and `linear`, have two rotations.
    Molecule {
        linear: bool,
    },
    /// Periodic cell: translations only.
    Periodic,
}

/// Translational plus rotational rigid motions. The bead Hessian path removes
/// only the translations; this count is what a free frame has.
pub const fn rigid_mode_count(frame: RigidFrame, atoms: usize) -> usize {
    match frame {
        RigidFrame::Internal => 0,
        RigidFrame::Periodic => {
            if atoms == 0 {
                0
            } else {
                3
            }
        }
        RigidFrame::Molecule { linear } => {
            if atoms == 0 {
                0
            } else if atoms == 1 {
                3
            } else if linear || atoms == 2 {
                5
            } else {
                6
            }
        }
    }
}

pub const fn rigid_translations(frame: RigidFrame, atoms: usize) -> usize {
    match frame {
        RigidFrame::Internal => 0,
        RigidFrame::Periodic | RigidFrame::Molecule { .. } => {
            if atoms == 0 {
                0
            } else {
                3
            }
        }
    }
}

/// Atom count of a rigid frame.
///
/// [`RigidFrame::Internal`] has no rigid motion, so a non-Cartesian count is
/// zero atoms. A molecule or a periodic cell refuses unless there are three
/// coordinates per atom.
pub fn frame_atoms(frame: RigidFrame, d: usize) -> Result<usize, GenericPesError> {
    match frame {
        RigidFrame::Internal => Ok(0),
        RigidFrame::Periodic | RigidFrame::Molecule { .. } => {
            if d > 0 && d % 3 == 0 {
                Ok(d / 3)
            } else {
                Err(GenericPesError::InvalidInput(
                    "a molecule or periodic cell has three coordinates per atom".to_owned(),
                ))
            }
        }
    }
}

pub fn global_translations(
    ring: &Ring,
    frame: RigidFrame,
) -> Result<Vec<Vec<f64>>, GenericPesError> {
    let n_atom = frame_atoms(frame, ring.dof)?;
    if rigid_translations(frame, n_atom) == 0 {
        return Ok(Vec::new());
    }
    let mut vecs = Vec::new();
    for axis in 0..3 {
        let mut v = vec![0.0; ring.beads * ring.dof];
        for bead in 0..ring.beads {
            for atom in 0..n_atom {
                let dof = atom * 3 + axis;
                // Mass-weighted component. One vector for the whole ring,
                // not one vector per bead.
                v[ring.index(bead, dof)] = ring.masses[dof].sqrt();
            }
        }
        let norm = nrm2_slice(&v);
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
            vecs.push(v);
        }
    }
    Ok(vecs)
}

pub fn time_shift_vector(ring: &Ring) -> Vec<f64> {
    let mut v = vec![0.0; ring.beads * ring.dof];
    let beta_n = ring.beta_n();
    for bead in 0..ring.beads {
        let nxt = (bead + 1) % ring.beads;
        let prv = (bead + ring.beads - 1) % ring.beads;
        for a in 0..ring.dof {
            let speed = (ring.x[ring.index(nxt, a)] - ring.x[ring.index(prv, a)]) / (2.0 * beta_n);
            v[ring.index(bead, a)] = ring.masses[a].sqrt() * speed;
        }
    }
    let norm = nrm2_slice(&v);
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

/// `gradient` without its part along the orthonormal `vectors`. Both are in the
/// same coordinates; [`Ring::projected_gradient`] is the one for `dS/dx` and
/// mass-weighted vectors.
pub fn project_gradient(gradient: &[f64], vectors: &[Vec<f64>]) -> Vec<f64> {
    let mut g = gradient.to_vec();
    for q in vectors {
        let dot = dot_slice(&g, q);
        for (gi, qi) in g.iter_mut().zip(q) {
            *gi -= dot * qi;
        }
    }
    g
}

#[derive(Clone, Debug)]
pub struct Fluctuation {
    pub log_abs_kept: f64,
    pub n_negative_kept: usize,
    pub n_removed: usize,
    pub removed_abs: Vec<f64>,
    pub gap_ratio: f64,
    pub time_overlap: f64,
    pub used_block_logdet: bool,
    pub time_residual: f64,
    pub eigen_error_bound: f64,
    /// Bound on the rounding error of `log_abs_kept`. It is infinite when there
    /// is no `time` vector and a bead has a curvature that is not positive.
    pub log_det_error_bound: f64,
    pub certified_gap: f64,
}

/// Spectrum of the dynamical matrix after removing structural projectors.
///
/// Translations, when supplied, are the three whole-ring vectors.
/// The time-shift vector is removed only when `remove_time` is set, and only
/// after its overlap with the softest remaining mode is large and separated
/// from the next eigenvalue. A small gap returns an error.
pub fn fluctuation(
    dyn_diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    projectors: &[Vec<f64>],
    time: Option<&[f64]>,
) -> Result<Fluctuation, GenericPesError> {
    Ok(crate::block_score::score_blocks(dyn_diag, n, spring, projectors, time, None)?.into())
}

impl From<crate::block_score::BlockScore> for Fluctuation {
    fn from(scored: crate::block_score::BlockScore) -> Self {
        Self {
            log_abs_kept: scored.log_abs_kept,
            n_negative_kept: scored.n_negative_kept,
            n_removed: scored.n_removed,
            removed_abs: scored.removed_abs,
            gap_ratio: scored.gap_ratio,
            time_overlap: scored.time_overlap,
            used_block_logdet: true,
            time_residual: scored.time_residual,
            eigen_error_bound: scored.eigen_error_bound,
            log_det_error_bound: scored.log_det_error_bound,
            certified_gap: scored.certified_gap,
        }
    }
}

pub fn max_abs(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

/// Block index-1 refinement. The name is kept for callers; the step is not a
/// dense minimum search and it does not stop at 1024 coordinates.
pub fn optimize<P: Pes>(
    ring: &mut Ring,
    pes: &mut P,
    translations: &[Vec<f64>],
    tol: f64,
) -> Result<f64, GenericPesError> {
    Ok(refine_index1(ring, pes, translations, tol)?.stationarity)
}

pub(crate) fn solve_linear(matrix: &[f64], rhs: &mut [f64]) -> Result<(), GenericPesError> {
    let n = rhs.len();
    let Some(cells) = n.checked_mul(n) else {
        return Err(GenericPesError::Saddle(SaddleError::Shape(format!(
            "system size {n} overflows"
        ))));
    };
    let a_view = ArrayView2::from_shape((n, n), matrix).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {cells} entries for {n}x{n} matrix, got {}",
            matrix.len()
        )))
    })?;
    let b_view = ArrayView1::from_shape(n, rhs).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {n} entries in rhs, got {}",
            rhs.len()
        )))
    })?;
    let sol = solve_dense(a_view, b_view)?;
    rhs.copy_from_slice(sol.as_slice().ok_or_else(|| {
        GenericPesError::Saddle(SaddleError::Solver("non-contiguous solution".into()))
    })?);
    Ok(())
}

pub fn reference_spectrum(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<Spectrum, GenericPesError> {
    let full = assemble_cyclic(diag, n, spring);
    jacobi_sym(&full, diag.len() * n)
}

#[derive(Clone, Debug)]
pub struct RefineReport {
    pub stationarity: f64,
    pub rayleigh_unstable: f64,
    pub steps: usize,
}

/// Index-1 Newton on the bead action.
///
/// The phase direction and the translations are projected out of every step.
/// The negative curvature is left in the Hessian, so the iteration looks for
/// a saddle rather than a minimum of the action. The linear solve is the
/// cyclic block factorization, so the coordinate count is not capped at 1024.
/// The step is taken in the coordinates `√m x`, where the spring between two
/// beads is the same for every mass. When the gradient is below `tol`, one more
/// step with the last curvature is taken, which costs one gradient.
pub fn refine_index1<P: Pes>(
    ring: &mut Ring,
    pes: &mut P,
    translations: &[Vec<f64>],
    tol: f64,
) -> Result<RefineReport, GenericPesError> {
    let n = ring.beads * ring.dof;
    let mut steps = 0;
    let mut curvature: Option<(Vec<Vec<f64>>, f64)> = None;
    for _ in 0..80 {
        let time = time_shift_vector(ring);
        let mut constraints = translations.to_vec();
        if nrm2_slice(&time) > 0.5 {
            constraints.push(time);
        }
        let g = ring.projected_gradient(pes, &constraints);
        let gmax = max_abs(&g);
        if gmax < tol {
            let mut stationarity = gmax;
            // The rate changes in first order with what is left of the gradient.
            if let Some((diag, spring)) = &curvature {
                let step = newton_step(ring, diag, *spring, &g, &constraints)?;
                let saved = ring.x.clone();
                for (x, s) in ring.x.iter_mut().zip(&step) {
                    *x += s;
                }
                let last = max_abs(&ring.projected_gradient(pes, &constraints));
                if last < gmax {
                    stationarity = last;
                } else {
                    ring.x = saved;
                }
            }
            let ray = unstable_rayleigh(ring, pes);
            return Ok(RefineReport {
                stationarity,
                rayleigh_unstable: ray,
                steps,
            });
        }
        let (diag, spring) = ring.dynamical_matrix(pes);
        let mut step = newton_step(ring, &diag, spring, &g, &constraints)?;
        curvature = Some((diag, spring));
        let step_max = max_abs(&step).max(1e-30);
        if step_max > 0.2 {
            let scale = 0.2 / step_max;
            for s in &mut step {
                *s *= scale;
            }
        }
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..24 {
            let saved = ring.x.clone();
            for i in 0..n {
                ring.x[i] += alpha * step[i];
            }
            let trial = max_abs(&ring.projected_gradient(pes, &constraints));
            if trial < gmax * 0.995 || trial < tol {
                accepted = true;
                steps += 1;
                break;
            }
            ring.x = saved;
            alpha *= 0.5;
        }
        if !accepted {
            return Err(GenericPesError::Solver(format!(
                "index-1 Newton stalled at gradient {gmax}; a minimum step was not used"
            )));
        }
    }
    Err(GenericPesError::Solver(
        "index-1 Newton stopped before the gradient tolerance".into(),
    ))
}

/// `d²S/dy² = β_N D` for `y = √m x`, and `dS/dy = dS/dx / √m`. The result is a
/// step in `x`.
fn newton_step(
    ring: &Ring,
    diag: &[Vec<f64>],
    spring: f64,
    gradient: &[f64],
    constraints: &[Vec<f64>],
) -> Result<Vec<f64>, GenericPesError> {
    let beta_n = ring.beta_n();
    let roots: Vec<f64> = ring.masses.iter().map(|m| m.sqrt()).collect();
    let rhs: Vec<f64> = gradient
        .iter()
        .zip(roots.iter().cycle())
        .map(|(g, root)| -g / (beta_n * root))
        .collect();
    let tau = spring * 1e-8;
    let solved = crate::logdet::solve_cyclic_blocks(diag, ring.dof, spring, &rhs, tau)?;
    Ok(project_gradient(&solved, constraints)
        .iter()
        .zip(roots.iter().cycle())
        .map(|(s, root)| s / root)
        .collect())
}

/// Rayleigh quotient of the action Hessian along a central bead difference.
/// A negative value means the stationary point is not a minimum.
fn unstable_rayleigh<P: Pes>(ring: &Ring, pes: &mut P) -> f64 {
    let g0 = ring.gradient(pes);
    let eps = 1e-6;
    let mut dir = vec![0.0; ring.beads * ring.dof];
    for bead in 0..ring.beads {
        dir[ring.index(bead, 0)] =
            (2.0 * std::f64::consts::PI * bead as f64 / ring.beads as f64).cos();
    }
    let norm = nrm2_slice(&dir).max(1e-30);
    let mut shifted = ring.clone();
    for (x, d) in shifted.x.iter_mut().zip(&dir) {
        *x += eps * d / norm;
    }
    let g1 = shifted.gradient(pes);
    let mut num = 0.0;
    for i in 0..g0.len() {
        num += dir[i] / norm * (g1[i] - g0[i]) / eps;
    }
    num
}

/// Sample `x(τ) = x_saddle + amplitude * mode * cos(2 π τ / β)`.
///
/// This is the single-cosine warm start used to leave the barrier, not a
/// closed-form instanton.
pub fn cosine_warm_start(
    x_saddle: &[f64],
    mode: &[f64],
    amplitude: f64,
    beta: f64,
    beads: usize,
    masses: &[f64],
) -> Ring {
    let dof = x_saddle.len();
    let mut x = vec![0.0; beads * dof];
    for bead in 0..beads {
        let c = (2.0 * std::f64::consts::PI * bead as f64 / beads as f64).cos();
        for a in 0..dof {
            x[bead * dof + a] = x_saddle[a] + amplitude * mode[a] * c;
        }
    }
    Ring {
        beads,
        dof,
        beta,
        masses: masses.to_vec(),
        x,
    }
}

/// Index-1 point of the potential, with uniform translations projected out.
pub fn potential_index1<P: Pes>(
    x: &mut [f64],
    masses: &[f64],
    pes: &mut P,
    frame: RigidFrame,
) -> Result<f64, GenericPesError> {
    let n = x.len();
    let n_atom = frame_atoms(frame, n)?;
    let axes = rigid_translations(frame, n_atom);
    // The force on the whole moves every atom alike: `g_a -= m_a Σ g / Σ m`.
    let project = |gradient: &mut [f64]| {
        for axis in 0..axes {
            let along = || (axis..n).step_by(3);
            let force: f64 = along().map(|a| gradient[a]).sum();
            let mass: f64 = along().map(|a| masses[a]).sum();
            for a in along() {
                gradient[a] -= masses[a] * force / mass;
            }
        }
    };
    let mut scratch = vec![0.0; n];
    for _ in 0..40 {
        scratch.copy_from_slice(x);
        let out = pes.evaluate(&scratch, 1, n, 2);
        let mut g = out.gradient.clone();
        project(&mut g);
        let gmax = max_abs(&g);
        if gmax < 1e-10 {
            return Ok(gmax);
        }
        let mut h = out.hessian.clone();
        for i in 0..n {
            h[i * n + i] += 1e-8;
        }
        let mut rhs: Vec<f64> = g.iter().map(|v| -v).collect();
        solve_linear(&h, &mut rhs)?;
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..16 {
            let saved = x.to_vec();
            for i in 0..n {
                x[i] += alpha * rhs[i];
            }
            let mut trial = pes.evaluate(x, 1, n, 1).gradient;
            project(&mut trial);
            if max_abs(&trial) < gmax {
                accepted = true;
                break;
            }
            x.copy_from_slice(&saved);
            alpha *= 0.5;
        }
        if !accepted {
            return Err(GenericPesError::Solver(format!(
                "potential Newton stalled at gradient {gmax}"
            )));
        }
    }
    Err(GenericPesError::Solver(
        "potential Newton did not reach a stationary point".into(),
    ))
}

/// Most negative mass-weighted curvature at a single geometry.
pub fn unstable_mode<P: Pes>(
    x: &[f64],
    masses: &[f64],
    pes: &mut P,
) -> Result<(Vec<f64>, f64), GenericPesError> {
    let n = x.len();
    let out = pes.evaluate(x, 1, n, 2);
    let mut hw = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            hw[a * n + b] = out.hessian[a * n + b] / (masses[a] * masses[b]).sqrt();
        }
    }
    let spec = jacobi_sym(&hw, n)?;
    let mut scale = 0.0_f64;
    for &lam in &spec.eigenvalues {
        if lam.abs() > scale {
            scale = lam.abs();
        }
    }
    let zero_tol = relative_zero_tolerance(scale, n);
    let mut k = 0;
    for i in 1..n {
        if spec.eigenvalues[i] < spec.eigenvalues[k] {
            k = i;
        }
    }
    if spec.eigenvalues[k] >= -zero_tol {
        return Err(GenericPesError::InvalidInput(
            "the stationary point of the potential has no unstable mode".into(),
        ));
    }
    let mut mode = vec![0.0; n];
    for a in 0..n {
        mode[a] = spec.vectors[a * n + k] / masses[a].sqrt();
    }
    let norm = nrm2_slice(&mode);
    for v in &mut mode {
        *v /= norm;
    }
    Ok((mode, spec.eigenvalues[k]))
}

/// Follow a stationary ring from its current period up to `beta_target`.
pub fn continue_beta<P: Pes>(
    ring: &mut Ring,
    pes: &mut P,
    translations: &[Vec<f64>],
    beta_target: f64,
    tol: f64,
) -> Result<RefineReport, GenericPesError> {
    let mut beta = ring.beta;
    if beta_target <= beta {
        ring.beta = beta_target;
        return refine_index1(ring, pes, translations, tol);
    }
    let mut report = RefineReport {
        stationarity: 0.0,
        rayleigh_unstable: 0.0,
        steps: 0,
    };
    while beta < beta_target * (1.0 - 1e-12) {
        beta = (beta * 1.25).min(beta_target);
        ring.beta = beta;
        report = refine_index1(ring, pes, translations, tol)?;
    }
    Ok(report)
}

#[cfg(test)]
mod frame_tests {
    use super::{
        frame_atoms, global_translations, potential_index1, rigid_mode_count, rigid_translations,
        RigidFrame, Ring,
    };
    use crate::bead_rate::translations_or_empty;
    use crate::pes::{Pes, PesOut};

    struct ShiftedHarmonic;

    impl Pes for ShiftedHarmonic {
        fn evaluate(&mut self, xs: &[f64], _n_geom: usize, n_dof: usize, _deriv: u8) -> PesOut {
            let rel = xs[3] - xs[0] - 1.0;
            let mut gradient = vec![0.0; n_dof];
            // A uniform translational drift on top of the relative bond spring:
            // only projected out when `frame` has translations.
            for a in 0..2 {
                gradient[a * 3] = 0.25 + if a == 0 { -rel } else { rel };
                gradient[a * 3 + 1] = xs[a * 3 + 1];
                gradient[a * 3 + 2] = xs[a * 3 + 2];
            }
            let mut hessian = vec![0.0; n_dof * n_dof];
            for i in 0..n_dof {
                hessian[i * n_dof + i] = 1.0;
            }
            PesOut {
                energy: vec![0.5 * rel * rel],
                gradient,
                hessian,
            }
        }
    }

    #[test]
    fn a_non_cartesian_molecule_is_refused() {
        let refused = frame_atoms(RigidFrame::Molecule { linear: false }, 2).expect_err("molecule");
        assert_eq!(
            refused.to_string(),
            "a molecule or periodic cell has three coordinates per atom"
        );
        assert_eq!(
            frame_atoms(RigidFrame::Periodic, 4)
                .expect_err("cell")
                .to_string(),
            refused.to_string()
        );
        assert_eq!(
            frame_atoms(RigidFrame::Periodic, 0)
                .expect_err("empty")
                .to_string(),
            refused.to_string()
        );
        assert_eq!(frame_atoms(RigidFrame::Internal, 2).expect("internal"), 0);
        assert_eq!(rigid_mode_count(RigidFrame::Internal, 3), 0);
        assert_eq!(rigid_mode_count(RigidFrame::Periodic, 0), 0);
        assert_eq!(rigid_mode_count(RigidFrame::Periodic, 2), 3);
        assert_eq!(
            rigid_mode_count(RigidFrame::Molecule { linear: false }, 0),
            0
        );
        assert_eq!(
            rigid_mode_count(RigidFrame::Molecule { linear: false }, 1),
            3
        );
        assert_eq!(
            rigid_mode_count(RigidFrame::Molecule { linear: false }, 2),
            5
        );
        assert_eq!(
            rigid_mode_count(RigidFrame::Molecule { linear: true }, 3),
            5
        );
        assert_eq!(
            rigid_mode_count(RigidFrame::Molecule { linear: false }, 3),
            6
        );
        assert_eq!(rigid_translations(RigidFrame::Internal, 3), 0);
        assert_eq!(rigid_translations(RigidFrame::Periodic, 0), 0);
        assert_eq!(rigid_translations(RigidFrame::Periodic, 2), 3);
        let ring = Ring {
            beads: 1,
            dof: 2,
            beta: 1.0,
            masses: vec![1.0, 1.0],
            x: vec![0.0, 0.0],
        };
        assert_eq!(
            global_translations(&ring, RigidFrame::Molecule { linear: true })
                .expect_err("ring")
                .to_string(),
            refused.to_string()
        );
        assert!(global_translations(&ring, RigidFrame::Internal)
            .expect("internal ring")
            .is_empty());

        let cart_ring = Ring {
            beads: 1,
            dof: 6,
            beta: 1.0,
            masses: vec![1.0; 6],
            x: vec![0.0; 6],
        };
        assert_eq!(
            translations_or_empty(&cart_ring, true)
                .expect("periodic translations")
                .len(),
            3
        );
        assert!(translations_or_empty(&cart_ring, false)
            .expect("non-periodic translations")
            .is_empty());
        assert!(translations_or_empty(&ring, true).is_err());

        let masses = vec![1.0; 6];
        let mut x = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut pes = ShiftedHarmonic;
        let g_proj = potential_index1(&mut x, &masses, &mut pes, RigidFrame::Periodic)
            .expect("projected stationarity");
        assert!(g_proj < 1e-10, "projected gradient {g_proj}");
        assert!(
            potential_index1(&mut x, &masses, &mut pes, RigidFrame::Internal).is_err(),
            "unprojected uniform drift must not converge"
        );
    }
}
