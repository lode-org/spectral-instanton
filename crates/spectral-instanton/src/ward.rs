//! Off-stationary rigid-column Hessian completion via the Ward identities.
//!
//! For a translation- and rotation-invariant molecular potential `V(x)` with
//! gradient `g = ∇V(x)` and diagonal atomic masses `M`:
//!
//! - Translation invariance gives `H a = 0` for uniform translations `a`.
//! - Rotational gradient equivariance gives `H Ω (x - COM) = Ω g` for every
//!   skew generator `Ω` acting simultaneously on all atoms. Away from a
//!   stationary point the right-hand side is nonzero and cannot be discarded.
//!
//! In mass-weighted coordinates `W = M^{-1/2} H M^{-1/2}`, the rigid
//! generators `T = M^{1/2} [a, Ω (x - COM)]` and `B = M^{-1/2} [0, Ω g]` obey
//! `W T = B`. With the rank-`r` thin SVD `T = U Σ Zᵀ` and orthonormal
//! complement `Q`, the rigid columns `C = W U = B Z Σ⁻¹` are known exactly
//! from the gradient alone. Measuring only the `d - r` internal directional
//! derivatives `W Q` recovers the full symmetric Hessian:
//!
//! `W = Q sym(Qᵀ W Q) Qᵀ + Q (Qᵀ C) Uᵀ + U (Qᵀ C)ᵀ Qᵀ + U sym(Uᵀ C) Uᵀ`.
//!
//! When the surface breaks rotational invariance (periodic cell, external
//! field), pass `include_rotations = false` to complete only the three
//! translation columns.

use rgsafemath_core::blue_norm2;

use crate::error::SiError;
use crate::linalg;
use crate::pes::Pes;
use crate::rigid::{cartesian_rigid_symmetry, periodic_rigid_symmetry};
use crate::soft_doublet::ward_hessian;

/// Centered finite-difference gradient stencil used for directional Hessian
/// columns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FiniteDiffStencil {
    /// Second-order central difference: `(g(+h) - g(-h)) / (2 h)`.
    Central,
    /// Fourth-order five-point stencil `D5(h)` at radii `{h, 2h}` with weights
    /// `[2/3, -1/12] / h`.
    FivePointD5,
    /// Nested sixth-order seven-point stencil `D7(h) = (16 D5(h/2) - D5(h)) / 15`
    /// at radii `{h/2, h, 2h}` with weights `[64/45, -2/9, 1/180] / h`.
    SevenPointD7,
}

impl FiniteDiffStencil {
    /// Positive displacement radii in units of the base step `h` and the
    /// matching antisymmetric difference weights `(g(+r h) - g(-r h)) / h`.
    pub fn radii_and_weights(self) -> &'static [(f64, f64)] {
        match self {
            Self::Central => &[(1.0, 0.5)],
            Self::FivePointD5 => &[(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)],
            Self::SevenPointD7 => &[(0.5, 64.0 / 45.0), (1.0, -2.0 / 9.0), (2.0, 1.0 / 180.0)],
        }
    }

    /// Number of displaced gradient evaluations required per internal direction.
    pub fn evals_per_direction(self) -> usize {
        2 * self.radii_and_weights().len()
    }
}

/// Orthonormal mass-weighted rigid/internal decomposition and exact Ward
/// right-hand side `C = W U` at one Cartesian geometry.
#[derive(Clone, Debug)]
pub struct WardRigidBasis {
    pub d: usize,
    pub rank: usize,
    /// Orthonormal mass-weighted rigid basis `U`, row-major `(d, rank)`.
    pub u: Vec<f64>,
    /// Orthonormal mass-weighted internal complement `Q`, row-major `(d, d - rank)`.
    pub q: Vec<f64>,
    /// Kept positive singular values of `T`, descending, length `rank`.
    pub sigma: Vec<f64>,
    /// Combination `Z_r Σ_r⁻¹` of the generators `T` that gives `U = T Z_r Σ_r⁻¹`,
    /// row-major `(generators, rank)` with the three translations first.
    pub generators: Vec<f64>,
    /// Exact rigid-column images `C = W U = B Z Σ⁻¹`, row-major `(d, rank)`.
    pub c: Vec<f64>,
    /// Unit Cartesian internal displacement directions `z_j / ‖z_j‖`,
    /// row-major `(d - rank, d)` where `z_j = M^{-1/2} Q_j`.
    pub unit_cartesian_dirs: Vec<f64>,
    /// Euclidean norms `‖M^{-1/2} Q_j‖_2` for each internal direction `j`.
    pub cartesian_norms: Vec<f64>,
}

impl WardRigidBasis {
    /// Rigid-column images `C = W U` for any gradient at this geometry,
    /// row-major `(d, rank)`.
    pub fn columns(&self, gradient: &[f64], masses: &[f64]) -> Result<Vec<f64>, SiError> {
        let (d, rank) = (self.d, self.rank);
        if gradient.len() != d || masses.len() != d {
            return Err(SiError::value(
                "Ward rigid columns need one gradient and one mass per coordinate",
            ));
        }
        let mut columns = vec![0.0; d * rank];
        if self.generators.len() == 3 * rank {
            return Ok(columns); // translations only: H a = 0
        }
        for atom in 0..d / 3 {
            let inverse_root = masses[3 * atom].sqrt().recip();
            let force = [
                gradient[3 * atom],
                gradient[3 * atom + 1],
                gradient[3 * atom + 2],
            ];
            for axis in 0..3 {
                let rotated = cross_axis(axis, force);
                for col in 0..rank {
                    let weight = inverse_root * self.generators[(3 + axis) * rank + col];
                    for (component, value) in rotated.iter().enumerate() {
                        columns[(3 * atom + component) * rank + col] += weight * value;
                    }
                }
            }
        }
        if columns.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime("Ward rigid-column completion overflowed"));
        }
        Ok(columns)
    }
}

/// Completed Cartesian and mass-weighted Hessians with Ward diagnostics.
#[derive(Clone, Debug)]
pub struct WardHessian {
    /// Symmetric Cartesian Hessian `H = M^{1/2} W M^{1/2}`, row-major `(d, d)`.
    pub cartesian: Vec<f64>,
    /// Symmetric mass-weighted Hessian `W`, row-major `(d, d)`.
    pub mass_weighted: Vec<f64>,
    /// Certified rigid subspace rank (`3`, `5`, or `6`).
    pub rigid_rank: usize,
    /// Smallest kept singular value `σ_min(T)` controlling gradient-noise
    /// amplification in the symmetry completion.
    pub min_rigid_singular_value: f64,
    /// Maximum entrywise rigid-column residual `max |W U - C|`.
    pub rigid_residual: f64,
    /// Frobenius norm of the skew part of `Uᵀ C` (diagnostic for force
    /// non-invariance or gradient error).
    pub rigid_skew: f64,
    /// Frobenius norm of the skew part of `Qᵀ W Q` (diagnostic for finite-
    /// difference truncation or gradient asymmetry).
    pub internal_skew: f64,
}

fn validate_cartesian_masses(
    x: &[f64],
    gradient: &[f64],
    masses: &[f64],
) -> Result<usize, SiError> {
    let d = x.len();
    if d < 3 || d % 3 != 0 || gradient.len() != d || masses.len() != d {
        return Err(SiError::value(
            "Ward Hessian completion expects 3N Cartesian coordinates, gradient, and masses",
        ));
    }
    if x.iter().chain(gradient).any(|v| !v.is_finite()) {
        return Err(SiError::value(
            "Ward Hessian completion inputs must be finite",
        ));
    }
    for atom in 0..(d / 3) {
        let m = masses[3 * atom];
        if !(m.is_finite() && m > 0.0) || masses[3 * atom + 1] != m || masses[3 * atom + 2] != m {
            return Err(SiError::value(
                "Ward Hessian completion requires one positive finite mass per atom",
            ));
        }
    }
    Ok(d / 3)
}

/// Centre of mass of `3N` Cartesian coordinates with one mass per coordinate.
pub(crate) fn mass_center(x: &[f64], masses: &[f64]) -> Result<[f64; 3], SiError> {
    let mut total_mass = 0.0;
    let mut center = [0.0; 3];
    for (point, mass) in x.chunks_exact(3).zip(masses.chunks_exact(3)) {
        total_mass += mass[0];
        for (slot, value) in center.iter_mut().zip(point) {
            *slot += mass[0] * value;
        }
    }
    if !(total_mass.is_finite() && total_mass > 0.0) {
        return Err(SiError::value("nonfinite total molecular mass"));
    }
    Ok(center.map(|value| value / total_mass))
}

fn cross_axis(axis: usize, v: [f64; 3]) -> [f64; 3] {
    match axis {
        0 => [0.0, -v[2], v[1]],
        1 => [v[2], 0.0, -v[0]],
        _ => [-v[1], v[0], 0.0],
    }
}

/// Build the mass-weighted rigid/internal SVD basis and exact Ward columns
/// `C = W U` at one geometry `(x, gradient)`.
///
/// The numerical rank of the rigid generator matrix `T` is checked against the
/// binary64 singular-value error scale `d · ε · σ_max(T)` and reconciled with
/// [`cartesian_rigid_symmetry`] (or [`periodic_rigid_symmetry`] when
/// `include_rotations` is `false`). A linear molecule whose atoms are off the axis by
/// rounding has the rank of a linear one. Any other degenerate or rank-ambiguous geometry
/// is refused rather than silently thresholded.
pub fn ward_rigid_basis(
    x: &[f64],
    gradient: &[f64],
    masses: &[f64],
    include_rotations: bool,
) -> Result<WardRigidBasis, SiError> {
    let atoms = validate_cartesian_masses(x, gradient, masses)?;
    let d = 3 * atoms;
    let sym = if include_rotations {
        cartesian_rigid_symmetry(x, masses, 3)?
    } else {
        periodic_rigid_symmetry(x, masses, 3)?
    };
    let expected_rank = sym.rigid_modes();
    let n_gen = if include_rotations && sym.rotations > 0 {
        6usize
    } else {
        3usize
    };

    let com = mass_center(x, masses)?;

    let mut root = vec![0.0; d];
    for i in 0..d {
        root[i] = masses[i].sqrt();
    }

    let mut t_mat = vec![0.0; d * n_gen];
    for atom in 0..atoms {
        let sr = root[3 * atom];
        let r = [
            x[3 * atom] - com[0],
            x[3 * atom + 1] - com[1],
            x[3 * atom + 2] - com[2],
        ];
        for axis in 0..3 {
            t_mat[(3 * atom + axis) * n_gen + axis] = sr;
        }
        if n_gen == 6 {
            for axis in 0..3 {
                let rot = cross_axis(axis, r);
                for comp in 0..3 {
                    t_mat[(3 * atom + comp) * n_gen + 3 + axis] = sr * rot[comp];
                }
            }
        }
    }

    let (u_full, s_vals, vt_full) = linalg::svd_full(&t_mat, d, n_gen)?;
    if s_vals.is_empty() || !(s_vals[0].is_finite() && s_vals[0] > 0.0) {
        return Err(SiError::Degenerate);
    }
    let tol = f64::EPSILON * (d as f64) * s_vals[0];
    let numerical_rank = s_vals.iter().take_while(|&&sv| sv > tol).count();
    // The certified rank comes from squares of lengths, so an atom off the axis of a linear
    // molecule by the root of the rounding error does not count there. That error grows with the
    // distance of the molecule from the origin, see `moment_floor`.
    let largest = |parts: &mut dyn Iterator<Item = f64>| parts.map(f64::abs).fold(0.0, f64::max);
    let laboratory = largest(&mut x.iter().copied());
    let radius = largest(&mut x.iter().zip(com.iter().cycle()).map(|(x, com)| x - com));
    let shifted = if radius > 0.0 {
        laboratory / radius
    } else {
        0.0
    };
    let rounding = (f64::EPSILON * d as f64 * (1.0 + shifted)).sqrt() * s_vals[0];
    let surplus = s_vals.get(expected_rank).is_some_and(|sv| *sv > rounding);
    if numerical_rank < expected_rank || surplus || expected_rank == 0 {
        return Err(SiError::runtime(format!(
            "Ward rigid generator rank {numerical_rank} disagrees with certified rigid rank {expected_rank}"
        )));
    }
    let rank = expected_rank;
    let n_int = d - rank;

    let mut u = vec![0.0; d * rank];
    let mut q = vec![0.0; d * n_int];
    for row in 0..d {
        for col in 0..rank {
            u[row * rank + col] = u_full[row * d + col];
        }
        for col in 0..n_int {
            q[row * n_int + col] = u_full[row * d + rank + col];
        }
    }
    let sigma = s_vals[..rank].to_vec();

    // Z_r has columns equal to the leading `rank` rows of V^T (`vt_full` is
    // row-major n_gen x n_gen).
    let mut generators = vec![0.0; n_gen * rank];
    for k in 0..n_gen {
        for col in 0..rank {
            generators[k * rank + col] = vt_full[col * n_gen + k] / sigma[col];
        }
    }

    // Internal Cartesian displacement directions z_j = M^{-1/2} Q_j normalized
    // so every finite-difference step has identical Cartesian Euclidean norm.
    let mut unit_cartesian_dirs = vec![0.0; n_int * d];
    let mut cartesian_norms = vec![0.0; n_int];
    for j in 0..n_int {
        let mut norm2 = 0.0;
        for row in 0..d {
            let z = q[row * n_int + j] / root[row];
            unit_cartesian_dirs[j * d + row] = z;
            norm2 += z * z;
        }
        let norm = norm2.sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(SiError::runtime("internal displacement norm is not finite"));
        }
        cartesian_norms[j] = norm;
        for row in 0..d {
            unit_cartesian_dirs[j * d + row] /= norm;
        }
    }

    let mut basis = WardRigidBasis {
        d,
        rank,
        u,
        q,
        sigma,
        generators,
        c: Vec::new(),
        unit_cartesian_dirs,
        cartesian_norms,
    };
    basis.c = basis.columns(gradient, masses)?;
    Ok(basis)
}

/// Nearest Cartesian Hessian that obeys the translation and rotation identities
/// of a free molecule at the geometry `x`.
///
/// `gradient` is any gradient at `x`. Its net force and net torque are removed
/// first, because the rigid block `Uᵀ C` is symmetric only without them. The
/// internal block of `hessian` is kept, and the rigid rows and columns are the
/// exact ones, so an invariant Hessian is a fixed point. A fitted or numerical
/// Hessian breaks the identities, and a breach `ε` enters the determinant of a
/// long orbit as `ε T²` for each rigid direction.
pub fn ward_project_hessian(
    x: &[f64],
    gradient: &[f64],
    masses: &[f64],
    hessian: &[f64],
) -> Result<Vec<f64>, SiError> {
    let d = x.len();
    if gradient.len() != d || hessian.len() != d * d {
        return Err(SiError::value(
            "Ward projection needs a gradient and a square Hessian",
        ));
    }
    let basis = ward_rigid_basis(x, &vec![0.0; d], masses, true)?;
    let root: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let mut force: Vec<f64> = gradient.iter().zip(&root).map(|(g, s)| g / s).collect();
    let given = blue_norm2(&force);
    // Once more takes out what rounding leaves of a net force above the rest. Without a rest
    // there is no force.
    linalg::project_out(&basis.u, d, basis.rank, &mut force);
    linalg::project_out(&basis.u, d, basis.rank, &mut force);
    if blue_norm2(&force) <= d as f64 * linalg::EPS * given {
        force.fill(0.0);
    }
    let internal: Vec<f64> = force.iter().zip(&root).map(|(f, s)| f * s).collect();
    let columns = basis.columns(&internal, masses)?;
    let mut weighted = hessian.to_vec();
    for (row, line) in weighted.chunks_exact_mut(d).enumerate() {
        for (value, s) in line.iter_mut().zip(&root) {
            *value /= root[row] * s;
        }
    }
    let mut projected = ward_hessian(&weighted, d, &basis.u, basis.rank, &columns, 1e-10)?;
    for (row, line) in projected.chunks_exact_mut(d).enumerate() {
        for (value, s) in line.iter_mut().zip(&root) {
            *value *= root[row] * s;
        }
    }
    Ok(projected)
}

/// Complete the full Cartesian and mass-weighted Hessians from directional
/// Cartesian Hessian-vector products along `basis.unit_cartesian_dirs`.
///
/// `internal_cartesian_hvps` is row-major `(d - rank, d)` where row `j` holds
/// `H (z_j / ‖z_j‖)`.
pub fn ward_complete_from_internal_hvps(
    basis: &WardRigidBasis,
    masses: &[f64],
    internal_cartesian_hvps: &[f64],
) -> Result<WardHessian, SiError> {
    let d = basis.d;
    let r = basis.rank;
    let n_int = d - r;
    if masses.len() != d || internal_cartesian_hvps.len() != n_int * d {
        return Err(SiError::value(
            "Ward completion HVP slice dimensions do not match basis",
        ));
    }
    if internal_cartesian_hvps.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("Ward completion HVPs must be finite"));
    }

    let root: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();

    // Form W Q (d x n_int): column j is M^{-1/2} * (||z_j|| * H unit_j).
    let mut wq = vec![0.0; d * n_int];
    for j in 0..n_int {
        let scale = basis.cartesian_norms[j];
        for row in 0..d {
            wq[row * n_int + j] = internal_cartesian_hvps[j * d + row] * scale / root[row];
        }
    }

    // S_qq = sym(Q^T W Q), plus skew diagnostic.
    let mut qt_wq = vec![0.0; n_int * n_int];
    for i in 0..n_int {
        for j in 0..n_int {
            let mut acc = 0.0;
            for k in 0..d {
                acc += basis.q[k * n_int + i] * wq[k * n_int + j];
            }
            qt_wq[i * n_int + j] = acc;
        }
    }
    let mut internal_skew2 = 0.0;
    let mut s_qq = vec![0.0; n_int * n_int];
    for i in 0..n_int {
        s_qq[i * n_int + i] = qt_wq[i * n_int + i];
        for j in (i + 1)..n_int {
            let a = qt_wq[i * n_int + j];
            let b = qt_wq[j * n_int + i];
            let mean = 0.5 * (a + b);
            let skew = 0.5 * (a - b);
            internal_skew2 += 2.0 * skew * skew;
            s_qq[i * n_int + j] = mean;
            s_qq[j * n_int + i] = mean;
        }
    }

    // M_qu = Q^T C (n_int x r) and S_uu = sym(U^T C) (r x r).
    let mut m_qu = vec![0.0; n_int * r];
    for i in 0..n_int {
        for j in 0..r {
            let mut acc = 0.0;
            for k in 0..d {
                acc += basis.q[k * n_int + i] * basis.c[k * r + j];
            }
            m_qu[i * r + j] = acc;
        }
    }
    let mut ut_c = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            let mut acc = 0.0;
            for k in 0..d {
                acc += basis.u[k * r + i] * basis.c[k * r + j];
            }
            ut_c[i * r + j] = acc;
        }
    }
    let mut rigid_skew2 = 0.0;
    let mut s_uu = vec![0.0; r * r];
    for i in 0..r {
        s_uu[i * r + i] = ut_c[i * r + i];
        for j in (i + 1)..r {
            let a = ut_c[i * r + j];
            let b = ut_c[j * r + i];
            let mean = 0.5 * (a + b);
            let skew = 0.5 * (a - b);
            rigid_skew2 += 2.0 * skew * skew;
            s_uu[i * r + j] = mean;
            s_uu[j * r + i] = mean;
        }
    }

    // Assemble W = Q S_qq Q^T + Q M_qu U^T + U M_qu^T Q^T + U S_uu U^T.
    let mut q_sqq = vec![0.0; d * n_int];
    for row in 0..d {
        for col in 0..n_int {
            let mut acc = 0.0;
            for k in 0..n_int {
                acc += basis.q[row * n_int + k] * s_qq[k * n_int + col];
            }
            q_sqq[row * n_int + col] = acc;
        }
    }
    let mut q_mqu = vec![0.0; d * r];
    for row in 0..d {
        for col in 0..r {
            let mut acc = 0.0;
            for k in 0..n_int {
                acc += basis.q[row * n_int + k] * m_qu[k * r + col];
            }
            q_mqu[row * r + col] = acc;
        }
    }
    let mut u_suu = vec![0.0; d * r];
    for row in 0..d {
        for col in 0..r {
            let mut acc = 0.0;
            for k in 0..r {
                acc += basis.u[row * r + k] * s_uu[k * r + col];
            }
            u_suu[row * r + col] = acc;
        }
    }

    let mut w_mat = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut val = 0.0;
            for k in 0..n_int {
                val += q_sqq[i * n_int + k] * basis.q[j * n_int + k];
            }
            for k in 0..r {
                val += q_mqu[i * r + k] * basis.u[j * r + k]
                    + basis.u[i * r + k] * q_mqu[j * r + k]
                    + u_suu[i * r + k] * basis.u[j * r + k];
            }
            w_mat[i * d + j] = val;
        }
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let mean = 0.5 * (w_mat[i * d + j] + w_mat[j * d + i]);
            w_mat[i * d + j] = mean;
            w_mat[j * d + i] = mean;
        }
    }

    // Diagnostic: max |W U - C|.
    let mut rigid_residual = 0.0_f64;
    for row in 0..d {
        for col in 0..r {
            let mut wu = 0.0;
            for k in 0..d {
                wu += w_mat[row * d + k] * basis.u[k * r + col];
            }
            rigid_residual = rigid_residual.max((wu - basis.c[row * r + col]).abs());
        }
    }

    // Cartesian Hessian H = M^{1/2} W M^{1/2}.
    let mut cartesian = vec![0.0; d * d];
    for i in 0..d {
        let si = root[i];
        for j in 0..d {
            cartesian[i * d + j] = w_mat[i * d + j] * si * root[j];
        }
    }
    if cartesian.iter().chain(&w_mat).any(|v| !v.is_finite()) {
        return Err(SiError::runtime("Ward completed Hessian is not finite"));
    }

    Ok(WardHessian {
        cartesian,
        mass_weighted: w_mat,
        rigid_rank: r,
        min_rigid_singular_value: *basis.sigma.last().unwrap_or(&0.0),
        rigid_residual,
        rigid_skew: rigid_skew2.sqrt(),
        internal_skew: internal_skew2.sqrt(),
    })
}

/// Evaluate the full Cartesian and mass-weighted Hessians at one geometry `x`
/// by querying only the `d - r` internal Ward directions in one batched
/// [`Pes::evaluate`] call, using `stencil` at base Cartesian step `step`.
///
/// Pass `Some(grad)` to reuse an already-evaluated Cartesian gradient at `x`
/// with zero extra base evaluations.
pub fn ward_hessian_from_pes<P: Pes>(
    pes: &mut P,
    x: &[f64],
    gradient: Option<&[f64]>,
    masses: &[f64],
    step: f64,
    stencil: FiniteDiffStencil,
    include_rotations: bool,
) -> Result<WardHessian, SiError> {
    if !(step.is_finite() && step > 0.0) {
        return Err(SiError::value(
            "Ward finite-difference step must be finite and positive",
        ));
    }
    let d = x.len();
    let owned_grad;
    let grad = match gradient {
        Some(g) => g,
        None => {
            let out = pes.evaluate(x, 1, d, 1);
            owned_grad = out
                .gradient
                .ok_or_else(|| SiError::runtime("surface did not return a base gradient"))?;
            &owned_grad
        }
    };
    let basis = ward_rigid_basis(x, grad, masses, include_rotations)?;
    let n_int = d - basis.rank;
    if n_int == 0 {
        return ward_complete_from_internal_hvps(&basis, masses, &[]);
    }
    let rw = stencil.radii_and_weights();
    let n_radii = rw.len();
    let total_points = n_int * n_radii * 2;
    let mut xs = Vec::with_capacity(total_points * d);
    for j in 0..n_int {
        let dir = &basis.unit_cartesian_dirs[j * d..(j + 1) * d];
        for &(radius, _) in rw {
            let delta = step * radius;
            for sign in [1.0, -1.0] {
                for k in 0..d {
                    xs.push(x[k] + sign * delta * dir[k]);
                }
            }
        }
    }
    let eval = pes.evaluate(&xs, total_points, d, 1);
    let grads = eval
        .gradient
        .ok_or_else(|| SiError::runtime("surface did not return displaced gradients"))?;
    if grads.len() != total_points * d || grads.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime(
            "surface returned invalid or nonfinite displaced gradients",
        ));
    }
    let mut hvps = vec![0.0; n_int * d];
    for j in 0..n_int {
        for (ri, &(_, weight)) in rw.iter().enumerate() {
            let base = (j * n_radii + ri) * 2 * d;
            let g_plus = &grads[base..base + d];
            let g_minus = &grads[base + d..base + 2 * d];
            let factor = weight / step;
            for k in 0..d {
                hvps[j * d + k] += factor * (g_plus[k] - g_minus[k]);
            }
        }
    }
    ward_complete_from_internal_hvps(&basis, masses, &hvps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            lo + (hi - lo) * u
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.uniform(1e-12, 1.0);
            let u2 = self.uniform(0.0, 1.0);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// Exact rotation/translation-invariant quartic pairwise molecular potential
    /// `V(x) = Σ_{i<j} c_ij (|r_i - r_j|^2 - t_ij)^2`.
    struct QuarticMolecule {
        atoms: usize,
        c: Vec<f64>,
        t: Vec<f64>,
        calls: usize,
    }

    impl QuarticMolecule {
        fn exact_grad_hess(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
            let a = self.atoms;
            let d = 3 * a;
            let mut g = vec![0.0; d];
            let mut h = vec![0.0; d * d];
            for i in 0..a {
                for j in 0..i {
                    let dx = [
                        x[3 * i] - x[3 * j],
                        x[3 * i + 1] - x[3 * j + 1],
                        x[3 * i + 2] - x[3 * j + 2],
                    ];
                    let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                    let k = self.c[i * a + j];
                    let f = r2 - self.t[i * a + j];
                    for p in 0..3 {
                        g[3 * i + p] += 4.0 * k * f * dx[p];
                        g[3 * j + p] -= 4.0 * k * f * dx[p];
                        for q in 0..3 {
                            let eye = if p == q { 1.0 } else { 0.0 };
                            let blk = 4.0 * k * f * eye + 8.0 * k * dx[p] * dx[q];
                            h[(3 * i + p) * d + (3 * i + q)] += blk;
                            h[(3 * j + p) * d + (3 * j + q)] += blk;
                            h[(3 * i + p) * d + (3 * j + q)] -= blk;
                            h[(3 * j + p) * d + (3 * i + q)] -= blk;
                        }
                    }
                }
            }
            (g, h)
        }
    }

    impl Pes for QuarticMolecule {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.calls += n_geom;
            let mut energy = vec![0.0; n_geom];
            let mut gradient = (deriv >= 1).then(|| vec![0.0; n_geom * n_dof]);
            for b in 0..n_geom {
                let row = &xs[b * n_dof..(b + 1) * n_dof];
                let mut e = 0.0;
                for i in 0..self.atoms {
                    for j in 0..i {
                        let mut r2 = 0.0;
                        for p in 0..3 {
                            let dp = row[3 * i + p] - row[3 * j + p];
                            r2 += dp * dp;
                        }
                        let f = r2 - self.t[i * self.atoms + j];
                        e += self.c[i * self.atoms + j] * f * f;
                    }
                }
                energy[b] = e;
                if let Some(gs) = gradient.as_mut() {
                    let (g, _) = self.exact_grad_hess(row);
                    gs[b * n_dof..(b + 1) * n_dof].copy_from_slice(&g);
                }
            }
            PesDeriv {
                energy,
                gradient,
                hessian: None,
            }
        }
    }

    fn frob(a: &[f64]) -> f64 {
        a.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn random_rotation(rng: &mut Lcg) -> [[f64; 3]; 3] {
        // Rodrigues rotation around a random unit axis.
        let mut axis = [rng.normal(), rng.normal(), rng.normal()];
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        for slot in &mut axis {
            *slot /= n;
        }
        let theta = rng.uniform(0.0, 2.0 * std::f64::consts::PI);
        let (s, c) = theta.sin_cos();
        let t = 1.0 - c;
        let [ux, uy, uz] = axis;
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ]
    }

    /// All of the force moves the molecule, and rounding leaves a little more.
    #[test]
    fn a_net_force_alone_leaves_the_rigid_directions_without_curvature() {
        let x = [
            0.0, 0.0, 0.1, 1.4, 0.3, -0.9, -1.5, 0.2, -0.8, 0.4, 2.1, 0.7,
        ];
        let masses: Vec<f64> = [15.999, 1.008, 12.011, 1.008]
            .iter()
            .flat_map(|mass| [mass * 1822.888; 3])
            .collect();
        let force: Vec<f64> = masses
            .iter()
            .zip([0.3, -0.7, 0.2].iter().cycle())
            .map(|(mass, along)| 1e-5 * mass * along)
            .collect();
        let hessian: Vec<f64> = (0..144)
            .map(|cell| if cell % 13 == 0 { 0.3 } else { 0.0 })
            .collect();
        let still = ward_project_hessian(&x, &[0.0; 12], &masses, &hessian).unwrap();
        let pushed = ward_project_hessian(&x, &force, &masses, &hessian).unwrap();
        assert!(frob_diff(&still, &pushed) < 1e-12);
    }

    #[test]
    fn ward_completion_recovers_64_nonstationary_molecules_and_is_se3_equivariant() {
        let mut rng = Lcg(784113);
        let mut worst_rel = 0.0_f64;
        let mut worst_rot = 0.0_f64;
        let mut min_wrong_if_zeroed = f64::INFINITY;

        for case in 0..64usize {
            let atoms = case % 7 + 3;
            let d = 3 * atoms;
            let x: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
            let atom_m: Vec<f64> = (0..atoms).map(|_| rng.normal().exp()).collect();
            let mut masses = vec![0.0; d];
            for a in 0..atoms {
                masses[3 * a] = atom_m[a];
                masses[3 * a + 1] = atom_m[a];
                masses[3 * a + 2] = atom_m[a];
            }
            let c: Vec<f64> = (0..atoms * atoms).map(|_| rng.uniform(0.25, 2.0)).collect();
            let t: Vec<f64> = (0..atoms * atoms).map(|_| rng.uniform(0.25, 2.0)).collect();
            let mol = QuarticMolecule {
                atoms,
                c,
                t,
                calls: 0,
            };

            let eval_case = |coords: &[f64]| -> (WardHessian, Vec<f64>, f64) {
                let (g, h_exact) = mol.exact_grad_hess(coords);
                let basis = ward_rigid_basis(coords, &g, &masses, true).expect("ward basis");
                assert_eq!(basis.rank, 6);
                let n_int = d - 6;
                let mut hvps = vec![0.0; n_int * d];
                for j in 0..n_int {
                    let dir = &basis.unit_cartesian_dirs[j * d..(j + 1) * d];
                    for r in 0..d {
                        let mut acc = 0.0;
                        for col in 0..d {
                            acc += h_exact[r * d + col] * dir[col];
                        }
                        hvps[j * d + r] = acc;
                    }
                }
                let wh = ward_complete_from_internal_hvps(&basis, &masses, &hvps)
                    .expect("ward complete");
                // Compute error if rigid columns were naively zeroed (Q (Q^T W Q) Q^T only).
                let root: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
                let mut w_exact = vec![0.0; d * d];
                for i in 0..d {
                    for j in 0..d {
                        w_exact[i * d + j] = h_exact[i * d + j] / (root[i] * root[j]);
                    }
                }
                // Internal-only projection P_int W P_int.
                let mut p_int = vec![0.0; d * d];
                for i in 0..d {
                    for j in 0..d {
                        let mut acc = 0.0;
                        for k in 0..n_int {
                            acc += basis.q[i * n_int + k] * basis.q[j * n_int + k];
                        }
                        p_int[i * d + j] = acc;
                    }
                }
                let mut tmp = vec![0.0; d * d];
                let mut vv = vec![0.0; d * d];
                for i in 0..d {
                    for j in 0..d {
                        tmp[i * d + j] =
                            (0..d).map(|k| p_int[i * d + k] * w_exact[k * d + j]).sum();
                    }
                }
                for i in 0..d {
                    for j in 0..d {
                        vv[i * d + j] = (0..d).map(|k| tmp[i * d + k] * p_int[k * d + j]).sum();
                    }
                }
                let zeroed_err = frob_diff(&vv, &w_exact) / frob(&w_exact);
                (wh, w_exact, zeroed_err)
            };

            let (wh, w_exact, zeroed_err) = eval_case(&x);
            let rel = frob_diff(&wh.mass_weighted, &w_exact) / frob(&w_exact);
            worst_rel = worst_rel.max(rel);
            min_wrong_if_zeroed = min_wrong_if_zeroed.min(zeroed_err);
            assert!(wh.rigid_residual < 1.0e-11 * frob(&w_exact));
            assert!(wh.rigid_skew < 1.0e-11 * frob(&w_exact));

            // SE(3) equivariance check.
            let rot = random_rotation(&mut rng);
            let shift = [0.3, -0.4, 1.0];
            let mut x_rot = vec![0.0; d];
            for a in 0..atoms {
                for p in 0..3 {
                    x_rot[3 * a + p] = shift[p]
                        + rot[p][0] * x[3 * a]
                        + rot[p][1] * x[3 * a + 1]
                        + rot[p][2] * x[3 * a + 2];
                }
            }
            let (wh_rot, _, _) = eval_case(&x_rot);
            // Expected: (I_a ⊗ R) W (I_a ⊗ R)^T.
            let mut expected = vec![0.0; d * d];
            for a in 0..atoms {
                for b in 0..atoms {
                    for p in 0..3 {
                        for q in 0..3 {
                            let mut val = 0.0;
                            for r in 0..3 {
                                for s in 0..3 {
                                    val += rot[p][r]
                                        * wh.mass_weighted[(3 * a + r) * d + (3 * b + s)]
                                        * rot[q][s];
                                }
                            }
                            expected[(3 * a + p) * d + (3 * b + q)] = val;
                        }
                    }
                }
            }
            let rot_err = frob_diff(&wh_rot.mass_weighted, &expected) / frob(&wh.mass_weighted);
            worst_rot = worst_rot.max(rot_err);
        }

        assert!(worst_rel < 2.0e-14, "worst relative error {worst_rel:.3e}");
        assert!(worst_rot < 2.0e-14, "worst SE(3) error {worst_rot:.3e}");
        assert!(
            min_wrong_if_zeroed > 1.0e-3,
            "zeroing rigid columns unexpectedly small: {min_wrong_if_zeroed:.3e}"
        );
    }

    #[test]
    fn a_linear_molecule_that_is_bent_by_rounding_has_two_rotations() {
        let masses = [6.0, 6.0, 6.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0].map(|mass| 1822.9 * mass);
        for bend in [0.0, 1e-15, 1e-13, 1e-11] {
            let x = [0.0, bend, 0.0, bend, 0.0, 5.8, 0.0, 0.0, 4.1];
            let basis = ward_rigid_basis(&x, &[0.0; 9], &masses, true).expect("linear");
            assert_eq!(basis.rank, 5, "{bend}");
            assert_eq!((basis.u.len(), basis.q.len()), (9 * 5, 9 * 4));
        }
        // Far from the origin the centre of mass has a larger rounding error, and a larger bend
        // is still a straight molecule.
        for bend in [1e-7, 1e-6] {
            let x = [100.0, 0.0, 0.0, 100.0 + bend, 0.0, 5.8, 100.0, 0.0, 4.1];
            let basis = ward_rigid_basis(&x, &[0.0; 9], &masses, true).expect("linear and far");
            assert_eq!(basis.rank, 5, "{bend}");
        }
        let x = [0.0, 0.0, 0.0, 1e-3, 0.0, 5.8, 0.0, 0.0, 4.1];
        let basis = ward_rigid_basis(&x, &[0.0; 9], &masses, true).expect("bent");
        assert_eq!(basis.rank, 6);
    }

    #[test]
    fn ward_pes_stencils_and_linear_and_translation_only_work() {
        // 1. Nonlinear 4-atom quartic molecule: D5 & D7 are exact up to roundoff
        //    since gradient is cubic (4th and higher derivatives vanish).
        let atoms = 4usize;
        let x = [
            0.0, 0.0, 0.0, 1.2, 0.1, -0.3, -0.4, 1.3, 0.5, 0.7, -0.9, 1.1,
        ];
        let masses = [
            12.0, 12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 16.0, 14.0, 14.0, 14.0,
        ];
        let c = vec![0.8; atoms * atoms];
        let t = vec![1.5; atoms * atoms];
        let mut mol = QuarticMolecule {
            atoms,
            c,
            t,
            calls: 0,
        };
        let (g, h_exact) = mol.exact_grad_hess(&x);

        let wh_d5 = ward_hessian_from_pes(
            &mut mol,
            &x,
            Some(&g),
            &masses,
            1.0e-2,
            FiniteDiffStencil::FivePointD5,
            true,
        )
        .expect("D5");
        // 6 internal directions * 4 displaced evaluations = 24 calls (reusing base gradient).
        assert_eq!(mol.calls, 24);
        assert_eq!(wh_d5.rigid_rank, 6);
        let rel_d5 = frob_diff(&wh_d5.cartesian, &h_exact) / frob(&h_exact);
        assert!(rel_d5 < 1.0e-11, "D5 rel {rel_d5:.3e}");

        mol.calls = 0;
        let wh_d7 = ward_hessian_from_pes(
            &mut mol,
            &x,
            Some(&g),
            &masses,
            1.0e-2,
            FiniteDiffStencil::SevenPointD7,
            true,
        )
        .expect("D7");
        assert_eq!(mol.calls, 36); // 6 internal * 6 displaced
        let rel_d7 = frob_diff(&wh_d7.cartesian, &h_exact) / frob(&h_exact);
        assert!(rel_d7 < 1.0e-11, "D7 rel {rel_d7:.3e}");

        // 2. Translation-only (periodic / external field): rank = 3, 9 internal directions.
        mol.calls = 0;
        let wh_tr = ward_hessian_from_pes(
            &mut mol,
            &x,
            Some(&g),
            &masses,
            1.0e-2,
            FiniteDiffStencil::FivePointD5,
            false,
        )
        .expect("translation-only");
        assert_eq!(wh_tr.rigid_rank, 3);
        assert_eq!(mol.calls, 36); // 9 internal * 4 displaced
        let rel_tr = frob_diff(&wh_tr.cartesian, &h_exact) / frob(&h_exact);
        assert!(rel_tr < 1.0e-11, "translation-only rel {rel_tr:.3e}");

        // 3. Linear 3-atom molecule: rank = 5 (3 translations + 2 rotations), 4 internal dirs.
        let x_lin = [-1.1, 0.0, 0.0, 0.1, 0.0, 0.0, 1.5, 0.0, 0.0];
        let m_lin = [12.0, 12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 16.0];
        let mut lin_mol = QuarticMolecule {
            atoms: 3,
            c: vec![0.9; 9],
            t: vec![1.0; 9],
            calls: 0,
        };
        let (g_lin, h_lin) = lin_mol.exact_grad_hess(&x_lin);
        let wh_lin = ward_hessian_from_pes(
            &mut lin_mol,
            &x_lin,
            Some(&g_lin),
            &m_lin,
            1.0e-2,
            FiniteDiffStencil::FivePointD5,
            true,
        )
        .expect("linear molecule");
        assert_eq!(wh_lin.rigid_rank, 5);
        assert_eq!(lin_mol.calls, 16); // 4 internal * 4 displaced
        let rel_lin = frob_diff(&wh_lin.cartesian, &h_lin) / frob(&h_lin);
        assert!(rel_lin < 1.0e-11, "linear rel {rel_lin:.3e}");

        // 4. Coincident geometry must be refused.
        let x_bad = [0.0; 9];
        assert!(ward_rigid_basis(&x_bad, &g_lin, &m_lin, true).is_err());
    }

    #[test]
    fn ward_projection_keeps_an_invariant_hessian_and_repairs_a_noisy_one() {
        let mut rng = Lcg(20261222);
        for atoms in 2..=6usize {
            let d = 3 * atoms;
            let mol = QuarticMolecule {
                atoms,
                c: (0..atoms * atoms).map(|_| rng.uniform(0.3, 1.2)).collect(),
                t: (0..atoms * atoms).map(|_| rng.uniform(0.8, 2.0)).collect(),
                calls: 0,
            };
            let x: Vec<f64> = (0..d).map(|_| rng.uniform(-1.5, 1.5)).collect();
            let masses: Vec<f64> = (0..atoms)
                .flat_map(|_| [rng.uniform(1.0, 20.0); 3])
                .collect();
            let (gradient, exact) = mol.exact_grad_hess(&x);

            // The gradient away from a stationary point is part of the identity.
            let kept = ward_project_hessian(&x, &gradient, &masses, &exact).unwrap();
            assert!(frob_diff(&kept, &exact) < 1e-12 * frob(&exact));

            // Noise in the Hessian and in the gradient, both without symmetry.
            let mut noisy = exact.clone();
            for row in 0..d {
                for col in 0..=row {
                    let shift = 1e-3 * rng.normal();
                    noisy[row * d + col] += shift;
                    noisy[col * d + row] = noisy[row * d + col];
                }
            }
            let rough: Vec<f64> = gradient.iter().map(|g| g + 1e-5 * rng.normal()).collect();
            let repaired = ward_project_hessian(&x, &rough, &masses, &noisy).unwrap();
            let basis = ward_rigid_basis(&x, &gradient, &masses, true).unwrap();
            let rigid_error = |hessian: &[f64]| -> f64 {
                let mut worst = 0.0_f64;
                for row in 0..d {
                    for col in 0..basis.rank {
                        let image: f64 = (0..d)
                            .map(|k| {
                                hessian[row * d + k] / (masses[row] * masses[k]).sqrt()
                                    * basis.u[k * basis.rank + col]
                            })
                            .sum();
                        worst = worst.max((image - basis.c[row * basis.rank + col]).abs());
                    }
                }
                worst
            };
            assert!(rigid_error(&exact) < 1e-12);
            assert!(rigid_error(&noisy) > 1e-5);
            // What is left on the rigid directions is the gradient error.
            assert!(rigid_error(&repaired) < 2e-5);
            assert!(frob_diff(&repaired, &exact) < frob_diff(&noisy, &exact));
        }
    }
}
