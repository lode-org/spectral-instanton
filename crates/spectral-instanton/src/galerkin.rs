//! Dealiased half-period Galerkin projection and bordered Newton.

use maryada::{EnclosureOps, Interval, IntervalOps};
use rgmin::chord::{chord_newton, ChordError, ChordOptions, ChordProblem, ChordStep, JacobianSource};
use rgmin::secant::{update_symmetric, SecantKind, SecantOutcome};

use crate::counter::CallCounter;
use crate::error::{KrylovRefusal, ShapeContext, ShapeRefusal, SiError};
use crate::linalg::{self, orthonormal_span};
use crate::newton::{LinearResidual, NewtonIterate, StepMetric};
use crate::pes::Pes;
use crate::spectral::{self, PI};
#[cfg(test)]
use crate::trace::{SolverEvent, SolverTraceSink};

pub const HALVING: f64 = 0.5;

/// Iterations `newton_cc` takes before it gives up.
pub const ORBIT_STEPS: usize = 200;

pub fn dealias_m(k_count: usize) -> usize {
    2 * k_count
}

pub use gauss_jacobi_quad::half_period_grid as cc_grid;

pub fn project_force(
    samples: &[f64],
    theta: &[f64],
    weights: &[f64],
    k_count: usize,
    d: usize,
) -> Vec<f64> {
    let n = theta.len();
    let mut out = vec![0.0; k_count * d];
    for k in 0..k_count {
        for t in 0..n {
            let c = (theta[t] * k as f64).cos();
            let w = weights[t] * c;
            for a in 0..d {
                out[k * d + a] += w * samples[t * d + a];
            }
        }
    }
    out
}

pub struct Galerkin {
    pub residual: Vec<f64>,
    pub jac: Option<Vec<f64>>,
}

pub fn galerkin_cc<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
    want_jacobian: bool,
    m: usize,
) -> Result<Galerkin, SiError> {
    let d = masses.len();
    let (theta, _, weights) = cc_grid(m, beta)?;
    let x = crate::dct::cc_synthesize(coeff, k_count, d, m)?;
    let deriv = if want_jacobian { 2 } else { 1 };
    let got = pes.try_evaluate(&x, theta.len(), d, deriv)?;
    counter.add(theta.len(), deriv);
    let omega = 2.0 * PI / beta;
    // A surface that returns no gradient for a gradient batch is refused: a
    // zero gradient would leave the spring term alone in the residual and
    // Newton would converge to an orbit of the free particle.
    let g = match got.gradient {
        Some(g) if g.len() == theta.len() * d => g,
        Some(g) => {
            let (found, n) = (g.len(), theta.len());
            return Err(SiError::value(format!(
                "the surface returned a gradient of length {found} for {n} geometries of {d}"
            )));
        }
        None => {
            return Err(SiError::value(
                "the surface returned no gradient for a gradient batch",
            ))
        }
    };
    let force = crate::dct::cc_project(&g, m, k_count, d, beta)?;
    let mut residual = force;
    for k in 1..k_count {
        let fac = masses_scale(masses, omega, k, beta);
        for a in 0..d {
            residual[k * d + a] += fac[a] * coeff[k * d + a];
        }
    }
    let jac = if want_jacobian {
        let h = match got.hessian {
            Some(h) if h.len() == theta.len() * d * d => h,
            Some(h) => {
                let (found, n) = (h.len(), theta.len());
                return Err(SiError::value(format!(
                    "the surface returned a Hessian of length {found} for {n} geometries of {d}"
                )));
            }
            None => {
                return Err(SiError::value(
                    "the surface returned no Hessian for a Jacobian batch",
                ))
            }
        };
        Some(jacobian(
            &h, &theta, &weights, coeff, k_count, d, omega, beta, masses,
        ))
    } else {
        None
    };
    Ok(Galerkin { residual, jac })
}

fn masses_scale(masses: &[f64], omega: f64, k: usize, beta: f64) -> Vec<f64> {
    let s = (omega * k as f64).powi(2) * (beta / 2.0);
    masses.iter().map(|m| m * s).collect()
}

fn jacobian(
    h: &[f64],
    theta: &[f64],
    weights: &[f64],
    _coeff: &[f64],
    k_count: usize,
    d: usize,
    omega: f64,
    beta: f64,
    masses: &[f64],
) -> Vec<f64> {
    let n = theta.len();
    let kd = k_count * d;
    let mut jac = vec![0.0; kd * kd];
    let mut cos = vec![0.0; n * k_count];
    for t in 0..n {
        for k in 0..k_count {
            cos[t * k_count + k] = (theta[t] * k as f64).cos();
        }
    }
    for t in 0..n {
        for k in 0..k_count {
            let left = weights[t] * cos[t * k_count + k];
            for l in 0..k_count {
                let wgt = left * cos[t * k_count + l];
                for a in 0..d {
                    let p = k * d + a;
                    for b in 0..d {
                        jac[p * kd + (l * d + b)] += wgt * h[(t * d + a) * d + b];
                    }
                }
            }
        }
    }
    for k in 1..k_count {
        let fac = (omega * k as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            let p = k * d + a;
            jac[p * kd + p] += masses[a] * fac;
        }
    }
    jac
}

pub fn potential_integral<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    e_ts: f64,
    m: usize,
) -> Result<f64, SiError> {
    let d = coeff.len() / k_count;
    let (theta, _, weights) = cc_grid(m, beta)?;
    let x = crate::dct::cc_synthesize(coeff, k_count, d, m)?;
    let got = pes.try_evaluate(&x, theta.len(), d, 0)?;
    counter.add(theta.len(), 0);
    let mut s = 0.0;
    for t in 0..theta.len() {
        s += weights[t] * (got.energy[t] - e_ts);
    }
    Ok(s)
}

/// Whether the orbit's translations and rotations are bordered out of the
/// Newton system and the index. True for a free molecule. False for a mobile
/// block anchored to a fixed environment, where those directions are ordinary
/// coordinates with their own residuals. [`crate::OrbitOptions::rigid_generators`]
/// carries the choice of a solve; this function takes the same choice.
pub fn rigid_generators(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    m: usize,
    motion: crate::spectral::ExternalMotion,
    enabled: bool,
) -> Result<(Vec<f64>, usize), SiError> {
    let d = masses.len();
    let n = k_count * d;
    // The flag is an extra opt-out. The frame is the molecule switch.
    // A coordinate count divisible by three does not turn the projection on.
    if !enabled {
        return Ok((vec![], 0));
    }
    if matches!(motion, crate::spectral::ExternalMotion::Molecule { .. })
        && crate::spectral::cartesian_atoms(d).is_none()
    {
        return Err(SiError::value("a molecule has three coordinates per atom"));
    }
    let Some(nat) = crate::spectral::cartesian_atoms(d) else {
        return Ok((vec![], 0));
    };
    let modes = crate::spectral::rigid_modes(motion, nat);
    if modes.count() == 0 {
        return Ok((vec![], 0));
    }
    let mut m_atom = vec![0.0; nat];
    for a in 0..nat {
        m_atom[a] = masses[a * 3];
    }
    let (theta, _, _weights) = cc_grid(m, beta)?;
    let ntheta = theta.len();
    let x = crate::dct::cc_synthesize(coeff, k_count, d, m)?;
    let mut gens: Vec<Vec<f64>> = Vec::with_capacity(modes.count());
    for axis in 0..modes.translations {
        let mut g = vec![0.0; n];
        for a in 0..nat {
            g[axis + 3 * a] = 1.0;
        }
        gens.push(g);
    }
    let mut com = vec![0.0; ntheta * 3];
    let msum: f64 = m_atom.iter().sum();
    for t in 0..ntheta {
        for a in 0..nat {
            for c in 0..3 {
                com[t * 3 + c] += m_atom[a] * x[t * d + a * 3 + c];
            }
        }
        for c in 0..3 {
            com[t * 3 + c] /= msum;
        }
    }
    let mut mean = vec![0.0; d];
    for t in 0..ntheta {
        for i in 0..d {
            mean[i] += x[t * d + i];
        }
    }
    let beads = ntheta as f64;
    for value in &mut mean {
        *value /= beads;
    }
    // Three rotations of a collinear frame disagree with the linear rotor
    // `molecule_is_linear` already certified. Two atoms stay linear either way.
    if matches!(
        motion,
        crate::spectral::ExternalMotion::Molecule { linear: false }
    ) && crate::spectral::molecule_is_linear(&mean, masses)?
    {
        let linear_rotations = crate::spectral::rigid_modes(
            crate::spectral::ExternalMotion::Molecule { linear: true },
            nat,
        )
        .rotations;
        if modes.rotations != linear_rotations {
            return Err(SiError::RotationalRankMismatch {
                orbit_rot_rank: modes.rotations,
                ts_rot_rank: linear_rotations,
            });
        }
    }
    let axes = crate::spectral::rotation_axes(&mean, masses, modes.rotations)?;
    for e in axes {
        let mut disp = vec![0.0; ntheta * d];
        for t in 0..ntheta {
            for a in 0..nat {
                let rel = [
                    x[t * d + a * 3] - com[t * 3],
                    x[t * d + a * 3 + 1] - com[t * 3 + 1],
                    x[t * d + a * 3 + 2] - com[t * 3 + 2],
                ];
                let cx = cross(e, rel);
                for c in 0..3 {
                    disp[t * d + a * 3 + c] = cx[c];
                }
            }
        }
        let mut integ = crate::dct::cc_project(&disp, m, k_count, d, beta)?;
        for a in 0..d {
            integ[a] /= beta;
        }
        let scale = 2.0 / beta;
        for k in 1..k_count {
            for a in 0..d {
                integ[k * d + a] *= scale;
            }
        }
        gens.push(integ);
    }
    let ng = gens.len();
    let mut stacked = vec![0.0; n * ng];
    for g in 0..ng {
        for i in 0..n {
            stacked[i * ng + g] = gens[g][i];
        }
    }
    orthonormal_span(&stacked, n, ng)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The residual with the rigid generators projected out, and its mass-weighted
/// infinity norm. A non-finite entry is refused with [`SiError::NonFinite`]:
/// the norm is what Newton compares against its tolerance, and `NaN > gmax`
/// being false would leave a finite peak for a residual that is not a number.
pub fn projected_residual(
    residual: &[f64],
    k_count: usize,
    d: usize,
    q: &[f64],
    rank: usize,
    masses: &[f64],
) -> Result<(Vec<f64>, f64), SiError> {
    let n = k_count * d;
    let mut r = residual.to_vec();
    linalg::project_out(q, n, rank, &mut r);
    let mut gmax = 0.0;
    for k in 0..k_count {
        for a in 0..d {
            let v = (r[k * d + a] / masses[a].sqrt()).abs();
            if !v.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("a projected residual entry"),
                });
            }
            if v > gmax {
                gmax = v;
            }
        }
    }
    Ok((r, gmax))
}

pub fn bordered_jacobian(jac: &[f64], n: usize, q: &[f64], rank: usize) -> Vec<f64> {
    let m = n + rank;
    let mut out = vec![0.0; m * m];
    for i in 0..n {
        for j in 0..n {
            out[i * m + j] = 0.5 * (jac[i * n + j] + jac[j * n + i]);
        }
    }
    for i in 0..n {
        for j in 0..rank {
            let v = q[i * rank + j];
            out[i * m + (n + j)] = v;
            out[(n + j) * m + i] = v;
        }
    }
    out
}

/// Action Hessian times one coefficient direction.
///
/// `v` is mode-major, the same layout as the residual. A constant cosine
/// (`k = 0`) has no kinetic term. Each later mode adds
/// `mass * (2 pi k / beta)^2 * (beta / 2) * v`. Negative curvature in `h`
/// stays in the product. The dense `jacobian` contraction is the reference.
pub fn jacobian_matvec(
    h: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    v: &[f64],
) -> Result<Vec<f64>, SiError> {
    apply_hessian(h, m, k_count, d, beta, masses, v, false)
}

fn jacobian_transpose_matvec(
    h: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    v: &[f64],
) -> Result<Vec<f64>, SiError> {
    apply_hessian(h, m, k_count, d, beta, masses, v, true)
}

fn apply_hessian(
    h: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    v: &[f64],
    transpose: bool,
) -> Result<Vec<f64>, SiError> {
    let (theta, _, weights) = cc_grid(m, beta)?;
    let n = theta.len();
    let omega = 2.0 * PI / beta;
    let mut cos = vec![0.0; n * k_count];
    for t in 0..n {
        for k in 0..k_count {
            cos[t * k_count + k] = (theta[t] * k as f64).cos();
        }
    }
    let mut dx = vec![0.0; n * d];
    for t in 0..n {
        for l in 0..k_count {
            let c = cos[t * k_count + l];
            for b in 0..d {
                dx[t * d + b] += c * v[l * d + b];
            }
        }
    }
    let mut y = vec![0.0; n * d];
    for t in 0..n {
        for a in 0..d {
            let mut s = 0.0;
            for b in 0..d {
                let hab = if transpose {
                    h[(t * d + b) * d + a]
                } else {
                    h[(t * d + a) * d + b]
                };
                s += hab * dx[t * d + b];
            }
            y[t * d + a] = s;
        }
    }
    let mut out = vec![0.0; k_count * d];
    for t in 0..n {
        for k in 0..k_count {
            let w = weights[t] * cos[t * k_count + k];
            for a in 0..d {
                out[k * d + a] += w * y[t * d + a];
            }
        }
    }
    for k in 1..k_count {
        let fac = (omega * k as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            out[k * d + a] += masses[a] * fac * v[k * d + a];
        }
    }
    Ok(out)
}

/// Bordered Newton operator. The coefficient block is the symmetric part of
/// the action Hessian. `newton_cc` still factors that matrix; this product
/// is not that solve.
pub fn bordered_matvec(
    h: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    q: &[f64],
    rank: usize,
    v: &[f64],
) -> Result<Vec<f64>, SiError> {
    let n = k_count * d;
    let jv = jacobian_matvec(h, m, k_count, d, beta, masses, &v[..n])?;
    let jtv = jacobian_transpose_matvec(h, m, k_count, d, beta, masses, &v[..n])?;
    let mut out = vec![0.0; n + rank];
    for i in 0..n {
        out[i] = 0.5 * (jv[i] + jtv[i]);
        for j in 0..rank {
            out[i] += q[i * rank + j] * v[n + j];
        }
    }
    for j in 0..rank {
        let mut s = 0.0;
        for i in 0..n {
            s += q[i * rank + j] * v[i];
        }
        out[n + j] = s;
    }
    Ok(out)
}

pub struct KrylovSolve {
    pub x: Vec<f64>,
    /// Absolute true residual `‖b − Ax‖`.
    pub residual: f64,
    /// Arnoldi steps. The true-residual product that ends a restart is not an iteration.
    pub iterations: usize,
    /// `residual / ‖b‖`, recomputed from `‖b − Ax‖`. This is a true relative residual.
    ///
    /// Zero when the right-hand side is zero. See
    /// [`KrylovSolve::final_relative_residual`] for the unambiguous form.
    pub relative_residual: f64,
    /// `‖b − Ax‖ / ‖b‖` of the returned `x`. `None` when no Krylov iteration
    /// ran because `b` is zero (or the system is empty), so the ratio is undefined.
    pub final_relative_residual: Option<f64>,
}

fn finite_product(product: &[f64], quantity: &'static str) -> Result<(), SiError> {
    if product.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(SiError::NonFinite {
            quantity: quantity.into(),
        })
    }
}

fn krylov_relative(residual: f64, scale: f64) -> f64 {
    if scale > 0.0 {
        residual / scale
    } else {
        0.0
    }
}

/// Restarted GMRES for `A x = rhs`. `matvec` is the only access to `A`.
///
/// The same iteration solves the bordered Newton matrix and the matrix-free
/// action Jacobian. A short Krylov basis is returned when the relative
/// residual is still above `tol`, so an inexact Newton step can use it.
pub fn krylov_solve<F>(
    mut matvec: F,
    rhs: &[f64],
    tol: f64,
    restart: usize,
) -> Result<KrylovSolve, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    let n = rhs.len();
    let mut x = vec![0.0; n];
    let mut r = rhs.to_vec();
    let mut beta_r = norm2(&r);
    if !beta_r.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the Krylov right-hand side norm"),
        });
    }
    if beta_r == 0.0 || n == 0 {
        return Ok(KrylovSolve {
            x,
            residual: beta_r,
            iterations: 0,
            relative_residual: 0.0,
            final_relative_residual: None,
        });
    }
    if restart == 0 {
        return Err(SiError::Krylov(KrylovRefusal::NonPositiveRestart));
    }
    let restart = restart.min(n);
    let scale = norm2(rhs);
    if scale == 0.0 {
        return Ok(KrylovSolve {
            x,
            residual: 0.0,
            iterations: 0,
            relative_residual: 0.0,
            final_relative_residual: None,
        });
    }
    let mut best_x = x.clone();
    let mut best_r = beta_r;
    let mut iterations = 0usize;
    for _cycle in 0..8 {
        let started = beta_r;
        let mut v = vec![vec![0.0; n]; restart + 1];
        for i in 0..n {
            v[0][i] = r[i] / beta_r;
        }
        let mut hess = vec![0.0; (restart + 1) * restart];
        let mut used = 0usize;
        for j in 0..restart {
            iterations += 1;
            let mut w = matvec(&v[j])?;
            finite_product(&w, "the Krylov operator product")?;
            if w.len() != n {
                return Err(SiError::Shape(ShapeRefusal::Mismatch {
                    context: ShapeContext::GmresProduct,
                    expected: n,
                    found: w.len(),
                }));
            }
            for i in 0..=j {
                let hij = dot(&v[i], &w);
                hess[i * restart + j] = hij;
                for t in 0..n {
                    w[t] -= hij * v[i][t];
                }
            }
            let hnext = norm2(&w);
            hess[(j + 1) * restart + j] = hnext;
            used = j + 1;
            if hnext == 0.0 {
                break;
            }
            for t in 0..n {
                v[j + 1][t] = w[t] / hnext;
            }
        }
        let y = gmres_least_squares(&hess, restart, used, beta_r);
        for j in 0..used {
            for t in 0..n {
                x[t] += y[j] * v[j][t];
            }
        }
        let ax = matvec(&x)?;
        finite_product(&ax, "the Krylov operator product")?;
        if ax.len() != n {
            return Err(SiError::Shape(ShapeRefusal::Mismatch {
                context: ShapeContext::GmresProduct,
                expected: n,
                found: ax.len(),
            }));
        }
        for i in 0..n {
            r[i] = rhs[i] - ax[i];
        }
        beta_r = norm2(&r);
        if beta_r < best_r {
            best_r = beta_r;
            best_x.clone_from(&x);
        }
        if beta_r <= tol * scale || beta_r >= started {
            break;
        }
    }
    if !best_r.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the Krylov residual norm"),
        });
    }
    Ok(KrylovSolve {
        x: best_x,
        residual: best_r,
        iterations,
        relative_residual: krylov_relative(best_r, scale),
        final_relative_residual: Some(best_r / scale),
    })
}

/// Why MINRES stopped. A Lanczos breakdown is returned to the caller; exhausting
/// the Krylov dimension without meeting `tol` is an error from the solver.
#[derive(Clone, Debug, PartialEq)]
pub enum MinresOutcome {
    /// `b = 0`, so `x = 0` solves `A x = b` and the operator was not applied.
    ZeroRhs(Vec<f64>),
    /// `||b - A x||` is at most `tol * ||b||`.
    Converged(Vec<f64>),
    /// The next update would leave the trust ball. `x` lies on the sphere.
    OnTrustBoundary(Vec<f64>),
    /// A Lanczos coefficient vanished (`gamma` or the next basis norm).
    Breakdown { x: Vec<f64>, residual: f64 },
    /// The Krylov dimension was exhausted and the estimated residual is still above `tol`.
    Exhausted { x: Vec<f64>, residual: f64 },
}

/// MINRES for a symmetric (possibly indefinite) operator. `matvec` is the
/// only access to the operator.
pub fn minres_solve<F>(matvec: F, rhs: &[f64], tol: f64) -> Result<MinresOutcome, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    Ok(minres_solve_traced(matvec, rhs, tol)?.outcome)
}

pub(crate) fn minres_solve_traced<F>(matvec: F, rhs: &[f64], tol: f64) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    minres_core_traced(matvec, rhs, tol, Ball::Open, &vec![1.0; rhs.len()])
}

/// MINRES in the Euclidean ball of radius `radius`. The iterate is the
/// solution when the linear residual meets `tol`, and the boundary point
/// when the next update would leave the ball.
pub(crate) fn minres_within_traced<F>(
    matvec: F,
    rhs: &[f64],
    tol: f64,
    radius: f64,
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    if !(radius > 0.0) {
        return Err(SiError::runtime("MINRES trust radius is not positive"));
    }
    minres_core_traced(
        matvec,
        rhs,
        tol,
        Ball::Closed(radius),
        &vec![1.0; rhs.len()],
    )
}

/// MINRES preconditioned by a positive diagonal `stiffness`, with the trust
/// ball measured on the original unknown. The change of variables is
/// `x_i = z_i / sqrt(M_i)`.
pub(crate) fn minres_preconditioned_traced<F>(
    matvec: F,
    rhs: &[f64],
    tol: f64,
    radius: f64,
    stiffness: &[f64],
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    if !(radius > 0.0) {
        return Err(SiError::runtime("MINRES trust radius is not positive"));
    }
    minres_scaled_traced(matvec, rhs, tol, Ball::Closed(radius), stiffness)
}

/// Preconditioned MINRES with no trust ball. The diagonal is the same
/// positive operator as [`minres_preconditioned_traced`].
pub(crate) fn minres_preconditioned_open_traced<F>(
    matvec: F,
    rhs: &[f64],
    tol: f64,
    stiffness: &[f64],
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    minres_scaled_traced(matvec, rhs, tol, Ball::Open, stiffness)
}

/// Open MINRES with a symmetric positive scaling `apply` equal to `M^{-1/2}`.
pub fn minres_open_scaled<F, P>(
    matvec: F,
    rhs: &[f64],
    tol: f64,
    apply: P,
) -> Result<MinresOutcome, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
    P: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    Ok(minres_open_scaled_traced(matvec, rhs, tol, apply)?.outcome)
}

pub(crate) fn minres_open_scaled_traced<F, P>(
    mut matvec: F,
    rhs: &[f64],
    tol: f64,
    mut apply: P,
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
    P: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    let rhs_scaled = apply(rhs)?;
    let run = minres_core_traced(
        |direction| {
            let physical = apply(direction)?;
            let product = matvec(&physical)?;
            if product.len() != rhs.len() {
                return Err(SiError::value(
                    "MINRES product length does not match the system",
                ));
            }
            apply(&product)
        },
        &rhs_scaled,
        tol,
        Ball::Open,
        &vec![1.0; rhs.len()],
    )?;
    let outcome = match run.outcome {
        MinresOutcome::ZeroRhs(z) => MinresOutcome::ZeroRhs(apply(&z)?),
        MinresOutcome::Converged(z) => MinresOutcome::Converged(apply(&z)?),
        MinresOutcome::OnTrustBoundary(z) => MinresOutcome::OnTrustBoundary(apply(&z)?),
        MinresOutcome::Breakdown { x, residual } => MinresOutcome::Breakdown {
            x: apply(&x)?,
            residual,
        },
        MinresOutcome::Exhausted { x, residual } => MinresOutcome::Exhausted {
            x: apply(&x)?,
            residual,
        },
    };
    Ok(MinresRun {
        outcome,
        trace: run.trace,
    })
}

fn minres_scaled_traced<F>(
    mut matvec: F,
    rhs: &[f64],
    tol: f64,
    ball: Ball,
    stiffness: &[f64],
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    if rhs.len() != stiffness.len() {
        return Err(SiError::value(
            "MINRES preconditioner length does not match the right-hand side",
        ));
    }
    let mut scale = Vec::with_capacity(stiffness.len());
    for value in stiffness {
        if !(value > &0.0) {
            return Err(SiError::runtime(
                "the free-ring preconditioner is not positive",
            ));
        }
        scale.push(value.sqrt().recip());
    }
    let mut rhs_z = Vec::with_capacity(rhs.len());
    for (component, factor) in rhs.iter().zip(&scale) {
        rhs_z.push(component * factor);
    }
    let run = minres_core_traced(
        |z| {
            let x = scale_vec(z, &scale);
            let hx = matvec(&x)?;
            if hx.len() != scale.len() {
                return Err(SiError::value(
                    "MINRES product length does not match the system",
                ));
            }
            Ok(scale_vec(&hx, &scale))
        },
        &rhs_z,
        tol,
        ball,
        &scale,
    )?;
    Ok(MinresRun {
        outcome: scale_outcome(run.outcome, &scale),
        trace: run.trace,
    })
}

pub(crate) enum Ball {
    Open,
    Closed(f64),
}

fn scale_vec(z: &[f64], scale: &[f64]) -> Vec<f64> {
    z.iter()
        .zip(scale)
        .map(|(value, factor)| value * factor)
        .collect()
}

fn scale_outcome(outcome: MinresOutcome, scale: &[f64]) -> MinresOutcome {
    match outcome {
        MinresOutcome::ZeroRhs(z) => MinresOutcome::ZeroRhs(scale_vec(&z, scale)),
        MinresOutcome::Converged(z) => MinresOutcome::Converged(scale_vec(&z, scale)),
        MinresOutcome::OnTrustBoundary(z) => MinresOutcome::OnTrustBoundary(scale_vec(&z, scale)),
        MinresOutcome::Breakdown { x, residual } => MinresOutcome::Breakdown {
            x: scale_vec(&x, scale),
            residual,
        },
        MinresOutcome::Exhausted { x, residual } => MinresOutcome::Exhausted {
            x: scale_vec(&x, scale),
            residual,
        },
    }
}

/// Linear-solve record. `residual` is the absolute residual the stop test used.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KrylovTrace {
    pub iterations: usize,
    pub residual: f64,
    pub bnorm: f64,
    /// Set when `residual` is a Givens or Lanczos estimate rather than `‖b − Ax‖`.
    pub estimated: bool,
}

impl KrylovTrace {
    pub(crate) fn exact_zero() -> Self {
        Self {
            iterations: 0,
            residual: 0.0,
            bnorm: 0.0,
            estimated: false,
        }
    }

    pub(crate) fn relative(self) -> f64 {
        if self.bnorm > 0.0 {
            self.residual / self.bnorm
        } else {
            0.0
        }
    }

    /// `residual / bnorm`, or `None` when the right-hand side was zero and
    /// the ratio is undefined.
    pub(crate) fn relative_checked(self) -> Option<f64> {
        if self.bnorm > 0.0 {
            Some(self.residual / self.bnorm)
        } else {
            None
        }
    }

    /// The same absolute residual measured against `system_norm`, the norm of
    /// the right-hand side of the system that posed the solve. A solve that
    /// started from a recycled guess ran on the remainder, whose norm is the
    /// `bnorm` of the trace.
    pub(crate) fn relative_to(self, system_norm: f64) -> Option<f64> {
        if system_norm > 0.0 {
            Some(self.residual / system_norm)
        } else {
            None
        }
    }
}

pub(crate) struct MinresRun {
    pub outcome: MinresOutcome,
    pub trace: KrylovTrace,
}

#[cfg(test)]
pub(crate) fn gmres_open_traced<F>(
    matvec: F,
    rhs: &[f64],
    tol: f64,
    newton_step: usize,
    sink: &mut dyn SolverTraceSink,
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    let rhs_norm = norm2(rhs);
    gmres_open(matvec, rhs, tol, |iteration, residual| {
        if rhs_norm > 0.0 {
            sink.record(&SolverEvent::GmresSweep {
                newton_step,
                sweep: iteration - 1,
                relative_residual: residual / rhs_norm,
                absolute_residual: residual,
                krylov_dimension: iteration,
            });
        }
    })
}

/// Full GMRES with no restart (Saad and Schultz 1986): Arnoldi by two
/// passes of modified Gram–Schmidt, which keeps the basis orthogonal to
/// working precision (Giraud, Langou and Rozložník 2005), and Givens
/// rotations on the Hessenberg matrix. Stops at `‖b − A x‖ ≤ tol ‖b‖` or
/// when the Krylov space is exhausted. A vanishing subdiagonal makes the
/// rotated residual vanish, so it ends the run through the tolerance test.
/// `observe(iterations, residual)` follows every Arnoldi step with the
/// Givens estimate; it only reads, so it cannot change the run.
pub(crate) fn gmres_open<F, O>(
    mut matvec: F,
    rhs: &[f64],
    tol: f64,
    mut observe: O,
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
    O: FnMut(usize, f64),
{
    let n = rhs.len();
    if n == 0 {
        return Err(SiError::value("GMRES was given an empty system"));
    }
    let bnorm = norm2(rhs);
    if !bnorm.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the GMRES right-hand side norm"),
        });
    }
    if !(bnorm > 0.0) {
        return Ok(MinresRun {
            outcome: MinresOutcome::ZeroRhs(vec![0.0; n]),
            trace: KrylovTrace::exact_zero(),
        });
    }
    let mut basis: Vec<Vec<f64>> = vec![rhs.iter().map(|v| v / bnorm).collect()];
    // Column j of the rotated Hessenberg matrix, upper triangle only.
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut cs: Vec<f64> = Vec::new();
    let mut sn: Vec<f64> = Vec::new();
    let mut g = vec![bnorm];
    let solution =
        |columns: &[Vec<f64>], g: &[f64], basis: &[Vec<f64>]| -> Result<Vec<f64>, SiError> {
            let k = columns.len();
            let mut y = vec![0.0; k];
            for i in (0..k).rev() {
                let mut s = g[i];
                for j in (i + 1)..k {
                    s -= columns[j][i] * y[j];
                }
                let diag = columns[i][i];
                if !(diag.abs() > 0.0) {
                    return Err(SiError::runtime("GMRES met a singular Hessenberg matrix"));
                }
                y[i] = s / diag;
            }
            let mut x = vec![0.0; n];
            for (c, v) in y.iter().zip(basis) {
                for (slot, value) in x.iter_mut().zip(v) {
                    *slot += c * value;
                }
            }
            Ok(x)
        };
    for (step, j) in (0..n).enumerate() {
        let iterations = step + 1;
        let mut w = matvec(&basis[j])?;
        if w.len() != n {
            return Err(SiError::value(
                "GMRES product length does not match the system",
            ));
        }
        finite_product(&w, "the GMRES operator product")?;
        let mut h = vec![0.0; j + 2];
        for _pass in 0..2 {
            for (i, v) in basis.iter().enumerate() {
                let c = dot(v, &w);
                h[i] += c;
                for (slot, value) in w.iter_mut().zip(v) {
                    *slot -= c * value;
                }
            }
        }
        let sub = norm2(&w);
        h[j + 1] = sub;
        for i in 0..j {
            let (a, b) = (h[i], h[i + 1]);
            h[i] = cs[i] * a + sn[i] * b;
            h[i + 1] = -sn[i] * a + cs[i] * b;
        }
        let r = h[j].hypot(h[j + 1]);
        if !(r > 0.0) {
            return Err(SiError::runtime("GMRES met a singular Hessenberg matrix"));
        }
        let (c, s) = (h[j] / r, h[j + 1] / r);
        h[j] = r;
        h.truncate(j + 1);
        cs.push(c);
        sn.push(s);
        let gj = g[j];
        g[j] = c * gj;
        g.push(-s * gj);
        columns.push(h);
        let residual = g[j + 1].abs();
        let trace = KrylovTrace {
            iterations,
            residual,
            bnorm,
            estimated: true,
        };
        observe(iterations, residual);
        if residual <= tol * bnorm {
            return Ok(MinresRun {
                outcome: MinresOutcome::Converged(solution(&columns, &g, &basis)?),
                trace,
            });
        }
        if j + 1 == n {
            return Ok(MinresRun {
                outcome: MinresOutcome::Exhausted {
                    x: solution(&columns, &g, &basis)?,
                    residual,
                },
                trace,
            });
        }
        basis.push(w.iter().map(|v| v / sub).collect());
    }
    Err(SiError::runtime(
        "GMRES left its Krylov loop without a result",
    ))
}

pub(crate) fn minres_core_traced<F>(
    mut matvec: F,
    rhs: &[f64],
    tol: f64,
    ball: Ball,
    scale: &[f64],
) -> Result<MinresRun, SiError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
{
    let n = rhs.len();
    if n == 0 {
        return Err(SiError::value("MINRES was given an empty system"));
    }
    if scale.len() != n {
        return Err(SiError::value(
            "MINRES scaling length does not match the system",
        ));
    }
    let bnorm = norm2(rhs);
    if !bnorm.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the MINRES right-hand side norm"),
        });
    }
    if bnorm == 0.0 {
        return Ok(MinresRun {
            outcome: MinresOutcome::ZeroRhs(vec![0.0; n]),
            trace: KrylovTrace::exact_zero(),
        });
    }
    let mut x = vec![0.0; n];
    let mut beta = bnorm;
    let mut v_prev = vec![0.0; n];
    let mut v: Vec<f64> = rhs.iter().map(|component| component / beta).collect();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut w_prev2 = vec![0.0; n];
    let mut w_prev = vec![0.0; n];
    let mut cs = -1.0;
    let mut sn = 0.0;
    let mut eps_rot = 0.0;
    let mut dbar = 0.0;
    let mut phibar = beta;
    let mut residual = beta;
    let mut iterations = 0usize;
    for _ in 0..n {
        iterations += 1;
        let p = matvec(&v)?;
        if p.len() != n {
            return Err(SiError::value(
                "MINRES product length does not match the system",
            ));
        }
        finite_product(&p, "the MINRES operator product")?;
        let alpha = dot(&v, &p);
        let mut lanczos = p;
        for i in 0..n {
            lanczos[i] -= alpha * v[i] + beta * v_prev[i];
        }
        // Full reorthogonalization. The three-term recurrence loses
        // orthogonality on an indefinite operator, and the estimated
        // residual then stalls above the action tolerance.
        for q in &basis {
            let coeff = dot(q, &lanczos);
            for i in 0..n {
                lanczos[i] -= coeff * q[i];
            }
        }
        basis.push(v.clone());
        let beta_next = norm2(&lanczos);
        let old_eps = eps_rot;
        let delta = cs * dbar + sn * alpha;
        let gbar = sn * dbar - cs * alpha;
        eps_rot = sn * beta_next;
        dbar = -cs * beta_next;
        let gamma = (gbar * gbar + beta_next * beta_next).sqrt();
        if gamma == 0.0 {
            return Ok(MinresRun {
                outcome: MinresOutcome::Breakdown { x, residual },
                trace: KrylovTrace {
                    iterations,
                    residual,
                    bnorm,
                    estimated: true,
                },
            });
        }
        cs = gbar / gamma;
        sn = beta_next / gamma;
        let phi = cs * phibar;
        phibar = sn * phibar;
        let mut w = vec![0.0; n];
        let mut trial = x.clone();
        for i in 0..n {
            w[i] = (v[i] - old_eps * w_prev2[i] - delta * w_prev[i]) / gamma;
            trial[i] += phi * w[i];
        }
        if let Ball::Closed(radius) = ball {
            if scaled_norm(&trial, scale) > radius {
                let inside = scale_vec(&x, scale);
                let outside = scale_vec(&trial, scale);
                let step = boundary_fraction(&inside, &outside, radius)?;
                for i in 0..n {
                    x[i] += step * (trial[i] - x[i]);
                }
                return Ok(MinresRun {
                    outcome: MinresOutcome::OnTrustBoundary(x),
                    trace: KrylovTrace {
                        iterations,
                        residual,
                        bnorm,
                        estimated: true,
                    },
                });
            }
        }
        x = trial;
        residual = phibar.abs();
        let trace = KrylovTrace {
            iterations,
            residual,
            bnorm,
            estimated: true,
        };
        if residual <= tol * bnorm {
            return Ok(MinresRun {
                outcome: MinresOutcome::Converged(x),
                trace,
            });
        }
        if beta_next == 0.0 {
            return Ok(MinresRun {
                outcome: MinresOutcome::Breakdown { x, residual },
                trace,
            });
        }
        w_prev2.clone_from(&w_prev);
        w_prev.clone_from(&w);
        v_prev.clone_from(&v);
        for i in 0..n {
            v[i] = lanczos[i] / beta_next;
        }
        beta = beta_next;
    }
    Ok(MinresRun {
        outcome: MinresOutcome::Exhausted { x, residual },
        trace: KrylovTrace {
            iterations,
            residual,
            bnorm,
            estimated: true,
        },
    })
}

fn scaled_norm(z: &[f64], scale: &[f64]) -> f64 {
    dot(&scale_vec(z, scale), &scale_vec(z, scale)).sqrt()
}

fn boundary_fraction(inside: &[f64], outside: &[f64], radius: f64) -> Result<f64, SiError> {
    let mut step = vec![0.0; inside.len()];
    for i in 0..inside.len() {
        step[i] = outside[i] - inside[i];
    }
    let dd = dot(&step, &step);
    let ad = dot(inside, &step);
    let c0 = dot(inside, inside) - radius * radius;
    let disc = ad * ad - dd * c0;
    if !(dd > 0.0) || disc < 0.0 {
        return Err(SiError::runtime(
            "the trust step has no intersection with the sphere",
        ));
    }
    let root = disc.sqrt();
    let backward = (-ad - root) / dd;
    let forward = (-ad + root) / dd;
    if forward > 0.0 && forward <= 1.0 {
        Ok(forward)
    } else if backward > 0.0 && backward <= 1.0 {
        Ok(backward)
    } else {
        Err(SiError::runtime(
            "the trust step has no intersection with the sphere",
        ))
    }
}

/// Optional GMRES solve of the bordered operator. `newton_cc` does not call this.
pub fn krylov_bordered_solve(
    h: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    q: &[f64],
    rank: usize,
    rhs: &[f64],
    tol: f64,
) -> Result<KrylovSolve, SiError> {
    let solved = krylov_solve(
        |v| bordered_matvec(h, m, k_count, d, beta, masses, q, rank, v),
        rhs,
        tol,
        24.min(rhs.len()),
    )?;
    let scale = norm2(rhs);
    if scale == 0.0 {
        return Ok(KrylovSolve {
            x: vec![0.0; rhs.len()],
            residual: 0.0,
            iterations: 0,
            relative_residual: 0.0,
            final_relative_residual: None,
        });
    }
    if solved.residual <= tol * scale {
        Ok(solved)
    } else {
        Err(SiError::runtime(format!(
            "Krylov bordered solve stopped at residual {}",
            solved.residual
        )))
    }
}

fn gmres_least_squares(hess: &[f64], restart: usize, used: usize, beta: f64) -> Vec<f64> {
    let rows = used + 1;
    let mut r = vec![0.0; rows];
    r[0] = beta;
    let mut h = vec![0.0; rows * used];
    for i in 0..rows {
        for j in 0..used {
            h[i * used + j] = hess[i * restart + j];
        }
    }
    for j in 0..used {
        let mut norm = 0.0;
        for i in j..rows {
            norm += h[i * used + j] * h[i * used + j];
        }
        norm = norm.sqrt();
        if norm == 0.0 {
            continue;
        }
        let mut sign = h[j * used + j];
        if sign >= 0.0 {
            sign = 1.0;
        } else {
            sign = -1.0;
        }
        let u1 = h[j * used + j] + sign * norm;
        let mut u = vec![0.0; rows - j];
        u[0] = u1;
        for i in (j + 1)..rows {
            u[i - j] = h[i * used + j];
        }
        let unorm = norm2(&u);
        for x in &mut u {
            *x /= unorm;
        }
        for col in j..used {
            let mut dot_u = 0.0;
            for i in j..rows {
                dot_u += u[i - j] * h[i * used + col];
            }
            for i in j..rows {
                h[i * used + col] -= 2.0 * u[i - j] * dot_u;
            }
        }
        let mut dot_r = 0.0;
        for i in j..rows {
            dot_r += u[i - j] * r[i];
        }
        for i in j..rows {
            r[i] -= 2.0 * u[i - j] * dot_r;
        }
    }
    let mut y = vec![0.0; used];
    for i in (0..used).rev() {
        let mut s = r[i];
        for j in (i + 1)..used {
            s -= h[i * used + j] * y[j];
        }
        let diag = h[i * used + i];
        y[i] = if diag == 0.0 { 0.0 } else { s / diag };
    }
    y
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub struct NewtonOut {
    pub coeff: Vec<f64>,
    #[allow(dead_code)]
    pub residual: f64,
    /// One record per outer iteration, including a step the line search rejected.
    pub iterates: Vec<NewtonIterate>,
    /// Cartesian Hessians of the last Jacobian this solve measured, or the
    /// ones in [`ChordControls::carried`] when it measured none.
    pub hessians: Option<MeasuredHessians>,
}

/// Cartesian Hessians measured for one bordered orbit Jacobian.
///
/// `columns` holds the unsymmetrised products at the `m + 1` half-period
/// nodes, laid out as `[(t d + row) d + column]`.
#[derive(Clone, Debug)]
pub struct MeasuredHessians {
    pub m: usize,
    pub beta: f64,
    pub k_count: usize,
    pub coeff: Vec<f64>,
    pub columns: Vec<f64>,
}

impl MeasuredHessians {
    /// Whether these products were measured on this orbit. The comparison is bitwise.
    pub fn matches(&self, coeff: &[f64], k_count: usize, beta: f64) -> bool {
        self.k_count == k_count
            && self.beta.to_bits() == beta.to_bits()
            && self.coeff.len() == coeff.len()
            && self
                .coeff
                .iter()
                .zip(coeff)
                .all(|(left, right)| left.to_bits() == right.to_bits())
    }

    fn fits_grid(&self, m: usize, d: usize, beta: f64) -> bool {
        self.m == m
            && self.columns.len() == (m + 1) * d * d
            && self.beta.to_bits() == beta.to_bits()
    }
}

/// `α ‖δc‖_∞`, `α ‖δc‖₂` and `α ‖M^{1/2} δc‖₂` of a coefficient correction
/// laid out as `index = mode * d + atom`, with `α` the line-search fraction.
///
/// A non-finite coefficient, or a norm that overflows, is refused with
/// [`SiError::NonFinite`]: a step whose size is not a number must not be
/// recorded as taken.
pub(crate) fn coefficient_step_norms(
    step: &[f64],
    masses: &[f64],
    fraction: f64,
) -> Result<(f64, f64, f64), SiError> {
    let d = masses.len();
    let mut peak = 0.0_f64;
    let mut plain = 0.0_f64;
    let mut weighted = 0.0_f64;
    for (index, component) in step.iter().enumerate() {
        let magnitude = component.abs();
        if !magnitude.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a Newton step coefficient"),
            });
        }
        peak = peak.max(magnitude);
        let square = component * component;
        plain += square;
        weighted += masses[index % d] * square;
    }
    let scale = fraction.abs();
    let norms = (scale * peak, scale * plain.sqrt(), scale * weighted.sqrt());
    for (value, quantity) in [
        (norms.0, "the Newton step infinity norm"),
        (norms.1, "the Newton step Euclidean norm"),
        (norms.2, "the Newton step mass-weighted norm"),
    ] {
        if !value.is_finite() {
            return Err(SiError::NonFinite {
                quantity: quantity.into(),
            });
        }
    }
    Ok(norms)
}

/// Galerkin Jacobian times `v`, from one directional product at each node.
///
/// The bead Hessian is not stored. The kinetic term is the same diagonal
/// `jacobian` adds.
pub fn product_jacobian_matvec<P: Pes>(
    coeff: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    v: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<Vec<f64>, SiError> {
    let (theta, _, weights) = cc_grid(m, beta)?;
    let nodes = theta.len();
    let omega = 2.0 * PI / beta;
    let x = crate::dct::cc_synthesize(coeff, k_count, d, m)?;
    let mut cos = vec![0.0; nodes * k_count];
    for t in 0..nodes {
        for k in 0..k_count {
            cos[t * k_count + k] = (theta[t] * k as f64).cos();
        }
    }
    let mut dx = vec![0.0; nodes * d];
    for t in 0..nodes {
        for l in 0..k_count {
            let c = cos[t * k_count + l];
            for b in 0..d {
                dx[t * d + b] += c * v[l * d + b];
            }
        }
    }
    let mut y = vec![0.0; nodes * d];
    for t in 0..nodes {
        let hv = pes.product(&x[t * d..(t + 1) * d], &dx[t * d..(t + 1) * d])?;
        if hv.len() != d {
            return Err(SiError::value("directional product length"));
        }
        y[t * d..(t + 1) * d].copy_from_slice(&hv);
    }
    counter.add(nodes, 2);
    let mut out = vec![0.0; k_count * d];
    for t in 0..nodes {
        for k in 0..k_count {
            let w = weights[t] * cos[t * k_count + k];
            for a in 0..d {
                out[k * d + a] += w * y[t * d + a];
            }
        }
    }
    for k in 1..k_count {
        let fac = (omega * k as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            out[k * d + a] += masses[a] * fac * v[k * d + a];
        }
    }
    Ok(out)
}

/// Certify the inertia of the complete retained cosine-Galerkin Hessian.
///
/// Nodes, cosine values, direct coefficient synthesis, quadrature weights,
/// kinetic terms, and every canonical surface product are evaluated with
/// outward interval arithmetic. The certificate does not reuse the nominal
/// FFT synthesis. The returned count covers this finite Galerkin space, not
/// omitted cosine modes. A surface without [`Pes::enclosed_product`] returns a
/// typed refusal.
pub fn certify_cosine_galerkin_index_whole_space<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<crate::inertia::InertiaCertificate, SiError> {
    let d = masses.len();
    let dimension = k_count.checked_mul(d).ok_or_else(|| {
        SiError::morse_index(crate::error::MorseIndexRefusal::BasisDimension {
            vector: 0,
            expected: usize::MAX,
            actual: coeff.len(),
        })
    })?;
    if k_count == 0 || d == 0 || coeff.len() != dimension {
        return Err(SiError::morse_index(
            crate::error::MorseIndexRefusal::BasisDimension {
                vector: 0,
                expected: dimension,
                actual: coeff.len(),
            },
        ));
    }
    for (index, value) in coeff.iter().enumerate() {
        if !value.is_finite() {
            return Err(SiError::morse_index(
                crate::error::MorseIndexRefusal::NonFiniteCoefficient { index },
            ));
        }
    }
    for (index, value) in masses.iter().enumerate() {
        if !value.is_finite() || *value <= 0.0 {
            return Err(SiError::morse_index(
                crate::error::MorseIndexRefusal::InvalidMass {
                    index,
                    value: *value,
                },
            ));
        }
    }
    if !beta.is_finite() || beta <= 0.0 {
        return Err(SiError::morse_index(
            crate::error::MorseIndexRefusal::NonFiniteArithmetic {
                stage: crate::error::InertiaStage::RayleighAssembly,
            },
        ));
    }
    let m = k_count.checked_mul(2).ok_or_else(|| {
        SiError::morse_index(crate::error::MorseIndexRefusal::NonFiniteArithmetic {
            stage: crate::error::InertiaStage::RayleighAssembly,
        })
    })?;
    let nodes = m.checked_add(1).ok_or_else(|| {
        SiError::morse_index(crate::error::MorseIndexRefusal::NonFiniteArithmetic {
            stage: crate::error::InertiaStage::RayleighAssembly,
        })
    })?;
    let exact_integer = |value: usize| -> Result<Interval, SiError> {
        if (value as u128) > (1_u128 << 53) {
            return Err(SiError::morse_index(
                crate::error::MorseIndexRefusal::NonFiniteArithmetic {
                    stage: crate::error::InertiaStage::RayleighAssembly,
                },
            ));
        }
        Ok(Interval::new(value as f64, value as f64))
    };
    let point = |value: f64| Interval::new(value, value);
    let pi = Interval::new(PI.next_down(), PI.next_up());
    let panels = exact_integer(m)?;
    let beta_interval = point(beta);
    let base_weight = beta_interval / panels;
    let mut weights = Vec::with_capacity(nodes);
    let mut cosines = Vec::with_capacity(nodes * k_count);
    for node in 0..nodes {
        let theta = pi * exact_integer(node)? / panels;
        let weight = if node == 0 || node == m {
            base_weight / point(2.0)
        } else {
            base_weight
        };
        weights.push(weight);
        for mode in 0..k_count {
            cosines.push((theta * exact_integer(mode)?).cos());
        }
    }
    let mut x = vec![Interval::ZERO; nodes * d];
    for node in 0..nodes {
        for mode in 0..k_count {
            let basis = cosines[node * k_count + mode];
            for axis in 0..d {
                x[node * d + axis] += point(coeff[mode * d + axis]) * basis;
            }
        }
    }
    let omega = point(2.0) * pi / beta_interval;
    let mut node_products = Vec::with_capacity(nodes * d);
    for node in 0..nodes {
        for direction_axis in 0..d {
            let product = node * d + direction_axis;
            let mut direction = vec![Interval::ZERO; d];
            direction[direction_axis] = Interval::ONE;
            let image = pes.enclosed_product(&x[node * d..(node + 1) * d], &direction)?;
            counter.add(1, 2);
            if image.value.len() != d || image.enclosure.len() != d {
                let actual = if image.value.len() != d {
                    image.value.len()
                } else {
                    image.enclosure.len()
                };
                return Err(SiError::morse_index(
                    crate::error::MorseIndexRefusal::ProductDimension {
                        product,
                        expected: d,
                        actual,
                    },
                ));
            }
            for (component, value) in image.value.iter().enumerate() {
                if !value.is_finite() {
                    return Err(SiError::morse_index(
                        crate::error::MorseIndexRefusal::NonFiniteProduct { product, component },
                    ));
                }
            }
            node_products.push(image);
        }
    }
    let mut columns = Vec::with_capacity(dimension);
    for column in 0..dimension {
        let direction_mode = column / d;
        let direction_axis = column % d;
        let mut projected = vec![Interval::ZERO; dimension];
        for node in 0..nodes {
            let image = &node_products[node * d + direction_axis];
            let direction = cosines[node * k_count + direction_mode];
            let weight = weights[node];
            for mode in 0..k_count {
                let projection = weight * cosines[node * k_count + mode];
                for axis in 0..d {
                    projected[mode * d + axis] += projection * direction * image.enclosure[axis];
                }
            }
        }
        if direction_mode != 0 {
            let mode = exact_integer(direction_mode)?;
            let kinetic = point(masses[direction_axis])
                * (omega * mode)
                * (omega * mode)
                * (beta_interval / point(2.0));
            projected[column] += kinetic;
        }
        let mut value = Vec::with_capacity(dimension);
        for entry in &projected {
            value.push(entry.mid());
        }
        columns.push(crate::pes::EnclosedProduct {
            value,
            enclosure: projected,
        });
    }
    let mut basis = Vec::with_capacity(dimension);
    for column in 0..dimension {
        let mut vector = vec![0.0; dimension];
        vector[column] = 1.0;
        basis.push(vector);
    }
    crate::inertia::rayleigh_jacobi_weyl_inertia(dimension, &basis, |column, _| {
        Ok(columns[column].clone())
    })
}

fn product_bordered<P: Pes>(
    coeff: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    q: &[f64],
    rank: usize,
    v: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<Vec<f64>, SiError> {
    let n = k_count * d;
    if v.len() != n + rank {
        return Err(SiError::value("bordered product length"));
    }
    let jv = product_jacobian_matvec(coeff, m, k_count, d, beta, masses, &v[..n], pes, counter)?;
    let mut out = vec![0.0; n + rank];
    for i in 0..n {
        out[i] = jv[i];
        for j in 0..rank {
            out[i] += q[i * rank + j] * v[n + j];
        }
    }
    for j in 0..rank {
        let mut s = 0.0;
        for i in 0..n {
            s += q[i * rank + j] * v[i];
        }
        out[n + j] = s;
    }
    Ok(out)
}

/// Soft-block factor shared by every linear solve of one Newton.
///
/// The cartesian products are taken once, on the orbit that opened the
/// Newton. Later iterations reuse the factor; the kinetic diagonal is part
/// of that factor and does not ask the surface again.
struct SoftScale {
    stiff: Vec<f64>,
    vectors: Vec<f64>,
    inv_sqrt: Vec<f64>,
    n_c: usize,
}

impl SoftScale {
    fn apply(&self, z: &[f64]) -> Vec<f64> {
        let n = z.len();
        let mut out = vec![0.0; n];
        let mut coeff = vec![0.0; self.n_c];
        for j in 0..self.n_c {
            let mut sum = 0.0;
            for i in 0..self.n_c {
                sum += self.vectors[i * self.n_c + j] * z[i];
            }
            coeff[j] = sum * self.inv_sqrt[j];
        }
        for i in 0..self.n_c {
            let mut sum = 0.0;
            for j in 0..self.n_c {
                sum += self.vectors[i * self.n_c + j] * coeff[j];
            }
            out[i] = sum;
        }
        for i in self.n_c..n {
            out[i] = z[i] / self.stiff[i].sqrt();
        }
        out
    }

    /// Physical block scaled, border left as it is. The border is the
    /// constraint, which has no curvature of its own.
    fn apply_bordered(&self, z: &[f64]) -> Vec<f64> {
        let n = self.stiff.len();
        let mut out = self.apply(&z[..n]);
        out.extend_from_slice(&z[n..]);
        out
    }
}

fn soft_cosine_count(
    k_count: usize,
    omega: f64,
    beta: f64,
    masses: &[f64],
    reactant: f64,
) -> Result<usize, SiError> {
    if k_count == 0 {
        return Err(SiError::value("the orbit has no cosines"));
    }
    // The constant mode is always in the block. Higher cosines join while
    // their kinetic diagonal does not exceed the reactant curvature. The
    // loop index stays below k_count, so the count cannot pass it.
    let mut count = 1usize;
    for k in 1..k_count {
        let kinetic = (omega * k as f64).powi(2) * (beta / 2.0);
        let mut softer = false;
        for &mass in masses {
            if mass * kinetic <= reactant * (beta / 2.0) {
                softer = true;
            }
        }
        if !softer {
            break;
        }
        count = k + 1;
    }
    if count == 0 {
        return Err(SiError::runtime("the soft cosine count is zero"));
    }
    if count > k_count {
        return Err(SiError::runtime("the soft cosine count exceeds the orbit"));
    }
    Ok(count)
}

/// One cartesian sweep of the orbit, factored on the soft cosine block.
fn build_soft_scale<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
    m: usize,
) -> Result<SoftScale, SiError> {
    let d = masses.len();
    let (theta, _, weights) = cc_grid(m, beta)?;
    let nodes = theta.len();
    let x = crate::dct::cc_synthesize(coeff, k_count, d, m)?;
    let mut columns = vec![0.0; nodes * d * d];
    for b in 0..d {
        for t in 0..nodes {
            let mut direction = vec![0.0; d];
            direction[b] = 1.0;
            let hv = pes.product(&x[t * d..(t + 1) * d], &direction)?;
            if hv.len() != d {
                return Err(SiError::value("soft-block product length"));
            }
            counter.add(1, 2);
            for a in 0..d {
                columns[(t * d + a) * d + b] = hv[a];
            }
        }
    }
    let mut constant = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            let mut sum = 0.0;
            for t in 0..nodes {
                sum += weights[t] * columns[(t * d + a) * d + b];
            }
            constant[a * d + b] = sum;
        }
    }
    if d == 0 {
        return Err(SiError::value("the constant-mode block is empty"));
    }
    // Stiffest cartesian curvature on the constant mode. A non-positive
    // maximum means the block has no reactant scale to compare with.
    let mut weighted = constant[0];
    for a in 1..d {
        let diag = constant[a * d + a];
        if diag > weighted {
            weighted = diag;
        }
    }
    let weight = weights.iter().sum::<f64>();
    if !(weight > 0.0) || !(weighted > 0.0) {
        return Err(SiError::runtime(
            "the orbit has no positive curvature for the soft-block scale",
        ));
    }
    // The constant-mode diagonal already carries the quadrature weight.
    // The curvature that the kinetic term is compared with does not.
    let reactant = weighted / weight;
    let omega = 2.0 * PI / beta;
    let k_coarse = soft_cosine_count(k_count, omega, beta, masses, reactant)?;
    let n_c = k_coarse * d;
    let mut block = cosine_pair_block(&theta, &weights, &columns, d, k_coarse);
    for k in 1..k_coarse {
        let fac = (omega * k as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            let i = k * d + a;
            block[i * n_c + i] += masses[a] * fac;
        }
    }
    for i in 0..n_c {
        for j in (i + 1)..n_c {
            let mean = 0.5 * (block[i * n_c + j] + block[j * n_c + i]);
            block[i * n_c + j] = mean;
            block[j * n_c + i] = mean;
        }
    }
    let (values, vectors) = crate::linalg::eigh(&block, n_c)?;
    let scale = values
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let rounding = (n_c as f64) * f64::EPSILON * scale;
    let mut inv_sqrt = vec![1.0; n_c];
    for (slot, value) in inv_sqrt.iter_mut().zip(&values) {
        if value.abs() > rounding {
            *slot = value.abs().sqrt().recip();
        }
    }
    let mut stiff = vec![0.0; k_count * d];
    for mode in 0..k_count {
        let harmonic = if mode == 0 { 1.0 } else { mode as f64 };
        let kinetic = (omega * harmonic).powi(2) * (beta / 2.0);
        let potential = if mode == 0 { beta } else { beta / 2.0 };
        for a in 0..d {
            stiff[mode * d + a] = masses[a] * kinetic + potential * reactant;
        }
    }
    for pivot in &stiff {
        if !(*pivot > 0.0) {
            return Err(SiError::runtime("the free-ring scale is not positive"));
        }
    }
    Ok(SoftScale {
        stiff,
        vectors,
        inv_sqrt,
        n_c,
    })
}

/// Inertia of a symmetric matrix whose sign is trusted only outside the
/// backward error of the factorization.
pub(crate) struct BorderedInertia {
    pub factor: linalg::SymFactor,
    /// Negative eigenvalues when [`Self::resolved`], otherwise a lower bound.
    pub negative: usize,
    /// True when every eigenvalue lies outside the backward-error radius.
    pub resolved: bool,
    /// Radius that contains every eigenvalue whose sign was not certified.
    pub backward: f64,
    /// Absolute value of the eigenvalue of least magnitude.
    pub smallest_abs: f64,
    /// True when `smallest_abs` is an eigenvalue of the solved matrix.
    pub converged: bool,
    pub unresolved: usize,
    pub certified_negative: usize,
    /// Infinity norm of the matrix.
    pub norm_inf: f64,
}

/// Factor of the bordered orbit Jacobian at `coeff`. The `rank` columns of
/// `q` are the constraints. The inertia comes from the symmetric eigensolver.
/// A sign is counted only when the eigenvalue lies outside
/// [`rgsaddle::eigensolve::relative_zero_tolerance`] of the largest entry,
/// the same radius the dense determinant uses. A sign inside that radius is
/// reported with `resolved` false rather than counted. The factor is the one
/// later solves use.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_bordered<P: Pes>(
    coeff: &[f64],
    m: usize,
    k_count: usize,
    beta: f64,
    masses: &[f64],
    q: &[f64],
    rank: usize,
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<(BorderedInertia, MeasuredHessians), SiError> {
    let d = masses.len();
    let width = k_count * d + rank;
    let (matrix, measured) =
        bordered_matrix(coeff, m, k_count, d, beta, masses, q, rank, pes, counter)?;
    Ok((symmetric_inertia(&matrix, width)?, measured))
}

/// Certify the inertia of a symmetric matrix stored row-major.
pub(crate) fn symmetric_inertia(matrix: &[f64], width: usize) -> Result<BorderedInertia, SiError> {
    let factor = linalg::factor_symmetric(matrix, width)?;
    let mut norm_inf = 0.0_f64;
    if width > 0 {
        for row in matrix.chunks(width) {
            let sum: f64 = row.iter().map(|value| value.abs()).sum();
            norm_inf = norm_inf.max(sum);
        }
    }
    // The same backward error the dense determinant uses: `scale * n * eps`,
    // the first-order bound on an inner product of length `n`. An eigenvalue
    // inside it has no sign.
    let mut scale = 0.0_f64;
    for value in matrix {
        scale = scale.max(value.abs());
    }
    let backward = rgsaddle::eigensolve::relative_zero_tolerance(scale, width);
    let evals = linalg::eigvalsh(matrix, width)?;
    let mut negative = 0usize;
    let mut unresolved = 0usize;
    let mut smallest = f64::INFINITY;
    for value in evals {
        let magnitude = value.abs();
        if magnitude < smallest {
            smallest = magnitude;
        }
        if magnitude <= backward {
            unresolved += 1;
        } else if value < 0.0 {
            negative += 1;
        }
    }
    if !smallest.is_finite() {
        smallest = 0.0;
    }
    Ok(BorderedInertia {
        factor,
        negative,
        resolved: unresolved == 0,
        backward,
        smallest_abs: smallest,
        converged: true,
        unresolved,
        certified_negative: negative,
        norm_inf,
    })
}

/// `Σ_t w_t cos(kθ_t) cos(lθ_t) C_t[a, b]` for every `k, l < k_count`, as a
/// row-major matrix of side `k_count * d`.
///
/// `cos kθ cos lθ = ½[cos(k−l)θ + cos(k+l)θ]` holds at each node, so one
/// cosine transform of the weighted samples at orders `0..2 k_count − 1`
/// gives every entry. The work is `O(k_count · nodes · d²)` where the double
/// loop over `k` and `l` is `O(k_count² · nodes · d²)`.
fn cosine_pair_block(
    theta: &[f64],
    weights: &[f64],
    columns: &[f64],
    d: usize,
    k_count: usize,
) -> Vec<f64> {
    let n = k_count * d;
    let mut block = vec![0.0; n * n];
    if k_count == 0 || d == 0 {
        return block;
    }
    let cell = d * d;
    let orders = 2 * k_count - 1;
    let mut transform = vec![0.0; orders * cell];
    for (order, out) in transform.chunks_exact_mut(cell).enumerate() {
        for (t, samples) in columns.chunks_exact(cell).enumerate() {
            let factor = weights[t] * (theta[t] * order as f64).cos();
            for (acc, value) in out.iter_mut().zip(samples) {
                *acc += factor * value;
            }
        }
    }
    for k in 0..k_count {
        for l in 0..k_count {
            let difference = &transform[k.abs_diff(l) * cell..][..cell];
            let sum = &transform[(k + l) * cell..][..cell];
            for a in 0..d {
                let row = &mut block[(k * d + a) * n + l * d..][..d];
                for b in 0..d {
                    row[b] = 0.5 * (difference[a * d + b] + sum[a * d + b]);
                }
            }
        }
    }
    block
}

/// Galerkin Jacobian from one directional product per cartesian direction,
/// bordered with the rigid generators and factored once.
fn bordered_matrix<P: Pes>(
    coeff: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    q: &[f64],
    rank: usize,
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<(Vec<f64>, MeasuredHessians), SiError> {
    let (theta, _, _) = cc_grid(m, beta)?;
    let nodes = theta.len();
    let x = crate::dct::cc_synthesize(coeff, k_count, d, m)?;
    let mut columns = vec![0.0; nodes * d * d];
    for b in 0..d {
        for t in 0..nodes {
            let mut direction = vec![0.0; d];
            direction[b] = 1.0;
            let hv = pes.product(&x[t * d..(t + 1) * d], &direction)?;
            if hv.len() != d {
                return Err(SiError::value("orbit Jacobian product length"));
            }
            counter.add(1, 2);
            for a in 0..d {
                columns[(t * d + a) * d + b] = hv[a];
            }
        }
    }
    let measured = MeasuredHessians {
        m,
        beta,
        k_count,
        coeff: coeff.to_vec(),
        columns: columns.clone(),
    };
    Ok((
        bordered_from_columns(&columns, m, k_count, d, beta, masses, q, rank)?,
        measured,
    ))
}

/// Bordered Galerkin Jacobian assembled from Hessians at the phase nodes.
#[allow(clippy::too_many_arguments)]
fn bordered_from_columns(
    columns: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    q: &[f64],
    rank: usize,
) -> Result<Vec<f64>, SiError> {
    let n = k_count * d;
    let (theta, _, weights) = cc_grid(m, beta)?;
    let mut jac = cosine_pair_block(&theta, &weights, columns, d, k_count);
    let omega = 2.0 * PI / beta;
    for k in 1..k_count {
        let fac = (omega * k as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            let i = k * d + a;
            jac[i * n + i] += masses[a] * fac;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (jac[i * n + j] + jac[j * n + i]);
            jac[i * n + j] = mean;
            jac[j * n + i] = mean;
        }
    }
    let dim = n + rank;
    let mut bordered = vec![0.0; dim * dim];
    for i in 0..n {
        for j in 0..n {
            bordered[i * dim + j] = jac[i * n + j];
        }
        for j in 0..rank {
            let coupling = q[i * rank + j];
            bordered[i * dim + n + j] = coupling;
            bordered[(n + j) * dim + i] = coupling;
        }
    }
    Ok(bordered)
}

/// Project `w` off `basis` and `direction` until the remaining overlap sits
/// inside the rounding bar of the subtractions. A pass that increases the
/// overlap is an error: the basis is not a stable projection.
pub fn reorthogonalize(
    w: &mut [f64],
    basis: &[Vec<f64>],
    direction: &[f64],
) -> Result<u64, SiError> {
    let mut passes = 0u64;
    let mut previous = f64::MAX;
    loop {
        for column in basis {
            let coeff = dot(column, w);
            for (slot, value) in w.iter_mut().zip(column) {
                *slot -= coeff * value;
            }
        }
        if !direction.is_empty() {
            let coeff = dot(direction, w);
            for (slot, value) in w.iter_mut().zip(direction) {
                *slot -= coeff * value;
            }
        }
        passes += 1;
        let mut loss = 0.0_f64;
        for column in basis {
            loss = loss.max(dot(column, w).abs());
        }
        if !direction.is_empty() {
            loss = loss.max(dot(direction, w).abs());
        }
        let scale = norm2(w) + 1.0;
        let ops = (basis.len() + 1) as f64 * w.len() as f64;
        let bar = ops * f64::EPSILON * scale;
        if loss <= bar {
            return Ok(passes);
        }
        if loss >= previous {
            return Err(SiError::runtime(
                "reorthogonalization increased the overlap",
            ));
        }
        previous = loss;
    }
}

/// Unit cosine-series seed from the Chebyshev derivative `dx / d(cos θ) = -(dx/dθ) / sin θ`.
///
/// A half-period cosine orbit `x_a(θ) = ∑_{l=0}^{K-1} c_{l,a} T_l(cos θ)` has derivative
/// with respect to `u = cos θ` given by the Chebyshev recurrence
/// `d T_l(u) / du = l U_{l-1}(u) = 2 l ∑_{k >= 0, l-1-k >= 0 even} T_k(u)` (with the `k = 0`
/// term halved). Thus its cosine coefficients are
/// `v_{k,a} = ε_k ∑_{l = k+1, l-k odd}^{K-1} l c_{l,a}` with `ε_0 = 1` and `ε_k = 2` for `k >= 1`.
///
/// Dividing `dx/dθ = -sin θ (dx/du)` by `-sin θ` converts the antisymmetric goldstone profile
/// (`sin lθ`, odd under `θ -> π - θ`) into the symmetric breathing profile (`cos kθ`, even under
/// `θ -> π - θ`). Odd longitudinal bounce harmonics `l` map exclusively to even cosine modes `k`
/// (`k = 0, 2, 4, ...`), and even transverse harmonics map to odd `k`, placing the seed directly in
/// the midpoint-reflection-even sector `H_+` where the unique negative breathing mode resides while
/// matching the sech^2 localization width of a cold separated kink.
///
/// Falls back to the lowest non-constant harmonic `k = 1` in coordinate `0` (or `k = 0` when
/// `k_count == 1`) if all `l >= 1` orbit harmonics vanish.
pub fn cosine_index_seed(coeff: &[f64], k_count: usize, d: usize) -> Result<Vec<f64>, SiError> {
    let n = k_count
        .checked_mul(d)
        .ok_or_else(|| SiError::value("cosine seed dimension overflowed"))?;
    if k_count == 0 || d == 0 || coeff.len() != n {
        return Err(SiError::value("cosine seed shape"));
    }
    if coeff.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value("cosine seed coefficient is not finite"));
    }
    let mut seed = vec![0.0; n];
    for k in 0..k_count.saturating_sub(1) {
        let factor = if k == 0 { 1.0 } else { 2.0 };
        let mut l = k + 1;
        while l < k_count {
            let weight = factor * (l as f64);
            for a in 0..d {
                seed[k * d + a] += weight * coeff[l * d + a];
            }
            l += 2;
        }
    }
    let norm = norm2(&seed);
    if seed.iter().any(|value| !value.is_finite()) || !norm.is_finite() {
        return Err(SiError::value("cosine seed norm overflowed"));
    }
    let scale = coeff
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if norm > (n as f64) * f64::EPSILON * scale && norm > 0.0 {
        for component in &mut seed {
            *component /= norm;
        }
        return Ok(seed);
    }
    seed.fill(0.0);
    let fallback = if k_count > 1 { d } else { 0 };
    seed[fallback] = 1.0;
    Ok(seed)
}

pub fn bordered_negatives<P: Pes>(
    coeff: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    q: &[f64],
    rank: usize,
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<usize, SiError> {
    let physical = k_count * d;
    if physical == 0 {
        return Err(SiError::value("the action Jacobian has no dimension"));
    }
    let apply =
        |vector: &[f64], pes: &mut P, counter: &mut CallCounter| -> Result<Vec<f64>, SiError> {
            let mut direction = vector.to_vec();
            crate::linalg::project_out(q, physical, rank, &mut direction);
            let mut image = product_jacobian_matvec(
                coeff, m, k_count, d, beta, masses, &direction, pes, counter,
            )?;
            crate::linalg::project_out(q, physical, rank, &mut image);
            Ok(image)
        };
    let chebyshev_seed = cosine_index_seed(coeff, k_count, d)?;
    let mut basis_v: Vec<Vec<f64>> = Vec::new();
    let mut alpha = Vec::new();
    let mut beta_off = Vec::new();
    let mut chain_last = Vec::new();
    let mut chain_exit = Vec::new();
    let mut ops = 0u64;
    let mut seed = 0usize;
    while seed <= physical && basis_v.len() < physical {
        let mut v = if seed == 0 {
            chebyshev_seed.clone()
        } else {
            let mut unit = vec![0.0; physical];
            unit[seed - 1] = 1.0;
            unit
        };
        seed += 1;
        crate::linalg::project_out(q, physical, rank, &mut v);
        ops += reorthogonalize(&mut v, &basis_v, &[])?;
        let vn = norm2(&v);
        let scale_v = 1.0;
        if !(vn > (physical as f64) * f64::EPSILON * scale_v) {
            continue;
        }
        for component in &mut v {
            *component /= vn;
        }
        if !basis_v.is_empty() {
            beta_off.push(0.0);
        }
        let mut v_prev = vec![0.0; physical];
        let mut beta_prev = 0.0;
        let mut exit_beta;
        loop {
            let mut w = apply(&v, pes, counter)?;
            let a = dot(&v, &w);
            for i in 0..physical {
                w[i] -= a * v[i] + beta_prev * v_prev[i];
            }
            ops += reorthogonalize(&mut w, &basis_v, &v)?;
            alpha.push(a);
            basis_v.push(v.clone());
            let bn = norm2(&w);
            let roundoff = (physical as f64) * f64::EPSILON * (1.0 + a.abs());
            exit_beta = bn;
            if !(bn > roundoff) || basis_v.len() == physical {
                break;
            }
            beta_off.push(bn);
            v_prev = v;
            v = w.iter().map(|component| component / bn).collect();
            beta_prev = bn;
        }
        chain_last.push(basis_v.len() - 1);
        chain_exit.push(exit_beta);
    }
    let built = alpha.len();
    if built == 0 || beta_off.len() + 1 != built {
        return Err(SiError::runtime(
            "Lanczos did not span the projected Jacobian",
        ));
    }
    let mut tri = vec![0.0; built * built];
    for j in 0..built {
        tri[j * built + j] = alpha[j];
        if j + 1 < built {
            tri[j * built + j + 1] = beta_off[j];
            tri[(j + 1) * built + j] = beta_off[j];
        }
    }
    let (evals, vecs) = crate::linalg::eigh(&tri, built)?;
    let scale = evals
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let bar = (ops as f64) * f64::EPSILON * scale;
    let mut negative = 0usize;
    for (column, theta) in evals.iter().enumerate() {
        let mut best = 0usize;
        let mut best_mass = 0.0_f64;
        let mut start = 0usize;
        for (index, end) in chain_last.iter().enumerate() {
            let mut mass = 0.0;
            for row in start..=*end {
                let component = vecs[row * built + column];
                mass += component * component;
            }
            if mass > best_mass {
                best_mass = mass;
                best = index;
            }
            start = end + 1;
        }
        let last = chain_last[best];
        let leading = vecs[last * built + column].abs();
        let residual = chain_exit[best] * leading;
        let radius = residual + bar;
        if *theta + radius < 0.0 {
            negative += 1;
        }
    }
    Ok(negative)
}

/// Controls of [`newton_cc`] beside its tolerance and its quadrature.
#[derive(Clone, Debug)]
pub struct ChordControls {
    /// Residual below which a step that does not lower it, or the step limit,
    /// ends the iteration at the current orbit: the residual has reached the
    /// floor that the gradient and the Hessians allow. `None` makes both an
    /// error.
    pub floor: Option<f64>,
    /// Half-period intervals of a cheaper curvature grid for the first factor.
    /// A singular factor, a rejected step or a slow contraction restores the
    /// full grid. Residuals, rigid generators and acceptance decisions always
    /// use the full quadrature.
    pub chord_m: Option<usize>,
    /// Galerkin residual already measured at the start on the full quadrature.
    pub residual: Option<Vec<f64>>,
    /// Correct the factor by a secant update after every accepted step. See
    /// [`crate::OrbitOptions::secant_jacobian`].
    pub secant: bool,
    /// Assemble the first factor from the Hessians of the previous solve. See
    /// [`crate::OrbitOptions::carry_hessians`].
    pub carry: bool,
    /// Border translations and rotations out of the residual and the index.
    /// The default is on. See [`crate::OrbitOptions::rigid_generators`].
    pub rigid: bool,
    /// Hessians a previous measurement left for [`Self::carry`].
    pub carried: Option<MeasuredHessians>,
}

impl Default for ChordControls {
    fn default() -> Self {
        Self {
            floor: None,
            chord_m: None,
            residual: None,
            secant: false,
            carry: false,
            rigid: true,
            carried: None,
        }
    }
}

/// Where the Hessians of one Jacobian level come from. The number is the
/// count of half-period intervals between their nodes.
#[derive(Clone, Copy)]
enum Curvature {
    /// The previous solve, on the same nodes at the same period.
    Carried(usize),
    /// One directional product per node and cartesian direction.
    Measured(usize),
}

/// Residual of a cosine orbit without its rigid part, and the generators that
/// were projected out.
struct ProjectedResidual {
    r: Vec<f64>,
    norm: f64,
    q: Vec<f64>,
    rank: usize,
}

struct BorderedFactor {
    factor: linalg::SymFactor,
    rank: usize,
    /// The factored matrix, kept for secant updates.
    matrix: Option<Vec<f64>>,
}

/// The bordered cosine equations as [`chord_newton`] sees them.
struct CosineNewton<'a, P> {
    k_count: usize,
    beta: f64,
    masses: &'a [f64],
    motion: crate::spectral::ExternalMotion,
    m: usize,
    tol: f64,
    levels: Vec<Curvature>,
    secant: bool,
    rigid: bool,
    carried: Option<MeasuredHessians>,
    measured: Option<MeasuredHessians>,
    pes: &'a mut P,
    counter: &'a mut CallCounter,
    iterates: Vec<NewtonIterate>,
}

impl<P: Pes> CosineNewton<'_, P> {
    fn project(&self, coeff: &[f64], residual: &[f64]) -> Result<ProjectedResidual, SiError> {
        let (q, rank) = rigid_generators(
            coeff,
            self.k_count,
            self.beta,
            self.masses,
            self.m,
            self.motion,
            self.rigid,
        )?;
        let (r, norm) = projected_residual(
            residual,
            self.k_count,
            self.masses.len(),
            &q,
            rank,
            self.masses,
        )?;
        Ok(ProjectedResidual { r, norm, q, rank })
    }
}

impl<P: Pes> ChordProblem for CosineNewton<'_, P> {
    type Evaluation = ProjectedResidual;
    type Factor = BorderedFactor;
    type Error = SiError;

    fn evaluate(&mut self, x: &[f64]) -> Result<ProjectedResidual, SiError> {
        let g = galerkin_cc(
            x,
            self.k_count,
            self.beta,
            self.masses,
            self.pes,
            self.counter,
            false,
            self.m,
        )?;
        self.project(x, &g.residual)
    }

    fn residual_norm(&self, at: &ProjectedResidual) -> f64 {
        at.norm
    }

    fn levels(&self) -> usize {
        self.levels.len()
    }

    fn factor(
        &mut self,
        x: &[f64],
        at: &ProjectedResidual,
        level: usize,
    ) -> Result<Option<(BorderedFactor, JacobianSource)>, SiError> {
        let d = self.masses.len();
        let (k_count, beta, masses) = (self.k_count, self.beta, self.masses);
        let (matrix, source) = match self.levels[level] {
            Curvature::Carried(m) => {
                let Some(kept) = self
                    .carried
                    .as_ref()
                    .filter(|kept| kept.fits_grid(m, d, beta))
                else {
                    return Ok(None);
                };
                let matrix = bordered_from_columns(
                    &kept.columns,
                    m,
                    k_count,
                    d,
                    beta,
                    masses,
                    &at.q,
                    at.rank,
                )?;
                (matrix, JacobianSource::Carried)
            }
            Curvature::Measured(m) => {
                let (matrix, measured) = bordered_matrix(
                    x,
                    m,
                    k_count,
                    d,
                    beta,
                    masses,
                    &at.q,
                    at.rank,
                    self.pes,
                    self.counter,
                )?;
                self.measured = Some(measured);
                (matrix, JacobianSource::Measured)
            }
        };
        match linalg::factor_symmetric(&matrix, at.r.len() + at.rank) {
            Ok(factor) => {
                let factor = BorderedFactor {
                    factor,
                    rank: at.rank,
                    matrix: self.secant.then_some(matrix),
                };
                Ok(Some((factor, source)))
            }
            Err(_) if level + 1 < self.levels.len() => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn correction(
        &mut self,
        factor: &BorderedFactor,
        _: &[f64],
        at: &ProjectedResidual,
    ) -> Result<Vec<f64>, SiError> {
        let n = at.r.len();
        let mut rhs: Vec<f64> = at.r.iter().map(|value| -value).collect();
        rhs.resize(n + at.rank, 0.0);
        let mut step = linalg::solve_symmetric(&factor.factor, &rhs)?;
        step.truncate(n);
        linalg::project_out(&at.q, n, at.rank, &mut step);
        // A step that is not a number is refused before the surface sees it.
        coefficient_step_norms(&step, self.masses, 1.0)?;
        Ok(step)
    }

    /// The constant path at a stationary point solves the same equations. A
    /// curvature Jacobian learnt from few points far from the saddle can
    /// overshoot by a large factor and land there, so a trial has to keep a
    /// quarter of the kinetic integral.
    fn admissible(&mut self, x: &[f64], trial: &[f64]) -> bool {
        let d = self.masses.len();
        let kinetic = |coeff: &[f64]| {
            spectral::kinetic_integrals(coeff, self.k_count, d, self.beta, self.masses).1
        };
        kinetic(trial) >= HALVING * HALVING * kinetic(x)
    }

    fn fits(&self, factor: &BorderedFactor, at: &ProjectedResidual) -> bool {
        factor.rank == at.rank
    }

    /// The accepted pair updates the coefficient block of the bordered matrix.
    /// The rigid border stays as built.
    ///
    /// On a learning surrogate the update keeps the surrogate's Jacobian and
    /// corrects it with true pairs. Rebuilding it from the posterior every
    /// step leaves Newton linear, at the posterior's curvature error. A pair
    /// that the formula skips therefore keeps the factor too.
    fn secant(
        &mut self,
        kind: SecantKind,
        factor: &mut BorderedFactor,
        step: &[f64],
        before: &ProjectedResidual,
        after: &ProjectedResidual,
    ) -> Result<bool, SiError> {
        let Some(matrix) = factor.matrix.as_mut() else {
            return Ok(false);
        };
        let n = step.len();
        let width = n + factor.rank;
        let change: Vec<f64> = after.r.iter().zip(&before.r).map(|(a, b)| a - b).collect();
        let mut block = Vec::with_capacity(n * n);
        for row in matrix.chunks_exact(width).take(n) {
            block.extend_from_slice(&row[..n]);
        }
        let outcome = update_symmetric(kind, &mut block, n, step, &change)
            .map_err(|error| SiError::runtime(format!("orbit secant update: {error}")))?;
        if outcome == SecantOutcome::Applied {
            for (row, updated) in matrix.chunks_exact_mut(width).zip(block.chunks_exact(n)) {
                row[..n].copy_from_slice(updated);
            }
            factor.factor = linalg::factor_symmetric(matrix, width)?;
        }
        Ok(true)
    }

    fn learns(&self) -> bool {
        self.pes.curvature_without_surface_calls()
    }

    fn observe(&mut self, step: &ChordStep, correction: &[f64]) -> Result<(), SiError> {
        let (step_norm, state_step_norm, weighted_step_norm) =
            coefficient_step_norms(correction, self.masses, step.damping)?;
        self.iterates.push(NewtonIterate {
            iteration: step.iteration,
            residual_norm: step.after,
            step_norm,
            step_metric: StepMetric::CoefficientInfinity,
            krylov_iterations: 0,
            relative_residual: 0.0,
            linear_residual: LinearResidual::Factored,
            line_search: Some(step.damping),
            trust_radius: None,
            accepted: step.accepted,
            tolerance: self.tol,
            state_step_norm,
            weighted_step_norm,
            krylov_solver: None,
            krylov_final_relative_residual: None,
        });
        Ok(())
    }
}

/// Bordered chord Newton on the cosine coefficients.
///
/// This is the host orbit step. [`rgmin::chord`] owns the damping, the reuse
/// of one cartesian sweep per cosine count and the stop. This function
/// supplies the residual without its rigid part, the bordered Jacobian and
/// its factor, and refuses a step whose kinetic integral falls below one
/// quarter of the current value. The projected Jacobian has index one, so the
/// drivers of `rgmin` that lower a scalar (`Solver::step_hess`, `step_hvp`,
/// `minimize_newton`) do not apply. `krylov_bordered_solve` is a separate
/// optional product.
#[allow(clippy::too_many_arguments)]
pub fn newton_cc<P: Pes>(
    coeff_in: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    m: usize,
    controls: ChordControls,
) -> Result<NewtonOut, SiError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SiError::value(
            "the cosine Newton tolerance must be positive and finite",
        ));
    }
    let ChordControls {
        floor,
        chord_m,
        residual,
        secant,
        carry,
        rigid,
        carried,
    } = controls;
    let chord_m = chord_m.unwrap_or(m);
    let mut levels = Vec::new();
    if carry {
        levels.push(Curvature::Carried(chord_m));
    }
    if chord_m != m {
        levels.push(Curvature::Measured(chord_m));
    }
    levels.push(Curvature::Measured(m));
    let mut problem = CosineNewton {
        k_count,
        beta,
        masses,
        motion,
        m,
        tol,
        levels,
        secant,
        rigid,
        carried,
        measured: None,
        pes,
        counter,
        iterates: Vec::new(),
    };
    // A two-grid estimate samples the uncorrected lift on this very grid.
    // Reuse that residual only with the same coefficients and quadrature.
    let initial = match residual {
        Some(residual) if residual.len() == k_count * masses.len() => {
            Some(problem.project(coeff_in, &residual)?)
        }
        Some(_) => return Err(SiError::value("initial Galerkin residual length")),
        None => None,
    };
    let mut options = ChordOptions::default()
        .with_tolerance(tol)
        .with_max_steps(ORBIT_STEPS)
        .with_slow_contraction(HALVING);
    options.floor = floor;
    options.secant = secant.then_some(SecantKind::Bofill);
    let solved = chord_newton(&mut problem, coeff_in.to_vec(), initial, &options).map_err(
        |error| match error {
            ChordError::Problem(error) => error,
            ChordError::Rejected { measure, .. } => SiError::runtime(format!(
                "Newton step rejected down to one eighth at residual {measure:.3e} with {k_count} cosines"
            )),
            ChordError::StepLimit { attempts, measure } => {
                SiError::orbit_search(measure, attempts)
            }
            other => SiError::runtime(other.to_string()),
        },
    )?;
    Ok(NewtonOut {
        coeff: solved.x,
        residual: solved.measure,
        iterates: problem.iterates,
        hessians: problem.measured.or(problem.carried),
    })
}

pub fn quadrature_self_check(beta: f64, m: usize) -> Result<f64, SiError> {
    let (theta, _, weights) = cc_grid(m, beta)?;
    let mut worst = 0.0f64;
    for k in 0..m {
        for l in 0..m {
            if k + l > m - 1 {
                continue;
            }
            let mut got = 0.0;
            for t in 0..theta.len() {
                got += weights[t] * (k as f64 * theta[t]).cos() * (l as f64 * theta[t]).cos();
            }
            let exact = if k != l {
                0.0
            } else if k == 0 {
                beta
            } else {
                beta / 2.0
            };
            worst = worst.max((got - exact).abs());
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod matvec_tests {
    use super::*;
    use crate::counter::CallCounter;
    use crate::newton::NewtonHistory;
    use crate::pes::{Pes, PesDeriv};

    #[test]
    fn the_cosine_pair_block_matches_the_double_sum() {
        let (d, k_count, nodes) = (3usize, 7usize, 15usize);
        let theta: Vec<f64> = (0..nodes)
            .map(|t| std::f64::consts::PI * t as f64 / (nodes - 1) as f64)
            .collect();
        let weights: Vec<f64> = (0..nodes).map(|t| 0.3 + 0.01 * t as f64).collect();
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let columns: Vec<f64> = (0..nodes * d * d)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let block = cosine_pair_block(&theta, &weights, &columns, d, k_count);
        let n = k_count * d;
        let mut worst = 0.0_f64;
        for k in 0..k_count {
            for l in 0..k_count {
                for a in 0..d {
                    for b in 0..d {
                        let mut sum = 0.0;
                        for t in 0..nodes {
                            sum += weights[t]
                                * (theta[t] * k as f64).cos()
                                * (theta[t] * l as f64).cos()
                                * columns[(t * d + a) * d + b];
                        }
                        worst = worst.max((block[(k * d + a) * n + l * d + b] - sum).abs());
                    }
                }
            }
        }
        assert!(worst < 1.0e-13, "largest difference {worst:e}");
    }

    /// A quartic well that can withhold its gradient or its Hessian.
    struct Withholding {
        gradient: bool,
        hessian: bool,
    }

    impl Pes for Withholding {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let energy = xs.iter().map(|x| (x * x - 1.0).powi(2)).collect();
            let gradient = (self.gradient && deriv >= 1)
                .then(|| xs.iter().map(|x| 4.0 * x * (x * x - 1.0)).collect());
            let hessian = (self.hessian && deriv >= 2)
                .then(|| xs.iter().map(|x| 12.0 * x * x - 4.0).collect());
            assert_eq!(xs.len(), n_geom * n_dof);
            PesDeriv {
                energy,
                gradient,
                hessian,
            }
        }
    }

    #[test]
    fn a_missing_gradient_or_hessian_is_refused_not_zeroed() {
        let coeff = [0.0, 0.5, 0.1];
        let m = dealias_m(3);
        let mut counter = CallCounter::default();
        let mut full = Withholding {
            gradient: true,
            hessian: true,
        };
        galerkin_cc(&coeff, 3, 10.0, &[1.0], &mut full, &mut counter, true, m)
            .expect("a surface with both derivatives");
        let mut no_gradient = Withholding {
            gradient: false,
            hessian: true,
        };
        let refusal = galerkin_cc(
            &coeff,
            3,
            10.0,
            &[1.0],
            &mut no_gradient,
            &mut counter,
            false,
            m,
        )
        .err()
        .expect("a missing gradient is refused");
        assert!(refusal.to_string().contains("no gradient"), "{refusal}");
        let mut no_hessian = Withholding {
            gradient: true,
            hessian: false,
        };
        galerkin_cc(
            &coeff,
            3,
            10.0,
            &[1.0],
            &mut no_hessian,
            &mut counter,
            false,
            m,
        )
        .expect("the residual alone needs no Hessian");
        let refusal = galerkin_cc(
            &coeff,
            3,
            10.0,
            &[1.0],
            &mut no_hessian,
            &mut counter,
            true,
            m,
        )
        .err()
        .expect("a missing Hessian is refused");
        assert!(refusal.to_string().contains("no Hessian"), "{refusal}");
    }

    #[test]
    fn projected_residual_refuses_a_non_finite_entry() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = projected_residual(&[1.0, bad], 1, 2, &[], 0, &[1.0, 1.0]);
            assert!(
                matches!(
                    result,
                    Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("a projected residual entry")
                    })
                ),
                "{bad}"
            );
        }
        let (kept, norm) = projected_residual(&[-3.0, 8.0], 1, 2, &[], 0, &[1.0, 4.0])
            .expect("a finite residual has a norm");
        assert_eq!(kept, vec![-3.0, 8.0]);
        assert_eq!(norm, 4.0);
    }

    /// A nonsymmetric bordered matrix `[D, c; rᵀ, 0]` with `D` indefinite,
    /// the shape of the continuation step, against its known solution.
    #[test]
    fn gmres_solves_a_nonsymmetric_bordered_system() {
        let a: [[f64; 4]; 4] = [
            [3.0, 0.0, 0.0, 1.0],
            [0.0, -2.0, 0.0, 2.0],
            [0.0, 0.0, 5.0, -1.0],
            [1.0, 1.0, 1.0, 0.0],
        ];
        let expect = [1.0_f64, -1.0, 2.0, 0.5];
        let rhs: Vec<f64> = a
            .iter()
            .map(|row| row.iter().zip(&expect).map(|(m, x)| m * x).sum())
            .collect();
        let tol = (rhs.len() as f64) * f64::EPSILON;
        let mut products = 0usize;
        let solved = gmres_open(
            |v| {
                products += 1;
                Ok(a.iter()
                    .map(|row| row.iter().zip(v).map(|(m, x)| m * x).sum())
                    .collect())
            },
            &rhs,
            tol,
            |_, _| {},
        )
        .expect("bordered system");
        assert_eq!(solved.trace.iterations, products);
        assert!(solved.trace.estimated);
        assert!(solved.trace.residual <= tol * solved.trace.bnorm);
        assert!(solved.trace.relative().is_finite());
        let solved = solved.outcome;
        let x = match solved {
            MinresOutcome::Converged(x) | MinresOutcome::Exhausted { x, .. } => x,
            other => panic!("unexpected outcome {other:?}"),
        };
        let a_scale = a
            .iter()
            .flatten()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let x_scale = expect
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let bound = (a.len() * a.len()) as f64 * f64::EPSILON * a_scale * x_scale;
        for (got, want) in x.iter().zip(&expect) {
            assert!((got - want).abs() <= bound, "{got} {want} {bound}");
        }
    }

    struct Spring;

    impl Pes for Spring {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for g in 0..n_geom {
                let x = xs[g * n_dof];
                energy[g] = 0.5 * x * x;
                if deriv >= 1 {
                    gradient[g * n_dof] = x;
                }
                if deriv >= 2 {
                    hessian[g * n_dof * n_dof] = 1.0;
                }
            }
            PesDeriv {
                energy,
                gradient: if deriv >= 1 { Some(gradient) } else { None },
                hessian: if deriv >= 2 { Some(hessian) } else { None },
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct::quadratic(
                v.to_vec(),
                v.len() as u64,
                1.0,
            ))
        }
    }

    struct EnclosureProbe {
        saw_wide_position: bool,
    }

    impl Pes for EnclosureProbe {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            Spring.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn enclosed_product(
            &mut self,
            x: &[Interval],
            v: &[Interval],
        ) -> Result<crate::pes::EnclosedProduct, SiError> {
            if x.iter().any(|entry| entry.wid() > 0.0) {
                self.saw_wide_position = true;
            }
            Ok(crate::pes::EnclosedProduct {
                value: v.iter().map(|entry| entry.mid()).collect(),
                enclosure: v.to_vec(),
            })
        }
    }

    struct NonFiniteValueProbe;

    impl Pes for NonFiniteValueProbe {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            Spring.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn enclosed_product(
            &mut self,
            _x: &[Interval],
            v: &[Interval],
        ) -> Result<crate::pes::EnclosedProduct, SiError> {
            Ok(crate::pes::EnclosedProduct {
                value: vec![f64::NAN; v.len()],
                enclosure: v.to_vec(),
            })
        }
    }

    struct NanGradient;

    impl Pes for NanGradient {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: (deriv >= 1).then(|| vec![f64::NAN; n_geom * n_dof]),
                hessian: (deriv >= 2).then(|| vec![1.0; n_geom * n_dof * n_dof]),
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct::quadratic(
                v.to_vec(),
                v.len() as u64,
                1.0,
            ))
        }
    }

    #[test]
    fn whole_space_index_refuses_nonfinite_coefficients() -> Result<(), SiError> {
        for invalid in [f64::NAN, f64::INFINITY] {
            let mut pes = Spring;
            let mut counter = CallCounter::default();
            match certify_cosine_galerkin_index_whole_space(
                &[invalid, 0.25],
                2,
                2.0,
                &[1.0],
                &mut pes,
                &mut counter,
            ) {
                Err(SiError::MorseIndex(
                    crate::error::MorseIndexRefusal::NonFiniteCoefficient { index: 0 },
                )) => {}
                Err(error) => return Err(error),
                Ok(_) => {
                    return Err(SiError::runtime(
                        "non-finite coefficient produced an inertia certificate",
                    ))
                }
            }
        }
        Ok(())
    }

    #[test]
    fn whole_space_index_refuses_nonpositive_and_nonfinite_masses() -> Result<(), SiError> {
        for invalid in [0.0, -1.0, f64::NAN] {
            let mut pes = Spring;
            let mut counter = CallCounter::default();
            match certify_cosine_galerkin_index_whole_space(
                &[0.0, 0.25],
                2,
                2.0,
                &[invalid],
                &mut pes,
                &mut counter,
            ) {
                Err(SiError::MorseIndex(crate::error::MorseIndexRefusal::InvalidMass {
                    index: 0,
                    value,
                })) if (value.is_nan() && invalid.is_nan())
                    || value.to_bits() == invalid.to_bits() => {}
                Err(error) => return Err(error),
                Ok(_) => {
                    return Err(SiError::runtime(
                        "invalid mass produced an inertia certificate",
                    ))
                }
            }
        }
        Ok(())
    }

    #[test]
    fn whole_space_index_refuses_nonfinite_nominal_products() -> Result<(), SiError> {
        let mut pes = NonFiniteValueProbe;
        let mut counter = CallCounter::default();
        match certify_cosine_galerkin_index_whole_space(
            &[0.0, 0.25],
            2,
            2.0,
            &[1.0],
            &mut pes,
            &mut counter,
        ) {
            Err(SiError::MorseIndex(crate::error::MorseIndexRefusal::NonFiniteProduct {
                ..
            })) => Ok(()),
            Err(error) => Err(error),
            Ok(_) => Err(SiError::runtime(
                "non-finite nominal product produced an inertia certificate",
            )),
        }
    }

    #[test]
    fn whole_space_index_refuses_a_surface_without_enclosed_products() -> Result<(), SiError> {
        let mut pes = Spring;
        let mut counter = CallCounter::default();
        let result = certify_cosine_galerkin_index_whole_space(
            &[0.0, 0.25],
            2,
            2.0,
            &[1.0],
            &mut pes,
            &mut counter,
        );
        match result {
            Err(SiError::MorseIndex(crate::error::MorseIndexRefusal::MissingProductEnclosure))
                if counter.hessian == 0 =>
            {
                Ok(())
            }
            Err(error) => Err(error),
            Ok(_) => Err(SiError::runtime(
                "surface without enclosed products returned an inertia",
            )),
        }
    }

    #[test]
    fn whole_space_index_passes_interval_synthesized_positions() -> Result<(), SiError> {
        let mut pes = EnclosureProbe {
            saw_wide_position: false,
        };
        let mut counter = CallCounter::default();
        let certificate = certify_cosine_galerkin_index_whole_space(
            &[0.25, -0.125],
            2,
            2.0,
            &[1.0],
            &mut pes,
            &mut counter,
        )?;
        if !pes.saw_wide_position {
            return Err(SiError::runtime(
                "certificate surface received only point positions",
            ));
        }
        assert_eq!(certificate.negative, 0);
        Ok(())
    }

    #[test]
    fn factored_newton_rejects_an_all_nan_gradient() {
        let mut counter = CallCounter::default();
        let result = newton_cc(
            &[0.0],
            1,
            2.0,
            &[1.0],
            crate::spectral::ExternalMotion::None,
            &mut NanGradient,
            &mut counter,
            1e-10,
            dealias_m(1),
            ChordControls::default(),
        );
        assert!(matches!(result, Err(SiError::NonFinite { .. })));
    }

    fn refused(result: Result<impl std::fmt::Debug, SiError>, quantity: &str) -> bool {
        match result {
            Err(SiError::NonFinite { quantity: got }) => got == quantity,
            other => panic!("expected a {quantity} refusal, got {other:?}"),
        }
    }

    #[test]
    fn krylov_solves_refuse_a_non_finite_system() {
        let identity = |v: &[f64]| -> Result<Vec<f64>, SiError> { Ok(v.to_vec()) };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let rhs = [bad, 1.0];
            let quantity = "the MINRES right-hand side norm";
            assert!(refused(minres_solve(identity, &rhs, 1e-8), quantity));
            assert!(refused(
                minres_open_scaled(identity, &rhs, 1e-8, |z| Ok(z.to_vec())),
                quantity
            ));
            assert!(refused(
                minres_open_scaled(identity, &[1.0, 1.0], 1e-8, |z| {
                    Ok(z.iter().map(|value| value * bad).collect())
                }),
                quantity
            ));

            let poisoned = |v: &[f64]| -> Result<Vec<f64>, SiError> {
                Ok(v.iter().map(|value| value * bad).collect())
            };
            let rhs = [1.0, 2.0, 3.0];
            let quantity = "the MINRES operator product";
            assert!(refused(minres_solve(poisoned, &rhs, 1e-8), quantity));
            assert!(refused(
                minres_open_scaled(poisoned, &rhs, 1e-8, |z| Ok(z.to_vec())),
                quantity
            ));
            assert!(refused(
                gmres_open(poisoned, &rhs, 1e-8, |_, _| {}).map(|run| run.outcome),
                "the GMRES operator product"
            ));
            assert!(refused(
                krylov_solve(poisoned, &rhs, 1e-8, 3).map(|solved| solved.x),
                "the Krylov operator product"
            ));

            let calls = std::cell::Cell::new(0usize);
            let late = |v: &[f64]| -> Result<Vec<f64>, SiError> {
                calls.set(calls.get() + 1);
                let scale = if calls.get() > 1 { bad } else { 2.0 };
                Ok(v.iter().map(|value| value * scale).collect())
            };
            assert!(refused(
                krylov_solve(late, &[1.0], 1e-8, 1).map(|solved| solved.x),
                "the Krylov operator product"
            ));
            assert_eq!(calls.get(), 2);
        }
    }

    /// A short or long product used to be resized with zeros and returned as
    /// `Ok`. A zero restart used to be raised to one by `restart.max(1)`.
    #[test]
    fn krylov_solve_refuses_a_mismatched_product_and_a_zero_restart() {
        let short = krylov_solve(|_| Ok(vec![1.0]), &[1.0, 0.0], 1e-8, 2);
        assert!(
            matches!(
                short,
                Err(SiError::Shape(ShapeRefusal::Mismatch {
                    context: ShapeContext::GmresProduct,
                    expected: 2,
                    found: 1
                }))
            ),
            "a short product was not a typed shape refusal"
        );
        let long = krylov_solve(|_| Ok(vec![1.0, 0.0, 0.0]), &[1.0, 0.0], 1e-8, 2);
        assert!(
            matches!(
                long,
                Err(SiError::Shape(ShapeRefusal::Mismatch {
                    context: ShapeContext::GmresProduct,
                    expected: 2,
                    found: 3
                }))
            ),
            "a long product was not a typed shape refusal"
        );
        let floored = krylov_solve(|v| Ok(v.to_vec()), &[1.0, 0.0], 1e-8, 0);
        assert!(
            matches!(
                floored,
                Err(SiError::Krylov(KrylovRefusal::NonPositiveRestart))
            ),
            "a zero restart was not refused"
        );
    }

    #[test]
    fn factored_newton_refuses_a_tolerance_that_is_not_positive_and_finite() {
        let k = 3usize;
        for tol in [0.0, -1e-10, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut counter = CallCounter::default();
            let result = newton_cc(
                &[0.0, 0.4, 0.0],
                k,
                2.0,
                &[1.0],
                crate::spectral::ExternalMotion::None,
                &mut Spring,
                &mut counter,
                tol,
                dealias_m(k),
                ChordControls::default(),
            );
            assert!(matches!(result, Err(SiError::Value(_))), "{tol}");
            assert_eq!(counter.gradient + counter.hessian, 0, "{tol}");
        }
    }

    #[test]
    fn coefficient_step_norms_refuse_a_non_finite_step() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = coefficient_step_norms(&[1.0, bad], &[1.0, 1.0], 1.0);
            assert!(
                matches!(
                    result,
                    Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("a Newton step coefficient")
                    })
                ),
                "{bad}"
            );
        }
        for (step, masses, fraction, quantity) in [
            (
                vec![1.0e10],
                vec![1.0],
                1.0e300,
                "the Newton step infinity norm",
            ),
            (
                vec![1.0e200, 1.0e200],
                vec![1.0e-300, 1.0e-300],
                1.0,
                "the Newton step Euclidean norm",
            ),
            (
                vec![1.0e150, 1.0],
                vec![1.0e300, 1.0],
                1.0,
                "the Newton step mass-weighted norm",
            ),
        ] {
            let result = coefficient_step_norms(&step, &masses, fraction);
            assert!(
                matches!(result, Err(SiError::NonFinite { quantity: ref got }) if got.as_ref() == quantity),
                "{quantity}: {result:?}"
            );
        }
        let (peak, plain, weighted) =
            coefficient_step_norms(&[3.0, -4.0, 1.0, 0.0], &[4.0, 1.0], -0.5)
                .expect("a finite step has finite norms");
        assert_eq!(peak, 2.0);
        assert!((plain - 0.5 * 26.0_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
        assert!((weighted - 0.5 * 56.0_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
    }

    /// The factored cosine Newton records the residual the `gmax < tol` exit uses.
    #[test]
    fn factored_newton_reports_the_residual_it_stopped_on() {
        let k = 3usize;
        let beta = 2.0;
        let masses = [1.0];
        let m = dealias_m(k);
        let mut coeff = vec![0.0; k];
        coeff[1] = 0.4;
        let mut pes = Spring;
        let mut counter = CallCounter::default();
        let tol = 1e-10;
        let solved = newton_cc(
            &coeff,
            k,
            beta,
            &masses,
            crate::spectral::ExternalMotion::None,
            &mut pes,
            &mut counter,
            tol,
            m,
            ChordControls::default(),
        )
        .expect("spring orbit");
        assert!(!solved.iterates.is_empty());
        let fractions: [f64; 4] = [1.0, 0.5, 0.25, 0.125];
        for (index, step) in solved.iterates.iter().enumerate() {
            assert_eq!(step.iteration, index);
            assert!(step.residual_norm.is_finite());
            assert!(step.step_norm.is_finite() && step.step_norm >= 0.0);
            assert!(step.relative_residual.is_finite());
            assert_eq!(step.krylov_iterations, 0);
            assert_eq!(step.relative_residual, 0.0);
            assert_eq!(step.linear_residual, LinearResidual::Factored);
            assert_eq!(step.step_metric, StepMetric::CoefficientInfinity);
            assert!(step.trust_radius.is_none());
            let alpha = step.line_search.expect("the cosine Newton scales its step");
            assert!(fractions
                .iter()
                .any(|factor| factor.to_bits() == alpha.to_bits()));
            assert_eq!(step.tolerance, tol);
        }
        let last = solved
            .iterates
            .last()
            .expect("the spring took a Newton step");
        assert!(last.accepted);
        assert_eq!(last.residual_norm, solved.residual);
        assert!(last.residual_norm < tol);
    }

    /// Mass-weighted infinity norm of the Galerkin residual by direct sums.
    fn naive_residual_inf(
        coeff: &[f64],
        k: usize,
        beta: f64,
        masses: &[f64],
        gradient: impl Fn(&[f64]) -> Vec<f64>,
    ) -> f64 {
        let d = masses.len();
        let (theta, _, weights) = cc_grid(dealias_m(k), beta).expect("quadrature grid");
        let omega = 2.0 * PI / beta;
        let mut worst = 0.0_f64;
        for mode in 0..k {
            for atom in 0..d {
                let mut total = 0.0;
                for (angle, weight) in theta.iter().zip(&weights) {
                    let mut position = vec![0.0; d];
                    for index in 0..k {
                        let basis = (angle * index as f64).cos();
                        for (slot, value) in
                            position.iter_mut().zip(&coeff[index * d..(index + 1) * d])
                        {
                            *slot += value * basis;
                        }
                    }
                    total += weight * (angle * mode as f64).cos() * gradient(&position)[atom];
                }
                total += masses[atom]
                    * (omega * mode as f64).powi(2)
                    * (beta / 2.0)
                    * coeff[mode * d + atom];
                let magnitude = (total / masses[atom].sqrt()).abs();
                assert!(!magnitude.is_nan());
                if magnitude > worst {
                    worst = magnitude;
                }
            }
        }
        worst
    }

    /// The first step of a longer solve is reproduced by a solve that stops
    /// after it, so its coefficients give the norms the record must carry.
    #[test]
    fn cosine_newton_first_step_norms_equal_the_recomputed_values() {
        let k = 4usize;
        let beta = 3.0;
        let masses = [1.3, 2.1];
        let mut start = vec![0.0; k * 2];
        start[0] = 0.9;
        start[1] = -0.8;
        start[2] = 0.7;
        start[3] = 0.6;
        start[4] = -0.5;
        start[7] = 0.4;
        let m = dealias_m(k);
        let mut counter = CallCounter::default();
        let full = newton_cc(
            &start,
            k,
            beta,
            &masses,
            crate::spectral::ExternalMotion::None,
            &mut Coupled,
            &mut counter,
            1e-10,
            m,
            ChordControls::default(),
        )
        .expect("coupled orbit");
        let first = full.iterates[0].clone();
        assert!(first.accepted);
        let initial = naive_residual_inf(&start, k, beta, &masses, |x| coupled_local(x).1);
        assert!(first.residual_norm < initial);
        let tol = first.residual_norm * (1.0 + 1e-9);
        let once = newton_cc(
            &start,
            k,
            beta,
            &masses,
            crate::spectral::ExternalMotion::None,
            &mut Coupled,
            &mut counter,
            tol,
            m,
            ChordControls::default(),
        )
        .expect("one step");
        assert_eq!(once.iterates.len(), 1);
        assert_eq!(
            once.iterates[0].residual_norm.to_bits(),
            first.residual_norm.to_bits()
        );
        assert_eq!(
            once.iterates[0].state_step_norm.to_bits(),
            first.state_step_norm.to_bits()
        );
        let delta: Vec<f64> = once
            .coeff
            .iter()
            .zip(&start)
            .map(|(after, before)| after - before)
            .collect();
        let state_two = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut peak = 0.0_f64;
        for value in &delta {
            let magnitude = value.abs();
            assert!(!magnitude.is_nan());
            if magnitude > peak {
                peak = magnitude;
            }
        }
        let weighted_two = delta
            .iter()
            .enumerate()
            .map(|(index, v)| masses[index % 2] * v * v)
            .sum::<f64>()
            .sqrt();
        let bound = 1e-12;
        assert!(
            (first.state_step_norm - state_two).abs() <= bound,
            "{} {state_two}",
            first.state_step_norm
        );
        assert!(
            (first.step_norm - peak).abs() <= bound,
            "{} {peak}",
            first.step_norm
        );
        assert!(
            (first.weighted_step_norm - weighted_two).abs() <= bound,
            "{} {weighted_two}",
            first.weighted_step_norm
        );
        let independent = naive_residual_inf(&once.coeff, k, beta, &masses, |x| coupled_local(x).1);
        assert!(
            (first.residual_norm - independent).abs() <= 1e-13,
            "{} {independent}",
            first.residual_norm
        );
        assert_eq!(first.krylov_solver, None);
        assert_eq!(first.krylov_final_relative_residual, None);
        assert_eq!(first.gmres_final_relative_residual(), None);
    }

    /// A cubic coupling takes several steps. Every record obeys the norm
    /// inequalities between the three step measures, and the last residual is
    /// the independent value at the returned coefficients.
    #[test]
    fn cosine_newton_history_matches_independent_norms() {
        let k = 4usize;
        let beta = 3.0;
        let masses = [1.3, 2.1];
        let mut start = vec![0.0; k * 2];
        start[0] = 0.9;
        start[1] = -0.8;
        start[2] = 0.7;
        start[3] = 0.6;
        start[4] = -0.5;
        start[7] = 0.4;
        let mut counter = CallCounter::default();
        let solved = newton_cc(
            &start,
            k,
            beta,
            &masses,
            crate::spectral::ExternalMotion::None,
            &mut Coupled,
            &mut counter,
            1e-10,
            dealias_m(k),
            ChordControls::default(),
        )
        .expect("coupled orbit");
        let history = &solved.iterates;
        assert!(history.len() >= 2, "{}", history.len());
        let (low, high) = (masses[0].sqrt(), masses[1].sqrt());
        for record in history {
            let scale = if record.state_step_norm > 1.0 {
                record.state_step_norm
            } else {
                1.0
            };
            let slack = 1e-12 * scale;
            assert!(record.step_norm <= record.state_step_norm + slack);
            assert!(record.state_step_norm <= (2 * k) as f64 * record.step_norm + slack);
            assert!(record.weighted_step_norm + slack >= low * record.state_step_norm);
            assert!(record.weighted_step_norm <= high * record.state_step_norm + slack);
            assert_eq!(record.solver_step_norm(), record.step_norm);
        }
        let last = history.last().expect("steps were taken");
        let independent =
            naive_residual_inf(&solved.coeff, k, beta, &masses, |x| coupled_local(x).1);
        assert!(
            (last.residual_norm - independent).abs() <= 1e-12,
            "{} {independent}",
            last.residual_norm
        );
        let net = solved
            .coeff
            .iter()
            .zip(&start)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let travelled: f64 = history
            .iter()
            .filter(|record| record.accepted)
            .map(|record| record.state_step_norm)
            .sum();
        assert!(travelled + 1e-12 >= net, "{travelled} {net}");
        let residuals = history.solver_residual_norms();
        assert_eq!(residuals.len(), history.len());
        assert_eq!(residuals.last().copied(), Some(last.residual_norm));
        assert_eq!(history.state_step_norms().len(), history.len());
        assert!(history
            .krylov_final_relative_residuals()
            .iter()
            .all(Option::is_none));
    }

    /// The controls decide what the surface is asked, not which orbit is
    /// returned. Two orbits `a` and `b` whose largest mass-weighted residual
    /// component is below `tol` obey `J (a - b) = r(a) - r(b)` to first order,
    /// so `|a - b| <= 2 tol sqrt(n m) / |lambda|` with the largest mass `m` and
    /// the smallest eigenvalue `lambda` of the Jacobian. The factor of two in
    /// `bound` covers the second order, which is smaller by `tol`.
    #[test]
    fn the_chord_controls_change_the_work_and_not_the_orbit() {
        use crate::doublewell::{coupled_masses, CoupledWell};
        use crate::orbit::{solve_orbit, OrbitFrame, OrbitSeed};
        use crate::spectral::ExternalMotion;

        let masses = coupled_masses();
        let (saddle, mode) = ([0.0, 0.0], [1.0, 0.0]);
        let mut unused = CallCounter::default();
        let e_ts = CoupledWell::new(1.0).evaluate(&saddle, 1, 2, 0).energy[0];
        let rayleigh = CoupledWell::new(1.0)
            .product(&saddle, &mode)
            .expect("saddle curvature")[0];
        let beta = 2.5 * 2.0 * PI * (masses[0] / -rayleigh).sqrt();
        let tol = crate::hill::action_tolerance();
        let orbit = solve_orbit(
            &OrbitSeed::Saddle {
                x_ts: &saddle,
                rayleigh,
                mode: &mode,
            },
            &OrbitFrame {
                masses: &masses,
                motion: ExternalMotion::None,
            },
            e_ts,
            beta,
            &mut CoupledWell::new(1.0),
            &mut unused,
            tol,
        )
        .expect("orbit");
        let k = orbit.k_count;
        let m = dealias_m(k);
        let nodes = m as u64 + 1;
        // One percent from the orbit the iteration contracts fast enough to
        // keep a first factor that costs less than the full sweep.
        let start: Vec<f64> = orbit.coeff.iter().map(|value| 1.01 * value).collect();
        let solve = |controls: ChordControls| {
            let mut counter = CallCounter::default();
            let solved = newton_cc(
                &start,
                k,
                beta,
                &masses,
                ExternalMotion::None,
                &mut CoupledWell::new(1.0),
                &mut counter,
                tol,
                m,
                controls,
            )
            .expect("orbit");
            assert!(solved.residual < tol);
            (solved, counter)
        };
        let (plain, full) = solve(ChordControls::default());
        // One product per node and coordinate: a single sweep serves the solve.
        assert_eq!(full.hessian, 2 * nodes);

        let (secant, corrected) = solve(ChordControls {
            secant: true,
            ..Default::default()
        });
        assert_eq!(corrected.hessian, full.hessian);
        assert!(secant.iterates.len() < plain.iterates.len());

        let (carried, reused) = solve(ChordControls {
            carry: true,
            carried: plain.hessians.clone(),
            ..Default::default()
        });
        assert_eq!(reused.hessian, 0);

        let (coarse, cheap) = solve(ChordControls {
            chord_m: Some(k),
            ..Default::default()
        });
        assert_eq!(cheap.hessian, 2 * (k as u64 + 1));

        let surface = &mut CoupledWell::new(1.0);
        let residual = galerkin_cc(&start, k, beta, &masses, surface, &mut unused, false, m)
            .expect("residual")
            .residual;
        let (given, saved) = solve(ChordControls {
            residual: Some(residual),
            ..Default::default()
        });
        assert_eq!(saved.gradient + nodes, full.gradient);
        assert_eq!(given.coeff, plain.coeff);

        let n = plain.coeff.len();
        let jacobian = bordered_matrix(
            &plain.coeff,
            m,
            k,
            2,
            beta,
            &masses,
            &[],
            0,
            surface,
            &mut unused,
        )
        .expect("Jacobian");
        let (jacobian, _) = jacobian;
        let smallest = linalg::eigvalsh_values(&jacobian, n)
            .expect("spectrum")
            .iter()
            .map(|value| value.abs())
            .fold(f64::INFINITY, f64::min);
        let bound = 2.0 * 2.0 * tol * (n as f64 * masses[0]).sqrt() / smallest;
        for (label, other) in [("secant", secant), ("carried", carried), ("coarse", coarse)] {
            let moved = other
                .coeff
                .iter()
                .zip(&plain.coeff)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(moved <= bound, "{label}: {moved:e} against {bound:e}");
        }
    }

    /// A NaN or infinite right-hand side is refused before the zero check, so
    /// neither GMRES entry point reports it as a solved system.
    #[test]
    fn gmres_refuses_a_non_finite_right_hand_side() {
        fn identity(
            calls: &std::cell::Cell<usize>,
        ) -> impl FnMut(&[f64]) -> Result<Vec<f64>, SiError> + '_ {
            move |v| {
                calls.set(calls.get() + 1);
                Ok(v.to_vec())
            }
        }
        for rhs in [
            vec![f64::NAN, f64::NAN],
            vec![1.0, f64::NAN],
            vec![f64::INFINITY, 0.0],
            vec![f64::NEG_INFINITY, 1.0],
        ] {
            let calls = std::cell::Cell::new(0usize);
            let open = gmres_open(identity(&calls), &rhs, 1e-8, |_, _| {});
            assert!(
                matches!(open, Err(SiError::NonFinite { .. })),
                "{rhs:?} gave {:?}",
                open.map(|run| run.outcome)
            );
            let restarted = krylov_solve(identity(&calls), &rhs, 1e-8, 2);
            assert!(
                matches!(restarted, Err(SiError::NonFinite { .. })),
                "{rhs:?} gave {:?}",
                restarted.map(|solved| solved.final_relative_residual)
            );
            assert_eq!(calls.get(), 0, "the operator ran on {rhs:?}");
        }
        let calls = std::cell::Cell::new(0usize);
        let zero = gmres_open(identity(&calls), &[0.0, 0.0], 1e-8, |_, _| {})
            .expect("zero right-hand side");
        assert_eq!(zero.outcome, MinresOutcome::ZeroRhs(vec![0.0, 0.0]));
        assert_eq!(zero.trace.relative_checked(), None);
        let message = SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the GMRES right-hand side norm"),
        }
        .to_string();
        assert_eq!(message, "the GMRES right-hand side norm is not finite");
    }

    /// Krylov final relative residuals are the true `‖b − A x‖ / ‖b‖`.
    #[test]
    fn krylov_final_relative_residuals_match_the_true_ratio() {
        let n = 5usize;
        let matrix: Vec<f64> = (0..n * n)
            .map(|index| {
                let (row, column) = (index / n, index % n);
                let base = if row == column { 2.0 + row as f64 } else { 0.0 };
                base + 0.1 * ((row * 3 + column * 5) % 7) as f64 - 0.3
            })
            .collect();
        let rhs: Vec<f64> = (0..n).map(|index| 1.0 + 0.5 * index as f64).collect();
        let apply = |v: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|row| {
                    (0..n)
                        .map(|column| matrix[row * n + column] * v[column])
                        .sum()
                })
                .collect()
        };
        let true_ratio = |x: &[f64]| -> f64 {
            let image = apply(x);
            let gap = rhs
                .iter()
                .zip(&image)
                .map(|(b, ax)| (b - ax) * (b - ax))
                .sum::<f64>()
                .sqrt();
            gap / rhs.iter().map(|b| b * b).sum::<f64>().sqrt()
        };
        let solved = krylov_solve(|v| Ok(apply(v)), &rhs, 1e-6, n).expect("GMRES");
        let reported = solved.final_relative_residual.expect("a Krylov solve ran");
        assert!(
            (reported - true_ratio(&solved.x)).abs() <= 1e-14,
            "{reported}"
        );
        assert_eq!(
            reported,
            solved.residual / rhs.iter().map(|b| b * b).sum::<f64>().sqrt()
        );
        let none =
            krylov_solve(|v| Ok(apply(v)), &vec![0.0; n], 1e-6, n).expect("zero right-hand side");
        assert_eq!(none.final_relative_residual, None);

        let run = gmres_open(|v| Ok(apply(v)), &rhs, 1e-8, |_, _| {}).expect("GMRES");
        let MinresOutcome::Converged(x) = run.outcome else {
            panic!("GMRES did not converge: {:?}", run.outcome);
        };
        let estimate = run.trace.relative_checked().expect("a Krylov solve ran");
        assert!(run.trace.iterations > 0);
        assert!(
            (estimate - true_ratio(&x)).abs() <= 1e-12,
            "{estimate} {}",
            true_ratio(&x)
        );
        let empty = gmres_open(|v| Ok(apply(v)), &vec![0.0; n], 1e-8, |_, _| {})
            .expect("zero right-hand side");
        assert_eq!(empty.trace.relative_checked(), None);

        let sym = [4.0_f64, -3.0, 8.0];
        let b = [4.0_f64, -6.0, 16.0];
        let minres = minres_solve_traced(
            |v| Ok(sym.iter().zip(v).map(|(a, x)| a * x).collect()),
            &b,
            1e-9,
        )
        .expect("MINRES");
        let MinresOutcome::Converged(x) = minres.outcome else {
            panic!("MINRES did not converge");
        };
        let gap = sym
            .iter()
            .zip(&x)
            .zip(&b)
            .map(|((a, x), b)| (b - a * x).powi(2))
            .sum::<f64>()
            .sqrt()
            / b.iter().map(|v| v * v).sum::<f64>().sqrt();
        let estimate = minres.trace.relative_checked().expect("a Krylov solve ran");
        assert!((estimate - gap).abs() <= 1e-12, "{estimate} {gap}");
        let zero = minres_solve_traced(|v| Ok(v.to_vec()), &[0.0, 0.0], 1e-9)
            .expect("zero right-hand side");
        assert_eq!(zero.trace.relative_checked(), None);

        let recycled = KrylovTrace {
            iterations: 0,
            residual: 0.25,
            bnorm: 0.5,
            estimated: false,
        };
        assert_eq!(recycled.relative(), 0.5);
        assert_eq!(recycled.relative_to(2.0), Some(0.125));
        assert_eq!(recycled.relative_to(0.0), None);
    }

    #[test]
    fn minres_solves_an_indefinite_diagonal() {
        let diag: [f64; 3] = [4.0, -3.0, 8.0];
        let rhs: [f64; 3] = [4.0, -6.0, 16.0];
        let expect = [1.0_f64, 2.0, 2.0];
        let scale = rhs.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let tol = (rhs.len() as f64) * f64::EPSILON * scale;
        let mut products = 0usize;
        let solved = minres_core_traced(
            |v| {
                products += 1;
                Ok(diag.iter().zip(v).map(|(a, x)| a * x).collect())
            },
            &rhs,
            tol,
            Ball::Open,
            &vec![1.0; rhs.len()],
        )
        .expect("indefinite diagonal");
        assert_eq!(solved.trace.iterations, products);
        assert!(solved.trace.estimated);
        assert!(solved.trace.residual <= tol * solved.trace.bnorm);
        assert!(solved.trace.relative().is_finite());
        let solved = solved.outcome;
        let MinresOutcome::Converged(x) = solved else {
            panic!("expected convergence");
        };
        let expect_scale = expect
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let diag_scale = diag.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let bound = (diag.len() as f64) * f64::EPSILON * expect_scale * diag_scale;
        for (got, want) in x.iter().zip(&expect) {
            assert!((got - want).abs() <= bound, "{got} {want} {bound}");
        }
        let coupled = minres_solve(
            |v| Ok(vec![2.0 * v[0] + v[1], v[0] - 4.0 * v[1]]),
            &[4.0, -7.0],
            tol,
        )
        .expect("coupled indefinite system");
        let MinresOutcome::Converged(coupled_x) = coupled else {
            panic!("expected convergence");
        };
        for (got, want) in coupled_x.iter().zip(&[1.0_f64, 2.0]) {
            assert!((got - want).abs() <= bound, "{got} {want}");
        }
        let zero =
            minres_solve(|v| Ok(v.to_vec()), &[0.0, 0.0], tol).expect("zero right-hand side");
        assert_eq!(zero, MinresOutcome::ZeroRhs(vec![0.0, 0.0]));
        assert!(minres_solve(|v| Ok(v.to_vec()), &[], tol).is_err());
        assert!(minres_solve(|_v| Ok(vec![0.0]), &[1.0, 2.0], tol).is_err());
        let stiff = [2.0_f64, 2.0, 2.0];
        let radius = rhs.iter().map(|value| value * value).sum::<f64>().sqrt();
        let prec = minres_preconditioned_traced(
            |v| Ok(diag.iter().zip(v).map(|(a, x)| a * x).collect()),
            &rhs,
            tol,
            radius,
            &stiff,
        )
        .expect("preconditioned diagonal")
        .outcome;
        let MinresOutcome::Converged(px) = prec else {
            panic!("preconditioned solve did not converge: {prec:?}");
        };
        for (got, want) in px.iter().zip(&expect) {
            assert!((got - want).abs() <= bound, "preconditioned {got} {want}");
        }
    }

    struct Coupled;

    impl Pes for Coupled {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for g in 0..n_geom {
                let x = &xs[g * n_dof..(g + 1) * n_dof];
                let (e, grad, hess) = coupled_local(x);
                energy[g] = e;
                if deriv >= 1 {
                    gradient[g * n_dof..(g + 1) * n_dof].copy_from_slice(&grad);
                }
                if deriv >= 2 {
                    hessian[g * n_dof * n_dof..(g + 1) * n_dof * n_dof].copy_from_slice(&hess);
                }
            }
            PesDeriv {
                energy,
                gradient: if deriv >= 1 { Some(gradient) } else { None },
                hessian: if deriv >= 2 { Some(hessian) } else { None },
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let d = x.len();
            let hess = coupled_local(x).2;
            let value = (0..d)
                .map(|row| (0..d).map(|col| hess[row * d + col] * v[col]).sum())
                .collect();
            let mut cubic = vec![0.0; d];
            cubic[0] = 0.08 * v[0] * v[1];
            cubic[1] = 0.04 * v[0] * v[0];
            Ok(crate::pes::DirectionalProduct {
                value,
                cubic,
                quartic: vec![0.0; d],
                ops: 4,
                scale: 1.0,
            })
        }
    }

    fn coupled_local(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let d = x.len();
        let mut energy = 0.0;
        let mut grad = vec![0.0; d];
        let mut hess = vec![0.0; d * d];
        for a in 0..d {
            let ka = 0.2 + 0.05 * (a as f64 + 1.0);
            energy += 0.5 * ka * x[a] * x[a];
            grad[a] += ka * x[a];
            hess[a * d + a] += ka;
            if a + 1 < d {
                let c = 0.03;
                energy += c * x[a] * x[a + 1];
                grad[a] += c * x[a + 1];
                grad[a + 1] += c * x[a];
                hess[a * d + a + 1] += c;
                hess[(a + 1) * d + a] += c;
            }
        }
        energy += 0.02 * x[0] * x[0] * x[1];
        grad[0] += 0.04 * x[0] * x[1];
        grad[1] += 0.02 * x[0] * x[0];
        hess[0] += 0.04 * x[1];
        hess[1] += 0.04 * x[0];
        hess[d] += 0.04 * x[0];
        (energy, grad, hess)
    }

    fn gap(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    fn dense_apply(jac: &[f64], n: usize, v: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += jac[i * n + j] * v[j];
            }
            y[i] = s;
        }
        y
    }

    #[test]
    fn matvec_matches_dense_contraction_on_a_coupled_sample() {
        let d = 8usize;
        let k = 6usize;
        let m = 12usize;
        let beta = 4.0;
        let masses = vec![1.5; d];
        let n_node = m + 1;
        let mut h = vec![0.0; n_node * d * d];
        let mut v = vec![0.0; k * d];
        for t in 0..n_node {
            for a in 0..d {
                h[(t * d + a) * d + a] = 0.4 + 0.01 * t as f64;
                if a + 1 < d {
                    h[(t * d + a) * d + a + 1] = -0.07;
                    h[(t * d + a + 1) * d + a] = -0.07;
                }
            }
            h[(t * d) * d + d - 1] = 0.02;
            h[(t * d + d - 1) * d] = 0.02;
        }
        for i in 0..v.len() {
            v[i] = ((i * 17) % 11) as f64 * 0.01 - 0.03;
        }
        let (theta, _, weights) = cc_grid(m, beta).unwrap();
        let omega = 2.0 * PI / beta;
        let jac = jacobian(&h, &theta, &weights, &[], k, d, omega, beta, &masses);
        let dense = dense_apply(&jac, k * d, &v);
        let fast = jacobian_matvec(&h, m, k, d, beta, &masses, &v).unwrap();
        assert!(gap(&dense, &fast) < 1e-10, "matvec {}", gap(&dense, &fast));
        let mut trans = vec![0.0; k * d];
        for i in 0..k * d {
            for j in 0..k * d {
                trans[i] += jac[j * k * d + i] * v[j];
            }
        }
        let jtv = jacobian_transpose_matvec(&h, m, k, d, beta, &masses, &v).unwrap();
        assert!(gap(&trans, &jtv) < 1e-10, "transpose {}", gap(&trans, &jtv));
    }

    #[test]
    fn zero_mode_has_no_kinetic_term_and_a_negative_curvature_stays_negative() {
        let d = 6usize;
        let k = 3usize;
        let m = 6usize;
        let beta = 2.0;
        let masses = vec![2.0; d];
        let n = k * d;
        let h = vec![0.0; (m + 1) * d * d];
        let mut v0 = vec![0.0; n];
        v0[0] = 1.0;
        let z = jacobian_matvec(&h, m, k, d, beta, &masses, &v0).unwrap();
        assert!(
            gap(&z, &vec![0.0; n]) < 1e-12,
            "constant mode {}",
            gap(&z, &vec![0.0; n])
        );
        let omega = 2.0 * PI / beta;
        let mut v1 = vec![0.0; n];
        v1[d] = 1.0;
        let kin = jacobian_matvec(&h, m, k, d, beta, &masses, &v1).unwrap();
        let expect = masses[0] * omega * omega * (beta / 2.0);
        assert!(
            (kin[d] - expect).abs() < 1e-10,
            "kinetic {} vs {expect}",
            kin[d]
        );
        let mut hneg = h.clone();
        for t in 0..=m {
            hneg[(t * d) * d] = -8.0;
        }
        let neg = jacobian_matvec(&hneg, m, k, d, beta, &masses, &v0).unwrap();
        let ray = neg[0];
        assert!(ray < 0.0, "negative curvature produced {ray}");
    }

    #[test]
    fn directional_difference_matches_the_matvec() {
        let d = 6usize;
        let k = 4usize;
        let m = 8usize;
        let beta = 3.0;
        let masses = vec![1.2; d];
        let mut coeff = vec![0.0; k * d];
        coeff[0] = 0.2;
        coeff[d + 1] = -0.15;
        coeff[2 * d] = 0.05;
        let mut v = vec![0.0; k * d];
        v[1] = 0.3;
        v[d] = -0.2;
        v[3 * d + 4] = 0.1;
        let mut pes = Coupled;
        let mut counter = CallCounter::default();
        let base = galerkin_cc(&coeff, k, beta, &masses, &mut pes, &mut counter, true, m)
            .expect("galerkin_cc");
        let h = {
            let (theta, _, _) = cc_grid(m, beta).expect("cc_grid");
            let x = crate::dct::cc_synthesize(&coeff, k, d, m).expect("cc_synthesize");
            pes.evaluate(&x, theta.len(), d, 2).hessian.unwrap()
        };
        let jv = jacobian_matvec(&h, m, k, d, beta, &masses, &v).unwrap();
        // The only cubic term is `0.02 x0² x1`. Its third derivative is read
        // off the analytic Hessian, and the Galerkin weight sums to `beta`.
        let mut probe = vec![0.0; d];
        let (_, _, hess_at_zero) = coupled_local(&probe);
        probe[1] = 1.0;
        let (_, _, hess_at_one) = coupled_local(&probe);
        let third = (hess_at_one[0] - hess_at_zero[0]).abs();
        let mut scale = 0.0_f64;
        for value in &coeff {
            scale = scale.max(value.abs());
        }
        let curvature = (beta * third).max(f64::EPSILON);
        let eps = (f64::EPSILON * scale.max(1.0) / curvature).cbrt();
        let mut plus = coeff.clone();
        let mut minus = coeff.clone();
        for i in 0..coeff.len() {
            plus[i] += eps * v[i];
            minus[i] -= eps * v[i];
        }
        let rp = galerkin_cc(&plus, k, beta, &masses, &mut pes, &mut counter, false, m)
            .expect("galerkin_cc");
        let rm = galerkin_cc(&minus, k, beta, &masses, &mut pes, &mut counter, false, m)
            .expect("galerkin_cc");
        let mut fd = vec![0.0; k * d];
        let mut residual_scale = 0.0_f64;
        for i in 0..fd.len() {
            fd[i] = (rp.residual[i] - rm.residual[i]) / (2.0 * eps);
            residual_scale = residual_scale
                .max(rp.residual[i].abs())
                .max(rm.residual[i].abs());
        }
        let bound = eps * eps * beta * third + f64::EPSILON * residual_scale / eps;
        assert!(
            gap(&fd, &jv) <= bound,
            "finite difference {} bound {bound}",
            gap(&fd, &jv)
        );
        let _ = base;
    }

    #[test]
    fn bordered_product_matches_the_dense_border_and_krylov_matches_the_factorization() {
        let d = 6usize;
        let k = 4usize;
        let m = 8usize;
        let beta = 2.5;
        let masses = vec![1.0; d];
        let n_node = m + 1;
        let mut h = vec![0.0; n_node * d * d];
        for t in 0..n_node {
            for a in 0..d {
                h[(t * d + a) * d + a] = 1.0 + 0.1 * a as f64;
            }
            h[(t * d) * d + 1] = 0.2;
            h[(t * d + 1) * d] = 0.2;
        }
        let n = k * d;
        let rank = 2usize;
        let mut q = vec![0.0; n * rank];
        for i in 0..n {
            q[i * rank] = if i % 5 == 0 { 0.1 } else { 0.0 };
            q[i * rank + 1] = if i % 7 == 0 { -0.05 } else { 0.02 };
        }
        let mut v = vec![0.0; n + rank];
        for i in 0..v.len() {
            v[i] = 0.01 * (i as f64) - 0.1;
        }
        let (theta, _, weights) = cc_grid(m, beta).unwrap();
        let omega = 2.0 * PI / beta;
        let jac = jacobian(&h, &theta, &weights, &[], k, d, omega, beta, &masses);
        let border = bordered_jacobian(&jac, n, &q, rank);
        let dense = dense_apply(&border, n + rank, &v);
        let fast = bordered_matvec(&h, m, k, d, beta, &masses, &q, rank, &v).unwrap();
        assert!(gap(&dense, &fast) < 1e-9, "border {}", gap(&dense, &fast));
        let mut rhs = vec![0.0; n + rank];
        for i in 0..rhs.len() {
            rhs[i] = 0.02 * ((i * 3) % 5) as f64;
        }
        let dense_x = crate::linalg::solve(&border, n + rank, &rhs).unwrap();
        let krylov =
            krylov_bordered_solve(&h, m, k, d, beta, &masses, &q, rank, &rhs, 1e-8).unwrap();
        assert!(
            gap(&dense_x, &krylov.x) < 1e-6,
            "krylov {}",
            gap(&dense_x, &krylov.x)
        );
        assert!(krylov.relative_residual.is_finite());
        assert!(krylov.relative_residual <= 1e-8);
        assert!(krylov.iterations > 0);
    }

    #[test]
    fn serial_matvec_and_dense_apply_report_matched_times() {
        let d = 8usize;
        let k = 12usize;
        let m = 24usize;
        let beta = 5.0;
        let masses = vec![1.3; d];
        let n_node = m + 1;
        let mut h = vec![0.0; n_node * d * d];
        let mut v = vec![0.0; k * d];
        for t in 0..n_node {
            for a in 0..d {
                h[(t * d + a) * d + a] = 0.5;
                if a + 1 < d {
                    h[(t * d + a) * d + a + 1] = 0.04;
                    h[(t * d + a + 1) * d + a] = 0.04;
                }
            }
        }
        for i in 0..v.len() {
            v[i] = 0.001 * i as f64;
        }
        let (theta, _, weights) = cc_grid(m, beta).unwrap();
        let omega = 2.0 * PI / beta;
        let t0 = std::time::Instant::now();
        let jac = jacobian(&h, &theta, &weights, &[], k, d, omega, beta, &masses);
        let setup_dense = t0.elapsed();
        let reps = 20usize;
        let t1 = std::time::Instant::now();
        let mut acc = 0.0;
        for _ in 0..reps {
            acc += dense_apply(&jac, k * d, &v)[0];
        }
        let apply_dense = t1.elapsed();
        let t2 = std::time::Instant::now();
        let first = jacobian_matvec(&h, m, k, d, beta, &masses, &v).unwrap();
        let setup_mv = t2.elapsed();
        let t3 = std::time::Instant::now();
        for _ in 0..reps {
            acc += jacobian_matvec(&h, m, k, d, beta, &masses, &v).unwrap()[0];
        }
        let steady_mv = t3.elapsed();
        let dense_one = dense_apply(&jac, k * d, &v);
        assert!(gap(&first, &dense_one) < 1e-9);
        let hwm = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let mut kb = 0u64;
        for line in hwm.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                kb = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("0")
                    .parse()
                    .unwrap_or(0);
            }
        }
        let dense_bytes = (k * d) * (k * d) * 8;
        println!(
            "matvec serial d {d} k {k} m {m} reps {reps} dense_build_us {} dense_apply_us {} matvec_first_us {} matvec_steady_us {} dense_matrix_bytes {dense_bytes} VmHWM_kB {kb} acc {acc}",
            setup_dense.as_micros(),
            apply_dense.as_micros(),
            setup_mv.as_micros(),
            steady_mv.as_micros()
        );
    }

    #[test]
    fn cosine_seed_rejects_nonfinite_coefficients() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut coeff = vec![0.0; 8];
            coeff[3] = bad;
            assert!(matches!(
                cosine_index_seed(&coeff, 4, 2),
                Err(SiError::Value(_))
            ));
        }
    }

    fn oriented(atoms: usize, bond: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
        let shift = [2.5, -1.7, 0.9];
        let mut geometry = vec![0.0; atoms * 3];
        for c in 0..3 {
            geometry[c] = shift[c];
            if atoms >= 2 {
                geometry[3 + c] = shift[c] + bond[c];
            }
            if atoms >= 3 {
                geometry[6 + c] = shift[c] + 2.0 * bond[c];
            }
        }
        let masses = vec![1.0; atoms * 3];
        (geometry, masses)
    }

    #[test]
    fn a_non_molecular_multiple_of_three_has_rigid_rank_zero() {
        let m = dealias_m(1);
        for d in [3usize, 6] {
            let coeff = vec![0.1; d];
            let masses = vec![1.0; d];
            let (_q, rank) = rigid_generators(
                &coeff,
                1,
                1.0,
                &masses,
                m,
                crate::spectral::ExternalMotion::None,
                true,
            )
            .expect("generators");
            assert_eq!(rank, 0, "d={d}");
        }
    }

    /// The CPMD ladder used to label a fixed environment as a free nonlinear
    /// molecule, and it returned before the process flag could opt out. The
    /// cell frame is `None` whenever any atom is fixed, so the rank stays zero
    /// with the flag left on. A cell whose every atom moves keeps the three
    /// translations.
    #[test]
    fn a_fixed_cell_projects_nothing_and_a_mobile_cell_projects_translations() {
        assert!(crate::OrbitOptions::default().rigid_generators);
        let mobile_atoms = 3usize;
        let d = mobile_atoms * 3;
        let coeff = vec![0.2; d];
        let masses = vec![2.0; d];
        let m = dealias_m(1);
        let anchored = crate::spectral::cell_motion(mobile_atoms + 4, mobile_atoms).expect("cell");
        assert_eq!(anchored, crate::spectral::ExternalMotion::None);
        let (_anchored_q, anchored_rank) =
            rigid_generators(&coeff, 1, 1.0, &masses, m, anchored, true).expect("anchored");
        assert_eq!(anchored_rank, 0);
        let free = crate::spectral::cell_motion(mobile_atoms, mobile_atoms).expect("mobile");
        assert_eq!(free, crate::spectral::ExternalMotion::Periodic);
        let (_free_q, free_rank) =
            rigid_generators(&coeff, 1, 1.0, &masses, m, free, true).expect("periodic");
        let translations = crate::spectral::rigid_modes(free, mobile_atoms).count();
        assert_eq!(free_rank, translations);
        let refused = rigid_generators(
            &[0.0, 0.0, 0.0, 0.0],
            1,
            1.0,
            &[1.0, 1.0, 1.0, 1.0],
            m,
            crate::spectral::ExternalMotion::Molecule { linear: false },
            true,
        );
        assert!(matches!(refused, Err(SiError::Value(_))));
        let (_none, none_rank) = rigid_generators(
            &[0.0, 0.0, 0.0, 0.0],
            1,
            1.0,
            &[1.0, 1.0, 1.0, 1.0],
            m,
            crate::spectral::ExternalMotion::None,
            true,
        )
        .expect("a fixed frame is not a molecule");
        assert_eq!(none_rank, 0);
    }

    #[test]
    fn a_linear_molecule_keeps_five_rigid_modes_in_every_orientation() {
        let bonds = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.3, -0.7, 0.4]];
        let m = dealias_m(1);
        for atoms in [2usize, 3] {
            for bond in bonds {
                let (geometry, masses) = oriented(atoms, bond);
                let (_q, rank) = rigid_generators(
                    &geometry,
                    1,
                    1.0,
                    &masses,
                    m,
                    crate::spectral::ExternalMotion::Molecule { linear: true },
                    true,
                )
                .expect("generators");
                assert_eq!(rank, 5, "atoms {atoms} bond {bond:?}");
            }
        }
    }

    #[test]
    fn traced_gmres_reports_absolute_and_rhs_relative_residuals() {
        let diagonal = [1.0, -1.0];
        let rhs = [1.0, 1.0];
        let bnorm = norm2(&rhs);
        let mut events = Vec::new();
        let mut sink = |event: &crate::SolverEvent| events.push(*event);
        let run = gmres_open_traced(
            |v| {
                Ok(v.iter()
                    .zip(diagonal)
                    .map(|(value, scale)| value * scale)
                    .collect())
            },
            &rhs,
            1.0,
            rhs.len(),
            &mut sink,
        )
        .expect("diagonal GMRES");
        assert!(matches!(run.outcome, MinresOutcome::Converged(_)));
        let mut sweeps = events.iter();
        match sweeps.next().expect("one indefinite sweep") {
            crate::SolverEvent::GmresSweep {
                newton_step,
                sweep,
                relative_residual,
                absolute_residual,
                krylov_dimension,
            } => {
                assert_eq!(*newton_step, rhs.len());
                assert_eq!(*krylov_dimension, *sweep + 1);
                assert_eq!(absolute_residual.to_bits(), bnorm.to_bits());
                assert_eq!(relative_residual.to_bits(), 1.0f64.to_bits());
            }
            other => panic!("unexpected GMRES event {other:?}"),
        }
        assert!(sweeps.next().is_none());

        let diagonal = [2.0];
        let rhs = [1.0];
        let mut events = Vec::new();
        let mut sink = |event: &crate::SolverEvent| events.push(*event);
        let run = gmres_open_traced(
            |v| {
                Ok(v.iter()
                    .zip(diagonal)
                    .map(|(value, scale)| value * scale)
                    .collect())
            },
            &rhs,
            0.0,
            rhs.len(),
            &mut sink,
        )
        .expect("scalar diagonal GMRES");
        assert!(matches!(run.outcome, MinresOutcome::Converged(_)));
        let mut sweeps = events.iter();
        match sweeps.next().expect("one scalar sweep") {
            crate::SolverEvent::GmresSweep {
                relative_residual,
                absolute_residual,
                ..
            } => {
                assert_eq!(absolute_residual.to_bits(), 0.0f64.to_bits());
                assert_eq!(relative_residual.to_bits(), 0.0f64.to_bits());
            }
            other => panic!("unexpected GMRES event {other:?}"),
        }
        assert!(sweeps.next().is_none());
    }
}

#[cfg(test)]
mod inertia_tests {
    use super::symmetric_inertia;

    #[test]
    fn a_resolved_diagonal_keeps_its_negative_count() {
        let matrix = vec![-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0];
        let inertia = symmetric_inertia(&matrix, 3).expect("factor");
        assert!(
            inertia.resolved,
            "negative {} backward {:e}",
            inertia.negative, inertia.backward
        );
        assert_eq!(inertia.negative, 1);
        assert!(inertia.smallest_abs > inertia.backward);
    }

    #[test]
    fn an_eigenvalue_inside_the_backward_error_is_not_counted() {
        let matrix = vec![-1.0, 0.0, 0.0, 0.0, 1.0e-18, 0.0, 0.0, 0.0, 2.0];
        let inertia = symmetric_inertia(&matrix, 3).expect("factor");
        assert!(
            !inertia.resolved,
            "a pivot inside rounding was counted: negative {} backward {:e} eigenvalue {:e}",
            inertia.negative, inertia.backward, inertia.smallest_abs
        );
    }
}
