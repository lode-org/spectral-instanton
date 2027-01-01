//! Fixed-energy orbits on the Jacobi curve, with `β` an unknown.
//!
//! At fixed coefficients and chirp the kinetic part of the chirped action is
//! proportional to `1/β` and the potential part to `β`, so with `λ = ln β`
//!
//! ```text
//! ∂S/∂λ = S − B,   ∂²S/∂λ² = S,   ∂R/∂λ = R_λ,
//! ```
//!
//! where `B = ∫₀^β m ẋ² dτ` and `R_λ` is
//! [`ChirpEval::residual_log_beta`](crate::chirp::ChirpEval). A periodic orbit
//! of energy `E` (measured from `V‡`, Euclidean sign) with unknown period is a
//! stationary point of the Jacobi function `W(c, λ) = S − E e^λ`:
//!
//! ```text
//! ∇W = (R, S − B − Eβ),   ∇²W = [[J, R_λ], [R_λᵀ, S − Eβ]].
//! ```
//!
//! The second row is the energy constraint: on a stationary orbit
//! `∂S/∂β = E`. The bordered Hessian is symmetric, so each Newton step is
//! one MINRES run in the cold corrector's preconditioner with the `λ` border
//! scaled to unit norm. At the solution `W = B = ∮ p dq`, the Jacobi action,
//! and the energy tangent `∇²W (dz/dE) = (0, β)` gives `dβ/dE` without a
//! difference.
//!
//! The phase condition is the turning-point section `ẋ(0) = ẋ(β/2) = 0`.
//! The half-period cosine trial space imposes it exactly: time translation
//! of the periodic orbit is odd and has no component in the basis, so the
//! bordered system is square with one border. The rigid generators of a
//! molecule are removed by the same projection the fixed-β corrector uses.
//!
//! The thermal driver [`cold_ln_kappa_jacobi`] reaches `β` by Newton in `E`
//! on `λ(E) = ln β`. That map is as steep as `dβ/dE`, which grows like
//! `1 / (E − E_min)` below the crossover, so the period can be steered only
//! to the resolution the rounding of `E` allows. The driver certifies the
//! rate at the orbit's own period only; the move to the requested `β` is a
//! separately typed estimate with no bar.

use std::cmp::Ordering;

use ndarray::ArrayView1;
use rgmin::vecops;

use super::*;

fn vdot(a: &[f64], b: &[f64]) -> f64 {
    vecops::dot(ArrayView1::from(a), ArrayView1::from(b))
}

fn vnorm(a: &[f64]) -> f64 {
    vecops::nrm2(ArrayView1::from(a))
}

/// `‖v‖_∞`, a refusal on any non-finite entry.
fn vsup(v: &[f64], what: &str) -> Result<f64, SiError> {
    let sup = vecops::nrminf(ArrayView1::from(v));
    if !sup.is_finite() {
        return Err(SiError::runtime(format!("{what} was not finite")));
    }
    Ok(sup)
}

/// `max(‖R_q‖_∞, |∂W/∂λ|)`, a refusal when either is not finite.
fn gate(rq: &[f64], gap: f64, what: &str) -> Result<f64, SiError> {
    let sup = vsup(rq, what)?;
    if !gap.is_finite() {
        return Err(SiError::runtime("the Jacobi energy gap is not finite"));
    }
    Ok(if gap.abs() > sup { gap.abs() } else { sup })
}

/// `(S − B)/β`, the energy of a stationary orbit. Not finite is a refusal.
pub(super) fn orbit_energy(local: &Local, beta: f64) -> Result<f64, SiError> {
    let energy = (local.eval.action - local.eval.b_int) / beta;
    if !energy.is_finite() {
        return Err(SiError::runtime("the orbit energy is not finite"));
    }
    Ok(energy)
}

/// `∂W/∂λ = S − B − Eβ`.
fn jacobi_gap(local: &Local, beta: f64, energy: f64) -> f64 {
    (local.eval.action - local.eval.b_int) - energy * beta
}

/// `∂²W/∂λ² = S − Eβ`.
fn jacobi_corner(local: &Local, beta: f64, energy: f64) -> f64 {
    local.eval.action - energy * beta
}

/// Rounding estimate of `S − B` from its sums: `γ_n` times the kinetic sum
/// `B`, the signed potential sum `|S − B/2|`, and `|Eβ|`. Cancellation inside
/// the potential sum is not bounded by this estimate.
fn gap_rounding(local: &Local, beta: f64, energy: f64, d: usize) -> Result<f64, SiError> {
    let operations = local
        .grid
        .nodes()
        .checked_mul(2 * d + 4)
        .ok_or_else(|| SiError::runtime("the energy rounding operation count overflowed"))?;
    let gamma = rounding_gamma(operations)?;
    let magnitude = local.eval.b_int.abs()
        + (local.eval.action - 0.5 * local.eval.b_int).abs()
        + (energy * beta).abs();
    let rounding = gamma * magnitude;
    if !rounding.is_finite() {
        return Err(SiError::runtime(
            "the energy rounding estimate is not finite",
        ));
    }
    Ok(rounding)
}

/// A converged fixed-energy point and its corrector state.
struct EnergyCorrected {
    point: Point,
    local: Local,
    energy: f64,
    gap: f64,
    residual_norm: f64,
    contraction_diagnostic: f64,
}

/// How a fixed-energy Newton solve ended.
enum EnergyStep {
    Accepted(Box<EnergyCorrected>),
    /// A step did not decrease the merit; the two decreases are the ones
    /// the trust radius is updated with.
    Rejected {
        actual: f64,
        certified: f64,
    },
}

/// The bordered Jacobi system at one point: preconditioner, border scale
/// and corner. The border column is `σ P^{-1/2} R_λ` with `σ` chosen to give
/// it unit norm, the same scaling as the arclength border.
struct Bordered<'a> {
    local: &'a Local,
    pre: &'a Precond,
    k_count: usize,
    sigma: f64,
    corner: f64,
}

impl<'s, 'l, 't, P: Pes> Machine<'s, 'l, 't, P> {
    fn bordered_jacobi<'a>(
        &self,
        local: &'a Local,
        pre: &'a Precond,
        k_count: usize,
        corner: f64,
    ) -> Result<Bordered<'a>, SiError> {
        let border = vnorm(&pre.apply(&local.rq_lam));
        if !(border > 0.0 && border.is_finite()) {
            return Err(SiError::runtime(
                "the orbit residual does not depend on β, so the energy border is empty",
            ));
        }
        if !corner.is_finite() {
            return Err(SiError::runtime("the Jacobi corner is not finite"));
        }
        Ok(Bordered {
            local,
            pre,
            k_count,
            sigma: border.recip(),
            corner,
        })
    }

    /// `D (rhs_q, rhs_λ)`, `D = diag(P^{-1/2}, σ)`: the merit's norm.
    fn jacobi_scaled_norm(&self, system: &Bordered<'_>, rhs: &[f64]) -> f64 {
        let n = rhs.len() - 1;
        let mut scaled = system.pre.apply(&rhs[..n]);
        scaled.push(system.sigma * rhs[n]);
        vnorm(&scaled)
    }

    /// `∇²W v` in mass-weighted coordinates with the rigid generators
    /// projected out.
    fn jacobi_apply(&mut self, system: &Bordered<'_>, v: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = self.d();
        let masses = self.system.masses;
        let k_count = system.k_count;
        let n = k_count * d;
        if v.len() != n + 1 {
            return Err(SiError::value(
                "the bordered Jacobi vector has the wrong dimension",
            ));
        }
        let local = system.local;
        let mut q = v[..n].to_vec();
        project(&mut q, &local.rigid);
        for k in 0..k_count {
            for a in 0..d {
                q[k * d + a] /= masses[a].sqrt();
            }
        }
        let mut out = chirp::jacobian_matvec(
            &local.eval.path,
            k_count,
            masses,
            &local.grid,
            &q,
            &mut *self.pes,
            &mut self.counter,
        )?;
        for k in 0..k_count {
            for a in 0..d {
                out[k * d + a] /= masses[a].sqrt();
            }
        }
        project(&mut out, &local.rigid);
        let lam = v[n];
        for (slot, border) in out.iter_mut().zip(&local.rq_lam) {
            *slot += border * lam;
        }
        out.push(vdot(&local.rq_lam, &v[..n]) + system.corner * lam);
        Ok(out)
    }

    /// `∇²W z = rhs` to relative accuracy `rel` in `‖D ·‖`, by MINRES on
    /// `D ∇²W D`. Returns the correction and `‖D rhs‖`.
    fn jacobi_solve(
        &mut self,
        system: &Bordered<'_>,
        rhs: &[f64],
        rel: f64,
    ) -> Result<(Vec<f64>, f64), SiError> {
        let n = system.k_count * self.d();
        if rhs.len() != n + 1 {
            return Err(SiError::value(
                "the bordered Jacobi right-hand side has the wrong dimension",
            ));
        }
        let local = system.local;
        let pre = system.pre;
        let sigma = system.sigma;
        let bnorm = self.jacobi_scaled_norm(system, rhs);
        if !bnorm.is_finite() {
            return Err(SiError::runtime(
                "the bordered Jacobi right-hand side is not finite",
            ));
        }
        let matvec = |v: &[f64]| self.jacobi_apply(system, v);
        let run = galerkin::minres_open_scaled_traced(matvec, rhs, rel, |v: &[f64]| {
            let mut out = pre.apply(&v[..n]);
            out.push(sigma * v[n]);
            Ok(out)
        })?;
        self.last_krylov = run.trace;
        self.last_system_norm = bnorm;
        self.last_krylov_solver = (run.trace.iterations > 0).then_some(KrylovSolver::Minres);
        let mut z = match run.outcome {
            MinresOutcome::Converged(z) | MinresOutcome::ZeroRhs(z) => z,
            MinresOutcome::Breakdown { x, residual } if residual <= rel * bnorm => x,
            MinresOutcome::Breakdown { residual, .. } => {
                return Err(SiError::runtime(format!(
                    "bordered Jacobi MINRES broke down at residual {residual:.3e}"
                )))
            }
            MinresOutcome::Exhausted { residual, .. } => {
                return Err(SiError::runtime(format!(
                    "bordered Jacobi MINRES exhausted its Krylov space at residual {residual:.3e}"
                )))
            }
            MinresOutcome::OnTrustBoundary(_) => {
                return Err(SiError::runtime("open MINRES reported a trust boundary"))
            }
        };
        project(&mut z[..n], &local.rigid);
        Ok((z, bnorm))
    }

    /// `−(R_q, ∂W/∂λ)` at `local`.
    fn jacobi_rhs(&self, local: &Local, beta: f64, energy: f64) -> Vec<f64> {
        let mut rhs: Vec<f64> = local.rq.iter().map(|v| -v).collect();
        rhs.push(-jacobi_gap(local, beta, energy));
        rhs
    }

    /// Newton on `∇W = 0` at fixed `energy` from `start`, both `c` and `λ`
    /// unknown.
    ///
    /// The gate is `max(‖R_q‖_∞, |∂W/∂λ|) ≤ target`, both dimensionless with
    /// `ħ = 1`, together with the simplified-Newton contraction diagnostic
    /// `Θ/(1−Θ) ‖δz‖ ≤ target` in the cold path metric, as at fixed `β`. A
    /// step whose measured or certified merit decrease is not positive is
    /// returned as rejected; there is no line search.
    fn correct_energy(
        &mut self,
        start: Point,
        start_local: Local,
        energy: f64,
        target: f64,
    ) -> Result<EnergyStep, SiError> {
        if !(target.is_finite() && target > 0.0) {
            return Err(SiError::runtime(
                "the fixed-energy target tolerance is not finite and positive",
            ));
        }
        if !energy.is_finite() {
            return Err(SiError::value("the prescribed orbit energy is not finite"));
        }
        let mut point = start;
        let mut local = start_local;
        let pre = self.precond(&local, point.k_count)?;
        let mut quadratic: Option<f64> = None;
        let mut diagnostic: Option<f64> = None;
        let mut iteration = 0usize;
        loop {
            let beta = point.beta();
            let gap = jacobi_gap(&local, beta, energy);
            if !gap.is_finite() {
                return Err(SiError::runtime("the Jacobi energy gap is not finite"));
            }
            let g = gate(&local.rq, gap, "the fixed-energy orbit residual")?;
            if g == 0.0 {
                diagnostic = Some(0.0);
            }
            if g <= target && matches!(diagnostic, Some(value) if value <= target) {
                let residual_norm = vsup(
                    &self.scaled(&local.eval.residual, point.k_count),
                    "the unprojected fixed-energy residual",
                )?;
                let contraction_diagnostic = diagnostic.ok_or_else(|| {
                    SiError::runtime("the fixed-energy corrector has no contraction diagnostic")
                })?;
                return Ok(EnergyStep::Accepted(Box::new(EnergyCorrected {
                    point,
                    local,
                    energy,
                    gap,
                    residual_norm,
                    contraction_diagnostic,
                })));
            }
            let rel = forcing_tolerance(g, target, quadratic, true)?;
            let corner = jacobi_corner(&local, beta, energy);
            let system = self.bordered_jacobi(&local, &pre, point.k_count, corner)?;
            let rhs = self.jacobi_rhs(&local, beta, energy);
            let (dz, n0) = self.jacobi_solve(&system, &rhs, rel)?;
            let linear_trace = self.last_krylov;
            let n = dz.len() - 1;
            let dq = &dz[..n];
            let dlam = dz[n];
            let dc = self.scaled(dq, point.k_count);
            let mut trial = point.clone();
            for (coeff, step) in trial.coeff.iter_mut().zip(&dc) {
                *coeff += *step;
            }
            trial.lam += dlam;
            let trial_local = self.local(&trial)?;
            self.newton_steps += 1;
            let trial_rhs = self.jacobi_rhs(&trial_local, trial.beta(), energy);
            let n1 = self.jacobi_scaled_norm(&system, &trial_rhs);
            let f0 = 0.5 * n0 * n0;
            let f1 = 0.5 * n1 * n1;
            let linear = rel * n0;
            let certified = f0 - 0.5 * linear * linear;
            let actual = f0 - f1;
            let g1 = gate(
                &trial_local.rq,
                trial_rhs[n],
                "the fixed-energy trial residual",
            )?;
            let step_norm = self.correction_norm(dq, dlam, point.k_count);
            let accepted = actual > 0.0 && certified > 0.0;
            self.newton.push(NewtonIterate {
                iteration,
                residual_norm: g1,
                step_norm,
                step_metric: StepMetric::ColdPath,
                krylov_iterations: linear_trace.iterations,
                relative_residual: linear_trace.relative(),
                linear_residual: if linear_trace.estimated {
                    LinearResidual::MinresEstimate
                } else {
                    LinearResidual::True
                },
                line_search: None,
                trust_radius: None,
                accepted,
                tolerance: target,
                state_step_norm: norm(&dc),
                weighted_step_norm: norm(dq),
                krylov_solver: self.last_krylov_solver,
                krylov_final_relative_residual: self
                    .last_krylov_solver
                    .and_then(|_| linear_trace.relative_checked()),
            });
            iteration += 1;
            if !accepted {
                return Ok(EnergyStep::Rejected { actual, certified });
            }
            let (simplified, _) = self.jacobi_solve(&system, &trial_rhs, rel)?;
            let simplified_norm =
                self.correction_norm(&simplified[..n], simplified[n], point.k_count);
            diagnostic = contraction_diagnostic(step_norm, simplified_norm)?;
            quadratic = Some(g1 / (g * g));
            point = trial;
            local = trial_local;
        }
    }

    /// `dz/dE` from `∇²W (dz/dE) = (0, β)` at a converged fixed-energy point.
    fn energy_tangent(
        &mut self,
        corrected: &EnergyCorrected,
        target: f64,
    ) -> Result<(Vec<f64>, f64), SiError> {
        let point = &corrected.point;
        let local = &corrected.local;
        let beta = point.beta();
        let pre = self.precond(local, point.k_count)?;
        let corner = jacobi_corner(local, beta, corrected.energy);
        let system = self.bordered_jacobi(local, &pre, point.k_count, corner)?;
        let mut rhs = vec![0.0; local.rq.len()];
        rhs.push(beta);
        let rhs_norm = self.jacobi_scaled_norm(&system, &rhs);
        if rhs_norm.partial_cmp(&0.0) != Some(Ordering::Greater) {
            return Err(SiError::runtime(
                "the energy tangent right-hand side is zero",
            ));
        }
        let rel = HALVING * target / rhs_norm;
        if !(rel > 0.0 && rel <= HALVING) {
            return Err(SiError::runtime(
                "the energy tangent forcing tolerance is outside (0, 1/2]",
            ));
        }
        let (dz, _) = self.jacobi_solve(&system, &rhs, rel)?;
        let dlam_de = dz[dz.len() - 1];
        if !(dlam_de.is_finite() && dlam_de != 0.0) {
            return Err(SiError::runtime(
                "the energy tangent dλ/dE is zero or not finite",
            ));
        }
        Ok((dz, dlam_de))
    }

    /// [`Machine::correct_energy`] followed by the cold path's cosine test:
    /// the doubled basis must move neither the residual nor `∂W/∂λ` by more
    /// than the target, or Newton resumes on it at the tightened `tol/√N`.
    /// Where the force jumps, the doubled basis must hardly move the orbit
    /// instead: see [`Machine::doubling_moves_orbit`]. `shift_before` is the
    /// shift of the last rejected doubling, with the basis that it led to. A
    /// later solve that starts with that basis takes it over, or it would double
    /// once more to learn that the force jumps.
    fn solve_energy(
        &mut self,
        start: Point,
        start_local: Local,
        energy: f64,
        accuracy: Accuracy,
        shift_before: &mut (usize, f64),
    ) -> Result<EnergySolve, SiError> {
        let tol = accuracy.share();
        let d = self.d();
        let mut target = tol / (start.coeff.len() as f64).sqrt();
        let mut corrected = match self.correct_energy(start, start_local, energy, target)? {
            EnergyStep::Accepted(corrected) => corrected,
            EnergyStep::Rejected { actual, certified } => {
                return Ok(EnergySolve::Rejected { actual, certified })
            }
        };
        let mut doublings = 0usize;
        loop {
            let k_count = corrected.point.k_count;
            let k_new = k_count
                .checked_mul(2)
                .ok_or_else(|| SiError::runtime("cosine basis doubling overflowed"))?;
            k_new
                .checked_mul(d)
                .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
                .ok_or_else(|| SiError::runtime("cosine basis size overflowed"))?;
            let lifted = Point {
                coeff: lift(&corrected.point.coeff, k_count, d, k_new),
                k_count: k_new,
                lam: corrected.point.lam,
                map: corrected.point.map,
                beta_exact: corrected.point.beta_exact,
            };
            let fine = self.local(&lifted)?;
            let coarse = lift(&corrected.local.rq, k_count, d, k_new);
            let shift = sup_abs_diff(&fine.rq, &coarse)?;
            let gap_shift = (jacobi_gap(&fine, lifted.beta(), energy) - corrected.gap).abs();
            if !gap_shift.is_finite() {
                return Err(SiError::runtime(
                    "the doubled-basis energy gap is not finite",
                ));
            }
            if shift <= target && gap_shift <= target {
                return Ok(EnergySolve::Solved(corrected, doublings));
            }
            let limit = rough_step_limit(tol);
            let before = match *shift_before {
                (basis, before) if basis == k_count => before,
                _ => f64::INFINITY,
            };
            if !accuracy.strict
                && gap_shift <= tol
                && self.rough_doubling_holds(&fine, &coarse, shift, before, limit)?
            {
                return Ok(EnergySolve::Solved(corrected, doublings));
            }
            *shift_before = (k_new, shift);
            refuse_basis_without_comparison(k_new)?;
            doublings += 1;
            target = tol / (lifted.coeff.len() as f64).sqrt();
            corrected = match self.correct_energy(lifted, fine, energy, target)? {
                EnergyStep::Accepted(corrected) => corrected,
                EnergyStep::Rejected { actual, certified } => {
                    return Ok(EnergySolve::Rejected { actual, certified })
                }
            };
        }
    }
}

enum EnergySolve {
    /// The converged point and the cosine doublings it took.
    Solved(Box<EnergyCorrected>, usize),
    Rejected {
        actual: f64,
        certified: f64,
    },
}

/// A periodic orbit at prescribed energy, `β` solved for.
#[derive(Debug, Clone)]
pub struct JacobiOrbit {
    /// Prescribed energy relative to `V‡` (negative below the barrier top).
    pub energy: f64,
    /// Period of the orbit.
    pub beta: f64,
    /// Euclidean action `S` relative to `V‡`.
    pub action: f64,
    /// Jacobi action `W = S − Eβ` at the prescribed `E`.
    pub jacobi_action: f64,
    /// `B = ∫₀^β m ẋ² dτ = ∮ p dq`. It equals `jacobi_action` up to the
    /// retained energy residual: `jacobi_action − B = S − B − Eβ`, of size
    /// `energy_gap`.
    pub kinetic_integral: f64,
    /// `dβ/dE` from the bordered energy tangent.
    pub dbeta_denergy: f64,
    /// Final `|∂W/∂λ|`.
    pub energy_gap: f64,
    /// Rounding estimate of `∂W/∂λ` divided by `β`, in energy units.
    pub energy_rounding: f64,
    /// Unprojected `‖M^{-1/2} R‖_∞`.
    pub residual_norm: f64,
    /// Simplified-Newton contraction diagnostic of the last step, path metric.
    pub contraction_diagnostic: f64,
    pub k_count: usize,
    pub coeff: Vec<f64>,
    pub theta_star: f64,
    pub sigma: f64,
    pub rungs: usize,
    /// Cosine doublings on the continuation and in the energy corrector.
    pub doublings: usize,
    pub newton_steps: usize,
    pub forces: u64,
    pub hvps: u64,
}

/// A rate from a fixed-energy orbit: certified at the orbit's own period,
/// estimated at the requested one.
///
/// Newton in `E` steers the period only to the resolution of the rounding of
/// `E`, so the scored orbit has `β' = orbit.beta`, not the requested `β`.
/// `at_orbit` is the unchanged scorer's rate at `β'`, and its `bar` is the
/// scorer's own certified bar there. Nothing from the move to `β` enters it.
/// The move is [`PeriodTransfer`], which carries no bar.
#[derive(Debug, Clone)]
pub struct JacobiRate {
    /// Certified `ln κ` at `β' = orbit.beta`, not at the requested `β`.
    pub at_orbit: ColdRate,
    /// The fixed-energy orbit that was scored.
    pub orbit: JacobiOrbit,
    /// Uncertified estimate of `ln κ` at the requested `β`.
    pub transfer: PeriodTransfer,
    /// Fixed-energy solves after the first, one per Newton step in `E`.
    pub energy_updates: usize,
}

/// `ln κ` moved from `β'` to the requested `β`: an uncertified estimate.
///
/// The action moves by the Legendre step `E'(β − β')`, exact to first order
/// because `dS/dβ = E` on a stationary orbit, and the saddle's `log 2 sinh`
/// is re-evaluated at `β`. The determinant, phase and rotational terms are
/// kept at `β'`. No bound on the remainder over `[β', β]` is derived, so
/// `log_kappa` has no bar and is never compared with
/// [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`]. `legendre_term` and
/// `term_drift` are first-order sizes of the two omitted pieces, reported for
/// inspection only.
#[derive(Debug, Clone)]
pub struct PeriodTransfer {
    /// The requested period.
    pub beta_target: f64,
    /// `ln β_target − ln β'`.
    pub lam_mismatch: f64,
    /// Estimated `ln κ` at `beta_target`.
    pub log_kappa: f64,
    /// `at_orbit.action` plus `action_transfer`.
    pub action: f64,
    /// Saddle `log 2 sinh` at `beta_target`.
    pub log_2sinh: f64,
    /// `E'(β_target − β')`.
    pub action_transfer: f64,
    /// `½ (β_target − β')² / |dβ/dE|` with `dβ/dE` at `β'` only.
    pub legendre_term: f64,
    /// `|lam_mismatch| (|log_det| + |phase| + |log_rot|)` at `β'`.
    pub term_drift: f64,
}

fn check_system(system: &ColdSystem<'_>) -> Result<usize, SiError> {
    let d = system.masses.len();
    if system.x_ts.len() != d || d == 0 {
        return Err(SiError::value("the saddle does not match the masses"));
    }
    if !system.e_ts.is_finite() || system.x_ts.iter().any(|x| !x.is_finite()) {
        return Err(SiError::value(
            "the saddle energy and geometry must be finite",
        ));
    }
    if system.masses.iter().any(|m| !(m.is_finite() && *m > 0.0)) {
        return Err(SiError::value("the masses must be finite and positive"));
    }
    system_motion(system)?;
    Ok(d)
}

/// The predictor `point + step · tangent` and its local evaluation.
fn predict<P: Pes>(
    machine: &mut Machine<'_, '_, '_, P>,
    handoff: &Handoff,
    lam_target: f64,
) -> Result<(Point, Local), SiError> {
    let mut pred = handoff.point.clone();
    let dc = machine.scaled(&handoff.tangent.q, pred.k_count);
    for (coeff, step) in pred.coeff.iter_mut().zip(&dc) {
        *coeff += handoff.step * step;
    }
    pred.lam = if handoff.terminal {
        lam_target
    } else {
        handoff.point.lam + handoff.step * handoff.tangent.lam
    };
    let local = machine.local(&pred)?;
    Ok((pred, local))
}

/// The energy at the end of the handoff step, linear along the tangent from
/// the branch point: `dE/ds = (R_λ · t_q + B t_λ)/β`, since
/// `∂(S − B)/∂c = R_λ` and `∂(S − B)/∂λ = S`.
fn branch_energy<P: Pes>(
    machine: &mut Machine<'_, '_, '_, P>,
    handoff: &Handoff,
) -> Result<f64, SiError> {
    let local = machine.local(&handoff.point)?;
    let beta = handoff.point.beta();
    let energy = orbit_energy(&local, beta)?;
    let slope =
        (vdot(&local.rq_lam, &handoff.tangent.q) + local.eval.b_int * handoff.tangent.lam) / beta;
    let predicted = energy + handoff.step * slope;
    if !predicted.is_finite() {
        return Err(SiError::runtime(
            "the predicted terminal energy is not finite",
        ));
    }
    Ok(predicted)
}

/// The corrected point re-expanded from its path samples, as the fixed-β
/// continuation ends.
fn settled_point(corrected: &EnergyCorrected, d: usize) -> Result<Point, SiError> {
    let k_count = corrected.local.eval.residual.len() / d;
    Ok(Point {
        coeff: chirp::cosine_coefficients(
            &corrected.local.eval.path,
            k_count,
            d,
            corrected.local.grid.m,
        )?,
        k_count,
        lam: corrected.point.lam,
        map: corrected.local.grid.map,
        beta_exact: corrected.point.beta_exact,
    })
}

struct Curve {
    orbit: JacobiOrbit,
    point: Point,
    corrected: EnergyCorrected,
    dz_de: Vec<f64>,
}

fn curve_point<P: Pes>(
    machine: &mut Machine<'_, '_, '_, P>,
    corrected: EnergyCorrected,
    target: f64,
    rungs: usize,
    doublings: usize,
) -> Result<Curve, SiError> {
    let d = machine.d();
    let (dz_de, dlam_de) = machine.energy_tangent(&corrected, target)?;
    let point = settled_point(&corrected, d)?;
    let beta = point.beta();
    let rounding = gap_rounding(&corrected.local, beta, corrected.energy, d)? / beta;
    let orbit = JacobiOrbit {
        energy: corrected.energy,
        beta,
        action: corrected.local.eval.action,
        jacobi_action: corrected.local.eval.action - corrected.energy * beta,
        kinetic_integral: corrected.local.eval.b_int,
        dbeta_denergy: beta * dlam_de,
        energy_gap: corrected.gap.abs(),
        energy_rounding: rounding,
        residual_norm: corrected.residual_norm,
        contraction_diagnostic: corrected.contraction_diagnostic,
        k_count: point.k_count,
        coeff: point.coeff.clone(),
        theta_star: point.map.theta_star,
        sigma: point.map.sigma,
        rungs,
        doublings,
        newton_steps: machine.newton_steps,
        forces: machine.counter.gradient,
        hvps: machine.counter.hessian,
    };
    Ok(Curve {
        orbit,
        point,
        corrected,
        dz_de,
    })
}

/// The fixed-energy corrector was not tried on interpolated Hessians.
fn refuse_interpolated(options: &ColdOptions<'_>) -> Result<(), SiError> {
    if options.curvature == super::ColdCurvature::Interpolated {
        return Err(SiError::value(
            "a fixed-energy orbit needs surface or carried curvature",
        ));
    }
    Ok(())
}

/// The periodic orbit of energy `energy` (relative to `V‡`) on the cold
/// branch, with its period solved for.
///
/// The cold continuation runs from the crossover until a branch point has
/// energy at or below `energy`; the secant in energy predicts the crossing
/// and Newton on the bordered Jacobi system corrects it. `beta_max` bounds
/// the continuation: an orbit whose period exceeds it is refused. No input
/// that is not finite, no energy at or above the barrier top, and no
/// `beta_max` at or below the crossover reaches the surface.
pub fn jacobi_orbit<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    energy: f64,
    beta_max: f64,
    options: ColdOptions<'_>,
) -> Result<JacobiOrbit, SiError> {
    if options.fluctuation == ColdFluctuation::DtnPanels {
        return Err(SiError::dtn(DtnRefusal::JacobiCurve));
    }
    refuse_interpolated(&options)?;
    if matches!(options.curvature, ColdCurvature::Secant(_)) {
        return Err(SiError::value(
            "the secant curvature schedule is cold_ln_kappa_with_curvature",
        ));
    }
    let d = check_system(system)?;
    if !(energy.is_finite() && energy < 0.0) {
        return Err(SiError::value(
            "the orbit energy must be finite and below the barrier top",
        ));
    }
    if !(beta_max.is_finite() && beta_max > 0.0) {
        return Err(SiError::value("beta_max must be finite and positive"));
    }
    let k0 = native_cosines(options.minimum_cosines, d)?;
    let rotor = system_rotor(system)?;
    let Crossover {
        saddle,
        at,
        omega_b,
        lam_c,
    } = crossover(pes, system)?;
    let lam_max = rgsafemath_core::ln_certified(beta_max);
    if lam_max.partial_cmp(&lam_c) != Some(Ordering::Greater) {
        return Err(SiError::value(format!(
            "beta_max {beta_max:.6e} is not below the crossover {:.6e}",
            rgsafemath_core::exp_certified(lam_c)
        )));
    }
    pes.set_phase(Phase::Orbit);
    let tol = options.accuracy()?.share();
    let mut machine = Machine {
        system,
        saddle: &saddle,
        preconditioner: ColdPreconditioner::Saddle,
        rotor,
        pes: &mut *pes,
        counter: CallCounter::default(),
        omega_b,
        newton_steps: 0,
        border_guess: None,
        newton: Vec::new(),
        last_krylov: KrylovTrace::exact_zero(),
        last_system_norm: 0.0,
        last_krylov_solver: None,
        solve_guess: None,
        secant: None,
        linear: super::Linear::default(),
        principal_axes: options.principal_axes,
        carry: options.curvature == super::ColdCurvature::Carried,
        reference: match options.curvature {
            super::ColdCurvature::Carried => crate::carried::NodalCurvature::at_saddle(
                &saddle,
                system.x_ts,
                system.masses,
                system.molecule,
            ),
            super::ColdCurvature::Surface
            | super::ColdCurvature::Products
            | super::ColdCurvature::Secant(_)
            | super::ColdCurvature::Interpolated => None,
        },
        stale: false,
        interpolation: None,
        shorten_overshoot: false,
        trace: None,
    };
    let (point, tangent) = crossover_start(
        &machine,
        &saddle.vectors[at],
        lam_c,
        k0,
        super::opening_map(&options)?,
    )?;
    let mut radius = RtrRadius::new(lam_max - lam_c);
    let mut quadratic: Option<f64> = None;
    let mut rungs = 0usize;
    let mut doublings = 0usize;
    let mut shift_before = (0, f64::INFINITY);
    // The crossover orbit is the saddle, of energy zero.
    let (mut point, mut tangent, mut previous) = (point, tangent, 0.0);
    // A crossing the fixed-energy corrector rejects goes back to the branch
    // point before it with the radius updated, as a rejected rung does.
    let corrected = loop {
        let plan = MarchPlan {
            lam_target: lam_max,
            grid_map: options.grid_map,
            slope_rung: options.slope_rung,
            accuracy: options.accuracy()?,
            stop: MarchStop::Energy { energy, previous },
            residual_cap: f64::INFINITY,
        };
        let handoff = match march_to(&mut machine, point, tangent, radius, quadratic, plan)? {
            MarchEnd::Handoff(handoff) => handoff,
            MarchEnd::Done(_) => {
                return Err(SiError::runtime(
                    "the energy continuation corrected a fixed-beta terminal step",
                ))
            }
        };
        rungs += handoff.rungs;
        doublings += handoff.doublings;
        if handoff.terminal {
            return Err(SiError::value(format!(
                "no orbit of energy {energy:.6e} has beta below beta_max {beta_max:.6e}"
            )));
        }
        let (pred, local) = predict(&mut machine, &handoff, lam_max)?;
        match machine.solve_energy(pred, local, energy, plan.accuracy, &mut shift_before)? {
            EnergySolve::Solved(corrected, more) => {
                doublings += more;
                break *corrected;
            }
            EnergySolve::Rejected { actual, certified } => {
                let (from, along, energy_from) = handoff.prior.ok_or_else(|| {
                    SiError::runtime("a rejected energy crossing has no branch point before it")
                })?;
                radius = handoff.radius;
                radius.update(actual, certified, radius.radius);
                quadratic = handoff.quadratic;
                point = from;
                tangent = along;
                previous = energy_from;
            }
        }
    };
    if matches!(
        corrected.point.lam.partial_cmp(&lam_max),
        Some(Ordering::Greater) | None
    ) {
        return Err(SiError::value(format!(
            "the orbit at energy {energy:.6e} has beta {:.6e}, above beta_max {beta_max:.6e}",
            corrected.point.beta()
        )));
    }
    let target = tol / (corrected.point.coeff.len() as f64).sqrt();
    let curve = curve_point(&mut machine, corrected, target, rungs, doublings)?;
    Ok(curve.orbit)
}

/// `ln κ` at `beta` from fixed-energy orbits.
///
/// The cold continuation runs to its last branch point before `β`, unchanged.
/// The terminal jump is corrected at the energy of its predictor with `β`
/// free, and Newton in `E`, `E ← E + (ln β − λ)/(dλ/dE)`, moves the orbit
/// until the first-order action change `|S − B| |ln β − λ|` is below the
/// rounding estimate of `S − B`, or until a step does not shrink the mismatch.
/// The orbit is then scored by the unchanged scorer at its own period, which
/// certifies [`JacobiRate::at_orbit`], and moved to `β` as the uncertified
/// [`PeriodTransfer`].
///
/// The first energy is linear along the continuation tangent from the last
/// branch point. A converged fixed-energy orbit is a fixed-β orbit at its own
/// period whatever the rounding of `E`, so the energy rounding limits only how
/// closely the period can be steered.
pub fn cold_ln_kappa_jacobi<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: ColdOptions<'_>,
) -> Result<JacobiRate, SiError> {
    if options.fluctuation == ColdFluctuation::DtnPanels {
        return Err(SiError::dtn(DtnRefusal::JacobiCurve));
    }
    refuse_interpolated(&options)?;
    if matches!(options.curvature, ColdCurvature::Secant(_)) {
        return Err(SiError::value(
            "the secant curvature schedule is cold_ln_kappa_with_curvature",
        ));
    }
    let d = check_system(system)?;
    if !(beta.is_finite() && beta > 0.0) {
        return Err(SiError::value("beta must be finite and positive"));
    }
    let k0 = native_cosines(options.minimum_cosines, d)?;
    let rotor = system_rotor(system)?;
    let Crossover {
        saddle,
        at,
        omega_b,
        lam_c,
    } = crossover(pes, system)?;
    let lam_target = rgsafemath_core::ln_certified(beta);
    if lam_target.partial_cmp(&lam_c) != Some(Ordering::Greater) {
        return Err(SiError::value(format!(
            "β {beta:.6e} is not below the crossover {:.6e}; the saddle is the only orbit",
            rgsafemath_core::exp_certified(lam_c)
        )));
    }
    pes.set_phase(Phase::Orbit);
    let tol = options.accuracy()?.share();
    let (
        curve,
        handoff_lams,
        rungs,
        rejected,
        march_doublings,
        energy_updates,
        newton,
        forces,
        hvps,
        steps,
        rotor,
    ) = {
        let mut machine = Machine {
            system,
            saddle: &saddle,
            preconditioner: ColdPreconditioner::Saddle,
            rotor,
            pes: &mut *pes,
            counter: CallCounter::default(),
            omega_b,
            newton_steps: 0,
            border_guess: None,
            newton: Vec::new(),
            last_krylov: KrylovTrace::exact_zero(),
            last_system_norm: 0.0,
            last_krylov_solver: None,
            solve_guess: None,
            secant: None,
            linear: super::Linear::default(),
            principal_axes: options.principal_axes,
            carry: options.curvature == super::ColdCurvature::Carried,
            reference: match options.curvature {
                super::ColdCurvature::Carried => crate::carried::NodalCurvature::at_saddle(
                    &saddle,
                    system.x_ts,
                    system.masses,
                    system.molecule,
                ),
                super::ColdCurvature::Surface
                | super::ColdCurvature::Products
                | super::ColdCurvature::Secant(_)
                | super::ColdCurvature::Interpolated => None,
            },
            stale: false,
            interpolation: None,
            shorten_overshoot: false,
            trace: None,
        };
        let (mut point, mut tangent) = crossover_start(
            &machine,
            &saddle.vectors[at],
            lam_c,
            k0,
            super::opening_map(&options)?,
        )?;
        let plan = MarchPlan {
            lam_target,
            grid_map: options.grid_map,
            slope_rung: options.slope_rung,
            accuracy: options.accuracy()?,
            stop: MarchStop::BeforeTerminal,
            residual_cap: f64::INFINITY,
        };
        let mut radius = RtrRadius::new(lam_target - lam_c);
        let mut quadratic: Option<f64> = None;
        let mut march_rungs = 0usize;
        let mut march_rejected = 0usize;
        let mut doublings_total = 0usize;
        let mut shift_before = (0, f64::INFINITY);
        let mut march_lams: Vec<f64> = Vec::new();
        // A terminal jump the fixed-energy corrector rejects goes back to the
        // continuation with the radius updated, as a rejected fixed-β
        // terminal jump does.
        let corrected = loop {
            let handoff = match march_to(&mut machine, point, tangent, radius, quadratic, plan)? {
                MarchEnd::Handoff(handoff) => handoff,
                MarchEnd::Done(_) => {
                    return Err(SiError::runtime(
                        "the Jacobi route corrected a fixed-beta terminal step",
                    ))
                }
            };
            march_rungs += handoff.rungs;
            march_rejected += handoff.rejected;
            doublings_total += handoff.doublings;
            march_lams.extend_from_slice(&handoff.rung_lams);
            let energy = branch_energy(&mut machine, &handoff)?;
            let (pred, local) = predict(&mut machine, &handoff, lam_target)?;
            match machine.solve_energy(pred, local, energy, plan.accuracy, &mut shift_before)? {
                EnergySolve::Solved(corrected, doublings) => {
                    doublings_total += doublings;
                    break *corrected;
                }
                EnergySolve::Rejected { actual, certified } => {
                    march_rejected += 1;
                    radius = handoff.radius;
                    radius.update(actual, certified, handoff.step.abs());
                    quadratic = handoff.quadratic;
                    point = handoff.point;
                    tangent = handoff.tangent;
                }
            }
        };
        let target = tol / (corrected.point.coeff.len() as f64).sqrt();
        let mut curve = curve_point(
            &mut machine,
            corrected,
            target,
            march_rungs,
            doublings_total,
        )?;
        let mut energy_updates = 0usize;
        loop {
            let mismatch = lam_target - curve.point.lam;
            let slope = (curve.orbit.action - curve.orbit.kinetic_integral).abs();
            let charge = slope * mismatch.abs();
            if !charge.is_finite() {
                return Err(SiError::runtime("the period mismatch charge is not finite"));
            }
            if charge <= curve.orbit.energy_rounding * curve.orbit.beta {
                break;
            }
            let dlam_de = curve.orbit.dbeta_denergy / curve.orbit.beta;
            let delta_e = mismatch / dlam_de;
            let mut start = curve.point.clone();
            let n = curve.dz_de.len() - 1;
            if start.k_count != curve.corrected.point.k_count {
                return Err(SiError::runtime(
                    "the energy tangent and the orbit have different bases",
                ));
            }
            let dc = machine.scaled(&curve.dz_de[..n], start.k_count);
            for (coeff, step) in start.coeff.iter_mut().zip(&dc) {
                *coeff += delta_e * step;
            }
            start.lam = lam_target;
            let start_local = machine.local(&start)?;
            let next_energy = curve.orbit.energy + delta_e;
            let (corrected, doublings) = match machine.solve_energy(
                start,
                start_local,
                next_energy,
                plan.accuracy,
                &mut shift_before,
            )? {
                EnergySolve::Solved(corrected, doublings) => (*corrected, doublings),
                EnergySolve::Rejected { .. } => break,
            };
            energy_updates += 1;
            let next_mismatch = (lam_target - corrected.point.lam).abs();
            if next_mismatch.partial_cmp(&mismatch.abs()) != Some(Ordering::Less) {
                break;
            }
            doublings_total += doublings;
            let target = tol / (corrected.point.coeff.len() as f64).sqrt();
            curve = curve_point(
                &mut machine,
                corrected,
                target,
                march_rungs,
                doublings_total,
            )?;
        }
        (
            curve,
            march_lams,
            march_rungs,
            march_rejected,
            doublings_total,
            energy_updates,
            machine.newton.clone(),
            machine.counter.gradient,
            machine.counter.hessian,
            machine.newton_steps,
            machine.rotor,
        )
    };
    let lam_mismatch = lam_target - curve.point.lam;
    let mut rung_lams = handoff_lams;
    rung_lams.push(curve.point.lam);
    let beta_orbit = curve.point.beta();
    let dbeta_denergy = curve.orbit.dbeta_denergy;
    let mut orbit_record = curve.orbit.clone();
    orbit_record.forces = forces;
    orbit_record.hvps = hvps;
    orbit_record.newton_steps = steps;
    let saddle_values = saddle.values.clone();
    let cold = ColdOrbit {
        saddle,
        rotor,
        point: curve.point,
        local: curve.corrected.local,
        residual_norm: curve.corrected.residual_norm,
        contraction_diagnostic: curve.corrected.contraction_diagnostic,
        forces,
        hvps,
        rungs,
        rejected,
        doublings: march_doublings,
        tangent_rejected: false,
        newton_steps: steps,
        newton,
        rung_lams,
        force_noise: None,
        measured_noise: None,
    };
    let at_orbit = finish(
        pes,
        FinishParams {
            system,
            orbit: &cold,
            beta: beta_orbit,
            tol,
            strict: options.certify.strict,
            limit: options.ln_kappa_target,
            principal_axes: options.principal_axes,
            sector_options: sector_det::SectorOptions::default(),
            symmetry: QuarterSymmetry::HalfPeriod,
            determinant: ColdDeterminant::UniformStormer,
            fluctuation: ColdFluctuation::Shooting,
            curvature: options.curvature,
            flow_gate: options.certify.jacobi_flow,
        },
    )?;
    let delta_beta = beta - beta_orbit;
    let action_transfer = (at_orbit.action - at_orbit.b_int) / beta_orbit * delta_beta;
    let legendre_term = 0.5 * delta_beta * delta_beta / dbeta_denergy.abs();
    let log_2sinh = saddle_log_2sinh(&saddle_values, beta)?;
    let term_drift = lam_mismatch.abs()
        * (at_orbit.log_det.abs() + at_orbit.phase.abs() + at_orbit.log_rot.abs());
    let log_kappa = at_orbit.log_kappa - at_orbit.log_2sinh + log_2sinh - action_transfer;
    if !(log_kappa.is_finite() && legendre_term.is_finite() && term_drift.is_finite()) {
        return Err(SiError::runtime("the Jacobi period transfer is not finite"));
    }
    let transfer = PeriodTransfer {
        beta_target: beta,
        lam_mismatch,
        log_kappa,
        action: at_orbit.action + action_transfer,
        log_2sinh,
        action_transfer,
        legendre_term,
        term_drift,
    };
    Ok(JacobiRate {
        at_orbit,
        orbit: orbit_record,
        transfer,
        energy_updates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doublewell::{coupled_masses, CoupledWell};

    /// The frame checks are `system_motion`'s: a periodic cell needs three
    /// coordinates per atom as a molecule does.
    #[test]
    fn the_jacobi_system_check_takes_the_frame_of_system_motion() {
        let masses = [1.0; 4];
        let x_ts = [0.0, 0.0, 0.0, 1.0];
        for (molecule, periodic) in [(false, true), (true, false), (true, true)] {
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts: 0.0,
                molecule,
                periodic,
            };
            assert!(check_system(&system).is_err(), "{molecule} {periodic}");
        }
        let anchored = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        assert_eq!(check_system(&anchored).ok(), Some(4));
        let unbounded = [0.0, 0.0, 0.0, f64::NAN];
        for (e_ts, x_ts) in [(f64::NAN, &x_ts), (0.0, &unbounded)] {
            let system = ColdSystem {
                masses: &masses,
                x_ts,
                e_ts,
                molecule: false,
                periodic: false,
            };
            assert!(check_system(&system).is_err(), "{e_ts} {x_ts:?}");
        }
    }

    /// `uᵀ ∇²W v = vᵀ ∇²W u` on the proton orbit at 150 K, to the rounding
    /// of the two dot products.
    #[test]
    fn the_bordered_jacobi_operator_is_symmetric() -> Result<(), SiError> {
        let masses = coupled_masses();
        let mut well = CoupledWell::new(1.0);
        let x_ts = vec![0.0, 0.0];
        let e_ts = well.evaluate(&x_ts, 1, 2, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let beta = 1.0 / (spectral::KB_DEFAULT * spectral::pre_codata_kelvin(150.0));
        let orbit = cold_orbit(
            &mut well,
            &system,
            beta,
            ColdOptions::default(),
            ColdPreconditioner::Saddle,
        )?;
        let mut machine = Machine {
            system: &system,
            saddle: &orbit.saddle,
            preconditioner: ColdPreconditioner::Saddle,
            rotor: None,
            pes: &mut well,
            counter: CallCounter::default(),
            omega_b: 1.0,
            newton_steps: 0,
            border_guess: None,
            newton: Vec::new(),
            last_krylov: KrylovTrace::exact_zero(),
            last_system_norm: 0.0,
            last_krylov_solver: None,
            solve_guess: None,
            secant: None,
            linear: super::Linear::default(),
            principal_axes: false,
            carry: false,
            reference: None,
            stale: false,
            interpolation: None,
            shorten_overshoot: false,
            trace: None,
        };
        let local = machine.local(&orbit.point)?;
        let energy = orbit_energy(&local, beta)?;
        let pre = machine.precond(&local, orbit.point.k_count)?;
        let corner = jacobi_corner(&local, beta, energy);
        let bordered = machine.bordered_jacobi(&local, &pre, orbit.point.k_count, corner)?;
        let n = local.rq.len() + 1;
        let u: Vec<f64> = (0..n)
            .map(|i| ((i * 5 + 1) % 7) as f64 / 7.0 - 0.5)
            .collect();
        let v: Vec<f64> = (0..n)
            .map(|i| ((i * 3 + 2) % 11) as f64 / 11.0 - 0.5)
            .collect();
        let hv = machine.jacobi_apply(&bordered, &v)?;
        let hu = machine.jacobi_apply(&bordered, &u)?;
        let uhv = vdot(&u, &hv);
        let vhu = vdot(&v, &hu);
        let gamma = rounding_gamma(local.grid.nodes() * (2 * machine.d() + 4))?;
        let rounding = gamma * (vnorm(&u) * vnorm(&hv) + vnorm(&v) * vnorm(&hu));
        assert!(
            (uhv - vhu).abs() <= rounding,
            "uHv {uhv:.17e} vHu {vhu:.17e} rounding {rounding:.3e}"
        );

        machine.jacobi_solve(&bordered, &u, 1.0e-8)?;
        assert_eq!(machine.last_krylov_solver, Some(KrylovSolver::Minres));
        assert!(machine.last_krylov.iterations > 0);
        machine.jacobi_solve(&bordered, &vec![0.0; n], 1.0e-8)?;
        assert_eq!(machine.last_krylov_solver, None);
        assert_eq!(machine.last_krylov.iterations, 0);
        Ok(())
    }

    /// Secant curvature is the cold schedule. The test builds that schedule
    /// beside the Jacobi march.
    #[test]
    fn jacobi_routes_refuse_the_secant_curvature_schedule() {
        let masses = [1.0, 1.0];
        let x_ts = [0.0, 0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let message = "the secant curvature schedule is cold_ln_kappa_with_curvature";
        let mut well = CoupledWell::new(1.0);
        let orbit_options = ColdOptions {
            curvature: ColdCurvature::Secant(NodalUpdate::Powell),
            ..ColdOptions::default()
        };
        match jacobi_orbit(&mut well, &system, -0.1, 10.0, orbit_options) {
            Err(SiError::Value(text)) => assert_eq!(text, message),
            other => panic!("jacobi_orbit accepted the secant schedule: {other:?}"),
        }
        let rate_options = ColdOptions {
            curvature: ColdCurvature::Secant(NodalUpdate::Powell),
            ..ColdOptions::default()
        };
        match cold_ln_kappa_jacobi(&mut well, &system, 10.0, rate_options) {
            Err(SiError::Value(text)) => assert_eq!(text, message),
            other => panic!("cold_ln_kappa_jacobi accepted the secant schedule: {other:?}"),
        }
    }
}
