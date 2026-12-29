//! Per-iteration Newton diagnostics.
//!
//! The records are filled from quantities the solvers already compute.
//! Nothing in here is read back by a corrector, so a consumer can report
//! convergence without changing the step.

/// Norm in which [`NewtonIterate::step_norm`] is measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepMetric {
    /// Cold corrector path metric.
    ///
    /// `‖δz‖² = ω_b Σ_a (δq_{0a}² + ½ Σ_{k≥1} δq_{ka}²) + δλ²`. This is
    /// `(1/β) ∫ m δx² dτ` of the unchirped basis, in units of `ℏ/ω_b`, so a
    /// coefficient step and a step in `ln β` are both dimensionless.
    ColdPath,
    /// Infinity norm of the coefficient step after the line-search fraction,
    /// `α ‖δc‖_∞`.
    CoefficientInfinity,
}

/// Where [`NewtonIterate::relative_residual`] came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearResidual {
    /// True `‖r‖ / ‖b‖`.
    ///
    /// One of four cases. The right-hand side was zero. On the cold
    /// corrector, the recycled start already met the forcing term and the
    /// Krylov method was not called, so `krylov_iterations` is zero. On the
    /// bordered cold corrector, a preconditioned or restarted solve accepted
    /// its correction on a recomputed `‖b − A y‖` of the system it was
    /// passed. On the temperature climb, the Euclidean ratio
    /// `‖b − H x‖₂ / ‖b‖₂` of the step that the solve returned, from the
    /// product the solve takes to certify it.
    True,
    /// GMRES Givens estimate `|g_{k+1}| / ‖b‖` of the system passed to GMRES.
    ///
    /// On the bordered cold corrector that system is the recycled residual,
    /// not a fresh product `‖b − Ax‖`. The estimate is the least-squares
    /// residual of the Arnoldi relation.
    GmresEstimate,
    /// MINRES Lanczos estimate `|φ̄| / ‖b‖` in the norm the solve scales.
    ///
    /// For a preconditioned solve this is `‖P^{-1/2} r‖ / ‖P^{-1/2} b‖`.
    /// It is not recomputed with another product.
    MinresEstimate,
    /// The Jacobian was factored. There is no Krylov residual:
    /// `krylov_iterations` is zero and `relative_residual` is zero.
    Factored,
}

/// One residual sample from a bordered GMRES run.
///
/// The fields are the [`BorderedIteration`](crate::BorderedIteration) the
/// corrector just produced, so a caller can report the Hessian-product count
/// and compare the relative residual with the stopping tolerance. `exact` is
/// true for the starting residual and for a flexible cycle's recomputed
/// `‖b − A y‖`. A plain GMRES step reports the Givens estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GmresSample {
    /// Bordered runs before this one in the orbit solve.
    pub solve: usize,
    /// Corrector that owns this linear solve.
    pub corrector: usize,
    /// Newton step inside that corrector.
    pub newton_step: usize,
    /// Arnoldi steps so far. Zero is the residual before the first product.
    pub iteration: usize,
    /// Absolute residual in the norm the stopping test reads.
    pub residual: f64,
    /// `residual` was recomputed from the operator, not a Givens estimate.
    pub exact: bool,
    /// `residual / ‖b‖`.
    pub relative: f64,
    /// The relative residual this run stops at.
    pub tolerance: f64,
    /// Orbit Hessian products of the solve so far, all corrector work included.
    pub hvps: u64,
}

/// A streaming event from a cold Newton solve.
///
/// GMRES samples are delivered as the bordered run produces them. Newton
/// records follow, in the order the corrector scored them.
#[derive(Clone, Debug, PartialEq)]
pub enum ColdNewtonTelemetry {
    Gmres(GmresSample),
    Newton(NewtonIterate),
}

/// Krylov method that solved the linear system of one Newton step.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KrylovSolver {
    /// Full GMRES. The bordered cold continuation step uses it when its
    /// [`BorderedSolver`](crate::bordered::BorderedSolver) sets neither a
    /// preconditioner nor a restart.
    Gmres,
    /// MINRES on a symmetric operator. The fixed-β cold step, the coupled
    /// well Newton, and the temperature climb's Newton–Krylov use it.
    Minres,
    /// Flexible GMRES from `rgmin`, right preconditioned and optionally
    /// restarted. The bordered cold continuation step uses it when its
    /// [`BorderedSolver`](crate::bordered::BorderedSolver) sets a
    /// preconditioner or a restart. Its residual is recomputed as
    /// `‖b − A y‖`, so the step reports [`LinearResidual::True`].
    Fgmres,
}

/// One Newton iteration.
///
/// `iteration` is the zero-based index inside the Newton solve that took
/// the step. A later cosine doubling starts a new solve, and each call of
/// the cold corrector is its own solve, so the index restarts at zero in
/// both places. Records from successive solves are concatenated in the
/// order taken. Inside one solve the index counts every accepted and
/// rejected step.
///
/// The last stage of a strict cold solve takes further corrections with one
/// Jacobian, and a search with interpolated Hessians takes some that settle the
/// distance between the jumps. Each of them that moved the orbit has a record too.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NewtonIterate {
    /// Zero-based index of this step inside the Newton solve that took it.
    ///
    /// A cosine doubling starts a new solve, and each call of the cold
    /// corrector is its own solve. The index restarts at zero in both cases.
    pub iteration: usize,
    /// Nonlinear residual after the step, in the norm the convergence test uses.
    ///
    /// The cold corrector stores `‖P_rigid M^{-1/2} R‖_∞`. The cosine Newton
    /// and the coupled-well Newton store `max |(P R)_{ka}| / sqrt(m_a)`.
    pub residual_norm: f64,
    /// Length of the correction in [`NewtonIterate::step_metric`].
    pub step_norm: f64,
    /// Metric of [`NewtonIterate::step_norm`].
    pub step_metric: StepMetric,
    /// Iterations of the linear solve on this step.
    ///
    /// This is the GMRES count when [`NewtonIterate::linear_residual`] is
    /// [`LinearResidual::GmresEstimate`] and the MINRES count when it is
    /// [`LinearResidual::MinresEstimate`]. A factorisation, a zero
    /// right-hand side, or a recycled residual that already met the forcing
    /// term reports zero.
    pub krylov_iterations: usize,
    /// Final relative residual of the linear solve. See [`NewtonIterate::linear_residual`]
    /// for whether it is a true residual or an estimate, and which solver
    /// produced it.
    ///
    /// This field keeps its original `f64` type, so it reads zero where there
    /// is no ratio to report: a factored Jacobian and a zero right-hand side.
    /// [`NewtonIterate::krylov_final_relative_residual`] reports `None` there.
    pub relative_residual: f64,
    /// How [`NewtonIterate::relative_residual`] was obtained.
    pub linear_residual: LinearResidual,
    /// Last line-search fraction tried on this iteration, in `(0, 1]`.
    ///
    /// The fraction is the last one tried, whether or not the step was
    /// kept. [`accepted`](NewtonIterate::accepted) says which. `None` when
    /// the corrector takes the full Newton correction and does not search.
    pub line_search: Option<f64>,
    /// Trust-region radius in force when the step was scored.
    ///
    /// For the cold corrector this is `rgmin`'s reference radius `Δ` before
    /// the step's ratio updates it. `None` when the iteration has no trust region.
    pub trust_radius: Option<f64>,
    /// The iteration kept the step.
    pub accepted: bool,
    /// Nonlinear residual bar this step was scored against.
    pub tolerance: f64,
    /// Euclidean norm of the coefficient correction in the units of the
    /// coefficients themselves, `‖α δc‖₂`, with `α` the line-search fraction
    /// of the step as scored (one when no search ran).
    ///
    /// The coefficients are the cartesian cosine coefficients of the orbit
    /// (the coefficients of the chirped basis for the cold corrector), so
    /// this has the length unit of the potential's coordinates. A continuation
    /// step in `ln β` is not part of it.
    pub state_step_norm: f64,
    /// Euclidean norm of the mass-weighted coefficient correction,
    /// `‖α M^{1/2} δc‖₂`, the unknown the temperature climb and the cold
    /// corrector's Krylov solves work in. It is a trust-region length where
    /// the corrector keeps one. Same `α` and exclusions as
    /// [`NewtonIterate::state_step_norm`].
    pub weighted_step_norm: f64,
    /// Which Krylov method ran during this iteration. `None` when no Krylov
    /// method ran: a factored Jacobian, a zero right-hand side, or a
    /// cold-corrector step whose recycled start already met the forcing
    /// term so that no Krylov iteration was taken.
    ///
    /// The temperature climb compares a Newton direction with a Cauchy
    /// direction. If it accepts the Cauchy direction, this still names the
    /// Krylov method that produced the attempted Newton direction; the step
    /// norm fields describe the direction that was actually scored.
    pub krylov_solver: Option<KrylovSolver>,
    /// Final relative residual `‖b − A x‖ / ‖b‖` of the Krylov solve attempted
    /// in this iteration, for the system `b` that the Newton step posed.
    ///
    /// `None` when no Krylov solve ran (a factored Jacobian, or a recycled
    /// start that settled the step without one) or when the
    /// right-hand side was exactly zero so the operator was never applied
    /// and the ratio is undefined. It is never zero as a stand-in for either.
    /// [`NewtonIterate::linear_residual`] says whether the value is a true
    /// residual or a solver estimate, and in which norm. A start recycled
    /// from the previous step is part of `x`, so the residual is relative to
    /// the original right-hand side and not to the recycled remainder.
    pub krylov_final_relative_residual: Option<f64>,
}

impl NewtonIterate {
    /// The nonlinear residual after this step, in the norm the corrector
    /// tests convergence with. Same value as [`NewtonIterate::residual_norm`].
    pub fn solver_residual_norm(&self) -> f64 {
        self.residual_norm
    }

    /// The correction length in the corrector's own metric
    /// ([`NewtonIterate::step_metric`]). Same value as [`NewtonIterate::step_norm`].
    pub fn solver_step_norm(&self) -> f64 {
        self.step_norm
    }

    /// Final relative residual of the linear solve when that solve was GMRES,
    /// full or flexible.
    ///
    /// `None` on a factored step, on a zero right-hand side, and on a step
    /// whose Krylov method was MINRES. Read
    /// [`NewtonIterate::krylov_final_relative_residual`] with
    /// [`NewtonIterate::krylov_solver`] to log MINRES solves too.
    pub fn gmres_final_relative_residual(&self) -> Option<f64> {
        match self.krylov_solver {
            Some(KrylovSolver::Gmres | KrylovSolver::Fgmres) => self.krylov_final_relative_residual,
            _ => None,
        }
    }
}

/// Per-step columns of a Newton history, in the order the steps were taken.
pub trait NewtonHistory {
    /// [`NewtonIterate::residual_norm`] of every step.
    fn solver_residual_norms(&self) -> Vec<f64>;
    /// [`NewtonIterate::step_norm`] of every step.
    fn solver_step_norms(&self) -> Vec<f64>;
    /// [`NewtonIterate::state_step_norm`] of every step.
    fn state_step_norms(&self) -> Vec<f64>;
    /// [`NewtonIterate::krylov_final_relative_residual`] of every step.
    fn krylov_final_relative_residuals(&self) -> Vec<Option<f64>>;
    /// [`NewtonIterate::gmres_final_relative_residual`] of every step.
    fn gmres_final_relative_residuals(&self) -> Vec<Option<f64>>;
}

impl NewtonHistory for [NewtonIterate] {
    fn solver_residual_norms(&self) -> Vec<f64> {
        self.iter()
            .map(NewtonIterate::solver_residual_norm)
            .collect()
    }

    fn solver_step_norms(&self) -> Vec<f64> {
        self.iter().map(NewtonIterate::solver_step_norm).collect()
    }

    fn state_step_norms(&self) -> Vec<f64> {
        self.iter().map(|step| step.state_step_norm).collect()
    }

    fn krylov_final_relative_residuals(&self) -> Vec<Option<f64>> {
        self.iter()
            .map(|step| step.krylov_final_relative_residual)
            .collect()
    }

    fn gmres_final_relative_residuals(&self) -> Vec<Option<f64>> {
        self.iter()
            .map(NewtonIterate::gmres_final_relative_residual)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(
        iteration: usize,
        solver: Option<KrylovSolver>,
        relative: Option<f64>,
        legacy: f64,
    ) -> NewtonIterate {
        let linear_residual = match (solver, relative) {
            (Some(KrylovSolver::Gmres), Some(_)) => LinearResidual::GmresEstimate,
            (Some(KrylovSolver::Minres), Some(_)) => LinearResidual::MinresEstimate,
            (Some(KrylovSolver::Fgmres), Some(_)) | (Some(_), None) => LinearResidual::True,
            (None, _) => LinearResidual::Factored,
        };
        NewtonIterate {
            iteration,
            residual_norm: 1.0 / (iteration + 1) as f64,
            step_norm: 0.5,
            step_metric: StepMetric::CoefficientInfinity,
            krylov_iterations: usize::from(relative.is_some()),
            relative_residual: legacy,
            linear_residual,
            line_search: None,
            trust_radius: None,
            accepted: true,
            tolerance: 1e-8,
            state_step_norm: 0.75,
            weighted_step_norm: 1.25,
            krylov_solver: solver,
            krylov_final_relative_residual: relative,
        }
    }

    #[test]
    fn gmres_accessor_is_none_unless_the_solver_was_gmres() {
        let gmres = record(0, Some(KrylovSolver::Gmres), Some(1e-3), 1e-3);
        let minres = record(1, Some(KrylovSolver::Minres), Some(2e-3), 2e-3);
        let factored = record(2, None, None, 0.0);
        let flexible = record(3, Some(KrylovSolver::Fgmres), Some(4e-3), 4e-3);
        assert_eq!(flexible.gmres_final_relative_residual(), Some(4e-3));
        assert_eq!(gmres.gmres_final_relative_residual(), Some(1e-3));
        assert_eq!(minres.gmres_final_relative_residual(), None);
        assert_eq!(minres.krylov_final_relative_residual, Some(2e-3));
        assert_eq!(factored.gmres_final_relative_residual(), None);
        assert_eq!(factored.krylov_final_relative_residual, None);
    }

    #[test]
    fn history_columns_follow_the_steps_in_order() {
        let steps = vec![
            record(0, Some(KrylovSolver::Gmres), Some(1e-3), 1e-3),
            record(1, Some(KrylovSolver::Minres), Some(2e-3), 2e-3),
            record(2, None, None, 0.0),
        ];
        assert_eq!(steps.solver_residual_norms(), vec![1.0, 0.5, 1.0 / 3.0]);
        assert_eq!(steps.solver_step_norms(), vec![0.5; 3]);
        assert_eq!(steps.state_step_norms(), vec![0.75; 3]);
        assert_eq!(
            steps.krylov_final_relative_residuals(),
            vec![Some(1e-3), Some(2e-3), None]
        );
        assert_eq!(
            steps.gmres_final_relative_residuals(),
            vec![Some(1e-3), None, None]
        );
        let empty: Vec<NewtonIterate> = Vec::new();
        assert!(empty.solver_residual_norms().is_empty());
    }
}
