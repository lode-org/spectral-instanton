//! Minima and the temperature climb.
//!
//! A minimum is L-BFGS on the rigid quotient, with eOn's Cartesian cap.
//! The instanton is index 1, so L-BFGS on the action collapses it, and the
//! default per-atom cap is a Cartesian length that clears the pair list
//! when it is applied to Fourier coefficients. The climb works in
//! mass-weighted coefficients `y = sqrt(m) c`, where the gradient is the
//! residual the manuscript stops on. The production step is MINRES on the
//! action product, `H δ = -g`, and the step stays inside the trust radius.
//! The fluctuation rate is the Matsubara ratio to the free ring.
//! The cold seed is the saddle's unstable mode from Lanczos on jet products.
//! A colder period follows the analytic derivative of the residual in β.
//! Doubling the cosine count prolongs the settled coefficients.

use std::cell::Cell;
use std::sync::Mutex;

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, ArrayView1};
use rgmin::{
    Accept, Control, HessianObjective, HessianVector, LbfgsStep, ManifoldKind, Method, QnStep,
    Report, Solver, StopNorm,
};

use crate::error::SiError;
use crate::forcegate::RgpotGate;
use crate::galerkin::{self, dealias_m, KrylovTrace, ORBIT_STEPS};
use crate::hill::action_tolerance;
use crate::newton::{KrylovSolver, LinearResidual, NewtonIterate, StepMetric};
use crate::orbit::COSINE_LIMIT;
use crate::spectral;

fn with_slice<R>(x: ArrayView1<f64>, f: impl FnOnce(&[f64]) -> R) -> R {
    match x.as_slice() {
        Some(slice) => f(slice),
        None => f(&x.to_vec()),
    }
}

fn with_two_slices<R>(
    x: ArrayView1<f64>,
    v: ArrayView1<f64>,
    f: impl FnOnce(&[f64], &[f64]) -> R,
) -> R {
    match (x.as_slice(), v.as_slice()) {
        (Some(xs), Some(vs)) => f(xs, vs),
        _ => {
            let owned_x = x
                .as_slice()
                .map(|s| s.to_vec())
                .unwrap_or_else(|| x.to_vec());
            let owned_v = v
                .as_slice()
                .map(|s| s.to_vec())
                .unwrap_or_else(|| v.to_vec());
            f(&owned_x, &owned_v)
        }
    }
}

fn sup_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut peak = 0.0_f64;
    for value in values {
        let a = value.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > peak {
            peak = a;
        }
    }
    peak
}

fn poisoned_mutex() -> SiError {
    SiError::runtime("poisoned mutex while evaluating the climb objective")
}

fn latch_error(slot: &Mutex<Option<SiError>>, error: SiError) {
    if let Ok(mut guard) = slot.lock() {
        if guard.is_none() {
            *guard = Some(error);
        }
    }
}

fn finite_norm(value: f64, name: &'static str) -> Result<f64, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SiError::NonFinite {
            quantity: name.into(),
        })
    }
}

/// Linear solves attempted during one Newton iteration. Read by the Newton
/// record and by nothing else, so it cannot change a step. The iteration may
/// ultimately accept its Cauchy direction; in that case these fields still
/// describe the Krylov Newton direction that was computed and compared.
#[derive(Default)]
struct LinearLog {
    iterations: Cell<usize>,
    last: Cell<Option<KrylovTrace>>,
    /// Krylov method of the last solve that took an iteration. A zero
    /// right-hand side takes none.
    solver: Cell<Option<KrylovSolver>>,
    /// `‖rhs − H x‖₂ / ‖rhs‖₂` measured on the step the solve returned. The
    /// product that measures it is taken by the solve whether or not it is logged.
    measured: Cell<Option<f64>>,
}

impl LinearLog {
    fn reset(&self) {
        self.iterations.set(0);
        self.last.set(None);
        self.solver.set(None);
        self.measured.set(None);
    }

    fn note(&self, trace: KrylovTrace, solver: KrylovSolver) {
        self.iterations
            .set(self.iterations.get() + trace.iterations);
        self.last.set(Some(trace));
        if trace.iterations > 0 {
            self.solver.set(Some(solver));
        }
    }

    /// Linear-solve fields of a Newton record.
    fn fields(&self) -> Result<LinearFields, SiError> {
        let iterations = self.iterations.get();
        let solver = self.solver.get();
        if let Some(measured) = self.measured.get() {
            return Ok(LinearFields {
                iterations,
                residual: LinearResidual::True,
                relative: measured,
                krylov_final: Some(measured),
                solver,
            });
        }
        let trace = self
            .last
            .get()
            .ok_or_else(|| SiError::runtime("a Newton step ran no linear solve"))?;
        let residual = match (solver, trace.estimated) {
            (Some(KrylovSolver::Minres), true) => LinearResidual::MinresEstimate,
            (Some(KrylovSolver::Gmres), true) => LinearResidual::GmresEstimate,
            _ => LinearResidual::True,
        };
        Ok(LinearFields {
            iterations,
            residual,
            relative: trace.relative(),
            krylov_final: solver.and_then(|_| trace.relative_checked()),
            solver,
        })
    }
}

/// The linear-solve columns of one Newton record.
struct LinearFields {
    iterations: usize,
    residual: LinearResidual,
    relative: f64,
    krylov_final: Option<f64>,
    solver: Option<KrylovSolver>,
}

fn latched_error(slot: &Mutex<Option<SiError>>) -> Result<(), SiError> {
    let guard = slot.lock().map_err(|_| poisoned_mutex())?;
    if let Some(error) = guard.as_ref() {
        return Err(error.clone());
    }
    Ok(())
}

fn residual_exceeds_tolerance(grad_norm: f64, tol: f64) -> bool {
    !grad_norm.is_finite() || grad_norm > tol
}

/// `α ‖δc‖_∞`, `α ‖δc‖₂` and `α ‖M^{1/2} δc‖₂` of a mass-weighted
/// correction `delta = M^{1/2} δc`, with `α` the fraction already in `delta`
/// when `fraction` is one.
///
/// A non-finite coefficient, or a norm that overflows, is refused with
/// [`SiError::NonFinite`]: a step whose size is not a number must not be
/// recorded as taken.
fn weighted_step_norms(
    delta: &[f64],
    masses: &[f64],
    fraction: f64,
) -> Result<(f64, f64, f64), SiError> {
    let d = masses.len();
    let mut peak = 0.0_f64;
    let mut plain = 0.0_f64;
    let mut weighted = 0.0_f64;
    for (index, component) in delta.iter().enumerate() {
        let coefficient = component / masses[index % d].sqrt();
        let magnitude = coefficient.abs();
        if !magnitude.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a Newton step coefficient"),
            });
        }
        peak = peak.max(magnitude);
        plain += coefficient * coefficient;
        weighted += component * component;
    }
    let scale = fraction.abs();
    let peak = scale * peak;
    let plain = scale * plain.sqrt();
    let weighted = scale * weighted.sqrt();
    for (value, quantity) in [
        (peak, "the Newton step infinity norm"),
        (plain, "the Newton step Euclidean norm"),
        (weighted, "the Newton step mass-weighted norm"),
    ] {
        if !value.is_finite() {
            return Err(SiError::NonFinite {
                quantity: quantity.into(),
            });
        }
    }
    Ok((peak, plain, weighted))
}

/// One rgmin session. `builds` stays at 1 until the dimension changes.
pub struct WarmSession {
    solver: Solver,
    builds: usize,
    control: Control,
    /// Rational-function step. Two-loop L-BFGS minimises the action and
    /// the instanton, which is index 1, collapses.
    saddle: bool,
}

impl WarmSession {
    /// L-BFGS with the crate default of ten pairs. A free nonlinear molecule
    /// uses the rigid quotient. A coordinate count divisible by three does not.
    pub fn minimum(dim: usize, motion: crate::spectral::ExternalMotion) -> Result<Self, SiError> {
        let mut control = Control::default();
        // eOn's Cartesian cap. An uncapped first step leaves the CBE domain.
        control.maxmove = Some(rgmin::EON_MAX_MOVE);
        let mut solver = Solver::new(Method::lbfgs(), control.clone(), dim);
        let atoms = crate::spectral::frame_atoms(motion, dim)?;
        let modes = crate::spectral::rigid_modes(motion, atoms);
        if modes.translations == 3 && modes.rotations == 3 {
            solver.set_manifold(ManifoldKind::RigidQuotient);
        }
        Ok(Self {
            solver,
            builds: 1,
            control,
            saddle: false,
        })
    }

    /// Placeholder session for one coefficient dimension. The orbit step
    /// is not this solver: two-loop L-BFGS minimises and the eOn cap would
    /// clear its pairs. The stop stored here is the
    /// manuscript residual, in the infinity norm.
    pub fn coefficients(dim: usize, beta: f64, k_count: usize) -> Result<Self, SiError> {
        let mut control = Control::default();
        control.gtol = action_tolerance();
        control.stop_norm = StopNorm::Inf;
        // The eOn per-atom cap is a Cartesian length and clears the pairs
        // when a coefficient step exceeds it. The Euclidean ceiling is the
        // Newton session's initial trust radius, in mass-weighted
        // coordinates. `set_maxmove` stores nothing for a non-positive
        // length, which would leave that Cartesian cap in place.
        control.maxmove = Some(f64::MAX);
        let mut solver = Solver::new(Method::lbfgs(), control.clone(), dim);
        solver.set_qn_step(QnStep::Rfo);
        solver
            .set_lbfgs_step(LbfgsStep::Wolfe)
            .map_err(|err| SiError::runtime(format!("rgmin L-BFGS step: {err}")))?;
        // Energy acceptance refuses the uphill part of a saddle step.
        solver.set_accept(Accept::None);
        solver.set_maxmove(f64::MAX);
        solver.set_stop_norm(StopNorm::Inf);
        let _ = (beta, k_count);
        Ok(Self {
            solver,
            builds: 1,
            control,
            saddle: true,
        })
    }

    /// Keep the pairs and replace only the kinetic scale. A new period
    /// changes the highest cosine's curvature; the dimension does not.
    pub fn retune(&mut self, beta: f64, k_count: usize) -> Result<(), SiError> {
        let _ = (beta, k_count);
        Ok(())
    }

    pub fn builds(&self) -> usize {
        self.builds
    }

    fn step_value<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        climb: bool,
    ) -> Result<Report, SiError>
    where
        O: HessianObjective + HessianVector,
    {
        let report = if self.saddle {
            self.solver.step_hess(obj, x)
        } else if climb {
            self.solver.step_hvp(obj, x)
        } else {
            self.solver.step(obj, x)
        };
        report.map_err(|err| SiError::runtime(format!("rgmin: {err}")))
    }

    fn until<O>(&mut self, obj: &O, x: &mut Array1<f64>, climb: bool) -> Result<Report, SiError>
    where
        O: HessianObjective + HessianVector,
    {
        let mut last = None;
        let mut converged = false;
        for _ in 0..COSINE_LIMIT {
            let report = self.step_value(obj, x, climb)?;
            converged = report.grad_norm.is_finite() && report.grad_norm <= self.control.gtol;
            last = Some(report);
            if converged {
                break;
            }
        }
        let report = last.ok_or_else(|| SiError::runtime("rgmin took no step"))?;
        if !report.grad_norm.is_finite() {
            return Err(SiError::runtime(
                "rgmin returned a non-finite gradient norm",
            ));
        }
        if !converged {
            return Err(SiError::optimizer_not_converged(
                report.grad_norm,
                self.control.gtol,
            ));
        }
        Ok(report)
    }
}

struct BoundObjective<F> {
    gate: Mutex<RgpotGate<F>>,
    error: Mutex<Option<SiError>>,
    n_dof: usize,
    bounds: Bounds<f64>,
}

impl<F> BoundObjective<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn new(gate: RgpotGate<F>, n_dof: usize) -> Self {
        Self {
            gate: Mutex::new(gate),
            error: Mutex::new(None),
            n_dof,
            bounds: open_bounds(n_dof),
        }
    }

    fn into_gate(self) -> Result<RgpotGate<F>, SiError> {
        latched_error(&self.error)?;
        self.gate.into_inner().map_err(|_| poisoned_mutex())
    }
}

impl<F> Objective<f64> for BoundObjective<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn dim(&self) -> usize {
        self.n_dof
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        with_slice(x, |xs| {
            let mut gate = match self.gate.lock() {
                Ok(gate) => gate,
                Err(_) => {
                    latch_error(&self.error, poisoned_mutex());
                    return f64::NAN;
                }
            };
            match gate.one(xs) {
                Ok((energy, _)) => energy,
                Err(error) => {
                    latch_error(&self.error, error);
                    f64::NAN
                }
            }
        })
    }
}

impl<F> Gradient<f64> for BoundObjective<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        with_slice(x, |xs| {
            let mut gate = match self.gate.lock() {
                Ok(gate) => gate,
                Err(_) => {
                    latch_error(&self.error, poisoned_mutex());
                    return Array1::from_elem(self.n_dof, f64::NAN);
                }
            };
            match gate.one(xs) {
                Ok((_, gradient)) => Array1::from_vec(gradient),
                Err(error) => {
                    latch_error(&self.error, error);
                    Array1::from_elem(self.n_dof, f64::NAN)
                }
            }
        })
    }

    fn dim(&self) -> usize {
        self.n_dof
    }
}

impl<F> DifferentiableObjective<f64> for BoundObjective<F> where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send
{
}

impl<F> HessianObjective for BoundObjective<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn hessian(&self, x: ArrayView1<f64>) -> ndarray::Array2<f64> {
        columns_of(self, x)
    }
}

impl<F> HessianVector for BoundObjective<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn hessian_vector(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        with_two_slices(x, v, |xs, dir| {
            let mut gate = match self.gate.lock() {
                Ok(gate) => gate,
                Err(_) => {
                    latch_error(&self.error, poisoned_mutex());
                    return Array1::from_elem(self.n_dof, f64::NAN);
                }
            };
            match gate.hvp(xs, dir) {
                Ok(product) => Array1::from_vec(product),
                Err(error) => {
                    latch_error(&self.error, error);
                    Array1::from_elem(self.n_dof, f64::NAN)
                }
            }
        })
    }
}

/// L-BFGS on one geometry. Later calls see the geometries already evaluated.
pub fn relax_minimum<F>(
    gate: RgpotGate<F>,
    x0: &[f64],
    motion: crate::spectral::ExternalMotion,
) -> Result<(RgpotGate<F>, Vec<f64>, Report, usize), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let obj = BoundObjective::new(gate, x0.len());
    let mut session = WarmSession::minimum(x0.len(), motion)?;
    let mut x = Array1::from_vec(x0.to_vec());
    let report = session.until(&obj, &mut x, false);
    latched_error(&obj.error)?;
    let report = report?;
    Ok((obj.into_gate()?, x.to_vec(), report, session.builds()))
}

fn open_bounds(dim: usize) -> Bounds<f64> {
    let span = f64::MAX.sqrt();
    Bounds::new(
        Array1::from_elem(dim, -span),
        Array1::from_elem(dim, span),
        0.0,
    )
}

fn to_physical(y: &[f64], masses: &[f64]) -> Vec<f64> {
    let d = masses.len();
    y.iter()
        .enumerate()
        .map(|(i, value)| value / masses[i % d].sqrt())
        .collect()
}

fn to_weighted(c: &[f64], masses: &[f64]) -> Vec<f64> {
    let d = masses.len();
    c.iter()
        .enumerate()
        .map(|(i, value)| value * masses[i % d].sqrt())
        .collect()
}

fn scale_by_mass(residual: &[f64], masses: &[f64]) -> Vec<f64> {
    let d = masses.len();
    residual
        .iter()
        .enumerate()
        .map(|(i, value)| value / masses[i % d].sqrt())
        .collect()
}

struct ActionObjective<'a, F> {
    gate: &'a Mutex<RgpotGate<F>>,
    error: &'a Mutex<Option<SiError>>,
    k_count: usize,
    n_dof: usize,
    beta: f64,
    masses: &'a [f64],
    motion: crate::spectral::ExternalMotion,
    rigid: bool,
    e_ref: f64,
    bounds: Bounds<f64>,
}

impl<'a, F> ActionObjective<'a, F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn checked_action_value(&self, y: &[f64]) -> Result<f64, SiError> {
        let coeff = to_physical(y, self.masses);
        let m = dealias_m(self.k_count);
        let mut gate = self.gate.lock().map_err(|_| poisoned_mutex())?;
        let mut counter = crate::counter::CallCounter::default();
        let (kinetic, _) =
            spectral::kinetic_integrals(&coeff, self.k_count, self.n_dof, self.beta, self.masses);
        let potential = galerkin::potential_integral(
            &coeff,
            self.k_count,
            self.beta,
            &mut *gate,
            &mut counter,
            self.e_ref,
            m,
        )?;
        Ok(kinetic + potential)
    }
}

impl<'a, F> Objective<f64> for ActionObjective<'a, F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn dim(&self) -> usize {
        self.k_count * self.n_dof
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        with_slice(x, |y| match self.checked_action_value(y) {
            Ok(value) => value,
            Err(error) => {
                latch_error(self.error, error);
                f64::NAN
            }
        })
    }
}

impl<'a, F> Gradient<f64> for ActionObjective<'a, F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let n = self.k_count * self.n_dof;
        with_slice(x, |y| {
            let coeff = to_physical(y, self.masses);
            match projected_state(self, &coeff) {
                Ok((residual_y, _)) => Array1::from_vec(residual_y),
                Err(error) => {
                    latch_error(self.error, error);
                    Array1::from_elem(n, f64::NAN)
                }
            }
        })
    }

    fn dim(&self) -> usize {
        self.k_count * self.n_dof
    }
}

impl<'a, F> DifferentiableObjective<f64> for ActionObjective<'a, F> where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send
{
}

impl<'a, F> HessianObjective for ActionObjective<'a, F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn hessian(&self, x: ArrayView1<f64>) -> ndarray::Array2<f64> {
        with_slice(x, |y| {
            let n = self.k_count * self.n_dof;
            let nan = || ndarray::Array2::from_elem((n, n), f64::NAN);
            let coeff = to_physical(y, self.masses);
            let m = dealias_m(self.k_count);
            let mut gate = match self.gate.lock() {
                Ok(gate) => gate,
                Err(_) => {
                    latch_error(self.error, poisoned_mutex());
                    return nan();
                }
            };
            let mut counter = crate::counter::CallCounter::default();
            let got = match galerkin::galerkin_cc(
                &coeff,
                self.k_count,
                self.beta,
                self.masses,
                &mut *gate,
                &mut counter,
                true,
                m,
            ) {
                Ok(got) => got,
                Err(error) => {
                    latch_error(self.error, error);
                    return nan();
                }
            };
            drop(gate);
            let Some(jac) = got.jac else {
                return nan();
            };
            let mut hess = ndarray::Array2::zeros((n, n));
            for i in 0..n {
                let si = self.masses[i % self.n_dof].sqrt();
                for j in 0..n {
                    let sj = self.masses[j % self.n_dof].sqrt();
                    hess[(i, j)] = jac[i * n + j] / (si * sj);
                }
            }
            if let Ok((q, rank)) = rigid_metric(
                &coeff,
                self.k_count,
                self.beta,
                self.masses,
                self.motion,
                self.rigid,
            ) {
                // Translations and rotations are bordered out of the Newton
                // system. A unit penalty keeps them from being the mode RFO climbs.
                pin_subspace(&mut hess, &q, rank);
            }
            hess
        })
    }
}

fn columns_of<O: HessianVector>(obj: &O, x: ArrayView1<f64>) -> ndarray::Array2<f64> {
    let n = x.len();
    let mut hess = ndarray::Array2::zeros((n, n));
    for column in 0..n {
        let mut direction = Array1::zeros(n);
        direction[column] = 1.0;
        let image = obj.hessian_vector(x, direction.view());
        for row in 0..n {
            hess[(row, column)] = image[row];
        }
    }
    for row in 0..n {
        for column in (row + 1)..n {
            let mean = 0.5 * (hess[(row, column)] + hess[(column, row)]);
            hess[(row, column)] = mean;
            hess[(column, row)] = mean;
        }
    }
    hess
}

impl<'a, F> HessianVector for ActionObjective<'a, F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn hessian_vector(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        let n = self.k_count * self.n_dof;
        with_two_slices(x, v, |y, direction| {
            let coeff = to_physical(y, self.masses);
            let step = to_physical(direction, self.masses);
            match action_product(self, &coeff, &step) {
                Ok(product) => Array1::from_vec(scale_by_mass(&product, self.masses)),
                Err(error) => {
                    latch_error(self.error, error);
                    Array1::from_elem(n, f64::NAN)
                }
            }
        })
    }
}

fn action_product<F>(
    obj: &ActionObjective<'_, F>,
    coeff: &[f64],
    direction: &[f64],
) -> Result<Vec<f64>, SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let k = obj.k_count;
    let d = obj.n_dof;
    let m = dealias_m(k);
    let (theta, _, weights) = galerkin::cc_grid(m, obj.beta)?;
    let path = crate::dct::cc_synthesize(coeff, k, d, m)?;
    let delta = crate::dct::cc_synthesize(direction, k, d, m)?;
    let n = theta.len();
    let mut acted = vec![0.0; n * d];
    let mut gate = obj.gate.lock().map_err(|_| poisoned_mutex())?;
    for node in 0..n {
        let product = gate.hvp(
            &path[node * d..(node + 1) * d],
            &delta[node * d..(node + 1) * d],
        )?;
        acted[node * d..(node + 1) * d].copy_from_slice(&product);
    }
    drop(gate);
    let mut out = galerkin::project_force(&acted, &theta, &weights, k, d);
    let omega = 2.0 * std::f64::consts::PI / obj.beta;
    for mode in 1..k {
        let scale = (omega * mode as f64).powi(2) * (obj.beta / 2.0);
        for atom in 0..d {
            let index = mode * d + atom;
            out[index] += obj.masses[atom] * scale * direction[index];
        }
    }
    Ok(out)
}

/// Where one temperature's force evaluations went.
///
/// Newton residual evaluations, action-Jacobian rebuilds, and Cauchy
/// shortenings are disjoint. Cold, continued, and lifted forces are the
/// same evaluations grouped by the seed: a fresh bracket, a warmer orbit
/// carried at the same cosine count, or that orbit interpolated onto more
/// cosines.
#[derive(Clone, Debug, Default)]
pub struct OrbitSplit {
    pub newton_steps: u64,
    pub newton_forces: u64,
    pub rebuilds: u64,
    pub rebuild_forces: u64,
    pub cauchy_steps: u64,
    pub cauchy_forces: u64,
    pub products: u64,
    pub product_forces: u64,
    pub cold_forces: u64,
    pub continued_forces: u64,
    pub lifted_forces: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Seed {
    Cold,
    Continued,
    Lifted,
}

/// Which orbit step is used. Newton–Krylov is the production step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OrbitMethod {
    Krylov,
    Newton,
}

#[derive(Clone)]
pub struct OrbitCheckpoint {
    k: usize,
    coeff: Vec<f64>,
    protected: Vec<f64>,
    seed: Seed,
    beta_series: Option<f64>,
}

/// Cosine orbit climbed in temperature on one Newton-PCG session per dimension.
pub struct TemperatureClimb<F> {
    gate: Mutex<RgpotGate<F>>,
    objective_error: Mutex<Option<SiError>>,
    session: Option<WarmSession>,
    k: usize,
    coeff: Vec<f64>,
    masses: Vec<f64>,
    /// Mass-weighted direction of the unstable cosine. L-BFGS minimises,
    /// so this component is taken out of its gradient and solved by a
    /// secant on the slope. Empty for a convex action.
    protected: Vec<f64>,
    e_ref: f64,
    /// Action Hessian in mass-weighted coordinates. A temperature change
    /// rescales its potential block and replaces the kinetic diagonal. A
    /// cosine doubling embeds it.
    model: Option<ActionModel>,
    split: OrbitSplit,
    seed: Seed,
    method: OrbitMethod,
    /// Period the current cosine series was built at. A colder call
    /// prolongs that series in reduced time before the next polish.
    beta_series: Option<f64>,
    motion: crate::spectral::ExternalMotion,
    saddle: Vec<f64>,
    /// Mass-weighted Cartesian Hessian at the saddle, shared by every
    /// newly opened cosine mode.
    saddle_hess: Option<Vec<f64>>,
    precond: Option<ActionPreconditioner>,
    /// Length of the first accepted Newton correction. Deuflhard's step is
    /// the previous temperature step times `sqrt(tolerance / this length)`.
    newton_first: Option<f64>,
    /// Newton steps of every polish since the climb was built or the history
    /// was taken. Diagnostics only: no step reads it.
    newton: Vec<NewtonIterate>,
    linear: LinearLog,
    /// Border translations and rotations out of the action residual.
    rigid_generators: bool,
    /// Bead products spent in [`Self::orbit_log`]'s path-averaged spectrum.
    logdet_products: u64,
}

impl<F> TemperatureClimb<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    pub fn new(
        gate: RgpotGate<F>,
        masses: &[f64],
        motion: crate::spectral::ExternalMotion,
        e_ref: f64,
        coeff: Vec<f64>,
        k: usize,
        mode: &[f64],
    ) -> Self {
        Self {
            gate: Mutex::new(gate),
            objective_error: Mutex::new(None),
            session: None,
            k,
            coeff,
            masses: masses.to_vec(),
            protected: protected_direction(mode, masses, k),
            e_ref,
            model: None,
            split: OrbitSplit::default(),
            seed: Seed::Cold,
            method: OrbitMethod::Newton,
            beta_series: None,
            motion,
            saddle: Vec::new(),
            saddle_hess: None,
            precond: None,
            newton_first: None,
            newton: Vec::new(),
            linear: LinearLog::default(),
            rigid_generators: true,
            logdet_products: 0,
        }
    }

    /// Bead products of the path-averaged spectra this climb has built.
    pub fn logdet_products(&self) -> u64 {
        self.logdet_products
    }

    /// Border translations and rotations out of this climb's residual and index.
    pub fn set_rigid_generators(&mut self, enabled: bool) {
        self.rigid_generators = enabled;
    }

    /// Newton steps of every polish, in the order taken.
    ///
    /// Each [`TemperatureClimb::polish_here`], cosine doubling, `at_beta` and
    /// `continue_beta` corrector is its own Newton solve and numbers its steps
    /// from zero. A leg that [`TemperatureClimb::restore`] later rolled back
    /// stays in the record, because those steps were taken. The record covers
    /// the indefinite Newton–Krylov step ([`OrbitMethod::Newton`] with a known
    /// unstable cosine) and [`OrbitMethod::Krylov`]. A convex action polished by
    /// `rgmin`'s Newton-CG records nothing, because that solver does not report
    /// its steps.
    ///
    /// Residuals are the infinity norm of the mass-weighted action gradient,
    /// the norm the climb stops on. Steps are `‖δc‖_∞` of the cartesian
    /// cosine coefficients ([`StepMetric::CoefficientInfinity`]); the
    /// Euclidean norms of the same correction are
    /// [`NewtonIterate::state_step_norm`] and
    /// [`NewtonIterate::weighted_step_norm`].
    pub fn newton_history(&self) -> &[NewtonIterate] {
        &self.newton
    }

    /// The record of [`TemperatureClimb::newton_history`], emptied.
    pub fn take_newton_history(&mut self) -> Vec<NewtonIterate> {
        std::mem::take(&mut self.newton)
    }

    pub fn set_method(&mut self, method: OrbitMethod) {
        self.method = method;
    }

    pub fn set_saddle(&mut self, geometry: &[f64]) {
        if self.saddle != geometry {
            self.saddle_hess = None;
        }
        self.saddle = geometry.to_vec();
    }

    /// Coefficients, dimension, and seed, so a failed Krylov leg can be
    /// repeated with the dense Jacobian from the same start.
    pub fn checkpoint(&self) -> OrbitCheckpoint {
        OrbitCheckpoint {
            k: self.k,
            coeff: self.coeff.clone(),
            protected: self.protected.clone(),
            seed: self.seed,
            beta_series: self.beta_series,
        }
    }

    pub fn restore(&mut self, saved: &OrbitCheckpoint) {
        self.k = saved.k;
        self.coeff.clone_from(&saved.coeff);
        self.protected.clone_from(&saved.protected);
        self.seed = saved.seed;
        self.beta_series = saved.beta_series;
        self.model = None;
        self.precond = None;
        self.session = None;
    }

    pub fn split(&self) -> OrbitSplit {
        self.split.clone()
    }

    pub fn builds(&self) -> usize {
        self.session.as_ref().map(WarmSession::builds).unwrap_or(0)
    }

    pub fn cosines(&self) -> usize {
        self.k
    }

    pub fn coefficients(&self) -> &[f64] {
        &self.coeff
    }

    pub fn calls(&self) -> u64 {
        self.gate
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .calls()
    }

    pub fn product_calls(&self) -> Result<u64, SiError> {
        self.gate
            .lock()
            .map(|gate| gate.product_calls())
            .map_err(|_| SiError::runtime("a shared surface lock was poisoned"))
    }

    pub fn hessians(&self) -> u64 {
        self.gate
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .hessians()
    }

    fn certify_orbit_index(&self, coeff: &[f64], k: usize, beta: f64) -> Result<(), SiError> {
        let found = {
            let mut gate = self
                .gate
                .lock()
                .map_err(|_| SiError::runtime("a shared surface lock was poisoned"))?;
            crate::orbit::cosine_morse_index(
                coeff,
                k,
                beta,
                &self.masses,
                self.motion,
                &mut *gate,
                self.rigid_generators,
            )?
        };
        if found != 1 {
            return Err(SiError::index(1, found));
        }
        Ok(())
    }

    /// Primed fluctuation determinant at `beta`.
    ///
    /// Lanczos Hessian-vector products replace the dense bead Hessian.
    /// The grid is [`crate::orbit::fluctuation_nq`].
    pub fn prefactor(&mut self, beta: f64, n_remove: usize) -> Result<(u64, u64, usize), SiError> {
        let nq = crate::orbit::fluctuation_nq(self.k);
        let calls_before = self.calls();
        let hessians_before = self.hessians();
        let coeff = self.coeff.clone();
        let masses = self.masses.clone();
        let k = self.k;
        self.certify_orbit_index(&coeff, k, beta)?;
        {
            let mut gate = self.gate.lock().unwrap_or_else(|err| err.into_inner());
            crate::detprime::path_primed(&coeff, k, beta, &masses, &mut *gate, nq, n_remove)?;
        }
        Ok((
            self.calls() - calls_before,
            self.hessians() - hessians_before,
            nq,
        ))
    }

    pub fn into_gate(self) -> Result<RgpotGate<F>, SiError> {
        self.gate.into_inner().map_err(|_| poisoned_mutex())
    }

    /// Polish this period, then double the cosine count until the action
    /// changes by at most the manuscript tolerance.
    pub fn at_beta(&mut self, beta: f64) -> Result<Report, SiError> {
        if let Some(previous) = self.beta_series {
            if previous != beta {
                let d = self.masses.len();
                let coeff = self.coeff.clone();
                let masses = self.masses.clone();
                let k_now = self.k;
                if self.model.is_none() {
                    // No action Hessian to keep aligned. Prolong the warm
                    // series onto the longer period.
                    self.coeff = prolong_reduced(&coeff, k_now, d, previous, beta, k_now)?;
                    if !self.protected.is_empty() {
                        self.protected =
                            prolong_reduced(&self.protected, k_now, d, previous, beta, k_now)?;
                    }
                } else if let Some(model) = self.model.as_mut() {
                    if model.k == k_now && model.beta != beta {
                        // The carried series is the point the Hessian was
                        // built at. Rescale that block in place and restore
                        // the rigid penalty the scale would inflate.
                        retune_action(&mut model.hess, k_now, d, model.beta, beta);
                        model.beta = beta;
                        model.transport = None;
                        repin_packed(
                            &mut model.hess,
                            &coeff,
                            k_now,
                            beta,
                            &masses,
                            self.motion,
                            self.rigid_generators,
                        )?;
                    }
                }
            }
        }
        self.beta_series = Some(beta);
        let tol = action_tolerance();
        let mut previous: Option<f64> = None;
        loop {
            let report = self.polish(beta)?;
            if residual_exceeds_tolerance(report.grad_norm, action_tolerance()) {
                return Err(SiError::runtime(format!(
                    "rgmin stopped at gradient {:.3e} with {} cosines",
                    report.grad_norm, self.k
                )));
            }
            let action = report.value;
            if let Some(before) = previous {
                if (action - before).abs() <= tol {
                    self.seed = Seed::Continued;
                    return Ok(report);
                }
            }
            previous = Some(action);
            let next = self.k.saturating_mul(2);
            if next > COSINE_LIMIT {
                return Err(SiError::runtime("cosine count exceeded the orbit limit"));
            }
            self.coeff = lift(&self.coeff, self.k, self.masses.len(), next);
            self.seed = Seed::Lifted;
            if !self.protected.is_empty() {
                self.protected = lift(&self.protected, self.k, self.masses.len(), next);
            }
            self.k = next;
            // The pair list is the length of the old coefficient vector.
            // The Hessian embeds: the resolved block stays, and each new
            // mode starts as the free-particle diagonal plus the saddle
            // curvature.
            self.session = None;
            if let Some(current) = self.model.take() {
                self.model = self.embed_model(current, next, beta)?;
            }
        }
    }

    /// `-action + phase + Matsubara ratio` on `nq` beads.
    ///
    /// The ratio is the Lanczos spectrum of the path-averaged curvature, one
    /// product per bead, with no stored Hessian. The second field is
    /// `|∂rate/∂ω²|`. The phase is [`crate::spectral::thermal_phase`],
    /// `½ ln(2π B)`.
    pub fn orbit_log_on(
        &mut self,
        beta: f64,
        n_remove: usize,
        nq: usize,
        coeff: &[f64],
        k: usize,
    ) -> Result<(f64, f64), SiError> {
        if coeff.len() != k * self.masses.len() {
            return Err(SiError::value(
                "rate coefficients do not match the cosine count",
            ));
        }
        self.certify_orbit_index(coeff, k, beta)?;
        let action = action_value(&self.gate, k, beta, &self.masses, coeff, self.e_ref)?;
        let (_, b_int) =
            crate::spectral::kinetic_integrals(coeff, k, self.masses.len(), beta, &self.masses);
        let phase = crate::spectral::thermal_phase(b_int)?;
        let masses = self.masses.clone();
        let spectrum = {
            let mut gate = self
                .gate
                .lock()
                .map_err(|_| SiError::runtime("a shared surface lock was poisoned"))?;
            let (spectrum, products) =
                crate::detprime::mean_spectrum(coeff, k, beta, &masses, &mut *gate, nq)?;
            self.logdet_products = self.logdet_products.saturating_add(products);
            spectrum
        };
        let (raw, slope) = crate::detprime::matsubara_raw(&spectrum, beta, n_remove)?;
        Ok((-action + phase + raw, slope))
    }

    /// Action and the thermal phase `½ ln(2π B)` at the carried orbit.
    pub fn action_phase(&mut self, beta: f64) -> Result<(f64, f64), SiError> {
        let action = action_value(
            &self.gate,
            self.k,
            beta,
            &self.masses,
            &self.coeff,
            self.e_ref,
        )?;
        let (_, b_int) = crate::spectral::kinetic_integrals(
            &self.coeff,
            self.k,
            self.masses.len(),
            beta,
            &self.masses,
        );
        let phase = crate::spectral::thermal_phase(b_int)?;
        Ok((action, phase))
    }

    pub fn orbit_log(&mut self, beta: f64, n_remove: usize) -> Result<(f64, f64), SiError> {
        let nq = crate::orbit::fluctuation_nq(self.k);
        let coeff = self.coeff.clone();
        let k = self.k;
        self.orbit_log_on(beta, n_remove, nq, &coeff, k)
    }

    /// One cosine doubling and one polish, the same step `at_beta` takes.
    pub fn double_and_polish(&mut self, beta: f64) -> Result<Report, SiError> {
        let next = match self.k.checked_mul(2) {
            Some(next) if next <= COSINE_LIMIT => next,
            _ => return Err(SiError::runtime("cosine count exceeded the orbit limit")),
        };
        self.coeff = lift(&self.coeff, self.k, self.masses.len(), next);
        self.seed = Seed::Lifted;
        if !self.protected.is_empty() {
            self.protected = lift(&self.protected, self.k, self.masses.len(), next);
        }
        self.k = next;
        self.session = None;
        if let Some(current) = self.model.take() {
            self.model = self.embed_model(current, next, beta)?;
        }
        let report = self.polish(beta)?;
        if residual_exceeds_tolerance(report.grad_norm, action_tolerance()) {
            return Err(SiError::runtime(format!(
                "rgmin stopped at gradient {:.3e} with {} cosines",
                report.grad_norm, self.k
            )));
        }
        Ok(report)
    }

    fn polish(&mut self, beta: f64) -> Result<Report, SiError> {
        *self.objective_error.lock().map_err(|_| poisoned_mutex())? = None;
        let report = match self.method {
            OrbitMethod::Krylov => self.polish_krylov(beta),
            OrbitMethod::Newton => self.polish_hvp(beta),
        };
        latched_error(&self.objective_error)?;
        report
    }

    /// Carry a resolved action Hessian onto `k_new` cosine modes.
    fn embed_model(
        &mut self,
        old: ActionModel,
        k_new: usize,
        beta: f64,
    ) -> Result<Option<ActionModel>, SiError> {
        let d = self.masses.len();
        let n_old = old.k.saturating_mul(d);
        if k_new <= old.k || old.hess.len() != n_old.saturating_mul(n_old) {
            return Ok(None);
        }
        let saddle = self.cartesian_saddle_hessian();
        Ok(Some(embed_hessian(&old, k_new, d, beta, &saddle)?))
    }

    /// One mass-weighted Cartesian Hessian at the saddle. Empty when the
    /// climb has no saddle geometry. The probes are a Hessian rebuild.
    fn cartesian_saddle_hessian(&mut self) -> Vec<f64> {
        if let Some(ready) = &self.saddle_hess {
            return ready.clone();
        }
        let d = self.masses.len();
        if self.saddle.len() != d {
            self.saddle_hess = Some(Vec::new());
            return Vec::new();
        }
        let geometry = self.saddle.clone();
        let before = gate_calls(&self.gate);
        let hessian = {
            let mut gate = self.gate.lock().unwrap_or_else(|err| err.into_inner());
            let raw = match gate.central_hessian(&geometry, crate::cbe::HESS_STEP) {
                Ok(raw) => raw,
                Err(_) => {
                    drop(gate);
                    self.saddle_hess = Some(Vec::new());
                    return Vec::new();
                }
            };
            let mut weighted = vec![0.0; d * d];
            for row in 0..d {
                let left = self.masses[row].sqrt();
                for column in 0..d {
                    weighted[row * d + column] =
                        raw[row * d + column] / (left * self.masses[column].sqrt());
                }
            }
            weighted
        };
        let used = gate_calls(&self.gate) - before;
        self.split.rebuilds += 1;
        self.split.rebuild_forces += used;
        match self.seed {
            Seed::Cold => self.split.cold_forces += used,
            Seed::Continued => self.split.continued_forces += used,
            Seed::Lifted => self.split.lifted_forces += used,
        }
        self.saddle_hess = Some(hessian.clone());
        hessian
    }

    /// Newton–CG on the action. The product is the caller's closure plus the
    /// analytic kinetic term. The action Hessian is not stored. A known
    /// unstable cosine is solved by MINRES on that product; a convex action
    /// stays with Steihaug.
    fn polish_hvp(&mut self, beta: f64) -> Result<Report, SiError> {
        if !self.protected.is_empty() {
            return self.polish_saddle_newton(beta);
        }
        let dim = self.k * self.masses.len();
        let mut control = Control::default();
        control.gtol = action_tolerance();
        control.stop_norm = StopNorm::Inf;
        control.maxmove = Some(f64::MAX);
        let mut solver = Solver::new(Method::NewtonCg, control, dim);
        solver.set_maxmove(f64::MAX);
        solver.set_stop_norm(StopNorm::Inf);
        solver.set_accept(Accept::None);
        let seed = self.seed;
        let opened = gate_calls(&self.gate);
        let mut x = Array1::from_vec(to_weighted(&self.coeff, &self.masses));
        let obj = ActionObjective {
            gate: &self.gate,
            error: &self.objective_error,
            k_count: self.k,
            n_dof: self.masses.len(),
            beta,
            masses: &self.masses,
            motion: self.motion,
            rigid: self.rigid_generators,
            e_ref: self.e_ref,
            bounds: open_bounds(dim),
        };
        let mut last = None;
        let mut steps = 0u64;
        let mut step_forces = 0u64;
        let mut converged = false;
        for _ in 0..ORBIT_STEPS {
            let before = gate_calls(&self.gate);
            let report = solver
                .step_hvp(&obj, &mut x)
                .map_err(|err| SiError::runtime(format!("rgmin: {err}")))?;
            finite_norm(report.grad_norm, "the Newton gradient norm")?;
            steps += 1;
            step_forces += gate_calls(&self.gate) - before;
            converged = report.grad_norm.is_finite() && report.grad_norm <= action_tolerance();
            last = Some(report);
            if converged {
                break;
            }
        }
        let report = last.ok_or_else(|| SiError::runtime("rgmin took no step"))?;
        if !converged || residual_exceeds_tolerance(report.grad_norm, action_tolerance()) {
            return Err(SiError::runtime(format!(
                "rgmin stopped at gradient {:.3e} with {} cosines",
                report.grad_norm, self.k
            )));
        }
        drop(obj);
        self.split.newton_steps += steps;
        self.split.newton_forces += step_forces;
        let slice = x
            .as_slice()
            .ok_or_else(|| SiError::runtime("coefficients are not contiguous"))?;
        self.coeff = to_physical(slice, &self.masses);
        let spent = gate_calls(&self.gate) - opened;
        match seed {
            Seed::Cold => self.split.cold_forces += spent,
            Seed::Continued => self.split.continued_forces += spent,
            Seed::Lifted => self.split.lifted_forces += spent,
        }
        Ok(report)
    }

    /// Indefinite Newton–Krylov for a stationary point of the action.
    ///
    /// MINRES solves `H δ = -g`. The free-ring preconditioner is shifted by
    /// the first Matsubara stiffness and taken in absolute value. The step
    /// length minimises `½||g||²`. Lanczos on the 16-cosine orbits found
    /// several negative Ritz values, so this step does not deflate one mode.
    /// A trust ball of radius `||y||` and a Cauchy step of the same merit
    /// are tried first. The unconstrained solve is used only when both leave
    /// the residual unchanged, and that failure raises.
    fn polish_saddle_newton(&mut self, beta: f64) -> Result<Report, SiError> {
        let seed = self.seed;
        let opened = gate_calls(&self.gate);
        let mut y = to_weighted(&self.coeff, &self.masses);
        let mut history = Vec::new();
        let mut steps = 0u64;
        let mut step_forces = 0u64;
        let mut action_grad;
        let mut previous_residual: Option<f64> = None;
        let mut first_correction: Option<f64> = None;
        let soft: Vec<Vec<f64>> = Vec::new();
        let mut pending: Option<NewtonIterate> = None;
        loop {
            let gradient = self.weighted_residual(&y, beta)?;
            action_grad = inf_norm(&gradient, "the action infinity residual")?;
            let residual_norm = finite_norm(l2(&gradient), "the action Euclidean residual")?;
            history.push(action_grad);
            if let Some(mut taken) = pending.take() {
                taken.residual_norm = action_grad;
                self.newton.push(taken);
            }
            if action_grad <= action_tolerance() {
                break;
            }
            self.linear.reset();
            let before = gate_calls(&self.gate);
            let (cauchy, cauchy_slope) = self.merit_cauchy(&y, beta, &gradient)?;
            let radius = finite_norm(l2(&y), "the Newton trust radius")?;
            if !(radius > 0.0) {
                return Err(SiError::runtime(format!(
                    "the trust radius vanished above the action tolerance; history {history:?}"
                )));
            }
            if !(residual_norm > 0.0) {
                return Err(SiError::runtime(format!(
                    "the action residual vanished above the infinity tolerance; history {history:?}"
                )));
            }
            let round_bar = self.product_bar(residual_norm)?;
            let round_rel = round_bar / residual_norm;
            let eta = match previous_residual {
                Some(before) => {
                    let ratio = residual_norm / before;
                    if ratio > round_rel {
                        ratio
                    } else {
                        round_rel
                    }
                }
                None => round_rel,
            };
            previous_residual = Some(residual_norm);
            let rhs: Vec<f64> = gradient.iter().map(|component| -component).collect();
            let (newton, _) = self.trust_direction(&y, beta, &rhs, eta, radius)?;
            let newton_slope = self.merit_slope(&y, beta, &gradient, &newton)?;
            let newton_step = self.descend_along(&y, beta, &newton, newton_slope, residual_norm)?;
            let cauchy_step = self.descend_along(&y, beta, &cauchy, cauchy_slope, residual_norm)?;
            let (trial, fraction) = match (newton_step, cauchy_step) {
                (Some(newton_step), Some(cauchy_step)) if newton_step.1 <= cauchy_step.1 => {
                    (newton_step.0, newton_step.2)
                }
                (Some(newton_step), None) => (newton_step.0, newton_step.2),
                (_, Some(cauchy_step)) => (cauchy_step.0, cauchy_step.2),
                (None, None) => {
                    self.linear.measured.set(None);
                    let full = self.open_direction(&y, beta, &rhs, eta, &soft)?;
                    let full_slope = self.merit_slope(&y, beta, &gradient, &full)?;
                    match self.descend_along(&y, beta, &full, full_slope, residual_norm)? {
                        Some(step) => (step.0, step.2),
                        None => {
                            return Err(SiError::runtime(format!(
                                "the Newton direction did not reduce the action residual from {action_grad:.3e}; history {history:?}"
                            )));
                        }
                    }
                }
            };
            let delta = trial
                .iter()
                .zip(&y)
                .map(|(next, prev)| next - prev)
                .collect::<Vec<f64>>();
            let correction = l2(&delta);
            if first_correction.is_none() {
                first_correction = Some(correction);
            }
            let (peak, state_two, weighted_two) = weighted_step_norms(&delta, &self.masses, 1.0)?;
            let linear = self.linear.fields()?;
            pending = Some(NewtonIterate {
                iteration: steps as usize,
                residual_norm: action_grad,
                step_norm: peak,
                step_metric: StepMetric::CoefficientInfinity,
                krylov_iterations: linear.iterations,
                relative_residual: linear.relative,
                linear_residual: linear.residual,
                line_search: Some(fraction),
                trust_radius: Some(radius),
                accepted: true,
                tolerance: action_tolerance(),
                state_step_norm: state_two,
                weighted_step_norm: weighted_two,
                krylov_solver: linear.solver,
                krylov_final_relative_residual: linear.krylov_final,
            });
            step_forces += gate_calls(&self.gate) - before;
            steps += 1;
            y = trial;
        }
        self.newton_first = first_correction;
        self.split.newton_steps += steps;
        self.split.newton_forces += step_forces;
        let y = Array1::from_vec(y);
        let slice = y
            .as_slice()
            .ok_or_else(|| SiError::runtime("coefficients are not contiguous"))?;
        self.coeff = to_physical(slice, &self.masses);
        let value = action_value(
            &self.gate,
            self.k,
            beta,
            &self.masses,
            &self.coeff,
            self.e_ref,
        )?;
        let spent = gate_calls(&self.gate) - opened;
        match seed {
            Seed::Cold => self.split.cold_forces += spent,
            Seed::Continued => self.split.continued_forces += spent,
            Seed::Lifted => self.split.lifted_forces += spent,
        }
        let mut report = Report::new(value, y);
        report.steps = steps as usize;
        report.grad_norm = action_grad;
        report.stop_norm = StopNorm::Inf;
        Ok(report)
    }

    /// Converge the residual at the current cosine count and remember `beta`.
    pub fn polish_here(&mut self, beta: f64) -> Result<Report, SiError> {
        self.beta_series = Some(beta);
        let report = self.polish(beta)?;
        if residual_exceeds_tolerance(report.grad_norm, action_tolerance()) {
            return Err(SiError::runtime(format!(
                "the orbit residual {:.3e} stayed above the action tolerance at {} cosines",
                report.grad_norm, self.k
            )));
        }
        Ok(report)
    }

    /// Walk `β` to `beta_target` by the analytic period derivative.
    ///
    /// One MINRES solve gives `dx/dβ` from `H v = -(∂g/∂β)`. The kinetic
    /// piece of `∂g/∂β` is `-g_kin/β` and the potential piece, whose
    /// quadrature weights are proportional to `β`, is `g_pot/β`. The whole
    /// period gap is taken along that velocity, and the squared-residual
    /// Newton corrector has to meet the action tolerance or it raises.
    pub fn continue_beta(&mut self, beta_target: f64) -> Result<Report, SiError> {
        let mut beta = match self.beta_series {
            Some(beta) => beta,
            None => return Err(SiError::runtime("there is no converged period to continue")),
        };
        let mut y = to_weighted(&self.coeff, &self.masses);
        let mut history = Vec::new();
        loop {
            let gap = beta_target - beta;
            let scale = beta.abs() + beta_target.abs();
            if gap.abs() <= (y.len() as f64) * f64::EPSILON * scale {
                break;
            }
            let velocity = self.period_velocity(&y, beta)?;
            let mut step = gap;
            if let Some(first) = self.newton_first {
                if first > action_tolerance() {
                    let limited = step.abs() * (action_tolerance() / first).sqrt();
                    if limited < step.abs() {
                        step = limited.copysign(gap);
                    }
                }
            }
            loop {
                let candidate = shift_state(&y, &velocity, step);
                let got = self.residual_inf(&candidate, beta + step)?;
                history.push((beta + step, got));
                let saved = self.checkpoint();
                self.coeff = to_physical(&candidate, &self.masses);
                self.beta_series = Some(beta + step);
                match self.polish(beta + step) {
                    Ok(report)
                        if finite_norm(report.grad_norm, "the period-corrector gradient norm")?
                            <= action_tolerance() =>
                    {
                        y = to_weighted(&self.coeff, &self.masses);
                        beta += step;
                        break;
                    }
                    Ok(report) => {
                        self.restore(&saved);
                        self.beta_series = Some(beta);
                        return Err(SiError::runtime(format!(
                            "the period corrector left residual {:.3e}; history {history:?}",
                            report.grad_norm
                        )));
                    }
                    Err(err) => {
                        self.restore(&saved);
                        self.beta_series = Some(beta);
                        if !(got > 0.0) {
                            return Err(err);
                        }
                        let contracted = step * (action_tolerance() / got);
                        if !(contracted.abs() < step.abs()) {
                            return Err(err);
                        }
                        let scale = finite_norm(l2(&y), "the continuation state norm")?
                            + finite_norm(l2(&velocity), "the continuation velocity norm")?;
                        if contracted.abs() <= (y.len() as f64) * f64::EPSILON * scale {
                            return Err(err);
                        }
                        step = contracted;
                    }
                }
            }
        }
        self.polish(beta_target)
    }

    fn objective(&self, beta: f64) -> ActionObjective<'_, F> {
        ActionObjective {
            gate: &self.gate,
            error: &self.objective_error,
            k_count: self.k,
            n_dof: self.masses.len(),
            beta,
            masses: &self.masses,
            motion: self.motion,
            rigid: self.rigid_generators,
            e_ref: self.e_ref,
            bounds: open_bounds(self.k * self.masses.len()),
        }
    }

    fn weighted_residual(&self, y: &[f64], beta: f64) -> Result<Vec<f64>, SiError> {
        // Its own slot: `polish` owns `objective_error`, and a retry after a
        // rejected polish must not read that polish's error back.
        let error = Mutex::new(None);
        let obj = ActionObjective {
            error: &error,
            ..self.objective(beta)
        };
        let residual = obj.grad(ArrayView1::from(y)).to_vec();
        latched_error(&error)?;
        Ok(residual)
    }

    fn residual_inf(&self, y: &[f64], beta: f64) -> Result<f64, SiError> {
        inf_norm(
            &self.weighted_residual(y, beta)?,
            "the action infinity residual",
        )
    }

    /// `H v = -∂g/∂β` at fixed mass-weighted coefficients.
    fn period_velocity(&self, y: &[f64], beta: f64) -> Result<Vec<f64>, SiError> {
        let gradient = self.weighted_residual(y, beta)?;
        let kinetic = kinetic_weighted(y, self.k, beta, self.masses.len());
        let rhs: Vec<f64> = gradient
            .iter()
            .zip(&kinetic)
            .map(|(component, kinetic)| (kinetic + kinetic - component) / beta)
            .collect();
        let rhs_norm = finite_norm(l2(&rhs), "the period right-hand-side norm")?;
        if !(rhs_norm > 0.0) {
            return linear_solution(
                galerkin::minres_solve(|vector| Ok(vector.to_vec()), &rhs, action_tolerance())?,
                action_tolerance(),
                rhs_norm,
            );
        }
        self.newton_direction(y, beta, &rhs, action_tolerance() / rhs_norm)
    }

    fn newton_direction(
        &self,
        y: &[f64],
        beta: f64,
        rhs: &[f64],
        eta: f64,
    ) -> Result<Vec<f64>, SiError> {
        self.open_direction(y, beta, rhs, eta, &[])
    }

    fn product_bar(&self, scale: f64) -> Result<f64, SiError> {
        let jet = self
            .gate
            .lock()
            .map_err(|_| SiError::runtime("a shared surface lock was poisoned"))?
            .product_roundoff();
        let nodes = (2 * self.k + 1) as f64;
        Ok(nodes * jet + (self.k * self.masses.len()) as f64 * f64::EPSILON * scale)
    }

    fn product_at(&self, y: &[f64], beta: f64, direction: &[f64]) -> Vec<f64> {
        let obj = self.objective(beta);
        obj.hessian_vector(ArrayView1::from(y), ArrayView1::from(direction))
            .to_vec()
    }

    /// Free-ring preconditioned MINRES, then the unpreconditioned solve if the
    /// preconditioned Krylov dimension does not certify the forcing term.
    fn trust_direction(
        &self,
        y: &[f64],
        beta: f64,
        rhs: &[f64],
        eta: f64,
        radius: f64,
    ) -> Result<(Vec<f64>, bool), SiError> {
        finite_norm(eta, "the MINRES forcing term")?;
        finite_norm(radius, "the MINRES trust radius")?;
        let stiff = free_ring_stiffness(beta, self.k, self.masses.len())?;
        let run = galerkin::minres_preconditioned_traced(
            |direction| Ok(self.product_at(y, beta, direction)),
            rhs,
            eta,
            radius,
            &stiff,
        )?;
        self.linear.note(run.trace, KrylovSolver::Minres);
        let outcome = run.outcome;
        let hit = matches!(outcome, galerkin::MinresOutcome::OnTrustBoundary(_));
        if let Some(step) = self.usable_step(y, beta, rhs, eta, outcome)? {
            return Ok((step, hit));
        }
        let run = galerkin::minres_within_traced(
            |direction| Ok(self.product_at(y, beta, direction)),
            rhs,
            eta,
            radius,
        )?;
        self.linear.note(run.trace, KrylovSolver::Minres);
        let outcome = run.outcome;
        let hit = hit || matches!(outcome, galerkin::MinresOutcome::OnTrustBoundary(_));
        Ok((self.require_step(y, beta, rhs, eta, outcome)?, hit))
    }

    /// Negative Ritz values of the action Hessian, from Lanczos on products.
    /// The operator is not stored.
    fn ritz_inertia(&self, y: &[f64], beta: f64) -> Result<(usize, f64, Vec<Vec<f64>>), SiError> {
        let n = y.len();
        if n == 0 {
            return Err(SiError::value("the action Hessian has no dimension"));
        }
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut first = vec![0.0; n];
        first[0] = 1.0;
        basis.push(first);
        let mut alpha = vec![0.0; n];
        let mut beta_coeff = vec![0.0; n - 1];
        let mut built = 0usize;
        let mut lowest = 0.0_f64;
        let mut seen = false;
        for j in 0..n {
            let mut w = self.product_at(y, beta, &basis[j]);
            if w.len() != n {
                return Err(SiError::value("action product length"));
            }
            alpha[j] = dot(&basis[j], &w);
            for (slot, value) in w.iter_mut().zip(&basis[j]) {
                *slot -= alpha[j] * value;
            }
            if j > 0 {
                let previous = beta_coeff[j - 1];
                for (slot, value) in w.iter_mut().zip(&basis[j - 1]) {
                    *slot -= previous * value;
                }
            }
            built = j + 1;
            let (negative_now, lowest_now, floor_now, closest) =
                ritz_pair(&alpha, &beta_coeff, built)?;
            let norm_now = finite_norm(l2(&w), "the Lanczos residual norm")?;
            if negative_now > 0 && closest > floor_now && norm_now <= closest {
                lowest = lowest_now;
                seen = true;
                break;
            }
            lowest = lowest_now;
            seen = true;
            if j + 1 == n {
                break;
            }
            let norm = finite_norm(l2(&w), "the Lanczos residual norm")?;
            let roundoff = (n as f64) * f64::EPSILON * (1.0 + alpha[j].abs());
            if !(norm > roundoff) {
                break;
            }
            beta_coeff[j] = norm;
            for value in &mut w {
                *value /= norm;
            }
            basis.push(w);
        }
        if !seen {
            return Err(SiError::runtime("Lanczos returned no Ritz values"));
        }
        let (evals, vecs) = {
            let mut tri = vec![0.0; built * built];
            for j in 0..built {
                tri[j * built + j] = alpha[j];
                if j + 1 < built {
                    tri[j * built + j + 1] = beta_coeff[j];
                    tri[(j + 1) * built + j] = beta_coeff[j];
                }
            }
            crate::linalg::eigh(&tri, built)?
        };
        let mut scale = 0.0_f64;
        for value in &evals {
            let magnitude = finite_norm(value.abs(), "the Ritz-value scale")?;
            if magnitude > scale {
                scale = magnitude;
            }
        }
        let floor = (built as f64) * f64::EPSILON * scale;
        let mut soft = Vec::new();
        for (col, value) in evals.iter().enumerate() {
            if *value < -floor {
                let mut mode = vec![0.0; n];
                for row in 0..n {
                    let mut sum = 0.0;
                    for k in 0..built {
                        sum += basis[k][row] * vecs[k * built + col];
                    }
                    mode[row] = sum;
                }
                let norm = finite_norm(l2(&mode), "the negative Ritz-vector norm")?;
                if !(norm > 0.0) {
                    return Err(SiError::runtime("a negative Ritz vector has no length"));
                }
                for component in &mut mode {
                    *component /= norm;
                }
                soft.push(mode);
            }
        }
        Ok((soft.len(), lowest, soft))
    }

    fn open_direction(
        &self,
        y: &[f64],
        beta: f64,
        rhs: &[f64],
        eta: f64,
        soft: &[Vec<f64>],
    ) -> Result<Vec<f64>, SiError> {
        finite_norm(eta, "the MINRES forcing term")?;
        let stiff = free_ring_stiffness(beta, self.k, self.masses.len())?;
        let mut rhs_perp = rhs.to_vec();
        project_out_many(&mut rhs_perp, soft);
        let run = galerkin::minres_preconditioned_open_traced(
            |direction| {
                let mut projected = direction.to_vec();
                project_out_many(&mut projected, soft);
                let mut product = self.product_at(y, beta, &projected);
                project_out_many(&mut product, soft);
                Ok(product)
            },
            &rhs_perp,
            eta,
            &stiff,
        )?;
        self.linear.note(run.trace, KrylovSolver::Minres);
        let outcome = run.outcome;
        let mut step = match outcome {
            galerkin::MinresOutcome::ZeroRhs(x) | galerkin::MinresOutcome::Converged(x) => x,
            galerkin::MinresOutcome::OnTrustBoundary(_) => {
                return Err(SiError::runtime(
                    "an unconstrained MINRES solve stopped on a trust boundary",
                ));
            }
            galerkin::MinresOutcome::Breakdown { x, .. }
            | galerkin::MinresOutcome::Exhausted { x, .. } => {
                let mut product = self.product_at(y, beta, &x);
                project_out_many(&mut product, soft);
                let mut peak = 0.0_f64;
                for (got, want) in product.iter().zip(&rhs_perp) {
                    let magnitude =
                        finite_norm((got - want).abs(), "the true MINRES infinity residual")?;
                    if magnitude > peak {
                        peak = magnitude;
                    }
                }
                if peak <= action_tolerance() {
                    x
                } else {
                    return Err(SiError::runtime(format!(
                        "MINRES exhausted the Krylov dimension at infinity residual {peak}"
                    )));
                }
            }
        };
        project_out_many(&mut step, soft);
        for mode in soft {
            let image = self.product_at(y, beta, mode);
            let curvature = dot(mode, &image);
            let component = dot(rhs, mode);
            let scale = sup_abs(image.iter().copied().chain(std::iter::once(component)));
            if !scale.is_finite() {
                return Err(SiError::runtime(
                    "a non-finite curvature scale blocked the open Newton direction",
                ));
            }
            let floor = (y.len() as f64) * f64::EPSILON * scale;
            if curvature.abs() <= floor {
                if component.abs() > floor {
                    return Err(SiError::runtime(
                        "a negative direction has no curvature for its residual",
                    ));
                }
                continue;
            }
            let alpha = component / curvature;
            for (slot, basis) in step.iter_mut().zip(mode) {
                *slot += alpha * basis;
            }
        }
        Ok(step)
    }

    /// A converged, zero, or trust-boundary step is usable. A breakdown or an
    /// exhausted basis is usable only when the infinity norm of `Hx - b`
    /// meets the action tolerance, which is the norm the orbit stops on.
    fn usable_step(
        &self,
        y: &[f64],
        beta: f64,
        rhs: &[f64],
        eta: f64,
        outcome: galerkin::MinresOutcome,
    ) -> Result<Option<Vec<f64>>, SiError> {
        match outcome {
            galerkin::MinresOutcome::ZeroRhs(x) | galerkin::MinresOutcome::Converged(x) => {
                Ok(Some(self.drive_true_residual(y, beta, rhs, eta, x)?))
            }
            galerkin::MinresOutcome::OnTrustBoundary(x) => Ok(Some(x)),
            galerkin::MinresOutcome::Breakdown { x, .. }
            | galerkin::MinresOutcome::Exhausted { x, .. } => {
                match self.drive_true_residual(y, beta, rhs, eta, x) {
                    Ok(step) => Ok(Some(step)),
                    Err(_) => Ok(None),
                }
            }
        }
    }

    fn require_step(
        &self,
        y: &[f64],
        beta: f64,
        rhs: &[f64],
        eta: f64,
        outcome: galerkin::MinresOutcome,
    ) -> Result<Vec<f64>, SiError> {
        match outcome {
            galerkin::MinresOutcome::ZeroRhs(x) | galerkin::MinresOutcome::Converged(x) => {
                self.drive_true_residual(y, beta, rhs, eta, x)
            }
            galerkin::MinresOutcome::OnTrustBoundary(x) => Ok(x),
            galerkin::MinresOutcome::Breakdown { x, .. }
            | galerkin::MinresOutcome::Exhausted { x, .. } => {
                self.drive_true_residual(y, beta, rhs, eta, x)
            }
        }
    }

    /// Add corrections until `||Hx - rhs||` is inside the forcing term, which
    /// is bounded below by the product's rounding bar. A correction that does
    /// not shrink that residual is an error.
    fn drive_true_residual(
        &self,
        y: &[f64],
        beta: f64,
        rhs: &[f64],
        eta: f64,
        mut step: Vec<f64>,
    ) -> Result<Vec<f64>, SiError> {
        let mut previous = f64::MAX;
        loop {
            let product = self.product_at(y, beta, &step);
            if product.iter().any(|value| !value.is_finite()) {
                return Err(SiError::runtime("the action product was not finite"));
            }
            let mut resid = vec![0.0; rhs.len()];
            for i in 0..rhs.len() {
                resid[i] = rhs[i] - product[i];
            }
            let peak = finite_norm(l2(&resid), "the true MINRES residual")?;
            let rhs_norm = finite_norm(l2(rhs), "the MINRES right-hand-side norm")?;
            let round_bar = self.product_bar(rhs_norm + peak)?;
            let mut allow = eta * rhs_norm;
            if round_bar > allow {
                allow = round_bar;
            }
            if action_tolerance() > allow {
                allow = action_tolerance();
            }
            if peak <= allow {
                self.linear.measured.set(if rhs_norm > 0.0 {
                    Some(peak / rhs_norm)
                } else {
                    None
                });
                return Ok(step);
            }
            if peak >= previous {
                return Err(SiError::runtime(format!(
                    "the true MINRES residual {peak} is above {allow}"
                )));
            }
            previous = peak;
            let corr = self.open_direction(y, beta, &resid, eta, &[])?;
            for (slot, component) in step.iter_mut().zip(&corr) {
                *slot += component;
            }
        }
    }

    fn linear_inf(&self, y: &[f64], beta: f64, x: &[f64], rhs: &[f64]) -> Result<f64, SiError> {
        let product = self.product_at(y, beta, x);
        let mut peak = 0.0_f64;
        for (got, want) in product.iter().zip(rhs) {
            let magnitude = finite_norm((got - want).abs(), "the linear infinity residual")?;
            if magnitude > peak {
                peak = magnitude;
            }
        }
        Ok(peak)
    }

    /// Cauchy step of the squared residual. `H(Hg)` is one extra product,
    /// not a squared Krylov solve. The slope is `d/dt` of `½||g||²` along
    /// that step at `t = 0`.
    fn merit_cauchy(
        &self,
        y: &[f64],
        beta: f64,
        gradient: &[f64],
    ) -> Result<(Vec<f64>, f64), SiError> {
        let obj = self.objective(beta);
        let merit = obj
            .hessian_vector(ArrayView1::from(y), ArrayView1::from(gradient))
            .to_vec();
        let curved = obj
            .hessian_vector(ArrayView1::from(y), ArrayView1::from(&merit))
            .to_vec();
        let denom = dot(&curved, &curved);
        if denom == 0.0 {
            return Err(SiError::runtime(
                "the squared residual has no curvature along its gradient",
            ));
        }
        let alpha = dot(&merit, &merit) / denom;
        let direction: Vec<f64> = merit
            .into_iter()
            .map(|component| -alpha * component)
            .collect();
        let slope = dot(gradient, &{
            obj.hessian_vector(ArrayView1::from(y), ArrayView1::from(&direction))
                .to_vec()
        });
        if !(slope < 0.0) {
            return Err(SiError::runtime(
                "the Cauchy step of the action merit is not a descent direction",
            ));
        }
        Ok((direction, slope))
    }

    fn merit_slope(
        &self,
        y: &[f64],
        beta: f64,
        gradient: &[f64],
        direction: &[f64],
    ) -> Result<f64, SiError> {
        let obj = self.objective(beta);
        let product = obj
            .hessian_vector(ArrayView1::from(y), ArrayView1::from(direction))
            .to_vec();
        Ok(dot(gradient, &product))
    }

    /// Shorten `direction` to the minimizer of the measured squared
    /// residual. `slope` is the derivative of that merit at fraction 0.
    /// The triple is the point, its residual norm, and the fraction.
    /// `None` means the line has no fraction that reduces the merit.
    fn descend_along(
        &self,
        y: &[f64],
        beta: f64,
        direction: &[f64],
        slope: f64,
        residual_norm: f64,
    ) -> Result<Option<(Vec<f64>, f64, f64)>, SiError> {
        finite_norm(residual_norm, "the line-search residual norm")?;
        finite_norm(slope, "the line-search slope")?;
        if !(slope < 0.0) {
            return Ok(None);
        }
        let mut fraction = 1.0;
        let phi0 = 0.5 * residual_norm * residual_norm;
        let noise = (y.len() as f64) * f64::EPSILON * residual_norm;
        let direction_norm = finite_norm(l2(direction), "the line-search direction norm")?;
        loop {
            let state_norm = finite_norm(l2(y), "the line-search state norm")?;
            if fraction * direction_norm <= f64::EPSILON * (state_norm + direction_norm) {
                return Ok(None);
            }
            let trial = shift_state(y, direction, fraction);
            let next_norm = finite_norm(
                l2(&self.weighted_residual(&trial, beta)?),
                "the trial action residual",
            )?;
            if residual_norm - next_norm > noise {
                return Ok(Some((trial, next_norm, fraction)));
            }
            let phi1 = 0.5 * next_norm * next_norm;
            let quad = phi1 - phi0 - slope * fraction;
            if quad <= 0.0 {
                return Ok(None);
            }
            let vertex = -slope * fraction * fraction / (quad + quad);
            if vertex <= 0.0 || vertex >= fraction {
                return Ok(None);
            }
            fraction = vertex;
        }
    }

    fn polish_krylov(&mut self, beta: f64) -> Result<Report, SiError> {
        let seed = self.seed;
        let opened = gate_calls(&self.gate);
        let mut y = to_weighted(&self.coeff, &self.masses);
        let (mut residual, mut raw, mut generators, mut rank) = residual_parts(
            &self.gate,
            self.k,
            beta,
            &self.masses,
            self.motion,
            self.rigid_generators,
            &y,
        )?;
        let mut previous = inf_norm(&residual, "the Krylov action infinity residual")?;
        self.ensure_preconditioner(beta, &y)?;
        let mut accepted = 0usize;
        let mut forcing: Option<f64> = None;
        let mut consecutive = 0usize;
        for attempt in 0..ORBIT_STEPS {
            if previous <= action_tolerance() {
                break;
            }
            let rnorm = finite_norm(l2(&residual), "the Krylov action residual")?;
            // No previous linear model on the first step: ask for the
            // manuscript residual relative to the current one. Later steps
            // use the Eisenstat–Walker ratio of the nonlinear remainder,
            // which has no free parameter.
            let eta = match forcing {
                Some(ratio) => ratio,
                None => {
                    if rnorm == 0.0 {
                        0.0
                    } else {
                        action_tolerance() / rnorm
                    }
                }
            };
            let Some(precond) = self.precond.clone() else {
                break;
            };
            let mut rhs = precond.inv_sqrt(&residual);
            for component in &mut rhs {
                *component = -*component;
            }
            let y_now = y.clone();
            let raw_now = raw.clone();
            let gens = generators.clone();
            let k_now = self.k;
            let masses_now = self.masses.clone();
            let spent = std::cell::Cell::new(0u64);
            let gate = &self.gate;
            let motion = self.motion;
            let run = galerkin::minres_solve_traced(
                |direction| {
                    let z = precond.inv_sqrt(direction);
                    let (product, calls) = central_product(
                        gate,
                        k_now,
                        beta,
                        &masses_now,
                        motion,
                        self.rigid_generators,
                        &y_now,
                        &raw_now,
                        &gens,
                        rank,
                        &z,
                    )?;
                    spent.set(spent.get() + calls);
                    Ok(precond.inv_sqrt(&product))
                },
                &rhs,
                eta,
            )?;
            let linear_trace = run.trace;
            let solved = linear_solution(
                run.outcome,
                eta,
                finite_norm(l2(&rhs), "the preconditioned right-hand-side norm")?,
            )?;
            self.split.products += 1;
            self.split.product_forces += spent.get();
            let delta = precond.inv_sqrt(&solved);
            let (predicted, calls) = central_product(
                &self.gate,
                self.k,
                beta,
                &self.masses,
                self.motion,
                self.rigid_generators,
                &y,
                &raw,
                &generators,
                rank,
                &delta,
            )?;
            self.split.products += 1;
            self.split.product_forces += calls;
            let saved = y.clone();
            let saved_residual = residual.clone();
            let mut fraction = 1.0;
            let mut improved = false;
            let mut tried = 1.0;
            let mut tried_residual = previous;
            for _try in 0..f64::MANTISSA_DIGITS as usize {
                for (slot, (origin, component)) in y.iter_mut().zip(saved.iter().zip(&delta)) {
                    *slot = origin + fraction * component;
                }
                let before = gate_calls(&self.gate);
                let parts = residual_parts(
                    &self.gate,
                    self.k,
                    beta,
                    &self.masses,
                    self.motion,
                    self.rigid_generators,
                    &y,
                )?;
                let used = gate_calls(&self.gate) - before;
                if fraction == 1.0 {
                    self.split.newton_steps += 1;
                    self.split.newton_forces += used;
                } else {
                    self.split.cauchy_steps += 1;
                    self.split.cauchy_forces += used;
                }
                let now = inf_norm(&parts.0, "the trial action infinity residual")?;
                tried = fraction;
                tried_residual = now;
                let merit_drop = merit(&saved_residual) - merit(&parts.0);
                if merit_drop > 0.0 {
                    residual = parts.0;
                    raw = parts.1;
                    generators = parts.2;
                    rank = parts.3;
                    previous = now;
                    improved = true;
                    let mut linear = saved_residual.clone();
                    for (slot, component) in linear.iter_mut().zip(&predicted) {
                        *slot += fraction * component;
                    }
                    let remainder = distance(&residual, &linear);
                    forcing = Some(if rnorm == 0.0 { 0.0 } else { remainder / rnorm });
                    break;
                }
                fraction *= galerkin::HALVING;
            }
            let (peak, state_two, weighted_two) = weighted_step_norms(&delta, &self.masses, tried)?;
            self.newton.push(NewtonIterate {
                iteration: attempt,
                residual_norm: tried_residual,
                step_norm: peak,
                step_metric: StepMetric::CoefficientInfinity,
                krylov_iterations: linear_trace.iterations,
                relative_residual: linear_trace.relative(),
                linear_residual: LinearResidual::MinresEstimate,
                line_search: Some(tried),
                trust_radius: None,
                accepted: improved,
                tolerance: action_tolerance(),
                state_step_norm: state_two,
                weighted_step_norm: weighted_two,
                krylov_solver: Some(KrylovSolver::Minres),
                krylov_final_relative_residual: linear_trace.relative_checked(),
            });
            if !improved {
                y = saved;
                consecutive += 1;
                forcing = Some(if rnorm == 0.0 {
                    0.0
                } else {
                    action_tolerance() / rnorm
                });
                if consecutive >= f64::MANTISSA_DIGITS as usize {
                    break;
                }
                continue;
            }
            consecutive = 0;
            accepted += 1;
            let step: Vec<f64> = y.iter().zip(&saved).map(|(now, old)| now - old).collect();
            let change: Vec<f64> = residual
                .iter()
                .zip(&saved_residual)
                .map(|(now, old)| now - old)
                .collect();
            let _ = (precond, step, change);
        }
        let coeff = to_physical(&y, &self.masses);
        let before_value = gate_calls(&self.gate);
        let value = action_value(&self.gate, self.k, beta, &self.masses, &coeff, self.e_ref)?;
        self.split.newton_forces += gate_calls(&self.gate) - before_value;
        let spent = gate_calls(&self.gate) - opened;
        match seed {
            Seed::Cold => self.split.cold_forces += spent,
            Seed::Continued => self.split.continued_forces += spent,
            Seed::Lifted => self.split.lifted_forces += spent,
        }
        if residual_exceeds_tolerance(previous, action_tolerance()) {
            return Err(SiError::runtime(format!(
                "the Krylov orbit residual {:.3e} stayed above the action tolerance",
                previous
            )));
        }
        self.coeff = coeff;
        let mut report = Report::new(value, Array1::from_vec(y));
        report.steps = accepted;
        report.grad_norm = previous;
        report.stop_norm = StopNorm::Inf;
        Ok(report)
    }

    fn ensure_preconditioner(&mut self, beta: f64, weighted: &[f64]) -> Result<(), SiError> {
        let d = self.masses.len();
        let missing = self
            .precond
            .as_ref()
            .map(|kept| kept.hessian.is_empty())
            .unwrap_or(true);
        if missing {
            let geometry = if self.saddle.len() == d {
                self.saddle.clone()
            } else {
                let mut geometry = vec![0.0; d];
                for atom in 0..d.min(weighted.len()) {
                    geometry[atom] = weighted[atom] / self.masses[atom].sqrt();
                }
                geometry
            };
            let before = gate_calls(&self.gate);
            let hessian = {
                let mut gate = self.gate.lock().unwrap_or_else(|err| err.into_inner());
                let raw = gate.central_hessian(&geometry, crate::cbe::HESS_STEP)?;
                let mut weighted_h = vec![0.0; d * d];
                for row in 0..d {
                    let left = self.masses[row].sqrt();
                    for column in 0..d {
                        weighted_h[row * d + column] =
                            raw[row * d + column] / (left * self.masses[column].sqrt());
                    }
                }
                weighted_h
            };
            self.split.rebuilds += 1;
            self.split.rebuild_forces += gate_calls(&self.gate) - before;
            self.precond = Some(ActionPreconditioner {
                hessian,
                blocks: Vec::new(),
                beta,
                k: 0,
            });
        }
        let k = self.k;
        let masses = self.masses.clone();
        if let Some(precond) = self.precond.as_mut() {
            if precond.k != k || precond.beta != beta || precond.blocks.len() != k {
                precond.refactor(beta, k, &masses)?;
            }
        }
        Ok(())
    }
}

struct ActionModel {
    hess: Vec<f64>,
    k: usize,
    beta: f64,
    fresh: bool,
    /// Mass-weighted point the Hessian was last aligned to.
    anchor_y: Vec<f64>,
    /// Point before a same-dimension prolongation. The next polish forms
    /// the secant against the residual there.
    transport: Option<Vec<f64>>,
}

impl ActionModel {
    fn from_point<F>(obj: &ActionObjective<'_, F>, x: ArrayView1<f64>, beta: f64, k: usize) -> Self
    where
        F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
    {
        let dense = obj.hessian(x);
        let n = dense.nrows();
        let mut hess = vec![0.0; n * n];
        for row in 0..n {
            for column in 0..n {
                hess[row * n + column] = dense[(row, column)];
            }
        }
        Self {
            hess,
            k,
            beta,
            fresh: true,
            anchor_y: Vec::new(),
            transport: None,
        }
    }
}

fn gate_calls<F>(gate: &Mutex<RgpotGate<F>>) -> u64
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    gate.lock().unwrap_or_else(|err| err.into_inner()).calls()
}

fn self_split_rebuild(split: &mut OrbitSplit, forces: u64) {
    split.rebuilds += 1;
    split.rebuild_forces += forces;
}

fn linear_solution(
    outcome: galerkin::MinresOutcome,
    tol: f64,
    rhs_norm: f64,
) -> Result<Vec<f64>, SiError> {
    finite_norm(tol, "the MINRES tolerance")?;
    finite_norm(rhs_norm, "the MINRES right-hand-side norm")?;
    match outcome {
        galerkin::MinresOutcome::ZeroRhs(x) | galerkin::MinresOutcome::Converged(x) => Ok(x),
        galerkin::MinresOutcome::OnTrustBoundary(_) => Err(SiError::runtime(
            "an unconstrained MINRES solve stopped on a trust boundary",
        )),
        galerkin::MinresOutcome::Breakdown { x, residual } => {
            finite_norm(residual, "the MINRES residual")?;
            if residual <= tol * rhs_norm {
                Ok(x)
            } else {
                Err(SiError::runtime(format!(
                    "Lanczos broke down at residual {residual}"
                )))
            }
        }
        galerkin::MinresOutcome::Exhausted { x, residual } => {
            finite_norm(residual, "the MINRES residual")?;
            if residual <= tol * rhs_norm {
                Ok(x)
            } else {
                Err(SiError::runtime(format!(
                    "MINRES exhausted the Krylov dimension at residual {residual}, above the forcing term {}",
                    tol * rhs_norm
                )))
            }
        }
    }
}

fn linear_or_boundary(
    outcome: galerkin::MinresOutcome,
    tol: f64,
    rhs_norm: f64,
) -> Result<Vec<f64>, SiError> {
    match outcome {
        galerkin::MinresOutcome::OnTrustBoundary(x) => Ok(x),
        other => linear_solution(other, tol, rhs_norm),
    }
}

/// `K + ν_1² I`. The free ring is singular on the constant cosine, so every
/// mode is shifted by the first positive Matsubara stiffness.
fn free_ring_stiffness(beta: f64, k: usize, n_dof: usize) -> Result<Vec<f64>, SiError> {
    let gap = kinetic_y(beta, 1);
    if !(gap > 0.0) {
        return Err(SiError::runtime("the free-ring gap is not positive"));
    }
    let mut diag = Vec::with_capacity(k * n_dof);
    for mode in 0..k {
        // Absolute value keeps the shift positive definite when a
        // Matsubara weight and the gap have opposite sign.
        let stiff = (kinetic_y(beta, mode) + gap).abs();
        if !(stiff > 0.0) {
            return Err(SiError::runtime("the free-ring stiffness is not positive"));
        }
        for _atom in 0..n_dof {
            diag.push(stiff);
        }
    }
    Ok(diag)
}

fn project_out_many(vector: &mut [f64], modes: &[Vec<f64>]) {
    for mode in modes {
        let coeff = dot(vector, mode);
        for (slot, basis) in vector.iter_mut().zip(mode) {
            *slot -= coeff * basis;
        }
    }
}

fn ritz_pair(alpha: &[f64], beta: &[f64], built: usize) -> Result<(usize, f64, f64, f64), SiError> {
    if built == 0 {
        return Err(SiError::runtime("Lanczos returned no Ritz values"));
    }
    let mut tri = vec![0.0; built * built];
    for j in 0..built {
        tri[j * built + j] = alpha[j];
        if j + 1 < built {
            tri[j * built + j + 1] = beta[j];
            tri[(j + 1) * built + j] = beta[j];
        }
    }
    let (evals, _) = crate::linalg::eigh(&tri, built)?;
    let mut scale = 0.0_f64;
    for value in &evals {
        let magnitude = finite_norm(value.abs(), "the Ritz-value scale")?;
        if magnitude > scale {
            scale = magnitude;
        }
    }
    let floor = (built as f64) * f64::EPSILON * scale;
    let mut lowest = match evals.first() {
        Some(value) => *value,
        None => return Err(SiError::runtime("Lanczos returned no Ritz values")),
    };
    let mut negative = 0usize;
    let mut closest = 0.0_f64;
    let mut have_closest = false;
    for value in &evals {
        if *value < lowest {
            lowest = *value;
        }
        if *value < -floor {
            negative += 1;
            let magnitude = value.abs();
            if !have_closest || magnitude < closest {
                closest = magnitude;
                have_closest = true;
            }
        }
    }
    Ok((negative, lowest, floor, closest))
}

fn kinetic_y(beta: f64, mode: usize) -> f64 {
    if mode == 0 {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI / beta;
    (omega * mode as f64).powi(2) * (beta / 2.0)
}

/// Put the rigid penalty back to one after a temperature scaling.
fn repin_packed(
    hess: &mut [f64],
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    rigid: bool,
) -> Result<(), SiError> {
    let n = k_count * masses.len();
    if hess.len() != n * n {
        return Ok(());
    }
    let (generators, rank) = rigid_metric(coeff, k_count, beta, masses, motion, rigid)?;
    if rank == 0 {
        return Ok(());
    }
    let mut dense = ndarray::Array2::zeros((n, n));
    for row in 0..n {
        for column in 0..n {
            dense[(row, column)] = hess[row * n + column];
        }
    }
    pin_subspace(&mut dense, &generators, rank);
    for row in 0..n {
        for column in 0..n {
            hess[row * n + column] = dense[(row, column)];
        }
    }
    Ok(())
}

/// The quadrature weight of the potential block is proportional to β.
/// Strip the kinetic diagonal, scale that block, and put the kinetic
/// diagonal of the new period back.
fn retune_action(hess: &mut [f64], k_count: usize, n_dof: usize, beta_old: f64, beta_new: f64) {
    let n = k_count * n_dof;
    if hess.len() != n * n || beta_old == 0.0 || beta_old == beta_new {
        return;
    }
    for mode in 1..k_count {
        let old = kinetic_y(beta_old, mode);
        for atom in 0..n_dof {
            let index = mode * n_dof + atom;
            hess[index * n + index] -= old;
        }
    }
    let scale = beta_new / beta_old;
    for value in hess.iter_mut() {
        *value *= scale;
    }
    for mode in 1..k_count {
        let new = kinetic_y(beta_new, mode);
        for atom in 0..n_dof {
            let index = mode * n_dof + atom;
            hess[index * n + index] += new;
        }
    }
}

fn embed_hessian(
    old: &ActionModel,
    k_new: usize,
    n_dof: usize,
    beta: f64,
    saddle: &[f64],
) -> Result<ActionModel, SiError> {
    let k_old = old.k;
    let n_old = k_old * n_dof;
    let n_new = k_new * n_dof;
    let mut hess = vec![0.0; n_new * n_new];
    for row in 0..n_old {
        for column in 0..n_old {
            hess[row * n_new + column] = old.hess[row * n_old + column];
        }
    }
    let grid = dealias_m(k_new);
    let have_saddle = saddle.len() == n_dof * n_dof;
    for mode in k_old..k_new {
        let omega = kinetic_y(beta, mode);
        let weight = if have_saddle {
            cosine_weight(mode, beta, grid)?
        } else {
            0.0
        };
        for atom in 0..n_dof {
            let diag = mode * n_dof + atom;
            if have_saddle {
                for other in 0..n_dof {
                    let column = mode * n_dof + other;
                    hess[diag * n_new + column] += weight * saddle[atom * n_dof + other];
                }
            }
            hess[diag * n_new + diag] += omega;
        }
    }
    Ok(ActionModel {
        hess,
        k: k_new,
        beta,
        fresh: false,
        anchor_y: Vec::new(),
        transport: None,
    })
}

fn merit(gradient: &[f64]) -> f64 {
    0.5 * gradient.iter().map(|value| value * value).sum::<f64>()
}

/// Supremum of `|gradient|`. A non-finite entry is a refusal, as in the cold
/// corrector: `f64::max` would ignore a `NaN` and an infinite entry would be
/// returned as the peak.
fn inf_norm(gradient: &[f64], quantity: &'static str) -> Result<f64, SiError> {
    let mut peak = 0.0_f64;
    for value in gradient {
        let magnitude = value.abs();
        if !magnitude.is_finite() {
            return Err(SiError::NonFinite {
                quantity: quantity.into(),
            });
        }
        peak = peak.max(magnitude);
    }
    Ok(peak)
}

fn l2(value: &[f64]) -> f64 {
    value
        .iter()
        .map(|component| component * component)
        .sum::<f64>()
        .sqrt()
}

fn distance(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| a - b)
        .map(|d| d * d)
        .sum::<f64>()
        .sqrt()
}

/// Minimiser of the quadratic model of the squared residual along `Bs`.
/// The fraction is below one when the full step overshoots that minimum.
fn cauchy_fraction(gradient: &[f64], predicted: &[f64]) -> Option<f64> {
    let mut slope = 0.0;
    let mut curve = 0.0;
    for (g, h) in gradient.iter().zip(predicted) {
        slope += g * h;
        curve += h * h;
    }
    if !(curve > 0.0 && curve.is_finite() && slope.is_finite()) {
        return None;
    }
    let alpha = -slope / curve;
    if alpha > 0.0 && alpha < 1.0 {
        Some(alpha)
    } else {
        None
    }
}

fn rigid_metric(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    rigid: bool,
) -> Result<(Vec<f64>, usize), SiError> {
    let m = dealias_m(k_count);
    let (q, rank) = galerkin::rigid_generators(coeff, k_count, beta, masses, m, motion, rigid)?;
    if rank == 0 {
        return Ok((q, rank));
    }
    let n = k_count * masses.len();
    let mut metric = vec![0.0; n * rank];
    for i in 0..n {
        let scale = masses[i % masses.len()].sqrt();
        for g in 0..rank {
            metric[i * rank + g] = q[i * rank + g] * scale;
        }
    }
    crate::linalg::orthonormal_span(&metric, n, rank)
}

fn kinetic_weighted(y: &[f64], k: usize, beta: f64, n_dof: usize) -> Vec<f64> {
    let mut out = vec![0.0; y.len()];
    let pi = std::f64::consts::PI;
    for mode in 1..k {
        let factor = (2.0 * pi * pi * (mode as f64) * (mode as f64)) / beta;
        for atom in 0..n_dof {
            let index = mode * n_dof + atom;
            if index < y.len() {
                out[index] = factor * y[index];
            }
        }
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(left, right)| left * right).sum()
}

fn shift_state(y: &[f64], velocity: &[f64], step: f64) -> Vec<f64> {
    y.iter()
        .zip(velocity)
        .map(|(value, slope)| value + step * slope)
        .collect()
}

fn pin_subspace(hess: &mut ndarray::Array2<f64>, q: &[f64], rank: usize) {
    let n = hess.nrows();
    if rank == 0 || q.len() != n * rank {
        return;
    }
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(n);
    for column in 0..n {
        let mut col: Vec<f64> = (0..n).map(|row| hess[(row, column)]).collect();
        crate::linalg::project_out(q, n, rank, &mut col);
        columns.push(col);
    }
    for column in 0..n {
        for row in 0..n {
            hess[(row, column)] = columns[column][row];
        }
    }
    for row in 0..n {
        let mut col: Vec<f64> = (0..n).map(|column| hess[(row, column)]).collect();
        crate::linalg::project_out(q, n, rank, &mut col);
        for column in 0..n {
            hess[(row, column)] = col[column];
        }
    }
    for g in 0..rank {
        for i in 0..n {
            for j in 0..n {
                hess[(i, j)] += q[i * rank + g] * q[j * rank + g];
            }
        }
    }
}

fn projected_state<F>(
    obj: &ActionObjective<'_, F>,
    coeff: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let m = dealias_m(obj.k_count);
    let mut counter = crate::counter::CallCounter::default();
    let mut gate = obj.gate.lock().map_err(|_| poisoned_mutex())?;
    let got = galerkin::galerkin_cc(
        coeff,
        obj.k_count,
        obj.beta,
        obj.masses,
        &mut *gate,
        &mut counter,
        false,
        m,
    )?;
    let (generators, rank) = galerkin::rigid_generators(
        coeff,
        obj.k_count,
        obj.beta,
        obj.masses,
        m,
        obj.motion,
        obj.rigid,
    )?;
    let (projected, _) = galerkin::projected_residual(
        &got.residual,
        obj.k_count,
        obj.n_dof,
        &generators,
        rank,
        obj.masses,
    )?;
    Ok((scale_by_mass(&projected, obj.masses), projected))
}

fn action_value<F>(
    gate: &Mutex<RgpotGate<F>>,
    k_count: usize,
    beta: f64,
    masses: &[f64],
    coeff: &[f64],
    e_ref: f64,
) -> Result<f64, SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let m = dealias_m(k_count);
    let mut counter = crate::counter::CallCounter::default();
    let mut gate = gate.lock().map_err(|_| poisoned_mutex())?;
    let (kinetic, _) = spectral::kinetic_integrals(coeff, k_count, masses.len(), beta, masses);
    Ok(kinetic
        + galerkin::potential_integral(coeff, k_count, beta, &mut *gate, &mut counter, e_ref, m)?)
}

fn protected_direction(mode: &[f64], masses: &[f64], k_count: usize) -> Vec<f64> {
    let d = masses.len();
    if mode.len() != d || k_count < 2 {
        return Vec::new();
    }
    let mut u = vec![0.0; k_count * d];
    let mut norm = 0.0;
    for a in 0..d {
        let value = mode[a] * masses[a].sqrt();
        u[d + a] = value;
        norm += value * value;
    }
    let norm = norm.sqrt();
    if norm == 0.0 {
        return Vec::new();
    }
    for value in &mut u {
        *value /= norm;
    }
    u
}

fn lift(coeff: &[f64], k_from: usize, n_dof: usize, k_to: usize) -> Vec<f64> {
    let mut out = vec![0.0; k_to * n_dof];
    let keep = k_from.min(k_to) * n_dof;
    out[..keep].copy_from_slice(&coeff[..keep]);
    out
}

struct ModeScale {
    /// Positive square-root scales of `|ω I + w H|`, one per degree of freedom.
    scale: Vec<f64>,
    vectors: Vec<f64>,
}

#[derive(Clone)]
struct ActionPreconditioner {
    hessian: Vec<f64>,
    blocks: Vec<ModeScale>,
    beta: f64,
    k: usize,
}

impl Clone for ModeScale {
    fn clone(&self) -> Self {
        Self {
            scale: self.scale.clone(),
            vectors: self.vectors.clone(),
        }
    }
}

impl ActionPreconditioner {
    fn refactor(&mut self, beta: f64, k: usize, masses: &[f64]) -> Result<(), SiError> {
        let d = masses.len();
        let m = dealias_m(k);
        let floor = kinetic_y(beta, 1);
        self.blocks.clear();
        for mode in 0..k {
            let omega = kinetic_y(beta, mode);
            let weight = cosine_weight(mode, beta, m)?;
            let mut block = vec![0.0; d * d];
            for row in 0..d {
                for column in 0..d {
                    if self.hessian.len() == d * d {
                        block[row * d + column] += weight * self.hessian[row * d + column];
                    }
                }
                block[row * d + row] += omega;
            }
            // The Bunch-Kaufman factor is the same operator MINRES preconditions with.
            let _ = crate::linalg::factor_symmetric(&block, d);
            let (evals, vectors) = crate::linalg::eigh(&block, d)?;
            let mut scale = vec![0.0; d];
            for (slot, lambda) in scale.iter_mut().zip(&evals) {
                let magnitude = lambda.abs();
                let kept = if floor > 0.0 && magnitude < floor {
                    floor
                } else {
                    magnitude
                };
                *slot = if kept > 0.0 { kept.sqrt() } else { 1.0 };
            }
            self.blocks.push(ModeScale { scale, vectors });
        }
        self.beta = beta;
        self.k = k;
        Ok(())
    }

    fn inv_sqrt(&self, direction: &[f64]) -> Vec<f64> {
        self.map_scales(direction, true)
    }

    fn apply(&self, direction: &[f64]) -> Vec<f64> {
        self.map_scales(direction, false)
    }

    fn map_scales(&self, direction: &[f64], inverse: bool) -> Vec<f64> {
        let mut out = vec![0.0; direction.len()];
        for (mode, block) in self.blocks.iter().enumerate() {
            let d = block.scale.len();
            let start = mode * d;
            if start >= direction.len() {
                break;
            }
            let end = (start + d).min(direction.len());
            let width = end - start;
            let mut coords = vec![0.0; d];
            for column in 0..d {
                let mut sum = 0.0;
                for row in 0..width {
                    sum += block.vectors[row * d + column] * direction[start + row];
                }
                let scale = block.scale[column];
                coords[column] = if inverse {
                    if scale == 0.0 {
                        sum
                    } else {
                        sum / scale
                    }
                } else {
                    sum * scale * scale
                };
            }
            for row in 0..width {
                let mut sum = 0.0;
                for column in 0..d {
                    sum += block.vectors[row * d + column] * coords[column];
                }
                out[start + row] = sum;
            }
        }
        out
    }
}

fn cosine_weight(mode: usize, beta: f64, m: usize) -> Result<f64, SiError> {
    let (theta, _, weights) = galerkin::cc_grid(m, beta)?;
    let mut weight = 0.0;
    for (angle, sample) in theta.iter().zip(&weights) {
        let ordinate = (angle * mode as f64).cos();
        weight += sample * ordinate * ordinate;
    }
    Ok(weight)
}

fn residual_parts<F>(
    gate: &Mutex<RgpotGate<F>>,
    k: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    rigid: bool,
    y: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, usize), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let coeff = to_physical(y, masses);
    let m = dealias_m(k);
    let mut counter = crate::counter::CallCounter::default();
    let mut locked = gate.lock().map_err(|_| poisoned_mutex())?;
    let got = galerkin::galerkin_cc(
        &coeff,
        k,
        beta,
        masses,
        &mut *locked,
        &mut counter,
        false,
        m,
    )?;
    drop(locked);
    let raw = scale_by_mass(&got.residual, masses);
    let (generators, rank) = rigid_metric(&coeff, k, beta, masses, motion, rigid)?;
    let mut projected = raw.clone();
    crate::linalg::project_out(&generators, projected.len(), rank, &mut projected);
    Ok((projected, raw, generators, rank))
}

fn central_product<F>(
    gate: &Mutex<RgpotGate<F>>,
    k: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    rigid: bool,
    y: &[f64],
    _center: &[f64],
    generators: &[f64],
    rank: usize,
    direction: &[f64],
) -> Result<(Vec<f64>, u64), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let step = difference_step(direction);
    if step == 0.0 {
        return Ok((vec![0.0; y.len()], 0));
    }
    let mut plus = y.to_vec();
    let mut minus = y.to_vec();
    for ((up, down), component) in plus.iter_mut().zip(minus.iter_mut()).zip(direction) {
        *up += step * component;
        *down -= step * component;
    }
    let before = gate_calls(gate);
    let (_, upper, _, _) = residual_parts(gate, k, beta, masses, motion, rigid, &plus)?;
    let (_, lower, _, _) = residual_parts(gate, k, beta, masses, motion, rigid, &minus)?;
    let calls = gate_calls(gate) - before;
    let mut product: Vec<f64> = upper
        .iter()
        .zip(&lower)
        .map(|(next, prev)| (next - prev) / (2.0 * step))
        .collect();
    crate::linalg::project_out(generators, product.len(), rank, &mut product);
    Ok((product, calls))
}

fn difference_step(direction: &[f64]) -> f64 {
    let height = l2(direction);
    if height == 0.0 {
        return 0.0;
    }
    // Central-difference balance: truncation O(h²) against rounding, for a
    // unit third derivative of the residual.
    f64::EPSILON.cbrt() / height
}

/// Compress a cosine series from `beta_from` onto the longer period
/// `beta_to` and re-expand it. Past the warm half-period the path holds
/// the warm endpoint, which is the prolongation in reduced time.
fn prolong_reduced(
    coeff: &[f64],
    k_from: usize,
    n_dof: usize,
    beta_from: f64,
    beta_to: f64,
    k_to: usize,
) -> Result<Vec<f64>, SiError> {
    let m = dealias_m(k_to.max(k_from).max(2));
    let (theta, _, _) = galerkin::cc_grid(m, beta_to)?;
    let ratio = if beta_from == 0.0 {
        1.0
    } else {
        beta_to / beta_from
    };
    let mut samples = vec![0.0; (m + 1) * n_dof];
    for (j, &angle) in theta.iter().enumerate() {
        let stretched = angle * ratio;
        let sample = if stretched <= std::f64::consts::PI {
            cosine_row(coeff, k_from, n_dof, stretched)
        } else {
            cosine_row(coeff, k_from, n_dof, std::f64::consts::PI)
        };
        samples[j * n_dof..(j + 1) * n_dof].copy_from_slice(&sample);
    }
    analyze_cosines(&samples, m, k_to, n_dof)
}

/// Bit-identical to the pre-migration prolongation path (`wave[k].re / len`).
fn analyze_cosines(samples: &[f64], m: usize, k: usize, d: usize) -> Result<Vec<f64>, SiError> {
    use rustfft::num_complex::Complex;

    let len = 2 * m;
    if m < 2 {
        return Ok(vec![0.0; k * d]);
    }
    crate::fft::with_forward_plan(len, |plan| {
        let mut out = vec![0.0; k * d];
        let mut wave = vec![Complex::new(0.0, 0.0); len];
        for atom in 0..d {
            wave[0] = Complex::new(samples[atom], 0.0);
            if m * d + atom < samples.len() {
                wave[m] = Complex::new(samples[m * d + atom], 0.0);
            }
            for t in 1..m {
                let value = samples[t * d + atom];
                wave[t] = Complex::new(value, 0.0);
                wave[len - t] = Complex::new(value, 0.0);
            }
            plan.process(&mut wave);
            out[atom] = wave[0].re / len as f64;
            for mode in 1..k.min(m) {
                out[mode * d + atom] = 2.0 * wave[mode].re / len as f64;
            }
        }
        out
    })
}

fn cosine_row(coeff: &[f64], k: usize, n_dof: usize, theta: f64) -> Vec<f64> {
    let mut row = vec![0.0; n_dof];
    let modes = k.min(coeff.len() / n_dof.max(1));
    for mode in 0..modes {
        let weight = (theta * mode as f64).cos();
        for atom in 0..n_dof {
            row[atom] += weight * coeff[mode * n_dof + atom];
        }
    }
    row
}

#[cfg(test)]
mod orbit_tests {
    use super::*;
    use crate::newton::NewtonHistory;

    #[test]
    fn finite_norm_passes_a_number_and_types_the_refusal() {
        assert_eq!(
            finite_norm(2.5, "the probe").expect("finite").to_bits(),
            2.5_f64.to_bits()
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    finite_norm(bad, "the probe"),
                    Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("the probe")
                    })
                ),
                "{bad}"
            );
        }
    }

    #[test]
    fn weighted_step_norms_refuse_a_non_finite_step() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = weighted_step_norms(&[1.0, bad], &[1.0], 1.0);
            assert!(matches!(result, Err(SiError::NonFinite { .. })), "{bad}");
        }
        let overflow = weighted_step_norms(&[1.0e200, 1.0e200], &[1.0], 1.0);
        assert!(matches!(overflow, Err(SiError::NonFinite { .. })));
        let (peak, plain, weighted) =
            weighted_step_norms(&[3.0, -4.0], &[4.0], 0.5).expect("a finite step has finite norms");
        assert_eq!(peak, 1.0);
        assert!((plain - 1.25).abs() <= 4.0 * f64::EPSILON);
        assert!((weighted - 2.5).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn action_infinity_norm_refuses_a_non_finite_entry() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = inf_norm(&[1.0, bad, 2.0], "the probe");
            assert!(
                matches!(
                    result,
                    Err(SiError::NonFinite {
                        quantity: std::borrow::Cow::Borrowed("the probe")
                    })
                ),
                "{bad}"
            );
        }
        assert_eq!(inf_norm(&[], "the probe").expect("empty").to_bits(), 0);
        assert_eq!(
            inf_norm(&[-1.5, 3.5, -2.0], "the probe").expect("finite"),
            3.5
        );
    }

    #[test]
    fn saddle_newton_rejects_an_all_nan_gradient() {
        let gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![f64::NAN; x.len()])));
        let mut climb = TemperatureClimb::new(
            gate,
            &[1.0],
            crate::spectral::ExternalMotion::None,
            0.0,
            vec![0.0, 0.1],
            2,
            &[1.0],
        );
        assert!(matches!(climb.at_beta(2.0), Err(SiError::NonFinite { .. })));
    }

    #[test]
    fn krylov_orbit_rejects_an_all_nan_gradient() {
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![f64::NAN; x.len()])));
        gate.set_product(|_x, v| Ok(v.to_vec()));
        let mut climb = TemperatureClimb::new(
            gate,
            &[1.0],
            crate::spectral::ExternalMotion::None,
            0.0,
            vec![0.0, 0.1],
            2,
            &[],
        );
        climb.set_method(OrbitMethod::Krylov);
        climb.set_saddle(&[0.0]);
        assert!(matches!(climb.at_beta(2.0), Err(SiError::NonFinite { .. })));
        assert!(climb.newton_history().is_empty());
    }

    #[test]
    fn open_direction_rejects_an_all_nan_true_residual() {
        let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
        gate.set_product(|_x, v| Ok(vec![f64::NAN; v.len()]));
        let climb = TemperatureClimb::new(
            gate,
            &[1.0],
            crate::spectral::ExternalMotion::None,
            0.0,
            vec![0.0, 0.1],
            2,
            &[],
        );
        let result = climb.open_direction(&[0.0, 0.1], 2.0, &[1.0, 1.0], 1e-6, &[]);
        assert!(
            matches!(result, Err(SiError::NonFinite { .. })),
            "{:?}",
            result.err()
        );
    }

    #[test]
    fn prolongation_matches_raw_fft_analyze_not_cc_project_rescale() {
        let d = 18usize;
        let k = 12usize;
        let m = dealias_m(k);
        let beta = 3.7;
        let samples: Vec<f64> = (0..(m + 1) * d)
            .map(|i| ((i as f64) * 0.13 + beta).sin())
            .collect();
        let raw = analyze_cosines(&samples, m, k, d).expect("analyze");
        let mut via_cc = crate::dct::cc_project(&samples, m, k, d, beta).expect("cc_project");
        for kk in 0..k.min(m) {
            let scale = if kk == 0 { 1.0 / beta } else { 2.0 / beta };
            for a in 0..d {
                via_cc[kk * d + a] *= scale;
            }
        }
        let mut worst = 0.0_f64;
        for (a, b) in raw.iter().zip(&via_cc) {
            worst = worst.max((a - b).abs());
        }
        assert!(
            worst <= 4.0 * f64::EPSILON,
            "analyze vs cc_project rescale worst {worst}"
        );
    }

    #[test]
    fn prolongation_at_fixed_period_recovers_the_series() -> Result<(), SiError> {
        let d = 2;
        let k = 3;
        let mut coeff = vec![0.0; k * d];
        coeff[0] = 0.4;
        coeff[d] = -0.2;
        coeff[2 * d + 1] = 0.15;
        let back = prolong_reduced(&coeff, k, d, 2.0, 2.0, k)?;
        let scale = sup_abs(coeff.iter().copied());
        let bound = f64::EPSILON.sqrt() * scale.max(1.0) * k as f64;
        for (got, want) in back.iter().zip(&coeff) {
            assert!((got - want).abs() <= bound, "{got} {want} {bound}");
        }
        Ok(())
    }

    #[test]
    fn krylov_orbit_meets_the_action_tolerance() {
        let masses = [1.0];
        let coeff = vec![0.0, 0.2];
        let mut gate = RgpotGate::new(|x: &[f64]| {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; x.len()];
            for (slot, value) in gradient.iter_mut().zip(x) {
                energy += 0.5 * value * value;
                *slot = *value;
            }
            Ok((energy, gradient))
        });
        gate.set_product(|_x, v| Ok(v.to_vec()));
        let mut climb = TemperatureClimb::new(
            gate,
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            coeff,
            2,
            &[],
        );
        climb.set_method(OrbitMethod::Krylov);
        climb.set_saddle(&[0.0]);
        let report = climb.at_beta(2.0).expect("krylov orbit");
        assert!(
            report.grad_norm <= action_tolerance(),
            "{}",
            report.grad_norm
        );
    }

    /// Inf norm of the mass-weighted action gradient of a one-dimensional
    /// orbit, by direct sums over the Clenshaw–Curtis nodes.
    fn naive_weighted_residual(
        coeff: &[f64],
        k: usize,
        beta: f64,
        mass: f64,
        slope: impl Fn(f64) -> f64,
    ) -> f64 {
        let m = dealias_m(k);
        let (theta, _, weights) = galerkin::cc_grid(m, beta).expect("quadrature grid");
        let omega = 2.0 * std::f64::consts::PI / beta;
        let mut worst = 0.0_f64;
        for mode in 0..k {
            let mut total = 0.0;
            for (angle, weight) in theta.iter().zip(&weights) {
                let mut position = 0.0;
                for (index, value) in coeff.iter().enumerate() {
                    position += value * (angle * index as f64).cos();
                }
                total += weight * (angle * mode as f64).cos() * slope(position);
            }
            total += mass * (omega * mode as f64).powi(2) * (beta / 2.0) * coeff[mode];
            let magnitude = (total / mass.sqrt()).abs();
            assert!(!magnitude.is_nan());
            if magnitude > worst {
                worst = magnitude;
            }
        }
        worst
    }

    fn quartic_surface(x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let mut energy = 0.0;
        let mut gradient = vec![0.0; x.len()];
        for (slot, value) in gradient.iter_mut().zip(x) {
            energy += 0.5 * value * value + 0.125 * value.powi(4);
            *slot = value + 0.5 * value.powi(3);
        }
        Ok((energy, gradient))
    }

    type QuarticSurface = fn(&[f64]) -> Result<(f64, Vec<f64>), SiError>;

    fn quartic_climb(mass: f64, coeff: Vec<f64>) -> TemperatureClimb<QuarticSurface> {
        let mut gate = RgpotGate::new(quartic_surface as QuarticSurface);
        gate.set_product(|x, v| {
            Ok(x.iter()
                .zip(v)
                .map(|(point, direction)| (1.0 + 1.5 * point * point) * direction)
                .collect())
        });
        let mut climb = TemperatureClimb::new(
            gate,
            &[mass],
            crate::spectral::ExternalMotion::None,
            0.0,
            coeff,
            3,
            &[],
        );
        climb.set_method(OrbitMethod::Krylov);
        climb.set_saddle(&[0.0]);
        climb
    }

    /// A quadratic action is solved by one full step, whose norms follow from
    /// the start and end coefficients.
    #[test]
    fn krylov_orbit_reports_the_norms_of_its_single_step() {
        let mass = 2.5;
        let mut gate = RgpotGate::new(|x: &[f64]| {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; x.len()];
            for (slot, value) in gradient.iter_mut().zip(x) {
                energy += 0.5 * value * value;
                *slot = *value;
            }
            Ok((energy, gradient))
        });
        gate.set_product(|_x, v| Ok(v.to_vec()));
        let start = vec![0.0, 0.2, -0.1];
        let mut climb = TemperatureClimb::new(
            gate,
            &[mass],
            crate::spectral::ExternalMotion::None,
            0.0,
            start.clone(),
            3,
            &[],
        );
        climb.set_method(OrbitMethod::Krylov);
        climb.set_saddle(&[0.0]);
        let report = climb.at_beta(2.0).expect("quadratic orbit");
        let history = climb.newton_history();
        assert_eq!(history.len(), 1);
        let record = &history[0];
        let end = climb.coefficients();
        let delta: Vec<f64> = end
            .iter()
            .zip(&start)
            .map(|(after, before)| after - before)
            .collect();
        let state_two = delta.iter().map(|value| value * value).sum::<f64>().sqrt();
        let mut peak = 0.0_f64;
        for value in &delta {
            let magnitude = value.abs();
            assert!(!magnitude.is_nan());
            if magnitude > peak {
                peak = magnitude;
            }
        }
        let bound = 64.0 * f64::EPSILON * state_two;
        assert!(
            (record.state_step_norm - state_two).abs() <= bound,
            "{} {state_two}",
            record.state_step_norm
        );
        assert!((record.step_norm - peak).abs() <= bound);
        assert!((record.weighted_step_norm - mass.sqrt() * state_two).abs() <= 4.0 * bound);
        assert_eq!(record.step_metric, StepMetric::CoefficientInfinity);
        assert_eq!(record.line_search, Some(1.0));
        assert!(record.accepted);
        assert_eq!(record.krylov_solver, Some(KrylovSolver::Minres));
        assert_eq!(record.linear_residual, LinearResidual::MinresEstimate);
        assert!(record.krylov_iterations > 0);
        let relative = record
            .krylov_final_relative_residual
            .expect("a Krylov solve ran");
        assert!(relative.is_finite() && relative >= 0.0);
        assert_eq!(relative, record.relative_residual);
        assert!(record.gmres_final_relative_residual().is_none());
        assert_eq!(record.residual_norm, report.grad_norm);
        let independent = naive_weighted_residual(end, 3, 2.0, mass, |x| x);
        assert!(
            (record.solver_residual_norm() - independent).abs() <= 1e-13,
            "{} {independent}",
            record.residual_norm
        );
    }

    #[test]
    fn linear_log_fields_follow_the_solves_noted_since_reset() {
        let log = LinearLog::default();
        assert!(matches!(log.fields(), Err(SiError::Runtime(_))));
        let first = KrylovTrace {
            iterations: 3,
            residual: 1.0e-9,
            bnorm: 2.0,
            estimated: true,
        };
        let second = KrylovTrace {
            iterations: 2,
            residual: 4.0e-9,
            bnorm: 2.0,
            estimated: true,
        };
        log.note(first, KrylovSolver::Minres);
        log.note(second, KrylovSolver::Minres);
        let fields = log.fields().expect("two solves were noted");
        assert_eq!(fields.iterations, 5);
        assert_eq!(fields.residual, LinearResidual::MinresEstimate);
        assert_eq!(fields.relative, 2.0e-9);
        assert_eq!(fields.krylov_final, Some(2.0e-9));
        assert_eq!(fields.solver, Some(KrylovSolver::Minres));

        log.measured.set(Some(3.0e-10));
        let fields = log.fields().expect("a measured residual");
        assert_eq!(fields.iterations, 5);
        assert_eq!(fields.residual, LinearResidual::True);
        assert_eq!(fields.relative, 3.0e-10);
        assert_eq!(fields.krylov_final, Some(3.0e-10));
        assert_eq!(fields.solver, Some(KrylovSolver::Minres));

        log.reset();
        assert!(log.measured.get().is_none());
        assert!(matches!(log.fields(), Err(SiError::Runtime(_))));
        log.note(KrylovTrace::exact_zero(), KrylovSolver::Minres);
        let fields = log.fields().expect("a zero right-hand side was noted");
        assert_eq!(fields.iterations, 0);
        assert_eq!(fields.residual, LinearResidual::True);
        assert_eq!(fields.relative, 0.0);
        assert_eq!(fields.krylov_final, None);
        assert_eq!(fields.solver, None);

        log.reset();
        log.note(second, KrylovSolver::Gmres);
        let fields = log.fields().expect("a GMRES solve was noted");
        assert_eq!(fields.iterations, 2);
        assert_eq!(fields.residual, LinearResidual::GmresEstimate);
        assert_eq!(fields.solver, Some(KrylovSolver::Gmres));
    }

    /// The saddle Newton (a protected direction) on an anharmonic action
    /// records every step it takes. The last residual is the one an
    /// independent evaluation gives at the final coefficients.
    #[test]
    fn saddle_newton_history_matches_an_independent_residual() {
        let mass = 1.7;
        let start = vec![0.0, 0.9, -0.4];
        let mut gate = RgpotGate::new(quartic_surface as QuarticSurface);
        gate.set_product(|x, v| {
            Ok(x.iter()
                .zip(v)
                .map(|(point, direction)| (1.0 + 1.5 * point * point) * direction)
                .collect())
        });
        let mut climb = TemperatureClimb::new(
            gate,
            &[mass],
            crate::spectral::ExternalMotion::None,
            0.0,
            start.clone(),
            3,
            &[1.0],
        );
        let report = climb.at_beta(2.0).expect("saddle Newton orbit");
        let history = climb.newton_history().to_vec();
        assert_eq!(history.len(), 3);
        for (index, record) in history.iter().enumerate() {
            assert_eq!(record.iteration, index);
            assert!(record.accepted);
            assert_eq!(record.step_metric, StepMetric::CoefficientInfinity);
            assert_eq!(record.tolerance, action_tolerance());
            assert!(record.residual_norm.is_finite() && record.residual_norm > 0.0);
            assert!(record.step_norm > 0.0 && record.state_step_norm >= record.step_norm);
            assert!(
                (record.weighted_step_norm - mass.sqrt() * record.state_step_norm).abs()
                    <= 8.0 * f64::EPSILON * record.state_step_norm
            );
            assert_eq!(record.line_search, Some(1.0));
            let radius = record
                .trust_radius
                .expect("the saddle Newton holds a radius");
            assert!(radius.is_finite() && radius > 0.0);
            assert!(record.krylov_iterations > 0);
            assert_eq!(record.krylov_solver, Some(KrylovSolver::Minres));
            assert_eq!(record.linear_residual, LinearResidual::True);
            let relative = record
                .krylov_final_relative_residual
                .expect("a Krylov solve ran");
            assert_eq!(relative, record.relative_residual);
            assert!(relative.is_finite() && relative < 1.0);
            assert!(record.gmres_final_relative_residual().is_none());
        }
        for pair in history.windows(2) {
            assert!(pair[1].residual_norm < pair[0].residual_norm);
        }
        let last = history.last().expect("a step was taken");
        assert_eq!(last.residual_norm, report.grad_norm);
        assert!(last.residual_norm <= action_tolerance());
        let independent =
            naive_weighted_residual(climb.coefficients(), 3, 2.0, mass, |x| x + 0.5 * x * x * x);
        assert!(
            (last.residual_norm - independent).abs() <= 1e-12,
            "{} {independent}",
            last.residual_norm
        );
        let net = climb
            .coefficients()
            .iter()
            .zip(&start)
            .map(|(after, before)| (after - before) * (after - before))
            .sum::<f64>()
            .sqrt();
        let travelled: f64 = history.iter().map(|record| record.state_step_norm).sum();
        assert!(
            travelled >= net * (1.0 - 1e-12) && travelled <= 1.15 * net,
            "{travelled} {net}"
        );

        let y = to_weighted(&climb.coeff, &climb.masses);
        let zero = vec![0.0; y.len()];
        let mut rhs = zero.clone();
        rhs[0] = 0.5 * action_tolerance();
        climb.linear.reset();
        let step = climb
            .drive_true_residual(&y, 2.0, &rhs, 0.5, zero.clone())
            .expect("a residual inside the action tolerance");
        assert_eq!(step, zero);
        let measured = climb
            .linear
            .measured
            .get()
            .expect("a nonzero right-hand side");
        assert!((measured - 1.0).abs() <= 1e-9, "{measured}");
        climb
            .drive_true_residual(&y, 2.0, &zero, 0.5, zero.clone())
            .expect("a zero right-hand side");
        assert_eq!(climb.linear.measured.get(), None);
    }

    /// An anharmonic action takes several steps. The last residual is the one
    /// an independent evaluation gives at the final coefficients, and the steps
    /// add up to at least the net displacement.
    #[test]
    fn krylov_orbit_history_matches_an_independent_residual() {
        let mass = 1.7;
        let start = vec![0.0, 0.9, -0.4];
        let mut climb = quartic_climb(mass, start.clone());
        let report = climb.at_beta(2.0).expect("quartic orbit");
        let history = climb.newton_history().to_vec();
        assert!(history.len() >= 2, "{}", history.len());
        for (index, record) in history.iter().enumerate() {
            assert_eq!(record.iteration, index);
            assert!(record.residual_norm.is_finite() && record.step_norm.is_finite());
            assert!(record.state_step_norm >= record.step_norm);
            assert!(
                (record.weighted_step_norm - mass.sqrt() * record.state_step_norm).abs()
                    <= 8.0 * f64::EPSILON * record.state_step_norm
            );
            assert!(record.krylov_final_relative_residual.is_some());
        }
        let last = history.last().expect("a step was taken");
        assert_eq!(last.residual_norm, report.grad_norm);
        let independent =
            naive_weighted_residual(climb.coefficients(), 3, 2.0, mass, |x| x + 0.5 * x * x * x);
        assert!(
            (last.residual_norm - independent).abs() <= 1e-12,
            "{} {independent}",
            last.residual_norm
        );
        let net = climb
            .coefficients()
            .iter()
            .zip(&start)
            .map(|(after, before)| (after - before).powi(2))
            .sum::<f64>()
            .sqrt();
        let travelled: f64 = history
            .iter()
            .filter(|record| record.accepted)
            .map(|record| record.state_step_norm)
            .sum();
        assert!(travelled + 1e-12 >= net, "{travelled} {net}");
        let split = climb.split();
        let iterations: usize = history.iter().map(|record| record.krylov_iterations).sum();
        let products = (iterations + history.len()) as u64;
        assert_eq!(split.products, 2 * history.len() as u64);
        assert!(split.product_forces > 0);
        assert_eq!(split.product_forces % products, 0, "{split:?}");
        assert_eq!(history.solver_residual_norms().len(), history.len());
        assert_eq!(climb.take_newton_history().len(), history.len());
        assert!(climb.newton_history().is_empty());
    }

    #[test]
    fn public_climb_rates_refuse_a_zero_index_path() {
        let masses = [1.0];
        let coeff = vec![0.0, 0.2];
        let mut gate = RgpotGate::new(|x: &[f64]| {
            let energy = x.iter().map(|value| 0.5 * value * value).sum();
            Ok((energy, x.to_vec()))
        });
        gate.set_product(|_x, v| Ok(v.to_vec()));
        let mut climb = TemperatureClimb::new(
            gate,
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            coeff,
            2,
            &[],
        );
        match climb.orbit_log(2.0, 0) {
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            }) => {}
            Err(error) => panic!("zero-index orbit log returned {error}"),
            Ok(_) => panic!("zero-index orbit log was accepted"),
        }
        match climb.prefactor(2.0, 0) {
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            }) => {}
            Err(error) => panic!("zero-index prefactor returned {error}"),
            Ok(_) => panic!("zero-index prefactor was accepted"),
        }
    }

    #[test]
    fn public_climb_rates_accept_an_index_one_path() {
        let masses = [1.0];
        let coeff = vec![0.0, 0.2];
        let mut gate = RgpotGate::new(|x: &[f64]| {
            let energy = x.iter().map(|value| -0.5 * value * value).sum();
            Ok((energy, x.iter().map(|value| -*value).collect()))
        });
        gate.set_product(|_x, v| Ok(v.iter().map(|value| -*value).collect()));
        let climb = TemperatureClimb::new(
            gate,
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            coeff.clone(),
            2,
            &[],
        );
        climb
            .certify_orbit_index(&coeff, 2, 1.0)
            .expect("index-one climb orbit");
    }

    #[test]
    fn split_preconditioner_recovers_a_newton_step() -> Result<(), SiError> {
        let masses = [1.0, 1.0];
        let mut precond = ActionPreconditioner {
            hessian: vec![4.0, 0.0, 0.0, -2.0],
            blocks: Vec::new(),
            beta: 2.0,
            k: 0,
        };
        precond.refactor(2.0, 1, &masses)?;
        let weight = cosine_weight(0, 2.0, dealias_m(1))?;
        let apply_j = |v: &[f64]| vec![weight * 4.0 * v[0], weight * -2.0 * v[1]];
        let residual = apply_j(&[1.0, 1.0]);
        let mut rhs = precond.inv_sqrt(&residual);
        for component in &mut rhs {
            *component = -*component;
        }
        let scale = l2(&rhs);
        let tol = (rhs.len() as f64) * f64::EPSILON * scale;
        let solved = linear_solution(
            galerkin::minres_solve(
                |direction| {
                    let z = precond.inv_sqrt(direction);
                    Ok(precond.inv_sqrt(&apply_j(&z)))
                },
                &rhs,
                tol,
            )
            .expect("preconditioned Newton step"),
            tol,
            l2(&rhs),
        )
        .expect("resolved Newton step");
        let delta = precond.inv_sqrt(&solved);
        let bound = (rhs.len() as f64) * f64::EPSILON * scale;
        for (got, want) in delta.iter().zip(&[-1.0_f64, -1.0]) {
            assert!(
                (got - want).abs() <= bound,
                "got {got} want {want} delta {delta:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn retune_scales_the_potential_and_replaces_the_kinetic() {
        let beta_old = 2.0;
        let beta_new = 4.0;
        let potential = 2.0;
        let mut hess = vec![potential, 0.5, 0.5, potential + kinetic_y(beta_old, 1)];
        retune_action(&mut hess, 2, 1, beta_old, beta_new);
        let scale = beta_new / beta_old;
        let bound = f64::EPSILON.sqrt() * potential * scale;
        assert!((hess[0] - potential * scale).abs() <= bound, "{}", hess[0]);
        assert!((hess[1] - 0.5 * scale).abs() <= bound, "{}", hess[1]);
        assert!((hess[2] - 0.5 * scale).abs() <= bound, "{}", hess[2]);
        let diagonal = potential * scale + kinetic_y(beta_new, 1);
        assert!(
            (hess[3] - diagonal).abs() <= bound,
            "{} {diagonal}",
            hess[3]
        );
    }

    #[test]
    fn embed_keeps_the_resolved_block_and_opens_the_new_mode() -> Result<(), SiError> {
        let old = ActionModel {
            hess: vec![4.0],
            k: 1,
            beta: 2.0,
            fresh: true,
            anchor_y: Vec::new(),
            transport: None,
        };
        let saddle = [3.0];
        let embedded = embed_hessian(&old, 2, 1, 2.0, &saddle)?;
        assert_eq!(embedded.k, 2);
        assert!((embedded.hess[0] - 4.0).abs() <= f64::EPSILON.sqrt());
        let weight = cosine_weight(1, 2.0, dealias_m(2))?;
        let opened = weight * saddle[0] + kinetic_y(2.0, 1);
        assert!(
            (embedded.hess[3] - opened).abs() <= f64::EPSILON.sqrt() * opened.abs().max(1.0),
            "{} {opened}",
            embedded.hess[3]
        );
        Ok(())
    }

    #[test]
    fn continuation_reuses_the_action_hessian() {
        let masses = [1.0];
        let coeff = vec![0.0, 0.2];
        let mut gate = RgpotGate::new(|x: &[f64]| {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; x.len()];
            for (slot, value) in gradient.iter_mut().zip(x) {
                energy += 0.5 * value * value;
                *slot = *value;
            }
            Ok((energy, gradient))
        });
        gate.set_product(|_x, v| Ok(v.to_vec()));
        let mut climb = TemperatureClimb::new(
            gate,
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            coeff,
            2,
            &[],
        );
        climb.set_saddle(&[0.0]);
        let warm = climb.at_beta(2.0).expect("warm orbit");
        assert!(warm.grad_norm <= action_tolerance(), "{}", warm.grad_norm);
        let built = climb.split().rebuilds;
        let cold = climb.at_beta(4.0).expect("cold orbit");
        assert!(cold.grad_norm <= action_tolerance(), "{}", cold.grad_norm);
        assert_eq!(climb.split().rebuilds, built);
    }
}

#[cfg(test)]
mod fail_closed_tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn residual_exceeds_tolerance_flags_nan_and_overshoot() {
        let tol = 1e-6;
        assert!(residual_exceeds_tolerance(f64::NAN, tol));
        assert!(residual_exceeds_tolerance(tol * 10.0, tol));
        assert!(!residual_exceeds_tolerance(tol, tol));
        assert!(!residual_exceeds_tolerance(tol * 0.5, tol));
    }

    #[test]
    fn bound_objective_latches_surface_error() {
        let gate = RgpotGate::new(|_: &[f64]| Err(SiError::runtime("forced failure")));
        let obj = BoundObjective::new(gate, 1);
        let x = Array1::from_vec(vec![0.0]);
        assert!(obj.eval(x.view()).is_nan());
        assert!(latched_error(&obj.error).is_err());
    }

    #[test]
    fn warm_until_errors_when_gradient_never_converges() {
        let gate = RgpotGate::new(|_: &[f64]| Ok((0.0, vec![1.0])));
        let obj = BoundObjective::new(gate, 1);
        let mut session =
            WarmSession::minimum(1, crate::spectral::ExternalMotion::None).expect("session");
        session.control.gtol = 1e-12;
        let mut x = Array1::from_vec(vec![0.0]);
        match session.until(&obj, &mut x, false) {
            Err(SiError::OptimizerNotConverged { grad_norm, gtol }) => {
                assert!(grad_norm.is_finite() && grad_norm > gtol);
            }
            other => panic!("expected OptimizerNotConverged, got {other:?}"),
        }
    }

    #[test]
    fn action_hessian_is_nan_when_galerkin_cc_fails() {
        let masses = [1.0];
        let error = Mutex::new(None);
        let gate = Mutex::new(RgpotGate::new(|x: &[f64]| {
            let gradient = vec![0.0; x.len()];
            Ok((0.0, gradient))
        }));
        let obj = ActionObjective {
            gate: &gate,
            error: &error,
            k_count: 2,
            n_dof: 1,
            beta: -1.0,
            masses: &masses,
            motion: crate::spectral::ExternalMotion::None,
            rigid: true,
            e_ref: 0.0,
            bounds: open_bounds(2),
        };
        let x = Array1::from_vec(vec![0.1, 0.2]);
        let hess = obj.hessian(x.view());
        assert!(hess.iter().all(|v| v.is_nan()));
        assert!(latched_error(&error).is_err());
    }

    #[test]
    fn sup_abs_detects_nan_for_open_direction_scale() {
        assert!(sup_abs([1.0, f64::NAN, 2.0]).is_nan());
    }

    fn assert_refused<T: std::fmt::Debug>(got: Result<T, SiError>) {
        match got {
            Err(SiError::Runtime(text)) if text == "surface refused" => {}
            other => panic!("expected the surface refusal, got {other:?}"),
        }
    }

    fn assert_negative_beta<T: std::fmt::Debug>(got: Result<T, SiError>) {
        match got {
            Err(SiError::Spectral(gauss_jacobi_quad::SpectralError::Positive { name, value }))
                if name == "half-period beta" && value == -1.0 => {}
            other => panic!("expected the latched beta refusal, got {other:?}"),
        }
    }

    fn harmonic(x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let energy = x.iter().map(|value| 0.5 * value * value).sum();
        Ok((energy, x.to_vec()))
    }

    #[test]
    fn relax_minimum_reports_the_surface_error_not_rgmin() {
        let gate = RgpotGate::new(|_: &[f64]| Err(SiError::runtime("surface refused")));
        assert_refused(
            relax_minimum(gate, &[0.3], crate::spectral::ExternalMotion::None)
                .map(|(_, x, _, _)| x),
        );
    }

    #[test]
    fn polish_reports_the_latched_error_not_rgmin() {
        let gate = RgpotGate::new(harmonic);
        let mut climb = TemperatureClimb::new(
            gate,
            &[1.0],
            crate::spectral::ExternalMotion::None,
            0.0,
            vec![0.0, 0.2],
            2,
            &[],
        );
        climb.set_method(OrbitMethod::Newton);
        assert_negative_beta(climb.polish(-1.0).map(|report| report.grad_norm));
    }

    #[test]
    fn weighted_residual_reports_the_latched_error() {
        let gate = RgpotGate::new(harmonic);
        let climb = TemperatureClimb::new(
            gate,
            &[1.0],
            crate::spectral::ExternalMotion::None,
            0.0,
            vec![0.0, 0.2],
            2,
            &[],
        );
        assert_negative_beta(climb.weighted_residual(&[0.0, 0.2], -1.0));
    }

    #[test]
    fn weighted_residual_ignores_an_earlier_latched_error() {
        let climb = TemperatureClimb::new(
            RgpotGate::new(harmonic),
            &[1.0],
            crate::spectral::ExternalMotion::None,
            0.0,
            vec![0.0, 0.2],
            2,
            &[],
        );
        *climb.objective_error.lock().expect("latch") = Some(SiError::value("stale"));
        let residual = climb.weighted_residual(&[0.0, 0.2], 2.0).expect("residual");
        assert!(residual.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn rejected_krylov_polish_keeps_the_coefficients() {
        // A kink of height 1e-2 at x = 0 leaves a residual floor far above
        // the action tolerance after the first accepted Newton step.
        let kink = 1e-2;
        let mut gate = RgpotGate::new(move |x: &[f64]| {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; x.len()];
            for (slot, value) in gradient.iter_mut().zip(x) {
                energy += 0.5 * value * value + kink * value.abs();
                *slot = value + if *value >= 0.0 { kink } else { -kink };
            }
            Ok((energy, gradient))
        });
        gate.set_product(|_x, v| Ok(v.to_vec()));
        let coeff = vec![0.3, 0.2];
        let mut climb = TemperatureClimb::new(
            gate,
            &[1.0],
            crate::spectral::ExternalMotion::None,
            0.0,
            coeff.clone(),
            2,
            &[],
        );
        climb.set_method(OrbitMethod::Krylov);
        climb.set_saddle(&[0.0]);
        let got = climb.polish_krylov(2.0);
        assert!(got.is_err(), "the kinked orbit met the tolerance: {got:?}");
        let kept: Vec<u64> = climb.coefficients().iter().map(|v| v.to_bits()).collect();
        let want: Vec<u64> = coeff.iter().map(|v| v.to_bits()).collect();
        assert_eq!(kept, want, "a rejected polish moved the coefficients");
    }
}
