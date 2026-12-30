//! Optional Cartesian polish.
//!
//! [`rgmin::Solver::step`] with L-BFGS (memory 10, the crate default) and
//! Wolfe line search. This is off the manuscript wall: [`crate::find_instanton`]
//! and `newton_cc` do not call it. `step_hess`, `step_hvp`, `minimize_newton`,
//! and shifted or RFO Newton are not used. Those minimize a scalar; the
//! cosine Jacobian is index one.

use std::sync::Mutex;

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, ArrayView1};
use rgmin::{Control, LineSearch, Method, Report, Solver};

use crate::error::SiError;
use crate::pes::Pes;

/// One geometry of a [`Pes`], as an eindir objective.
///
/// `eval` is deriv 0. `grad` is deriv 1, the derivative of the energy.
pub struct PesObjective<P> {
    pes: Mutex<P>,
    n_dof: usize,
    bounds: Bounds<f64>,
}

impl<P> PesObjective<P> {
    pub fn new(pes: P, n_dof: usize) -> Self {
        let low = Array1::from_elem(n_dof, -1.0e6);
        let high = Array1::from_elem(n_dof, 1.0e6);
        Self {
            pes: Mutex::new(pes),
            n_dof,
            bounds: Bounds::new(low, high, 0.0),
        }
    }

    pub fn into_pes(self) -> P {
        self.pes.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

impl<P: Pes + Send> Objective<f64> for PesObjective<P> {
    fn dim(&self) -> usize {
        self.n_dof
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        let xs = x.to_vec();
        let mut pes = self.pes.lock().unwrap_or_else(|e| e.into_inner());
        pes.evaluate(&xs, 1, self.n_dof, 0).energy[0]
    }
}

impl<P: Pes + Send> Gradient<f64> for PesObjective<P> {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let xs = x.to_vec();
        let mut pes = self.pes.lock().unwrap_or_else(|e| e.into_inner());
        // A zero gradient would read as converged; the step refuses instead.
        match pes.evaluate(&xs, 1, self.n_dof, 1).gradient {
            Some(g) if g.len() == self.n_dof => Array1::from_vec(g),
            _ => std::panic::panic_any(MissingReactantGradient),
        }
    }

    fn dim(&self) -> usize {
        self.n_dof
    }
}

impl<P: Pes + Send> DifferentiableObjective<f64> for PesObjective<P> {}

struct BorrowedPesObjective<'a, P> {
    pes: Mutex<&'a mut P>,
    n_dof: usize,
    bounds: Bounds<f64>,
}

#[derive(Debug)]
struct MissingReactantGradient;

impl<'a, P> BorrowedPesObjective<'a, P> {
    fn new(pes: &'a mut P, n_dof: usize) -> Self {
        let span = f64::MAX.sqrt();
        Self {
            pes: Mutex::new(pes),
            n_dof,
            bounds: Bounds::new(
                Array1::from_elem(n_dof, -span),
                Array1::from_elem(n_dof, span),
                0.0,
            ),
        }
    }
}

impl<P: Pes + Send> Objective<f64> for BorrowedPesObjective<'_, P> {
    fn dim(&self) -> usize {
        self.n_dof
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        let mut pes = self.pes.lock().unwrap_or_else(|err| err.into_inner());
        let owned;
        let xs = match x.as_slice() {
            Some(slice) => slice,
            None => {
                owned = x.to_vec();
                &owned
            }
        };
        pes.evaluate(xs, 1, self.n_dof, 0).energy[0]
    }
}

impl<P: Pes + Send> Gradient<f64> for BorrowedPesObjective<'_, P> {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let mut pes = self.pes.lock().unwrap_or_else(|err| err.into_inner());
        let owned;
        let xs = match x.as_slice() {
            Some(slice) => slice,
            None => {
                owned = x.to_vec();
                &owned
            }
        };
        let state = pes.evaluate(xs, 1, self.n_dof, 1);
        match state.gradient {
            Some(gradient) if gradient.len() == self.n_dof => Array1::from_vec(gradient),
            _ => std::panic::panic_any(MissingReactantGradient),
        }
    }

    fn dim(&self) -> usize {
        self.n_dof
    }
}

impl<P: Pes + Send> DifferentiableObjective<f64> for BorrowedPesObjective<'_, P> {}

pub(crate) fn canonical_minimum<P: Pes + Send>(
    pes: &mut P,
    seed: &[f64],
    tolerance: f64,
) -> Result<Report, SiError> {
    let initial = pes.evaluate(seed, 1, seed.len(), 1);
    if initial.gradient.as_ref().map(Vec::len) != Some(seed.len()) {
        return Err(SiError::gamma2(
            crate::error::Gamma2Refusal::MissingDirectionalDerivatives { order: 1 },
        ));
    }
    let objective = BorrowedPesObjective::new(pes, seed.len());
    let mut control = Control::default();
    control.gtol = tolerance;
    control.maxmove = Some(rgmin::EON_MAX_MOVE);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rgmin::minimize_method(
            &objective,
            Array1::from_vec(seed.to_vec()),
            &control,
            Method::lbfgs(),
            LineSearch::wolfe(1.0e-4, 0.9, 40),
        )
    }));
    match outcome {
        Ok(result) => {
            result.map_err(|_| SiError::gamma2(crate::error::Gamma2Refusal::ReactantOptimizer))
        }
        Err(payload) if payload.is::<MissingReactantGradient>() => Err(SiError::gamma2(
            crate::error::Gamma2Refusal::MissingDirectionalDerivatives { order: 1 },
        )),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// A few L-BFGS steps on one Cartesian geometry. Not an orbit solve.
pub fn cartesian_lbfgs_steps<P: Pes + Send>(
    pes: P,
    x0: &[f64],
    steps: usize,
) -> Result<(P, Vec<f64>, Vec<Report>), SiError> {
    let n_dof = x0.len();
    let obj = PesObjective::new(pes, n_dof);
    let mut x = Array1::from_vec(x0.to_vec());
    let mut solver = Solver::new(Method::lbfgs(), Control::default(), n_dof);
    let mut reports = Vec::with_capacity(steps);
    for _ in 0..steps {
        let step =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| solver.step(&obj, &mut x)));
        let report = match step {
            Ok(report) => report.map_err(|e| SiError::runtime(format!("rgmin L-BFGS: {e}")))?,
            Err(payload) if payload.is::<MissingReactantGradient>() => {
                return Err(SiError::value(
                    "the surface returned no gradient for a gradient call",
                ))
            }
            Err(payload) => std::panic::resume_unwind(payload),
        };
        reports.push(report);
    }
    let coords = x.into_raw_vec_and_offset().0;
    Ok((obj.into_pes(), coords, reports))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Gamma2Refusal;
    use crate::pes::PesDeriv;

    struct MissingGradient;

    impl Pes for MissingGradient {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }
    }

    #[test]
    fn lbfgs_steps_refuse_a_missing_gradient() {
        let refusal = cartesian_lbfgs_steps(MissingGradient, &[0.5], 2)
            .err()
            .expect("a missing gradient must not read as a zero gradient");
        assert!(refusal.to_string().contains("no gradient"), "{refusal}");
    }

    #[test]
    fn canonical_minimum_refuses_a_missing_gradient() {
        let refusal = canonical_minimum(&mut MissingGradient, &[0.0], 1.0e-12)
            .expect_err("missing gradient must not converge");
        assert!(matches!(
            refusal,
            SiError::Gamma2(Gamma2Refusal::MissingDirectionalDerivatives { order: 1 })
        ));
    }
}
