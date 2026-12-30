//! First-order step on the flattened cosine coefficients.
//!
//! The value is the instanton action. The gradient is the host Galerkin
//! residual, which is `dS/dc`. [`rgmin::Solver::step`] takes that pair.
//! Production is L-BFGS with memory 10. An empty neighbour list selects
//! FIRE 2.0. A Hessian-vector product selects Newton-PCG, still through
//! `step`, which builds the product by finite differences of this gradient.
//!
//! `step_hess` and `step_hvp` are not called. [`crate::find_instanton`]
//! does not call this: the index-one orbit stays on the bordered Newton step.
//! Fourier coefficients use a negative `maxmove`, which rgmin treats as no cap.
//! One [`Solver`] is built per call.

use std::sync::Mutex;

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, ArrayView1};
use rgmin::{Control, FireKind, Method, Report, Solver};

use crate::counter::CallCounter;
use crate::error::SiError;
use crate::galerkin::{self, dealias_m};
use crate::pes::Pes;
use crate::spectral;

/// Which first-order method the action step uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionStepper {
    /// L-BFGS, ten correction pairs, strong Wolfe inside `Solver::step`.
    Lbfgs,
    /// FIRE 2.0 when the neighbour list is empty.
    Fire,
    /// Newton-PCG / Steihaug when a Hessian-vector product is available.
    NewtonPcg,
}

/// `hvp` wins. Otherwise an empty pair list is FIRE 2.0, and any pairs
/// keep L-BFGS.
pub fn choose_action_stepper(pair_count: usize, hvp: bool) -> ActionStepper {
    if hvp {
        ActionStepper::NewtonPcg
    } else if pair_count == 0 {
        ActionStepper::Fire
    } else {
        ActionStepper::Lbfgs
    }
}

fn method_of(kind: ActionStepper) -> Method {
    match kind {
        ActionStepper::Lbfgs => Method::lbfgs(),
        ActionStepper::Fire => Method::fire(FireKind::V2),
        ActionStepper::NewtonPcg => Method::NewtonPcg,
    }
}

struct ActionObjective<P> {
    pes: Mutex<P>,
    error: Mutex<Option<SiError>>,
    k_count: usize,
    n_dof: usize,
    beta: f64,
    masses: Vec<f64>,
    e_ts: f64,
    bounds: Bounds<f64>,
}

impl<P: Pes + Send> ActionObjective<P> {
    fn checked_residual_and_action(&self, x: ArrayView1<f64>) -> Result<(f64, Vec<f64>), SiError> {
        let owned;
        let coeff = match x.as_slice() {
            Some(slice) => slice,
            None => {
                owned = x.to_vec();
                &owned
            }
        };
        let m = dealias_m(self.k_count);
        let mut pes = self.pes.lock().map_err(|_| {
            SiError::runtime("poisoned mutex while evaluating the action objective")
        })?;
        let mut counter = CallCounter::default();
        let g = galerkin::galerkin_cc(
            coeff,
            self.k_count,
            self.beta,
            &self.masses,
            &mut *pes,
            &mut counter,
            false,
            m,
        )?;
        let (kinetic, _) =
            spectral::kinetic_integrals(coeff, self.k_count, self.n_dof, self.beta, &self.masses);
        let pot = galerkin::potential_integral(
            coeff,
            self.k_count,
            self.beta,
            &mut *pes,
            &mut counter,
            self.e_ts,
            m,
        )?;
        Ok((kinetic + pot, g.residual))
    }

    fn residual_and_action(&self, x: ArrayView1<f64>) -> (f64, Vec<f64>) {
        match self.checked_residual_and_action(x) {
            Ok(value) => value,
            Err(error) => {
                if let Ok(mut slot) = self.error.lock() {
                    if slot.is_none() {
                        *slot = Some(error);
                    }
                }
                (f64::NAN, vec![f64::NAN; self.k_count * self.n_dof])
            }
        }
    }
}

impl<P: Pes + Send> Objective<f64> for ActionObjective<P> {
    fn dim(&self) -> usize {
        self.k_count * self.n_dof
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.residual_and_action(x).0
    }
}

impl<P: Pes + Send> Gradient<f64> for ActionObjective<P> {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        Array1::from_vec(self.residual_and_action(x).1)
    }

    fn dim(&self) -> usize {
        self.k_count * self.n_dof
    }
}

impl<P: Pes + Send> DifferentiableObjective<f64> for ActionObjective<P> {}

/// One `Solver::step` on the flattened coefficients and the action gradient.
pub fn action_solver_step<P: Pes + Send>(
    pes: P,
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    e_ts: f64,
    pair_count: usize,
    hvp: bool,
) -> Result<(P, Vec<f64>, Report), SiError> {
    let n_dof = masses.len();
    if coeff.len() != k_count * n_dof {
        return Err(SiError::value(
            "coefficient length does not match K and the masses",
        ));
    }
    let dim = coeff.len();
    let obj = ActionObjective {
        pes: Mutex::new(pes),
        error: Mutex::new(None),
        k_count,
        n_dof,
        beta,
        masses: masses.to_vec(),
        e_ts,
        bounds: Bounds::new(
            Array1::from_elem(dim, -1.0e6),
            Array1::from_elem(dim, 1.0e6),
            0.0,
        ),
    };
    let kind = choose_action_stepper(pair_count, hvp);
    let control = Control::default();
    // No displacement cap. `Solver::set_maxmove` stores None for a
    // non-positive value; a negative number stored directly reverses
    // the step in `scale_step`.
    let mut solver = Solver::new(method_of(kind), control, dim);
    let mut x = Array1::from_vec(coeff.to_vec());
    let stepped = solver.step(&obj, &mut x);
    let callback_error = obj
        .error
        .into_inner()
        .map_err(|_| SiError::runtime("poisoned mutex while reading action callback error"))?;
    let pes = obj
        .pes
        .into_inner()
        .map_err(|_| SiError::runtime("poisoned mutex while recovering the action surface"))?;
    if let Some(error) = callback_error {
        return Err(error);
    }
    let report = stepped.map_err(|e| SiError::runtime(format!("rgmin action step: {e}")))?;
    Ok((pes, x.into_raw_vec_and_offset().0, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_action_stepper_maps_to_its_rgmin_method() {
        assert_eq!(
            method_of(ActionStepper::Lbfgs),
            Method::lbfgs_with_memory(10)
        );
        assert_eq!(method_of(ActionStepper::Fire), Method::fire(FireKind::V2));
        assert_eq!(method_of(ActionStepper::NewtonPcg), Method::NewtonPcg);
        assert_ne!(method_of(ActionStepper::Lbfgs), Method::default());
    }
}
