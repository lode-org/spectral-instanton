//! A caller-supplied potential.
//!
//! `gradient` is the derivative of the energy, dV/dx, not minus the force.
//! `hessian` is the Cartesian second derivative, energy per length squared.

#[derive(Clone, Debug, Default)]
pub struct PesOut {
    pub energy: Vec<f64>,
    pub gradient: Vec<f64>,
    pub hessian: Vec<f64>,
}

pub trait Pes {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut;
}
