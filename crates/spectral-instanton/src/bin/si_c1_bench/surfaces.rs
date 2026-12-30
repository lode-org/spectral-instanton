//! Model surfaces that count how often they are asked.

use std::sync::{Arc, Mutex, PoisonError};

use spectral_instanton::{CallbackPes, PesDeriv, SurfaceCalls};
use rgsafemath_core::exp_certified;

/// Energy, gradient and row-major Hessian at one geometry.
pub type Jet = (f64, Vec<f64>, Vec<f64>);

/// Calls of the surfaces that share it.
#[derive(Debug, Clone, Default)]
pub struct Count(Arc<Mutex<SurfaceCalls>>);

impl Count {
    pub fn read(&self) -> SurfaceCalls {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn add(&self, n_geom: usize, deriv: u8) {
        let mut calls = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if deriv >= 2 {
            calls.hessians += n_geom;
        } else {
            calls.gradients += n_geom;
        }
    }
}

/// Surface of an analytic model.
pub fn model_surface(
    jet: impl Fn(&[f64]) -> Jet + Send,
    count: Count,
) -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv + Send> {
    CallbackPes::new(move |xs: &[f64], n_geom: usize, dim: usize, deriv: u8| {
        count.add(n_geom, deriv);
        let mut out = PesDeriv {
            energy: Vec::new(),
            gradient: (deriv >= 1).then(Vec::new),
            hessian: (deriv >= 2).then(Vec::new),
        };
        for x in xs.chunks_exact(dim) {
            let (energy, gradient, hessian) = jet(x);
            out.energy.push(energy);
            if let Some(all) = &mut out.gradient {
                all.extend(gradient);
            }
            if let Some(all) = &mut out.hessian {
                all.extend(hessian);
            }
        }
        out
    })
}

/// Value, slope and curvature of `2 exp(-0.4 (x - 5))`, the repulsive product of
/// the models.
pub fn wall(x: f64) -> [f64; 3] {
    let value = 2.0 * exp_certified(-0.4 * (x - 5.0));
    [value, -0.4 * value, 0.16 * value]
}
