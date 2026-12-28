//! What a crossing point between several equal wells of the reactant leaves open.
//!
//! The rate has a Gaussian around one well and one around the crossing point. Between two wells
//! the surface is no parabola, which makes the partition function of the reactant larger and that
//! of the crossing smaller. Both states at the crossing point tell how much: the reactant has the
//! top between the wells there.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::{mass_weighted, per_root_mass, RigidSplit};

/// The quartic has one coordinate and no other vibration that changes along it. On engines it
/// gave 0.6 to 0.8 of the logarithm that an integral over all wells has.
const OTHER_VIBRATIONS: f64 = 2.0;
/// Points of an integral over the quartic.
const POINTS: usize = 2000;
/// Largest exponent that such an integral has.
const FARTHEST: f64 = 40.0;

/// The surface between two equal wells, `top (u^2 - 1)^2` with the wells at `u = 1` and `-1`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SharedWells {
    /// Energy of the top above the wells.
    top: f64,
    /// Second and fourth order of the energy of the crossing in `u`.
    along_crossing: [f64; 2],
}

impl SharedWells {
    /// From the energy above the minimum, the gradients and the Hessians of the reactant and the
    /// product at the crossing point `x`. `None` when the reactant has no top there, so that
    /// nothing is known about the way between its wells.
    pub(super) fn new(
        x: &[f64],
        masses: &[f64],
        energy: f64,
        gradients: [&[f64]; 2],
        hessians: [&[f64]; 2],
    ) -> Result<Option<Self>, SiError> {
        let split = RigidSplit::new(x, masses, true)?;
        let n = masses.len() - split.modes;
        let reduced = |hessian: &[f64]| -> Result<Vec<f64>, SiError> {
            let own = split.reduce(&mass_weighted(hessian, masses)?);
            Ok(own.iter().copied().collect())
        };
        let [reactant, product] = [reduced(hessians[0])?, reduced(hessians[1])?];
        let internal = |gradient: &[f64]| -> Vec<f64> {
            let weighted = per_root_mass(gradient, masses);
            let columns = split.internal.columns().into_iter();
            columns
                .map(|column| exact_dot_f64(&column.to_vec(), &weighted))
                .collect()
        };
        let slopes = gradients.map(internal);
        let (curvatures, vectors) = linalg::eigh(&reactant, n)?;
        let mode = |k: usize| -> Vec<f64> { (0..n).map(|row| vectors[row * n + k]).collect() };
        // The wells are out of the symmetry of the crossing point, and the gradient has it.
        let size = exact_dot_f64(&slopes[0], &slopes[0]).sqrt();
        let along: Vec<f64> = (0..n)
            .map(|k| exact_dot_f64(&mode(k), &slopes[0]))
            .collect();
        let is_across = |k: &usize| along[*k].abs() < 1e-3 * size;
        let Some(across) = (0..n).filter(is_across).find(|k| curvatures[*k] < 0.0) else {
            return Ok(None);
        };
        let down: Vec<f64> = (0..n)
            .filter(|k| !is_across(k))
            .map(|k| 0.5 * along[k] * along[k] / curvatures[k])
            .collect();
        let top = energy - exact_sum_f64(&down);
        if !(top.is_finite() && top > 0.0) {
            return Ok(None);
        }
        let square = 4.0 * top / -curvatures[across];
        let apart: Vec<f64> = slopes[0]
            .iter()
            .zip(&slopes[1])
            .map(|(a, b)| a - b)
            .collect();
        let share = exact_dot_f64(&slopes[0], &apart) / exact_dot_f64(&apart, &apart);
        let direction = mode(across);
        let curvature = |hessian: &[f64]| {
            let rows = hessian.chunks_exact(n);
            let force: Vec<f64> = rows.map(|row| exact_dot_f64(row, &direction)).collect();
            exact_dot_f64(&force, &direction)
        };
        let crossing = (1.0 - share) * curvature(&reactant) + share * curvature(&product);
        let along_crossing = [0.5 * crossing * square, (1.0 - share).abs() * top];
        let is_known = crossing > 0.0 && share.is_finite();
        Ok(is_known.then_some(Self {
            top,
            along_crossing,
        }))
    }

    /// Error of the logarithm of the rate.
    pub(super) fn ln_error(&self, beta: f64) -> f64 {
        let top = beta * self.top;
        let far = (FARTHEST / top).sqrt();
        let [from, to] = [(1.0 - far).max(0.0).sqrt(), (1.0 + far).sqrt()];
        let well = integral([from, to], |u| top * (u * u - 1.0).powi(2));
        let of_reactant = well / (0.25 * std::f64::consts::PI / top).sqrt();
        let [second, fourth] = self.along_crossing.map(|own| beta * own);
        let to = (FARTHEST / second).sqrt();
        let seam = integral([0.0, to], |u| (second + fourth * u * u) * u * u);
        let of_crossing = seam / (0.25 * std::f64::consts::PI / second).sqrt();
        OTHER_VIBRATIONS * (ln_certified(of_reactant).abs() + ln_certified(of_crossing).abs())
    }
}

/// Integral of `exp(-exponent)`.
fn integral([from, to]: [f64; 2], exponent: impl Fn(f64) -> f64) -> f64 {
    let step = (to - from) / POINTS as f64;
    let at = |k: usize| exp_certified(-exponent(from + (k as f64 + 0.5) * step));
    step * exact_sum_f64(&(0..POINTS).map(at).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// For a high top the reactant has `1 + 3/(16 top)`, and a parabola has no error.
    #[test]
    fn the_error_is_that_of_the_quartic() {
        let found = SharedWells {
            top: 1.0,
            along_crossing: [1.0, 0.0],
        };
        for beta in [100.0, 1000.0] {
            let error = found.ln_error(beta) / OTHER_VIBRATIONS;
            assert!((error * beta - 0.1875).abs() < 0.3 / beta.sqrt(), "{error}");
        }
        let flat = SharedWells {
            along_crossing: [1.0, 1.0],
            ..found
        };
        let more = (flat.ln_error(1000.0) - found.ln_error(1000.0)) / OTHER_VIBRATIONS;
        // `<c u^4>` of the Gaussian is `3 c / (4 k^2)`.
        assert!((more * 1000.0 - 0.75).abs() < 0.02, "{more}");
    }
}
