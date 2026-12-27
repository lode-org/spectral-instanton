//! What the instanton between two states leaves out, from the integral over the time of their
//! harmonic surfaces.

use std::f64::consts::PI;

use rgsafemath_core::ln_certified;

use super::correlation::Correlation;
use crate::error::SiError;

/// Step of the derivatives along the thermal time, over the time to its next end.
const DIFFERENCE: f64 = 1e-3;
const MOST_NEWTON_STEPS: usize = 50;

/// One surface with its energy, gradient and row-major Hessian at a common point, in
/// mass-weighted coordinates.
pub(super) type Surface<'a> = (f64, &'a [f64], &'a [f64]);

#[derive(Clone, Copy, Debug)]
pub(super) struct HarmonicOrders {
    /// `ln` of the integral over the time, over the instanton of the same surfaces.
    pub beyond: f64,
    /// See [`super::correlation::Behaviour::returned`].
    pub returned: Option<f64>,
}

/// Place, value and curvature of the lowest point of `f` between zero and `beta`, with Newton's
/// method from `time`.
fn lowest(f: impl Fn(f64) -> Option<f64>, beta: f64, mut time: f64) -> Option<[f64; 3]> {
    for _ in 0..MOST_NEWTON_STEPS {
        let to_end = time.min(beta - time);
        // The path of the inverted regime has its time outside.
        if to_end <= 0.0 {
            return None;
        }
        let step = DIFFERENCE * to_end;
        let [before, value, after] = [f(time - step)?, f(time)?, f(time + step)?];
        let curvature = (before + after - 2.0 * value) / (step * step);
        if !(curvature.is_finite() && curvature > 0.0) {
            return None;
        }
        let change = 0.5 * (before - after) / (step * curvature);
        if change.abs() < 1e-3 * step {
            return Some([time, value, curvature]);
        }
        time += change.clamp(-0.5 * to_end, 0.5 * to_end);
    }
    None
}

/// The orders after the leading one for a path at the product time `time`. `None` where the
/// surfaces have no path near this time, or a singularity separates it from the integral, or the
/// integral has no positive value.
pub(super) fn harmonic_orders(
    surfaces: [Surface<'_>; 2],
    beta: f64,
    time: f64,
) -> Result<Option<HarmonicOrders>, SiError> {
    // Without slopes and energies only the fluctuations are left, and no action.
    let flat = vec![0.0; surfaces[0].1.len()];
    let fluctuations = surfaces.map(|(_, _, hessian)| (0.0, &flat[..], hessian));
    let fluctuations = Correlation::new(fluctuations, beta)?;
    let correlation = Correlation::new(surfaces, beta)?;
    let find = || {
        let action = |s: f64| Some(correlation.log_start(s)? - fluctuations.log_start(s)?);
        let [time, action, curvature] = lowest(action, beta, time)?;
        let instanton =
            action + fluctuations.log_start(time)? + 0.5 * ln_certified(2.0 * PI / curvature);
        let behaviour = correlation.behaviour(time)?;
        Some(HarmonicOrders {
            beyond: behaviour.log_integral? - instanton,
            returned: behaviour.returned,
        })
    };
    Ok(find())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wells with a mass of one: Hessians, place of the product from the reactant and driving
    /// force. The numbers are from an independent program with the closed form of the correlation
    /// function in the coordinates themselves.
    #[test]
    fn wells_have_the_orders_and_the_return_of_an_independent_program() {
        type Case<'a> = ([&'a [f64]; 2], &'a [f64], f64, f64, [f64; 3]);
        let cases: [Case; 3] = [
            ([&[1.0], &[1.0]], &[3.5], 0.0, 4.4, [0.5, 0.075_575, 1.0]),
            (
                [&[1.0], &[1.96]],
                &[4.0],
                2.0,
                4.0,
                [0.266_838, 0.014_318, 1.613_25],
            ),
            (
                [&[1.0, 0.2, 0.2, 0.5], &[1.3, -0.1, -0.1, 0.8]],
                &[3.0, -4.0],
                1.5,
                3.5,
                [0.299_754, 0.018_306, 0.860_90],
            ),
        ];
        for ([reactant, product], place, driving_force, beta, [share, beyond, returned]) in cases {
            let n = place.len();
            let slope: Vec<f64> = (0..n)
                .map(|i| -(0..n).map(|j| product[i * n + j] * place[j]).sum::<f64>())
                .collect();
            let height = -0.5 * slope.iter().zip(place).map(|(g, x)| g * x).sum::<f64>();
            let flat = vec![0.0; n];
            let surfaces = [
                (0.0, &flat[..], reactant),
                (height - driving_force, &slope[..], product),
            ];
            // The path of the solver is not exactly at the stationary time.
            let time = 1.01 * share * beta;
            let found = harmonic_orders(surfaces, beta, time).unwrap().unwrap();
            assert!((found.beyond - beyond).abs() < 1e-4, "{found:?}");
            let own = found.returned.unwrap();
            assert!((own / returned - 1.0).abs() < 0.01, "{found:?}");
            for outside in [-3.0, -0.5, -0.1, 0.0, 1.0, 1.1, 1.5, 4.0] {
                let found = harmonic_orders(surfaces, beta, outside * beta).unwrap();
                assert!(found.is_none(), "{outside}: {found:?}");
            }
        }
    }
}
