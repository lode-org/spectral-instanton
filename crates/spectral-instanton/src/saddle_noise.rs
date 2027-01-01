//! What noise in differenced products does to a determinant, read at the
//! saddle before an orbit is searched for.

use crate::cbe::saddle_modes;
use crate::cold::{system_motion, ColdSystem};
use crate::sector_det::{ProductNoise, NOISE_LEVELS, SCATTER_ROOM};
use crate::{Pes, SiError};

/// Distance in bohr between two geometries of [`measure`]. Noise is another
/// there, and the error of a finite step nearly the same.
const APART: f64 = 1.0e-3;

/// Changes of the squared frequencies at the saddle when the products come
/// from other evaluations.
pub(crate) struct SaddleNoise {
    /// Squared frequencies of the stable modes in atomic units.
    squares: Vec<f64>,
    /// Their changes at each geometry.
    changes: Vec<Vec<f64>>,
    /// Root mean square of the change of a product along a unit vector, in
    /// hartree/bohr².
    pub(crate) product: f64,
}

/// `None` for a surface without a second way to a product.
pub(crate) fn measure<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
) -> Result<Option<SaddleNoise>, SiError> {
    let mut unit = vec![0.0; system.x_ts.len()];
    unit[0] = 1.0;
    if pes.independent_product(system.x_ts, &unit)?.is_none() {
        return Ok(None);
    }
    let modes = saddle_modes(pes, system.x_ts, system.masses, system_motion(system)?)?;
    let (squares, directions): (Vec<f64>, Vec<Vec<f64>>) = (modes.values.iter())
        .zip(&modes.vectors)
        .filter(|(value, _)| **value > 0.0)
        .map(|(value, vector)| {
            let weighted = vector.iter().zip(system.masses);
            (*value, weighted.map(|(v, mass)| v / mass.sqrt()).collect())
        })
        .unzip();
    let mut changes = Vec::with_capacity(NOISE_LEVELS);
    for point in 0..NOISE_LEVELS {
        let along = point as f64 * APART;
        let x: Vec<f64> = (system.x_ts.iter().zip(&modes.mode))
            .map(|(x, mode)| x + along * mode)
            .collect();
        let mut change = Vec::with_capacity(directions.len());
        for direction in &directions {
            let product = pes.product(&x, direction)?;
            let Some(other) = pes.independent_product(&x, direction)? else {
                return Ok(None);
            };
            change.push(
                (other.iter().zip(&product).zip(direction))
                    .map(|((other, product), v)| (other - product) * v)
                    .sum(),
            );
        }
        changes.push(change);
    }
    let lengths = (directions.iter()).map(|v| v.iter().map(|value| value * value).sum::<f64>());
    let lengths: Vec<f64> = lengths.collect();
    let squared: f64 = (changes.iter())
        .flat_map(|change| change.iter().zip(&lengths))
        .map(|(change, length): (&f64, &f64)| (change / length).powi(2))
        .sum();
    let count = changes.len() * directions.len();
    Ok(Some(SaddleNoise {
        squares,
        changes,
        product: (squared / count.max(1) as f64).sqrt(),
    }))
}

impl SaddleNoise {
    /// What the noise makes of `ln D_B + ln D_C` at `beta`, had the whole orbit
    /// the curvature of the saddle. Each stable mode adds `2 ln(2 sinh(βω/2))`
    /// there.
    fn at(&self, beta: f64) -> ProductNoise {
        let changes: Vec<f64> = (self.changes.iter())
            .map(|point| {
                (point.iter().zip(&self.squares))
                    .map(|(change, square)| {
                        let omega = square.sqrt();
                        change * beta
                            / (2.0 * omega * rgsafemath_core::tanh_certified(0.5 * beta * omega))
                    })
                    .sum()
            })
            .collect();
        ProductNoise::of(&changes, 0.0)
    }

    /// The error that the noise leaves in `ln κ` at `beta`, where it keeps a
    /// determinant from the tolerance `tol`.
    pub(crate) fn above(&self, beta: f64, tol: f64) -> Option<f64> {
        let noise = self.at(beta);
        (noise.scatter > SCATTER_ROOM * tol).then_some(noise.offset + noise.scatter)
    }
}
