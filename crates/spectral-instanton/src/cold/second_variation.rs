//! The second variation of the action in the cosine basis.
//!
//! Between the functions `k` and `l` it has the block
//!
//! ```text
//! 2 Σ_t w_t [ φ̇_t kl sin kφ_t sin lφ_t M + cos kφ_t cos lφ_t H_t/φ̇_t ]
//! ```
//!
//! over the nodes `t`, with the masses `M` and the Hessian `H_t`. A product of
//! two cosines is half the sum of the cosines at `|k − l|` and at `k + l`. So a
//! block is half the sum of two cosine transforms, and the `K²` blocks take
//! `2K − 1` transforms in place of a sum over the nodes each.

use super::{AmplitudeMode, PI};
use crate::chirp::{self, ChirpGrid};
use crate::dct;
use crate::error::SiError;

/// The second variation, `n × n` with `n = k_count · d`, for the Cartesian
/// Hessians `hessians[t]` at the nodes.
pub(super) fn jacobian(
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    hessians: &[Vec<f64>],
) -> Result<Vec<f64>, SiError> {
    if grid.map.amplitude_mode() == AmplitudeMode::Envelope {
        return Ok(summed_jacobian(k_count, masses, grid, hessians));
    }
    let d = masses.len();
    let n = k_count * d;
    let orders = (2 * k_count).saturating_sub(1);
    let potential = chirp::potential_projection(&hessians.concat(), orders, d * d, grid)?;
    let kinetic = dct::cc_project(&grid.rate, grid.m, orders, 1, 2.0 * PI)?;
    let mut jac = vec![0.0; n * n];
    for k in 0..k_count {
        for l in 0..k_count {
            let (below, above) = (k.abs_diff(l), k + l);
            let motion = 0.5 * (k * l) as f64 * (kinetic[below] - kinetic[above]);
            for a in 0..d {
                let left = &potential[(below * d + a) * d..][..d];
                let right = &potential[(above * d + a) * d..][..d];
                let row = &mut jac[(k * d + a) * n + l * d..][..d];
                for ((slot, left), right) in row.iter_mut().zip(left).zip(right) {
                    *slot = 0.5 * (left + right);
                }
                row[a] += masses[a] * motion;
            }
        }
    }
    Ok(jac)
}

/// [`jacobian`] in any basis, by its sum over the nodes.
fn summed_jacobian(
    k_count: usize,
    masses: &[f64],
    grid: &ChirpGrid,
    hessians: &[Vec<f64>],
) -> Vec<f64> {
    let d = masses.len();
    let n = k_count * d;
    let mut jac = vec![0.0; n * n];
    for (t, hessian) in hessians.iter().enumerate() {
        let basis = |order: u32| -> Vec<f64> {
            (0..k_count)
                .map(|k| grid.map.basis(k, grid.phi[t], order))
                .collect()
        };
        let (values, slopes) = (basis(0), basis(1));
        let weight = 2.0 * grid.weights[t] / grid.rate[t];
        let stiffness = 2.0 * grid.weights[t] * grid.rate[t];
        for k in 0..k_count {
            for l in 0..k_count {
                let factor = weight * values[k] * values[l];
                let motion = stiffness * slopes[k] * slopes[l];
                for a in 0..d {
                    let row = &mut jac[(k * d + a) * n + l * d..][..d];
                    for (slot, value) in row.iter_mut().zip(&hessian[a * d..][..d]) {
                        *slot += factor * value;
                    }
                    row[a] += masses[a] * motion;
                }
            }
        }
    }
    jac
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirp::ChirpMap;
    use crate::galerkin::dealias_m;

    /// Numbers in `(-0.5, 0.5)` without a pattern, from a seed.
    fn numbers(seed: usize, count: usize) -> Vec<f64> {
        (1..=count)
            .map(|i| ((i * i + 7 * seed + 3) as f64 * 0.754_877_666_246_693).fract() - 0.5)
            .collect()
    }

    #[test]
    fn the_assembled_columns_are_directional_products() {
        let masses = [1.0, 3.0, 7.0];
        let d = masses.len();
        let map = ChirpMap::new(1.1, 0.3).unwrap();
        for map in [
            ChirpMap::plain(1.1).unwrap(),
            map,
            map.with_amplitude(AmplitudeMode::WeightedGram, 0.2)
                .unwrap(),
            map.with_amplitude(AmplitudeMode::Envelope, 0.2).unwrap(),
        ] {
            for k_count in [1usize, 2, 7] {
                let grid = ChirpGrid::new(map, 5.0, dealias_m(k_count)).unwrap();
                let hessians: Vec<Vec<f64>> =
                    (0..grid.nodes()).map(|t| numbers(t, d * d)).collect();
                let jac = jacobian(k_count, &masses, &grid, &hessians).unwrap();
                let n = k_count * d;
                assert_eq!(jac.len(), n * n);
                // The size of the terms that an entry sums. A Hessian here has
                // entries up to a half.
                let scale: f64 = (0..grid.nodes())
                    .map(|t| {
                        let motion = (k_count * k_count) as f64 * masses[2] * grid.rate[t];
                        2.0 * grid.weights[t] * (0.5 / grid.rate[t] + motion)
                    })
                    .sum();
                let bar = (grid.nodes() + n) as f64 * f64::EPSILON * scale;
                for column in 0..n {
                    let mut probe = vec![0.0; n];
                    probe[column] = 1.0;
                    let product = |t: usize, v: &[f64]| -> Result<Vec<f64>, SiError> {
                        Ok(hessians[t]
                            .chunks_exact(d)
                            .map(|row| row.iter().zip(v).map(|(h, v)| h * v).sum())
                            .collect())
                    };
                    let image =
                        chirp::jacobian_matvec_nodal(k_count, &masses, &grid, &probe, product)
                            .unwrap();
                    for (row, value) in image.iter().enumerate() {
                        let gap = (jac[row * n + column] - value).abs();
                        assert!(gap <= bar, "{k_count} functions, {row}, {column}: {gap:e}");
                    }
                }
            }
        }
    }
}
