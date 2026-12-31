//! Pairs of equal vibrations, and those that only different isotopes of hydrogen split.
//!
//! The two bends of a saddle with a threefold axis are equal. With one D among its H
//! atoms their frequencies differ by some 10 per cent, but the energy has the same
//! symmetry as before, so the two still belong together.

use crate::bend::{dot, is_pair};
use crate::error::SiError;
use crate::linalg;
use crate::spectral::{projection_basis, ExternalMotion};

/// Difference of the curvatures of two equal vibrations over their size.
const EQUAL: f64 = 1e-2;
/// Isotopes of hydrogen are lighter than this, in electron masses.
const HYDROGEN: f64 = 3.5 * 1_822.888_486;
/// Least part of a vibration in the plane of the pair that it comes from.
const SAME_PLANE: f64 = 0.8;

/// Whether the ascending curvatures at `i` and `i + 1` are those of a pair. To [`is_pair`]
/// two values alone are one at any distance.
pub(crate) fn are_equal(values: &[f64], i: usize) -> bool {
    is_pair(values, i) && values[i + 1] - values[i] < EQUAL * values[i]
}

/// Whether the two softest vibrations at the stationary point `x` are a pair that only
/// different isotopes of hydrogen split. With one mass for all of these the two softest
/// are then equal and span the same plane. `hessian` is the Cartesian one, and `masses`
/// has one mass for each coordinate, in electron masses.
pub(crate) fn is_split_pair(
    hessian: &[f64],
    x: &[f64],
    masses: &[f64],
    motion: ExternalMotion,
) -> Result<bool, SiError> {
    let light: Vec<f64> = (masses.iter().copied())
        .filter(|mass| *mass < HYDROGEN)
        .collect();
    let mean = light.iter().sum::<f64>() / light.len().max(1) as f64;
    if light.iter().all(|mass| (mass / mean - 1.0).abs() < 0.01) {
        return Ok(false);
    }
    let alike: Vec<f64> = (masses.iter())
        .map(|mass| if *mass < HYDROGEN { mean } else { *mass })
        .collect();
    let (values, plane) = two_softest(hessian, x, &alike, motion)?;
    if values.len() < 2 || !are_equal(&values, 0) {
        return Ok(false);
    }
    let (_, own) = two_softest(hessian, x, masses, motion)?;
    Ok(own.iter().all(|mode| {
        let moved: Vec<f64> = (mode.iter().zip(&alike).zip(masses))
            .map(|((y, alike), mass)| y * (alike / mass).sqrt())
            .collect();
        let part: f64 = plane.iter().map(|q| dot(q, &moved).powi(2)).sum();
        part > SAME_PLANE * dot(&moved, &moved)
    }))
}

/// The positive curvatures at `x` in ascending order, and the mass-weighted vectors of the
/// first two.
fn two_softest(
    hessian: &[f64],
    x: &[f64],
    masses: &[f64],
    motion: ExternalMotion,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), SiError> {
    let d = x.len();
    let (rigid, _, _) = projection_basis(x, masses, motion)?;
    let rigid: Vec<Vec<f64>> = (0..rigid.len() / d)
        .map(|c| {
            let count = rigid.len() / d;
            rigid.iter().skip(c).step_by(count).copied().collect()
        })
        .collect();
    let mut weighted: Vec<f64> = (0..d * d)
        .map(|at| {
            let (i, j) = (at / d, at % d);
            0.5 * (hessian[at] + hessian[j * d + i]) / (masses[i] * masses[j]).sqrt()
        })
        .collect();
    // Above all vibrations the translations and rotations are out of the way.
    let top = weighted.iter().map(|v| v * v).sum::<f64>().sqrt();
    for q in &rigid {
        let image: Vec<f64> = weighted.chunks_exact(d).map(|row| dot(row, q)).collect();
        let own = dot(q, &image);
        for (at, value) in weighted.iter_mut().enumerate() {
            let (i, j) = (at / d, at % d);
            *value += (own + 2.0 * top) * q[i] * q[j] - q[i] * image[j] - image[i] * q[j];
        }
    }
    let (values, vectors) = linalg::eigh(&weighted, d)?;
    let first = values.iter().take_while(|value| **value <= 0.0).count();
    let last = d - rigid.len();
    let softest = (first..last.min(first + 2))
        .map(|k| vectors.iter().skip(k).step_by(d).copied().collect())
        .collect();
    Ok((values[first.min(last)..last].to_vec(), softest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// The Hessian of a heavy atom on springs to three light ones around it, which are
    /// bound to each other. The barrier is along the threefold axis.
    fn springs(forces: [f64; 3], x: &[f64]) -> Vec<f64> {
        let mut h = vec![0.0; 144];
        let mut spring = |a: usize, b: usize, force: f64, axis: [f64; 3]| {
            for (i, j) in (0..9).map(|at| (at / 3, at % 3)) {
                let part = force * axis[i] * axis[j];
                for (row, column, sign) in [(a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)] {
                    h[(3 * row + i) * 12 + 3 * column + j] += sign * part;
                }
            }
        };
        for a in 1..4 {
            for b in 0..a {
                let away: Vec<f64> = (0..3).map(|i| x[3 * a + i] - x[3 * b + i]).collect();
                let length = dot(&away, &away).sqrt();
                let force = if b == 0 { forces[a - 1] } else { 1.0 };
                spring(a, b, force, [0, 1, 2].map(|i| away[i] / length));
            }
            spring(0, a, -1e-3, [1.0, 0.0, 0.0]);
        }
        h
    }

    #[test]
    fn isotopes_split_a_pair_but_unequal_forces_make_none() {
        let mut x = vec![0.0; 12];
        for atom in 0..3 {
            let angle = 2.0 * PI * atom as f64 / 3.0;
            x[3 * atom + 4] = 2.0 * angle.cos();
            x[3 * atom + 5] = 2.0 * angle.sin();
        }
        let motion = ExternalMotion::Molecule { linear: false };
        let split = |forces: [f64; 3], atoms: [f64; 4]| {
            let masses = atoms.map(|mass| [mass * 1_822.888_486; 3]).concat();
            is_split_pair(&springs(forces, &x), &x, &masses, motion).expect("a Hessian")
        };
        assert!(split([0.1; 3], [12.0, 1.0, 1.0, 2.0]));
        assert!(!split([0.1; 3], [12.0, 1.0, 1.0, 1.0]));
        assert!(!split([0.1, 0.1, 0.05], [12.0, 1.0, 1.0, 2.0]));
    }

    #[test]
    fn two_values_alone_are_no_pair_at_a_distance() {
        assert!(are_equal(&[1.0, 1.0001, 3.0], 0));
        assert!(!are_equal(&[1.0, 2.0], 0));
        assert!(!are_equal(&[1.0], 0));
    }
}
