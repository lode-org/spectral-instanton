//! `cos(πkx)` and `sin(πkx)` of the orders `k = 0, 1, …` at one point `x`.
//!
//! These are the cosine basis of an orbit at the phase `φ = πx` and the sines
//! of its velocity. One call of a vectorized kernel takes [`BLOCK`] orders. The
//! kernels of [`rgsafemath_core`] measure the angle in half-turns and reduce
//! `kx` without rounding, so both ends of a half period are exact:
//! `sin(πk) = 0` and `cos(πk) = ±1`. Their bits are the same on every machine.

use std::f64::consts::PI;
use std::ops::Range;

use rgsafemath_core::{cospi_certified_slice, sincospi_certified_slice};

/// Orders per call of a kernel. Their angles and values stay on the stack.
const BLOCK: usize = 32;

/// The point `x = φ/π` of the phase `φ` in radians.
pub(crate) fn half_turns(phase: f64) -> f64 {
    phase / PI
}

/// Calls `evaluate` with [`BLOCK`] orders at a time and their angles `kx`.
fn for_each_block(x: f64, orders: usize, mut evaluate: impl FnMut(Range<usize>, &[f64])) {
    let mut angles = [0.0; BLOCK];
    for first in (0..orders).step_by(BLOCK) {
        let block = first..orders.min(first + BLOCK);
        let angles = &mut angles[..block.len()];
        for (angle, k) in angles.iter_mut().zip(block.clone()) {
            *angle = k as f64 * x;
        }
        evaluate(block, angles);
    }
}

/// Calls `visit(k, cos(πkx))` for the orders `k` from 0 to `orders - 1`.
pub(crate) fn for_each_cosine(x: f64, orders: usize, mut visit: impl FnMut(usize, f64)) {
    let mut cosines = [0.0; BLOCK];
    for_each_block(x, orders, |block, angles| {
        let cosines = &mut cosines[..angles.len()];
        cospi_certified_slice(angles, cosines);
        for (k, cosine) in block.zip(cosines) {
            visit(k, *cosine);
        }
    });
}

/// Calls `visit(k, sin(πkx), cos(πkx))` for the orders `k` from 0 to
/// `orders - 1`.
pub(crate) fn for_each(x: f64, orders: usize, mut visit: impl FnMut(usize, f64, f64)) {
    let (mut sines, mut cosines) = ([0.0; BLOCK], [0.0; BLOCK]);
    for_each_block(x, orders, |block, angles| {
        let sines = &mut sines[..angles.len()];
        let cosines = &mut cosines[..angles.len()];
        sincospi_certified_slice(angles, sines, cosines);
        for ((k, sine), cosine) in block.zip(sines).zip(cosines) {
            visit(k, *sine, *cosine);
        }
    });
}

/// `cos(kφ)` with one row of `orders` numbers for each phase `φ` in radians.
pub(crate) fn cosine_table(phases: &[f64], orders: usize) -> Vec<f64> {
    let mut table = Vec::with_capacity(phases.len() * orders);
    for phase in phases {
        for_each_cosine(half_turns(*phase), orders, |_, cosine| table.push(cosine));
    }
    table
}

/// `Σ_k c_k cos(πkx)` with one row of `d` numbers for each point `x`. `coeff`
/// has one row of `d` numbers for each of the `orders`.
pub(crate) fn cosine_sums(
    coeff: &[f64],
    orders: usize,
    d: usize,
    points: impl ExactSizeIterator<Item = f64>,
) -> Vec<f64> {
    let mut sums = vec![0.0; points.len() * d];
    for (sum, x) in sums.chunks_exact_mut(d.max(1)).zip(points) {
        for_each_cosine(x, orders, |k, cosine| {
            add_scaled(sum, cosine, row(coeff, d, k))
        });
    }
    sums
}

/// Row `k` of a matrix with `d` columns.
pub(crate) fn row(matrix: &[f64], d: usize, k: usize) -> &[f64] {
    &matrix[k * d..(k + 1) * d]
}

/// `out += scale · row`.
pub(crate) fn add_scaled(out: &mut [f64], scale: f64, row: &[f64]) {
    for (out, value) in out.iter_mut().zip(row) {
        *out += scale * value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::sincospi_certified;

    #[test]
    fn every_order_has_the_bits_of_a_single_call() {
        for x in [0.0, 1.0 / 3.0, 0.77, 1.0, 1.9, -0.4] {
            for orders in [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 3 * BLOCK + 5] {
                let single: Vec<_> = (0..orders)
                    .map(|k| sincospi_certified(k as f64 * x))
                    .collect();
                let mut both = Vec::new();
                for_each(x, orders, |k, sine, cosine| {
                    assert_eq!(k, both.len());
                    both.push((sine, cosine));
                });
                assert_eq!(both, single, "{orders} orders at {x}");
                let mut cosines = Vec::new();
                for_each_cosine(x, orders, |k, cosine| {
                    assert_eq!(k, cosines.len());
                    cosines.push(cosine);
                });
                let single: Vec<_> = single.iter().map(|(_, cosine)| *cosine).collect();
                assert_eq!(cosines, single, "{orders} orders at {x}");
            }
        }
    }

    #[test]
    fn both_ends_of_the_half_period_are_exact() {
        for_each(half_turns(PI), 100, |k, sine, cosine| {
            assert_eq!(sine, 0.0);
            assert_eq!(cosine, if k % 2 == 0 { 1.0 } else { -1.0 });
        });
    }

    #[test]
    fn tables_and_sums_are_those_of_the_phases_in_radians() {
        let (orders, d) = (45, 3);
        let coeff: Vec<f64> = (0..orders * d)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.5)
            .collect();
        let phases = [0.0, 0.3, 1.7, 3.0];
        let table = cosine_table(&phases, orders);
        let points = phases.iter().map(|phase| half_turns(*phase));
        let sums = cosine_sums(&coeff, orders, d, points);
        assert_eq!((table.len(), sums.len()), (4 * orders, 4 * d));
        for (t, phase) in phases.iter().enumerate() {
            let direct: Vec<f64> = (0..orders).map(|k| (k as f64 * phase).cos()).collect();
            for (cosine, direct) in row(&table, orders, t).iter().zip(&direct) {
                assert!((cosine - direct).abs() < 1.0e-13, "{cosine} {direct}");
            }
            for (a, sum) in row(&sums, d, t).iter().enumerate() {
                let direct: f64 = (0..orders).map(|k| coeff[k * d + a] * direct[k]).sum();
                assert!((sum - direct).abs() < 1.0e-13, "{sum} {direct}");
            }
        }
        assert!(cosine_sums(&[], orders, 0, phases.into_iter()).is_empty());
    }
}
