//! The determinant of a closed orbit, taken apart by the motions around it.
//!
//! The orbit is even about its two turning points. With `Y` a solution of the linearized
//! motion on the half orbit, the determinant of the rate is `Π (t - 1) / 2` over all
//! motions, up to constants, with `t` half the trace of each over the whole period. In
//! `(1 + t) / 2` the same motions are the eigenvalues of `Y_N Y_D'`, one solution free and
//! one held at the first turning point. The inverse of that is a product of two solutions
//! that are given at one end and free at the other. There a stiff motion decays, so it
//! costs no digits of a soft one.

use crate::error::SiError;
use crate::linalg::{eigenvectors, lu_logabs, solve_columns};
use std::f64::consts::PI;

/// Time slices of the half orbit. Numerov's rule has an error of the fourth order in them.
const SLICES: usize = 128;
/// Shift that takes the zero modes out of the determinant, as a part of `(2π/β)²`. A second
/// one of twice the size removes the first order.
const SHIFT: f64 = 3e-3;

/// One motion around the orbit.
#[derive(Clone, Debug)]
pub(crate) struct Motion {
    /// Half its trace, real and imaginary part.
    pub half_trace: [f64; 2],
    /// Where it is at the first and at the last turning point, with any length.
    pub ends: [Vec<f64>; 2],
}

/// The mass-weighted second derivatives along a half orbit.
pub(crate) struct Curvature {
    d: usize,
    dt: f64,
    beta: f64,
    slices: Vec<Vec<f64>>,
}

impl Curvature {
    /// From row-major matrices at evenly spaced times, with both turning points.
    pub fn through(places: &[&[f64]], d: usize, beta: f64) -> Self {
        let n = places.len() - 1;
        let share = |k: usize| if k == 0 || k == n { 0.5 } else { 1.0 };
        let wave: Vec<f64> = (0..2 * n)
            .map(|m| (PI * m as f64 / n as f64).cos())
            .collect();
        let slices = (0..SLICES)
            .map(|i| {
                let angle = PI * (i as f64 + 0.5) / SLICES as f64;
                let here: Vec<f64> = (0..=n)
                    .map(|k| share(k) * (k as f64 * angle).cos())
                    .collect();
                let mut slice = vec![0.0; d * d];
                for (j, place) in places.iter().enumerate() {
                    let sum: f64 = (here.iter().enumerate())
                        .map(|(k, here)| here * wave[j * k % (2 * n)])
                        .sum();
                    let weight = 2.0 / n as f64 * share(j) * sum;
                    for (slice, value) in slice.iter_mut().zip(*place) {
                        *slice += weight * value;
                    }
                }
                slice
            })
            .collect();
        Self {
            d,
            dt: 0.5 * beta / SLICES as f64,
            beta,
            slices,
        }
    }

    /// `ln κ` of the determinant, with `zeros` zero modes taken out as in the rate.
    pub fn log_factor(&self, zeros: usize) -> Result<f64, SiError> {
        let first = SHIFT * (2.0 * PI / self.beta).powi(2);
        let at = |shift: f64| -> Result<f64, SiError> {
            let free = self.eliminate(shift, [1.0, 1.0], false, false)?.log;
            let held = self.eliminate(shift, [-1.0, -1.0], false, false)?.log;
            Ok(free + held - zeros as f64 * (shift * self.beta.powi(2)).ln())
        };
        Ok(-0.5 * (2.0 * at(first)? - at(2.0 * first)?))
    }

    /// All motions around the orbit.
    pub fn motions(&self) -> Result<Vec<Motion>, SiError> {
        let d = self.d;
        let to_first = self.eliminate(0.0, [1.0, -1.0], false, true)?.across;
        let to_last = self.eliminate(0.0, [1.0, -1.0], true, true)?.across;
        let (values, vectors) = eigenvectors(&product(&to_first, &to_last, d), d)?;
        Ok((values.into_iter().zip(vectors))
            .map(|([re, im], first)| {
                let size = re * re + im * im;
                let last = (to_last.chunks_exact(d))
                    .map(|row| row.iter().zip(&first).map(|(a, b)| a * b).sum())
                    .collect();
                Motion {
                    half_trace: [2.0 * re / size - 1.0, -2.0 * im / size],
                    ends: [first, last],
                }
            })
            .collect())
    }

    /// Solve the half orbit from one end, or from the other if `back`. An end is even (1)
    /// or odd (-1). With `solution`, the displacement at the first slice for each unit
    /// displacement at the last end.
    fn eliminate(
        &self,
        shift: f64,
        ends: [f64; 2],
        back: bool,
        solution: bool,
    ) -> Result<Eliminated, SiError> {
        let (d, square) = (self.d, self.dt * self.dt);
        let plus = |diagonal: f64, factor: f64, slice: &[f64]| -> Vec<f64> {
            let mut out: Vec<f64> = slice.iter().map(|w| factor * square * w).collect();
            for i in 0..d {
                out[i * d + i] += diagonal + factor * square * shift;
            }
            out
        };
        let slice = |i: usize| &self.slices[if back { SLICES - 1 - i } else { i }][..];
        let beside = |i: usize| plus(1.0, -1.0 / 12.0, slice(i));
        let mut pivot = Vec::new();
        let mut last = Vec::new();
        let mut across: Option<Vec<f64>> = None;
        let mut log = 0.0;
        for i in 0..SLICES {
            let here = beside(i);
            let mut row = plus(2.0, 10.0 / 12.0, slice(i));
            for (at, end) in [(0, ends[0]), (SLICES - 1, ends[1])] {
                if i == at {
                    row.iter_mut().zip(&here).for_each(|(r, t)| *r -= end * t);
                }
            }
            if i > 0 {
                let step = solve_columns(&pivot, d, &here, d)?;
                let taken = product(&last, &step, d);
                row.iter_mut().zip(&taken).for_each(|(r, t)| *r -= t);
                if solution {
                    across = Some(match across {
                        Some(before) => product(&before, &step, d),
                        None => step,
                    });
                }
            }
            log += lu_logabs(&row, d)? - lu_logabs(&here, d)?;
            (pivot, last) = (row, here);
        }
        if solution {
            last.iter_mut().for_each(|t| *t *= 2.0);
            let end = solve_columns(&pivot, d, &last, d)?;
            across = across.map(|before| product(&before, &end, d));
        }
        Ok(Eliminated {
            log,
            across: across.unwrap_or_default(),
        })
    }
}

struct Eliminated {
    log: f64,
    across: Vec<f64>,
}

fn product(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0; d * d];
    for (out, a) in out.chunks_exact_mut(d).zip(a.chunks_exact(d)) {
        for (a, b) in a.iter().zip(b.chunks_exact(d)) {
            out.iter_mut().zip(b).for_each(|(out, b)| *out += a * b);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curvature(of: impl Fn(f64) -> Vec<f64>, d: usize, beta: f64) -> Curvature {
        let places: Vec<Vec<f64>> = (0..=16).map(|j| of(PI * j as f64 / 16.0)).collect();
        let places: Vec<&[f64]> = places.iter().map(|place| &place[..]).collect();
        Curvature::through(&places, d, beta)
    }

    #[test]
    fn constant_motions_have_their_frequencies() {
        // A stiff, a soft, a free and a turning motion.
        let (beta, stiff, soft, turns) = (2000.0, 0.02_f64, 1e-3_f64, 1e-3_f64);
        let of = |_: f64| {
            let mut w = vec![0.0; 16];
            for (i, square) in [stiff.powi(2), soft.powi(2), 0.0, -turns.powi(2)]
                .into_iter()
                .enumerate()
            {
                w[5 * i] = square;
            }
            w
        };
        let found = curvature(of, 4, beta);
        let mut traces: Vec<f64> = (found.motions().expect("motions").iter())
            .map(|motion| motion.half_trace[0])
            .collect();
        traces.sort_by(f64::total_cmp);
        let expected = [(turns * beta).cos(), 1.0, (soft * beta).cosh()];
        for (found, expected) in traces.iter().zip(expected) {
            assert!((found - expected).abs() < 1e-5, "{found} {expected}");
        }
        let log = found.log_factor(1).expect("the determinant");
        let expected = -[(0.5 * stiff * beta).sinh(), (0.5 * soft * beta).sinh()]
            .into_iter()
            .chain([(0.5 * turns * beta).sin()])
            .map(|s| (2.0 * s).ln())
            .sum::<f64>();
        assert!((log - expected).abs() < 1e-2, "{log} {expected}");
    }

    #[test]
    fn the_motions_give_the_determinant() {
        // Two motions whose directions turn into each other along the orbit.
        let beta = 1500.0;
        let of = |angle: f64| {
            let (s, c) = (0.8 * angle.cos()).sin_cos();
            let (a, b) = (4e-6 + 3e-6 * angle.cos(), 3e-5);
            let mixed = (a - b) * s * c;
            vec![a * c * c + b * s * s, mixed, mixed, a * s * s + b * c * c]
        };
        let found = curvature(of, 2, beta);
        let motions = found.motions().expect("motions");
        let parts: f64 = (motions.iter())
            .map(|motion| -0.5 * (2.0 * motion.half_trace[0] - 2.0).ln())
            .sum();
        let whole = found.log_factor(0).expect("the determinant");
        assert!((parts - whole).abs() < 1e-3, "{parts} {whole}");
    }
}
