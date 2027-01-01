//! Times of the beads that a ring puts on a smooth orbit.
//!
//! The stationary ring of `N` beads is not the orbit at `N` equal times. The two
//! differ by `1/N²` times what the forces of the ring can move. Across the path that is
//! little. Along it the same shift of every time costs no action, and one that changes
//! the energy of the orbit costs next to none in the cold. Beads at equal times are then
//! far from rest in that direction, and an expansion about them settles late.
//!
//! The beads here stay on the orbit, and only their times move, by a few sines that
//! vanish at the turning points. No new geometry is needed for that, and the
//! derivatives along the path hold for any number of beads.

use std::f64::consts::PI;

use crate::bend::dot;
use crate::linalg;

/// Sines in the shift of the times. More of them change an extrapolated sum by less
/// than the rings differ by.
const SINES: usize = 8;
/// The smallest `dθ/ds` of [`BeadTimes`] that still counts as a small shift.
const SLOWEST: f64 = 0.25;

/// The angles `2πτ/β` of the `n` distinct beads of an even ring,
/// `θ = s + Σ_j b_j sin(j s)` at `s = π (k + ½)/n`.
#[derive(Clone, Debug)]
pub(crate) struct BeadTimes {
    pub(crate) n: usize,
    sines: Vec<f64>,
}

impl BeadTimes {
    /// Equal steps of imaginary time.
    pub(crate) fn uniform(n: usize) -> Self {
        Self {
            n,
            sines: Vec::new(),
        }
    }

    /// The label `s` of bead `k`.
    fn label(&self, k: usize) -> f64 {
        PI * (k as f64 + 0.5) / self.n as f64
    }

    /// `θ` and `dθ/ds` at the label `s`.
    fn at(&self, s: f64) -> (f64, f64) {
        let mut out = (s, 1.0);
        for (j, b) in (1..).zip(&self.sines) {
            let j = f64::from(j);
            out.0 += b * rgsafemath_core::sin_certified(j * s);
            out.1 += b * j * rgsafemath_core::cos_certified(j * s);
        }
        out
    }

    pub(crate) fn angles(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.n).map(|k| self.at(self.label(k)).0)
    }

    /// The label at which the time is `theta`, and `ds/dθ` there.
    pub(crate) fn label_at(&self, theta: f64) -> (f64, f64) {
        let (mut low, mut high) = (0.0, PI);
        let mut s = theta;
        for _ in 0..60 {
            let (found, rate) = self.at(s);
            let miss = found - theta;
            if miss.abs() <= 4.0 * f64::EPSILON * PI {
                break;
            }
            if miss > 0.0 {
                high = s;
            } else {
                low = s;
            }
            let next = s - miss / rate;
            s = if next > low && next < high {
                next
            } else {
                0.5 * (low + high)
            };
        }
        (s, 1.0 / self.at(s).1)
    }

    /// The times after the displacement `offset` of every bead, as far as moving
    /// along the path with `velocity`, the change of its place with `θ`, can give it.
    /// Also the largest change of an angle. `None` where the beads would crowd or
    /// change their order.
    pub(crate) fn moved(&self, velocity: &[f64], offset: &[f64]) -> Option<(Self, f64)> {
        let d = velocity.len() / self.n;
        let count = SINES.min(self.n / 2);
        let mut normal = vec![0.0; count * count];
        let mut right = vec![0.0; count];
        let waves = |s: f64| -> Vec<f64> {
            (1..=count)
                .map(|j| rgsafemath_core::sin_certified(j as f64 * s))
                .collect()
        };
        for (k, (v, x)) in (velocity.chunks_exact(d).zip(offset.chunks_exact(d))).enumerate() {
            let waves = waves(self.label(k));
            let (square, along) = (dot(v, v), dot(v, x));
            for (i, a) in waves.iter().enumerate() {
                right[i] += a * along;
                for (j, b) in waves.iter().enumerate() {
                    normal[i * count + j] += a * b * square;
                }
            }
        }
        // Where a cold orbit is at rest its time does not matter, and the sines are
        // nearly dependent on what is left. The smallest ones are taken there.
        let trace: f64 = (0..count).map(|i| normal[i * (count + 1)]).sum();
        for i in 0..count {
            normal[i * (count + 1)] += 1e-9 * trace;
        }
        let change = linalg::solve_columns(&normal, count, &right, 1).ok()?;
        let largest = (0..self.n)
            .map(|k| dot(&waves(self.label(k)), &change).abs())
            .fold(0.0, f64::max);
        let mut sines = change;
        for (b, old) in sines.iter_mut().zip(&self.sines) {
            *b += old;
        }
        let out = Self { n: self.n, sines };
        let fine = 8 * SINES;
        let steady = (0..=fine).all(|i| out.at(PI * i as f64 / fine as f64).1 > SLOWEST);
        (steady && largest.is_finite()).then_some((out, largest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_label_is_found_from_its_time() {
        let times = BeadTimes {
            n: 16,
            sines: vec![-0.12, 0.05, 0.03],
        };
        for i in 0..=40 {
            let s = PI * f64::from(i) / 40.0;
            let (theta, rate) = times.at(s);
            let (label, back) = times.label_at(theta);
            assert!((label - s).abs() < 1e-13, "{s} {label}");
            assert!((back * rate - 1.0).abs() < 1e-12, "{s} {back} {rate}");
        }
    }

    #[test]
    fn beads_follow_the_displacement_along_their_path_only() {
        let times = BeadTimes::uniform(32);
        let shift = |s: f64| 0.02 * s.sin() - 0.01 * (3.0 * s).sin();
        // An ellipse, displaced along the path and across it.
        let velocity: Vec<f64> = (times.angles())
            .flat_map(|s| [-2.0 * s.sin(), 0.5 * (2.0 * s).cos()])
            .collect();
        let offset: Vec<f64> = (times.angles().zip(velocity.chunks_exact(2)))
            .flat_map(|(s, v)| [shift(s) * v[0] - 0.3 * v[1], shift(s) * v[1] + 0.3 * v[0]])
            .collect();
        let (moved, largest) = times.moved(&velocity, &offset).unwrap();
        for (s, found) in times.angles().zip(moved.angles()) {
            assert!((found - s - shift(s)).abs() < 1e-7, "{s} {found}");
        }
        assert!((largest - 0.03).abs() < 1e-3, "{largest}");
        let far: Vec<f64> = offset.iter().map(|x| 60.0 * x).collect();
        assert!(times.moved(&velocity, &far).is_none());
    }
}
