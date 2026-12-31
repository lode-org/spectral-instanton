//! Rate of a diffusing particle over a barrier of any height along the gap of two states.
//!
//! With less than about `2 k_B T` of barrier the harmonic vibrations of the well and of the top
//! do not give the rate, because the particle feels the whole curve between them. In a bath of
//! harmonic states the gap `G = V1 - V0` is a Gaussian coordinate, and on the lower adiabatic
//! surface its free energy is
//! ```text
//! U(q) / k_B T = l (q^2 + 1/4) - e / 2 - sqrt((l q + e / 2)^2 + d^2)
//! ```
//! with the reorganization energy `l`, the driving force `e` and the coupling `d` in units of
//! `k_B T`. The reactant is at `q = -1/2` and the product at `1/2`. The slowest relaxation of the
//! diffusion on this curve is the sum of the rates of both directions. Only its ratio to
//! the formula of Kramers for the same curve is used, so the friction does not matter.

use rgsafemath_core::exp_certified;

use crate::spectral::PI;

/// Points of the mesh, and its end behind the wells in thermal widths and in `q`.
const POINTS: usize = 2400;
const BEHIND: [f64; 2] = [6.0, 0.5];

/// Halvings in the searches for the eigenvalue and for the stationary points.
const HALVINGS: usize = 80;

/// The curve along the gap in units of `k_B T`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GapCurve {
    pub reorganization: f64,
    pub driving: f64,
    pub coupling: f64,
}

impl GapCurve {
    fn root(&self, q: f64) -> (f64, f64) {
        let half = self.reorganization * q + 0.5 * self.driving;
        (half, rgsafemath_core::hypot_certified(half, self.coupling))
    }

    fn value(&self, q: f64) -> f64 {
        self.reorganization * (q * q + 0.25) - 0.5 * self.driving - self.root(q).1
    }

    fn slope(&self, q: f64) -> f64 {
        let (half, root) = self.root(q);
        self.reorganization * (2.0 * q - half / root)
    }

    fn curvature(&self, q: f64) -> f64 {
        let root = self.root(q).1;
        let share = self.coupling / root;
        self.reorganization * (2.0 - self.reorganization * share * share / root)
    }

    /// Rate from the reactant to the product in units of the diffusion constant of `q`.
    pub fn rate(&self) -> f64 {
        let end = BEHIND[0] / (2.0 * self.reorganization).sqrt() + BEHIND[1];
        let step = 2.0 * end / (POINTS - 1) as f64;
        let values: Vec<f64> = (0..POINTS)
            .map(|i| self.value(i as f64 * step - end))
            .collect();
        // The symmetric matrix of the hops between neighbours. The product of a hop and its
        // reverse is one.
        let mut diagonal = vec![0.0; POINTS];
        for i in 1..POINTS {
            let half = 0.5 * (values[i] - values[i - 1]);
            diagonal[i - 1] += exp_certified(-half);
            diagonal[i] += exp_certified(half);
        }
        // Whether two eigenvalues lie below `value`, from the signs of the pivots. The lowest one
        // is zero.
        let two_below = |value: f64| {
            let mut below = 0;
            let mut pivot = f64::INFINITY;
            for entry in &diagonal {
                pivot = entry - value - 1.0 / pivot;
                if pivot == 0.0 {
                    pivot = f64::MIN_POSITIVE;
                }
                below += usize::from(pivot < 0.0);
            }
            below >= 2
        };
        let (mut low, mut high) = (-60.0_f64, 2.0);
        for _ in 0..HALVINGS {
            let middle = 0.5 * (low + high);
            if two_below(exp_certified(middle)) {
                high = middle;
            } else {
                low = middle;
            }
        }
        let both = exp_certified(0.5 * (low + high)) / (step * step);
        both / (1.0 + exp_certified(-self.driving))
    }

    /// The same by the formula of Kramers, with a harmonic well and top. `None` without a
    /// barrier.
    pub fn harmonic_rate(&self) -> Option<f64> {
        let places = |i: usize| i as f64 / POINTS as f64 - 0.5;
        let find = |from: usize, sign: f64| {
            let i = (from..=POINTS).find(|&i| sign * self.slope(places(i)) > 0.0)?;
            let (mut low, mut high) = (places(i.max(1) - 1), places(i));
            for _ in 0..HALVINGS {
                let middle = 0.5 * (low + high);
                if sign * self.slope(middle) > 0.0 {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            Some((i, 0.5 * (low + high)))
        };
        let (first, well) = find(0, 1.0)?;
        let (_, top) = find(first, -1.0)?;
        let bend = -self.curvature(well) * self.curvature(top);
        let height = self.value(top) - self.value(well);
        (bend > 0.0).then(|| bend.sqrt() / (2.0 * PI) * exp_certified(-height))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Far above `k_B T` the formula of Kramers is right up to the order of `k_B T` over the
    /// barrier.
    #[test]
    fn a_high_barrier_has_the_rate_of_kramers() {
        let ratio = |reorganization: f64| {
            let curve = GapCurve {
                reorganization,
                driving: 0.1 * reorganization,
                coupling: 0.1 * reorganization,
            };
            curve.rate() / curve.harmonic_rate().unwrap()
        };
        let [low, high] = [60.0, 120.0].map(|l| ratio(l) - 1.0);
        assert!(high.abs() < 0.1, "{high}");
        assert!((low / high - 2.0).abs() < 0.3, "{low} {high}");
    }

    /// Without a coupling the exact slowest rate of a cusp between two equal wells is that of
    /// one well with a wall that absorbs, whose mean time is a known integral.
    #[test]
    fn the_rate_is_that_of_the_mean_time_over_the_barrier() {
        let curve = GapCurve {
            reorganization: 60.0,
            driving: 0.0,
            coupling: 1e-6,
        };
        let steps = 4000;
        let end = -1.3;
        let width = -end / steps as f64;
        let (mut inside, mut time) = (0.0, 0.0);
        for i in 0..steps {
            let q = end + (i as f64 + 0.5) * width;
            inside += 0.5 * width * (-curve.value(q)).exp();
            time += width * curve.value(q).exp() * inside;
            inside += 0.5 * width * (-curve.value(q)).exp();
        }
        // The particle at the top comes back as often as it goes on.
        assert!((2.0 * time * curve.rate() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn a_curve_without_a_barrier_has_no_harmonic_rate() {
        let curve = GapCurve {
            reorganization: 6.0,
            driving: 0.0,
            coupling: 7.0,
        };
        assert!(curve.harmonic_rate().is_none());
        assert!(curve.rate() > 0.0);
    }
}
