//! The integral over the time of the hop between two quadratic surfaces.
//!
//! The golden-rule rate is the integral over `t` of
//! ```text
//! C(s + i t),   C(z) = Tr[exp(-(beta - z) H_0) exp(-z H_1)],   hbar = 1.
//! ```
//! The instanton is its leading order, with the stationary `s` of the action. For quadratic
//! surfaces `C` is a Gaussian integral at any complex time, so the whole integral is known.

use std::f64::consts::{LN_2, PI};

use faer::c64;
use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::linalg;

/// Modulus over its value at the start where the function has decayed.
const DECAYED: f64 = 1e-6;
/// Most times of the search for the end of the decay.
const MOST_TIMES: usize = 2500;
/// Intervals of the first and of the last sum over the decay.
const INTERVALS: [usize; 2] = [64, 4096];
/// Change of the integral between two sums that is accepted. The inverse Laplace transform
/// makes an error that changes with the temperature about a hundred times as large.
const CONVERGED: f64 = 1e-5;

/// One surface in its vibrations. An unstable one has an imaginary frequency.
struct Vibrations {
    frequencies: Vec<c64>,
    /// Row-major, one column for each vibration.
    directions: Vec<f64>,
    /// Stationary point in the directions of the vibrations, and its energy.
    centre: Vec<f64>,
    energy: f64,
}

impl Vibrations {
    fn new((energy, gradient, hessian): (f64, &[f64], &[f64])) -> Result<Self, SiError> {
        let n = gradient.len();
        let (curvatures, directions) = linalg::eigh(hessian, n)?;
        let slopes: Vec<f64> = (0..n)
            .map(|mode| {
                let direction: Vec<f64> =
                    directions.iter().skip(mode).step_by(n).copied().collect();
                exact_dot_f64(&direction, gradient)
            })
            .collect();
        let centre: Vec<f64> = (slopes.iter().zip(&curvatures))
            .map(|(slope, curvature)| -slope / curvature)
            .collect();
        let frequency = |curvature: &f64| match curvature.abs().sqrt() {
            w if *curvature < 0.0 => c64::new(0.0, w),
            w => c64::new(w, 0.0),
        };
        Ok(Self {
            frequencies: curvatures.iter().map(frequency).collect(),
            energy: energy + 0.5 * exact_dot_f64(&slopes, &centre),
            directions,
            centre,
        })
    }
}

/// `ln C`: the part that is analytic in the time, and the determinant, whose phase is known up
/// to a full turn.
struct LogTrace {
    analytic: c64,
    log_determinant: c64,
    /// Whether a factor of the determinant has a phase.
    turned: bool,
}

impl LogTrace {
    fn log_modulus(&self) -> f64 {
        self.analytic.re - 0.5 * self.log_determinant.re
    }
}

/// `C(z)` of a reactant and a product at one temperature.
pub(super) struct HopTime {
    beta: f64,
    states: [Vibrations; 2],
}

impl HopTime {
    /// Each surface has its energy, gradient and row-major Hessian at one point, in
    /// mass-weighted coordinates.
    pub fn new(surfaces: [(f64, &[f64], &[f64]); 2], beta: f64) -> Result<Self, SiError> {
        let [reactant, product] = surfaces;
        Ok(Self {
            beta,
            states: [Vibrations::new(reactant)?, Vibrations::new(product)?],
        })
    }

    /// `ln C(s + i t)`. The propagators are Gaussians in the sum and in the difference of their
    /// end points.
    fn log(&self, s: f64, t: f64) -> LogTrace {
        let (zero, one) = (c64::new(0.0, 0.0), c64::new(1.0, 0.0));
        let n = self.states[0].centre.len();
        let mut sums = vec![zero; n * n];
        let mut differences = sums.clone();
        let mut force = vec![zero; n];
        let mut analytic = zero;
        let mut factors = Vec::with_capacity(4 * n);
        for (state, time) in self
            .states
            .iter()
            .zip([c64::new(self.beta - s, -t), c64::new(s, t)])
        {
            analytic -= time * state.energy;
            for (mode, (w, centre)) in state.frequencies.iter().zip(&state.centre).enumerate() {
                let unstable = w.im != 0.0;
                // All functions here are even in the frequency.
                let w = if (*w * time).re < 0.0 { -*w } else { *w };
                let y = w * time;
                let small = (-y).exp();
                let tanh = w * (one - small) / (one + small);
                let coth = w * (one + small) / (one - small);
                analytic -= tanh * (centre * centre);
                // sinh(y) / w. The phase of a stable vibration makes many turns, and is analytic.
                let sinh = (one - small * small).ln() - LN_2 - w.ln();
                if unstable {
                    factors.push(sinh + y);
                } else {
                    factors.push(sinh);
                    analytic -= y * 0.5;
                }
                for i in 0..n {
                    let along = state.directions[i * n + mode];
                    force[i] += tanh * (centre * along);
                    for j in 0..=i {
                        let both = along * state.directions[j * n + mode];
                        sums[i * n + j] += tanh * both;
                        differences[i * n + j] += coth * both;
                    }
                }
            }
        }
        analytic += eliminate(&mut sums, &mut force, &mut factors);
        eliminate(&mut differences, &mut [], &mut factors);
        LogTrace {
            analytic,
            log_determinant: factors.iter().fold(zero, |sum, factor| sum + *factor),
            turned: factors.iter().any(|factor| factor.im.abs() > 1e-6),
        }
    }

    /// `ln C(s)`, or `None` when a singularity lies between `s` and the start of the real axis,
    /// where a factor of the determinant changes its sign.
    fn log_start(&self, s: f64) -> Option<f64> {
        let start = self.log(s, 0.0);
        let log = start.log_modulus();
        (log.is_finite() && !start.turned).then_some(log)
    }

    /// Logarithm of the integral of `C(s + i t)` over `t`.
    ///
    /// Vibrations that are not damped bring the function back later. A continuous spectrum has
    /// no such return, so the integral ends with half a period of the slowest vibration. Where
    /// the function has not decayed by then, it fades out over the second half of this time: a
    /// sharp end would jump from one temperature to the next.
    pub fn log_integral(&self, s: f64) -> Option<f64> {
        let log_start = self.log_start(s)?;
        let near = 1e-3 * self.beta;
        let [before, after] = [self.log_start(s - near)?, self.log_start(s + near)?];
        let curvature = (before + after - 2.0 * log_start) / (near * near);
        if !(curvature.is_finite() && curvature > 0.0) {
            return None;
        }
        let step = 0.5 / curvature.sqrt();
        let slowest = (self.states.iter().flat_map(|state| &state.frequencies))
            .map(|w| w.re + w.im)
            .fold(f64::INFINITY, f64::min);
        let half = (PI / slowest).min(MOST_TIMES as f64 * step);
        let count = (half / step).ceil() as usize;
        let modulus = |t: f64| exp_certified(self.log(s, t).log_modulus() - log_start);
        let last = (1..=count)
            .rev()
            .find(|k| modulus(*k as f64 * step) >= DECAYED)
            .unwrap_or(0);
        let decayed = last < count;
        let end = if decayed {
            (last + 1) as f64 * step
        } else {
            half
        };
        let start = self.log(s, 0.0);
        let sum = |intervals: usize| {
            let mut phase = 0.0;
            let values: Vec<f64> = (0..=intervals)
                .map(|k| {
                    let part = k as f64 / intervals as f64;
                    let log = self.log(s, end * part);
                    // The branch of the root is the one next to the last time.
                    let turn = log.log_determinant.im - phase;
                    phase += turn - 2.0 * PI * (turn / (2.0 * PI)).round();
                    let angle = log.analytic.im - start.analytic.im - 0.5 * phase;
                    let fade = if decayed || part <= 0.5 {
                        1.0
                    } else {
                        (PI * (part - 0.5)).cos().powi(2)
                    };
                    let share = if k == 0 || k == intervals { 0.5 } else { 1.0 };
                    share * fade * exp_certified(log.log_modulus() - log_start) * angle.cos()
                })
                .collect();
            2.0 * exact_sum_f64(&values) * end / intervals as f64
        };
        let [mut intervals, most] = INTERVALS;
        let mut last = sum(intervals);
        while intervals < most {
            intervals *= 2;
            let found = sum(intervals);
            if ((found - last) / found).abs() < CONVERGED {
                return (found > 0.0).then(|| log_start + ln_certified(found));
            }
            last = found;
        }
        None
    }
}

/// `b A^-1 b` for a complex symmetric matrix, whose lower part `a` has. The logarithms of the
/// pivots, whose sum is that of the determinant, go to `factors`. The real part is positive
/// definite where all vibrations are stable, so the pivots then have positive real parts in any
/// order and their logarithms have no jumps.
fn eliminate(a: &mut [c64], b: &mut [c64], factors: &mut Vec<c64>) -> c64 {
    let n = a.len().isqrt();
    let mut squared = c64::new(0.0, 0.0);
    for k in 0..n {
        let pivot = a[k * n + k];
        factors.push(pivot.ln());
        let column: Vec<c64> = (k + 1..n).map(|i| a[i * n + k]).collect();
        if let Some(value) = b.get(k).copied() {
            squared += value * value / pivot;
            for (i, below) in (k + 1..n).zip(&column) {
                b[i] -= *below * value / pivot;
            }
        }
        for (i, below) in (k + 1..n).zip(&column) {
            let ratio = *below / pivot;
            for (j, other) in (k + 1..=i).zip(&column) {
                a[i * n + j] -= ratio * *other;
            }
        }
    }
    squared
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spin_boson::SpinBoson;

    /// The surfaces of a bath have one set of vibrations, and its exact rate comes from a sum
    /// over the modes.
    #[test]
    fn a_bath_has_its_exact_rate() {
        let energy = 67.1;
        for driving_force in [0.0, 16.8] {
            let modes = 12;
            let bath = SpinBoson::debye(modes, energy, 2.4, driving_force).unwrap();
            let share = (0.5 * energy / modes as f64).sqrt();
            let slope: Vec<f64> = bath.frequencies().iter().map(|w| w * share).collect();
            let other: Vec<f64> = slope.iter().map(|g| -g).collect();
            let mut hessian = vec![0.0; modes * modes];
            for (j, w) in bath.frequencies().iter().enumerate() {
                hessian[j * (modes + 1)] = w * w;
            }
            let top = 0.25 * energy;
            let surfaces = [
                (top, &slope[..], &hessian[..]),
                (top - driving_force, &other[..], &hessian[..]),
            ];
            let found = HopTime::new(surfaces, 1.0)
                .unwrap()
                .log_integral(0.5 - 0.5 * driving_force / energy)
                .unwrap();
            let exact = bath.exact_rate(1.0, 1.0).unwrap().log_rate
                + bath.log_reactant_partition(1.0)
                - bath.zero_point_energy();
            assert!((found - exact).abs() < 1e-3, "{found} and {exact}");
        }
    }

    /// Two coordinates with other frequencies and directions on each surface. The values are
    /// from an independent program with an integral over a fine grid. The second product is
    /// unstable, and the integral does not depend on the line there.
    #[test]
    fn surfaces_of_other_frequencies_have_the_integral_of_a_fine_grid() {
        let hop = |scale: f64, product: &[f64], beta: f64| {
            let slopes = [[scale, 0.4 * scale], [-1.2 * scale, 0.3 * scale]];
            let surfaces = [
                (1.5 * scale, &slopes[0][..], &[1.0, 0.2, 0.2, 0.5][..]),
                (1.5 * scale, &slopes[1][..], product),
            ];
            HopTime::new(surfaces, beta).unwrap()
        };
        let bound = hop(8.0, &[1.3, -0.1, -0.1, 0.8], 3.0);
        let s = 1.383_833_863_082;
        assert!((bound.log_start(s).unwrap() + 4.840_038_648_866).abs() < 1e-10);
        assert!((bound.log_integral(s).unwrap() + 5.901_359).abs() < 2e-3);
        let unstable = hop(2.0, &[-0.3, 0.1, 0.1, 0.7], 4.0);
        for s in [0.98, 1.181, 1.38] {
            let found = unstable.log_integral(s).unwrap();
            assert!((found + 11.063_069).abs() < 1e-4, "{s}: {found}");
        }
    }

    /// The product is unstable with the frequency 3, and the fluctuations around the path have a
    /// negative eigenvalue from `3 s = 0.617` on. From `3 s = 1.232 pi` on there are two, and the
    /// determinant is positive again.
    #[test]
    fn a_line_behind_a_singularity_has_no_integral() {
        let surfaces = [
            (0.5, &[1.0][..], &[1.0][..]),
            (0.5, &[-1.0][..], &[-9.0][..]),
        ];
        let hop = HopTime::new(surfaces, 4.0).unwrap();
        assert!(hop.log_start(0.19 * PI / 3.0).is_some());
        for angle in [0.2, 1.2, 1.9] {
            assert!(hop.log_integral(angle * PI / 3.0).is_none(), "{angle}");
        }
    }
}
