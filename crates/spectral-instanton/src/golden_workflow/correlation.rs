//! The flux correlation function of two quadratic surfaces, and what it says about the
//! instanton between them.
//!
//! For quadratic surfaces the trace
//! ```text
//! C(z) = Tr[exp(-(beta - z) H_0) exp(-z H_1)],   z = s + i t,   hbar = 1
//! ```
//! is a Gaussian integral at any complex time. The golden-rule rate is the integral of it over
//! `t`, and the instanton is the leading order of this integral.

use std::f64::consts::{LN_2, PI, SQRT_2};

use faer::c64;
use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::linalg;

/// Periods of the slowest vibration over which the function can come back, as for a bath.
const PERIODS: usize = 12;
/// Most times at which the function is taken to see whether it comes back.
const MOST_TIMES: usize = 60_000;
/// Modulus over its value at the start where the first decay ends.
const DECAYED: f64 = 1e-6;
/// Most times of the search for the end of the first decay.
const DECAY_TIMES: usize = 2500;
/// Intervals of the first and of the last sum over the first decay.
const INTERVALS: [usize; 2] = [64, 4096];
/// Change of the integral between two sums that is accepted. The inverse Laplace transform
/// makes an error that changes with the temperature about a hundred times as large.
const CONVERGED: f64 = 1e-5;
/// Below this product of a frequency and a time the propagator is a series in it.
const SLOW: f64 = 0.1;
/// Below this product of a frequency and `beta` a direction is flat and has no period.
const FLAT: f64 = 1e-5;

/// One surface in its vibrations. An unstable one has an imaginary frequency.
struct Vibrations {
    frequencies: Vec<c64>,
    /// Gradient in the directions of the vibrations, and the energy, where it was taken.
    slopes: Vec<f64>,
    energy: f64,
}

/// The propagator of one vibration for the time `t`. Every function here is even in the
/// frequency, and stays finite when the frequency is zero.
struct Propagator {
    /// `w tanh(w t / 2)` and `w coth(w t / 2)`.
    tanh: c64,
    coth: c64,
    /// `tanh(w t / 2) / w`.
    pull: c64,
    /// `(t / 2 - pull) / w^2`, the action that a slope gains.
    gain: c64,
    /// `ln(exp(-w t) sinh(w t) / w)`, for the frequency with a positive real part of `w t`.
    sinh: c64,
    /// This `w t`.
    turn: c64,
}

impl Propagator {
    fn new(frequency: c64, time: c64) -> Self {
        let one = c64::new(1.0, 0.0);
        let half = time * 0.5;
        let flip = (frequency * time).re < 0.0;
        let w = if flip { -frequency } else { frequency };
        let y = w * time;
        if y.norm() < SLOW {
            let z = y * y * 0.25;
            let series = |terms: [f64; 5]| {
                let sum = |sum: c64, term: &f64| sum * z + *term;
                terms.iter().rev().fold(c64::new(0.0, 0.0), sum)
            };
            let tanh = one
                - z * series([
                    1.0 / 3.0,
                    -2.0 / 15.0,
                    17.0 / 315.0,
                    -62.0 / 2835.0,
                    1382.0 / 155_925.0,
                ]);
            let gain = series([
                1.0 / 24.0,
                -1.0 / 60.0,
                17.0 / 2520.0,
                -31.0 / 11_340.0,
                691.0 / 623_700.0,
            ]);
            let sinh = z * series([2.0 / 3.0, -4.0 / 45.0, 64.0 / 2835.0, -32.0 / 4725.0, 0.0]);
            return Self {
                tanh: w * w * half * tanh,
                coth: one / (half * tanh),
                pull: half * tanh,
                gain: time * time * time * gain,
                sinh: time.ln() + sinh - y,
                turn: y,
            };
        }
        let small = (-y).exp();
        let (tanh, square) = ((one - small) / (one + small), w * w);
        let pull = tanh / w;
        Self {
            tanh: w * tanh,
            coth: w / tanh,
            pull,
            gain: (half - pull) / square,
            sinh: (one - small * small).ln() - LN_2 - w.ln(),
            turn: y,
        }
    }
}

/// `C(z)` of a reactant and a product at one temperature.
pub(super) struct Correlation {
    beta: f64,
    states: [Vibrations; 2],
    /// Directions of the vibrations of the product in those of the reactant, row-major.
    turn: Vec<f64>,
}

/// `ln C`: the part that is analytic in the time, and the part with a phase that is known up
/// to a full turn of the determinant.
#[derive(Clone, Copy)]
struct LogTrace {
    analytic: c64,
    log_determinant: c64,
    /// Sum of the sizes of the phases of the factors of the determinant. On the real axis it
    /// is pi for each negative one.
    turned: f64,
}

impl LogTrace {
    fn log_modulus(self) -> f64 {
        self.analytic.re - 0.5 * self.log_determinant.re
    }
}

/// What the correlation function does after the start of a path.
#[derive(Clone, Copy, Debug)]
pub(super) struct Behaviour {
    /// Largest integral of the modulus over one later period of the slowest vibration, over
    /// the one around zero. `None` when it takes too many times.
    pub returned: Option<f64>,
    /// See [`Correlation::log_integral`].
    pub log_integral: Option<f64>,
    /// See [`Correlation::log_leading`].
    pub log_leading: Option<f64>,
}

impl Behaviour {
    /// Logarithm of the integral over its leading order.
    pub fn log_factor(self) -> Option<f64> {
        Some(self.log_integral? - self.log_leading?)
    }
}

/// The start of a line `s + i t`.
#[derive(Clone, Copy)]
struct Start {
    /// `ln C(s)`.
    log: f64,
    /// Root of the curvature of `ln C`, the inverse width of the first decay.
    width: f64,
    /// Half a period of the slowest vibration.
    half: f64,
}

impl Correlation {
    /// Each surface has its energy, gradient and row-major Hessian at one point, in
    /// mass-weighted coordinates.
    pub fn new(surfaces: [(f64, &[f64], &[f64]); 2], beta: f64) -> Result<Self, SiError> {
        let n = surfaces[0].1.len();
        let solve = |(energy, gradient, hessian): (f64, &[f64], &[f64])| {
            let (curvatures, directions) = linalg::eigh(hessian, n)?;
            let slopes: Vec<f64> = (0..n)
                .map(|mode| {
                    let direction: Vec<f64> = (0..n).map(|i| directions[i * n + mode]).collect();
                    exact_dot_f64(&direction, gradient)
                })
                .collect();
            let frequency = |k: &f64| match k.abs().sqrt() {
                w if *k < 0.0 => c64::new(0.0, w),
                w => c64::new(w, 0.0),
            };
            let vibrations = Vibrations {
                frequencies: curvatures.iter().map(frequency).collect(),
                slopes,
                energy,
            };
            Ok::<_, SiError>((vibrations, directions))
        };
        let [(reactant, from), (product, to)] = [solve(surfaces[0])?, solve(surfaces[1])?];
        let overlap = |i: usize, j: usize| (0..n).map(|k| from[k * n + i] * to[k * n + j]).sum();
        Ok(Self {
            beta,
            states: [reactant, product],
            turn: (0..n * n).map(|cell| overlap(cell / n, cell % n)).collect(),
        })
    }

    /// `ln C(s + i t)`, in the vibrations of the reactant.
    fn log(&self, s: f64, t: f64) -> LogTrace {
        let n = self.states[0].slopes.len();
        let times = [c64::new(self.beta - s, -t), c64::new(s, t)];
        let mut analytic = c64::new(0.0, 0.0);
        let mut log_determinant = c64::new(0.0, 0.0);
        let mut turned = 0.0;
        // The propagators are Gaussians in the sum and in the difference of the end points.
        let mut sums = vec![c64::new(0.0, 0.0); n * n];
        let mut differences = sums.clone();
        let mut force = vec![c64::new(0.0, 0.0); n];
        for (state, (vibrations, time)) in self.states.iter().zip(times).enumerate() {
            let mut tanh = Vec::with_capacity(n);
            let mut coth = Vec::with_capacity(n);
            analytic -= time * vibrations.energy;
            let mut pull = Vec::with_capacity(n);
            for (frequency, slope) in vibrations.frequencies.iter().zip(&vibrations.slopes) {
                let mode = Propagator::new(*frequency, time);
                analytic += mode.gain * (slope * slope);
                tanh.push(mode.tanh);
                coth.push(mode.coth);
                pull.push(mode.pull * -*slope);
                if frequency.im == 0.0 {
                    // Its phase can make many turns from one time to the next.
                    analytic -= mode.turn * 0.5;
                    log_determinant += mode.sinh;
                } else {
                    log_determinant += mode.sinh + mode.turn;
                    turned += (mode.sinh + mode.turn).im.abs();
                }
            }
            for i in 0..n {
                if state == 0 {
                    force[i] += pull[i] * SQRT_2;
                    sums[i * n + i] += tanh[i];
                    differences[i * n + i] += coth[i];
                    continue;
                }
                let row = &self.turn[i * n..(i + 1) * n];
                for (pull, turn) in pull.iter().zip(row) {
                    force[i] += *pull * (SQRT_2 * turn);
                }
                for j in 0..=i {
                    let other = &self.turn[j * n..(j + 1) * n];
                    for (k, (a, b)) in row.iter().zip(other).enumerate() {
                        sums[i * n + j] += tanh[k] * (a * b);
                        differences[i * n + j] += coth[k] * (a * b);
                    }
                }
            }
        }
        let (sums, squared, turned_sums) = eliminate(&mut sums, &mut force);
        let (differences, _, turned_differences) = eliminate(&mut differences, &mut []);
        LogTrace {
            analytic: analytic + squared * 0.5,
            log_determinant: log_determinant + sums + differences,
            turned: turned + turned_sums + turned_differences,
        }
    }

    /// `ln C(s)` on the real axis, or `None` when a singularity lies between `s` and the start of
    /// the axis. The fluctuations around the path between the surfaces then have a negative
    /// eigenvalue, and so has one factor of the determinant. Two of them leave the determinant
    /// positive.
    pub fn log_start(&self, s: f64) -> Option<f64> {
        let start = self.log(s, 0.0);
        let log = start.log_modulus();
        (log.is_finite() && start.turned < 1e-6).then_some(log)
    }

    /// `None` as for [`Self::log_start`], or where the function does not fall along the line.
    fn start(&self, s: f64) -> Option<Start> {
        let log = self.log_start(s)?;
        let step = 1e-3 * self.beta;
        let [before, after] = [self.log_start(s - step)?, self.log_start(s + step)?];
        let curvature = (before + after - 2.0 * log) / (step * step);
        let frequencies = self.states.iter().flat_map(|state| &state.frequencies);
        let slowest = frequencies
            .map(|w| w.re + w.im)
            .filter(|w| *w * self.beta > FLAT)
            .fold(f64::INFINITY, f64::min);
        (curvature.is_finite() && curvature > 0.0).then_some(Start {
            log,
            width: curvature.sqrt(),
            half: PI / slowest,
        })
    }

    /// `|C(s + i t)|` over its value at the start.
    fn modulus(&self, s: f64, start: Start, t: f64) -> f64 {
        exp_certified(self.log(s, t).log_modulus() - start.log)
    }

    /// The function along the line of the product time `s`, or `None` as for
    /// [`Self::log_start`].
    pub fn behaviour(&self, s: f64) -> Option<Behaviour> {
        let start = self.start(s)?;
        Some(Behaviour {
            returned: self.returned(&|t| self.modulus(s, start, t), start.half, start.width),
            log_integral: self.log_integral(s),
            log_leading: self.log_leading(s),
        })
    }

    fn returned(&self, modulus: &impl Fn(f64) -> f64, half: f64, width: f64) -> Option<f64> {
        let count = (2.0 * half * width).ceil().max(16.0);
        if count * (2 * PERIODS) as f64 > MOST_TIMES as f64 {
            return None;
        }
        let count = count as usize;
        let place = |k: usize| (k as f64 + 0.5) * half / count as f64;
        let weights: Vec<f64> = (0..2 * PERIODS)
            .map(|part| {
                let values = (0..count).map(|k| modulus(place(part * count + k)));
                exact_sum_f64(&values.collect::<Vec<_>>())
            })
            .collect();
        let periods = weights[1..].windows(2);
        let largest = periods
            .map(|pair| 0.5 * (pair[0] + pair[1]))
            .fold(0.0, f64::max);
        Some(largest / weights[0]).filter(|share| share.is_finite())
    }

    /// Leading order of [`Self::log_integral`], which is what the instanton between the surfaces
    /// gives. `s` has to be the time that makes the action stationary.
    ///
    /// The action has a maximum there along the real axis, so `exp(-action)` is a Gaussian in
    /// `t`, and the determinant keeps its value.
    pub fn log_leading(&self, s: f64) -> Option<f64> {
        let curvature = self.action_curvature(s)?;
        (curvature > 0.0)
            .then(|| self.log(s, 0.0).log_modulus() + 0.5 * ln_certified(2.0 * PI / curvature))
    }

    /// Minus the second derivative of the action in the time `s` on the product.
    ///
    /// Differences of the action are too noisy for a rate at an energy, and wrong next to a
    /// singularity. With `x` for the hop in the units of [`Self::log`], minus the action has
    /// the part `F S^-1 F / 2 = F x / 2`, and `x' = S^-1 (F' - S' x)`.
    fn action_curvature(&self, s: f64) -> Option<f64> {
        let n = self.states[0].slopes.len();
        // Directions of the vibrations of a state in those of the reactant.
        let direction = |state: usize, i: usize, k: usize| match state {
            0 => f64::from(u8::from(i == k)),
            _ => self.turn[i * n + k],
        };
        let times = [self.beta - s, s];
        // `tanh(w t / 2) / w` of each vibration. The derivatives of all other functions follow
        // from it and from `w^2`.
        let pulls = [0, 1].map(|state| -> Vec<f64> {
            let frequencies = self.states[state].frequencies.iter();
            let time = c64::new(times[state], 0.0);
            frequencies
                .map(|w| Propagator::new(*w, time).pull.re)
                .collect()
        });
        let squares = [0, 1].map(|state| -> Vec<f64> {
            let frequencies = self.states[state].frequencies.iter();
            frequencies.map(|w| (*w * *w).re).collect()
        });
        let mut stiffness = vec![0.0; n * n];
        let mut force = vec![0.0; n];
        for state in [0, 1] {
            for k in 0..n {
                let pull = pulls[state][k];
                for i in 0..n {
                    let along = direction(state, i, k);
                    force[i] -= SQRT_2 * along * self.states[state].slopes[k] * pull;
                    for j in 0..n {
                        stiffness[i * n + j] +=
                            along * squares[state][k] * pull * direction(state, j, k);
                    }
                }
            }
        }
        let hop = linalg::solve(&stiffness, n, &force).ok()?;
        let mut terms = Vec::with_capacity(4 * n + 1);
        let mut change = vec![0.0; n];
        for (state, sign) in [(0, -1.0), (1, 1.0)] {
            for k in 0..n {
                let (square, slope) = (squares[state][k], self.states[state].slopes[k]);
                let pull = pulls[state][k];
                let first = 0.5 * (1.0 - square * pull * pull);
                let second = -square * pull * first;
                let place = exact_sum_f64(
                    &(0..n)
                        .map(|i| direction(state, i, k) * hop[i])
                        .collect::<Vec<_>>(),
                );
                terms.push(slope * slope * pull * first);
                terms.push(-second * place * (SQRT_2 * slope + 0.5 * square * place));
                let part = -sign * first * (SQRT_2 * slope + square * place);
                for (i, change) in change.iter_mut().enumerate() {
                    *change += direction(state, i, k) * part;
                }
            }
        }
        let answer = linalg::solve(&stiffness, n, &change).ok()?;
        terms.push(exact_dot_f64(&change, &answer));
        Some(exact_sum_f64(&terms)).filter(|curvature| curvature.is_finite())
    }

    /// Logarithm of the integral of `C(s + i t)` over `t`, to the end of the first decay.
    ///
    /// Vibrations that are not damped bring the function back later. A continuous spectrum has
    /// no such return, so the integral ends with half a period of the slowest vibration. Where
    /// the function has not decayed by then, it fades out over the second half of this time: a
    /// sharp end would jump from one temperature to the next.
    pub fn log_integral(&self, s: f64) -> Option<f64> {
        let start = self.start(s)?;
        let step = 0.5 / start.width;
        let half = start.half.min(DECAY_TIMES as f64 * step);
        let count = (half / step).ceil() as usize;
        let last = (1..=count)
            .rev()
            .find(|k| self.modulus(s, start, *k as f64 * step) >= DECAYED)
            .unwrap_or(0);
        let decayed = last < count;
        let end = if decayed {
            (last + 1) as f64 * step
        } else {
            half
        };
        let first = self.log(s, 0.0);
        let sum = |intervals: usize| {
            let mut phase = 0.0;
            let values: Vec<f64> = (0..=intervals)
                .map(|k| {
                    let part = k as f64 / intervals as f64;
                    let log = self.log(s, end * part);
                    // The branch of the root is the one next to the last time.
                    let turn = log.log_determinant.im - phase;
                    phase += turn - 2.0 * PI * (turn / (2.0 * PI)).round();
                    let angle = log.analytic.im - first.analytic.im - 0.5 * phase;
                    let fade = if decayed || part <= 0.5 {
                        1.0
                    } else {
                        (PI * (part - 0.5)).cos().powi(2)
                    };
                    let share = if k == 0 || k == intervals { 0.5 } else { 1.0 };
                    share * fade * exp_certified(log.log_modulus() - start.log) * angle.cos()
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
                return (found > 0.0).then(|| start.log + ln_certified(found));
            }
            last = found;
        }
        None
    }
}

/// Logarithm of the determinant of a complex symmetric matrix, whose lower part `a` has, and
/// `b A^-1 b`, and the sum of the sizes of the phases of the pivots. The real part is positive definite where all vibrations are stable. The pivots
/// then have positive real parts in any order, so their logarithms have no jumps.
fn eliminate(a: &mut [c64], b: &mut [c64]) -> (c64, c64, f64) {
    let zero = c64::new(0.0, 0.0);
    let n = a.len().isqrt();
    let (mut log, mut squared, mut turned) = (zero, zero, 0.0);
    let mut column = vec![zero; n];
    for k in 0..n {
        let pivot = a[k * n + k];
        let factor = pivot.ln();
        log += factor;
        turned += factor.im.abs();
        for i in k + 1..n {
            column[i] = a[i * n + k] / pivot;
        }
        if let Some(value) = b.get(k).copied() {
            squared += value * value / pivot;
            for i in k + 1..n {
                b[i] -= column[i] * value;
            }
        }
        for i in k + 1..n {
            for j in k + 1..=i {
                let change = column[i] * a[j * n + k];
                a[i * n + j] -= change;
            }
        }
    }
    (log, squared, turned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spin_boson::SpinBoson;

    /// The surfaces of a bath have one set of vibrations, and its exact rate and its return
    /// come from a sum over the modes.
    #[test]
    fn a_bath_has_its_exact_rate_and_its_return() {
        let energy = 67.1;
        for (modes, driving_force) in [(12, 0.0), (12, 16.8), (4, 0.0)] {
            let bath = SpinBoson::debye(modes, energy, 2.4, driving_force).unwrap();
            let omega = bath.frequencies();
            let share = energy / modes as f64;
            let slope: Vec<f64> = omega.iter().map(|w| w * (0.5 * share).sqrt()).collect();
            let other: Vec<f64> = slope.iter().map(|g| -g).collect();
            let mut hessian = vec![0.0; modes * modes];
            for (j, w) in omega.iter().enumerate() {
                hessian[j * (modes + 1)] = w * w;
            }
            let top = 0.25 * energy;
            let surfaces = [
                (top, &slope[..], &hessian[..]),
                (top - driving_force, &other[..], &hessian[..]),
            ];
            let correlation = Correlation::new(surfaces, 1.0).unwrap();
            let s = 0.5 - 0.5 * driving_force / energy;
            let found = correlation.behaviour(s).unwrap();
            if driving_force == 0.0 {
                // By symmetry, half the time is the stationary one that the bath uses.
                let returned = bath.correlation_return(1.0).unwrap();
                let here = found.returned.unwrap();
                assert!(
                    (here - returned).abs() < 0.02 * returned.max(0.01),
                    "{here} and {returned}"
                );
            }
            let exact = bath.exact_rate(1.0, 1.0).unwrap();
            let log = bath.log_reactant_partition(1.0) - bath.zero_point_energy() + exact.log_rate;
            let integral = found.log_integral.unwrap();
            assert!((integral - log).abs() < 1e-3, "{integral} and {log}");
        }
    }

    /// Two coordinates with other frequencies and directions on each surface. The values are
    /// from an independent program with an integral over a fine grid. The second product is
    /// unstable, and the integral does not depend on the line there.
    #[test]
    fn surfaces_of_other_frequencies_have_the_integral_of_a_fine_grid() {
        let reactant = [1.0, 0.2, 0.2, 0.5];
        let bound = [1.3, -0.1, -0.1, 0.8];
        let correlation = |scale: f64, product: &[f64], beta: f64| {
            let slopes = [[scale, 0.4 * scale], [-1.2 * scale, 0.3 * scale]];
            let surfaces = [
                (1.5 * scale, &slopes[0][..], &reactant[..]),
                (1.5 * scale, &slopes[1][..], product),
            ];
            Correlation::new(surfaces, beta).unwrap()
        };
        let found = correlation(8.0, &bound, 3.0);
        let s = 1.383_833_863_082;
        assert!((found.log_start(s).unwrap() + 4.840_038_648_866).abs() < 1e-10);
        let behaviour = found.behaviour(s).unwrap();
        let returned = behaviour.returned.unwrap();
        assert!((returned - 0.088_87).abs() < 1e-3, "{returned}");
        assert!((behaviour.log_integral.unwrap() + 5.901_359).abs() < 2e-3);

        let unstable = correlation(2.0, &[-0.3, 0.1, 0.1, 0.7], 4.0);
        for s in [0.98, 1.181, 1.38] {
            let behaviour = unstable.behaviour(s).unwrap();
            let integral = behaviour.log_integral.unwrap();
            assert!((integral + 11.063_069).abs() < 1e-4, "{s}: {integral}");
            assert!(behaviour.returned.unwrap() < 1e-3);
        }
    }

    /// The series of a slow vibration and the closed form meet, also for complex times and for an
    /// imaginary frequency.
    #[test]
    fn a_slow_vibration_has_the_propagator_of_a_fast_one() {
        let time = c64::new(1.0, 0.7);
        for direction in [c64::new(1.0, 0.0), c64::new(0.0, 1.0)] {
            let at = |size: f64| Propagator::new(direction * (size / time.norm()), time);
            let [series, closed] = [at(SLOW * (1.0 - 1e-9)), at(SLOW * (1.0 + 1e-9))];
            let pairs = [
                (series.tanh, closed.tanh),
                (series.coth, closed.coth),
                (series.pull, closed.pull),
                (series.gain, closed.gain),
                (series.sinh + series.turn, closed.sinh + closed.turn),
            ];
            for (k, (a, b)) in pairs.into_iter().enumerate() {
                assert!((a - b).norm() < 1e-7 * b.norm(), "{k}: {a} and {b}");
            }
        }
    }

    /// `C(s)` of the reactant with the frequency 1 and a product that is a line is the limit of
    /// a product that is almost one.
    #[test]
    fn a_flat_product_has_the_integral_of_an_almost_flat_one() {
        let (slope, other) = ([4.0], [-5.0]);
        let at = |curvature: f64| {
            let product = [curvature];
            let surfaces = [
                (8.0, &slope[..], &[1.0][..]),
                (8.0, &other[..], &product[..]),
            ];
            Correlation::new(surfaces, 3.0)
                .unwrap()
                .behaviour(1.2)
                .unwrap()
        };
        let flat = at(0.0);
        for curvature in [1e-5, -1e-5] {
            let near = at(curvature).log_integral.unwrap();
            assert!((flat.log_integral.unwrap() - near).abs() < 1e-3);
        }
        assert!(flat.returned.unwrap() < 1e-3);
    }

    /// The product is unstable with the frequency 3. The fluctuations have a negative eigenvalue
    /// from `3 s = 0.617` on and a second one from `3 s = 1.232 pi` on, where the determinant is
    /// positive again.
    #[test]
    fn a_line_behind_two_sign_changes_is_behind_a_singularity() {
        let (slope, other) = ([1.0], [-1.0]);
        let surfaces = [
            (0.5, &slope[..], &[1.0][..]),
            (0.5, &other[..], &[-9.0][..]),
        ];
        let correlation = Correlation::new(surfaces, 4.0).unwrap();
        let start = |angle: f64| correlation.log_start(angle * PI / 3.0);
        assert!(start(0.19).is_some());
        assert!(start(0.2).is_none());
        assert!(start(1.2).is_none());
        assert!(start(1.9).is_none());
        for angle in [0.2, 1.2, 1.9] {
            let integral = correlation.log_integral(angle * PI / 3.0);
            assert!(integral.is_none(), "{angle}");
        }
        let turns = correlation.log(1.9 * PI / 3.0, 0.0).turned / PI;
        assert!((turns - 2.0).abs() < 1e-9, "{turns}");
    }
}
