//! The flux correlation function of two quadratic surfaces, and what it says about the
//! instanton between them.
//!
//! For quadratic surfaces the trace
//! ```text
//! C(z) = Tr[exp(-(beta - z) H_0) exp(-z H_1)],   z = s + i t,   hbar = 1
//! ```
//! is a Gaussian integral at any complex time. The golden-rule rate is the integral of it over
//! `t`, and the instanton is the leading order of this integral.

mod paths;

use std::f64::consts::{LN_2, PI, SQRT_2};

use faer::c64;
use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::linalg;

pub(super) use paths::QuadraticPath;

/// Periods of the slowest vibration over which the function can come back, as for a bath.
const PERIODS: usize = 12;
/// Most times at which the function is taken to see whether it comes back.
const MOST_TIMES: usize = 60_000;
/// Modulus over its value at the start where the first decay ends.
const DECAYED: f64 = 1e-6;
/// The same where the function has died out before its first return.
const DIED_OUT: f64 = 1e-2;
/// Most times of the search for the end of the first decay.
const DECAY_TIMES: usize = 2500;
/// Intervals of the first and of the last sum over the first decay.
const INTERVALS: [usize; 2] = [64, 4096];
/// Change of the integral between two sums that is accepted. The inverse Laplace transform
/// makes an error that changes with the temperature about a hundred times as large.
const CONVERGED: f64 = 1e-5;
/// Halvings of a stretch of the time in the search for a path.
const HALVINGS: i32 = 30;
/// Parts of the whole time in the search for a time at which the trace converges.
const INNER_TIMES: i32 = 64;
/// Largest logarithm of the function on a line over its smallest one, for the integral to stay on
/// that line.
const STEEP: f64 = 0.5;
/// Below this product of a frequency and a time the propagator is a series in it.
const SLOW: f64 = 0.1;
/// Below this product of a frequency and `beta` a direction is flat and has no period.
const FLAT: f64 = 1e-5;
/// Strides over half the time in the search for the line where the function is smallest.
const STRIDES: f64 = 8.0;
/// Growth of these strides. Each one is the first and a sixteenth of the way before it.
const GROWTH: f64 = 1.0 + 1.0 / 16.0;
/// Most strides of this search, to 2000 times the whole time.
const MOST_STRIDES: i32 = 128;

/// First stride from the time of a path to the smallest value on the real axis, over `beta`.
const FIRST_STRIDE: f64 = 1.0 / 1024.0;
/// Longest window for the later passes, 0.5 ps in atomic units. A slow vibration has one of its
/// own period. The lines of a rotation that is not classical come together later.
const LONGEST_WINDOW: f64 = 20_670.7;
/// Error of the logarithm of the integral up to which it has settled.
const SETTLED: f64 = 0.2;
/// Largest exponent of a level of the rotation.
const LARGEST_EXPONENT: f64 = 40.0;
/// Most angular momenta for the rotation of one molecule.
const MOST_MOMENTA: usize = 2000;

/// One surface in its vibrations. An unstable one has an imaginary frequency.
#[derive(Clone)]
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
#[derive(Clone)]
pub(super) struct Correlation {
    beta: f64,
    states: [Vibrations; 2],
    /// Directions of the vibrations of the reactant in the coordinates, in columns.
    directions: Vec<f64>,
    /// Directions of the vibrations of the product in those of the reactant, row-major.
    turn: Vec<f64>,
    most_times: usize,
}

/// `ln C`: the part that is analytic in the time, and the part with a phase that is known up
/// to a full turn of the determinant.
#[derive(Clone, Copy)]
struct LogTrace {
    analytic: c64,
    log_determinant: c64,
    /// On the real axis, whether the trace converges, see [`Correlation::log_start`].
    converges: bool,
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

/// The free rotation of a rigid molecule on both states.
#[derive(Clone, Debug)]
pub(super) struct FreeRotation {
    /// Rotational constants of the product over those of the reactant. There are two equal ones
    /// for a linear molecule.
    pub ratios: Vec<f64>,
    /// Geometric mean of the constants of the reactant, half the inverse moments of inertia.
    pub constant: f64,
}

impl FreeRotation {
    /// Logarithm of the classical trace for the times on both states.
    fn log_classical(ratios: &[f64], [reactant, product]: [c64; 2]) -> c64 {
        let logs = ratios
            .iter()
            .map(|ratio| (reactant + product * *ratio).ln());
        logs.fold(c64::new(0.0, 0.0), |sum, log| sum - log * 0.5)
    }

    fn mean_ratio(&self) -> f64 {
        let logs: Vec<f64> = self
            .ratios
            .iter()
            .map(|ratio| ln_certified(*ratio))
            .collect();
        exp_certified(exact_sum_f64(&logs) / logs.len() as f64)
    }

    /// The trace over the levels of a round body, or of a linear one.
    /// A body with three moments has no closed form for its levels, and its lines are less
    /// regular.
    fn quantum(&self, ratio: f64, [reactant, product]: [c64; 2]) -> c64 {
        let time = (reactant + product * ratio) * self.constant;
        let power = self.ratios.len() as i32 - 1;
        let mut sum = c64::new(0.0, 0.0);
        for j in 0..MOST_MOMENTA {
            let j = j as f64;
            let exponent = time * (j * (j + 1.0));
            if exponent.re > LARGEST_EXPONENT {
                break;
            }
            sum += (-exponent).exp() * (2.0 * j + 1.0).powi(power);
        }
        sum
    }
}

/// The integral with every later pass.
#[derive(Clone, Copy, Debug)]
pub(super) struct Settled {
    pub log: f64,
    /// Largest change of `log` with the window and with the levels of the rotation.
    pub spread: f64,
}

impl Settled {
    /// Whether the integral does not depend on its end.
    pub fn is_settled(&self) -> bool {
        self.spread < SETTLED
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
            directions: from,
            most_times: MOST_TIMES,
        })
    }

    /// The function for a product with an energy higher by `lift`.
    pub fn lifted(&self, lift: f64) -> Self {
        let mut lifted = self.clone();
        lifted.states[1].energy += lift;
        lifted
    }

    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Looks for a return at up to eight times as many times, for one very soft vibration beside
    /// stiff ones.
    pub fn with_more_times(self) -> Self {
        Self {
            most_times: 8 * MOST_TIMES,
            ..self
        }
    }

    /// Whether the reactant bends down in a direction. It then has no levels.
    pub fn reactant_bends_down(&self) -> bool {
        self.states[0].frequencies.iter().any(|w| w.im > 0.0)
    }

    /// `ln C(s + i t)`, in the vibrations of the reactant.
    fn log(&self, s: f64, t: f64) -> LogTrace {
        let n = self.states[0].slopes.len();
        let times = [c64::new(self.beta - s, -t), c64::new(s, t)];
        let mut analytic = c64::new(0.0, 0.0);
        let mut log_determinant = c64::new(0.0, 0.0);
        let mut converges = true;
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
                converges &= frequency.im * time.re.abs() < PI;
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
        let (sums, squared, negative_sums, turned_sums) = eliminate(&mut sums, &mut force);
        let (differences, _, negative_differences, turned_differences) =
            eliminate(&mut differences, &mut []);
        let inverted = times.iter().any(|time| time.re < 0.0);
        converges &= negative_sums == 0 && negative_differences == if inverted { n } else { 0 };
        LogTrace {
            analytic: analytic + squared * 0.5,
            log_determinant: log_determinant + sums + differences,
            converges,
            turned: turned + turned_sums + turned_differences,
        }
    }

    /// `ln C(s)` on the real axis, or `None` where the trace diverges.
    ///
    /// `C(s)` is the Laplace transform of a positive measure, the density of the pairs of an
    /// energy on each surface. The trace therefore converges on one interval of `s`, which ends at
    /// singularities, and in it the integral over the real time does not depend on `s`. In phase
    /// space the trace is the integral of a Gaussian, and it converges where
    /// - the sums are positive definite,
    /// - the differences are positive definite, or negative definite when the time on one surface
    ///   is negative, as in the inverted regime, and
    /// - every unstable vibration makes less than half a turn. At half a turn a loop on one surface
    ///   gains no action, or with a negative time the differences have a positive eigenvalue.
    ///
    /// Later the signs can be the right ones again, behind an even number of singularities.
    pub fn log_start(&self, s: f64) -> Option<f64> {
        let start = self.log(s, 0.0);
        let log = start.log_modulus();
        (log.is_finite() && start.converges).then_some(log)
    }

    /// `None` as for [`Self::log_start`], or where the function does not fall along the line.
    fn start(&self, s: f64) -> Option<Start> {
        let log = self.log_start(s)?;
        // A singularity can be closer to the path than a fixed step.
        let mut steps = (0..HALVINGS).map(|k| 1e-3 * self.beta * 0.5_f64.powi(k));
        let (step, before, after) =
            steps.find_map(|h| Some((h, self.log_start(s - h)?, self.log_start(s + h)?)))?;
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

    /// The line for the integral that belongs to the path at `s`, which is `s` itself where the
    /// function is about as small there as on any line.
    ///
    /// The path makes the action stationary, without the determinant. It can lie beside a
    /// singularity of the determinant, where the function begins with a sharp peak, and a sum over
    /// the time takes its steps and its end from the width of the peak. The integral does not
    /// depend on the line, and the function has no such peak where it is smallest.
    fn line(&self, s: f64) -> Option<f64> {
        let smallest = self.smallest_line(s)?;
        let steep = self.log_start(s)? - self.log_start(smallest)? > STEEP;
        Some(if steep { smallest } else { s })
    }

    /// The line on which the function is smallest, from a line `s` on which the trace converges.
    /// The logarithm is convex on all of these lines, so there is one.
    fn smallest_line(&self, s: f64) -> Option<f64> {
        let step = 1e-3 * self.beta;
        let rise = |s: f64| {
            let mut steps = (0..HALVINGS).map(|k| step * 0.5_f64.powi(k));
            steps.find_map(|h| Some(self.log_start(s + h)? - self.log_start(s - h)?))
        };
        let down = -step.copysign(rise(s)?);
        let falls = |s: f64| rise(s).is_some_and(|rise| rise * down < 0.0);
        let mut places = (0..HALVINGS).map(|k| s + down * 2.0_f64.powi(k));
        let behind = places.find(|place| !falls(*place))?;
        Some(bisect(s, behind, falls))
    }

    /// `|C(s + i t)|` over its value at the start.
    fn modulus(&self, s: f64, start: Start, t: f64) -> f64 {
        exp_certified(self.log(s, t).log_modulus() - start.log)
    }

    /// How much of the function comes back after its first decay, over what the first pass has, on
    /// the line of the product time `s`.
    ///
    /// It counts what the modulus is above its smallest value so far, over two periods of the
    /// slowest vibration of the reactant. So a slow decay is no return, and neither is the end of
    /// the first pass over a product that is nearly straight and has no period of its own.
    pub fn returned_to_reactant(&self, s: f64) -> Option<f64> {
        let line = self.line(s)?;
        let start = self.start(line)?;
        let slowest = (self.states[0].frequencies.iter())
            .map(|w| w.re)
            .filter(|w| *w * self.beta > FLAT)
            .fold(f64::INFINITY, f64::min);
        let step = 0.25 / start.width;
        let count = (4.0 * PI / slowest / step).ceil().min(MOST_TIMES as f64) as usize;
        let mut lowest = 1.0_f64;
        let (mut first, mut later) = (Vec::with_capacity(count), Vec::with_capacity(count));
        for k in 0..count {
            let value = self.modulus(line, start, (k as f64 + 0.5) * step);
            lowest = lowest.min(value);
            first.push(lowest);
            later.push(value - lowest);
        }
        let share = exact_sum_f64(&later) / exact_sum_f64(&first);
        share.is_finite().then_some(share)
    }

    /// The function along the line of the product time `s`, or `None` as for
    /// [`Self::log_start`].
    pub fn behaviour(&self, s: f64) -> Option<Behaviour> {
        let line = self.line(s)?;
        let start = self.start(line)?;
        Some(Behaviour {
            returned: self.returned(&|t| self.modulus(line, start, t), start.half, start.width),
            log_integral: self.log_integral(s),
            log_leading: self.log_leading(s),
        })
    }

    /// The time of the minimum of `ln C(s) + more(s)` that is downhill from `from`, on the part of
    /// the real axis where the trace converges. `None` where it diverges at `from` or where the
    /// function falls up to an end.
    ///
    /// `ln C` is convex there and infinite at the ends, see [`Self::log_start`], and has this
    /// minimum only, also beyond the times of a path. `more` can bend it down, and is known near
    /// `from` only. The integral is far smaller than its leading order at a time where the function
    /// is still large, and a line there loses it to the end of the first decay.
    pub fn smallest(&self, from: f64, more: impl Fn(f64) -> f64) -> Option<f64> {
        self.log_start(from)?;
        let step = 1e-6 * self.beta;
        let searched = -self.beta + step..=2.0 * self.beta - step;
        let value = |s: f64| self.log_start(s).map_or(f64::INFINITY, |log| log + more(s));
        let rises = |s: f64| value(s + step) > value(s - step);
        let side = if rises(from) { -1.0 } else { 1.0 };
        let falls = |s: f64| {
            searched.contains(&s) && self.log_start(s).is_some() && rises(s) == (side < 0.0)
        };
        let place = |k: i32| from + side * FIRST_STRIDE * self.beta * strides(k);
        let behind = (1..=MOST_STRIDES).find(|k| !falls(place(*k)))?;
        let time = bisect(place(behind - 1), place(behind), falls);
        searched.contains(&(time + side * step)).then_some(time)
    }

    /// Minus the second derivative of `ln C` along the line from `s`.
    pub fn curvature(&self, s: f64) -> Option<f64> {
        Some(self.start(s)?.width.powi(2))
    }

    /// Logarithm of the integral of `C(s + i t)` over all `t`, with a molecule that turns
    /// freely. `None` where one of the integrals has no value above zero.
    ///
    /// The trace of the rotation falls with the time where the two states have different moments
    /// of inertia. Without it a molecule that both states hold has separate levels and no rate.
    /// The rotation is rigid and classical. Windows of three lengths, each a normal
    /// distribution, show whether the integral has settled, and so does a round body of the same
    /// size with its levels.
    ///
    /// A vibration can be too slow to follow until it comes back. The rotation has made the
    /// function smaller by then, and the first return on both sides, as large as the start without
    /// the rotation, is in the spread. `None` where this is as much as the integral.
    pub fn log_settled(&self, s: f64, rotation: &FreeRotation) -> Option<Settled> {
        let start = self.start(s)?;
        let period = 2.0 * start.half;
        let step = 0.25 / start.width;
        let longest = LONGEST_WINDOW
            .max(period)
            .min(step * MOST_TIMES as f64 / 3.0);
        if longest < LONGEST_WINDOW {
            return None;
        }
        let windows = [0.25 * longest, 0.5 * longest, longest];
        let count = (3.0 * longest / step).ceil();
        let times = |t: f64| [c64::new(self.beta - s, -t), c64::new(s, t)];
        let ratio = rotation.mean_ratio();
        let round = vec![ratio; rotation.ratios.len()];
        let classical = FreeRotation::log_classical(&rotation.ratios, times(0.0));
        let smooth = FreeRotation::log_classical(&round, times(0.0));
        let levels = rotation.quantum(ratio, times(0.0)).re;
        let first = self.log(s, 0.0);
        let mut phase = 0.0;
        let mut sums: [Vec<f64>; 5] = Default::default();
        for k in 0..=count as usize {
            let t = k as f64 * step;
            let log = self.log(s, t);
            let turn = log.log_determinant.im - phase;
            phase += turn - 2.0 * PI * (turn / (2.0 * PI)).round();
            let size = exp_certified(log.log_modulus() - start.log);
            let angle = log.analytic.im - first.analytic.im - 0.5 * phase;
            let share = if k == 0 { 0.5 } else { 1.0 };
            let vibrations = c64::new(angle.cos(), angle.sin()) * (share * size);
            let window = |length: f64| exp_certified(-0.5 * (t / length).powi(2));
            let turned =
                (FreeRotation::log_classical(&rotation.ratios, times(t)) - classical).exp();
            for (sum, length) in sums.iter_mut().zip(windows) {
                sum.push((vibrations * turned).re * window(length));
            }
            let smooth = (FreeRotation::log_classical(&round, times(t)) - smooth).exp();
            let levels = rotation.quantum(ratio, times(t)) / levels;
            for (sum, turned) in sums[3..].iter_mut().zip([smooth, levels]) {
                sum.push((vibrations * turned).re * window(longest));
            }
        }
        let found = sums.map(|values| 2.0 * step * exact_sum_f64(&values));
        if !found.iter().all(|value| *value > 0.0) {
            return None;
        }
        let logs = found.map(ln_certified);
        let changes = [logs[0] - logs[2], logs[1] - logs[2], logs[4] - logs[3]];
        let spread = changes
            .iter()
            .fold(0.0, |most: f64, change| most.max(change.abs()));
        let missed = if longest < period {
            let turned = FreeRotation::log_classical(&rotation.ratios, times(period)) - classical;
            2.0 * exp_certified(turned.re) * (2.0 * PI).sqrt() / (start.width * found[2])
        } else {
            0.0
        };
        (missed < 1.0).then(|| Settled {
            log: start.log + logs[2],
            spread: spread + missed,
        })
    }

    /// The return on the line where the function is smallest on the real axis. Between two
    /// bound surfaces its logarithm is convex, so there is one such line, and no path is needed
    /// to find it. In the inverted regime it is before zero or after the whole time. `None` when
    /// a surface is not bound.
    pub fn returned_without_path(&self) -> Option<f64> {
        let mut frequencies = self.states.iter().flat_map(|state| &state.frequencies);
        if !frequencies.all(|w| w.im == 0.0 && w.re > 0.0) {
            return None;
        }
        let step = 1e-3 * self.beta;
        let rise = |s: f64| Some(self.log_start(s + step)? - self.log_start(s - step)?);
        let half = 0.5 * self.beta;
        let stride = -half.copysign(rise(half)?) / STRIDES;
        let falls = |s: f64| rise(s).is_some_and(|rise| rise * stride < 0.0);
        // The function also rises towards the singularity where the trace stops to converge.
        let place = |k: i32| half + stride * strides(k);
        let behind = (1..=MOST_STRIDES).find(|k| !falls(place(*k)))?;
        self.behaviour(bisect(place(behind - 1), place(behind), falls))?
            .returned
    }

    fn returned(&self, modulus: &impl Fn(f64) -> f64, half: f64, width: f64) -> Option<f64> {
        let count = (2.0 * half * width).ceil().max(16.0);
        if count * (2 * PERIODS) as f64 > self.most_times as f64 {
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
        // Behind a singularity both signs can change together.
        let here = self.log(s, 0.0);
        let square = curvature * here.log_determinant.im.cos().signum();
        (square > 0.0).then(|| here.log_modulus() + 0.5 * ln_certified(2.0 * PI / curvature.abs()))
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

    /// Logarithm of the integral of `C(s + i t)` over `t` to the first time where the function has
    /// died out, on the line where it is smallest. The path can be behind a singularity.
    ///
    /// Without a damped vibration the function comes back later. A path crosses once, so its rate
    /// has no part of what comes after the function has died out. A rise before that belongs to the
    /// first pass, since a fast vibration can make one while the others still decay. `None` when
    /// the function does not die out.
    pub fn log_first_pass(&self) -> Option<f64> {
        let s = self.smallest_line(self.inside()?)?;
        let start = self.start(s)?;
        let step = 0.1 / start.width;
        let modulus = |k: usize| self.modulus(s, start, k as f64 * step);
        let mut last = (1..=5 * DECAY_TIMES).find(|k| modulus(*k) <= DIED_OUT)?;
        while modulus(last + 1) < modulus(last) && modulus(last) > DECAYED {
            last += 1;
        }
        self.log_integral_to(s, start, last as f64 * step, true)
    }

    /// Logarithm of the integral of `C(s + i t)` over `t`, to the end of the first decay.
    ///
    /// Vibrations that are not damped bring the function back later. A continuous spectrum has
    /// no such return, so the integral ends with half a period of the slowest vibration. Where
    /// the function has not decayed by then, it fades out over the second half of this time: a
    /// sharp end would jump from one temperature to the next.
    pub fn log_integral(&self, s: f64) -> Option<f64> {
        let s = self.line(s)?;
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
        self.log_integral_to(s, start, end, decayed)
    }

    /// The integral up to the time `end`, over the second half of which a function that has not
    /// `decayed` fades out.
    fn log_integral_to(&self, s: f64, start: Start, end: f64, decayed: bool) -> Option<f64> {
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

/// The length of `count` strides, each longer than the last one by [`GROWTH`].
fn strides(count: i32) -> f64 {
    (GROWTH.powi(count) - 1.0) / (GROWTH - 1.0)
}

/// The last place from `from` to `to` where `holds` is true, which it is at `from`.
fn bisect(mut from: f64, mut to: f64, holds: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..HALVINGS {
        let middle = 0.5 * (from + to);
        if holds(middle) {
            from = middle;
        } else {
            to = middle;
        }
    }
    from
}

/// Energy, gradient and row-major Hessian of a surface at the crossing, in mass-weighted
/// coordinates.
pub(super) type Surface = (f64, Vec<f64>, Vec<f64>);

/// Both surfaces without the downward vibrations of the product, or `None` when these stay.
///
/// On a harmonic surface such a vibration takes the molecule away for good, and nothing comes
/// back. A product that holds the molecule further out brings it back to the crossing.
///
/// `asked` says that the product itself is asked whether it holds the molecule. All downward
/// vibrations are left out then, also those with a force, and nothing may be left. Where it
/// cannot be asked, it falls apart when the molecule has a force along one of them, or most of
/// its force along all of them, and then they stay. There is a force when the top along the
/// vibration is more than half a quantum above the crossing.
pub(super) fn without_free_bends(
    surfaces: [(f64, &[f64], &[f64]); 2],
    asked: bool,
) -> Result<Option<[Surface; 2]>, SiError> {
    let (_, gradient, hessian) = surfaces[1];
    let n = gradient.len();
    let (curvatures, directions) = linalg::eigh(hessian, n)?;
    let mode = |k: usize| -> Vec<f64> { (0..n).map(|i| directions[i * n + k]).collect() };
    let force = |k: usize| exact_dot_f64(&mode(k), gradient).powi(2);
    let has_force = |k: usize| force(k) > (-curvatures[k]).powf(1.5);
    let (downward, kept): (Vec<usize>, Vec<usize>) = (0..n).partition(|k| curvatures[*k] < 0.0);
    let along: f64 = downward.iter().map(|k| force(*k)).sum();
    let most = along > 0.5 * exact_dot_f64(gradient, gradient);
    let falls = kept.is_empty() || most || downward.iter().any(|k| has_force(*k));
    if downward.is_empty() || (falls && !asked) {
        return Ok(None);
    }
    let kept: Vec<Vec<f64>> = kept.into_iter().map(mode).collect();
    Ok(Some(within(surfaces, &kept)))
}

/// Both surfaces along these directions, with no step along any other one.
pub(super) fn within(surfaces: [(f64, &[f64], &[f64]); 2], kept: &[Vec<f64>]) -> [Surface; 2] {
    surfaces.map(|(energy, gradient, hessian)| {
        let n = gradient.len();
        let rows: Vec<&[f64]> = hessian.chunks_exact(n).collect();
        let bent = |b: &[f64]| -> Vec<f64> { rows.iter().map(|r| exact_dot_f64(r, b)).collect() };
        let bent: Vec<Vec<f64>> = kept.iter().map(|b| bent(b)).collect();
        let slopes = kept.iter().map(|a| exact_dot_f64(a, gradient)).collect();
        let within = kept
            .iter()
            .flat_map(|a| bent.iter().map(|b| exact_dot_f64(a, b)))
            .collect();
        (energy, slopes, within)
    })
}

/// Logarithm of the determinant of a complex symmetric matrix, whose lower part `a` has, and
/// `b A^-1 b`, and the number of pivots with a negative real part. The real part is positive
/// definite where all vibrations are stable. The pivots then have positive real parts in any
/// order, so their logarithms have no jumps.
fn eliminate(a: &mut [c64], b: &mut [c64]) -> (c64, c64, usize, f64) {
    let zero = c64::new(0.0, 0.0);
    let n = a.len().isqrt();
    let (mut log, mut squared, mut negative, mut turned) = (zero, zero, 0, 0.0);
    let mut column = vec![zero; n];
    for k in 0..n {
        let pivot = a[k * n + k];
        let factor = pivot.ln();
        log += factor;
        negative += usize::from(pivot.re < 0.0);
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
    (log, squared, negative, turned)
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

    /// Two bound states of one vibration have separate lines, and an integral only where the
    /// rotation spreads them.
    #[test]
    fn the_later_passes_settle_with_another_moment_of_inertia() {
        let frequency = 1_000.0 * super::super::INVERSE_CM;
        let slope = 1.5 * frequency.powf(1.5);
        let hessian = [frequency * frequency];
        let surfaces = [
            (0.0, &[slope][..], &hessian[..]),
            (-0.3 * frequency, &[-slope][..], &hessian[..]),
        ];
        let beta = 1.0 / (crate::units::KB_HARTREE * 500.0);
        let correlation = Correlation::new(surfaces, beta).unwrap();
        let time = correlation.smallest(0.5 * beta, |_| 0.0).unwrap();
        let settled = |ratio: f64| {
            let constant = 2.0 * super::super::INVERSE_CM;
            let ratios = vec![ratio; 3];
            let all = correlation.log_settled(time, &FreeRotation { ratios, constant });
            all.filter(Settled::is_settled)
        };
        assert!(settled(1.0).is_none());
        let all = settled(1.4).unwrap();
        assert!(all.log.is_finite(), "{all:?}");
    }

    /// A molecule on a gentle slope is still close to the crossing point after one vibration of the
    /// reactant, and on a steep one it is far away.
    #[test]
    fn a_straight_product_has_a_return_where_its_slope_is_gentle() {
        let frequency = 1_000.0 * super::super::INVERSE_CM;
        let beta = 1.0 / (crate::units::KB_HARTREE * 500.0);
        let returned = |slope: f64| {
            let slope = slope * frequency.powf(1.5);
            let surfaces = [
                (
                    0.0,
                    &[4.0 * frequency.powf(1.5)][..],
                    &[frequency * frequency][..],
                ),
                (0.0, &[-slope][..], &[0.0][..]),
            ];
            let correlation = Correlation::new(surfaces, beta).unwrap();
            let from = correlation.path(0.5).unwrap().time;
            let time = correlation.smallest(from, |_| 0.0).unwrap();
            correlation.returned_to_reactant(time).unwrap()
        };
        let [gentle, steep] = [0.3, 2.0].map(returned);
        assert!(gentle > 0.1 && steep < 1e-3, "{gentle} and {steep}");
    }

    /// A product without a force constant along one vibration never comes back in it. With a very
    /// small one it does after nanoseconds, when the rotation has made the function small.
    #[test]
    fn a_vibration_too_slow_to_come_back_counts_as_flat() {
        let frequency = 1_000.0 * super::super::INVERSE_CM;
        let slope = 1.5 * frequency.powf(1.5);
        let reactant = [frequency * frequency, 0.0, 0.0, frequency * frequency];
        let beta = 1.0 / (crate::units::KB_HARTREE * 300.0);
        let settled = |slow: f64, ratio: f64| {
            let slow = slow * super::super::INVERSE_CM;
            let product = [frequency * frequency, 0.0, 0.0, slow * slow];
            let surfaces = [
                (0.0, &[slope, slope][..], &reactant[..]),
                (-0.3 * frequency, &[-slope, -slope][..], &product[..]),
            ];
            let correlation = Correlation::new(surfaces, beta).unwrap();
            let time = correlation.smallest(0.5 * beta, |_| 0.0).unwrap();
            let constant = 0.4 * super::super::INVERSE_CM;
            let ratios = vec![ratio; 3];
            correlation.log_settled(time, &FreeRotation { ratios, constant })
        };
        let flat = settled(0.0, 1.4).unwrap();
        let slow = settled(0.01, 1.4).unwrap();
        assert!(flat.is_settled() && slow.is_settled(), "{flat:?} {slow:?}");
        assert!((flat.log - slow.log).abs() < 1e-4, "{flat:?} {slow:?}");
        assert!(settled(0.01, 1.0).is_none());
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

    /// What the turning adds is a polynomial, which can fall without end far from the paths.
    #[test]
    fn the_smallest_value_is_the_one_downhill_from_the_path() {
        let reactant = [1.0, 0.2, 0.2, 0.5];
        let product = [1.3, -0.1, -0.1, 0.8];
        let surfaces = [
            (12.0, &[8.0, 3.2][..], &reactant[..]),
            (12.0, &[-9.6, 2.4][..], &product[..]),
        ];
        let correlation = Correlation::new(surfaces, 3.0).unwrap();
        let alone = correlation.smallest(1.0, |_| 0.0).unwrap();
        let slope = |s: f64| correlation.log_start(s + 1e-4).unwrap();
        assert!((slope(alone) - slope(alone - 2e-4)).abs() < 1e-6);
        let steep = 10.0 * correlation.curvature(alone).unwrap();
        for from in [alone - 0.3, alone + 0.02] {
            let found = correlation.smallest(from, |s| -steep * (s - alone).powi(3));
            assert!((found.unwrap() - alone).abs() < 1e-4, "{found:?} {alone}");
        }
        let beside = correlation.smallest(alone + 0.1, |s| -steep * (s - alone).powi(3));
        assert!(beside.unwrap() > alone + 0.5);
    }

    /// The stationary point of the action alone is at a singularity here, so the line has to start
    /// where the whole function is smallest. The integral is from a sum over the time with numpy.
    #[test]
    fn the_first_pass_starts_where_the_function_is_smallest() {
        let mass = 8.0 * crate::dft::AMU_TO_AU;
        let over = |k: [f64; 9]| k.map(|k| k / mass);
        let (x, y, z) = (0.026_296_258, 0.042_315_287_3, -0.048_339_227_1);
        let reactant = [0.566_213_243_4, 0.324_972_712_8, 0.468_332_116_4];
        let [a, b, c] = reactant;
        let own = over([a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, c]);
        let [a, b, c] = [0.275_782_627, 0.195_941_518_8, 0.504_997_549_2];
        let product = over([a, x, y, x, b, z, y, z, c]);
        let force = [-0.027_734_411_6, 0.095_909_033_2, -0.006_580_125_2];
        let force = force.map(|f: f64| f / mass.sqrt());
        let surfaces = [
            (0.0, &[0.0; 3][..], &own[..]),
            (-0.071_808_357_6, &force[..], &product[..]),
        ];
        let beta = 1.0 / (crate::units::KB_HARTREE * 300.0);
        let correlation = Correlation::new(surfaces, beta).unwrap();
        let levels = reactant.map(|k| (2.0 * (0.5 * beta * (k / mass).sqrt()).sinh()).ln());
        let log_partition = -levels.iter().sum::<f64>();
        let coupling = 1e-5_f64;
        let log_rate = correlation.log_first_pass().unwrap() - log_partition + 2.0 * coupling.ln()
            - crate::dft::AU_TIME_S.ln();
        assert!((log_rate - 0.4582_f64.ln()).abs() < 2e-3, "{log_rate}");
    }

    /// A row of three atoms that vibrates in a well of the product just below the crossing. The
    /// two stretches are those of a surface of potlibc, and the values are from an independent
    /// program. The bend curves down on the product and has no force.
    #[test]
    fn a_free_bend_does_not_hide_the_return_of_the_stretches() {
        let slopes = [
            [2.160_902_124_895_94e-3, -1.958_902_937_051_04e-3, 0.0],
            [-1.582_732_096_125_57e-4, 1.434_764_029_141_25e-4, 0.0],
        ];
        let hessian = |stretches: [f64; 3], bend: f64| {
            let [a, b, c] = stretches;
            [a, b, 0.0, b, c, 0.0, 0.0, 0.0, bend]
        };
        let hessians = [
            hessian(
                [1.278_101_377e-4, -8.728_733_122e-5, 8.672_524_222e-5],
                3.51e-5,
            ),
            hessian(
                [1.030_711_799e-4, -2.330_450_994e-5, 2.837_230_529e-5],
                -2.51e-6,
            ),
        ];
        let surfaces = [0, 1].map(|k| (0.0, &slopes[k][..], &hessians[k][..]));
        let held = without_free_bends(surfaces, false).unwrap().unwrap();
        assert!(held.iter().all(|(_, slope, _)| slope.len() == 2));
        let held = [0, 1].map(|k| (held[k].0, &held[k].1[..], &held[k].2[..]));
        assert!(without_free_bends(held, false).unwrap().is_none());
        for (kelvin, expected) in [(300.0, 1.158), (500.0, 1.165), (1000.0, 1.200)] {
            let beta = 1.0 / (3.166_811_563e-6 * kelvin);
            let with_bend = Correlation::new(surfaces, beta).unwrap();
            assert!(with_bend.returned_without_path().is_none());
            let without = Correlation::new(held, beta).unwrap();
            let returned = without.returned_without_path().unwrap();
            assert!((returned - expected).abs() < 0.01, "{kelvin} K: {returned}");
        }
    }

    /// One of two equal vibrations has the forces, so all of the function comes back after each
    /// period. The path has the share `f` of its time on the product, below 0 and above 1 in the
    /// inverted regime.
    #[test]
    fn the_return_is_found_wherever_the_path_has_its_time() {
        let curvature = 0.01_f64.powi(2);
        let hessian = [curvature, 0.0, 0.0, curvature];
        for f in [-40.0_f64, -3.3, -0.3, 0.0005, 0.4, 0.9995, 1.3, 4.3, 41.0] {
            let force: f64 = 0.02;
            let slopes = [[force, 0.0], [force * (1.0 - 1.0 / f), 0.0]];
            let scale = force / slopes[1][0].abs().max(force);
            let slopes = slopes.map(|slope| slope.map(|part| part * scale));
            let surfaces = [0, 1].map(|k| (0.0, &slopes[k][..], &hessian[..]));
            let correlation = Correlation::new(surfaces, 300.0).unwrap();
            let returned = correlation.returned_without_path();
            assert!(
                returned.is_some_and(|share| (share - 1.0).abs() < 1e-6),
                "{f}: {returned:?}"
            );
        }
    }

    /// The top along the downward vibration is `g^2 / 2 w^2` above the crossing, and half a
    /// quantum is `w / 2`. One vibration with a force keeps all of them, unless the product
    /// itself is asked.
    #[test]
    fn a_downward_vibration_with_a_force_stays_where_the_product_cannot_be_asked() {
        let frequency: f64 = 0.003;
        let limit = frequency.powf(1.5);
        let down = -frequency * frequency;
        let hessian = [2e-5, 0.0, 0.0, 0.0, down, 0.0, 0.0, 0.0, 0.5 * down];
        let left_out = |other: f64, force: f64, asked: bool| {
            let slope = [other, force, 0.0];
            let surface = (0.0, &slope[..], &hessian[..]);
            without_free_bends([surface; 2], asked).unwrap()
        };
        assert!(left_out(1e-3, 1.01 * limit, false).is_none());
        for (force, asked) in [(0.99, false), (0.99, true), (1.01, true), (9.0, true)] {
            let [_, (_, slope, _)] = left_out(1e-3, force * limit, asked).unwrap();
            assert_eq!(slope.len(), 1, "{force}");
        }
        let weak = 0.5 * limit;
        assert!(left_out(0.9 * weak, weak, false).is_none());
        assert!(left_out(1.1 * weak, weak, false).is_some());
        assert!(left_out(0.9 * weak, weak, true).is_some());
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

    /// Two coordinates, turned against each other. Along the first one the product bends down, and
    /// it crosses the reactant again at `x = -4`, below the first crossing. The path of the
    /// first crossing is behind the singularity, and the integral belongs to the second one.
    #[test]
    fn the_integral_behind_a_singularity_belongs_to_the_second_crossing() {
        let surfaces = |turn: f64| {
            let (sin, cos) = turn.sin_cos();
            let slope = |g: f64| [g * cos, g * sin];
            let hessian = move |k: f64, across: f64| {
                let mixed = (k - across) * sin * cos;
                let diagonal = [
                    k * cos * cos + across * sin * sin,
                    k * sin * sin + across * cos * cos,
                ];
                [diagonal[0], mixed, mixed, diagonal[1]]
            };
            [
                (slope(3.0), hessian(1.0, 2.0)),
                (slope(-1.0), hessian(-1.0, 2.0)),
            ]
        };
        let mut last = None;
        for turn in [0.0, 0.7] {
            let both = surfaces(turn);
            let [a, b] = &both;
            let of = |s: &([f64; 2], [f64; 4])| (0.0, s.0, s.1);
            let [a, b] = [of(a), of(b)];
            let pair = [(a.0, &a.1[..], &a.2[..]), (b.0, &b.1[..], &b.2[..])];
            let correlation = Correlation::new(pair, 6.0).unwrap();
            assert!(correlation.log_start(2.0).is_none());
            let QuadraticPath { time, hop, .. } = correlation.convergent_path().unwrap();
            let integral = |s: f64| correlation.behaviour(s).unwrap().log_integral.unwrap();
            assert!((integral(time) - integral(0.8 * time)).abs() < 0.02);
            let along = hop[0] * turn.cos() + hop[1] * turn.sin();
            let across = hop[1] * turn.cos() - hop[0] * turn.sin();
            assert!((along + 4.0).abs() < 1e-6 && across.abs() < 1e-9, "{hop:?}");
            let found = (time, integral(time));
            let (first, log): (f64, f64) = *last.get_or_insert(found);
            assert!((found.0 - first).abs() < 1e-5 && (found.1 - log).abs() < 1e-9);
        }
    }

    /// The trace ends at `s = -1.785`, where the product is still below the reactant at the hop.
    #[test]
    fn a_trace_can_end_before_the_surfaces_cross() {
        let surfaces = |slope: f64| {
            let product = [slope, -0.4];
            let surfaces = [
                (0.0, &[1.0, -0.1][..], &[1.0, 0.0, 0.0, 1.6][..]),
                (0.0, &product[..], &[1.3, 0.0, 0.0, 0.5][..]),
            ];
            Correlation::new(surfaces, 5.0).unwrap()
        };
        let correlation = surfaces(1.4);
        assert!(correlation.log_start(-1.78).is_some() && correlation.log_start(-1.79).is_none());
        let refusal = correlation.convergent_path().err().unwrap().to_string();
        assert!(refusal.contains("-0.357 thermal times"), "{refusal}");
        assert!(surfaces(2.0).convergent_path().is_ok());
    }

    /// Between equal springs the trace converges at every time. The path can take longer than one
    /// thermal time, and far outside the equations of stiff springs are singular to rounding.
    #[test]
    fn the_path_between_equal_springs_is_found_at_any_time() {
        for (beta, part) in [(2.0, -1.2), (5.0, 3.0), (80.0, -0.05), (80.0, -0.2)] {
            let time: f64 = part * beta;
            let tanh = |time: f64| (0.5 * time).tanh();
            let slopes = [1.0, 2.0];
            let [reactant, product] = [tanh(beta - time), tanh(time)];
            let hop = -(slopes[0] * reactant + slopes[1] * product) / (reactant + product);
            let surfaces = [
                (0.0, &slopes[..1], &[1.0][..]),
                (-hop, &slopes[1..], &[1.0][..]),
            ];
            let correlation = Correlation::new(surfaces, beta).unwrap();
            let path = correlation.convergent_path().unwrap();
            assert!(
                (path.time / time - 1.0).abs() < 1e-6,
                "{part}: {}",
                path.time
            );
        }
    }

    /// The sums vanish at `s = -0.223_859`, see the test of the first singularity. The path is
    /// closer to it than the largest step of the second derivative.
    #[test]
    fn a_path_next_to_a_singularity_is_not_behind_it() {
        let surfaces = [(0.5, &[1.0][..], &[1.0][..]), (0.5, &[2.0][..], &[9.0][..])];
        let correlation = Correlation::new(surfaces, 4.0).unwrap();
        assert!(correlation.behaviour(-0.2235).is_some());
        assert!(correlation.behaviour(-0.2240).is_none());
    }

    /// The second direction has no force and bends down in the product, and its sums vanish just
    /// behind the path of the first one. The values are from an independent program with a fine
    /// grid over the first decay, on lines farther from the singularity.
    #[test]
    fn a_singularity_beside_the_path_does_not_change_the_integral() {
        let path = 1.345_335_453_417_433_5;
        for (behind, bend, expected) in [
            (0.3, 0.614_637_439_936_228_8, -21.972_714),
            (1e-3, 0.871_892_371_527_815_3, -21.376_058),
            (1e-5, 0.872_918_410_430_686, -21.372_653),
        ] {
            let surfaces = [
                (12.0, &[8.0, 0.0][..], &[1.0, 0.0, 0.0, 1.0][..]),
                (12.0, &[-9.6, 0.0][..], &[1.2996, 0.0, 0.0, -bend][..]),
            ];
            let correlation = Correlation::new(surfaces, 3.0).unwrap();
            assert!(correlation.log_start(path + 0.99 * behind).is_some());
            assert!(correlation.log_start(path + 1.01 * behind).is_none());
            let integral = correlation.log_integral(path).unwrap();
            assert!((integral - expected).abs() < 1e-4, "{behind}: {integral}");
        }
    }

    /// The line of the product time can be closer to an end of the axis than a thousandth of it.
    #[test]
    fn a_hop_close_to_an_end_is_not_behind_a_singularity() {
        let (slope, other) = ([1.0], [-2000.0]);
        let surfaces = [(3.0, &slope[..], &[1.0][..]), (3.0, &other[..], &[1.0][..])];
        let correlation = Correlation::new(surfaces, 4.0).unwrap();
        for s in [4.0 * 5e-4, 4.0 * 9e-5] {
            let behaviour = correlation.behaviour(s).unwrap();
            assert!(behaviour.log_integral.is_some(), "{s}");
        }
    }

    /// In the inverted regime the time on the product is negative. The values are from the
    /// independent program too. The bound product has a singularity from `s = -1.45` on.
    #[test]
    fn a_negative_time_on_the_product_is_not_behind_a_singularity() {
        let reactant = [1.0, 0.2, 0.2, 0.5];
        for (scale, product, s, log, integral) in [
            (8.0, [1.3, -0.1, -0.1, 0.8], -1.0, 36.791_713, 34.521_021),
            (4.0, [-0.3, 0.1, 0.1, 0.7], -1.0, -3.619_141, -3.979_742),
        ] {
            let slopes = [[scale, 0.4 * scale], [1.6 * scale, 0.7 * scale]];
            let surfaces = [
                (1.5 * scale, &slopes[0][..], &reactant[..]),
                (1.5 * scale, &slopes[1][..], &product[..]),
            ];
            let correlation = Correlation::new(surfaces, 3.0).unwrap();
            let start = correlation.log_start(s).unwrap();
            assert!((start - log).abs() < 1e-5, "{start}");
            let found = correlation.behaviour(s).unwrap().log_integral.unwrap();
            assert!((found - integral).abs() < 2e-3, "{found}");
            assert_eq!(correlation.log_start(-1.5).is_none(), product[0] > 0.0);
        }
        // Behind `s = -1.31` one zero of each kind has passed, with opposite signs.
        let surfaces = [
            (0.0, &[1.0, 0.4][..], &[2.7, -0.9, -0.9, 0.6][..]),
            (0.0, &[1.6, 0.7][..], &[1.5, 0.5, 0.5, 0.8][..]),
        ];
        let correlation = Correlation::new(surfaces, 3.0).unwrap();
        let starts = [-0.5, -1.0, -2.0].map(|s| correlation.log_start(s).is_some());
        assert_eq!(starts, [true, false, false]);
    }

    /// With the frequency 1 on the reactant and 3 on the product the sums vanish where
    /// `tanh((4 + x) / 2) = 3 tanh(3 x / 2)` at `x = -s`, and with 3 and 1 the differences where
    /// `3 coth(3 (4 + x) / 2) = coth(x / 2)`. Until there an inverted line has no singularity.
    /// The same holds with the surfaces exchanged and the time counted from the other end.
    #[test]
    fn an_inverted_line_is_free_up_to_the_first_singularity() {
        for (squares, free, behind) in [([1.0, 9.0], 0.22, 0.24), ([9.0, 1.0], 0.69, 0.70)] {
            let [reactant, product] = squares.map(|k| [k]);
            let (slope, other) = ([1.0], [2.0]);
            let surfaces = [
                (0.5, &slope[..], &reactant[..]),
                (0.5, &other[..], &product[..]),
            ];
            let forward = Correlation::new(surfaces, 4.0).unwrap();
            let [first, second] = surfaces;
            let backward = Correlation::new([second, first], 4.0).unwrap();
            for x in [1e-3, 0.1, free] {
                let [a, b] = [forward.log_start(-x), backward.log_start(4.0 + x)];
                assert!((a.unwrap() - b.unwrap()).abs() < 1e-9, "{squares:?} {x}");
            }
            assert!(forward.log_start(-behind).is_none());
            assert!(backward.log_start(4.0 + behind).is_none());
        }
    }

    /// Behind two singularities all signs are the right ones again, after a whole turn of the
    /// unstable vibration on either side.
    #[test]
    fn a_line_behind_a_whole_turn_is_behind_two_singularities() {
        let (slope, other) = ([1.0], [2.0]);
        let surfaces = [
            (0.5, &slope[..], &[1.0][..]),
            (0.5, &other[..], &[-1.0][..]),
        ];
        let correlation = Correlation::new(surfaces, 10.0).unwrap();
        for sign in [1.0, -1.0] {
            let starts = [1.5, 1.65, 3.2, 4.8, 6.4, 7.6].map(|s| correlation.log_start(sign * s));
            let found = starts.map(|start| start.is_some());
            assert_eq!(found, [true, false, false, false, false, false], "{sign}");
        }
    }
}
