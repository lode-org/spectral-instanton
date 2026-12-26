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
const DECAYED: f64 = 1e-4;
/// Intervals of the integral over the first decay, from the first to the last sum.
const INTERVALS: [usize; 5] = [64, 128, 256, 512, 1024];
/// Change of the integral between two sums that is accepted.
const CONVERGED: f64 = 1e-3;

/// One surface in its vibrations. An unstable one has an imaginary frequency.
struct Vibrations {
    frequencies: Vec<c64>,
    /// Stationary point in the directions of the vibrations, and its energy.
    centre: Vec<f64>,
    energy: f64,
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
    /// Logarithm of the integral over the real time to the end of the first decay.
    pub log_integral: Option<f64>,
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
            let centre: Vec<f64> = slopes
                .iter()
                .zip(&curvatures)
                .map(|(g, k)| -g / k)
                .collect();
            let frequency = |k: &f64| match k.abs().sqrt() {
                w if *k < 0.0 => c64::new(0.0, w),
                w => c64::new(w, 0.0),
            };
            let vibrations = Vibrations {
                frequencies: curvatures.iter().map(frequency).collect(),
                energy: energy + 0.5 * exact_dot_f64(&slopes, &centre),
                centre,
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
        let n = self.states[0].centre.len();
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
            for (frequency, centre) in vibrations.frequencies.iter().zip(&vibrations.centre) {
                // Every function here is even in the frequency.
                let flip = (*frequency * time).re < 0.0;
                let w = if flip { -*frequency } else { *frequency };
                let y = w * time;
                let small = (-y).exp();
                let one = c64::new(1.0, 0.0);
                tanh.push(w * (one - small) / (one + small));
                coth.push(w * (one + small) / (one - small));
                analytic -= tanh[tanh.len() - 1] * (centre * centre);
                let sinh = (one - small * small).ln() - LN_2 - w.ln();
                if frequency.im == 0.0 {
                    // Its phase can make many turns from one time to the next.
                    analytic -= y * 0.5;
                    log_determinant += sinh;
                } else {
                    log_determinant += sinh + y;
                    turned += (sinh + y).im.abs();
                }
            }
            let pull = tanh.iter().zip(&vibrations.centre);
            let pull: Vec<c64> = pull.map(|(tanh, centre)| *tanh * *centre).collect();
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

    /// The function along the line of the product time `s`, or `None` as for
    /// [`Self::log_start`].
    pub fn behaviour(&self, s: f64) -> Option<Behaviour> {
        let start = self.log_start(s)?;
        let step = 1e-3 * self.beta;
        let [before, after] = [self.log_start(s - step)?, self.log_start(s + step)?];
        let curvature = (before + after - 2.0 * start) / (step * step);
        if !(curvature.is_finite() && curvature > 0.0) {
            return None;
        }
        let frequencies = self.states.iter().flat_map(|state| &state.frequencies);
        let slowest = frequencies
            .map(|w| w.re + w.im)
            .fold(f64::INFINITY, f64::min);
        let half = PI / slowest;
        let modulus = |t: f64| exp_certified(self.log(s, t).log_modulus() - start);
        Some(Behaviour {
            returned: self.returned(&modulus, half, curvature.sqrt()),
            log_integral: self
                .first_decay(s, &modulus, half, curvature.sqrt())
                .map(|integral| start + ln_certified(integral)),
        })
    }

    /// The return on the line where the function is smallest on the real axis. Between two
    /// bound surfaces its logarithm is convex, so there is one such line, and no path is needed
    /// to find it. `None` when a surface is not bound.
    pub fn returned_without_path(&self) -> Option<f64> {
        let mut frequencies = self.states.iter().flat_map(|state| &state.frequencies);
        if !frequencies.all(|w| w.im == 0.0 && w.re > 0.0) {
            return None;
        }
        let step = 1e-3 * self.beta;
        let (mut low, mut high) = (2.0 * step, self.beta - 2.0 * step);
        let rise = |s: f64| Some(self.log_start(s + step)? - self.log_start(s - step)?);
        if !(rise(low)? < 0.0 && rise(high)? > 0.0) {
            return None;
        }
        while high - low > 1e-3 * step {
            let middle = 0.5 * (low + high);
            if rise(middle)? < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        self.behaviour(0.5 * (low + high))?.returned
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

    /// Integral of the function over its start, to the time where it has decayed or else is
    /// smallest within half a period of the slowest vibration.
    fn first_decay(
        &self,
        s: f64,
        modulus: &impl Fn(f64) -> f64,
        half: f64,
        width: f64,
    ) -> Option<f64> {
        let step = 0.5 / width;
        let (mut end, mut least) = (step, f64::INFINITY);
        for k in 1..MOST_TIMES {
            let t = k as f64 * step;
            let size = modulus(t);
            if t > half {
                break;
            }
            if size < least {
                (end, least) = (t, size);
            }
            if size < DECAYED {
                break;
            }
        }
        let start = self.log(s, 0.0);
        let sum = |intervals: usize| {
            let mut last = start.log_determinant.im;
            let mut turns = 0.0;
            let values: Vec<f64> = (0..=intervals)
                .map(|k| {
                    let log = self.log(s, end * k as f64 / intervals as f64);
                    let phase = log.log_determinant.im;
                    turns -= ((phase - last) / (2.0 * PI)).round();
                    last = phase;
                    let angle = log.analytic.im
                        - start.analytic.im
                        - 0.5 * (phase + 2.0 * PI * turns - start.log_determinant.im);
                    let share = if k == 0 || k == intervals { 0.5 } else { 1.0 };
                    share * exp_certified(log.log_modulus() - start.log_modulus()) * angle.cos()
                })
                .collect();
            2.0 * exact_sum_f64(&values) * end / intervals as f64
        };
        let mut last = f64::NAN;
        for intervals in INTERVALS {
            let found = sum(intervals);
            if ((found - last) / found).abs() < CONVERGED {
                return Some(found).filter(|integral| *integral > 0.0);
            }
            last = found;
        }
        None
    }
}

/// Energy, gradient and row-major Hessian of a surface at the crossing, in mass-weighted
/// coordinates.
pub(super) type Surface = (f64, Vec<f64>, Vec<f64>);

/// Both surfaces without the downward vibrations of the product, or `None` when these stay.
///
/// On a harmonic surface such a vibration takes the molecule away for good, and nothing comes
/// back. Where the molecule has a force along one of them, it does fall apart that way, and all
/// of them stay. Without a force they are bends that the molecule holds further out, and the
/// other vibrations then bring it back to the crossing. There is a force when the top along the
/// vibration is more than half a quantum above the crossing.
pub(super) fn without_free_bends(
    surfaces: [(f64, &[f64], &[f64]); 2],
) -> Result<Option<[Surface; 2]>, SiError> {
    let (_, gradient, hessian) = surfaces[1];
    let n = gradient.len();
    let (curvatures, directions) = linalg::eigh(hessian, n)?;
    let mode = |k: usize| -> Vec<f64> { (0..n).map(|i| directions[i * n + k]).collect() };
    let has_force = |k: usize| {
        let slope = exact_dot_f64(&mode(k), gradient);
        slope * slope > (-curvatures[k]).powf(1.5)
    };
    let (downward, kept): (Vec<usize>, Vec<usize>) = (0..n).partition(|k| curvatures[*k] < 0.0);
    if downward.is_empty() || kept.is_empty() || downward.into_iter().any(has_force) {
        return Ok(None);
    }
    let kept: Vec<Vec<f64>> = kept.into_iter().map(mode).collect();
    Ok(Some(surfaces.map(|(energy, gradient, hessian)| {
        let rows: Vec<&[f64]> = hessian.chunks_exact(n).collect();
        let bent = |b: &[f64]| -> Vec<f64> { rows.iter().map(|r| exact_dot_f64(r, b)).collect() };
        let bent: Vec<Vec<f64>> = kept.iter().map(|b| bent(b)).collect();
        let slopes = kept.iter().map(|a| exact_dot_f64(a, gradient)).collect();
        let within = kept
            .iter()
            .flat_map(|a| bent.iter().map(|b| exact_dot_f64(a, b)))
            .collect();
        (energy, slopes, within)
    })))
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
            assert!((integral - log).abs() < 2e-3, "{integral} and {log}");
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
            assert!((integral + 11.063_069).abs() < 2e-3, "{s}: {integral}");
            assert!(behaviour.returned.unwrap() < 1e-3);
        }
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
        let held = without_free_bends(surfaces).unwrap().unwrap();
        assert!(held.iter().all(|(_, slope, _)| slope.len() == 2));
        let held = [0, 1].map(|k| (held[k].0, &held[k].1[..], &held[k].2[..]));
        assert!(without_free_bends(held).unwrap().is_none());
        for (kelvin, expected) in [(300.0, 1.158), (500.0, 1.165), (1000.0, 1.200)] {
            let beta = 1.0 / (3.166_811_563e-6 * kelvin);
            let with_bend = Correlation::new(surfaces, beta).unwrap();
            assert!(with_bend.returned_without_path().is_none());
            let without = Correlation::new(held, beta).unwrap();
            let returned = without.returned_without_path().unwrap();
            assert!((returned - expected).abs() < 0.01, "{kelvin} K: {returned}");
        }
    }

    /// The top along the downward vibration is `g^2 / 2 w^2` above the crossing, and half a
    /// quantum is `w / 2`. One vibration with a force keeps all of them.
    #[test]
    fn a_downward_vibration_with_a_force_stays_and_keeps_the_others() {
        let frequency: f64 = 0.003;
        let limit = frequency.powf(1.5);
        let down = -frequency * frequency;
        let hessian = [2e-5, 0.0, 0.0, 0.0, down, 0.0, 0.0, 0.0, 0.5 * down];
        let left_out = |force: f64| {
            let slope = [1e-3, force, 0.0];
            let surface = (0.0, &slope[..], &hessian[..]);
            without_free_bends([surface; 2]).unwrap()
        };
        assert!(left_out(1.01 * limit).is_none());
        let [_, (_, slope, _)] = left_out(0.99 * limit).unwrap();
        assert_eq!(slope.len(), 1);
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
        let turns = correlation.log(1.9 * PI / 3.0, 0.0).turned / PI;
        assert!((turns - 2.0).abs() < 1e-9, "{turns}");
    }
}
