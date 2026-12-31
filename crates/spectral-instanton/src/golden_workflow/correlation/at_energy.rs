//! `N(E)` of two quadratic surfaces.
//!
//! With `mu` for the density of the pairs of an energy on each surface,
//! ```text
//! C(z_0, z_1) = Tr[exp(-z_0 H_0) exp(-z_1 H_1)]
//!             = integral of mu(E_0, E_1) exp(-z_0 E_0 - z_1 E_1),
//! N(E) = 4 pi^2 V^2 mu(E, E).
//! ```
//! So `N(E)` is the inverse transform of `C(beta - s + i a, s + i b) exp((beta + i (a + b)) E)`
//! over both `a` and `b`, and its average with `exp(-beta E)` is the integral over the time of the
//! hop that a rate at a temperature has.
//!
//! The levels of a molecule are separate, so this is a sum of peaks. It is a number only after an
//! average over energies. A window in the times makes this average, and the result depends on its
//! width wherever the levels show one by one.

use std::f64::consts::PI;

use faer::c64;
use rayon::prelude::*;
use rgsafemath_core::{exp_certified, ln_certified};

use super::super::{within, WRONG};
use super::{Correlation, Evolution, HALVINGS};

/// Widths of the averages over the energy, in `k_B T`.
pub(in super::super) const WIDTHS: [f64; 3] = [1.0, 0.5, 0.25];
/// The windows of an average over its width. An average that changes much between them shows the
/// place of single levels and not a rate.
pub(in super::super) const WINDOWS: [f64; 3] = [1.25, 1.0, 0.8];

/// Time at which the window ends, over `hbar` divided by the width.
const LONGEST: f64 = 5.0;
/// Step of the times over the shortest time of the function.
const FINE: f64 = 0.25;
/// Growth of the steps with the time, before they reach the ones of the fastest vibration. The next
/// one is for a function that is narrow at long times too, where both times drive one soft vibration
/// against each other.
const GROWTHS: [f64; 3] = [0.7, 0.2, 0.06];
/// Largest relative change of an integral when every second pair of times is left out, like the
/// squares of one color on a chessboard. The error falls exponentially with the step, so that of all
/// pairs is about the square of this.
const SETTLED: f64 = 0.03;
/// What the sum over the times leaves at most of the logarithm of [`Correlation::log_at_energy`].
pub(in super::super) const SUM_ERROR: f64 = SETTLED * SETTLED;
/// An average below this part of the integral over the modulus is zero to rounding and to the step.
const VISIBLE: f64 = 3e-5;
/// The function counts as zero below this logarithm of its part of the value at the start.
const NOTHING: f64 = -36.0;
/// Most operations of an integral, counted as pairs of times and the cube of the vibrations.
const MOST_WORK: f64 = 2e10;

/// Logarithms of an average over the energy in each of the [`WINDOWS`]. `None` where the average is
/// not positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) struct Average(pub [Option<f64>; WINDOWS.len()]);

impl Average {
    /// The one with its width as the window.
    pub fn own(&self) -> Option<f64> {
        self.0[1]
    }

    /// The largest size of the logarithms, or `None` where the average depends on the window by
    /// more than a factor of [`WRONG`].
    pub fn steady(&self) -> Option<f64> {
        let own = self.own()?;
        self.0.iter().try_fold(0.0_f64, |most, log| {
            let log = (*log)?;
            within(WRONG, log - own).then(|| most.max(log.abs()))
        })
    }

    /// `change` gets each logarithm and its window.
    pub fn map(&self, change: impl Fn(f64, f64) -> Option<f64>) -> Self {
        let mut windows = WINDOWS.into_iter();
        Self(self.0.map(|log| {
            let window = windows.next()?;
            change(log?, window)
        }))
    }
}

/// The windows of the averages with the first `count` of the [`WIDTHS`], the narrowest one last.
fn windows(count: usize) -> Vec<f64> {
    let widths = WIDTHS[..count].iter();
    widths
        .flat_map(|width| WINDOWS.map(|window| width * window))
        .collect()
}

/// The window of an average over the energy without a second moment, so that an `N(E)` with a
/// curvature stays right. `square` is that of the time over `hbar` divided by the width.
pub(in super::super) fn window(square: f64) -> f64 {
    (1.0 + 0.5 * square) * exp_certified(-0.5 * square)
}

/// What the rotation has of its partition function at `beta + i t`, over that at `beta`: the
/// logarithm of the modulus, and the phase.
pub(in super::super) type Turning<'a> = &'a (dyn Fn(f64) -> (f64, f64) + Sync);

/// Times from zero on, and the weight of each one in an integral.
struct Times {
    places: Vec<f64>,
    weights: Vec<f64>,
}

impl Times {
    /// `rate` is the inverse width of the function around zero, and `fastest` a frequency that no
    /// part of it exceeds later. The time over `growth` is a width that it has at least. The steps
    /// change smoothly, so that the sum converges like one with equal steps.
    fn new([rate, growth, fastest]: [f64; 3], end: f64) -> Self {
        let step = |time: f64| {
            let grown = rgsafemath_core::hypot_certified(rate.recip(), growth * time);
            FINE / rgsafemath_core::hypot_certified(grown.recip(), fastest)
        };
        let mut places = vec![0.0];
        let mut time = 0.0;
        while time < end {
            let first = step(time);
            let second = step(time + 0.5 * first);
            let third = step(time + 0.5 * second);
            let last = step(time + third);
            time += (first + 2.0 * (second + third) + last) / 6.0;
            places.push(time);
        }
        let weights = places.iter().map(|time| step(*time)).collect();
        Self { places, weights }
    }
}

/// An integral over the times.
#[derive(Clone, Copy, Default)]
struct Sum {
    all: f64,
    /// Twice the part of the pairs of times whose places have an even sum.
    half: f64,
    /// The integral over the modulus.
    size: f64,
}

impl Sum {
    fn add(&mut self, value: f64, even: bool) {
        self.all += value;
        self.half += if even { 2.0 * value } else { 0.0 };
        self.size += value.abs();
    }

    fn settled(&self) -> bool {
        (self.all - self.half).abs() <= SETTLED * self.all.abs().max(VISIBLE * self.size)
    }

    fn visible(&self) -> Option<f64> {
        (self.all > VISIBLE * self.size).then_some(self.all)
    }
}

/// The phase of a determinant along a line on which it is continuous.
#[derive(Clone, Copy)]
struct Phase(f64);

impl Phase {
    fn follow(&mut self, angle: f64) -> f64 {
        let turn = angle - self.0;
        self.0 += turn - 2.0 * PI * (turn / (2.0 * PI)).round();
        self.0
    }
}

impl Correlation {
    /// Logarithm of the integral over both times on the line of the product time `s`, for each of
    /// [`WIDTHS`]. With the square of the coupling and over `2 pi` it is `N(E) / (2 pi hbar)`.
    ///
    /// The window is a function of both times, so it also ends the integral over the time of the
    /// hop, in which the function of a molecule with separate levels comes back for ever. A narrower
    /// average has a longer window, and the last widths are not in the result where they take too
    /// many times.
    pub fn log_at_energy(
        &self,
        s: f64,
        energy: f64,
        turning: Option<Turning<'_>>,
    ) -> Result<Vec<Average>, &'static str> {
        let nowhere = "their trace diverges on the way of the path";
        // Behind a singularity of the trace the integral belongs to another path.
        let elsewhere = || self.smallest_line(self.inside()?);
        let line = self.line(s).or_else(elsewhere).ok_or(nowhere)?;
        let log = self.log_start(line).ok_or(nowhere)? + self.beta * energy;
        let mut sums = Err(nowhere);
        for count in (1..=WIDTHS.len()).rev() {
            sums = self.at_energy(line, energy, turning, &windows(count));
            if sums.is_ok() {
                break;
            }
        }
        let logs = |sum: &Sum| sum.visible().map(|sum| log + ln_certified(sum));
        let averages = sums?;
        let averages = averages.chunks_exact(WINDOWS.len());
        Ok(averages
            .map(|sums| Average(std::array::from_fn(|k| logs(&sums[k]))))
            .collect())
    }

    /// The integrals of [`Self::log_at_energy`] over the exponential of the value at the start.
    fn at_energy(
        &self,
        line: f64,
        energy: f64,
        turning: Option<Turning<'_>>,
        widths: &[f64],
    ) -> Result<Vec<Sum>, &'static str> {
        let nowhere = "their trace diverges on the way of the path";
        let modes = self.states[0].slopes.len() as f64;
        for growth in GROWTHS {
            let times = self.times(line, growth, widths).ok_or(nowhere)?;
            let pairs = 2.0 * times[0].places.len() as f64 * times[1].places.len() as f64;
            if pairs * (modes + 4.0).powi(3) > MOST_WORK {
                return Err("it takes too many times");
            }
            let sums = self
                .over_times(line, energy, turning, (&times, widths))
                .ok_or(nowhere)?;
            if sums.iter().all(Sum::settled) {
                return Ok(sums);
            }
        }
        Err("it does not settle with more times")
    }

    /// `widths` are those of the averages, and the last one is the narrowest.
    fn times(&self, line: f64, growth: f64, widths: &[f64]) -> Option<[Times; 2]> {
        let end = LONGEST * self.beta / widths.last()?;
        let own = |state: usize| {
            let rate = self.rate_of_decay(line, state)?;
            let frequencies = self.states[state].frequencies.iter();
            let fastest = frequencies.map(|w| w.re).fold(0.0, f64::max);
            Some(Times::new([rate, growth, fastest], end))
        };
        Some([own(0)?, own(1)?])
    }

    fn over_times(
        &self,
        line: f64,
        energy: f64,
        turning: Option<Turning<'_>>,
        (times, widths): (&[Times; 2], &[f64]),
    ) -> Option<Vec<Sum>> {
        let longest = LONGEST / widths.last()?;
        let start = self.log_start(line)?;
        let own = |state: usize, time: f64| {
            let real = [self.beta - line, line][state];
            self.evolution(state, c64::new(real, time))
        };
        // The function at times with the opposite signs is the conjugate one, so half of the
        // plane has the integral.
        let up: Vec<Evolution> = times[0].places.iter().map(|a| own(0, *a)).collect();
        let down: Vec<Evolution> = times[0].places.iter().map(|a| own(0, -a)).collect();
        let products: Vec<Evolution> = times[1].places.par_iter().map(|b| own(1, *b)).collect();
        let first = self.joined(&up[0], &products[0]).log_determinant.im;
        let mut phase = Phase(first);
        let phases: Vec<Phase> = (products.iter())
            .map(|product| {
                phase.follow(self.joined(&up[0], product).log_determinant.im);
                phase
            })
            .collect();
        let rows = products.par_iter().zip(&phases).enumerate();
        let sums = rows.map(|(row, (product, phase))| {
            let b = times[1].places[row];
            let share = if row == 0 { 0.5 } else { 1.0 };
            let mut sums = vec![Sum::default(); widths.len()];
            for (sign, reactants) in [(1.0, &up), (-1.0, &down)] {
                let mut phase = *phase;
                for (column, reactant) in reactants.iter().enumerate() {
                    let a = sign * times[0].places[column];
                    let square = (a * a + b * b) / (self.beta * self.beta);
                    if square.sqrt() > longest {
                        break;
                    }
                    let log = self.joined(reactant, product);
                    let turned = phase.follow(log.log_determinant.im);
                    let (mut size, mut angle) = (log.log_modulus() - start, 0.0);
                    if size < NOTHING || (column == 0 && sign < 0.0) {
                        continue;
                    }
                    if let Some(turning) = turning {
                        let (modulus, turn) = turning(a + b);
                        size += modulus;
                        angle = turn;
                    }
                    angle += log.analytic.im - 0.5 * (turned - first) + (a + b) * energy;
                    let weight = share * times[0].weights[column] * times[1].weights[row];
                    let value =
                        weight * exp_certified(size) * rgsafemath_core::cos_certified(angle);
                    for (sum, width) in sums.iter_mut().zip(widths) {
                        let value = value * window(square * width * width);
                        sum.add(value, (row + column) % 2 == 0);
                    }
                }
            }
            sums
        });
        // The order of the additions is the same for every number of threads.
        let rows: Vec<Vec<Sum>> = sums.collect();
        let whole = |k: usize| {
            let sum =
                |part: fn(&Sum) -> f64| 2.0 * rows.iter().map(|row| part(&row[k])).sum::<f64>();
            Sum {
                all: sum(|sum| sum.all),
                half: sum(|sum| sum.half),
                size: sum(|sum| sum.size),
            }
        };
        Some((0..widths.len()).map(whole).collect())
    }

    /// Root of the curvature of `ln C` in the time on one state alone.
    fn rate_of_decay(&self, s: f64, state: usize) -> Option<f64> {
        let at = |more: f64| {
            let mut times = [self.beta - s, s];
            times[state] += more;
            let [reactant, product] =
                [0, 1].map(|state| self.evolution(state, c64::new(times[state], 0.0)));
            let log = self.joined(&reactant, &product);
            let modulus = log.log_modulus();
            (log.converges && modulus.is_finite()).then_some(modulus)
        };
        let here = at(0.0)?;
        // A singularity can be closer to the line than a fixed step.
        let mut steps = (0..HALVINGS).map(|k| 1e-3 * self.beta * 0.5_f64.powi(k));
        let curvature = steps.find_map(|h| Some((at(h)? + at(-h)? - 2.0 * here) / (h * h)))?;
        (curvature.is_finite() && curvature > 0.0).then(|| curvature.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crossed_lines::airy;

    /// The window as a weight of the energies of both states, `x` and `y` in units of the width
    /// from the energy of the row.
    fn weight(x: f64, y: f64) -> f64 {
        let square = x * x + y * y;
        (2.0 - 0.5 * square) * (-0.5 * square).exp()
    }

    /// Two equal vibrations that are displaced. The overlaps of their levels are known, so the
    /// average is a sum over the pairs of levels.
    #[test]
    fn the_integral_over_both_times_is_the_sum_over_the_levels() {
        let (omega, beta): (f64, f64) = (1.0, 2.5);
        let shift: f64 = 2.2;
        let drop = 1.3;
        let place: f64 = 0.4;
        // The minima are at `-place` and `shift - place`, and the product is lower by `drop`.
        let slopes = [omega * omega * place, omega * omega * (place - shift)];
        let energies = [
            0.5 * (omega * place).powi(2),
            0.5 * (omega * (place - shift)).powi(2) - drop,
        ];
        let hessian = [omega * omega];
        let surfaces = [0, 1].map(|k| (energies[k], &slopes[k..=k], &hessian[..]));
        let correlation = Correlation::new(surfaces, beta).unwrap();

        const LEVELS: usize = 60;
        let half = shift * (omega / 2.0).sqrt();
        // <n|m> of a displaced vibration, by the recurrence of the raising operators.
        let mut overlap = vec![vec![0.0; LEVELS]; LEVELS];
        overlap[0][0] = (-0.5 * half * half).exp();
        for m in 1..LEVELS {
            overlap[0][m] = -half * overlap[0][m - 1] / (m as f64).sqrt();
        }
        for n in 1..LEVELS {
            for m in 0..LEVELS {
                let below = if m == 0 {
                    0.0
                } else {
                    (m as f64).sqrt() * overlap[n - 1][m - 1]
                };
                overlap[n][m] = (below + half * overlap[n - 1][m]) / (n as f64).sqrt();
            }
        }
        for energy in [1.6, 2.2, 3.1] {
            let time = correlation.smallest_line(0.5 * beta).unwrap();
            let line = correlation.line(time).unwrap();
            let found = correlation.log_at_energy(time, energy, None).unwrap();
            assert_eq!(found.len(), WIDTHS.len());
            let found = found.into_iter().flat_map(|average| average.0);
            for (found, width) in found.zip(windows(WIDTHS.len())) {
                let mut sum = 0.0;
                for (n, row) in overlap.iter().enumerate() {
                    for (m, overlap) in row.iter().enumerate() {
                        let own = (n as f64 + 0.5) * omega - energy;
                        let other = (m as f64 + 0.5) * omega - drop - energy;
                        let factor = (-(beta - line) * own - line * other).exp();
                        let longest = beta / width;
                        sum += overlap
                            * overlap
                            * factor
                            * weight(own * longest, other * longest)
                            * 2.0
                            * PI
                            * longest
                            * longest;
                    }
                }
                let distance = found.map(|log| log - sum.ln());
                // Close to one of its zeros a positive average can be lost in the rounding.
                let lost = sum < if found.is_none() { 0.1 } else { 1e-6 };
                assert!(
                    distance.is_some_and(|distance| distance.abs() < 2e-3) || lost,
                    "{energy} {width}: {found:?} and {sum}"
                );
            }
        }
    }

    /// The average over the energy with `exp(-beta E)` is the integral over the time of the hop, in
    /// which both times have opposite signs.
    #[test]
    fn the_thermal_average_is_the_integral_over_the_time() {
        let one = [1.0, 0.2, 0.2, 0.5];
        let pairs: [(&[f64], &[f64], &[f64], &[f64]); 3] = [
            (&[1.6, 0.6], &[-2.4, 0.6], &one, &[1.3, -0.1, -0.1, 0.8]),
            (&[2.0, 0.8], &[-2.4, 0.6], &one, &[-0.3, 0.1, 0.1, 0.7]),
            (
                &[1.4, 0.5, 0.3],
                &[-1.5, 0.4, 0.2],
                &[1.0, 0.1, 0.0, 0.1, 0.5, 0.1, 0.0, 0.1, 2.0],
                &[1.2, 0.0, 0.1, 0.0, 0.6, 0.0, 0.1, 0.0, 1.8],
            ),
        ];
        for (first, second, own, other) in pairs {
            for beta in [1.5, 3.0] {
                let surfaces = [(3.0, first, own), (3.0, second, other)];
                let correlation = Correlation::new(surfaces, beta).unwrap();
                let line = correlation
                    .smallest_line(correlation.inside().unwrap())
                    .unwrap();
                let line = correlation.line(line).unwrap();
                let start = correlation.log_start(line).unwrap();
                let times = correlation.times(line, GROWTHS[0], &WIDTHS).unwrap();
                let mut averages = [0.0; 2];
                // Fine enough for the longest sum of both times in the narrower window.
                let spacing = 0.25 / beta;
                // The average reaches a few widths below the lowest level.
                let mut energy = -14.0 / beta - 1.0;
                while energy < 14.0 / beta + 16.0 {
                    let sums = correlation
                        .over_times(line, energy, None, (&times, &WIDTHS))
                        .unwrap();
                    for (average, sum) in averages.iter_mut().zip(sums) {
                        *average += sum.all * spacing;
                    }
                    energy += spacing;
                }
                for (average, width) in averages.into_iter().zip(WIDTHS) {
                    let step = 0.01;
                    let first = correlation.log(line, 0.0).log_determinant.im;
                    let mut phase = Phase(first);
                    let mut integral = 0.0;
                    for j in 0..(7.0 * beta / width / step) as usize {
                        let time = j as f64 * step;
                        let log = correlation.log(line, time);
                        let angle =
                            log.analytic.im - 0.5 * (phase.follow(log.log_determinant.im) - first);
                        let share = if j == 0 { 1.0 } else { 2.0 };
                        let both = 2.0 * (time * width / beta).powi(2);
                        let size = (log.log_modulus() - start).exp() * window(both);
                        integral += share * step * size * angle.cos();
                    }
                    let distance = (average / (2.0 * PI * integral)).ln();
                    assert!(distance.abs() < 1e-3, "{beta} {width}: {distance:e}");
                }
            }
        }
    }

    /// Two lines have an `N(E)` with an Airy function. A pair of an energy on each line crosses
    /// like one energy between them. The trace needs a bound surface, so both have a vibration that
    /// is far slower than the hop. The function is then narrow where the pulls of both times do not
    /// cancel, at long times too, and the test takes equal steps in that width.
    #[test]
    fn two_lines_have_the_average_of_the_airy_function() {
        let slopes: [f64; 2] = [1.0, -1.4];
        let [first, second] = slopes;
        let beta = 2.0;
        let softness: f64 = 0.03 / beta;
        let hessian = [softness * softness];
        let surfaces = [0, 1].map(|k| (0.0, &slopes[k..=k], &hessian[..]));
        let correlation = Correlation::new(surfaces, beta).unwrap();
        let line = beta * first / (first - second);
        let start = correlation.log_start(line).unwrap();
        // `mu(E_0, E_1)` for the mass 1, with `E` the energy at which both lines cross.
        let gap = first - second;
        let product = (first * second).abs();
        let unit = (product * product / (2.0 * gap * gap)).cbrt();
        let density = |energy: f64| {
            let airy = airy(-energy / unit).unwrap();
            (2.0 / (product.sqrt() * gap)).powf(2.0 / 3.0)
                * (airy.value * airy.log_scale.exp()).powi(2)
        };
        let times = [0, 1].map(|state| {
            let rate = correlation.rate_of_decay(line, state).unwrap();
            Times::new([rate, 0.0, rate], LONGEST * beta)
        });
        // The exponent of the integral over the time is stationary at the first energy.
        let stationary = -(product * beta / gap).powi(2) / 8.0;
        for energy in [stationary, stationary - 1.0, stationary + 1.0] {
            let found = correlation
                .over_times(line, energy, None, (&times, &WIDTHS))
                .unwrap()[0]
                .all;
            let step = 0.1;
            let mut sum = 0.0;
            for j in -90..=90 {
                for k in -90..=90 {
                    let (x, y) = (f64::from(j) * step, f64::from(k) * step);
                    let (own, other) = (x / beta, y / beta);
                    let crossing = energy + (first * other - second * own) / gap;
                    let factor = (-(beta - line) * own - line * other).exp();
                    sum += density(crossing) * factor * weight(x, y) * 2.0 * PI * step * step;
                }
            }
            let distance = start + beta * energy + found.ln() - sum.ln();
            assert!(distance.abs() < 1e-3, "{energy}: {distance:e}");
        }
    }
}
