//! Inverse Laplace transform of a thermal quantity at one energy.
//!
//! A thermal quantity is the Laplace transform of one at a fixed energy: the partition
//! function `Z(beta)` of the density of states, and `k(beta) Z(beta)` of `N(E) / (2 pi hbar)`
//! with the cumulative reaction probability `N(E)`. With `F` for the first,
//! ```text
//! f(E) = exp(W + c) / sqrt(2 pi W''),    W(beta) = ln F(beta) + beta E,
//! c = W'''' / (8 W''^2) - 5 W'''^2 / (24 W''^3),
//! ```
//! at the `beta` where `W` has its minimum. This is steepest descent to its next order `c`,
//! with all of `F` in the exponent, its prefactor too. For a thermal instanton the energy
//! then decides the last of its times, and `f` is the instanton at that energy.
//!
//! `c` is negative for a density of states and for `N(E)` well below a barrier. A positive
//! `c` is left out: the orders after it are then as large and of the opposite sign, as for
//! two lines near their crossing.
//!
//! What is left after `c` is estimated from `c` itself: a positive one, its square, and its
//! change over the width of the energy in `F`. The last one is what is left where `c` changes
//! its sign.
//!
//! `ln F` is sampled at a few temperatures and interpolated as a polynomial in `ln beta`.
//!
//! `c` has a fourth derivative, so noise of the samples grows in it with the fourth power of the
//! inverse interval, and in its slope with the fifth. An interval of twice the width leaves a
//! sixteenth of the noise, but its polynomial follows `ln F` less closely. Samples with noise
//! get the wide interval where the noise in the narrow one is the larger of the two.

use std::f64::consts::PI;

use rgsafemath_core::{blue_norm2, comp_clenshaw, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::units::KB_HARTREE;

/// Half of the interval in `ln beta` that the samples cover.
const HALF_WIDTH: f64 = 0.15;
/// The same for samples with so much noise that the narrow interval loses more by it.
const WIDE_HALF_WIDTH: f64 = 0.3;
/// Error that the wide interval may add to a result without noise. It adds less than 0.1 to those
/// of 150 small molecules, and less than 0.01 to half of them.
const COST_OF_WIDTH: f64 = 0.05;
/// Error of a result over its standard error from the noise.
const NOISE_FACTOR: f64 = 3.0;
/// Intervals of the finest interpolation. The coarser ones use every second and every
/// fourth sample.
pub const INTERVALS: usize = 8;
/// Degree of the polynomial that gives the third and the fourth derivative. A higher one
/// would mostly add the errors of the samples: the last Chebyshev polynomial of the finest
/// interpolation has a fourth derivative 20 times that of the one of degree four.
const SMOOTH_DEGREE: usize = 5;
/// Half of the distance between the two next orders that give its slope, as a part of
/// that of the interval.
const SLOPE_STEP: f64 = 0.4;
/// Part of the interval in which the minimum has to be.
const CENTRE: f64 = 0.6;
/// Largest change of `ln beta` from one interval to the next.
const LARGEST_MOVE: f64 = 0.5;
const MAX_MOVES: usize = 10;
/// Change of a sample for the derivative of the result by it.
const SAMPLE_STEP: f64 = 1e-5;
const BISECTIONS: usize = 60;
/// Standard errors above which a value is not one of the errors of the samples.
const CERTAIN: f64 = 3.0;
/// Standard errors that are added to what steepest descent leaves.
const ADDED: f64 = 2.0;
/// Lowest degree of the polynomial through the distance to a similar `ln F`.
const DISTANCE_DEGREE: usize = 3;
/// Highest degree that the next order and its change take.
const HIGHEST_DEGREE: usize = SMOOTH_DEGREE + 1;
/// Distance in `ln beta` within which this distance is taken to be a smooth function.
const SMOOTH_WIDTH: f64 = 0.5;

/// `ln F` at one temperature.
#[derive(Clone, Copy, Debug)]
pub struct ThermalLog {
    pub log: f64,
    /// Estimated error of `log`.
    pub error: f64,
}

/// The inverse transform at one energy.
#[derive(Clone, Copy, Debug)]
pub struct AtEnergy {
    /// `ln f(E)`.
    pub log: f64,
    /// Estimated error of `log` without that of the next order: the largest error of a
    /// sample, and the change of the result with twice as many samples. The errors of the
    /// samples are taken to change slowly with the temperature. Those that do not are a part
    /// of the change.
    pub error: f64,
    /// The part of `error` from the samples.
    samples_error: f64,
    /// Where `W` has its minimum.
    pub beta: f64,
    /// Width of `F(E) exp(-beta E)` around the energy, the root of `W''`.
    pub spread: f64,
    /// The next order `c` of steepest descent. `log` contains a negative one.
    pub next_order: f64,
    /// Estimated error of `next_order`: its change with a polynomial of one degree more, and
    /// two standard errors from the errors of the samples that jump from one temperature to
    /// the next. More accurate samples make it smaller only where their errors jump.
    pub next_order_error: f64,
    /// Estimated size of what steepest descent leaves out of `log` after its next order.
    pub remainder: f64,
    /// Standard errors of `log` without and with the next order, when each sample has an
    /// independent error with the standard deviation one. See [`Self::noise`].
    by_sample_noise: [f64; 2],
    /// Number of temperatures at which `F` was evaluated.
    pub samples: usize,
    energy: f64,
    interval: Interval,
    /// The samples of `ln F` at the points of [`Interval::place`].
    values: [f64; INTERVALS + 1],
}

/// An interval in `ln beta`.
#[derive(Clone, Copy, Debug)]
struct Interval {
    centre: f64,
    half_width: f64,
}

impl Interval {
    /// `beta` at the part `t` of the way from the centre to an end.
    fn beta(&self, t: f64) -> f64 {
        exp_certified(self.centre + self.half_width * t)
    }

    /// `beta` of the sample `j`.
    fn place(&self, j: usize) -> f64 {
        self.beta(node(j))
    }
}

/// What the errors of the samples leave of the orders after the leading one, see
/// [`AtEnergy::without_noise`].
#[derive(Clone, Copy, Debug)]
pub struct WithoutNoise {
    pub remainder: f64,
    /// The parts of the next order and of [`AtEnergy::remainder`] that the errors cannot have
    /// made.
    pub certain_next_order: f64,
    pub certain_remainder: f64,
}

/// The sample `j` as a part of the interval.
fn node(j: usize) -> f64 {
    rgsafemath_core::cos_certified(j as f64 * PI / INTERVALS as f64)
}

/// [`AtEnergy::remainder`] from the next order and its change over the width of the energy.
fn remainder([next_order, change]: [f64; 2]) -> f64 {
    let change = change.abs();
    next_order.max(0.0) + next_order * next_order + 0.5 * change * (1.0 + change)
}

impl AtEnergy {
    /// Estimated numerical error of `log`. What steepest descent leaves after its next order is
    /// not in it, see [`Self::remainder`].
    pub fn total_error(&self) -> f64 {
        if self.next_order < 0.0 {
            self.error + self.next_order_error
        } else {
            self.error + self.error_by_width()
        }
    }

    /// The part of [`Self::total_error`] from the wide interval: its polynomial leaves more out of
    /// the next order than that of the narrow one. Only noise of the samples selects this
    /// interval, so this part comes from the noise too, but [`Self::noise`] does not have it: it
    /// moves the results of all samples with this noise to the same side. `log` leaves a positive
    /// next order out, and then only what is left of the error below zero counts.
    pub fn error_by_width(&self) -> f64 {
        if self.interval.half_width > HALF_WIDTH {
            (self.next_order_error - self.next_order.max(0.0)).max(0.0)
        } else {
            0.0
        }
    }

    /// The error that better samples can make smaller. The wide interval changes its result with
    /// twice as many samples also when they are exact.
    pub fn error_by_samples(&self) -> f64 {
        if self.interval.half_width > HALF_WIDTH {
            self.samples_error
        } else {
            self.error
        }
    }

    /// Where `F` was sampled in the last interval.
    pub fn betas(&self) -> [f64; INTERVALS + 1] {
        std::array::from_fn(|j| self.interval.place(j))
    }

    /// The transform of `F` multiplied by a factor that changes little over the interval.
    /// `log_factors` are its logarithms at [`Self::betas`], without an error.
    pub fn with(&self, log_factors: [f64; INTERVALS + 1]) -> Option<Self> {
        self.of(std::array::from_fn(|j| self.values[j] + log_factors[j]))
    }

    /// The transform of a function close to `F`, from its logarithms at [`Self::betas`].
    pub fn of(&self, logs: [f64; INTERVALS + 1]) -> Option<Self> {
        let samples = logs.map(|log| ThermalLog { log, error: 0.0 });
        let found = descend(self.interval, self.energy, &samples).ok()?;
        found.log.is_finite().then_some(found)
    }

    /// Standard error of `log` when each sample has an independent error with the standard
    /// deviation `sample`. It is not a part of [`Self::total_error`], and the choice of the
    /// interval by the noise is not in it, see [`Self::error_by_width`]. The next order has the
    /// most of it, and counts here where the noise decides whether `log` contains it.
    pub fn noise(&self, sample: f64) -> f64 {
        let [leading, whole] = self.by_sample_noise.map(|noise| noise * sample);
        if self.next_order < 2.0 * whole {
            leading.max(whole)
        } else {
            leading
        }
    }

    /// The remainder when each sample has an independent error with the standard deviation
    /// `sample`. It takes a fifth derivative, which enlarges these errors more than anything else
    /// here, and [`Self::noise`] has them already.
    ///
    /// `similar` is the logarithm of a function like `F` without errors, at [`Self::betas`]. A
    /// polynomial through the distance to it needs a lower degree than one through `ln F`, and
    /// a low degree has little of the errors but leaves a part of the distance out. The remainder
    /// is the smallest over the degrees with both added, and not below what the errors cannot
    /// have made. Samples without errors have [`Self::remainder`].
    ///
    /// Each coefficient that a degree leaves out has the size that the smooth distance expects
    /// from the last two that it keeps, as one of them can be zero by symmetry. Where the samples
    /// show another size with certainty, it is the nearest one that they allow. So errors in the
    /// samples seldom make the remainder smaller than it is without them. Without a finite
    /// `similar` the errors stay as large as they are in the remainder of the samples.
    pub fn without_noise(
        &self,
        sample: f64,
        similar: [f64; INTERVALS + 1],
    ) -> Option<WithoutNoise> {
        let minimum = self.interpolant(&self.values, INTERVALS).minimum(1.0)?;
        let orders = |values: &[f64]| {
            [
                self.interpolant(values, SMOOTH_DEGREE).next_order(minimum),
                (self.interpolant(values, SMOOTH_DEGREE + 1)).next_order_change(minimum),
            ]
        };
        let noise = |orders: &dyn Fn(&[f64]) -> [f64; 2]| -> Option<[f64; 2]> {
            let slopes = by_samples(&self.values, &|values| Ok(orders(values))).ok()?;
            let made = slopes.map(|slope| slope * sample);
            made.iter().all(|made| made.is_finite()).then_some(made)
        };
        let largest = |[next_order, change]: [f64; 2], error: [f64; 2]| {
            let ends = [-error[0], error[0]]
                .map(|by| remainder([next_order + by, change.abs() + error[1]]));
            ends[0].max(ends[1])
        };
        let own = orders(&self.values);
        let made = noise(&orders)?;
        let certain = [0, 1].map(|k| {
            let by_errors = CERTAIN * made[k];
            own[k] - own[k].clamp(-by_errors, by_errors)
        });
        let rebuilt = |series: &[f64]| -> Vec<f64> {
            (0..=INTERVALS)
                .map(|j| similar[j] + comp_clenshaw(series, node(j)).0)
                .collect()
        };
        let series = |values: &[f64], degree: usize| {
            let distance: Vec<f64> = values.iter().zip(similar).map(|(a, b)| a - b).collect();
            chebyshev(&distance, degree)
        };
        let whole = series(&self.values, HIGHEST_DEGREE);
        // Size of a coefficient of a smooth function as a part of the one before it.
        let decay = self.interval.half_width / (2.0 * SMOOTH_WIDTH);
        let mut smallest = largest(own, made.map(|made| ADDED * made));
        let known = whole.iter().all(|coefficient| coefficient.is_finite());
        for degree in (DISTANCE_DEGREE..=HIGHEST_DEGREE).filter(|_| known) {
            let near = |values: &[f64]| orders(&rebuilt(&series(values, degree)));
            let found = near(&self.values);
            let mut error = noise(&near)?.map(|made| ADDED * made);
            let mut expected = whole[degree].abs().max(decay * whole[degree - 1].abs());
            for left in degree + 1..=HIGHEST_DEGREE {
                expected *= decay;
                let made = CERTAIN * sample * coefficient_noise(left);
                let seen = whole[left].abs();
                let size = expected.clamp((seen - made).max(0.0), seen + made);
                let mut with = whole[..=degree].to_vec();
                with.resize(left + 1, 0.0);
                let ends = [-size, size].map(|end| {
                    with[left] = end;
                    orders(&rebuilt(&with))
                });
                for k in [0, 1] {
                    let ends = ends.map(|orders| (orders[k] - found[k]).abs());
                    error[k] += ends[0].max(ends[1]);
                }
            }
            smallest = smallest.min(largest(found, error));
        }
        let certain_remainder = remainder(certain);
        smallest.is_finite().then_some(WithoutNoise {
            remainder: smallest.max(certain_remainder),
            certain_next_order: certain[0],
            certain_remainder,
        })
    }

    fn interpolant(&self, values: &[f64], degree: usize) -> Interpolant {
        Interpolant::new(self.interval, self.energy, values, degree)
    }
}

/// `W` over an interval in `u = ln beta`, with the Chebyshev series of `ln F + beta E_0` and of its
/// first four derivatives by `u`.
///
/// In the cold `ln F` is almost `-beta E_0` with the lowest energy `E_0`, which is large on the scale
/// of the surfaces and no polynomial in `u`. The bend of the samples gives `E_0`: the rest of `ln F`
/// is close to a power of `beta`.
struct Interpolant {
    interval: Interval,
    /// `E - E_0`.
    above: f64,
    series: [Vec<f64>; 5],
}

impl Interpolant {
    /// From the values of `ln F` at the points `cos(j pi / n)` of the interval. A `degree` below
    /// `n` gives the polynomial of this degree that is nearest to them.
    fn new(interval: Interval, energy: f64, values: &[f64], degree: usize) -> Self {
        let n = values.len() - 1;
        // The second difference of `beta` itself, so a shift of the energies is only a shift.
        let bend = 4.0
            * rgsafemath_core::sinh_certified(0.5 * interval.half_width).powi(2)
            * interval.beta(0.0);
        let lowest = (2.0 * values[n / 2] - values[0] - values[n]) / bend;
        let values: Vec<f64> = (values.iter().enumerate())
            .map(|(j, value)| value + lowest * interval.place(j * (INTERVALS / n)))
            .collect();
        let derivative = |series: &[f64]| {
            let mut slope = vec![0.0; series.len() + 1];
            for k in (1..series.len()).rev() {
                slope[k - 1] = slope[k + 1] + 2.0 * k as f64 * series[k] / interval.half_width;
            }
            slope[0] *= 0.5;
            slope.truncate(series.len());
            slope
        };
        let value = chebyshev(&values, degree);
        let first = derivative(&value);
        let second = derivative(&first);
        let third = derivative(&second);
        let fourth = derivative(&third);
        Self {
            interval,
            above: energy - lowest,
            series: [value, first, second, third, fourth],
        }
    }

    /// `ln F + beta E_0` and its derivatives by `u` at the part `t` of the interval.
    fn at(&self, t: f64) -> [f64; 5] {
        [0, 1, 2, 3, 4].map(|order| comp_clenshaw(&self.series[order], t).0)
    }

    /// `dW / du` and `d^2 W / du^2`.
    fn slopes(&self, t: f64) -> [f64; 2] {
        let ([_, first, second, ..], linear) = (self.at(t), self.interval.beta(t) * self.above);
        [first + linear, second + linear]
    }

    /// The minimum of `W` between `-end` and `end`.
    fn minimum(&self, end: f64) -> Option<f64> {
        let (mut low, mut high) = (-end, end);
        if !(self.slopes(low)[0] < 0.0 && self.slopes(high)[0] > 0.0) {
            return None;
        }
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (low + high);
            if self.slopes(middle)[0] < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        Some(0.5 * (low + high))
    }

    /// Newton step in `u` from the end of [`CENTRE`] on the side of the minimum.
    fn next_centre(&self) -> f64 {
        let side = if self.slopes(CENTRE)[0] <= 0.0 {
            1.0
        } else {
            -1.0
        };
        let [slope, curvature] = self.slopes(side * CENTRE);
        let step = if curvature > 0.0 {
            (slope / curvature).abs().min(LARGEST_MOVE)
        } else {
            LARGEST_MOVE
        };
        self.interval.centre + side * (CENTRE * self.interval.half_width + step)
    }

    /// `ln f` without the next order, at the minimum `t`.
    fn leading(&self, t: f64) -> Result<f64, SiError> {
        let [value, d1, d2, ..] = self.at(t);
        let beta = self.interval.beta(t);
        // Of W by ln beta. By beta it is this over the square of beta.
        let second = d2 - d1;
        if !(second.is_finite() && second > 0.0) {
            return Err(SiError::runtime(format!(
                "ln(k Z) + beta E has no minimum near beta = {beta:.6e}, so no temperature belongs to this energy"
            )));
        }
        Ok(value + beta * self.above + ln_certified(beta) - 0.5 * ln_certified(2.0 * PI * second))
    }

    /// Root of the second derivative of `W` by `beta` at the minimum `t`.
    fn spread(&self, t: f64) -> f64 {
        let [_, d1, d2, ..] = self.at(t);
        (d2 - d1).max(0.0).sqrt() / self.interval.beta(t)
    }

    /// Change of the next order over the width of the energy in `F`, at the minimum `t`, with
    /// its sign: the derivatives by the samples would be zero at the kink of its size.
    fn next_order_change(&self, t: f64) -> f64 {
        let [_, d1, d2, ..] = self.at(t);
        let [low, high] = [-1.0, 1.0].map(|side| self.next_order(t + side * SLOPE_STEP));
        (high - low) / (2.0 * SLOPE_STEP * self.interval.half_width * (d2 - d1).sqrt())
    }

    /// The next order at the minimum `t`.
    fn next_order(&self, t: f64) -> f64 {
        let [_, d1, d2, d3, d4] = self.at(t);
        // Powers of beta times the derivatives by beta.
        let second = d2 - d1;
        let third = d3 - 3.0 * d2 + 2.0 * d1;
        let fourth = d4 - 6.0 * d3 + 11.0 * d2 - 6.0 * d1;
        fourth / (8.0 * second * second) - 5.0 * third * third / (24.0 * second.powi(3))
    }
}

/// Coefficients of the Chebyshev polynomials up to `degree` from the values at the points
/// `cos(j pi / n)`.
fn chebyshev(values: &[f64], degree: usize) -> Vec<f64> {
    let n = values.len() - 1;
    let end = |j: usize| if j == 0 || j == n { 0.5 } else { 1.0 };
    let coefficient = |k: usize| {
        let terms: Vec<f64> = (0..=n)
            .map(|j| {
                end(j) * values[j] * rgsafemath_core::cos_certified((j * k) as f64 * PI / n as f64)
            })
            .collect();
        2.0 * end(k) / n as f64 * exact_sum_f64(&terms)
    };
    (0..=n.min(degree)).map(coefficient).collect()
}

/// Standard error of the next order at `t` from errors of the samples that jump. The
/// polynomial of degree [`SMOOTH_DEGREE`] leaves the coefficients of the higher Chebyshev
/// polynomials out. A smooth `ln F` has almost nothing there, so their size is taken as that
/// of the error in each coefficient that the polynomial keeps.
fn next_order_scatter(interval: Interval, energy: f64, values: &[f64], t: f64) -> f64 {
    let n = values.len() - 1;
    let full = Interpolant::new(interval, energy, values, n);
    let rest = &full.series[0][SMOOTH_DEGREE + 1..];
    let size = blue_norm2(rest) / (rest.len() as f64).sqrt();
    let next_order =
        |values: &[f64]| Interpolant::new(interval, energy, values, SMOOTH_DEGREE).next_order(t);
    let without = next_order(values);
    let changes: Vec<f64> = (1..=SMOOTH_DEGREE)
        .map(|k| {
            let moved: Vec<f64> = (0..=n)
                .map(|j| {
                    values[j]
                        + size * rgsafemath_core::cos_certified((j * k) as f64 * PI / n as f64)
                })
                .collect();
            next_order(&moved) - without
        })
        .collect();
    blue_norm2(&changes)
}

/// Two results of the samples of `ln F`.
type PairOf<'a> = dyn Fn(&[f64]) -> Result<[f64; 2], SiError> + 'a;

/// [`AtEnergy::by_sample_noise`].
fn by_sample_noise(interval: Interval, energy: f64, values: &[f64]) -> Result<[f64; 2], SiError> {
    by_samples(values, &|values| {
        let [fine, smooth] = [INTERVALS, SMOOTH_DEGREE]
            .map(|degree| Interpolant::new(interval, energy, values, degree));
        // Without a minimum the noise is not known.
        fine.minimum(1.0).map_or(Ok([f64::NAN; 2]), |t| {
            let leading = fine.leading(t)?;
            Ok([leading, leading + smooth.next_order(t)])
        })
    })
}

/// Standard error of the Chebyshev coefficient `k` of the finest interpolation when each sample
/// has an independent error with the standard deviation one.
fn coefficient_noise(k: usize) -> f64 {
    let terms: Vec<f64> = (0..=INTERVALS)
        .map(|j| {
            let end = if j % INTERVALS == 0 { 0.5 } else { 1.0 };
            end * rgsafemath_core::cos_certified((j * k) as f64 * PI / INTERVALS as f64)
        })
        .collect();
    2.0 / INTERVALS as f64 * blue_norm2(&terms)
}

/// Standard errors of two results when each sample has an independent error with the standard
/// deviation one: the root of the sum of the squares of the derivatives by the samples.
fn by_samples(values: &[f64], results: &PairOf<'_>) -> Result<[f64; 2], SiError> {
    let slopes = (0..values.len())
        .map(|j| {
            let moved = |by: f64| {
                let mut moved = values.to_vec();
                moved[j] += by;
                results(&moved)
            };
            let (up, down) = (moved(SAMPLE_STEP)?, moved(-SAMPLE_STEP)?);
            Ok([0, 1].map(|k| (up[k] - down[k]) / (2.0 * SAMPLE_STEP)))
        })
        .collect::<Result<Vec<_>, SiError>>()?;
    Ok([0, 1].map(|k| {
        let noise = blue_norm2(&slopes.iter().map(|slope| slope[k]).collect::<Vec<_>>());
        if noise.is_finite() {
            noise
        } else {
            f64::INFINITY
        }
    }))
}

/// Error that samples with the standard deviation `noise` would give a result in `interval`.
/// `rough` is a first form of `W`.
fn predicted_noise(rough: &Interpolant, interval: Interval, noise: f64) -> f64 {
    let values: Vec<f64> = (0..=INTERVALS)
        .map(|j| {
            let u = ln_certified(interval.place(j));
            rough.at((u - rough.interval.centre) / rough.interval.half_width)[0]
        })
        .collect();
    let by_noise = by_samples(&values, &|values| {
        let form = |degree| Interpolant::new(interval, rough.above, values, degree);
        form(INTERVALS).minimum(1.0).map_or(Ok([f64::NAN; 2]), |t| {
            let log = form(INTERVALS).leading(t)? + form(SMOOTH_DEGREE).next_order(t);
            Ok([log, form(SMOOTH_DEGREE + 1).next_order_change(t)])
        })
    });
    let Ok([log, slope]) = by_noise else {
        return f64::INFINITY;
    };
    // The parts of the noise itself, of the scatter of the samples and of the remainder.
    noise * (NOISE_FACTOR * log + 2.0 * log + 0.5 * slope)
}

/// `ln F` at the samples of an interval, with those that are known already.
fn fill(
    interval: Interval,
    known: &[Option<ThermalLog>; INTERVALS + 1],
    sample: &mut dyn FnMut(f64) -> Result<ThermalLog, SiError>,
) -> Result<[ThermalLog; INTERVALS + 1], SiError> {
    let mut found = [ThermalLog {
        log: 0.0,
        error: 0.0,
    }; INTERVALS + 1];
    for (j, (found, known)) in found.iter_mut().zip(known).enumerate() {
        *found = match *known {
            Some(one) => one,
            None => sample(interval.place(j))?,
        };
    }
    Ok(found)
}

/// The result from the samples of an interval around the minimum.
fn descend(
    interval: Interval,
    energy: f64,
    found: &[ThermalLog; INTERVALS + 1],
) -> Result<AtEnergy, SiError> {
    let [coarse, fine] = [2, 1].map(|every| {
        let values: Vec<f64> = found.iter().step_by(every).map(|one| one.log).collect();
        Interpolant::new(interval, energy, &values, INTERVALS)
    });
    let (Some(coarse_minimum), Some(minimum)) = (coarse.minimum(1.0), fine.minimum(1.0)) else {
        return Err(SiError::coarse(
            "ln(k Z) is not smooth enough in beta for a stationary temperature",
        ));
    };
    let leading = fine.leading(minimum)?;
    let refined = (coarse.leading(coarse_minimum)? - leading).abs();
    let values = found.map(|one| one.log);
    let [smooth, higher] = [SMOOTH_DEGREE, SMOOTH_DEGREE + 1]
        .map(|degree| Interpolant::new(interval, energy, &values, degree));
    // The slope of the next order needs one degree more than its value.
    let change = higher.next_order_change(minimum);
    let [next_order, higher] = [&smooth, &higher].map(|fit| fit.next_order(minimum));
    let scatter = 2.0 * next_order_scatter(interval, energy, &values, minimum);
    let samples_error = found.iter().map(|one| one.error).fold(0.0, f64::max);
    Ok(AtEnergy {
        log: leading + next_order.min(0.0),
        error: refined + samples_error,
        samples_error,
        beta: fine.interval.beta(minimum),
        spread: fine.spread(minimum),
        next_order,
        next_order_error: (higher - next_order).abs() + scatter,
        remainder: remainder([next_order, change]),
        by_sample_noise: by_sample_noise(interval, energy, &values)?,
        samples: 0,
        energy,
        interval,
        values,
    })
}

/// The inverse Laplace transform of `F` at `energy`, from `ln F` at a few temperatures near
/// the one of steepest descent. The search for it starts at `start`, a value of `beta`.
///
/// The energy has to be above the lowest one that `F` contains. Otherwise the minimum moves
/// to zero temperature, and the search is refused.
pub fn inverse_laplace_at(
    energy: f64,
    start: f64,
    thermal: &mut dyn FnMut(f64) -> Result<ThermalLog, SiError>,
) -> Result<AtEnergy, SiError> {
    inverse_laplace_with_noise(energy, start, thermal, &|_| None)
}

/// [`inverse_laplace_at`] for samples with noise. `noise` gives the standard deviation of the
/// last sample at a `beta`, and `None` without noise or where it is not known.
pub fn inverse_laplace_with_noise(
    energy: f64,
    start: f64,
    thermal: &mut dyn FnMut(f64) -> Result<ThermalLog, SiError>,
    noise: &dyn Fn(f64) -> Option<f64>,
) -> Result<AtEnergy, SiError> {
    if !(energy.is_finite() && start.is_finite() && start > 0.0) {
        return Err(SiError::value(
            "the energy has to be finite and beta positive",
        ));
    }
    let mut samples = 0;
    let mut sample = |beta: f64| -> Result<ThermalLog, SiError> {
        samples += 1;
        let found = thermal(beta)?;
        if found.log.is_finite() {
            Ok(found)
        } else {
            Err(SiError::runtime("the thermal quantity is not finite"))
        }
    };
    const MIDDLE: usize = INTERVALS / 2;
    let mut centre = ln_certified(start);
    let mut last: Option<f64> = None;
    for _ in 0..MAX_MOVES {
        let [narrow, wide] =
            [HALF_WIDTH, WIDE_HALF_WIDTH].map(|half_width| Interval { centre, half_width });
        let mut found = [None; INTERVALS + 1];
        let ends = [0, MIDDLE, INTERVALS]
            .into_iter()
            .try_for_each(|j| sample(narrow.place(j)).map(|one| found[j] = Some(one)));
        match (ends, last) {
            (Ok(()), _) => {}
            // `F` need not have a value everywhere, and the step may have been too long.
            (Err(_), Some(last)) if (centre - last).abs() > HALF_WIDTH => {
                centre = 0.5 * (last + centre);
                continue;
            }
            (Err(error), _) => return Err(error),
        }
        let three: Vec<f64> = found.iter().flatten().map(|one| one.log).collect();
        let first = Interpolant::new(narrow, energy, &three, INTERVALS);
        if first.minimum(CENTRE).is_none() {
            last = Some(centre);
            centre = first.next_centre();
            continue;
        }
        let widens = noise(narrow.place(MIDDLE)).is_some_and(|noise| {
            let [narrow, wide] = [narrow, wide].map(|own| predicted_noise(&first, own, noise));
            narrow > wide + COST_OF_WIDTH
        });
        // `F` need not have a value everywhere in the wide interval.
        let in_wide = || {
            let mut known = [None; INTERVALS + 1];
            known[MIDDLE] = found[MIDDLE];
            descend(wide, energy, &fill(wide, &known, &mut sample)?)
        };
        let in_wide = widens.then(in_wide).and_then(Result::ok);
        let result = match in_wide {
            Some(result) => result,
            None => descend(narrow, energy, &fill(narrow, &found, &mut sample)?)?,
        };
        return Ok(AtEnergy { samples, ..result });
    }
    let kelvin = 1.0 / (KB_HARTREE * exp_certified(centre));
    let (low, still) = if centre > ln_certified(start) {
        ("low", "colder")
    } else {
        ("high", "hotter")
    };
    Err(SiError::runtime(format!(
        "the energy is too {low} for a path: after {MAX_MOVES} steps its temperature is still {still} than {kelvin:.0} K"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crossed_lines::LinearCrossing;

    /// `ln F = a ln beta + b beta^3 - c beta` has all derivatives in closed form.
    #[test]
    fn a_known_transform_has_the_known_descent() {
        let (a, b, c) = (-0.5, 1.0 / 12.0, 3.0);
        let mut calls = 0;
        for energy in [1.0, 2.5, 4.0, 20.0] {
            let got = inverse_laplace_at(energy, 0.7, &mut |beta| {
                calls += 1;
                Ok(ThermalLog {
                    log: a * beta.ln() + b * beta.powi(3) - c * beta,
                    error: 0.0,
                })
            })
            .unwrap();
            let beta = got.beta;
            let slope = a / beta + 3.0 * b * beta * beta - c + energy;
            assert!(slope.abs() < 1e-6, "{energy}: {slope:e}");
            let second = -a / beta.powi(2) + 6.0 * b * beta;
            let third = 2.0 * a / beta.powi(3) + 6.0 * b;
            let fourth = -6.0 * a / beta.powi(4);
            let log = a * beta.ln() + b * beta.powi(3) + (energy - c) * beta
                - 0.5 * (2.0 * PI * second).ln();
            let next =
                fourth / (8.0 * second * second) - 5.0 * third * third / 24.0 / second.powi(3);
            let log = log + next.min(0.0);
            assert!((got.log - log).abs() < 4e-3, "{energy}: {} {log}", got.log);
            assert!(
                (got.log - log).abs() <= got.total_error(),
                "{energy}: {:e}",
                got.total_error()
            );
            assert!((got.next_order - next).abs() < 4e-3, "{energy}");
            assert!(got.total_error() < 4e-3, "{energy}: {got:?}");
        }
        assert!(calls < 120, "{calls}");
    }

    /// The density of states of `s` classical oscillators is `E^(s - 1) / (s - 1)!`.
    #[test]
    fn a_partition_function_gives_a_density_of_states() {
        let s = 6;
        let got = inverse_laplace_at(2.0, 1.0, &mut |beta| {
            Ok(ThermalLog {
                log: -(s as f64) * beta.ln(),
                error: 1e-4,
            })
        })
        .unwrap();
        let exact = 5.0 * 2.0_f64.ln() - 120.0_f64.ln();
        assert!((got.beta - 3.0).abs() < 1e-9);
        // Stirling: the next order is -1 / (12 s), the rest is of the order of s^-2.
        assert!((got.next_order * 72.0 + 1.0).abs() < 1e-3);
        assert!((got.log - exact).abs() < 5e-4);
        assert!(got.error >= 1e-4);
    }

    /// A molecule has the zero-point energy in both, and at low temperature it is most of `ln F`.
    #[test]
    fn the_zero_of_the_energy_does_not_change_the_search() {
        let transform = |zero: f64| {
            let mut samples = 0;
            let got = inverse_laplace_at(0.5 + zero, 4.0, &mut |beta| {
                samples += 1;
                Ok(ThermalLog {
                    log: -1.5 * beta.ln() - (-(-2.0 * beta).exp()).ln_1p() - beta * zero,
                    error: 0.0,
                })
            });
            (got.unwrap(), samples)
        };
        let (own, few) = transform(0.0);
        let (moved, more) = transform(200.0);
        assert_eq!(few, more);
        assert!((own.log - moved.log).abs() < 1e-8);
        assert!((own.next_order - moved.next_order).abs() < 1e-6);
    }

    /// The next order takes a fourth derivative, so errors of the samples that jump from one
    /// temperature to the next change it far more than the result without it.
    #[test]
    fn the_error_of_the_next_order_covers_samples_that_jump() {
        let transform = |jump: f64, seed: u64| {
            let mut state = seed;
            inverse_laplace_at(2.0, 1.0, &mut |beta| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let uniform = (state >> 11) as f64 / (1_u64 << 53) as f64;
                Ok(ThermalLog {
                    log: -6.0 * beta.ln() + jump * (2.0 * uniform - 1.0),
                    error: 0.0,
                })
            })
            .unwrap()
        };
        let clean = transform(0.0, 1);
        assert!(clean.next_order_error < 1e-4, "{clean:?}");
        let covered = (1..=200)
            .map(|seed| transform(1e-5, seed))
            .filter(|got| (got.next_order - clean.next_order).abs() <= got.next_order_error)
            .count();
        assert!(covered >= 180, "{covered} of 200");
    }

    /// Two crossed lines have `N(E) = Ai^2(-E)` in natural units, and below the crossing
    /// steepest descent changes the sign of its error there.
    #[test]
    fn the_remainder_covers_the_lines_below_their_crossing() {
        let lines = LinearCrossing::new(1.0, 1.0, 2.0).unwrap();
        let (unit, coupling) = (lines.energy_unit(), 1e-3);
        for step in 0..60 {
            let energy = -0.05 * step as f64;
            let got = inverse_laplace_at(energy * unit, 2.0 / unit, &mut |beta| {
                Ok(ThermalLog {
                    log: lines.log_thermal_flux(beta, coupling),
                    error: 0.0,
                })
            })
            .unwrap();
            let exact = lines
                .weak_coupling_probability(energy * unit, coupling)
                .unwrap();
            let distance = ((exact / (2.0 * PI)).ln() - got.log).abs();
            let covered = got.total_error() + got.remainder;
            // An estimate: at one of these energies the distance is 1.16 times as large.
            assert!(distance <= 1.2 * covered, "{energy}: {distance} {covered}");
            assert!(energy > -2.0 || covered < 0.03, "{energy}: {covered}");
        }
    }

    /// `beta^-6` times `beta^-1`, whose logarithm is linear in that of `beta`.
    #[test]
    fn a_factor_of_the_transform_gives_the_transform_of_the_product() {
        let got = inverse_laplace_at(2.0, 3.2, &mut |beta| {
            Ok(ThermalLog {
                log: -6.0 * beta.ln(),
                error: 0.0,
            })
        })
        .unwrap();
        let log = got.with(got.betas().map(|beta| -beta.ln())).unwrap().log;
        assert!((log - (64.0_f64 / 720.0).ln()).abs() < 1e-3, "{log}");
        assert!((got.with([0.0; INTERVALS + 1]).unwrap().log - got.log).abs() < 1e-12);
    }

    /// Independent errors of the samples scatter the result as [`AtEnergy::noise`] says.
    /// `beta^-6` times a factor that a similar function does not have. The noise makes the
    /// remainder of the samples alone far too small in some of the runs.
    #[test]
    fn the_noise_of_the_samples_is_taken_out_of_the_remainder() {
        let similar = |beta: f64| -6.0 * beta.ln();
        let mut state = 1_u64;
        let mut transform = |level: f64| {
            let mut sample = |beta: f64| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let uniform = (state >> 11) as f64 / (1_u64 << 53) as f64;
                let factor = -0.6 * (1.0 + (beta / 3.0).powi(4)).ln();
                Ok(ThermalLog {
                    log: similar(beta) + factor + level * 12.0_f64.sqrt() * (uniform - 0.5),
                    error: 0.0,
                })
            };
            inverse_laplace_with_noise(2.0, 3.0, &mut sample, &|_| Some(level)).unwrap()
        };
        let taken =
            |at: &AtEnergy, sample: f64| at.without_noise(sample, at.betas().map(similar)).unwrap();
        let clean = transform(0.0);
        assert_eq!(taken(&clean, 0.0).remainder, clean.remainder);
        let sample = 3e-5;
        let runs: Vec<_> = (0..200)
            .map(|_| transform(sample))
            .map(|at| [at.remainder, taken(&at, sample).remainder])
            .collect();
        let below = |limit: f64| {
            let [own, taken] = [0, 1].map(|k| runs.iter().filter(|run| run[k] < limit).count());
            (own, taken)
        };
        assert!(below(0.7 * clean.remainder).0 > 20);
        let (_, smaller) = below(clean.remainder);
        assert!(smaller <= 10, "{smaller}");
        for [_, one] in runs {
            assert!(one >= 0.7 * clean.remainder, "{one} {clean:?}");
            assert!(one <= 3.0 * clean.remainder, "{one} {clean:?}");
        }
    }

    #[test]
    fn the_noise_of_the_samples_is_that_of_the_result() {
        // Small enough to leave the sign of the next order.
        let sample = 1e-6;
        let mut state = 1_u64;
        let mut transform = |level: f64| {
            inverse_laplace_at(2.0, 1.0, &mut |beta| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let uniform = (state >> 11) as f64 / (1_u64 << 53) as f64;
                Ok(ThermalLog {
                    log: -6.0 * beta.ln() + level * 12.0_f64.sqrt() * (uniform - 0.5),
                    error: 0.0,
                })
            })
            .unwrap()
        };
        let clean = transform(0.0);
        let changes: Vec<f64> = (0..400)
            .map(|_| transform(sample).log - clean.log)
            .collect();
        let scatter = blue_norm2(&changes) / 20.0;
        let ratio = clean.noise(sample) / scatter;
        assert!((ratio - 1.0).abs() < 0.15, "{ratio}");
        // The next order has most of it.
        assert!(clean.noise(sample) > 5.0 * clean.by_sample_noise[0] * sample);
    }

    /// The wide interval is for noise only, and small noise leaves every digit as it is.
    #[test]
    fn noise_of_the_samples_widens_the_interval() {
        let exact = |beta: f64| -6.0 * beta.ln();
        let clean = inverse_laplace_at(2.0, 1.0, &mut |beta| {
            Ok(ThermalLog {
                log: exact(beta),
                error: 0.0,
            })
        })
        .unwrap();
        let mut state = 1_u64;
        let mut noisy = |size: f64, told: Option<f64>| {
            let mut sample = |beta: f64| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let uniform = (state >> 11) as f64 / (1_u64 << 53) as f64;
                Ok(ThermalLog {
                    log: exact(beta) + size * 12.0_f64.sqrt() * (uniform - 0.5),
                    error: 0.0,
                })
            };
            inverse_laplace_with_noise(2.0, 1.0, &mut sample, &|_| told).unwrap()
        };
        for told in [None, Some(0.0), Some(1e-9), Some(f64::NAN)] {
            let same = noisy(0.0, told);
            assert_eq!((same.log, same.samples), (clean.log, clean.samples));
            assert_eq!(same.remainder, clean.remainder);
        }
        // This noise is mostly in the slope of the next order.
        assert_eq!(clean.interval.half_width, HALF_WIDTH);
        assert_eq!(noisy(0.0, Some(1e-6)).interval.half_width, WIDE_HALF_WIDTH);
        let size = 1e-4;
        let covered = |got: AtEnergy| got.total_error() + got.remainder + 3.0 * got.noise(size);
        let mut largest = |told: Option<f64>| {
            let mut most = [0.0_f64; 2];
            for _ in 0..100 {
                let got = noisy(size, told);
                let distance = (got.log - clean.log).abs();
                assert!(distance <= covered(got), "{distance:e} {got:?}");
                most = [most[0].max(distance), most[1].max(covered(got))];
            }
            most
        };
        let [narrow, wide] = [largest(None), largest(Some(size))];
        assert!(wide[0] < 0.2 * narrow[0], "{wide:?} {narrow:?}");
        assert!(wide[1] < 0.1 * narrow[1], "{wide:?} {narrow:?}");
    }

    /// The wide interval moves the result to one side, and the scatter by the noise does not say so.
    #[test]
    fn the_error_by_the_width_holds_what_the_wide_interval_moves() {
        let mut state = 1_u64;
        let mut transform = |level: f64, told: Option<f64>| {
            let mut sample = |beta: f64| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let uniform = (state >> 11) as f64 / (1_u64 << 53) as f64;
                let factor = -0.6 * (1.0 + (beta / 3.0).powi(4)).ln();
                Ok(ThermalLog {
                    log: -6.0 * beta.ln() + factor + level * 12.0_f64.sqrt() * (uniform - 0.5),
                    error: 0.0,
                })
            };
            inverse_laplace_with_noise(2.0, 3.0, &mut sample, &|_| told).unwrap()
        };
        let clean = transform(0.0, None);
        assert_eq!(clean.error_by_width(), 0.0);
        for level in [1e-6, 1e-5, 3e-5] {
            let mut beyond = [0; 2];
            for _ in 0..100 {
                let got = transform(level, Some(1e-3));
                assert_eq!(got.interval.half_width, WIDE_HALF_WIDTH);
                let (moved, scatter) = ((got.log - clean.log).abs(), 3.0 * got.noise(level));
                let by_width = got.error_by_width();
                for (beyond, bar) in beyond.iter_mut().zip([scatter, scatter + by_width]) {
                    *beyond += usize::from(moved > bar);
                }
                assert!(by_width <= got.total_error(), "{level:e}: {got:?}");
                assert!(moved <= scatter + got.total_error(), "{level:e}: {got:?}");
            }
            // The noise can also hide a part of what the polynomial leaves out.
            assert!(beyond[1] <= 5, "{level:e}: {beyond:?}");
            assert!(level > 1e-6 || beyond[0] == 100, "{beyond:?}");
        }
    }

    #[test]
    fn a_wide_interval_with_a_gap_is_left() {
        let mut refusals = 0;
        let mut sample = |beta: f64| {
            if beta > 3.6 {
                refusals += 1;
                return Err(SiError::runtime("no value there"));
            }
            Ok(ThermalLog {
                log: -6.0 * beta.ln(),
                error: 0.0,
            })
        };
        let whole = inverse_laplace_at(2.0, 3.0, &mut sample).unwrap();
        let got = inverse_laplace_with_noise(2.0, 3.0, &mut sample, &|_| Some(1e-4)).unwrap();
        assert_eq!(got.log, whole.log);
        assert_eq!(refusals, 1);
    }

    /// The first step from the left is too long, because `W` is steeper on the right.
    #[test]
    fn a_step_to_where_nothing_is_known_is_taken_back() {
        let mut refusals = 0;
        let got = inverse_laplace_at(1.0, 0.3, &mut |beta| {
            if beta > 1.1 {
                refusals += 1;
                return Err(SiError::runtime("no value there"));
            }
            Ok(ThermalLog {
                log: beta.powi(3) / 3.0 - 2.0 * beta,
                error: 0.0,
            })
        })
        .unwrap();
        assert!((got.beta - 1.0).abs() < 1e-5, "{}", got.beta);
        assert!(refusals > 0);
    }

    #[test]
    fn an_energy_below_the_lowest_level_is_refused() {
        let refused = inverse_laplace_at(-0.1, 1.0, &mut |beta| {
            Ok(ThermalLog {
                log: -(-(-beta).exp_m1()).ln(),
                error: 0.0,
            })
        });
        let reason = refused.unwrap_err().to_string();
        assert!(reason.contains("too low"), "{reason}");
    }
}
