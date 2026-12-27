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

use std::f64::consts::PI;

use rgsafemath_core::{
    blue_norm2, comp_clenshaw, cospi_certified, exp_certified, ln_certified, repro_sum,
    sinh_certified,
};

use crate::error::SiError;
use crate::units::KB_HARTREE;

/// Half of the interval in `ln beta` that the samples cover.
const HALF_WIDTH: f64 = 0.15;
/// Intervals of the finest interpolation. The coarser ones use every second and every
/// fourth sample.
const INTERVALS: usize = 8;
/// Degree of the polynomial that gives the third and the fourth derivative. A higher one
/// would mostly add the errors of the samples: the last Chebyshev polynomial of the finest
/// interpolation has a fourth derivative 20 times that of the one of degree four.
const SMOOTH_DEGREE: usize = 5;
/// Half of the distance between the two next orders that give its slope, as a part of
/// [`HALF_WIDTH`].
const SLOPE_STEP: f64 = 0.4;
/// Part of the interval in which the minimum has to be.
const CENTRE: f64 = 0.6;
/// Largest change of `ln beta` from one interval to the next.
const LARGEST_MOVE: f64 = 0.5;
const MAX_MOVES: usize = 10;
/// Change of a sample for the derivative of the result by it.
const SAMPLE_STEP: f64 = 1e-5;
const BISECTIONS: usize = 60;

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
    centre: f64,
    /// The samples of `ln F` at the points of [`place`].
    values: [f64; INTERVALS + 1],
}

/// `beta` of the sample `j` in the interval around `centre`.
fn place(centre: f64, j: usize) -> f64 {
    exp_certified(centre + HALF_WIDTH * cospi_certified(j as f64 / INTERVALS as f64))
}

impl AtEnergy {
    /// Estimated numerical error of `log`. What steepest descent leaves after its next order is
    /// not in it, see [`Self::remainder`].
    pub fn total_error(&self) -> f64 {
        if self.next_order < 0.0 {
            self.error + self.next_order_error
        } else {
            self.error
        }
    }

    /// Where `F` was sampled in the last interval.
    pub fn betas(&self) -> [f64; INTERVALS + 1] {
        std::array::from_fn(|j| place(self.centre, j))
    }

    /// `ln f(E)` with `F` multiplied by a factor that changes little over the interval.
    /// `log_factors` are its logarithms at [`Self::betas`].
    pub fn log_with(&self, log_factors: [f64; INTERVALS + 1]) -> Option<f64> {
        let values: Vec<f64> = (self.values.iter().zip(log_factors))
            .map(|(value, factor)| value + factor)
            .collect();
        let fine = Interpolant::new(self.centre, self.energy, &values, INTERVALS);
        let minimum = fine.minimum(1.0)?;
        let smooth = Interpolant::new(self.centre, self.energy, &values, SMOOTH_DEGREE);
        let next_order = smooth.next_order(minimum).min(0.0);
        let log = fine.leading(minimum).ok()? + next_order;
        log.is_finite().then_some(log)
    }

    /// Standard error of `log` when each sample has an independent error with the standard
    /// deviation `sample`. It is not a part of [`Self::total_error`]. The next order has the
    /// most of it, and counts here where the noise decides whether `log` contains it.
    pub fn noise(&self, sample: f64) -> f64 {
        let [leading, whole] = self.by_sample_noise.map(|noise| noise * sample);
        if self.next_order < 2.0 * whole {
            leading.max(whole)
        } else {
            leading
        }
    }
}

/// `W` over an interval in `u = ln beta`, with the Chebyshev series of `ln F + beta E_0` and of its
/// first four derivatives by `u`.
///
/// In the cold `ln F` is almost `-beta E_0` with the lowest energy `E_0`, which is large on the scale
/// of the surfaces and no polynomial in `u`. The bend of the samples gives `E_0`: the rest of `ln F`
/// is close to a power of `beta`.
struct Interpolant {
    centre: f64,
    /// `E - E_0`.
    above: f64,
    series: [Vec<f64>; 5],
}

impl Interpolant {
    /// From the values of `ln F` at the points `centre + HALF_WIDTH cos(j pi / n)`. A `degree` below
    /// `n` gives the polynomial of this degree that is nearest to them.
    fn new(centre: f64, energy: f64, values: &[f64], degree: usize) -> Self {
        let n = values.len() - 1;
        // The second difference of `beta` itself, so a shift of the energies is only a shift.
        let bend = 4.0 * sinh_certified(0.5 * HALF_WIDTH).powi(2) * exp_certified(centre);
        let lowest = (2.0 * values[n / 2] - values[0] - values[n]) / bend;
        let values: Vec<f64> = (values.iter().enumerate())
            .map(|(j, value)| value + lowest * place(centre, j * (INTERVALS / n)))
            .collect();
        let end = |j: usize| if j == 0 || j == n { 0.5 } else { 1.0 };
        let coefficient = |k: usize| {
            let terms: Vec<f64> = (0..=n)
                .map(|j| end(j) * values[j] * cospi_certified((j * k) as f64 / n as f64))
                .collect();
            2.0 * end(k) / n as f64 * repro_sum(&terms)
        };
        let derivative = |series: &[f64]| {
            let mut slope = vec![0.0; series.len() + 1];
            for k in (1..series.len()).rev() {
                slope[k - 1] = slope[k + 1] + 2.0 * k as f64 * series[k] / HALF_WIDTH;
            }
            slope[0] *= 0.5;
            slope.truncate(series.len());
            slope
        };
        let value: Vec<f64> = (0..=n.min(degree)).map(coefficient).collect();
        let first = derivative(&value);
        let second = derivative(&first);
        let third = derivative(&second);
        let fourth = derivative(&third);
        Self {
            centre,
            above: energy - lowest,
            series: [value, first, second, third, fourth],
        }
    }

    /// `ln F + beta E_0` and its derivatives by `u` at `centre + HALF_WIDTH t`.
    fn at(&self, t: f64) -> [f64; 5] {
        [0, 1, 2, 3, 4].map(|order| comp_clenshaw(&self.series[order], t).0)
    }

    fn beta(&self, t: f64) -> f64 {
        exp_certified(self.centre + HALF_WIDTH * t)
    }

    /// `dW / du` and `d^2 W / du^2`.
    fn slopes(&self, t: f64) -> [f64; 2] {
        let ([_, first, second, ..], linear) = (self.at(t), self.beta(t) * self.above);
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
        self.centre + side * (CENTRE * HALF_WIDTH + step)
    }

    /// `ln f` without the next order, at the minimum `t`.
    fn leading(&self, t: f64) -> Result<f64, SiError> {
        let [value, d1, d2, ..] = self.at(t);
        let beta = self.beta(t);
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
        (d2 - d1).max(0.0).sqrt() / self.beta(t)
    }

    /// Change of the next order over the width of the energy in `F`, at the minimum `t`.
    fn next_order_change(&self, t: f64) -> f64 {
        let [_, d1, d2, ..] = self.at(t);
        let [low, high] = [-1.0, 1.0].map(|side| self.next_order(t + side * SLOPE_STEP));
        (high - low).abs() / (2.0 * SLOPE_STEP * HALF_WIDTH * (d2 - d1).sqrt())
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

/// Standard error of the next order at `t` from errors of the samples that jump. The
/// polynomial of degree [`SMOOTH_DEGREE`] leaves the coefficients of the higher Chebyshev
/// polynomials out. A smooth `ln F` has almost nothing there, so their size is taken as that
/// of the error in each coefficient that the polynomial keeps.
fn next_order_scatter(centre: f64, energy: f64, values: &[f64], t: f64) -> f64 {
    let n = values.len() - 1;
    let full = Interpolant::new(centre, energy, values, n);
    let rest = &full.series[0][SMOOTH_DEGREE + 1..];
    let size = blue_norm2(rest) / (rest.len() as f64).sqrt();
    let next_order =
        |values: &[f64]| Interpolant::new(centre, energy, values, SMOOTH_DEGREE).next_order(t);
    let without = next_order(values);
    let changes: Vec<f64> = (1..=SMOOTH_DEGREE)
        .map(|k| {
            let moved: Vec<f64> = (0..=n)
                .map(|j| values[j] + size * cospi_certified((j * k) as f64 / n as f64))
                .collect();
            next_order(&moved) - without
        })
        .collect();
    blue_norm2(&changes)
}

/// [`AtEnergy::by_sample_noise`]: the root of the sum of the squares of the derivatives by the
/// samples.
fn by_sample_noise(centre: f64, energy: f64, values: &[f64]) -> Result<[f64; 2], SiError> {
    let logs = |values: &[f64]| -> Result<[f64; 2], SiError> {
        let [fine, smooth] = [INTERVALS, SMOOTH_DEGREE]
            .map(|degree| Interpolant::new(centre, energy, values, degree));
        // Without a minimum the noise is not known.
        fine.minimum(1.0).map_or(Ok([f64::NAN; 2]), |t| {
            let leading = fine.leading(t)?;
            Ok([leading, leading + smooth.next_order(t)])
        })
    };
    let slopes = (0..values.len())
        .map(|j| {
            let moved = |by: f64| {
                let mut moved = values.to_vec();
                moved[j] += by;
                logs(&moved)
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
    if !(energy.is_finite() && start.is_finite() && start > 0.0) {
        return Err(SiError::value(
            "the energy has to be finite and beta positive",
        ));
    }
    let mut samples = 0;
    let mut sample = |centre: f64, j: usize| -> Result<ThermalLog, SiError> {
        samples += 1;
        let found = thermal(place(centre, j))?;
        if found.log.is_finite() {
            Ok(found)
        } else {
            Err(SiError::runtime("the thermal quantity is not finite"))
        }
    };
    let mut centre = ln_certified(start);
    let mut last: Option<f64> = None;
    for _ in 0..MAX_MOVES {
        let mut found = [ThermalLog {
            log: 0.0,
            error: 0.0,
        }; INTERVALS + 1];
        let interpolant = |found: &[ThermalLog], every: usize| {
            let values: Vec<f64> = found.iter().step_by(every).map(|one| one.log).collect();
            Interpolant::new(centre, energy, &values, INTERVALS)
        };
        let ends = [0, INTERVALS / 2, INTERVALS]
            .into_iter()
            .try_for_each(|j| sample(centre, j).map(|one| found[j] = one));
        match (ends, last) {
            (Ok(()), _) => {}
            // `F` need not have a value everywhere, and the step may have been too long.
            (Err(_), Some(last)) if (centre - last).abs() > HALF_WIDTH => {
                centre = 0.5 * (last + centre);
                continue;
            }
            (Err(error), _) => return Err(error),
        }
        let first = interpolant(&found, INTERVALS / 2);
        if first.minimum(CENTRE).is_none() {
            last = Some(centre);
            centre = first.next_centre();
            continue;
        }
        for j in (0..=INTERVALS).filter(|j| j % (INTERVALS / 2) != 0) {
            found[j] = sample(centre, j)?;
        }
        let [coarse, fine] = [2, 1].map(|every| interpolant(&found, every));
        let (Some(coarse_minimum), Some(minimum)) = (coarse.minimum(1.0), fine.minimum(1.0)) else {
            return Err(SiError::coarse(
                "ln(k Z) is not smooth enough in beta for a stationary temperature",
            ));
        };
        let leading = fine.leading(minimum)?;
        let refined = (coarse.leading(coarse_minimum)? - leading).abs();
        let values = found.map(|one| one.log);
        let [smooth, higher] = [SMOOTH_DEGREE, SMOOTH_DEGREE + 1]
            .map(|degree| Interpolant::new(centre, energy, &values, degree));
        // The slope of the next order needs one degree more than its value.
        let change = higher.next_order_change(minimum);
        let [next_order, higher] = [&smooth, &higher].map(|fit| fit.next_order(minimum));
        let scatter = 2.0 * next_order_scatter(centre, energy, &values, minimum);
        let samples_error = found.iter().map(|one| one.error).fold(0.0, f64::max);
        return Ok(AtEnergy {
            log: leading + next_order.min(0.0),
            error: refined + samples_error,
            beta: fine.beta(minimum),
            spread: fine.spread(minimum),
            next_order,
            next_order_error: (higher - next_order).abs() + scatter,
            remainder: next_order.max(0.0)
                + next_order * next_order
                + 0.5 * change * (1.0 + change),
            by_sample_noise: by_sample_noise(centre, energy, &values)?,
            samples,
            energy,
            centre,
            values,
        });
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
        let log = got.log_with(got.betas().map(|beta| -beta.ln())).unwrap();
        assert!((log - (64.0_f64 / 720.0).ln()).abs() < 1e-3, "{log}");
        assert!((got.log_with([0.0; INTERVALS + 1]).unwrap() - got.log).abs() < 1e-12);
    }

    /// Independent errors of the samples scatter the result as [`AtEnergy::noise`] says.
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
