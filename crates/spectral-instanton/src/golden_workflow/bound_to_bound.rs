//! Golden-rule rate of one coordinate from a bound state to one that is bound too.
//!
//! The levels of the product are separate, so the golden rule has no rate without a width. Here
//! each level of the product is a Gaussian, and its width is a part of the distance between the
//! levels at that energy:
//! ```text
//! k Z = 2 pi / hbar sum_mn exp(-beta E_n) |<psi_m | Delta | phi_n>|^2 G(E_m - E_n; width).
//! ```
//! The instanton has the first passage of the crossing only, which is this average over the
//! levels. How much the average depends on the width says how well it is known.
//!
//! Everything is in atomic units.

use std::f64::consts::PI;

use rgsafemath_core::{exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::bound_to_free::{levels, Grid};
use crate::diabatic_states::Polynomial;
use crate::error::SiError;

/// Standard deviations of a level of the product, over the distance between the levels.
const WIDTHS: [f64; 3] = [0.5, 0.75, 1.0];
/// Factor between the averages of any two widths up to which they are one number.
const SETTLED: f64 = 1.1;
/// The same for an average whose distance is an error bar. In deep tunnelling the tail of a wide
/// level reaches levels that react much faster, and the average can then be far above a right rate.
const MEASURES: f64 = 2.0;
/// Distances between the levels of the product that the one at an energy is the mean of.
const NEIGHBOURS: usize = 3;
/// Energies above the crossing and the lowest level that count, in `k_B T`.
const HIGHEST_LEVEL: f64 = 15.0;
/// `int |p| dx` behind a turning point where a function has decayed.
const DECAYED: f64 = 15.0;
/// Share of the largest wave number of the grid that both functions together reach.
const BANDWIDTH: f64 = 0.8;
const MOST_POINTS: usize = 1_000;
/// Steps of the search for the end of a state.
const MOST_STEPS: usize = 1_000_000;
/// Rounding error of the functions, relative to their norm.
const ROUNDING: f64 = 1e-15;
/// Largest part of a rate that is lost in the rounding.
const LOST: f64 = 0.01;

/// The two states, their coupling and the mass.
pub(super) struct BoundToBound<'a> {
    pub reactant: &'a Polynomial,
    pub product: &'a Polynomial,
    pub coupling: &'a Polynomial,
    pub mass: f64,
    /// Lowest and highest coordinate of a minimum of the reactant.
    pub minima: [f64; 2],
    /// Energy of the highest crossing, or of the first quantum of the reactant if that is higher.
    pub highest: f64,
}

/// The rate over the average over the levels, for three widths.
#[derive(Clone, Debug, Serialize)]
pub struct LevelAverage {
    /// Standard deviation of a level of the product over the distance between the levels there.
    pub widths: [f64; 3],
    pub ratios: [f64; 3],
}

impl LevelAverage {
    /// `ln` of the ratio that is farthest from one.
    pub(super) fn farthest(&self) -> f64 {
        let logs = self.ratios.map(ln_certified).into_iter();
        logs.max_by(|a, b| a.abs().total_cmp(&b.abs()))
            .unwrap_or_default()
    }

    /// `ln` of the ratio that is closest to one.
    pub(super) fn closest(&self) -> f64 {
        let logs = self.ratios.map(ln_certified).into_iter();
        logs.min_by(|a, b| a.abs().total_cmp(&b.abs()))
            .unwrap_or_default()
    }

    /// Whether the average hardly depends on the width, so that it is one number.
    pub(super) fn is_settled(&self) -> bool {
        self.agree_within(SETTLED)
    }

    /// Whether the average changes so little with the width that the distance to it is an error.
    pub(super) fn measures(&self) -> bool {
        self.agree_within(MEASURES)
    }

    fn agree_within(&self, factor: f64) -> bool {
        let [least, most] = [f64::min, f64::max].map(|of| {
            let [first, middle, last] = self.ratios;
            of(of(first, middle), last)
        });
        least > 0.0 && most / least < factor
    }

    /// `ln` of the ratio for the middle width when the average is settled, and how far the ratios
    /// are from each other.
    pub(super) fn settled(&self) -> Option<(f64, f64)> {
        let [first, middle, last] = self.ratios.map(ln_certified);
        let spread = first.max(middle).max(last) - first.min(middle).min(last);
        self.is_settled().then_some((middle, spread))
    }

    /// How far a rate is from the average.
    pub(super) fn warning(&self, log_ratio: f64) -> String {
        let width = match self.is_settled() {
            true => "",
            false => ", which depends on the width of the levels,",
        };
        let ratio = exp_certified(log_ratio);
        let ratio = match (0.01..100.0).contains(&ratio) {
            true => format!("{ratio:.2}"),
            false => format!("{ratio:.1e}"),
        };
        format!(
            "the rate is {ratio} times the golden-rule sum over the levels of both states{width} \
             and there is no exact rate"
        )
    }
}

impl BoundToBound<'_> {
    /// Compares the rate `log_rate`, which is `ln k`.
    pub fn compare(&self, log_rate: f64, beta: f64) -> Result<LevelAverage, SiError> {
        let logs = self.log_rates(beta)?;
        Ok(LevelAverage {
            widths: WIDTHS,
            ratios: logs.map(|log| exp_certified(log_rate - log)),
        })
    }

    /// `ln k` for each of [`WIDTHS`].
    fn log_rates(&self, beta: f64) -> Result<[f64; 3], SiError> {
        for (state, name) in [(self.reactant, "reactant"), (self.product, "product")] {
            let (degree, leading) = state.leading();
            if !(degree > 0 && degree % 2 == 0 && leading > 0.0) {
                return Err(SiError::value(format!(
                    "the average over the levels needs a {name} that is bound on both sides"
                )));
            }
        }
        let highest = self.highest + HIGHEST_LEVEL / beta;
        let grid = self.grid(highest)?;
        let n = grid.points;
        let (energies, functions) = levels(self.reactant, self.mass, &grid)?;
        let (finals, products) = levels(self.product, self.mass, &grid)?;
        let couplings: Vec<f64> = (0..n)
            .map(|i| self.coupling.energy(&[grid.at(i)]))
            .collect();
        let mut partition = Vec::new();
        let mut lost = Vec::new();
        let mut flux = WIDTHS.map(|_| Vec::new());
        for (level, energy) in energies.iter().enumerate() {
            if *energy > highest {
                break;
            }
            let weight = exp_certified(-beta * (energy - energies[0]));
            partition.push(weight);
            let coupled: Vec<f64> = couplings
                .iter()
                .zip(functions.iter().skip(level).step_by(n))
                .map(|(coupling, function)| coupling * function)
                .collect();
            let squares: Vec<f64> = coupled.iter().map(|value| value * value).collect();
            let noise = ROUNDING * exact_sum_f64(&squares).sqrt();
            let distance = distance_at(&finals, *energy);
            for (place, last) in finals.iter().enumerate() {
                let away = (last - energy) / distance;
                if away.abs() > 8.0 * WIDTHS[2] {
                    continue;
                }
                let parts = coupled
                    .iter()
                    .zip(products.iter().skip(place).step_by(n))
                    .map(|(coupled, product)| coupled * product);
                let overlap = exact_sum_f64(&parts.collect::<Vec<_>>());
                for (width, flux) in WIDTHS.iter().zip(&mut flux) {
                    let height = 1.0 / ((2.0 * PI).sqrt() * width * distance);
                    let part = weight * height * exp_certified(-0.5 * (away / width).powi(2));
                    flux.push(part * overlap * overlap);
                    lost.push(part * noise * (2.0 * overlap.abs() + noise));
                }
            }
        }
        let partition = exact_sum_f64(&partition);
        let flux = flux.map(|parts| exact_sum_f64(&parts));
        let smallest = flux.iter().copied().fold(f64::INFINITY, f64::min);
        if !(partition > 0.0 && exact_sum_f64(&lost) < LOST * smallest) {
            return Err(SiError::runtime(
                "the average over the levels is lost in the rounding errors",
            ));
        }
        Ok(flux.map(|flux| ln_certified(2.0 * PI) + ln_certified(flux) - ln_certified(partition)))
    }

    /// Where the functions of a state up to `highest` have decayed, on the side `sign` of `from`.
    fn wall(&self, state: &Polynomial, from: f64, highest: f64, sign: f64) -> Result<f64, SiError> {
        let momentum = |x: f64| {
            (2.0 * self.mass * (state.energy(&[x]) - highest))
                .abs()
                .sqrt()
        };
        let step = 0.01 / momentum(self.minima[0]).max(momentum(self.minima[1]));
        let (mut x, mut decay) = (from, 0.0);
        for _ in 0..MOST_STEPS {
            let step = step.max(1e-3 * (x - from).abs());
            x += sign * step;
            decay = match state.energy(&[x]) > highest {
                true => decay + step * momentum(x),
                false => 0.0,
            };
            if decay > DECAYED {
                return Ok(x);
            }
        }
        Err(SiError::value("a state has no end on one side"))
    }

    /// One grid for both states.
    fn grid(&self, highest: f64) -> Result<Grid, SiError> {
        let [first, last] = [(0, -1.0), (1, 1.0)].map(|(end, sign)| -> Result<f64, SiError> {
            let reactant = self.wall(self.reactant, self.minima[end], highest, sign)?;
            // The product counts only where the reactant is, so it can begin there.
            let product = self.wall(self.product, self.minima[end], highest, sign)?;
            Ok(match sign > 0.0 {
                true => reactant.max(product),
                false => reactant.min(product),
            })
        });
        let (first, last) = (first?, last?);
        let samples = 2_000;
        let fastest = |state: &Polynomial| {
            (0..=samples)
                .map(|i| first + (last - first) * f64::from(i) / f64::from(samples))
                .map(|x| 2.0 * self.mass * (highest - state.energy(&[x])))
                .fold(0.0, f64::max)
                .sqrt()
        };
        // An integral of two functions needs a step for the mean of their wave numbers.
        let fastest = fastest(self.reactant).max(fastest(self.product));
        let step = PI * BANDWIDTH / fastest;
        let points = ((last - first) / step).ceil() + 1.0;
        if !(points <= MOST_POINTS as f64) {
            return Err(SiError::value(format!(
                "the average over the levels needs {points:.0} points of a grid, and at most \
                 {MOST_POINTS} are taken"
            )));
        }
        Ok(Grid {
            first,
            step,
            points: points as usize,
        })
    }
}

/// Mean distance of the levels next to `energy`, or of the lowest ones below all of them.
fn distance_at(levels: &[f64], energy: f64) -> f64 {
    let above = levels.partition_point(|level| *level < energy);
    let first = above
        .saturating_sub(NEIGHBOURS.div_ceil(2))
        .min(levels.len().saturating_sub(NEIGHBOURS + 1));
    let last = (first + NEIGHBOURS).min(levels.len() - 1);
    (levels[last] - levels[first]) / (last - first).max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASS: f64 = 1836.0;
    const FREQUENCY: f64 = 0.01;

    /// `m w^2 (x - place)^2 / 2 + height`.
    fn parabola(place: f64, height: f64) -> Polynomial {
        let half = 0.5 * MASS * FREQUENCY * FREQUENCY;
        Polynomial::in_one_coordinate(&[half * place * place + height, -2.0 * half * place, half])
    }

    /// Between equal vibrations the overlaps from the lowest level are those of Poisson.
    #[test]
    fn two_equal_vibrations_have_their_known_average() {
        let (huang_rhys, height, coupling) = (3.0_f64, -0.0283, 2e-4);
        let place = (2.0 * huang_rhys / (MASS * FREQUENCY)).sqrt();
        let (reactant, product) = (parabola(0.0, 0.0), parabola(place, height));
        let constant = Polynomial::in_one_coordinate(&[coupling]);
        let model = BoundToBound {
            reactant: &reactant,
            product: &product,
            coupling: &constant,
            mass: MASS,
            minima: [0.0, 0.0],
            highest: 2.0 * FREQUENCY,
        };
        let logs = model.log_rates(1e4).unwrap();
        for (width, log) in WIDTHS.into_iter().zip(logs) {
            let width = width * FREQUENCY;
            let mut poisson = (-huang_rhys).exp();
            let mut average = 0.0;
            for level in 0..40 {
                let away = height + f64::from(level) * FREQUENCY;
                average += poisson * (-0.5 * (away / width).powi(2)).exp();
                poisson *= huang_rhys / f64::from(level + 1);
            }
            let height = coupling * coupling / ((2.0 * PI).sqrt() * width);
            let known = (2.0 * PI * height * average).ln();
            // The grid ends little above the crossing, which moves the higher levels.
            assert!((log - known).abs() < 5e-3, "{width}: {log} {known}");
        }
    }

    #[test]
    fn a_product_that_falls_for_ever_has_no_average() {
        let (reactant, line) = (
            parabola(0.0, 0.0),
            Polynomial::in_one_coordinate(&[0.01, -0.06]),
        );
        let model = BoundToBound {
            reactant: &reactant,
            product: &line,
            coupling: &line,
            mass: MASS,
            minima: [0.0, 0.0],
            highest: 0.02,
        };
        let error = model.compare(0.0, 1e3).unwrap_err().to_string();
        assert!(error.contains("a product that is bound"), "{error}");
    }

    #[test]
    fn the_distance_is_that_of_the_levels_around_an_energy() {
        let levels = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0];
        for (energy, distance) in [(-5.0, 2.0), (0.5, 2.0), (4.0, 3.0), (20.0, 4.0)] {
            assert_eq!(distance_at(&levels, energy), distance, "{energy}");
        }
    }

    #[test]
    fn a_ratio_that_changes_with_the_width_is_not_settled() {
        let of = |ratios| LevelAverage {
            widths: WIDTHS,
            ratios,
        };
        let settled = of([1.88, 1.89, 1.96]);
        assert!(settled.is_settled());
        assert_eq!(settled.farthest(), ln_certified(1.96));
        let open = of([0.7, 1.1, 1.3]);
        assert!(!open.is_settled());
        assert_eq!(open.closest(), ln_certified(1.1));
        assert_eq!(open.farthest(), ln_certified(0.7));
        assert!(open.measures());
        assert!(!of([3.3e-4, 5.3e-5, 4.2e-8]).measures());
        assert!(!of([1e-3, 0.0, 0.0]).measures());
    }
}
