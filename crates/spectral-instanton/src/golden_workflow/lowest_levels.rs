//! The lowest open level of a thermal rate, apart from the smooth `N(E)` of all others.
//!
//! In the cold `F(beta) = k Z` is `A exp(-beta E1)`: one level at the energy `E1`, which adds
//! `2 pi A` to the integral of `N(E)`. Steepest descent spreads it over energies on both sides, and
//! those below `E1` are refused, so a sum over the energies loses most of the rate in the cold. Here
//! the level comes from cold thermal paths, and steepest descent has only the rest of `F`.
//!
//! The rest starts with the next levels, and they are spread too. What a sum over the energies then
//! still misses is itself close to one exponential. Its energy and its weight come from two of the
//! same temperatures and are the second level here. It stands for a part of several levels.
//!
//! `F` contains the whole integral over the time of the hop where that is known. On harmonic
//! surfaces it is then a sum over levels with positive weights. The instanton alone is not: its own
//! error changes with the temperature, and the rate can fall below that of its lowest level.
//!
//! The temperatures are a factor of the root of two apart and the same for every energy.

use std::collections::BTreeMap;
use std::f64::consts::{LN_2, PI, SQRT_2};

use rgsafemath_core::{blue_norm2, exact_sum_f64, exp_certified, expm1_certified, ln_certified};
use serde::Serialize;

use super::noise::noise_bar;
use super::KCAL_MOL;
use crate::error::SiError;
use crate::state_count::{Rotation, Rotor};
use crate::units::KB_HARTREE;

/// Quanta of the softest vibration in `k_B T` at the temperature with the number zero.
const FIRST_QUANTA: f64 = 3.0;
/// Change of the energy of the level over `k_B T`, from one pair of temperatures to the next, below
/// which only this level is left.
const SETTLED: f64 = 3e-3;
/// The same when the errors of the paths are larger.
const SETTLED_AT_MOST: f64 = 3e-2;
/// Number of the coldest temperature.
const COLDEST: i32 = 12;
/// Colder temperatures that a search goes on to from an energy below the lowest level.
const FURTHER: i32 = 4;
/// Highest temperature of a path in kelvin.
const HOTTEST: f64 = 3e4;
/// Part of `F` above the lowest level from which on steepest descent has the rest.
const SEPARATE: f64 = 0.1;
/// Temperatures of the rest that every separation has.
const NODES: usize = 7;
/// Temperatures of one polynomial.
const WINDOW: usize = 6;
/// Part of `F` that is too small to be a level.
const NO_PART: f64 = 3e-3;
/// Temperature in kelvin below which an energy close to the lowest level has no path. Searches at 2 K
/// take minutes. One at 0.5 K had no result after 45 minutes, with 14 of them for one path.
const COLDEST_PATH: f64 = 1.0;
/// Values of the smooth part between two temperatures for its integral.
const VALUES: usize = 16;
/// Step of the temperatures in `ln beta`.
const STEP: f64 = 0.5 * LN_2;

/// A level that no smooth `N(E)` contains.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SharpLevel {
    /// From the lowest level of the reactant.
    pub energy_kcal_mol: f64,
    /// Its part of the integral of `N(E)` over the energy.
    pub weight_kcal_mol: f64,
    /// Estimated distance of the energy from that of the lowest level of the instanton, by the
    /// paths, the noise of the engine and what colder paths can still change. `None` where the
    /// noise is not known, for the second level, which stands for a part of several levels, and for
    /// the levels of two atoms.
    ///
    /// The lowest level is not below that of either state. Where the energy is farther from the
    /// higher one of these two than by these errors, the distance is the error. Above it a lower
    /// level with a small weight can be missing. Below it the paths rest in the wrong state.
    pub energy_error_kcal_mol: Option<f64>,
    /// The same of the logarithm of the weight, which is that of all levels within the error of the
    /// energy. `None` also where the distance is the error of the energy, unless the coldest path is
    /// too warm to tell it from zero.
    pub ln_weight_error: Option<f64>,
    /// As in [`EnergyRecord::time_integral_factor`](super::EnergyRecord).
    pub time_integral_factor: Option<f64>,
}

/// `N(E)` of all levels but the [`SharpLevel`]s.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SmoothPart {
    pub cumulative_probability: f64,
    /// As in [`EnergyRecord::time_integral_factor`](super::EnergyRecord). `None` also where this
    /// part is zero.
    pub time_integral_factor: Option<f64>,
    /// Estimated distance of `ln N(E)` from the exact one of the first pass of the crossing point.
    /// It contains the factor of the integral over the time and, for a molecule that turns, the
    /// change of its shape on the path.
    pub ln_error: Option<f64>,
}

/// What a thermal path gives at one temperature.
#[derive(Clone, Debug)]
pub(super) struct ThermalNode {
    /// `ln(k Z)` without the rotation, for energies from the lowest level of the reactant.
    pub log: f64,
    /// Logarithm of the integral over the time of the hop over its leading order.
    pub log_factor: Option<f64>,
    pub error: f64,
    /// Standard deviation of `log` by the noise of the engine, without the part that all
    /// temperatures have in common. Infinite where it is not known.
    pub noise: f64,
    /// Principal moments of inertia of the path.
    pub moments: [f64; 3],
    pub linear: bool,
    /// Logarithm of the classical rotation of the path over that of its hop.
    pub change_of_shape: f64,
}

/// The thermal paths of one crossing at the temperatures that a separation needs.
pub(super) struct ThermalNodes<'a> {
    first: f64,
    /// Number of the temperature with which the search for the lowest level starts.
    start: i32,
    solve: Box<dyn FnMut(f64) -> Result<ThermalNode, SiError> + 'a>,
    /// By the number of steps to colder temperatures.
    solved: BTreeMap<i32, Result<ThermalNode, String>>,
    /// Standard deviation of the energy from which all paths count.
    noise_of_zero: f64,
    /// Energy below which there is no level.
    floor: Option<f64>,
}

impl<'a> ThermalNodes<'a> {
    pub fn new(softest: f64, solve: impl FnMut(f64) -> Result<ThermalNode, SiError> + 'a) -> Self {
        Self {
            first: FIRST_QUANTA / softest,
            start: 0,
            solve: Box::new(solve),
            solved: BTreeMap::new(),
            noise_of_zero: 0.0,
            floor: None,
        }
    }

    /// The rate has no level below this energy.
    pub fn with_floor(mut self, energy: f64) -> Self {
        self.floor = Some(energy);
        self
    }

    /// The energy from which all paths count has this standard deviation.
    pub fn with_noise_of_zero(mut self, deviation: f64) -> Self {
        self.noise_of_zero = deviation;
        self
    }

    /// Starts the search where it would start for this `stiffer` vibration. The temperatures and the
    /// coldest one stay those of the softest vibration, so the search still finds a level that
    /// settles only there.
    pub fn starting_from(mut self, stiffer: f64) -> Self {
        let steps = ln_certified(stiffer * self.first / FIRST_QUANTA) / STEP;
        self.start = -(steps.max(0.0).floor() as i32);
        self
    }

    fn beta(&self, step: i32) -> f64 {
        self.first * SQRT_2.powi(step)
    }

    fn at(&mut self, step: i32) -> Result<&ThermalNode, String> {
        let beta = self.beta(step);
        let solve = &mut self.solve;
        let node = self.solved.entry(step).or_insert_with(|| {
            let kelvin = 1.0 / (KB_HARTREE * beta);
            solve(beta)
                .and_then(|node| {
                    if node.log.is_finite() {
                        Ok(node)
                    } else {
                        Err(SiError::runtime("the rate is not a finite number"))
                    }
                })
                .map_err(|error| format!("no thermal path at {kelvin:.0} K: {error}"))
        });
        node.as_ref().map_err(String::clone)
    }
}

/// The rotation of a body that keeps its shape.
struct Turning {
    log_partition: Box<dyn Fn(f64) -> f64>,
    /// Its separate levels.
    levels: Vec<f64>,
    /// `s` and `p` of the partition function `s / beta^p` of a classical rotation.
    classical: Option<(f64, f64)>,
}

impl Turning {
    fn new(node: &ThermalNode, rotation: Rotation) -> Result<Self, SiError> {
        if rotation == Rotation::Without {
            return Ok(Self {
                log_partition: Box::new(|_| 0.0),
                levels: vec![0.0],
                classical: None,
            });
        }
        let rotor = Rotor::of_moments(node.moments, node.linear)?;
        let log_partition = rotor.log_partition(rotation)?;
        let power = rotor.classical_power(rotation);
        Ok(Self {
            classical: (power > 0.0).then(|| (exp_certified(log_partition(1.0)), power)),
            levels: match rotation {
                Rotation::Momentum(momentum) => rotor.levels(momentum)?,
                Rotation::Without | Rotation::Whole => vec![0.0],
            },
            log_partition: Box::new(log_partition),
        })
    }
}

/// `exp(log - beta energy)` with the logarithm of a [`ThermalNode::log_factor`].
#[derive(Clone, Copy)]
struct Exponential {
    energy: f64,
    log: f64,
    log_factor: Option<f64>,
    /// Of `log`, without the integral over the time.
    error: f64,
    /// What [`SharpLevel`] has as the errors of its energy, in atomic units, and of its weight.
    errors: [Option<f64>; 2],
}

/// `N(E) / (2 pi)` of a part.
#[derive(Clone, Copy, Default)]
pub(super) struct CountedPart {
    pub leading: f64,
    /// With the integral over the time.
    pub whole: f64,
    /// Of `leading`.
    pub error: f64,
}

impl CountedPart {
    fn new(log: f64, log_factor: f64, error: f64) -> Self {
        let leading = exp_certified(log - log_factor);
        Self {
            leading,
            whole: exp_certified(log),
            error: leading * (error + log_factor.abs()),
        }
    }

    /// The sum with `count` others.
    pub fn plus(self, count: f64, other: Self) -> Self {
        Self {
            leading: self.leading + count * other.leading,
            whole: self.whole + count * other.whole,
            error: self.error + count * other.error,
        }
    }
}

/// `F` without its lowest level at temperatures from the coldest one on.
struct Rest {
    /// Step of the coldest temperature.
    end: i32,
    beta: f64,
    /// Temperatures from the coldest one to the first with a smooth part. Colder, the error of the
    /// instanton can make the rest fall below the lowest level or have no spread of the energy.
    start: f64,
    logs: Vec<f64>,
    log_factors: Vec<f64>,
    /// Of `logs`.
    errors: Vec<f64>,
}

/// The smooth part at one temperature.
#[derive(Clone, Copy)]
struct Smooth {
    energy: f64,
    /// `ln(N / (2 pi))`, with the integral over the time.
    log: f64,
    beta: f64,
    /// Estimated size of what steepest descent leaves out of `log`.
    remainder: f64,
}

impl Rest {
    fn ln_beta(&self, place: f64) -> f64 {
        ln_certified(self.beta) - STEP * place
    }

    /// Steepest descent at `place` temperatures from the coldest one, from a polynomial in
    /// `ln beta` through [`WINDOW`] of the first `count` temperatures.
    fn at(&self, segment: usize, place: f64, count: usize) -> Option<Smooth> {
        let from = segment.saturating_sub(2).min(count - WINDOW);
        let beta = |index: usize| exp_certified(self.ln_beta(index as f64));
        let logs = &self.logs[from..from + WINDOW];
        // In the cold the logarithm is almost linear in `beta`, which is no polynomial in `ln beta`.
        let lowest = (logs[1] - logs[0]) / (beta(from) - beta(from + 1));
        let values: Vec<f64> = (logs.iter().enumerate())
            .map(|(k, log)| log + lowest * beta(from + k))
            .collect();
        let slopes = derivatives(&values, place - from as f64);
        let [value, d1, d2, d3, d4] =
            [0, 1, 2, 3, 4].map(|order| slopes[order] / (-STEP).powi(order as i32));
        let beta = exp_certified(self.ln_beta(place));
        // Powers of beta times the derivatives by beta.
        let second = d2 - d1;
        let third = d3 - 3.0 * d2 + 2.0 * d1;
        let fourth = d4 - 6.0 * d3 + 11.0 * d2 - 6.0 * d1;
        if !(second.is_finite() && second > 0.0) {
            return None;
        }
        let next_order =
            fourth / (8.0 * second * second) - 5.0 * third * third / (24.0 * second.powi(3));
        Some(Smooth {
            energy: lowest - d1 / beta,
            log: value - d1 + ln_certified(beta) - 0.5 * ln_certified(2.0 * PI * second)
                + next_order.min(0.0),
            beta,
            remainder: next_order.max(0.0) + next_order * next_order,
        })
    }

    fn log_factor(&self, beta: f64) -> f64 {
        let place = (ln_certified(self.beta) - ln_certified(beta)) / STEP;
        let last = self.log_factors.len() - 1;
        let place = place.clamp(0.0, last as f64);
        let below = (place.floor() as usize).min(last - 1);
        let part = place - below as f64;
        (1.0 - part) * self.log_factors[below] + part * self.log_factors[below + 1]
    }

    /// Starts with the first temperature from which on the energy rises with every hotter one and is
    /// above `lowest`.
    fn begin(mut self, lowest: f64) -> Result<Self, String> {
        let mut start = None;
        let mut above = f64::INFINITY;
        for k in (0..(NODES - 1) * VALUES).rev() {
            let place = k as f64 / VALUES as f64;
            match self.at(k / VALUES, place, NODES) {
                Some(smooth) if smooth.energy > lowest && smooth.energy < above => {
                    above = smooth.energy;
                    start = Some(place);
                }
                _ => break,
            }
        }
        self.start = start
            .filter(|start| *start <= (NODES - 1) as f64 / 2.0)
            .ok_or("the rate above its lowest level has no smooth part")?;
        Ok(self)
    }

    fn points(&self) -> Vec<Smooth> {
        ((self.start * VALUES as f64) as usize..(NODES - 1) * VALUES)
            .filter_map(|k| self.at(k / VALUES, k as f64 / VALUES as f64, NODES))
            .collect()
    }

    /// Logarithm of the integral of the smooth part times `exp(-beta E)`, from the first [`NODES`]
    /// temperatures.
    fn log_integral(&self, beta: f64) -> f64 {
        let points = self.points();
        let log = |point: &Smooth| point.log - beta * point.energy;
        let largest = points.iter().map(log).fold(f64::NEG_INFINITY, f64::max);
        let parts: Vec<f64> = (points.windows(2))
            .map(|pair| {
                let sum: f64 = pair
                    .iter()
                    .map(|one| exp_certified(log(one) - largest))
                    .sum();
                0.5 * sum * (pair[1].energy - pair[0].energy)
            })
            .collect();
        largest + ln_certified(exact_sum_f64(&parts))
    }
}

/// The polynomial through `values` at `0, 1, 2, ..` and its first four derivatives at `at`.
fn derivatives(values: &[f64], at: f64) -> [f64; 5] {
    let mut differences = values.to_vec();
    for order in 1..values.len() {
        for k in (order..values.len()).rev() {
            differences[k] = (differences[k] - differences[k - 1]) / order as f64;
        }
    }
    // Horner's rule of the Newton form, for the Taylor coefficients at `at`.
    let mut taylor = [0.0; 5];
    for (k, difference) in differences.iter().enumerate().rev() {
        let step = at - k as f64;
        for order in (1..5).rev() {
            taylor[order] = taylor[order] * step + taylor[order - 1];
        }
        taylor[0] = taylor[0] * step + difference;
    }
    let mut factorial = 1.0;
    for (order, value) in taylor.iter_mut().enumerate().skip(1) {
        factorial *= order as f64;
        *value *= factorial;
    }
    taylor
}

/// How far the levels and the smooth part together are from the thermal rate.
#[derive(Clone, Copy, Debug)]
pub(super) struct Misfit {
    pub kelvin: f64,
    pub log_ratio: f64,
}

/// The rate of one crossing as separate levels and a smooth rest.
pub(super) struct LowestLevels {
    turning: Turning,
    rotation: Rotation,
    levels: Vec<Exponential>,
    /// Whether every sample has its integral over the time.
    whole_time: bool,
    rest: Result<Rest, String>,
    change_of_shape: f64,
    /// The largest one from the coldest temperature to about three times the one where the rest
    /// begins.
    pub misfit: Option<Misfit>,
}

impl LowestLevels {
    pub fn separate(nodes: &mut ThermalNodes<'_>, rotation: Rotation) -> Result<Self, String> {
        let settled = settled(nodes)?;
        let (coldest, energy, change) = (settled.step, settled.energy, settled.change);
        let whole_time = (coldest - 2..=coldest)
            .all(|step| nodes.at(step).is_ok_and(|node| node.log_factor.is_some()));
        let factor = |node: &ThermalNode| node.log_factor.filter(|_| whole_time).unwrap_or(0.0);
        let vibrational = |node: &ThermalNode| node.log + factor(node);
        let cold_beta = nodes.beta(coldest);
        let of_energy = settled.energy_error(nodes.noise_of_zero);
        // An error of the energy from which all paths count is in no weight.
        let without_zero = settled.energy_error(0.0);
        let [colder, cold] = settled.nodes;
        let of_weight = colder.error + without_zero * cold_beta + noise_bar(&[colder.noise]);
        let from_floor = nodes.floor.map_or(0.0, |floor| (energy - floor).abs());
        // The coldest path does not tell a level at this distance from the one found, so the weight
        // is that of both.
        let shift = from_floor * cold_beta;
        let errors = [
            Some(of_energy.max(from_floor)),
            if from_floor <= of_energy {
                Some(of_weight)
            } else {
                Some(of_weight + shift).filter(|_| shift < SETTLED)
            },
        ];
        let lowest = Exponential {
            energy,
            log: vibrational(&colder) + energy * cold_beta,
            log_factor: colder.log_factor.filter(|_| whole_time),
            error: colder.error.max(cold.error) + change,
            errors: errors.map(|error| error.filter(|error| error.is_finite())),
        };
        let turn =
            |node: &ThermalNode| Turning::new(node, rotation).map_err(|error| error.to_string());
        let turning = turn(&colder)?;
        // ln F at a temperature, the logarithm of the factor of the integral over the time, and ln F
        // without the rotation.
        let mut held = lowest.log_factor.unwrap_or(0.0);
        let mut sample = |nodes: &mut ThermalNodes<'_>, step: i32| -> Result<[f64; 4], String> {
            let beta = nodes.beta(step);
            let node = nodes.at(step)?;
            if whole_time {
                held = node.log_factor.unwrap_or(held);
            }
            let still = node.log + held;
            Ok([
                still + (turn(node)?.log_partition)(beta),
                held,
                still,
                node.error,
            ])
        };
        let level = |beta: f64, one: &Exponential| {
            one.log - beta * one.energy + (turning.log_partition)(beta)
        };
        let mut found: Vec<(i32, [f64; 3])> = Vec::new();
        let mut step = coldest - 1;
        let rest = loop {
            let beta = nodes.beta(step);
            if 1.0 / (KB_HARTREE * beta) > HOTTEST {
                break Err(format!(
                    "the rate is not above that of its lowest level at enough temperatures up to {HOTTEST:.0} K"
                ));
            }
            let values = match sample(nodes, step) {
                Ok(values) => values,
                Err(reason) => break Err(reason),
            };
            let above = -expm1_certified(level(beta, &lowest) - values[0]);
            // The inertia of the paths rises slowly with the temperature, which is no level.
            let vibrating = -expm1_certified(lowest.log - beta * lowest.energy - values[2]);
            if above.min(vibrating) > SEPARATE {
                let error = (values[3] + (1.0 - above) * lowest.error) / above;
                found.push((step, [values[0] + ln_certified(above), values[1], error]));
            } else {
                found.clear();
            }
            if found.len() == NODES {
                let end = found[0].0;
                let rest = Rest {
                    end,
                    beta: nodes.beta(end),
                    start: 0.0,
                    logs: found.iter().map(|(_, [log, ..])| *log).collect(),
                    log_factors: found.iter().map(|(_, [_, factor, _])| *factor).collect(),
                    errors: found.iter().map(|(_, [.., error])| *error).collect(),
                };
                break rest.begin(lowest.energy);
            }
            step -= 1;
        };
        let mut levels = vec![lowest];
        let mut misfit = None;
        if let Ok(rest) = &rest {
            // The part of F that the levels and the smooth part do not have.
            let mut missing = |nodes: &mut ThermalNodes<'_>, step: i32, levels: &[Exponential]| {
                let beta = nodes.beta(step);
                let [whole, ..] = sample(nodes, step)?;
                let parts = levels.iter().map(|one| level(beta, one));
                let parts = parts.chain([rest.log_integral(beta)]);
                let sum: f64 = parts.map(|log| exp_certified(log - whole)).sum();
                Ok::<_, String>((beta, whole, 1.0 - sum))
            };
            let (mut colder, mut hotter) = (rest.end + 1, rest.end - 1);
            let mut one = missing(nodes, colder, &levels)?;
            if one.2 < NO_PART {
                (colder, hotter) = (rest.end, rest.end - 2);
                one = missing(nodes, colder, &levels)?;
            }
            let other = missing(nodes, hotter, &levels)?;
            if one.2 > NO_PART && other.2 > NO_PART {
                let [one, other] = [one, other].map(|(beta, whole, part)| {
                    (
                        beta,
                        whole + ln_certified(part) - (turning.log_partition)(beta),
                    )
                });
                let energy = (other.1 - one.1) / (one.0 - other.0);
                if energy > lowest.energy {
                    levels.push(Exponential {
                        energy,
                        log: one.1 + energy * one.0,
                        log_factor: whole_time.then(|| rest.log_factors[0]),
                        // It stands for a part of several levels.
                        error: 1.0,
                        errors: [None; 2],
                    });
                }
            }
            for step in rest.end - 3..=coldest {
                let (beta, _, part) = missing(nodes, step, &levels)?;
                let log_ratio = ln_certified((1.0 - part).max(f64::MIN_POSITIVE));
                if misfit.is_none_or(|largest: Misfit| log_ratio.abs() > largest.log_ratio.abs()) {
                    misfit = Some(Misfit {
                        kelvin: 1.0 / (KB_HARTREE * beta),
                        log_ratio,
                    });
                }
            }
        }
        Ok(Self {
            turning,
            rotation,
            levels,
            whole_time,
            rest,
            change_of_shape: if rotation == Rotation::Without {
                0.0
            } else {
                colder.change_of_shape.abs()
            },
            misfit,
        })
    }

    /// The separate levels with `count` crossings of this kind. A classical rotation has none, and
    /// its energies are in [`Self::smooth_part`].
    pub fn sharp(&self, count: f64) -> Vec<SharpLevel> {
        if self.turning.classical.is_some() {
            return Vec::new();
        }
        let of_level = |one: &Exponential| {
            let log = one.log - one.log_factor.unwrap_or(0.0);
            let weight = count * 2.0 * PI * exp_certified(log) / KCAL_MOL;
            let (energy, factor) = (one.energy, one.log_factor.map(exp_certified));
            let [of_energy, of_weight] = one.errors;
            (self.turning.levels.iter()).map(move |turning| SharpLevel {
                energy_kcal_mol: (energy + turning) / KCAL_MOL,
                weight_kcal_mol: weight,
                energy_error_kcal_mol: of_energy.map(|error| error / KCAL_MOL),
                ln_weight_error: of_weight,
                time_integral_factor: factor,
            })
        };
        self.levels.iter().flat_map(of_level).collect()
    }

    /// `N(E)` without the separate levels.
    pub fn smooth_part(
        &mut self,
        nodes: &mut ThermalNodes<'_>,
        energy: f64,
    ) -> Result<CountedPart, String> {
        let mut sum = self.rest_at(nodes, energy)?;
        if let Some((scale, power)) = self.turning.classical {
            for one in &self.levels {
                let above = energy - one.energy;
                if above > 0.0 {
                    let density = scale * rgsafemath_core::pow_certified(above, power - 1.0)
                        / libm::tgamma(power);
                    let error = one.error + self.change_of_shape;
                    let part = CountedPart::new(one.log, one.log_factor.unwrap_or(0.0), error);
                    sum = sum.plus(density, part);
                }
            }
        }
        Ok(CountedPart::default().plus(2.0 * PI, sum))
    }

    /// The distance to the lowest level when a classical rotation has so little energy only below
    /// [`COLDEST_PATH`].
    pub fn too_close(&self, energy: f64) -> Option<f64> {
        let (_, power) = self.turning.classical?;
        let above = energy - self.levels[0].energy;
        (0.0..power * KB_HARTREE * COLDEST_PATH)
            .contains(&above)
            .then_some(above)
    }

    /// Whether the numbers of [`Self::smooth_part`] differ by the integral over the time.
    pub fn has_whole_time(&self) -> bool {
        self.whole_time
    }

    fn rest_at(
        &mut self,
        nodes: &mut ThermalNodes<'_>,
        energy: f64,
    ) -> Result<CountedPart, String> {
        let rest = self.rest.as_mut().map_err(|reason| reason.clone())?;
        let no_value = || "the rate has no smooth part at this energy".to_string();
        let mut segment = rest.start as usize;
        if energy
            < rest
                .at(segment, rest.start, NODES)
                .ok_or_else(no_value)?
                .energy
        {
            return Ok(CountedPart::default());
        }
        let count = loop {
            let count = (segment.max(2) - 2 + WINDOW).max(NODES);
            while rest.logs.len() < count {
                let step = rest.end - rest.logs.len() as i32;
                let beta = nodes.beta(step);
                if 1.0 / (KB_HARTREE * beta) > HOTTEST {
                    return Err(format!("the energy needs a path above {HOTTEST:.0} K"));
                }
                let node = nodes.at(step)?;
                let turning =
                    Turning::new(node, self.rotation).map_err(|error| error.to_string())?;
                let node_error = node.error;
                let last = *rest.log_factors.last().ok_or_else(no_value)?;
                let factor = node.log_factor.filter(|_| self.whole_time).unwrap_or(last);
                let whole = node.log + factor + (turning.log_partition)(beta);
                let lowest = &self.levels[0];
                let level = lowest.log - beta * lowest.energy + (self.turning.log_partition)(beta);
                let above = -expm1_certified(level - whole);
                if above <= 0.0 {
                    return Err(no_value());
                }
                rest.logs.push(whole + ln_certified(above));
                rest.errors
                    .push((node_error + (1.0 - above) * lowest.error) / above);
                rest.log_factors.push(factor);
            }
            let hot = rest
                .at(segment, (segment + 1) as f64, count)
                .ok_or_else(no_value)?;
            if energy <= hot.energy {
                break count;
            }
            segment += 1;
        };
        let (mut low, mut high) = (rest.start.max(segment as f64), (segment + 1) as f64);
        for _ in 0..50 {
            let middle = 0.5 * (low + high);
            if rest.at(segment, middle, count).ok_or_else(no_value)?.energy < energy {
                low = middle;
            } else {
                high = middle;
            }
        }
        let found = rest
            .at(segment, 0.5 * (low + high), count)
            .ok_or_else(no_value)?;
        let factor = rest.log_factor(found.beta);
        // At the energy itself, also next to a change of the polynomial.
        let log = found.log + found.beta * (energy - found.energy);
        // Other energies of the run can have added hotter temperatures.
        let of_paths = rest.errors[..count].iter().copied().fold(0.0, f64::max);
        let error = of_paths + found.remainder + self.change_of_shape;
        Ok(CountedPart::new(log, factor, error))
    }
}

/// The first temperatures where the mean energy no longer changes.
struct Settled {
    /// Number of the coldest one.
    step: i32,
    energy: f64,
    /// What colder paths can still change of the energy, over `k_B T` at the temperature before it.
    change: f64,
    /// At the coldest temperature and at the one before it.
    nodes: [ThermalNode; 2],
    betas: [f64; 2],
}

impl Settled {
    /// Error of the energy by the paths, by what colder ones can still change and by the noise, with
    /// this standard deviation of the energy from which all paths count.
    fn energy_error(&self, noise_of_zero: f64) -> f64 {
        let ([colder, cold], [cold_beta, warm_beta]) = (&self.nodes, self.betas);
        let between = cold_beta - warm_beta;
        let of_noise = blue_norm2(&[colder.noise, cold.noise]) / between;
        (colder.error + cold.error) / between
            + self.change / warm_beta
            + noise_bar(&[of_noise, noise_of_zero])
    }
}

/// The search ends where the energy no longer changes, or where the noise of the engine hides the
/// change. The change falls and its noise rises from one temperature to the next, so no colder path
/// would show it again. What is hidden is at most the change with its noise, and not more than the
/// last change that was above the noise.
///
/// The energy can also stand still where it turns, in a dip of the rate. There it can be below the
/// lowest level, and the search goes on to [`FURTHER`] colder temperatures. Without a level there,
/// it ends at the first such place.
fn settled(nodes: &mut ThermalNodes<'_>) -> Result<Settled, String> {
    let mut seen = f64::INFINITY;
    let mut below: Option<Settled> = None;
    for step in nodes.start + 2..=COLDEST {
        if below
            .as_ref()
            .is_some_and(|first| step > first.step + FURTHER)
        {
            break;
        }
        let [a, b, c] = [step - 2, step - 1, step].map(|step| nodes.beta(step));
        let [hot, middle, cold] = [step - 2, step - 1, step].map(|step| nodes.at(step).cloned());
        if [&hot, &middle, &cold].iter().any(|node| node.is_err()) {
            if below.is_some() {
                break;
            }
            // The temperatures before number zero only save time.
            if step < 2 {
                continue;
            }
        }
        let (hot, middle, cold) = (hot?, middle?, cold?);
        let three = [&hot, &middle, &cold];
        let whole_time = three.iter().all(|node| node.log_factor.is_some());
        let log =
            |node: &ThermalNode| node.log + node.log_factor.filter(|_| whole_time).unwrap_or(0.0);
        let energies = [
            (log(&hot) - log(&middle)) / (b - a),
            (log(&middle) - log(&cold)) / (c - b),
        ];
        let errors = three
            .map(|node| node.error)
            .into_iter()
            .filter(|error| error.is_finite());
        let allowed = (SETTLED + errors.sum::<f64>()).min(SETTLED_AT_MOST);
        let change = (energies[0] - energies[1]).abs() * b;
        let noise = noise_bar(&[
            hot.noise * b / (b - a),
            middle.noise * (b / (b - a) + b / (c - b)),
            cold.noise * b / (c - b),
        ]);
        let hidden = noise.is_finite() && change < noise;
        if change < allowed || hidden {
            let noise = if noise.is_finite() { noise } else { 0.0 };
            let found = Settled {
                step,
                energy: energies[1],
                change: change.max(seen.min(change + noise)),
                nodes: [cold, middle],
                betas: [c, b],
            };
            let under = nodes.floor.map_or(0.0, |floor| floor - found.energy);
            if under > found.energy_error(nodes.noise_of_zero) {
                below.get_or_insert(found);
                seen = f64::INFINITY;
            } else {
                return Ok(found);
            }
        } else {
            seen = change;
        }
    }
    if let Some(first) = below {
        return Ok(first);
    }
    let kelvin = 1.0 / (KB_HARTREE * nodes.beta(COLDEST));
    Err(format!(
        "the energy of the thermal rate does not settle on one level down to {kelvin:.0} K"
    ))
}

#[cfg(test)]
mod tests {
    use super::super::noise::Signs;
    use super::*;

    #[test]
    fn the_derivatives_are_those_of_the_polynomial() {
        let polynomial = |x: f64| 2.0 - x + 0.5 * x.powi(3) + 0.25 * x.powi(4) - 0.1 * x.powi(5);
        let values: Vec<f64> = (0..6).map(|k| polynomial(k as f64)).collect();
        let x: f64 = 2.3;
        let expected = [
            polynomial(x),
            -1.0 + 1.5 * x * x + x.powi(3) - 0.5 * x.powi(4),
            3.0 * x + 3.0 * x * x - 2.0 * x.powi(3),
            3.0 + 6.0 * x - 6.0 * x * x,
            6.0 - 12.0 * x,
        ];
        for (found, expected) in derivatives(&values, x).iter().zip(expected) {
            assert!((found - expected).abs() < 1e-10, "{found} {expected}");
        }
    }

    const LEVEL: f64 = 0.004;
    const WEIGHT: f64 = 1e-6;
    const QUANTA: [f64; 3] = [0.004, 0.005, 0.007];

    /// Levels of three vibrations, the lowest one at [`LEVEL`].
    fn ladder(beta: f64) -> f64 {
        let vibrations: f64 = QUANTA
            .iter()
            .map(|quantum| -(-(-beta * quantum).exp()).ln_1p())
            .sum();
        (WEIGHT / (2.0 * PI)).ln() - beta * LEVEL + vibrations
    }

    fn nodes<'a>(log: impl Fn(f64) -> f64 + 'a) -> ThermalNodes<'a> {
        ThermalNodes::new(QUANTA[0], move |beta| {
            Ok(ThermalNode {
                log: log(beta),
                log_factor: None,
                error: 1e-6,
                noise: 0.0,
                moments: [0.0; 3],
                linear: false,
                change_of_shape: 0.0,
            })
        })
    }

    #[test]
    fn the_level_and_the_smooth_rest_have_the_whole_rate_of_a_ladder() {
        let mut nodes = nodes(ladder);
        let mut apart = LowestLevels::separate(&mut nodes, Rotation::Without).unwrap();
        let levels = apart.sharp(1.0);
        assert!((levels[0].energy_kcal_mol * KCAL_MOL / LEVEL - 1.0).abs() < 1e-3);
        assert!((levels[0].weight_kcal_mol * KCAL_MOL / WEIGHT - 1.0).abs() < 1e-2);
        assert!(nodes.solved.len() <= 14, "{}", nodes.solved.len());
        let step = 1e-4;
        let smooth: Vec<(f64, f64)> = (0..600)
            .map(|k| LEVEL + step * k as f64)
            .map(|energy| (energy, apart.smooth_part(&mut nodes, energy).unwrap().whole))
            .collect();
        for kelvin in [100.0, 200.0, 400.0, 800.0, 1_500.0] {
            let beta = 1.0 / (KB_HARTREE * kelvin);
            let sharp = levels.iter().map(|level| {
                level.weight_kcal_mol * KCAL_MOL * (-beta * level.energy_kcal_mol * KCAL_MOL).exp()
            });
            let rest = smooth
                .iter()
                .map(|(energy, part)| part * step * (-beta * energy).exp());
            let sum = sharp.chain(rest).sum::<f64>() / (2.0 * PI);
            let ratio = sum / ladder(beta).exp();
            assert!((ratio - 1.0).abs() < 0.05, "{kelvin} K: {ratio}");
        }
    }

    #[test]
    fn the_error_does_not_depend_on_the_energies_before_it() {
        let errors = |energies: [f64; 2]| {
            let mut nodes = ThermalNodes::new(QUANTA[0], |beta| {
                Ok(ThermalNode {
                    log: ladder(beta),
                    log_factor: None,
                    error: 1e-3 / (beta * QUANTA[0]).powi(2),
                    noise: 0.0,
                    moments: [0.0; 3],
                    linear: false,
                    change_of_shape: 0.0,
                })
            });
            let mut apart = LowestLevels::separate(&mut nodes, Rotation::Without).unwrap();
            energies.map(|energy| apart.smooth_part(&mut nodes, energy).unwrap().error)
        };
        let (low, high) = (LEVEL + 0.01, LEVEL + 0.06);
        let [first, hot] = errors([low, high]);
        let [hot_first, second] = errors([high, low]);
        assert_eq!((first, hot), (second, hot_first));
    }

    #[test]
    fn only_a_level_that_turns_can_be_too_close_for_a_path() {
        let kelvin = |above: f64| LEVEL + 1.5 * KB_HARTREE * above;
        for (rotation, close) in [(Rotation::Whole, true), (Rotation::Without, false)] {
            let mut nodes = ThermalNodes::new(QUANTA[0], |beta| {
                Ok(ThermalNode {
                    log: WEIGHT.ln() - beta * LEVEL,
                    log_factor: None,
                    error: 1e-6,
                    noise: 0.0,
                    moments: [2e4, 3e4, 4e4],
                    linear: false,
                    change_of_shape: 0.0,
                })
            });
            let apart = LowestLevels::separate(&mut nodes, rotation).unwrap();
            assert_eq!(apart.too_close(kelvin(0.9)).is_some(), close);
            assert_eq!(apart.too_close(kelvin(1.1)), None);
        }
    }

    /// A soft vibration of the state in which the path does not rest is in no level.
    #[test]
    fn a_search_that_starts_hotter_finds_the_same_level_with_fewer_paths() {
        let soft = 1e-3 * QUANTA[0];
        let search = |stiffer: f64, log: &dyn Fn(f64) -> f64| {
            let node = nodes(log);
            let mut nodes = ThermalNodes {
                first: FIRST_QUANTA / soft,
                ..node
            }
            .starting_from(stiffer);
            let levels = LowestLevels::separate(&mut nodes, Rotation::Without)
                .unwrap()
                .sharp(1.0);
            let coldest = *nodes.solved.last_key_value().unwrap().0;
            (levels[0].clone(), coldest, nodes.solved.len())
        };
        let (cold, last, all) = search(soft, &ladder);
        let (hot, hotter, fewer) = search(QUANTA[0], &ladder);
        assert_eq!((last, hotter), (2, -15));
        assert!(fewer + 15 <= all, "{fewer} {all}");
        assert!((hot.energy_kcal_mol - cold.energy_kcal_mol).abs() < 1e-3);
        assert!((hot.weight_kcal_mol / cold.weight_kcal_mol - 1.0).abs() < 1e-2);

        // The soft vibration separates the levels after all.
        let soft_ladder = |beta: f64| ladder(beta) - (-(-beta * soft).exp()).ln_1p();
        let from_soft = search(soft, &soft_ladder);
        let from_stiff = search(QUANTA[0], &soft_ladder);
        assert_eq!(from_soft.0.energy_kcal_mol, from_stiff.0.energy_kcal_mol);
        assert_eq!(from_soft.0.weight_kcal_mol, from_stiff.0.weight_kcal_mol);
    }

    /// The noise of a path grows with the inverse temperature. A soft vibration still moves the energy
    /// where the noise begins to hide it, and more noise hides more.
    #[test]
    fn the_search_ends_in_the_noise_and_the_errors_hold_the_level() {
        let search = |softest: f64, size: f64, seed: u64| {
            let mut signs = Signs::new(seed);
            let mut nodes = ThermalNodes::new(softest, |beta| {
                let soft = -(-(-beta * softest).exp()).ln_1p();
                Ok(ThermalNode {
                    log: ladder(beta) + soft + size * beta * signs.normal(),
                    log_factor: None,
                    error: 0.0,
                    noise: size * beta,
                    moments: [0.0; 3],
                    linear: false,
                    change_of_shape: 0.0,
                })
            });
            let levels = LowestLevels::separate(&mut nodes, Rotation::Without)
                .unwrap()
                .sharp(1.0);
            (levels[0], *nodes.solved.last_key_value().unwrap().0)
        };
        for softest in [0.2, 0.5, 0.9].map(|part| part * QUANTA[0]) {
            let (_, last) = search(softest, 0.0, 0);
            for size in [1e-6, 1e-5, 1e-4] {
                for seed in 1..=1000 {
                    let (level, coldest) = search(softest, size, seed);
                    assert!(coldest <= last + 1, "{softest} {size}: {coldest} {last}");
                    let miss = (level.energy_kcal_mol - LEVEL / KCAL_MOL).abs();
                    let bar = level.energy_error_kcal_mol.unwrap();
                    assert!(miss < bar, "{softest} {size}: {miss} {bar}");
                    let miss = ln_certified(level.weight_kcal_mol * KCAL_MOL / WEIGHT).abs();
                    let bar = level.ln_weight_error.unwrap();
                    assert!(miss < bar, "{softest} {size}: {miss} {bar}");
                }
            }
        }
    }

    /// A lower level with a small weight shows only in the cold, and the search can end before.
    #[test]
    fn the_error_reaches_a_lower_level_that_the_search_did_not_find() {
        let [mut missed, mut refused] = [0, 0];
        for depth in [2e-4, 1e-3, 3e-3] {
            for part in [1e-1, 1e-3, 1e-6] {
                for size in [0.0, 1e-6, 1e-5] {
                    let mut signs = Signs::new(1);
                    let lower = LEVEL - depth;
                    let mut nodes = ThermalNodes::new(QUANTA[0], |beta| {
                        let log = ladder(beta);
                        let weak = (part * WEIGHT / (2.0 * PI)).ln() - beta * lower;
                        Ok(ThermalNode {
                            log: log + (weak - log).exp().ln_1p() + size * beta * signs.normal(),
                            log_factor: None,
                            error: 0.0,
                            noise: size * beta,
                            moments: [0.0; 3],
                            linear: false,
                            change_of_shape: 0.0,
                        })
                    })
                    .with_floor(lower);
                    let levels = match LowestLevels::separate(&mut nodes, Rotation::Without) {
                        Ok(levels) => levels,
                        Err(reason) => {
                            assert!(reason.contains("does not settle"), "{reason}");
                            refused += 1;
                            continue;
                        }
                    };
                    let level = levels.sharp(1.0)[0];
                    let miss = (level.energy_kcal_mol - lower / KCAL_MOL).abs();
                    let bar_of_energy = level.energy_error_kcal_mol.unwrap();
                    assert!(miss <= bar_of_energy, "{depth} {part} {size}: {miss}");
                    if let Some(bar) = level.ln_weight_error {
                        let both = if depth / KCAL_MOL < bar_of_energy {
                            1.0
                        } else {
                            0.0
                        };
                        let exact = (part + both) * WEIGHT / KCAL_MOL;
                        let miss = ln_certified(level.weight_kcal_mol / exact).abs();
                        assert!(miss < bar, "{depth} {part} {size}: {miss} {bar}");
                    } else {
                        missed += 1;
                    }
                }
            }
        }
        assert!(missed > 0 && missed + refused < 27, "{missed} {refused}");
    }

    #[test]
    fn a_level_below_that_of_a_state_has_an_error_that_reaches_it() {
        let state = LEVEL + 1e-3;
        let mut nodes = nodes(ladder).with_floor(state);
        let levels = LowestLevels::separate(&mut nodes, Rotation::Without).unwrap();
        let level = levels.sharp(1.0)[0];
        let distance = state / KCAL_MOL - level.energy_kcal_mol;
        let error = level.energy_error_kcal_mol.unwrap();
        assert!(
            distance > 0.5 && (error - distance).abs() < 1e-9,
            "{error} {distance}"
        );
        assert_eq!(level.ln_weight_error, None);
        // No colder path has a higher energy, so the first place where it settled stays.
        let mut without_floor = self::nodes(ladder);
        let same = LowestLevels::separate(&mut without_floor, Rotation::Without).unwrap();
        assert_eq!(same.sharp(1.0)[0].energy_kcal_mol, level.energy_kcal_mol);
        let more = nodes.solved.len() - without_floor.solved.len();
        assert_eq!(more, FURTHER as usize);
    }

    /// The rate can have a dip in which its energy turns below the lowest level. Two pairs of
    /// temperatures around that place have the same energy.
    #[test]
    fn a_search_does_not_end_where_the_energy_turns_below_the_lowest_level() {
        let depth = 1.2e-3;
        let mut turned = 0;
        for part in 0..2000 {
            let place = FIRST_QUANTA / QUANTA[0] * 2f64.powf(1.0 + part as f64 / 4000.0);
            let width = 0.4 * place;
            let log = |beta: f64| {
                WEIGHT.ln() - beta * LEVEL + depth * width * ((beta - place) / width).tanh()
            };
            let mut without_floor = nodes(log);
            let first = settled(&mut without_floor).unwrap();
            turned += usize::from(LEVEL - first.energy > 0.5 * depth);
            let mut nodes = nodes(log).with_floor(LEVEL);
            let found = settled(&mut nodes).unwrap();
            let miss = (found.energy - LEVEL).abs();
            assert!(miss <= found.energy_error(0.0), "{part}: {miss}");
            assert!(found.step <= first.step + FURTHER);
        }
        assert!(turned > 0);
    }

    /// The levels at a minimum and those from the paths differ by the rounding of an engine.
    #[test]
    fn a_level_next_to_that_of_a_state_keeps_the_error_of_its_weight() {
        let mut nodes = nodes(ladder).with_floor(LEVEL + 1e-8);
        let levels = LowestLevels::separate(&mut nodes, Rotation::Without).unwrap();
        let level = levels.sharp(1.0)[0];
        let miss = (level.energy_kcal_mol - LEVEL / KCAL_MOL).abs();
        assert!(miss < level.energy_error_kcal_mol.unwrap(), "{level:?}");
        let miss = ln_certified(level.weight_kcal_mol * KCAL_MOL / WEIGHT).abs();
        let error = level.ln_weight_error.unwrap();
        assert!(miss < error && error < 2e-2, "{miss} {error}");
    }

    #[test]
    fn a_rate_without_a_lowest_level_is_refused() {
        let mut nodes = nodes(|beta| -beta.ln());
        let reason = LowestLevels::separate(&mut nodes, Rotation::Without)
            .err()
            .unwrap();
        assert!(reason.contains("does not settle"), "{reason}");
    }
}
