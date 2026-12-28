//! `N(E)` of a molecule of two atoms from the overlap of two wave functions along the bond.
//!
//! Above the crossing the bond passes it on the way out and on the way back, and both passages
//! interfere. One instanton has only their mean. With one vibration the golden rule is
//! ```text
//! N(E) = V^2 a(E)^2,    a = 2 pi int dq psi_R(q) psi_P(q),
//! ```
//! where both functions are normalised per energy, and the semiclassical functions are close to
//! the exact ones in all of space:
//! - The reactant has the function of the oscillator with the same number of nodes, at the place
//!   where the oscillator has the same action from the turning point.
//! - The product has the Airy function, at the place with the same action from its turning point.
//!
//! The overlap contains every place where the surfaces cross or come close, and the zeros of the
//! rate. It exists at the levels of the reactant only, where the action between both turning
//! points is `(n + 1/2) pi`. Between two levels the amplitude of the one crossing,
//! ```text
//! a_1 = m sqrt(2 pi) z^(1/4) Ai(-z),    m^2 = 4 pi / (v |F_R - F_P|),    4/3 z^(3/2) = A,
//! ```
//! is taken at the energy itself, and `a - a_1` from a straight line between the two levels. `A`
//! is the action between both passages, and `m` the amplitude of the mean.
//!
//! Lengths are mass-weighted. They and the energies count in the units of the oscillator with the
//! frequency of the reactant.

pub(super) mod level_rates;

use std::cell::OnceCell;
use std::f64::consts::{FRAC_PI_2, PI};

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::crossed_lines::airy;
use crate::quad::{gauss_legendre_rule, QuadratureRule};

/// Distance of two samples of the surfaces.
const STEP: f64 = 0.15;
/// Largest number of samples in one direction from the crossing.
const MOST_SAMPLES: usize = 400;
/// The samples end where the function of the reactant has decayed by `exp(-DECAY)`.
const DECAY: f64 = 16.0;
/// Decay up to which they go on for the turning point of the product.
const FAR: f64 = 60.0;
/// Decay without which too much of the overlap is cut off.
const LEAST_DECAY: f64 = 12.0;
/// Shortest bond of a sample, over the one at the crossing.
const SHORTEST: f64 = 0.2;
/// The levels next to the energy are at most this far from it.
const NEXT_LEVEL: [f64; 2] = [1.1, 1.3];
/// Places of the overlap for each sample.
const PLACES: usize = 8;
/// Points of an action.
const ACTION_POINTS: usize = 32;
/// The part of the oscillation around a turning point where the ratio of two momenta that vanish
/// there is interpolated.
const TURNING: f64 = 0.06;
/// Error of the amplitude, over that of the mean.
const AMPLITUDE_ERROR: f64 = 0.008;
/// Error of a line between two levels, over the correction that it is for.
const LINE_ERROR: f64 = 1.5;
/// Rounding of the overlap.
const ROUNDING: f64 = 1e-12;
/// Next to a zero of the rate the amplitude is smaller than its error times this.
const ZERO: f64 = 1.05;
/// The error of a rate next to a zero goes down to the error of the amplitude over this. A rate
/// of exactly zero has no logarithm.
const FLOOR: f64 = 20.0;
/// `z` below which the overlap is smaller than what its cut ends leave.
const DEEP: f64 = -8.0;
/// The same for a sum over the rotation, where a turning bond is deeper.
const DEEP_TURNING: f64 = -7.0;
/// Farther from a level than this, in spacings of the levels, an energy is between two of them.
const AT_A_LEVEL: f64 = 0.01;
/// Largest number of nodes. The function of the oscillator underflows far above it.
const MOST_NODES: usize = 500;
/// Distance of the energy to the crossing below which that distance is taken for the limit.
const AT_THE_CROSSING: f64 = 1e-5;
/// Step of a numerical derivative, in quanta of the vibration or over the largest rotation.
const DIFFERENCE: f64 = 1e-3;
const BISECTIONS: usize = 60;
/// `Ai` is below 1e-48 above the start of its grid.
const AIRY_START: f64 = 30.0;
const AIRY_STEP: f64 = 0.25;
const AIRY_TERMS: usize = 24;

/// `ln` of the largest ratio of the mean to a rate next to a zero, for a row that has only the
/// mean.
pub(super) fn unknown_interference() -> f64 {
    2.0 * ln_certified(FLOOR)
}

/// Energy and slope at samples of the same distance, with cubic polynomials between them.
struct Curve {
    start: f64,
    step: f64,
    values: Vec<f64>,
    slopes: Vec<f64>,
}

impl Curve {
    fn end(&self) -> f64 {
        self.start + (self.values.len() - 1) as f64 * self.step
    }

    fn place(&self, q: f64) -> (usize, f64) {
        let t = (q - self.start) / self.step;
        let i = (t.max(0.0) as usize).min(self.values.len() - 2);
        (i, t - i as f64)
    }

    /// Coefficients of the polynomial after the sample `i`.
    fn polynomial(&self, i: usize) -> [f64; 4] {
        let (a, b) = (self.values[i], self.values[i + 1]);
        let (c, d) = (self.slopes[i] * self.step, self.slopes[i + 1] * self.step);
        [a, c, 3.0 * (b - a) - 2.0 * c - d, 2.0 * (a - b) + c + d]
    }

    fn value(&self, q: f64) -> f64 {
        let (i, t) = self.place(q);
        let [a, b, c, d] = self.polynomial(i);
        a + t * (b + t * (c + t * d))
    }

    fn slope(&self, q: f64) -> f64 {
        let (i, t) = self.place(q);
        let [_, b, c, d] = self.polynomial(i);
        (b + t * (2.0 * c + 3.0 * t * d)) / self.step
    }

    /// The places where the curve has this energy, from the left.
    fn turning_points(&self, energy: f64) -> Vec<f64> {
        let below = |i: usize| self.values[i] < energy;
        (1..self.values.len())
            .filter(|i| below(i - 1) != below(*i))
            .map(|i| {
                let left = self.start + (i - 1) as f64 * self.step;
                bisect(left, left + self.step, |q| {
                    (self.value(q) < energy) == below(i - 1)
                })
            })
            .collect()
    }

    fn every_second(&self) -> Self {
        let half = |all: &[f64]| all.iter().step_by(2).copied().collect();
        Self {
            start: self.start,
            step: 2.0 * self.step,
            values: half(&self.values),
            slopes: half(&self.slopes),
        }
    }

    /// The curve with an energy and its slope added.
    fn raised(&self, by: impl Fn(f64) -> [f64; 2]) -> Self {
        let extra: Vec<[f64; 2]> = (0..self.values.len())
            .map(|i| by(self.start + i as f64 * self.step))
            .collect();
        let add = |all: &[f64], part: usize| {
            let pairs = all.iter().zip(&extra);
            pairs.map(|(value, more)| value + more[part]).collect()
        };
        Self {
            start: self.start,
            step: self.step,
            values: add(&self.values, 0),
            slopes: add(&self.slopes, 1),
        }
    }
}

/// The end of the part next to `from` where `holds` is true.
fn bisect(mut from: f64, mut to: f64, holds: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..BISECTIONS {
        let middle = 0.5 * (from + to);
        if holds(middle) {
            from = middle;
        } else {
            to = middle;
        }
    }
    0.5 * (from + to)
}

/// Both states along the bond, from the crossing at zero.
pub(super) struct BondStates {
    curves: [Curve; 2],
    /// Quantum of the reactant.
    omega: f64,
    /// Highest energy at which the function of the reactant has decayed at both ends.
    highest: f64,
    /// Square root of the moment of inertia at the crossing, and its change with the distance.
    turning: [f64; 2],
    /// Of the states between and behind `curves`, for the rates of the levels.
    samples: Option<level_rates::RateSamples>,
    /// The states on the steps of these rates, with all samples and with half of them.
    steps: OnceCell<[level_rates::Steps; 2]>,
}

/// `ln N(E)` for a coupling of one, with its error.
pub(super) struct Probability {
    pub log: f64,
    pub error: f64,
    /// Whether the rate is so close to a zero that only its size is known.
    pub vanishes: bool,
    /// The levels of the reactant around the energy that the rate is interpolated between.
    pub between: Option<[Level; 2]>,
}

/// A level of the reactant, with its energy from the minimum.
#[derive(Clone, Copy, Debug)]
pub(super) struct Level {
    pub number: usize,
    pub energy: f64,
}

/// A level of the reactant, and `ln(N(E) / rho(E))` at it for a coupling of one. This is `2 pi`
/// times the rate of the level, with the error of `ln N(E)` as the second value. `None` where the
/// wave functions do not give it.
#[derive(Clone, Copy)]
pub(super) struct LevelWeight {
    pub level: Level,
    pub log: Option<(f64, f64)>,
}

/// The amplitude at one energy.
struct Amplitude {
    value: f64,
    /// The amplitude that errors count in: that of the mean, or a smaller one where the bond does
    /// not swing yet.
    unit: f64,
    z: f64,
    /// Error without that of the samples.
    error: f64,
    between: Option<[Level; 2]>,
}

/// One crossing in the way of an Airy function.
struct Passage {
    amplitude: f64,
    mean: f64,
    z: f64,
    /// Whether both slopes have the same sign.
    turns_back: bool,
}

/// The two surfaces at the energy `E` of a level.
struct AtLevel {
    /// `a - a_1`.
    correction: f64,
    /// Sum of the sizes of all parts of the overlap.
    size: f64,
    level: Level,
}

impl BondStates {
    /// Samples of both states. `state` gives the energies and their slopes at a distance from the
    /// crossing, or `None` where there are none. `turning` has the square root of the moment of
    /// inertia at the crossing and its change with the distance, and `lowest` is the lowest energy
    /// that is asked for.
    pub fn new(
        state: &mut dyn FnMut(f64) -> Option<[[f64; 2]; 2]>,
        omega: f64,
        energy: f64,
        lowest: f64,
        turning: [f64; 2],
    ) -> Option<Self> {
        let root = omega.sqrt();
        let mut at = |q: f64| -> Option<[[f64; 2]; 2]> {
            let there =
                state(q / root)?.map(|[value, slope]| [value / omega, slope / (omega * root)]);
            there
                .as_flattened()
                .iter()
                .all(|x| x.is_finite())
                .then_some(there)
        };
        let crossing = at(0.0)?;
        let [bottom, top] = NEXT_LEVEL;
        let (low, high) = (lowest / omega - bottom, energy / omega + top);
        let mut directions = [Vec::new(), Vec::new()];
        for (samples, sign) in directions.iter_mut().zip([-1.0, 1.0]) {
            let mut turns = {
                let uphill = crossing[1][1] * sign > 0.0;
                let energy = crossing[0][0];
                [uphill && high > energy, !uphill && low < energy]
            };
            let mut decay = 0.0;
            while samples.len() < MOST_SAMPLES {
                let q = sign * STEP * (samples.len() + 1) as f64;
                let inside = turning[0] + turning[1] * q / root > SHORTEST * turning[0];
                let Some(here) = inside.then(|| at(q)).flatten() else {
                    break;
                };
                samples.push(here);
                let [[reactant, slope], [product, product_slope]] = here;
                let above = (reactant - high).max(0.0);
                decay = if above > 0.0 {
                    decay + (2.0 * above).sqrt() * STEP
                } else {
                    0.0
                };
                // A product that turns around before has no turning point there.
                let rises = product_slope * sign > 0.0;
                turns = [
                    turns[0] && rises && product <= high,
                    turns[1] && !rises && product >= low,
                ];
                let behind_the_well = slope * sign > 0.0;
                if behind_the_well && (decay > DECAY && turns == [false; 2] || decay > FAR) {
                    break;
                }
            }
            if decay < LEAST_DECAY {
                return None;
            }
            // Every second sample has both ends.
            if samples.len() % 2 == 1 {
                samples.pop();
            }
        }
        let [left, right] = directions;
        let start = -STEP * left.len() as f64;
        let all: Vec<[[f64; 2]; 2]> = (left.into_iter().rev())
            .chain([crossing])
            .chain(right)
            .collect();
        let curve = |state: usize| Curve {
            start,
            step: STEP,
            values: all.iter().map(|sample| sample[state][0]).collect(),
            slopes: all.iter().map(|sample| sample[state][1]).collect(),
        };
        Some(Self {
            curves: [curve(0), curve(1)],
            omega,
            highest: high,
            turning,
            samples: None,
            steps: OnceCell::new(),
        })
    }

    /// `N(E)` with the square of the angular momentum `square`. `loose` is an error of `ln N(E)`
    /// for the mean from elsewhere. `None` where there is no overlap to take, which below the
    /// crossing can also mean that it is too small.
    pub fn probability(&self, energy: f64, square: f64, loose: f64) -> Option<Probability> {
        let rules = Rules::new()?;
        let (amplitude, error) =
            self.turned(square)
                .amplitude(energy / self.omega, loose, &rules)?;
        let size = amplitude.value.abs();
        let scale = -2.0 * ln_certified(self.omega);
        let energies = |level: Level| Level {
            energy: level.energy * self.omega,
            ..level
        };
        let between = amplitude.between.map(|levels| levels.map(energies));
        if size > ZERO * error {
            return Some(Probability {
                log: 2.0 * ln_certified(size) + scale,
                error: 2.0 * ln_certified(size / (size - error)),
                vanishes: false,
                between,
            });
        }
        let mean = size * size + error * error / 3.0;
        (amplitude.z > 0.0).then(|| Probability {
            log: ln_certified(mean) + scale,
            error: ln_certified(mean * (FLOOR / error).powi(2)),
            vanishes: true,
            between,
        })
    }

    /// The highest energy for which the samples are far enough.
    pub fn highest(&self) -> f64 {
        self.highest * self.omega
    }

    /// The levels with the square of the angular momentum `square`, from the lowest one to the
    /// highest one whose wave function ends within the samples. The samples are the same for every
    /// angular momentum. `loose` is as in [`Self::probability`].
    pub fn levels(&self, square: f64, loose: f64) -> Option<Vec<LevelWeight>> {
        let rules = Rules::new()?;
        let turned = self.turned(square);
        let weight = |level: Level| {
            let ends = [-DIFFERENCE, DIFFERENCE].map(|step| level.energy + step);
            let [below, above] = ends.map(|energy| turned.number(energy, &rules));
            let density = (above? - below?) / (2.0 * DIFFERENCE * self.omega);
            let found = self.probability(level.energy * self.omega, square, loose)?;
            Some((found.log - ln_certified(density), found.error))
        };
        let levels = (0..MOST_NODES)
            .map_while(|number| turned.level(number, &rules))
            .take_while(|level| level.energy <= self.highest)
            .map(|level| LevelWeight {
                level: Level {
                    energy: level.energy * self.omega,
                    ..level
                },
                log: weight(level),
            });
        Some(levels.collect())
    }

    /// `N(E)` summed over all angular momenta. With a classical rotation each vibrational level
    /// has the energy at one angular momentum `J_n`, and
    /// ```text
    /// N(E) = rho sum_n N(E, J_n) w_n / sum_n rho_n w_n,    1 / w_n = |dn / d(J^2)|,
    /// ```
    /// where `rho_n = dn/dE` at `J_n`, and `rho` is its integral over all `J^2`. This is the mean
    /// rate of these levels times the smooth density.
    pub fn turning_probability(&self, energy: f64, loose: f64) -> Option<Probability> {
        let rules = Rules::new()?;
        let energy = energy / self.omega;
        let still = self.turned(0.0);
        if still.passage(energy, &rules)?.z < DEEP_TURNING {
            return None;
        }
        let number = |square: f64, energy: f64| self.turned(square).number(energy, &rules);
        let highest = number(0.0, energy)?;
        let scale = energy * self.omega * self.turning[0].powi(2);
        let mut sums = [const { Vec::new() }; 4];
        for level in 0..=highest.max(-1.0).floor() as i64 {
            let level = level as f64;
            let below = |square: f64| number(square, energy).is_some_and(|at| at > level);
            let mut most = scale;
            while below(most) {
                most *= 2.0;
            }
            let square = bisect(0.0, most, below);
            let slope = |from: Option<f64>, to: Option<f64>, step: f64| {
                Some((to? - from?) / (2.0 * step)).filter(|slope| *slope > 0.0)
            };
            let step = DIFFERENCE * scale;
            let [slower, faster] =
                [square - step, square + step].map(|square| number(square, energy));
            let change = slope(faster, slower, step)?;
            let [lower, higher] =
                [energy - DIFFERENCE, energy + DIFFERENCE].map(|energy| number(square, energy));
            let density = slope(lower, higher, DIFFERENCE)?;
            sums[3].push(density / change);
            let turned = self.turned(square);
            if turned.passage(energy, &rules).is_some_and(|at| at.z < DEEP) {
                continue;
            }
            let (found, error) = turned.amplitude(energy, loose, &rules)?;
            let size = found.value.abs();
            let ends = [size, (size - error).max(0.0), size + error];
            for (sum, end) in sums.iter_mut().zip(ends) {
                sum.push(end * end / change);
            }
        }
        let [value, low, high, levels] = sums.map(|sum| exact_sum_f64(&sum));
        let smooth = self.classical_density(&still, energy, &rules)?;
        let log = ln_certified(value);
        let low = ln_certified(low).max(log - unknown_interference());
        Some(Probability {
            log: log + ln_certified(smooth / levels) - 2.0 * ln_certified(self.omega),
            error: (ln_certified(high) - log).max(log - low),
            vanishes: false,
            between: None,
        })
        .filter(|found| found.log.is_finite() && found.error.is_finite())
    }

    /// `int d(J^2) dn/dE` of the reactant.
    fn classical_density(&self, still: &Pair, energy: f64, rules: &Rules) -> Option<f64> {
        let [left, right] = still.well(energy)?;
        let middle = 0.5 * (left + right);
        let terms = [left, right].into_iter().flat_map(|end| {
            rules.points.iter().map(move |[place, weight]| {
                let q = end + (middle - end) * place;
                let arm = self.turning[0] + self.turning[1] * q / self.omega.sqrt();
                let momentum = (2.0 * (energy - still.reactant.value(q))).abs().sqrt();
                weight * (middle - end).abs() * momentum * arm * arm
            })
        });
        Some(2.0 * self.omega / PI * exact_sum_f64(&terms.collect::<Vec<_>>()))
    }

    /// Both states with the energy of the rotation.
    fn turned(&self, square: f64) -> Pair {
        let root = self.omega.sqrt();
        let [arm, change] = self.turning;
        let rotation = |q: f64| {
            let arm = arm + change * q / root;
            let energy = 0.5 * square / (arm * arm * self.omega);
            [energy, -2.0 * energy * change / (arm * root)]
        };
        let [reactant, product] = [0, 1].map(|state| self.curves[state].raised(rotation));
        Pair { reactant, product }
    }
}

/// The quadrature of an action.
struct Rules {
    points: Vec<[f64; 2]>,
}

impl Rules {
    /// With the square of the distance from the turning point as the variable an action is
    /// smooth.
    fn new() -> Option<Self> {
        let QuadratureRule { nodes, weights } = gauss_legendre_rule(ACTION_POINTS).ok()?;
        let points = nodes.iter().zip(&weights).map(|(node, weight)| {
            let t = 0.5 * (node + 1.0);
            [t * t, weight * t]
        });
        Some(Self {
            points: points.collect(),
        })
    }

    /// `int |p| dq` between the turning point `from` and `to`.
    fn action(&self, curve: &Curve, energy: f64, from: f64, to: f64) -> f64 {
        let momentum =
            |place: f64| (2.0 * (energy - curve.value(from + (to - from) * place))).abs();
        let terms: Vec<f64> = (self.points.iter())
            .map(|[place, weight]| weight * momentum(*place).sqrt())
            .collect();
        exact_sum_f64(&terms) * (to - from).abs()
    }
}

struct Pair {
    reactant: Curve,
    product: Curve,
}

impl Pair {
    /// The amplitude with its whole error. The samples show their part of it when every second
    /// one is left out.
    fn amplitude(&self, energy: f64, loose: f64, rules: &Rules) -> Option<(Amplitude, f64)> {
        let found = self.on_samples(energy, rules)?;
        let coarse = Self {
            reactant: self.reactant.every_second(),
            product: self.product.every_second(),
        };
        let coarse = coarse.on_samples(energy, rules)?;
        let samples = 2.0 * (found.value - coarse.value).abs();
        let error = found.error + samples + 0.5 * loose * found.unit;
        error.is_finite().then_some((found, error))
    }

    /// Turning points of the reactant at this energy.
    fn well(&self, energy: f64) -> Option<[f64; 2]> {
        let [left, right] = self.reactant.turning_points(energy)[..] else {
            return None;
        };
        (self.reactant.value(0.5 * (left + right)) < energy).then_some([left, right])
    }

    /// Number of the level at this energy, which is no integer between two of them.
    fn number(&self, energy: f64, rules: &Rules) -> Option<f64> {
        let [left, right] = self.well(energy)?;
        let middle = 0.5 * (left + right);
        let halves = [left, right].map(|end| rules.action(&self.reactant, energy, end, middle));
        Some((halves[0] + halves[1]) / PI - 0.5)
    }

    fn level(&self, number: usize, rules: &Rules) -> Option<Level> {
        let values = &self.reactant.values;
        let bottom = values.iter().copied().fold(f64::INFINITY, f64::min);
        let top = values[0].min(values[values.len() - 1]);
        let below = |energy: f64| {
            let at = self.number(energy, rules);
            at.is_none_or(|at| at < number as f64)
        };
        // Above the highest level, or with more than one well.
        if self.number(top - 1e-9, rules)? < number as f64 {
            return None;
        }
        let energy = bisect(bottom, top, below);
        self.number(energy, rules)
            .filter(|at| (at - number as f64).abs() < 1e-6)
            .map(|_| Level { number, energy })
    }

    /// The place next to the start of the samples where the states cross.
    fn crossing(&self) -> Option<f64> {
        let gap = |q: f64| self.product.value(q) - self.reactant.value(q);
        let below = |i: usize| self.product.values[i] < self.reactant.values[i];
        (1..self.reactant.values.len())
            .filter(|i| below(i - 1) != below(*i))
            .map(|i| {
                let left = self.reactant.start + (i - 1) as f64 * self.reactant.step;
                bisect(left, left + self.reactant.step, |q| {
                    (gap(q) < 0.0) == below(i - 1)
                })
            })
            .min_by(|a, b| a.abs().total_cmp(&b.abs()))
    }

    fn passage(&self, energy: f64, rules: &Rules) -> Option<Passage> {
        let crossing = self.crossing()?;
        let states = [&self.reactant, &self.product];
        let slopes = states.map(|state| state.slope(crossing));
        let height = self.reactant.value(crossing);
        let mut above = energy - height;
        let sign = if above > 0.0 { 1.0 } else { -1.0 };
        above = sign * above.abs().max(AT_THE_CROSSING);
        let energy = height + above;
        let mut actions = [0.0; 2];
        for ((action, state), slope) in actions.iter_mut().zip(states).zip(slopes) {
            let side = sign * slope.signum();
            let turns = state.turning_points(energy).into_iter();
            let turn = turns
                .filter(|q| (q - crossing) * side > 0.0)
                .min_by(|a, b| (a - crossing).abs().total_cmp(&(b - crossing).abs()))?;
            *action = side * rules.action(state, energy, turn, crossing);
        }
        let between = 2.0 * (actions[0] - actions[1]).abs();
        let z = (0.75 * between).cbrt().powi(2);
        let speed = (2.0 * above.abs()).sqrt();
        let mean = (4.0 * PI / (speed * (slopes[0] - slopes[1]).abs())).sqrt();
        let function = airy(-sign * z).ok()?;
        let amplitude = (2.0 * PI).sqrt()
            * z.sqrt().sqrt()
            * function.value
            * exp_certified(function.log_scale);
        Some(Passage {
            amplitude: mean * amplitude,
            mean,
            z: sign * z,
            turns_back: slopes[0] * slopes[1] > 0.0,
        })
    }

    fn on_samples(&self, energy: f64, rules: &Rules) -> Option<Amplitude> {
        let passage = self.passage(energy, rules)?;
        if passage.z < DEEP {
            return None;
        }
        let number = self.number(energy, rules)?;
        let lower = number.max(0.0) as usize;
        let numbers = if number <= 0.0 {
            0..1
        } else {
            lower..lower + 2
        };
        let levels: Vec<AtLevel> = numbers
            .filter_map(|number| self.at_level(number, rules))
            .collect();
        let (first, last) = (levels.first()?, levels.last()?);
        let part = number - first.level.number as f64;
        let single = levels.len() == 1;
        let away = part
            .abs()
            .min(if single { 0.5 } else { (1.0 - part).abs() })
            .min(0.5);
        let correction = if single {
            first.correction
        } else {
            first.correction * (1.0 - part) + last.correction * part
        };
        let largest = |of: fn(&AtLevel) -> f64| levels.iter().map(of).fold(0.0, f64::max);
        let line = LINE_ERROR * largest(|at| at.correction.abs()) + correction.abs();
        let value = passage.amplitude + correction;
        let unit = if passage.z > 1.0 || (passage.z < 0.0 && passage.turns_back) {
            passage.mean
        } else {
            let sizes = [value, passage.amplitude, correction].map(f64::abs);
            passage.mean.min(sizes.into_iter().fold(0.0, f64::max))
        };
        let error = exact_sum_f64(&[
            AMPLITUDE_ERROR * unit,
            2.0 * away * line,
            ROUNDING * largest(|at| at.size),
        ]);
        Some(Amplitude {
            value,
            unit,
            z: passage.z,
            error,
            between: (!single && away > AT_A_LEVEL).then_some([first.level, last.level]),
        })
    }

    fn at_level(&self, number: usize, rules: &Rules) -> Option<AtLevel> {
        let level = self.level(number, rules)?;
        let passage = self.passage(level.energy, rules)?;
        let crossing = self.crossing()?;
        let slope = self.product.slope(crossing);
        // The product is open on the downhill side of its turning point, and has no other end.
        let turns = self.product.turning_points(level.energy);
        let [turn] = turns[..] else {
            return None;
        };
        let open = -self.product.slope(turn).signum();
        if open != -slope.signum() {
            return None;
        }
        let (overlap, size) = self.overlap(level, turn, open, rules)?;
        // The function of the reactant is positive on the side of the crossing.
        let outward = self.reactant.slope(crossing) > 0.0 || number % 2 == 0;
        let overlap = if outward { overlap } else { -overlap };
        Some(AtLevel {
            correction: overlap - passage.amplitude,
            size,
            level,
        })
    }

    /// `2 pi int dq psi_R psi_P` and the same integral over the sizes.
    fn overlap(&self, level: Level, turn: f64, open: f64, rules: &Rules) -> Option<(f64, f64)> {
        let (energy, nodes) = (level.energy, level.number);
        if nodes > MOST_NODES {
            return None;
        }
        let [left, right] = self.well(energy)?;
        let (half, width) = (PI * (nodes as f64 + 0.5), right - left);
        let count = PLACES * (self.reactant.values.len() - 1);
        let step = (self.reactant.end() - self.reactant.start) / count as f64;
        let places: Vec<f64> = (0..count)
            .map(|i| self.reactant.start + step * (i as f64 + 0.5))
            .collect();
        let momentum = |curve: &Curve, q: f64| (2.0 * (energy - curve.value(q))).abs().sqrt();
        let square = (2 * nodes + 1) as f64;
        // Place on the oscillator, and its change along the bond.
        let mut oscillator = Vec::with_capacity(count);
        let mut stretch = Vec::with_capacity(count);
        for q in &places {
            let outer = *q >= 0.5 * (left + right);
            let end = if outer { right } else { left };
            let action = rules.action(&self.reactant, energy, end, *q);
            let y = if *q > left && *q < right {
                let action = if outer { action } else { half - action };
                square.sqrt() * allowed_angle(2.0 * action / square).cos()
            } else {
                let y = square.sqrt() * forbidden_angle(2.0 * action / square).cosh();
                if outer {
                    y
                } else {
                    -y
                }
            };
            oscillator.push(y);
            stretch.push(momentum(&self.reactant, *q) / (square - y * y).abs().sqrt());
        }
        let near = (0.5 * TURNING * width).max(2.0 * step);
        bridge(&places, &mut stretch, left, near);
        bridge(&places, &mut stretch, right, near);
        let reactant: Vec<f64> = (oscillator.iter().zip(&stretch))
            .map(|(y, stretch)| oscillator_function(nodes, *y) / stretch.sqrt())
            .collect();
        let mut argument = Vec::with_capacity(count);
        let mut stretch = Vec::with_capacity(count);
        for q in &places {
            let size = (1.5 * rules.action(&self.product, energy, turn, *q))
                .cbrt()
                .powi(2);
            argument.push(if (q - turn) * open > 0.0 { -size } else { size });
            stretch.push(size.sqrt() / momentum(&self.product, *q));
        }
        bridge(&places, &mut stretch, turn, near);
        let largest = reactant.iter().fold(0.0_f64, |most, f| most.max(f.abs()));
        let airy = AiryFunction::down_to(argument.iter().copied().fold(0.0, f64::min))?;
        let mut parts = Vec::with_capacity(count);
        for ((reactant, argument), stretch) in reactant.iter().zip(&argument).zip(&stretch) {
            if reactant.abs() < 1e-18 * largest {
                continue;
            }
            let product = airy.value(*argument);
            parts.push(reactant * (2.0 * stretch).sqrt() * product);
        }
        let sizes: Vec<f64> = parts.iter().map(|part| part.abs()).collect();
        let scale = 2.0 * PI * step;
        let sums = (scale * exact_sum_f64(&parts), scale * exact_sum_f64(&sizes));
        (sums.0.is_finite() && sums.1.is_finite()).then_some(sums)
    }
}

/// `Ai` at many places, from Taylor series around places on a grid.
struct AiryFunction {
    /// Value and slope at `AIRY_START - i AIRY_STEP`.
    grid: Vec<[f64; 2]>,
}

impl AiryFunction {
    /// The equation `y'' = x y` is solved from the side where `Ai` is small. An error of the
    /// first slope decays on the way.
    fn down_to(lowest: f64) -> Option<Self> {
        let first = airy(AIRY_START).ok()?;
        let value = first.value * exp_certified(first.log_scale);
        let slope = -value * (AIRY_START.sqrt() + 0.25 / AIRY_START);
        let steps = ((AIRY_START - lowest) / AIRY_STEP).ceil() as usize + 1;
        let mut grid = vec![[value, slope]];
        for i in 0..steps {
            let x = AIRY_START - i as f64 * AIRY_STEP;
            grid.push(airy_series(x, grid[i], -AIRY_STEP));
        }
        Some(Self { grid })
    }

    /// Zero above the grid.
    fn value(&self, x: f64) -> f64 {
        if x > AIRY_START {
            return 0.0;
        }
        let i = (((AIRY_START - x) / AIRY_STEP).round() as usize).min(self.grid.len() - 1);
        let place = AIRY_START - i as f64 * AIRY_STEP;
        let step = x - place;
        if step == 0.0 {
            return self.grid[i][0];
        }
        airy_series(place, self.grid[i], step)[0]
    }
}

/// The solution of `y'' = x y` with the value and slope `at` in `x`, at `x + step`.
fn airy_series(x: f64, at: [f64; 2], step: f64) -> [f64; 2] {
    // The last three terms c_k step^k.
    let mut terms = [0.0, at[0], at[1] * step];
    let (mut value, mut slope) = (terms[1] + terms[2], terms[2]);
    for k in 2..AIRY_TERMS {
        let next = (x * terms[1] + step * terms[0]) * step * step / (k * (k - 1)) as f64;
        terms = [terms[1], terms[2], next];
        value += next;
        slope += k as f64 * next;
    }
    [value, slope / step]
}

/// A straight line over the places closer than `near` to `turn`, where `values` is the ratio of
/// two numbers that vanish there.
fn bridge(places: &[f64], values: &mut [f64], turn: f64, near: f64) {
    let from = places.partition_point(|q| *q <= turn - near);
    let to = places.partition_point(|q| *q < turn + near);
    let ends = [from.checked_sub(1), (to < places.len()).then_some(to)];
    let (left, right) = match ends {
        [Some(left), Some(right)] => (left, right),
        [Some(only), None] | [None, Some(only)] => (only, only),
        [None, None] => return,
    };
    let (first, last) = (values[left], values[right]);
    let length = (places[right] - places[left]).max(f64::MIN_POSITIVE);
    for i in from..to {
        let part = ((places[i] - places[left]) / length).clamp(0.0, 1.0);
        values[i] = first + (last - first) * part;
    }
}

/// `x` with `x - sin(x) cos(x) = area`, from 0 to pi.
fn allowed_angle(area: f64) -> f64 {
    if area > FRAC_PI_2 {
        return PI - allowed_angle((PI - area).max(0.0));
    }
    // The first step from this lower bound ends above the root, and all others come from there.
    newton((1.5 * area).cbrt(), |x| {
        let (sin, cos) = x.sin_cos();
        [x - sin * cos - area, 2.0 * sin * sin]
    })
}

/// `x` with `sinh(x) cosh(x) - x = area`.
fn forbidden_angle(area: f64) -> f64 {
    let small = (1.5 * area).cbrt();
    let large = 0.5 * (2.0 * area).asinh() + 1.0;
    let start = if area > 1.0 { small.min(large) } else { small };
    newton(start, |x| {
        let (sinh, cosh) = (x.sinh(), x.cosh());
        [sinh * cosh - x - area, 2.0 * sinh * sinh]
    })
}

fn newton(start: f64, function: impl Fn(f64) -> [f64; 2]) -> f64 {
    let mut x = start;
    for _ in 0..30 {
        let [value, slope] = function(x);
        if slope < 1e-14 {
            break;
        }
        let step = value / slope;
        x -= step;
        if step.abs() < 1e-14 * x.abs() {
            break;
        }
    }
    x
}

/// The normalised function of the oscillator with `n` nodes.
fn oscillator_function(n: usize, y: f64) -> f64 {
    let ground = exp_certified(-0.5 * y * y) / PI.sqrt().sqrt();
    let (mut function, mut before) = (ground, 0.0);
    for k in 0..n {
        let (k, next) = (k as f64, (k + 1) as f64);
        let factors = [(2.0 / next).sqrt() * y, -(k / next).sqrt()];
        (function, before) = (exact_dot_f64(&factors, &[function, before]), function);
    }
    function
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reactant that is the oscillator, and a product with the energy of the crossing at zero,
    /// the slope `-slope exp(-bend q)`.
    fn oscillator(crossing: f64, slope: f64, bend: f64) -> impl FnMut(f64) -> Surfaces {
        move |q| {
            let (x, height) = (crossing + q, 0.5 * crossing * crossing);
            let (fall, steepness) = if bend == 0.0 {
                (slope * q, slope)
            } else {
                let decay = (-bend * q).exp();
                (slope * (1.0 - decay) / bend, slope * decay)
            };
            Some([[0.5 * x * x, x], [height - fall, -steepness]])
        }
    }

    type Surfaces = Option<[[f64; 2]; 2]>;

    /// The bond of OH, in atomic units.
    fn hydroxyl(q: f64) -> Surfaces {
        let root = (0.948_087 * 1_822.888_486_209_f64).sqrt();
        let length = 2.2 + q / root;
        let well = |length: f64| {
            let decay = (-1.2 * (length - 1.83)).exp();
            let slope = 2.4 * 0.17 * decay * (1.0 - decay);
            [0.17 * (1.0 - decay).powi(2), slope / root]
        };
        let repulsion = 0.3 / length;
        Some([
            well(length),
            [
                well(2.2)[0] - 0.3 / 2.2 + repulsion,
                -repulsion / length / root,
            ],
        ])
    }

    const HYDROXYL: f64 = 0.016_831_257_25;

    fn hydroxyl_bond(energy: f64, lowest: f64) -> BondStates {
        let turning = [2.2 * (0.948_087 * 1_822.888_486_209_f64).sqrt(), 1.0];
        BondStates::new(&mut hydroxyl, HYDROXYL, energy, lowest, turning).unwrap()
    }

    fn at(states: &mut dyn FnMut(f64) -> Surfaces, energy: f64) -> Option<Probability> {
        BondStates::new(states, 1.0, energy, energy, [1.0, 0.0])?.probability(energy, 0.0, 0.0)
    }

    fn assert_holds(found: &Probability, exact: f64, most: f64) {
        let miss = (found.log - exact).abs();
        assert!(miss < found.error, "{miss} {}", found.error);
        assert!(found.error < most, "{}", found.error);
    }

    /// The exact values are overlaps of exact wave functions, from an independent program.
    #[test]
    fn a_level_has_its_exact_rate() {
        // The crossing is at 2.42, so two levels are below it.
        let exact = [
            -7.073_4, -1.962_4, 1.105_4, 1.314_9, 1.065_1, 0.143_9, -0.077_2, 0.392_8, 0.505_4,
        ];
        for (level, exact) in exact.into_iter().enumerate() {
            let found = at(&mut oscillator(2.2, 1.2, 0.0), level as f64 + 0.5).unwrap();
            assert_holds(&found, exact, 0.08);
            assert!(!found.vanishes && found.between.is_none());
        }
    }

    #[test]
    fn the_levels_are_those_of_the_bond_with_their_rates() {
        let bond =
            BondStates::new(&mut oscillator(2.2, 1.2, 0.0), 1.0, 4.5, 0.5, [1.0, 0.0]).unwrap();
        let levels = bond.levels(0.0, 0.0).unwrap();
        // The samples go 1.3 quanta above the energy.
        assert_eq!(levels.len(), 6);
        for (number, found) in levels.iter().enumerate() {
            let energy = number as f64 + 0.5;
            assert_eq!(found.level.number, number);
            assert!((found.level.energy - energy).abs() < 1e-6);
            let row = bond.probability(energy, 0.0, 0.0).unwrap();
            // The oscillator has one level for each quantum.
            assert!((found.log.unwrap().0 - row.log).abs() < 1e-5);
        }
        // The rotation raises every level.
        let turning = hydroxyl_bond(3.0 * HYDROXYL, 0.5 * HYDROXYL);
        let [still, turned] = [0.0, 12.0 * 13.0].map(|square| turning.levels(square, 0.0).unwrap());
        assert!(still[0].level.energy < 0.5 * HYDROXYL);
        for (still, turned) in still.iter().zip(&turned) {
            assert!(turned.level.energy > still.level.energy);
        }
    }

    /// Both slopes have the same sign.
    #[test]
    fn a_crossing_on_the_inner_wall_has_its_exact_rate() {
        let exact = [3.380_1, 1.566_9, 2.630_7, 0.286_7, -0.837_1];
        for (level, exact) in (2..).zip(exact) {
            let found = at(&mut oscillator(-2.0, 0.8, 0.0), f64::from(level) + 0.5).unwrap();
            assert_holds(&found, exact, 0.15);
        }
        let exact = [1.760_9, 1.999_8, 2.098_7, 2.079_2, 1.939_2];
        for (level, exact) in (2..).zip(exact) {
            let found = at(&mut oscillator(-2.0, 3.0, 0.4), f64::from(level) + 0.5).unwrap();
            assert_holds(&found, exact, 0.08);
        }
    }

    /// The rate of this level is `exp(-16)`, beside one of the mean of about one.
    #[test]
    fn a_rate_next_to_a_zero_has_its_size_only() {
        let found = at(&mut oscillator(2.397, 1.2, 0.0), 4.5).unwrap();
        assert!(found.vanishes);
        assert!(found.log < -6.0 && found.error > 2.0, "{}", found.log);
        let beside = at(&mut oscillator(2.386_976_1, 1.2, 0.0), 4.5).unwrap();
        assert!(!beside.vanishes);
        assert_holds(&beside, -4.469_6, 0.6);
    }

    /// Between two levels the rate goes from one to the other, and the error is larger.
    #[test]
    fn an_energy_between_two_levels_names_them() {
        let rate = |energy: f64| at(&mut oscillator(2.2, 1.2, 0.0), energy).unwrap();
        let [low, middle, high] = [3.5, 4.0, 4.5].map(rate);
        let [below, above] = middle.between.unwrap();
        assert_eq!((below.number, above.number), (3, 4));
        assert!((below.energy - 3.5).abs() < 1e-6 && (above.energy - 4.5).abs() < 1e-6);
        assert!(middle.error > low.error.max(high.error));
        for (near, level) in [(3.5 + 1e-4, &low), (4.5 - 1e-4, &high)] {
            assert!((rate(near).log - level.log).abs() < 1e-3);
        }
    }

    /// The noise of the energies is a part of the error.
    #[test]
    fn a_loose_energy_widens_the_error() {
        let bond =
            BondStates::new(&mut oscillator(2.2, 1.2, 0.0), 1.0, 3.5, 3.5, [1.0, 0.0]).unwrap();
        let [still, loose] = [0.0, 0.1].map(|loose| bond.probability(3.5, 0.0, loose).unwrap());
        assert_eq!(still.log, loose.log);
        assert!(loose.error > still.error + 0.02);
    }

    #[test]
    fn a_product_without_a_turning_point_has_no_overlap() {
        let mut flat = |q: f64| Some([[0.5 * (2.0 + q).powi(2), 2.0 + q], [2.0, 0.0]]);
        assert!(at(&mut flat, 3.5).is_none());
        let mut nothing = |_: f64| -> Surfaces { None };
        assert!(at(&mut nothing, 3.5).is_none());
    }

    #[test]
    fn a_turning_bond_has_its_exact_rate() {
        for (number, exact) in [(1.444_308_34, 10.420_2), (2.345_300_94, 5.752_1)] {
            let energy = number * HYDROXYL;
            let bond = hydroxyl_bond(energy, energy);
            assert_holds(&bond.probability(energy, 0.0, 0.0).unwrap(), exact, 0.15);
        }
        for (number, exact) in [(2.187_261_77, 10.720_5), (3.057_888_87, 8.119_7)] {
            let energy = number * HYDROXYL;
            let bond = hydroxyl_bond(energy, energy);
            let found = bond.probability(energy, 12.0 * 13.0, 0.0).unwrap();
            assert_holds(&found, exact, 0.1);
        }
    }

    /// The exact values are the mean rate of all levels in a window of 0.7 kcal/mol, times the
    /// classical density. The window itself changes them by about 0.003.
    #[test]
    fn the_sum_over_the_rotation_is_that_of_the_levels() {
        for (number, exact) in [(1.636_172_83, 15.682_1), (2.109_578_18, 16.170_4)] {
            let energy = number * HYDROXYL;
            let found = hydroxyl_bond(energy, 0.0)
                .turning_probability(energy, 0.0)
                .unwrap();
            assert_holds(&found, exact, 0.03);
        }
    }
}
