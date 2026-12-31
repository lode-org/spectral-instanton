//! Rate of every level of a bond of two atoms, from the wave functions of both states.
//!
//! With the function `phi` of the level with the energy `E` and the function `psi` of the product
//! at the same energy, normalized to `<psi_E | psi_E'> = delta(E - E')`, the golden rule is
//! ```text
//! k = 2 pi / hbar |<psi | V | phi>|^2.
//! ```
//! Both functions come from the rule of Numerov on the sampled curves. The functions of the levels
//! are those with the right number of nodes. The product is integrated from its inner wall to where
//! it moves like a free particle, also behind the samples of the reactant. A level below the limit
//! of the product is closed and has no rate.
//!
//! Where a sample is not on the curve through its neighbours, more samples follow between them.
//! The error of a level is the difference to the same with every second sample and twice the step.
//! It shows a curve that has too few samples and a function that has too few steps.
//!
//! Between two levels the bond has no state. See [`moved_wall`] for the rate there.
//!
//! The coupling `V` is a factor in the integral of both functions. It is the same at every place
//! unless [`BondStates::sample_with_coupling`] has another one. Units are those of [`BondStates`].
//! Places count in the direction in which the bond gets longer.

use std::cell::OnceCell;
use std::f64::consts::PI;
use std::iter;

use rgsafemath_core::{exact_sum_f64, ln_certified};

use super::super::noise::Signs;
use super::{BondStates, Curve, Level, Probability, AT_A_LEVEL, FLOOR, STEP};

mod moved_wall;

use moved_wall::rate_between;

/// Largest distance in quanta of a sample from the curve through its neighbours. It grows with the
/// height above the levels, where the functions are small.
const MISFIT: f64 = 1e-3;
/// Halvings of the distance between two samples, and samples that are added for them.
const FINER: u32 = 6;
const MOST_ADDED: usize = 256;
/// Largest phase of a function in one step.
const PHASE_STEP: f64 = 0.12;
/// Largest `h^2 g / 12` of the rule of Numerov on a wall. From one on the function would change its
/// sign at every step. It is far smaller than the rest where the wall is that high.
const STEEPEST: f64 = 0.5;
/// `int |p| dq` behind the wall of the product where its function starts.
const WALL: f64 = 30.0;
/// The same up to the first sample, which has to be this much, because the wall goes on from there
/// as its tangent.
const DEEP: f64 = 6.0;
/// The least of it that a function can start from. The place of the wall is a part of its error.
const LEAST_DEEP: f64 = 1.5;
/// The samples of the wall end at this share of the bond at the crossing.
const CLOSEST: f64 = 0.25;
/// Growth of the distance between two samples of the product behind those of the reactant.
const FARTHER: f64 = 1.2;
/// The samples of the product end at this many times the bond at the crossing.
const FARTHEST: f64 = 30.0;
/// They end before where the product loses no more than this share of a quantum up to its limit.
const FLAT: f64 = 1e-6;
/// A change of the product over the last half of its length that is no more than this, in quanta,
/// can be noise.
const AS_FLAT: f64 = 1e-2;
/// The last part of the curves has bonds longer than this share of the longest one.
const OUTER: [f64; 2] = [0.7, 0.85];
/// Powers of the length between which the end of the product can go to its limit.
const POWERS: [f64; 2] = [0.5, 60.0];
/// Largest relative change of the wave number on its own length where an amplitude is read.
const SMOOTH: f64 = 1e-4;
/// The step doubles when the phase in it is smaller than this, and the step this share of the way.
const SMALL_PHASE: f64 = 0.03;
const SMALL_STEP: f64 = 0.02;
const MOST_STEPS: usize = 3_000_000;
const MOST_CORRECTIONS: usize = 30;
const HALVINGS: usize = 60;
/// Relative change of an energy that ends its search.
const SETTLED: f64 = 1e-11;
/// Functions are scaled down from this size.
const LARGE: f64 = 1e100;
/// Largest value next to the end of the samples of a normalized function that ends within them.
const CUT: f64 = 1e-4;
/// Smallest relative error of an overlap. The results of two steps can be close by chance.
const LEAST: f64 = 3e-4;
/// Rounding error of an overlap, over the integral of the size of both functions.
const ROUNDING: f64 = 1e-14;

/// A coupling of one and its slope.
const CONSTANT: [f64; 2] = [1.0, 0.0];

/// What the product has at the energy of a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Product {
    Open,
    /// The level is below the limit of the product, so its rate is zero.
    Closed,
    /// The integration of the product did not end, and the rate is not known.
    Failed,
}

/// A level of the bond and its rate, in atomic units and for a coupling of one hartree, or for one
/// that is counted in its own unit.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct LevelRate {
    pub level: Level,
    /// Estimated error of the energy of the level.
    pub energy_error: f64,
    pub product: Product,
    /// `int phi V psi dq` with the function of the product normalized in energy. Both functions are
    /// positive where the bond is short, at their inner wall. Zero without an open product.
    pub overlap: f64,
    /// Estimated error of `overlap`, infinite where it is not known.
    pub overlap_error: f64,
}

impl LevelRate {
    /// `2 pi overlap^2`.
    pub fn rate(&self) -> f64 {
        2.0 * PI * self.overlap * self.overlap
    }

    pub fn rate_error(&self) -> f64 {
        2.0 * PI * self.overlap_error * (2.0 * self.overlap.abs() + self.overlap_error)
    }

    /// `ln(N(E) / rho(E))` of the level, which is `2 pi` times its rate, and its error. `None`
    /// for a rate of zero and for one that is not known.
    pub fn log_weight(&self) -> Option<Probability> {
        in_logarithms(2.0 * PI * self.rate(), 2.0 * PI * self.rate_error())
            .filter(|_| self.product == Product::Open)
    }
}

/// The logarithm of a weight and its error. A weight that is not larger than its error is next to
/// a zero.
fn in_logarithms(weight: f64, error: f64) -> Option<Probability> {
    if weight.is_nan() || weight <= 0.0 {
        return None;
    }
    let least = (weight - error).max(error / (FLOOR * FLOOR));
    let ends = [weight / least, 1.0 + error / weight];
    Some(Probability {
        log: ln_certified(weight),
        error: ln_certified(ends[0].max(ends[1])),
        vanishes: error >= weight,
        between: None,
    })
}

/// The mean of the weights of levels that have one energy at different angular momenta.
fn mean_weight(levels: &[TurningLevel]) -> Option<Probability> {
    let mean = |of: &dyn Fn(&LevelRate) -> f64| {
        let parts: Vec<f64> = levels
            .iter()
            .map(|own| of(&own.rate) / own.change)
            .collect();
        let shares: Vec<f64> = levels.iter().map(|own| 1.0 / own.change).collect();
        2.0 * PI * exact_sum_f64(&parts) / exact_sum_f64(&shares)
    };
    in_logarithms(mean(&LevelRate::rate), mean(&LevelRate::rate_error))
}

/// What the bond has at an energy.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "only the tests read the levels and the limit")
)]
pub(in super::super) enum AtAnEnergy {
    /// No level: this is the lowest one, and it is higher.
    BelowTheLevels(Level),
    /// Levels, and no state of the product, which starts at this limit. The rate is zero.
    Closed { limit: f64 },
    /// `ln(N(E) / rho(E))` for a coupling of one, which is `2 pi` times the rate, and `ln rho(E)`
    /// of the levels with this angular momentum. `None` for the mean over all of them.
    Open(Probability, Option<f64>),
    /// No number: the samples end below this energy, or an integration did not end.
    Failed,
}

/// A level at the angular momentum where it has a given energy.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct TurningLevel {
    /// Square of this angular momentum.
    #[cfg_attr(not(test), expect(dead_code, reason = "only the tests read it"))]
    pub square: f64,
    /// Change of the energy with `square`.
    pub change: f64,
    pub rate: LevelRate,
}

/// A level with the energy in quanta.
struct Signed {
    level: LevelRate,
    energy: f64,
}

/// Energies and slopes of a curve at places of any distance, with cubic polynomials between them.
struct Samples {
    places: Vec<f64>,
    values: Vec<f64>,
    slopes: Vec<f64>,
}

impl Samples {
    fn new(points: impl Iterator<Item = (f64, [f64; 2])>) -> Self {
        let mut all = Self {
            places: Vec::new(),
            values: Vec::new(),
            slopes: Vec::new(),
        };
        for (place, [value, slope]) in points {
            all.places.push(place);
            all.values.push(value);
            all.slopes.push(slope);
        }
        all
    }

    /// Energy and its two derivatives. The first and the last piece go on outside.
    fn along(&self, place: f64) -> [f64; 3] {
        let pieces = self.places.len() - 1;
        let after = self.places.partition_point(|q| *q <= place);
        let i = after.clamp(1, pieces) - 1;
        let at = |i: usize| (self.places[i], [self.values[i], self.slopes[i]]);
        between(at(i), at(i + 1), place)
    }

    /// Energy and its slope, with the tangents outside.
    fn with_tangents(&self, place: f64) -> [f64; 2] {
        let last = self.places.len() - 1;
        let end = place.clamp(self.places[0], self.places[last]);
        let [value, slope, _] = self.along(end);
        [value + slope * (place - end), slope]
    }
}

/// The cubic polynomial through the values and slopes at two places, with its two derivatives.
fn between(from: (f64, [f64; 2]), to: (f64, [f64; 2]), place: f64) -> [f64; 3] {
    let step = to.0 - from.0;
    let t = (place - from.0) / step;
    let ([a, c], [b, d]) = (from.1, to.1);
    let (c, d) = (c * step, d * step);
    let (square, cube) = (3.0 * (b - a) - 2.0 * c - d, 2.0 * (a - b) + c + d);
    [
        a + t * (c + t * (square + t * cube)),
        (c + t * (2.0 * square + 3.0 * t * cube)) / step,
        (2.0 * square + 6.0 * t * cube) / (step * step),
    ]
}

/// Both states at a place, each with its energy and slope.
#[derive(Clone, Copy)]
struct Point {
    place: f64,
    states: [[f64; 2]; 2],
    /// The coupling and its slope.
    coupling: [f64; 2],
    /// Whether the curves with half of the samples have it too.
    coarse: bool,
}

/// What [`BondStates::sample_for_rates`] found.
pub(super) struct RateSamples {
    /// The states where the levels are.
    near: Vec<Point>,
    /// The wall of the product before them, up to the first one of them.
    wall: Vec<Point>,
    /// The product behind them.
    far: Vec<Point>,
    /// Largest number of halvings between two samples of [`BondStates`].
    finer: u32,
}

/// How the product goes on behind its last sample.
#[derive(Clone, Copy)]
enum Beyond {
    /// To the limit, with this power of the length.
    Limit { limit: f64, power: f64 },
    /// As its tangent, because it does not get flat.
    Tangent,
}

/// Both states without rotation on the steps of the integration.
pub(super) struct Steps {
    start: f64,
    step: f64,
    reactant: Vec<f64>,
    product: Vec<f64>,
    /// The product on the steps before the first one, from there on.
    wall: Vec<f64>,
    /// The coupling on the same steps as both states.
    coupling: Vec<f64>,
    /// Square root of the moment of inertia.
    arms: Vec<f64>,
    /// The samples of the reactant.
    near: Samples,
    far: Samples,
    beyond: Beyond,
    /// The length of the bond, mass-weighted, is `arm + change * place`.
    length: [f64; 2],
    omega: f64,
}

/// The states with one angular momentum.
struct Turned<'a> {
    steps: &'a Steps,
    square: f64,
    /// Steps of `reactant` and `product` before the first one of `steps`.
    before: usize,
    reactant: Vec<f64>,
    product: Vec<f64>,
    wall: Vec<f64>,
}

/// How the product goes on before its first sample.
#[derive(Clone, Copy)]
enum WallEnd {
    Tangent,
    /// Its function is zero there.
    Hard,
}

/// Energy of a level and its function.
struct Bound {
    energy: f64,
    function: Vec<f64>,
}

impl Bound {
    /// Whether the function has decayed at both ends of the samples.
    fn ends_inside(&self) -> bool {
        let last = self.function.len() - 1;
        [1, last - 1].iter().all(|i| self.function[*i].abs() < CUT)
    }
}

impl BondStates {
    /// Samples both states where they need more points than they have, and the product from the
    /// last common sample to where it is flat. `state` is as in [`BondStates::new`].
    pub fn sample_for_rates(&mut self, state: &mut dyn FnMut(f64) -> Option<[[f64; 2]; 2]>) {
        self.sample_with_coupling(state, &mut |_| Some(CONSTANT));
    }

    /// The same with a coupling that changes along the bond. `coupling` gives it with its slope, at
    /// the distances of `state` and in any unit. `None` when it has no number at a sample.
    pub fn sample_with_coupling(
        &mut self,
        state: &mut dyn FnMut(f64) -> Option<[[f64; 2]; 2]>,
        coupling: &mut dyn FnMut(f64) -> Option<[f64; 2]>,
    ) -> Option<()> {
        let outward = self.turning[1].signum();
        let root = self.omega.sqrt();
        let mut coupling = |place: f64| -> Option<[f64; 2]> {
            let [value, slope] = coupling(outward * place / root)?;
            let found = [value, outward * slope / root];
            found.iter().all(|part| part.is_finite()).then_some(found)
        };
        let mut points = self.points();
        for point in &mut points {
            point.coupling = coupling(point.place)?;
        }
        let mut sample = |place: f64| -> Option<Point> {
            let part = |[value, slope]: [f64; 2]| {
                [value / self.omega, outward * slope / (self.omega * root)]
            };
            let states = state(outward * place / root)?.map(part);
            let known = states.as_flattened().iter().all(|part| part.is_finite());
            known.then_some(Point {
                place,
                states,
                coupling: CONSTANT,
                coarse: false,
            })
        };
        let (near, finer) = self.near(points, &mut |place| {
            Some(Point {
                coupling: coupling(place)?,
                ..sample(place)?
            })
        });
        let far = near.last().map(|last| {
            let length = [self.turning[0], self.turning[1].abs() / self.omega.sqrt()];
            let (far, is_cut) = far_out(*last, self.curves[1].step, length, &mut sample);
            if is_cut {
                let mut end = self.end_of(&near);
                end.extend(&far[1..]);
                return end;
            }
            far
        });
        let wall = self.wall(&near, &mut sample);
        self.samples = far.map(|far| RateSamples {
            near,
            wall,
            far,
            finer,
        });
        self.steps = OnceCell::new();
        Some(())
    }

    /// The same samples with a product that stays at its lowest energy behind its bottom, so that it
    /// holds no level. A level then has the rate of its first way out over this bottom. `None` for
    /// a product whose bottom is before the crossing.
    pub fn without_outer_wall(&self) -> Option<Self> {
        let samples = self.samples.as_ref()?;
        let all = samples.near.iter().chain(&samples.far);
        let bottom = all.min_by(|a, b| a.states[1][0].total_cmp(&b.states[1][0]))?;
        let (place, energy) = (bottom.place, bottom.states[1][0]);
        let opened = |points: &[Point]| {
            let mut points = points.to_vec();
            for point in points.iter_mut().filter(|point| point.place >= place) {
                point.states[1] = [energy, 0.0];
            }
            points
        };
        (place > 0.0).then(|| Self {
            curves: self.curves.clone(),
            samples: Some(RateSamples {
                near: opened(&samples.near),
                wall: samples.wall.clone(),
                far: opened(&samples.far),
                finer: samples.finer,
            }),
            steps: OnceCell::new(),
            ..*self
        })
    }

    /// The same samples with noise of these standard deviations, on the energies of each state and
    /// on every slope, in atomic units and per mass-weighted length.
    pub fn with_noise(&self, energies: [f64; 2], slope: f64, signs: &mut Signs) -> Self {
        let sizes = energies.map(|energy| {
            [
                energy / self.omega,
                slope / (self.omega * self.omega.sqrt()),
            ]
        });
        let outward = self.turning[1].signum();
        let mut noisy =
            |state: usize, part: usize, value: f64| value + sizes[state][part] * signs.normal();
        let curves = [0, 1].map(|state| {
            let curve = &self.curves[state];
            let values = curve.values.iter().map(|value| noisy(state, 0, *value));
            let values = values.collect();
            let slopes = curve.slopes.iter().map(|slope| noisy(state, 1, *slope));
            Curve {
                values,
                slopes: slopes.collect(),
                ..*curve
            }
        });
        // The samples of the curves are among the others.
        let common = |place: f64| -> Option<[[f64; 2]; 2]> {
            let at = (outward * place - curves[0].start) / curves[0].step;
            let i = at.round();
            let is_one = (at - i).abs() < 1e-6 && i >= 0.0;
            let state = |state: usize| {
                let curve: &Curve = &curves[state];
                let slope = outward * curve.slopes.get(i as usize)?;
                Some([*curve.values.get(i as usize)?, slope])
            };
            is_one.then(|| Some([state(0)?, state(1)?])).flatten()
        };
        let mut points = |points: &[Point]| -> Vec<Point> {
            let change = |point: &Point| {
                let states = common(point.place).unwrap_or_else(|| {
                    [0, 1].map(|state| {
                        [0, 1].map(|part| noisy(state, part, point.states[state][part]))
                    })
                });
                Point { states, ..*point }
            };
            points.iter().map(change).collect()
        };
        let samples = self.samples.as_ref().map(|samples| RateSamples {
            near: points(&samples.near),
            wall: points(&samples.wall),
            far: points(&samples.far),
            finer: samples.finer,
        });
        Self {
            curves,
            samples,
            steps: OnceCell::new(),
            ..*self
        }
    }

    /// The samples of the curves alone. The product goes on from their last part, which is shorter
    /// for the curves with half of the samples, so that the error has that of the limit.
    fn common_samples(&self) -> RateSamples {
        let near = self.points();
        RateSamples {
            far: self.end_of(&near),
            wall: near.first().copied().into_iter().collect(),
            near,
            finer: 0,
        }
    }

    /// The last part of the common samples, from which the product goes on.
    fn end_of(&self, near: &[Point]) -> Vec<Point> {
        let start = self.turning[0] * self.omega.sqrt();
        let longest = near.last().map_or(0.0, |last| start + last.place);
        let is_after = |point: &Point, share: f64| start + point.place >= share * longest;
        (near.iter())
            .filter(|point| is_after(point, OUTER[0]))
            .map(|point| Point {
                coarse: point.coarse && is_after(point, OUTER[1]),
                ..*point
            })
            .collect()
    }

    /// The samples of both curves in the direction in which the bond gets longer.
    fn points(&self) -> Vec<Point> {
        let outward = self.turning[1].signum();
        let [reactant, product] = &self.curves;
        let mut points: Vec<Point> = (0..reactant.values.len())
            .map(|i| {
                let part = |state: &Curve| [state.values[i], outward * state.slopes[i]];
                Point {
                    place: outward * (reactant.start + i as f64 * reactant.step),
                    states: [part(reactant), part(product)],
                    coupling: CONSTANT,
                    coarse: i % 2 == 0,
                }
            })
            .collect();
        if outward < 0.0 {
            points.reverse();
        }
        points
    }

    /// The common samples `points`, and those between them where one is not on the curves through
    /// its two neighbours. The largest misfit is the next one. That of the coupling counts over the
    /// largest coupling where the levels are.
    fn near(
        &self,
        mut points: Vec<Point>,
        sample: &mut dyn FnMut(f64) -> Option<Point>,
    ) -> (Vec<Point>, u32) {
        let is_inside = |point: &&Point| point.states[0][0] <= self.highest;
        let largest = (points.iter().filter(is_inside)).fold(f64::MIN_POSITIVE, |most, point| {
            most.max(point.coupling[0].abs())
        });
        let misfit = |[from, middle, to]: [&Point; 3]| {
            let miss = |of: &dyn Fn(&Point) -> [f64; 2]| {
                let ends = [from, to].map(|point| (point.place, of(point)));
                let [value, slope, _] = between(ends[0], ends[1], middle.place);
                let [own, own_slope] = of(middle);
                let apart = (own_slope - slope).abs() * (to.place - from.place) / 8.0;
                (own - value).abs() + apart
            };
            let height = |state: usize| 1.0 + (middle.states[state][0] - self.highest).max(0.0);
            let of_states =
                [0, 1].map(|state| miss(&|point: &Point| point.states[state]) / height(state));
            let of_coupling = miss(&|point: &Point| point.coupling) / (largest * height(0));
            of_states[0].max(of_states[1]).max(of_coupling)
        };
        // Pieces with their misfit, their three samples and the halvings so far.
        let mut pieces: Vec<(f64, [Point; 3], u32)> = points
            .windows(3)
            .step_by(2)
            .map(|piece| {
                (
                    misfit([&piece[0], &piece[1], &piece[2]]),
                    [piece[0], piece[1], piece[2]],
                    0,
                )
            })
            .collect();
        let (mut added, mut finer) = (0, 0);
        while added < MOST_ADDED {
            let open = pieces.iter().enumerate();
            let worst = open
                .filter(|(_, (miss, _, halvings))| *miss > MISFIT && *halvings < FINER)
                .max_by(|(_, a), (_, b)| a.0.total_cmp(&b.0));
            let Some((index, _)) = worst else {
                break;
            };
            let (_, [from, middle, to], halvings) = pieces.swap_remove(index);
            let before = added;
            for [from, to] in [[from, middle], [middle, to]] {
                let Some(new) = sample(0.5 * (from.place + to.place)) else {
                    continue;
                };
                added += 1;
                points.push(new);
                pieces.push((misfit([&from, &new, &to]), [from, new, to], halvings + 1));
            }
            // Without a sample on either side the middle one still shows the error.
            if added == before {
                continue;
            }
            for point in points
                .iter_mut()
                .filter(|point| point.place == middle.place)
            {
                point.coarse = true;
            }
            finer = finer.max(halvings + 1);
        }
        points.sort_by(|a, b| a.place.total_cmp(&b.place));
        (points, finer)
    }

    /// The product before the first common sample, where its wall is not high enough there for
    /// the highest level. The product can be softer than the reactant.
    fn wall(&self, near: &[Point], sample: &mut dyn FnMut(f64) -> Option<Point>) -> Vec<Point> {
        let behind = |point: &Point| (2.0 * (point.states[1][0] - self.highest)).max(0.0).sqrt();
        let pairs = near.windows(2).take_while(|pair| behind(&pair[0]) > 0.0);
        let mut deep: f64 = pairs
            .map(|pair| behind(&pair[0]) * (pair[1].place - pair[0].place))
            .sum();
        let step = self.curves[1].step;
        let change = self.turning[1].abs() / self.omega.sqrt();
        let mut wall: Vec<Point> = near.first().copied().into_iter().collect();
        while let Some(last) = wall.last().filter(|_| deep < DEEP || wall.len() % 2 == 0) {
            let place = last.place - step;
            let is_long = self.turning[0] + change * place > CLOSEST * self.turning[0];
            let Some(mut point) = is_long.then(|| sample(place)).flatten() else {
                break;
            };
            point.coarse = wall.len() % 2 == 0;
            let own = behind(&point);
            deep = if own > 0.0 { deep + own * step } else { 0.0 };
            wall.push(point);
        }
        if wall.len() % 2 == 0 {
            wall.pop();
        }
        wall.reverse();
        wall
    }

    /// The levels with the square of the angular momentum `square` up to [`Self::highest`], from
    /// the lowest one, each with its rate. No angular momentum needs another call of the surfaces.
    /// `None` when a level is not found.
    ///
    /// Without [`Self::sample_for_rates`] narrow bumps of the curves are missed, and the limit of
    /// the product comes from the last samples of the curves.
    pub fn level_rates(&self, square: f64) -> Option<Vec<LevelRate>> {
        let grids = self.grids(square);
        let mut levels: Vec<LevelRate> = Vec::new();
        let mut below = grids[0].bottom();
        for number in 0..grids[0].nodes(self.highest) {
            let found = self.signed(&grids, number, [below, self.highest])?;
            below = found.energy;
            levels.push(found.level);
        }
        Some(levels)
    }

    /// The energy from which on the product lets the bond go, infinite when it never does. `None`
    /// for a product that goes down for ever.
    pub fn product_limit(&self) -> Option<f64> {
        Some(self.grids(0.0)[0].closed_below()? * self.omega)
    }

    /// The harmonic quantum of the reactant.
    pub fn quantum(&self) -> f64 {
        self.omega
    }

    /// The moment of inertia at the crossing.
    pub fn moment_of_inertia(&self) -> f64 {
        self.turning[0] * self.turning[0]
    }

    /// Every level that has this energy at some angular momentum, from the lowest one, there. For
    /// a classical rotation
    /// ```text
    /// N(E) = rho(E) sum_n w_n / change_n / sum_n 1 / change_n
    /// ```
    /// with the weights `w_n = 2 pi rate_n`. `None` as in [`Self::level_rates`], or when the energy
    /// is above the samples.
    pub fn turning_levels(&self, energy: f64) -> Option<Vec<TurningLevel>> {
        let energy = energy / self.omega;
        if energy > self.highest {
            return None;
        }
        let count = self.grids(0.0)[0].nodes(energy);
        let at_energy = |number: usize| {
            // The energy grows ever more slowly with the square, so every step ends below it.
            let mut square = 0.0;
            for _ in 0..MOST_CORRECTIONS {
                let grids = self.grids(square);
                let ends = [grids[0].bottom(), self.highest];
                let found = grids[0].level(number, ends, energy)?;
                let change = grids[0].change(&found);
                let step = (energy - found.energy) / change;
                if step.abs() < SETTLED.sqrt() * (1.0 + square) {
                    return Some(TurningLevel {
                        square,
                        change: change * self.omega,
                        rate: self.signed(&grids, number, ends)?.level,
                    });
                }
                square = (square + step).max(0.0);
            }
            None
        };
        (0..count).map(at_energy).collect()
    }

    /// What the bond has at an energy from the minimum of the reactant, with the square of the
    /// angular momentum `square`. Closer to a level than [`AT_A_LEVEL`] of the distance to the next
    /// one it is the rate of the level.
    pub fn at_energy(&self, energy: f64, square: f64) -> AtAnEnergy {
        self.found_at(energy / self.omega, square)
            .unwrap_or(AtAnEnergy::Failed)
    }

    /// What the bond has at an energy with any angular momentum. For a classical rotation the weight
    /// is the mean of [`Self::turning_levels`].
    pub fn at_energy_of_any_rotation(&self, energy: f64) -> AtAnEnergy {
        let closed = self.product_limit().filter(|limit| energy <= *limit);
        match self.turning_levels(energy) {
            None => AtAnEnergy::Failed,
            // The lowest level, or nothing.
            Some(levels) if levels.is_empty() => self.at_energy(energy, 0.0),
            Some(levels) => match closed {
                Some(limit) => AtAnEnergy::Closed { limit },
                None => mean_weight(&levels)
                    .map_or(AtAnEnergy::Failed, |mean| AtAnEnergy::Open(mean, None)),
            },
        }
    }

    fn found_at(&self, energy: f64, square: f64) -> Option<AtAnEnergy> {
        let grids = self.grids(square);
        if energy > self.highest {
            return None;
        }
        // The next level can be a little above the samples.
        let ends = [grids[0].bottom(), self.highest + 1.0];
        let find = |number: usize| self.signed(&grids, number, ends);
        let below = grids[0].nodes(energy);
        let lower = match below.checked_sub(1) {
            Some(number) => Some(find(number)?),
            None => None,
        };
        let levels = [lower, find(below)];
        let spacing = match &levels {
            [Some(lower), Some(upper)] => upper.energy - lower.energy,
            _ => 1.0,
        };
        let away = |one: &Signed| (one.energy - energy).abs();
        let closest = (levels.iter().flatten()).min_by(|a, b| away(a).total_cmp(&away(b)))?;
        let is_at_it = away(closest) <= AT_A_LEVEL * spacing;
        if levels[0].is_none() && !is_at_it {
            return Some(AtAnEnergy::BelowTheLevels(closest.level.level));
        }
        let own = if is_at_it { closest.energy } else { energy };
        if let Some(limit) = grids[0].closed_below().filter(|limit| own <= *limit) {
            return Some(AtAnEnergy::Closed {
                limit: limit * self.omega,
            });
        }
        let scale = -ln_certified(self.omega);
        let (found, density) = match &levels {
            _ if is_at_it => {
                let density = grids[0].density(closest.level.level.number, closest.energy)?;
                (closest.level.log_weight()?, ln_certified(density))
            }
            [Some(lower), Some(upper)] => {
                let levels = [lower, upper];
                let (row, density) = rate_between(&grids, energy, levels, self.crosses_outward())?;
                let log = row.log + scale;
                (Probability { log, ..row }, density)
            }
            _ => return None,
        };
        Some(AtAnEnergy::Open(found, Some(density + scale)))
    }

    /// Both states with this rotation, with all samples and with half of them.
    fn grids(&self, square: f64) -> [Turned<'_>; 2] {
        let both =
            |samples: &RateSamples| [false, true].map(|coarse| Steps::new(self, samples, coarse));
        let [fine, coarse] = self.steps.get_or_init(|| match &self.samples {
            Some(samples) => both(samples),
            None => both(&self.common_samples()),
        });
        [fine, coarse].map(|steps| steps.turned(square))
    }

    /// The level with this number between two energies.
    fn signed(&self, grids: &[Turned<'_>; 2], number: usize, ends: [f64; 2]) -> Option<Signed> {
        let [fine, coarse] = grids;
        let found = fine.level(number, ends, ends[0])?;
        if found.energy > self.highest && !found.ends_inside() {
            return None;
        }
        let again = coarse.level(number, [coarse.bottom(), ends[1] + 1.0], found.energy);
        let moved =
            (again.as_ref()).map_or(f64::INFINITY, |again| (again.energy - found.energy).abs());
        let (product, overlap, error) = if fine.is_closed(found.energy) {
            (Product::Closed, 0.0, 0.0)
        } else {
            match fine.overlap(&found) {
                Some([overlap, rounding]) => {
                    let other = again.and_then(|again| coarse.overlap(&again));
                    let apart = other.map_or(f64::INFINITY, |[other, _]| (overlap - other).abs());
                    (
                        Product::Open,
                        overlap,
                        apart + rounding + LEAST * overlap.abs(),
                    )
                }
                None => (Product::Failed, 0.0, f64::INFINITY),
            }
        };
        let scale = self.omega.sqrt().recip();
        Some(Signed {
            level: LevelRate {
                level: Level {
                    number,
                    energy: found.energy * self.omega,
                },
                energy_error: moved * self.omega,
                product,
                overlap: scale * overlap,
                overlap_error: scale * error,
            },
            energy: found.energy,
        })
    }

    /// Whether the states cross at a bond longer than that of the minimum.
    fn crosses_outward(&self) -> bool {
        let still = self.turned(0.0);
        (still.crossing()).is_some_and(|at| still.reactant.slope(at) * self.turning[1] > 0.0)
    }

    /// Steps of the integration between two samples of the same distance.
    fn parts(&self, finer: u32) -> usize {
        let lowest = (self.curves.iter())
            .flat_map(|curve| &curve.values)
            .fold(f64::INFINITY, |low, value| low.min(*value));
        let fastest = (2.0 * (self.highest - lowest)).sqrt();
        let parts = (self.curves[0].step * fastest / PHASE_STEP).ceil().max(1.0) as usize;
        // A step ends at every sample.
        parts.next_multiple_of(1 << finer)
    }
}

impl Steps {
    /// With every sample, or with half of them and twice the step.
    fn new(bond: &BondStates, samples: &RateSamples, coarse: bool) -> Self {
        let kept = |points: &[Point], of: &dyn Fn(&Point) -> [f64; 2]| {
            let points = points.iter().filter(|point| point.coarse || !coarse);
            Samples::new(points.map(|point| (point.place, of(point))))
        };
        let chosen =
            |points: &[Point], state: usize| kept(points, &|point: &Point| point.states[state]);
        let curve = &bond.curves[0];
        let doubled = if coarse { 2 } else { 1 };
        let parts = bond.parts(samples.finer);
        let count = (curve.values.len() - 1) * parts / doubled + 1;
        let step = curve.step * doubled as f64 / parts as f64;
        let start = samples.near[0].place;
        let places: Vec<f64> = (0..count).map(|i| start + i as f64 * step).collect();
        let along = |state: usize| {
            let curve = chosen(&samples.near, state);
            places.iter().map(|q| curve.along(*q)[0]).collect()
        };
        let length = [bond.turning[0], bond.turning[1].abs() / bond.omega.sqrt()];
        let far = chosen(&samples.far, 1);
        let steps_before = (samples.wall.len().max(1) - 1) * parts / doubled;
        let wall = match steps_before {
            0 => Vec::new(),
            _ => {
                let curve = chosen(&samples.wall, 1);
                let places = (1..=steps_before).map(|i| start - i as f64 * step);
                places.map(|q| curve.along(q)[0]).collect()
            }
        };
        Self {
            start,
            step,
            reactant: along(0),
            product: along(1),
            wall,
            coupling: {
                let curve = kept(&samples.near, &|point: &Point| point.coupling);
                places.iter().map(|q| curve.along(*q)[0]).collect()
            },
            arms: places.iter().map(|q| length[0] + length[1] * q).collect(),
            beyond: beyond(&far, length),
            near: chosen(&samples.near, 0),
            far,
            length,
            omega: bond.omega,
        }
    }

    fn turned(&self, square: f64) -> Turned<'_> {
        let raised = |values: &[f64]| {
            let pairs = values.iter().zip(&self.arms);
            pairs
                .map(|(value, arm)| value + 0.5 * square / (arm * arm * self.omega))
                .collect()
        };
        Turned {
            steps: self,
            square,
            before: 0,
            reactant: raised(&self.reactant),
            product: raised(&self.product),
            wall: (self.wall.iter().enumerate())
                .map(|(i, value)| {
                    let arm = self.arms[0] - self.length[1] * (i + 1) as f64 * self.step;
                    value + 0.5 * square / (arm * arm * self.omega)
                })
                .collect(),
        }
    }
}

/// The product from the `last` common sample on, and whether the surfaces end before its limit.
fn far_out(
    last: Point,
    mut step: f64,
    [arm, change]: [f64; 2],
    sample: &mut dyn FnMut(f64) -> Option<Point>,
) -> (Vec<Point>, bool) {
    let length = |place: f64| arm + change * place;
    let mut far = vec![last];
    let mut place = last.place;
    let mut is_cut = false;
    while far.len() % 2 == 0 || length(place) < FARTHEST * arm {
        place += step;
        step *= FARTHER;
        let Some(mut point) = sample(place) else {
            is_cut = true;
            break;
        };
        point.coarse = far.len() % 2 == 0;
        far.push(point);
        let left = point.states[1][1].abs() * length(place) / change;
        if left < FLAT && point.coarse {
            break;
        }
    }
    // The curve with half of the samples has the last one too.
    if far.len() % 2 == 0 {
        far.pop();
    }
    (far, is_cut)
}

/// Where a product lets the bond go, from its curve behind the crossing alone.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct ProductLimit {
    /// Infinite when it never does as far as the surface is known, and minus infinity when the
    /// product goes down for ever.
    pub energy: f64,
    /// The lowest energy that was met on the way.
    pub lowest: f64,
}

impl ProductLimit {
    /// `product` has the energy and its slope at a distance from the crossing, or `None` where
    /// there is none. `omega` gives the first step, and `turning` is as in [`BondStates::new`].
    /// `None` without a result at the crossing or next to it.
    pub fn find(
        product: &mut dyn FnMut(f64) -> Option<[f64; 2]>,
        omega: f64,
        turning: [f64; 2],
    ) -> Option<Self> {
        let outward = turning[1].signum();
        let root = omega.sqrt();
        let mut sample = |place: f64| -> Option<Point> {
            let [value, slope] = product(outward * place / root)?;
            let own = [value / omega, outward * slope / (omega * root)];
            own.iter().all(|part| part.is_finite()).then_some(Point {
                place,
                states: [own; 2],
                coupling: CONSTANT,
                coarse: true,
            })
        };
        let length = [turning[0], turning[1].abs() / root];
        let (far, _) = far_out(sample(0.0)?, STEP, length, &mut sample);
        if far.len() < 2 {
            return None;
        }
        let lowest = (far.iter().map(|point| point.states[1][0])).fold(f64::INFINITY, f64::min);
        let far = Samples::new(far.iter().map(|point| (point.place, point.states[1])));
        let energy = match beyond(&far, length) {
            Beyond::Limit { limit, .. } => limit * omega,
            Beyond::Tangent if far.slopes.last().is_some_and(|slope| *slope < 0.0) => {
                f64::NEG_INFINITY
            }
            Beyond::Tangent => f64::INFINITY,
        };
        Some(Self {
            energy,
            lowest: lowest * omega,
        })
    }
}

/// The end of the product, which goes to its limit with a power of the length. The energies at
/// three lengths with the same ratio have this power. Slopes this far out can be nothing but
/// noise.
fn beyond(far: &Samples, [arm, change]: [f64; 2]) -> Beyond {
    let last = far.places.len() - 1;
    let start = arm / change;
    let [first, length] = [far.places[0], far.places[last]].map(|place| start + place);
    let ratio = (length / first).sqrt().min(2.0);
    let end = far.values[last];
    let [middle, before] = [ratio, ratio * ratio].map(|part| far.along(length / part - start)[0]);
    let [near, left] = [before - middle, middle - end];
    let growth = near / left;
    let power = ln_certified(growth.max(f64::MIN_POSITIVE)) / ln_certified(ratio);
    if power >= POWERS[0] {
        return Beyond::Limit {
            limit: end - left / (growth - 1.0),
            power: power.min(POWERS[1]),
        };
    }
    if left.abs() < AS_FLAT {
        return Beyond::Limit {
            limit: end,
            power: POWERS[1],
        };
    }
    Beyond::Tangent
}

impl Turned<'_> {
    fn bottom(&self) -> f64 {
        self.reactant.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// `1 - h^2 g / 12` of the rule of Numerov for `u'' = g u` with the reactant.
    fn weights(&self, energy: f64) -> Vec<f64> {
        let part = self.steps.step.powi(2) / 6.0;
        let values = self.reactant.iter();
        values
            .map(|value| 1.0 - (part * (value - energy)).min(STEEPEST))
            .collect()
    }

    /// Number of levels below `energy`, the number of nodes of the function from the inner wall.
    fn nodes(&self, energy: f64) -> usize {
        let weights = self.weights(energy);
        let (mut before, mut here) = (0.0, 1.0 / LARGE);
        let mut nodes = 0;
        for around in weights.windows(3) {
            let next = ((12.0 - 10.0 * around[1]) * here - around[0] * before) / around[2];
            nodes += usize::from((next < 0.0) != (here < 0.0));
            (before, here) = (here, next);
            if here.abs() > LARGE {
                (before, here) = (before / LARGE, here / LARGE);
            }
        }
        nodes
    }

    /// The level with this number of nodes between two energies. The search starts at `guess`.
    fn level(&self, number: usize, [mut low, mut high]: [f64; 2], guess: f64) -> Option<Bound> {
        if guess > low {
            if let Some(found) = self.settled(number, guess) {
                return Some(found);
            }
        }
        for _ in 0..HALVINGS {
            let middle = 0.5 * (low + high);
            let below = self.nodes(middle);
            if below > number {
                high = middle;
            } else {
                low = middle;
            }
            // One level is left, close enough for the corrections.
            if (below == number || below == number + 1) && high - low < 0.5 {
                let found = self.settled(number, 0.5 * (low + high));
                if let Some(found) = found {
                    return Some(found);
                }
            }
        }
        None
    }

    /// The function from both walls to where they meet, with corrections of the energy by the
    /// kink there after Cooley. `None` when this ends at another level.
    fn settled(&self, number: usize, mut energy: f64) -> Option<Bound> {
        let step = self.steps.step;
        let last = self.reactant.len() - 1;
        for _ in 0..MOST_CORRECTIONS {
            let weights = self.weights(energy);
            let turn = self.reactant.iter().rposition(|value| *value < energy)?;
            let meet = turn.clamp(2, last - 2);
            let next = |at: usize, here: f64, before: f64, from: usize, to: usize| {
                ((12.0 - 10.0 * weights[at]) * here - weights[from] * before) / weights[to]
            };
            let mut function = vec![0.0; last + 1];
            function[1] = 1.0 / LARGE;
            for i in 1..meet {
                function[i + 1] = next(i, function[i], function[i - 1], i - 1, i + 1);
                if function[i + 1].abs() > LARGE {
                    function[..=i + 1]
                        .iter_mut()
                        .for_each(|value| *value /= LARGE);
                }
            }
            let left = function[meet];
            function[last - 1] = 1.0 / LARGE;
            for i in (meet + 1..last).rev() {
                function[i - 1] = next(i, function[i], function[i + 1], i + 1, i - 1);
                if function[i - 1].abs() > LARGE {
                    function[i - 1..]
                        .iter_mut()
                        .for_each(|value| *value /= LARGE);
                }
            }
            let scale = left / function[meet];
            function[meet..]
                .iter_mut()
                .for_each(|value| *value *= scale);
            let norm = exact_sum_f64(
                &function
                    .iter()
                    .map(|value| value * value)
                    .collect::<Vec<_>>(),
            );
            let at = |i: usize| weights[i] * function[i];
            let bend = (at(meet + 1) - 2.0 * at(meet) + at(meet - 1)) / (step * step);
            let kink = (self.reactant[meet] - energy) * function[meet] - 0.5 * bend;
            let change = kink * function[meet] / norm;
            if !change.is_finite() {
                return None;
            }
            energy += change;
            if change.abs() < SETTLED * (1.0 + energy.abs()) {
                let inside = &function[1..last];
                let pairs = inside.windows(2);
                let nodes = pairs
                    .filter(|pair| (pair[0] < 0.0) != (pair[1] < 0.0))
                    .count();
                let scale = (norm * step).sqrt().recip();
                function.iter_mut().for_each(|value| *value *= scale);
                return (nodes == number).then_some(Bound { energy, function });
            }
        }
        None
    }

    /// Energy of the product behind the samples of the reactant, and its two derivatives.
    fn far(&self, place: f64) -> [f64; 3] {
        let Steps {
            far,
            beyond,
            length: [arm, change],
            omega,
            ..
        } = self.steps;
        let last = far.places.len() - 1;
        let length = arm + change * place;
        let [value, slope, curvature] = if place < far.places[last] {
            far.along(place)
        } else {
            match *beyond {
                Beyond::Tangent => {
                    let slope = far.slopes[last];
                    [
                        far.values[last] + slope * (place - far.places[last]),
                        slope,
                        0.0,
                    ]
                }
                Beyond::Limit { limit, power } => {
                    let first = arm + change * far.places[last];
                    let left = (far.values[last] - limit) * (first / length).powf(power);
                    let relative = change / length;
                    [
                        limit + left,
                        -power * left * relative,
                        power * (power + 1.0) * left * relative * relative,
                    ]
                }
            }
        };
        let turning = 0.5 * self.square / (length * length * omega);
        let relative = change / length;
        [
            value + turning,
            slope - 2.0 * turning * relative,
            curvature + 6.0 * turning * relative * relative,
        ]
    }

    /// The energy up to which the product keeps a particle. `None` where it goes down for ever.
    fn closed_below(&self) -> Option<f64> {
        match self.steps.beyond {
            Beyond::Limit { limit, .. } => Some(limit),
            Beyond::Tangent => {
                let slope = self.steps.far.slopes.last();
                (slope.is_none_or(|slope| *slope >= 0.0)).then_some(f64::INFINITY)
            }
        }
    }

    fn is_closed(&self, energy: f64) -> bool {
        self.closed_below().is_some_and(|limit| energy <= limit)
    }

    /// Change of the energy of a level with the square of the angular momentum.
    fn change(&self, bound: &Bound) -> f64 {
        let pairs = bound.function.iter().zip(&self.steps.arms);
        let parts: Vec<f64> = pairs.map(|(value, arm)| (value / arm).powi(2)).collect();
        0.5 * self.steps.step * exact_sum_f64(&parts) / self.steps.omega
    }

    /// Overlap of a level with the product and its error from the rounding and from the wall of
    /// the product. `None` where the integration of the product does not end.
    fn overlap(&self, bound: &Bound) -> Option<[f64; 2]> {
        let deep = self.behind_the_wall(bound.energy);
        if deep < LEAST_DEEP {
            return None;
        }
        let with = |end: WallEnd| {
            let wave = self.wave(bound.energy, end)?;
            let known = &self.steps.coupling;
            let coupling = iter::repeat_n(&known[0], self.before).chain(known);
            let pairs = bound.function.iter().zip(&wave).zip(coupling);
            let parts: Vec<f64> = pairs
                .map(|((level, wave), coupling)| level * wave * coupling)
                .collect();
            let sizes: Vec<f64> = parts.iter().map(|part| part.abs()).collect();
            let sums = [parts, sizes].map(|parts| self.steps.step * exact_sum_f64(&parts));
            sums.iter().all(|sum| sum.is_finite()).then_some(sums)
        };
        let [overlap, size] = with(WallEnd::Tangent)?;
        // The curve gets steeper than its tangent, and no wall is steeper than the hard one.
        let wall = if deep < DEEP - 0.5 {
            (with(WallEnd::Hard)?[0] - overlap).abs()
        } else {
            0.0
        };
        Some([overlap, ROUNDING * size + wall])
    }

    /// The product before the first step, where its wall goes on as its tangent before the first
    /// sample.
    fn before_samples(&self, back: usize) -> f64 {
        let known = self.wall.len();
        let sampled = |back: usize| match back {
            0 => self.product[0],
            _ => self.wall[back - 1],
        };
        if back <= known {
            sampled(back)
        } else {
            sampled(known) + self.rise_of_the_wall() * (back - known) as f64
        }
    }

    /// Of the product in the step at its first sample.
    fn rise_of_the_wall(&self) -> f64 {
        match self.wall.len() {
            0 => self.product[0] - self.product[1],
            1 => self.wall[0] - self.product[0],
            known => self.wall[known - 1] - self.wall[known - 2],
        }
    }

    /// `int |p| dq` from the first sample of the product to its wall.
    fn behind_the_wall(&self, energy: f64) -> f64 {
        let samples = self.wall.iter().rev().chain(&self.product);
        let parts = samples.map(|value| (2.0 * (value - energy)).max(0.0).sqrt() * self.steps.step);
        parts.take_while(|part| *part > 0.0).sum()
    }

    /// The product at `energy` on the steps of the reactant, normalized in energy.
    fn wave(&self, energy: f64, end: WallEnd) -> Option<Vec<f64>> {
        let (step, count) = (self.steps.step, self.product.len());
        let steepest = 12.0 * STEEPEST / (step * step);
        let gap = |value: f64| (2.0 * (value - energy)).min(steepest);
        let known = self.wall.len();
        let before_samples = |back: usize| self.before_samples(back);
        let (mut back, mut decay) = (0, 0.0);
        while decay < WALL && !(matches!(end, WallEnd::Hard) && back > known) {
            let inside = gap(before_samples(back));
            decay = if inside > 0.0 {
                decay + inside.sqrt() * step
            } else {
                0.0
            };
            back += 1;
            if back > MOST_STEPS
                || (back > known + 1 && self.rise_of_the_wall() <= 0.0 && inside <= 0.0)
            {
                return None;
            }
        }
        let part = step * step / 12.0;
        // Two places, each with its value and its gap.
        let mut last = [
            [0.0, gap(before_samples(back))],
            [1.0 / LARGE, gap(before_samples(back - 1))],
        ];
        let mut wave = Vec::with_capacity(count);
        let walls = (0..back - 1).rev().map(before_samples);
        for value in walls.chain(self.product[1..].iter().copied()) {
            let next = numerov(last, gap(value), part);
            if back > 1 {
                back -= 1;
            } else {
                wave.push(last[1][0]);
            }
            last = [last[1], [next, gap(value)]];
            if next.abs() > LARGE {
                last.iter_mut().for_each(|at| at[0] /= LARGE);
                wave.iter_mut().for_each(|value| *value /= LARGE);
            }
        }
        wave.push(last[1][0]);
        let amplitude = self.amplitude(energy, last, &mut wave)?;
        let scale = (2.0 / PI).sqrt() / amplitude;
        wave.iter_mut().for_each(|value| *value *= scale);
        Some(wave)
    }

    /// The function goes on from its `last` two steps to where it is `A w sin(int w^-2 dq)` with
    /// a wave number that changes slowly, and `A` is read there. `wave` is scaled with it.
    fn amplitude(&self, energy: f64, last: [[f64; 2]; 2], wave: &mut [f64]) -> Option<f64> {
        let steps = (self.product.len() - 1 - self.before) as f64;
        let end = self.steps.start + steps * self.steps.step;
        let (mut place, mut step) = (end, self.steps.step);
        let mut path = last.to_vec();
        for _ in 0..MOST_STEPS {
            let gap = 2.0 * (self.far(place + step)[0] - energy);
            let [before, here] = [path[path.len() - 2], path[path.len() - 1]];
            let next = numerov([before, here], gap, step * step / 12.0);
            let slope = (next - before[0]) / (2.0 * step)
                - step / 12.0 * (gap * next - before[1] * before[0]);
            if let Some(amplitude) = self.free_amplitude(energy, place, here[0], slope) {
                return Some(amplitude);
            }
            path.push([next, gap]);
            place += step;
            if next.abs() > LARGE {
                path.iter_mut().for_each(|at| at[0] /= LARGE);
                wave.iter_mut().for_each(|value| *value /= LARGE);
            }
            let is_small =
                step * gap.abs().sqrt() < SMALL_PHASE && step < SMALL_STEP * (place - end + 1.0);
            if let (true, [.., first, _, second]) = (is_small, &path[..]) {
                path = vec![*first, *second];
                step *= 2.0;
            }
        }
        None
    }

    fn free_amplitude(&self, energy: f64, place: f64, wave: f64, slope: f64) -> Option<f64> {
        let [value, first, second] = self.far(place);
        let square = 2.0 * (energy - value);
        let [first, second] = [-2.0 * first, -2.0 * second];
        let changes = second.abs() / square.powi(2) + first * first / square.powi(3);
        if !(square > 0.0 && changes < SMOOTH) {
            return None;
        }
        let number = (square - second / (4.0 * square)
            + 5.0 * first * first / (16.0 * square * square))
            .sqrt();
        let width = number.sqrt().recip();
        let widening = -0.25 * width * first / (number * number);
        Some((wave / width).hypot(width * slope - widening * wave))
    }
}

/// The next value of `u'' = g u` from the last two, each with its `g`. `part` is a twelfth of the
/// square of the step.
fn numerov([before, here]: [[f64; 2]; 2], gap: f64, part: f64) -> f64 {
    (2.0 * here[0] * (1.0 + 5.0 * part * here[1]) - before[0] * (1.0 - part * before[1]))
        / (1.0 - part * gap)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HARTREE_CM: f64 = 219_474.631_363_2;
    /// Oxygen and deuterium.
    const MASS: f64 = 3_260.869_718_076_492;
    const CROSSING: f64 = 2.412_222_6;
    /// Depth and range of the reactant, and height and decay of the product.
    const STEEP: [f64; 4] = [0.168_737_26, 1.426_021_7, 0.037_953_406, 2.358_035_9];

    /// A Morse curve and a product that falls by an exponential, each with a bump of this height,
    /// place and width in bohr. Energies count from the crossing.
    fn curves(
        [deep, wide, height, decay]: [f64; 4],
        bumps: [[f64; 3]; 2],
        r: f64,
    ) -> [[f64; 2]; 2] {
        let rest = 1.83;
        let morse = |r: f64| {
            let part = (-wide * (r - rest)).exp();
            let slope = 2.0 * deep * wide * part * (1.0 - part);
            [deep * (1.0 - part).powi(2), slope]
        };
        let falls = height * (-decay * (r - CROSSING)).exp();
        let own = [
            morse(r),
            [morse(CROSSING)[0] + falls - height, -decay * falls],
        ];
        [0, 1].map(|state| {
            let [height, middle, width] = bumps[state];
            let bump = |r: f64| {
                let u = (r - middle) / width;
                let value = height * (-u * u).exp();
                [value, -2.0 * u / width * value]
            };
            let ([value, slope], [more, tilt]) = (own[state], bump(r));
            [value + more - bump(CROSSING)[0], slope + tilt]
        })
    }

    /// `outward` is the direction in which the bond gets longer. The count is that of the samples.
    fn bond(bumps: [[f64; 3]; 2], outward: f64) -> (BondStates, usize) {
        bond_of(STEEP, bumps, outward, 0.09)
    }

    fn bond_of(
        shape: [f64; 4],
        bumps: [[f64; 3]; 2],
        outward: f64,
        highest: f64,
    ) -> (BondStates, usize) {
        let curves = |r: f64| curves(shape, bumps, r);
        let root = MASS.sqrt();
        let calls = std::cell::Cell::new(0);
        let mut rest = 1.83;
        let slope = |r: f64| curves(r)[0][1];
        let curvature = |r: f64| (slope(r + 1e-5) - slope(r - 1e-5)) / 2e-5;
        for _ in 0..50 {
            rest -= slope(rest) / curvature(rest);
        }
        let bottom = curves(rest)[0][0];
        let omega = (curvature(rest) / MASS).sqrt();
        let mut state = |distance: f64| {
            calls.set(calls.get() + 1);
            let part = |[value, slope]: [f64; 2]| [value - bottom, outward * slope / root];
            Some(curves(CROSSING + outward * distance / root).map(part))
        };
        let turning = [root * CROSSING, outward];
        let lowest = 0.5 * omega;
        let mut bond = BondStates::new(&mut state, omega, highest, lowest, turning).unwrap();
        bond.sample_for_rates(&mut state);
        (bond, calls.get())
    }

    fn limit(bond: &BondStates) -> f64 {
        let samples = bond.samples.as_ref().unwrap();
        samples.far.last().unwrap().states[1][0] * bond.omega
    }

    /// Energy above the limit of the product and rate of the levels from the one with this
    /// number on, from finite differences and the Green's function of the product.
    fn assert_levels(bond: &BondStates, momentum: f64, first: usize, exact: &[(f64, f64)]) {
        let limit = limit(bond);
        let levels = bond.level_rates(momentum * (momentum + 1.0)).unwrap();
        for (number, (energy, rate)) in (first..).zip(exact) {
            let found = levels[number];
            assert_eq!(found.level.number, number);
            let miss = (found.level.energy - limit - energy).abs() * HARTREE_CM;
            assert!(miss < 0.1, "{number}: {miss} per cm");
            let miss = (found.rate() - rate).abs();
            assert!(found.rate_error() < 1e-2 * rate, "{number}: {found:?}");
            assert!(
                miss < found.rate_error() + 1e-3 * rate,
                "{number}: {found:?} {rate}"
            );
        }
    }

    const NONE: [f64; 3] = [0.0, 2.2, 1.0];
    const WIDE: [[f64; 3]; 2] = [
        [0.004_151_285_6, 1.899_723_7, 0.184_459_89],
        [0.027_476_135, 3.194_834, 0.274_183_68],
    ];

    /// A Morse curve ends at its limit, a spring never does, and a line falls for ever.
    #[test]
    fn the_limit_of_a_product_is_found_from_the_crossing() {
        let root = MASS.sqrt();
        let limit = |product: &dyn Fn(f64) -> [f64; 2]| {
            let mut weighted = |distance: f64| {
                let [value, slope] = product(CROSSING + distance / root);
                Some([value, slope / root])
            };
            ProductLimit::find(&mut weighted, 0.01, [root * CROSSING, 1.0]).unwrap()
        };
        let morse = limit(&|r| {
            let part = (-1.3 * (r - 2.8)).exp();
            [
                0.002 + 0.014 * (1.0 - part).powi(2),
                0.028 * 1.3 * part * (1.0 - part),
            ]
        });
        assert!((morse.energy - 0.016).abs() < 1e-5, "{morse:?}");
        assert!((morse.lowest - 0.002).abs() < 1e-3, "{morse:?}");
        let spring = limit(&|r| [0.2 * (r - 2.8).powi(2), 0.4 * (r - 2.8)]);
        assert_eq!(spring.energy, f64::INFINITY);
        assert_eq!(limit(&|r| [-0.01 * r, -0.01]).energy, f64::NEG_INFINITY);
        assert!(ProductLimit::find(&mut |_| None, 0.01, [root * CROSSING, 1.0]).is_none());
    }

    /// The path of this bond has a rate that is 37 times too large at 300 K.
    #[test]
    fn every_level_of_a_bond_has_its_exact_rate() {
        for outward in [1.0, -1.0] {
            let (bond, calls) = bond(WIDE, outward);
            assert!(calls < 250, "{calls}");
            assert_levels(
                &bond,
                0.0,
                1,
                &[
                    (0.007_306_894, 7.391_486_7e-12),
                    (0.019_957_675, 1.958_895_9e-5),
                    (0.032_301_612, 32.174_846),
                    (0.044_135_147, 91.139_162),
                    (0.055_396_688, 0.926_071_32),
                ],
            );
            assert_levels(
                &bond,
                12.0,
                0,
                &[
                    (0.001_547_646, 5.014_139_9e-18),
                    (0.014_020_809, 3.520_911e-10),
                    (0.026_478_161, 0.120_605_99),
                    (0.038_605_757, 9.639_587_2),
                    (0.050_214_059, 81.262_651),
                ],
            );
        }
    }

    /// The product is open far inside the wall of the reactant.
    #[test]
    fn a_product_with_a_soft_wall_has_the_exact_rates() {
        let shape = [0.190_245, 2.0, 0.04, 1.0];
        for outward in [1.0, -1.0] {
            let (bond, _) = bond_of(shape, [NONE; 2], outward, 0.155);
            assert!(bond.samples.as_ref().unwrap().wall.len() > 1);
            let levels = bond.level_rates(0.0).unwrap();
            for (number, exact) in [
                (3, 2.700_509e-5),
                (4, 10.373_93),
                (5, 54.891_45),
                (7, 54.172_73),
                (9, 8.627_782),
            ] {
                let found = levels[number];
                let miss = (found.rate() - exact).abs();
                assert!(found.rate_error() < 5e-3 * exact, "{found:?}");
                assert!(
                    miss < found.rate_error() + 1e-3 * exact,
                    "{found:?} {exact}"
                );
            }
        }
    }

    /// Two atoms at one place would have less energy than the level, so its rate depends on how
    /// the product goes on there.
    #[test]
    fn a_product_without_a_wall_has_no_rate_above_its_top() {
        let shape = [0.190_245, 1.331_23, 0.024_706, 0.246_33];
        let (bond, _) = bond_of(shape, [NONE; 2], 1.0, 0.15);
        let levels = bond.level_rates(0.0).unwrap();
        assert_eq!(levels[4].product, Product::Open);
        assert!(levels[4].rate_error() < 5e-3 * levels[4].rate());
        for level in &levels[5..] {
            assert_eq!(level.product, Product::Failed, "{level:?}");
        }
        // The rotation is a wall.
        let turning = bond.level_rates(24.0 * 25.0).unwrap()[3];
        assert_eq!(turning.product, Product::Open);
    }

    #[test]
    fn a_level_below_the_limit_of_the_product_is_closed() {
        let (bond, _) = bond(WIDE, 1.0);
        let lowest = bond.level_rates(0.0).unwrap()[0];
        assert!(lowest.level.energy < limit(&bond));
        assert_eq!(lowest.product, Product::Closed);
        assert_eq!((lowest.rate(), lowest.rate_error()), (0.0, 0.0));
        assert!(lowest.log_weight().is_none());
        let row = bond.at_energy(lowest.level.energy, 0.0);
        assert!(
            matches!(row, AtAnEnergy::Closed { limit: at } if (at - limit(&bond)).abs() < 1e-6)
        );
        // The rotation lifts it over the limit.
        let lifted = bond.level_rates(12.0 * 13.0).unwrap()[0];
        assert_eq!(lifted.product, Product::Open);
        let found = lifted.log_weight().unwrap();
        assert!((found.log - (2.0 * PI * 5.014_139_9e-18).ln()).abs() < 2e-3);
        assert!(found.error < 1e-2);
    }

    fn open(row: AtAnEnergy) -> Probability {
        match row {
            AtAnEnergy::Open(found, _) => found,
            _ => panic!("the product is open"),
        }
    }

    #[test]
    fn a_row_has_the_rate_of_its_level() {
        let (bond, _) = bond([NONE; 2], 1.0);
        for square in [0.0, 156.0] {
            let levels = bond.level_rates(square).unwrap();
            let lowest = levels[0].level.energy;
            let row = bond.at_energy(0.9 * lowest, square);
            assert!(matches!(row, AtAnEnergy::BelowTheLevels(level) if level.number == 0));
            let pairs = levels.windows(2);
            for pair in pairs.filter(|pair| pair[0].product == Product::Open) {
                let [lower, upper] = [pair[0], pair[1]];
                let own = lower.log_weight().unwrap();
                let [from, to] = [lower.level.energy, upper.level.energy];
                let at = |part: f64| open(bond.at_energy(from + part * (to - from), square));
                let row = at(0.0);
                assert!((row.log - own.log).abs() < 1e-6 && (row.error - own.error).abs() < 1e-6);
                assert!(row.between.is_none());
                let row = at(0.3);
                let around = row.between.unwrap().map(|level| level.number);
                assert_eq!(around, [lower.level.number, upper.level.number]);
                assert!(row.error > own.error);
                // Next to the level the row goes to its rate.
                let near = at(0.011).log - own.log;
                assert!(near.abs() < 1.0, "{near} {lower:?}");
            }
        }
        assert!(matches!(bond.at_energy(0.2, 0.0), AtAnEnergy::Failed));
    }

    /// `ln N(E)` at a coupling of 10 per cm, 0.3 and 0.6 of the way between two levels. The levels
    /// were moved there with a hard inner wall and with a flat piece at the minimum.
    #[test]
    fn a_row_between_two_levels_is_that_of_a_bond_with_a_moved_wall() {
        let exact = [
            (0.0, 1, 0.011_101_635, [-35.250, -35.246]),
            (0.0, 1, 0.014_896_715, [-31.019, -31.016]),
            (0.0, 2, 0.023_659_793, [-10.826, -10.831]),
            (0.0, 2, 0.027_362_764, [-17.115, -17.117]),
            (0.0, 3, 0.035_849_874, [-11.329, -11.328]),
            (12.0, 0, 0.005_289_448, [-45.608, -45.586]),
            (12.0, 0, 0.009_031_320, [-41.075, -41.064]),
            (12.0, 2, 0.033_753_491, [-13.902, -13.904]),
        ];
        for outward in [1.0, -1.0] {
            let (bond, _) = bond(WIDE, outward);
            for (momentum, number, energy, logs) in exact {
                let energy = limit(&bond) + energy;
                let row = bond.at_energy(energy, momentum * (momentum + 1.0));
                let AtAnEnergy::Open(found, Some(density)) = row else {
                    panic!("{number}: the product is open");
                };
                assert_eq!(found.between.unwrap()[0].number, number);
                let log = found.log + density - 2.0 * (HARTREE_CM / 10.0).ln();
                assert!(found.error < 0.05, "{number}: {}", found.error);
                for exact in logs {
                    let miss = (log - exact).abs();
                    assert!(miss < found.error + 2e-3, "{number}: {log} {exact}");
                }
            }
        }
    }

    /// The samples end before the wall of the product is high enough for the upper levels, and the
    /// error has what the missing part can change. The product is an exponential, so the test knows
    /// how it goes on.
    #[test]
    fn a_low_wall_is_a_part_of_the_error() {
        let shape = [0.237_758_57, 0.855_724_2, 0.029_937_639, 0.892_591_78];
        let (bond, _) = bond_of(shape, [NONE; 2], 1.0, 0.2);
        let mut grids = bond.grids(0.0);
        let fine = &mut grids[0];
        assert!(fine.wall.is_empty());
        let ends = [fine.bottom(), bond.highest];
        let levels: Vec<Bound> = [9, 13, 14, 15]
            .map(|number| fine.level(number, ends, ends[0]).unwrap())
            .into();
        let sampled: Vec<[f64; 2]> = levels
            .iter()
            .map(|level| fine.overlap(level).unwrap())
            .collect();
        let deep: Vec<f64> = levels
            .iter()
            .map(|level| fine.behind_the_wall(level.energy))
            .collect();
        let [first, second, third] = [0, 1, 2].map(|k| fine.product[k]);
        let ratio = (first - second) / (second - third);
        let (mut value, mut rise) = (first, first - second);
        while fine.wall.len() < 200 {
            rise *= ratio;
            value += rise;
            fine.wall.push(value);
        }
        for ((level, [found, error]), deep) in levels.iter().zip(sampled).zip(deep) {
            let [exact, _] = fine.overlap(level).unwrap();
            assert!(
                (found - exact).abs() <= error + 1e-9,
                "{found} {error} {exact}"
            );
            assert_eq!(deep < DEEP - 0.5, error > 1e-9, "{deep} {error}");
        }
    }

    #[test]
    fn the_rate_of_any_rotation_is_the_mean_of_its_levels() {
        let (bond, _) = bond(WIDE, 1.0);
        let energy = limit(&bond) + 0.04;
        let levels = bond.turning_levels(energy).unwrap();
        let [mut rate, mut sum] = [0.0; 2];
        for own in &levels {
            rate += own.rate.rate() / own.change;
            sum += 1.0 / own.change;
        }
        let found = open(bond.at_energy_of_any_rotation(energy));
        assert!((found.log - (2.0 * PI * rate / sum).ln()).abs() < 1e-9);
        assert!(found.error < 1e-2);
        let lowest = bond.level_rates(0.0).unwrap()[0].level.energy;
        assert!(matches!(
            bond.at_energy_of_any_rotation(0.9 * lowest),
            AtAnEnergy::BelowTheLevels(_)
        ));
        assert!(matches!(
            bond.at_energy_of_any_rotation(1.001 * lowest),
            AtAnEnergy::Closed { .. }
        ));
    }

    #[test]
    fn the_overlap_has_its_sign() {
        for outward in [1.0, -1.0] {
            let (bond, _) = bond(WIDE, outward);
            let levels = bond.level_rates(0.0).unwrap();
            let signs = [-1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0];
            for (found, sign) in levels[1..].iter().zip(signs) {
                assert!(found.overlap_error < 1e-3 * found.overlap.abs());
                assert_eq!(found.overlap.signum(), sign, "{found:?}");
            }
        }
    }

    #[test]
    fn every_level_turns_to_the_energy_of_a_row() {
        let (bond, _) = bond(WIDE, 1.0);
        let energy = limit(&bond) + 0.04;
        let found = bond.turning_levels(energy).unwrap();
        assert_eq!(found.len(), 4);
        for (number, one) in found.iter().enumerate() {
            assert_eq!(one.rate.level.number, number);
            let at = |square: f64| bond.level_rates(square).unwrap()[number];
            let own = at(one.square);
            assert!((own.level.energy - energy).abs() < 1e-7);
            assert!((own.overlap - one.rate.overlap).abs() < 1e-6 * own.overlap.abs());
            let [less, more] = [one.square - 0.5, one.square + 0.5].map(at);
            let change = more.level.energy - less.level.energy;
            assert!((change - one.change).abs() < 1e-3 * change);
        }
    }

    /// The noise of an energy and of a slope reaches all samples, also those behind the curves.
    #[test]
    fn a_copy_with_noise_has_other_rates() {
        for outward in [1.0, -1.0] {
            let (bond, _) = bond([NONE, [0.012, 2.6, 0.01]], outward);
            let rates = |energies: [f64; 2], slope: f64| {
                let noisy = bond.with_noise(energies, slope, &mut Signs::new(1));
                noisy.level_rates(0.0).unwrap()
            };
            let levels = bond.level_rates(0.0).unwrap();
            let same = rates([0.0; 2], 0.0);
            for noisy in [
                rates([0.0; 2], 1e-6),
                rates([1e-6, 0.0], 0.0),
                rates([0.0, 1e-6], 0.0),
            ] {
                for ((own, same), noisy) in levels.iter().zip(&same).zip(&noisy).skip(1) {
                    assert_eq!(own.overlap, same.overlap);
                    let change = (noisy.overlap / own.overlap - 1.0).abs();
                    assert!(change > 0.0 && change < 0.05, "{change}");
                }
            }
        }
    }

    /// The samples of the curves alone are enough where the curves are smooth.
    #[test]
    fn a_bond_without_more_samples_has_rates() {
        let (mut bond, _) = bond([NONE; 2], 1.0);
        let levels = bond.level_rates(156.0).unwrap();
        bond.samples = None;
        bond.steps = OnceCell::new();
        let plain = bond.level_rates(156.0).unwrap();
        for (own, plain) in levels.iter().zip(plain).skip(1) {
            let miss = (own.overlap / plain.overlap - 1.0).abs();
            assert!(miss < 1e-4, "{own:?} {plain:?}");
        }
    }

    /// An engine can fail just past the bond. The limit of the product then comes from what is
    /// known before.
    #[test]
    fn a_product_that_ends_past_the_bond_has_rates() {
        let (mut bond, _) = bond([NONE; 2], 1.0);
        let levels = bond.level_rates(156.0).unwrap();
        let all = bond.samples.take().unwrap();
        let (last, omega) = (all.near.last().unwrap().place, bond.omega);
        for known in [0, 1, 2, 3, 6] {
            let mut left = known;
            let mut state = |distance: f64| {
                let place = distance * omega.sqrt();
                if place > last + 1e-9 {
                    if left == 0 {
                        return None;
                    }
                    left -= 1;
                }
                let root = MASS.sqrt();
                let bottom = curves(STEEP, [NONE; 2], 1.83)[0][0];
                let part = |[value, slope]: [f64; 2]| [value - bottom, slope / root];
                Some(curves(STEEP, [NONE; 2], CROSSING + distance / root).map(part))
            };
            bond.sample_for_rates(&mut state);
            for (own, cut) in levels.iter().zip(bond.level_rates(156.0).unwrap()).skip(1) {
                let miss = (own.rate() - cut.rate()).abs();
                assert!(
                    miss < cut.rate_error() + own.rate_error(),
                    "{known}: {own:?} {cut:?}"
                );
            }
        }
    }

    /// The bump is narrower than the distance of two samples, which is 0.024 bohr.
    #[test]
    fn a_narrow_bump_gets_more_samples() {
        let (smooth, _) = bond([NONE; 2], 1.0);
        let (bond, _) = bond([NONE, [0.012, 2.6, 0.01]], 1.0);
        for (bond, more) in [(&smooth, 0..1), (&bond, 10..100)] {
            let samples = bond.samples.as_ref().unwrap().near.len();
            let added = samples - bond.curves[0].values.len();
            assert!(more.contains(&added), "{added}");
        }
        assert_levels(
            &bond,
            12.0,
            1,
            &[
                (0.012_094_010, 8.204_429_9e-6),
                (0.025_130_891, 8.282_958_3e-2),
                (0.037_541_480, 13.936_896),
                (0.049_325_601, 97.121_592),
            ],
        );
        let [with, without] =
            [&bond, &smooth].map(|bond| bond.level_rates(156.0).unwrap()[2].rate());
        assert!((with / without).ln().abs() > 0.1, "{with} {without}");
    }

    /// Couplings that grow, that vanish next to the crossing, and that have a peak narrower than the
    /// distance of two samples. The exact rates have the coupling inside the integral, from
    /// Numerov's method and from the Green's function of the product, which agree within 1e-3.
    #[test]
    fn a_coupling_that_changes_along_the_bond_has_the_exact_rates() {
        type Coupling = fn(f64) -> [f64; 2];
        let grows: Coupling = |r| {
            let value = (2.5 * (r - CROSSING)).exp();
            [value, 2.5 * value]
        };
        let turns: Coupling = |r| [(r - CROSSING - 0.02) / 0.1, 10.0];
        let narrow: Coupling = |r| {
            let u = (r - 2.5) / 0.01;
            let peak = 2.0 * (-u * u).exp();
            [1.0 + peak, -2.0 * u / 0.01 * peak]
        };
        for (coupling, more, exact) in [
            (
                grows,
                0..3,
                [2.243_458e-7, 2.772_357_6e-2, 8.456_246, 89.229_82, 2.421_79],
            ),
            (
                turns,
                0..1,
                [7.434_28e-10, 1.983_724e-4, 0.121_332, 2.799_594, 1.364_19],
            ),
            (
                narrow,
                4..100,
                [2.102_844e-7, 2.747_271e-2, 8.991_105, 105.887_2, 6.470_09],
            ),
        ] {
            for outward in [1.0, -1.0] {
                let (mut bond, _) = bond([NONE; 2], outward);
                let plain = bond.samples.as_ref().unwrap().near.len();
                let root = MASS.sqrt();
                let place = |distance: f64| CROSSING + outward * distance / root;
                let part = |[value, slope]: [f64; 2]| [value, outward * slope / root];
                bond.sample_with_coupling(
                    &mut |distance| Some(curves(STEEP, [NONE; 2], place(distance)).map(part)),
                    &mut |distance| Some(part(coupling(place(distance)))),
                )
                .unwrap();
                let added = bond.samples.as_ref().unwrap().near.len() - plain;
                assert!(more.contains(&added), "{added}");
                let energies = [
                    0.005_325_436,
                    0.018_585_276,
                    0.031_221_498,
                    0.043_234_102,
                    0.054_623_087,
                ];
                let exact: Vec<_> = energies.into_iter().zip(exact).collect();
                assert_levels(&bond, 0.0, 1, &exact);
            }
        }
    }

    /// A surface can end where its states go on.
    #[test]
    fn a_coupling_without_a_number_leaves_the_bond_without_samples() {
        let (mut bond, _) = bond([NONE; 2], 1.0);
        let states = |distance: f64| {
            let place = CROSSING + distance / MASS.sqrt();
            let part = |[value, slope]: [f64; 2]| [value, slope / MASS.sqrt()];
            Some(curves(STEEP, [NONE; 2], place).map(part))
        };
        let ended = bond.sample_with_coupling(&mut states.clone(), &mut |distance| {
            (distance < 0.0).then_some([1.0, 0.0])
        });
        assert!(ended.is_none());
    }

    /// The product rises so fast at the inner end that the longer steps are too long for it there.
    #[test]
    fn a_steep_wall_keeps_the_sign_of_the_overlap() {
        for (decay, highest) in [(5.0, 0.05), (6.0, 0.07), (7.0, 0.05), (8.0, 0.05)] {
            let shape = [0.098_829_16, 1.204_403_1, 0.017_634_372, decay];
            let narrow = [0.012_924_622, 2.069_334_5, 0.03];
            let (bond, _) = bond_of(shape, [NONE, narrow], 1.0, highest);
            for level in &bond.level_rates(2.0).unwrap()[1..5] {
                assert!(
                    level.rate_error() < 1e-2 * level.rate(),
                    "{decay}: {level:?}"
                );
            }
        }
    }

    /// A curve that jumps never fits its neighbours, and the search for more samples ends.
    #[test]
    fn a_curve_that_jumps_has_rates() {
        let steep = [0.004, 2.65, 1e-3];
        let (bond, calls) = bond([NONE, steep], 1.0);
        assert!(calls < 272 + MOST_ADDED, "{calls}");
        let levels = bond.level_rates(0.0).unwrap();
        assert!(levels[1..].iter().all(|one| one.overlap_error.is_finite()));
    }

    #[test]
    fn the_product_goes_on_to_its_limit() {
        let at = |x: f64, power: f64| {
            [
                0.3 + 2.0 * x.powf(-power),
                -2.0 * power * x.powf(-power - 1.0),
            ]
        };
        let samples = |of: &dyn Fn(f64) -> [f64; 2]| {
            Samples::new((0..15).map(|i| 1.2_f64.powi(i)).map(|x| (x - 1.0, of(x))))
        };
        for power in [1.0, 4.0, 6.0] {
            let found = beyond(&samples(&|x| at(x, power)), [1.0, 1.0]);
            let Beyond::Limit { limit, power: own } = found else {
                panic!("a limit");
            };
            assert!(
                (limit - 0.3).abs() < 1e-2 * 2.0 * 12.8_f64.powf(-power),
                "{limit}"
            );
            assert!((own - power).abs() < 0.05 * power, "{own}");
        }
        // Noise after the end of the product, and one without an end.
        let noisy = |x: f64| [0.3 + 1e-5 * (7.0 * x).sin(), 1e-3 * (5.0 * x).cos()];
        assert!(matches!(
            beyond(&samples(&noisy), [1.0, 1.0]),
            Beyond::Limit { limit, .. } if (limit - 0.3).abs() < 2e-2
        ));
        let falls = |x: f64| [-x, -1.0];
        assert!(matches!(
            beyond(&samples(&falls), [1.0, 1.0]),
            Beyond::Tangent
        ));
    }
}
