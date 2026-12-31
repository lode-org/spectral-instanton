//! Exact golden-rule rate of two coupled coordinates into a product that is open.
//!
//! Each level `n` of the reactant feeds a wave in the product,
//! ```text
//! (E_n - H) psi = D phi_n,   k_n = flux of psi through a line that it only crosses outwards,
//! ```
//! and the rate is the mean of `k_n` over the levels. What a barrier of the product sends back is in
//! `psi`, so nothing is assumed about a first pass.
//!
//! The first axis points from the reactant to the way out. Behind the line it turns into the complex
//! plane, where outgoing waves die out, so the grid can end there. Across the axis each point has
//! the lowest vibrations of its own slice. Along it the equation is solved with Numerov's formula by
//! elimination from the reactant outwards. That keeps the digits of a wave that is smaller than the
//! rounding error of its source, which an overlap would lose.
//!
//! The same waves give the next order in the coupling. To all orders the levels are the poles `z` of
//! the matrix `E_n delta_nm + S_nm(z)` with `S_nm(E_n) = <D phi_m | psi_n>`, and `dS_nn/dz` is minus
//! the integral of `psi_n^2` along the axis.
//!
//! Three runs show the error: one with a shorter step and more vibrations, and one with the line
//! farther out, a longer end and the axis turned.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::f64::consts::PI;
use std::ops::Range;

use faer::linalg::matmul::matmul;
use faer::linalg::solvers::SolveCore;
use faer::{c64, Accum, Conj, Mat, MatRef, Par, Side};
use rayon::prelude::*;
use rgsafemath_core::{exp_certified, ln_certified};
use serde::Serialize;

use super::coupled_levels::ReactantLevels;
use super::diabatic::Diabatic;
use super::known_rate::KnownRate;
use crate::diabatic_states::Polynomial;
use crate::error::SiError;
use crate::units::KB_HARTREE;
use crate::workflow::Refusal;

/// Largest error of `ln k` with which a rate is given.
const LARGEST_ERROR: f64 = 0.02;
/// Least error. Rates of models whose exact rate is known were off by up to 0.0007.
const LEAST_ERROR: f64 = 1e-3;

/// Levels go up to this many `k_B T` above the pass. The share of the last [`LAST`] of them is in the
/// error. A small share of some levels says nothing about the next ones: one that meets a level of
/// the product can have 1000 times their part.
const TOP: f64 = 15.0;
const LAST: f64 = 3.0;

/// Least kinetic energy at the line, in hartree.
const DEEP: f64 = 0.01;
/// How far above the levels a place still belongs to the region that they reach, in hartree.
const REACHED: f64 = 0.03;
/// Angle by which the axis turns into the complex plane.
const THETA: f64 = 0.5;
/// Decay of the wave until the grid ends, as an exponent.
const DECAY: f64 = 9.0;

/// Steps along and across the axis, in the shortest wave length over `2 pi`.
const STEP_ALONG: f64 = 0.28;
const STEP_ACROSS: f64 = 2.2;
/// How much shorter the steps of the second run are. The error of `ln k` goes with the fourth power of
/// the step along the axis.
const FINER: f64 = 1.22;
/// Energies above the levels at which a slice ends, and at which it is cut off.
const CEILING: f64 = 0.25;
const LID: f64 = 0.2;
/// What lies beyond the region that the levels reach, in mass-weighted bohr.
const MARGIN: f64 = 25.0;
/// Least vibrations of a slice of the reactant.
const LEAST_OF_REACTANT: usize = 16;
/// Part of the largest value of a level below which its tail comes from the equation itself.
const TAIL: f64 = 1e-5;

/// Two levels of the reactant that are closer count as this far apart, in hartree.
const LEAST_APART: f64 = 1e-9;

/// Decay of a level of the reactant behind which it has no part, as an exponent.
const GONE: f64 = 12.0;
/// Angles between the axis and the way out that are tried.
const TURNS: [f64; 9] = [0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0];
/// Sizes of the box for the region that the levels reach.
const BOXES: [f64; 3] = [1.0, 1.7, 3.0];

/// Cells to each side of the grid of the search for the way out.
const HALF: usize = 80;
const MOST_BOXES: usize = 24;
/// Most levels, and most multiplications of the first run.
const MOST_LEVELS: usize = 500;
const MOST_WORK: f64 = 2e11;

/// Largest part of a temperature without widths at which they are tried again.
const COLDER: f64 = 0.8;

/// What a file says about the outgoing waves of its states, or what they gave.
pub(super) enum ByWaves {
    /// The states have another number of coordinates, several wells or a rate that is known without
    /// the waves.
    NotThese,
    SwitchedOff,
    /// With the highest temperature that they hold for.
    Widths(Vec<(f64, Result<AllWidths, SiError>)>),
}

impl ByWaves {
    pub const NOT_CHECKED: &'static str =
        "outgoing_waves is off, so nothing has checked what comes back from the product";

    pub fn new(states: &Diabatic, temperatures: &[f64], is_on: bool) -> Self {
        if !states.can_have_waves() {
            return Self::NotThese;
        }
        if !is_on {
            return Self::SwitchedOff;
        }
        let waves = states.waves();
        let frequencies = &states.frequencies[0];
        let mut left = temperatures.to_vec();
        left.sort_by(|a, b| b.total_cmp(a));
        let way = match waves.way_out(frequencies) {
            Ok(way) => way,
            Err(error) => return Self::Widths(vec![(f64::INFINITY, Err(error))]),
        };
        let mut found: Vec<(f64, Result<AllWidths, SiError>)> = Vec::new();
        for hottest in left {
            let is_near = |(last, _): &(f64, _)| hottest > COLDER * last;
            if found.last().is_some_and(is_near) {
                continue;
            }
            let widths = waves.widths(&way, frequencies, 1.0 / (KB_HARTREE * hottest));
            let is_done = widths.is_ok();
            found.push((hottest, widths));
            if is_done {
                break;
            }
        }
        Self::Widths(found)
    }

    /// The rate at `temperature`, or `None` when the waves were not looked at.
    pub fn rate(&self, temperature: f64) -> Option<Result<WaveRate, SiError>> {
        let Self::Widths(found) = self else {
            return None;
        };
        let (_, widths) = found
            .iter()
            .rev()
            .find(|(hottest, _)| temperature <= *hottest)?;
        Some(match widths {
            Ok(widths) => widths.rate(1.0 / (KB_HARTREE * temperature)),
            Err(error) => Err(no_rate(&error.to_string())),
        })
    }
}

impl WaveRate {
    pub fn known(&self) -> KnownRate {
        KnownRate {
            source: "outgoing-waves",
            ln_rate: self.log,
            error: self.log_error(),
            is_exact: true,
        }
    }
}

/// One of the three runs.
struct Settings {
    finer: f64,
    /// Energy above the levels up to which the vibrations of a slice are taken, in hartree.
    cut: f64,
    least: usize,
    /// How much later the line comes, in wave lengths.
    later: f64,
    farther: f64,
    /// By how much the axis misses the way out.
    turn: f64,
    most_functions: usize,
}

const MAIN: Settings = Settings {
    finer: 1.0,
    cut: 0.07,
    least: 24,
    later: 0.15,
    farther: 1.0,
    turn: 0.0,
    most_functions: 900,
};
const RUNS: [Settings; 3] = [
    MAIN,
    Settings {
        finer: FINER,
        cut: 0.09,
        least: 30,
        most_functions: 700,
        ..MAIN
    },
    Settings {
        later: 0.3,
        farther: 1.3,
        turn: 0.07,
        ..MAIN
    },
];

/// The states, with two masses in atomic units and the minimum of the reactant.
#[derive(Clone, Copy)]
pub(super) struct Waves<'a> {
    pub reactant: &'a Polynomial,
    pub product: &'a Polynomial,
    pub coupling: &'a Polynomial,
    pub masses: &'a [f64],
    pub minimum: &'a [f64],
}

/// The rate and the parts of its error.
#[derive(Clone, Copy, Debug)]
pub(super) struct WaveRate {
    /// `ln k` in atomic units.
    pub log: f64,
    step: f64,
    end: f64,
    top: f64,
    /// Sum of the sizes of all parts of the next order in the coupling, over the rate.
    pub next_order: f64,
}

impl WaveRate {
    pub fn log_error(&self) -> f64 {
        (self.step + self.end + self.top).max(LEAST_ERROR)
    }
}

/// The calculation with outgoing waves in a row, or why the row has no rate from it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OutgoingWavesRecord {
    /// Parts of `ln_rate_error`: the change with a shorter step and more vibrations, the one with
    /// another end, and the share of the highest levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_step_change: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_end_change: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub share_of_highest: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Refusal>,
}

impl OutgoingWavesRecord {
    pub(super) fn new(found: &Result<WaveRate, SiError>) -> Self {
        match found {
            Ok(rate) => Self {
                ln_step_change: Some(rate.step),
                ln_end_change: Some(rate.end),
                share_of_highest: Some(rate.top),
                refusal: None,
            },
            Err(error) => Self {
                refusal: Some(super::refused(error)),
                ..Self::default()
            },
        }
    }
}

/// The rates of the levels from one run.
#[derive(Clone, Debug)]
struct Widths {
    /// All levels, above the minimum of the reactant.
    levels: Vec<f64>,
    /// Of the first of them, in atomic units.
    rates: Vec<f64>,
    next_orders: Vec<NextOrder>,
}

/// What the next order in the coupling does to one level.
#[derive(Clone, Debug)]
struct NextOrder {
    /// Shift of its energy.
    shift: f64,
    /// Change of its rate because the wave depends on the energy. It is large next to a narrow level
    /// of the product.
    own: f64,
    /// Change of its rate by the mixing with each level, times the distance of both.
    mixing: Vec<f64>,
}

/// The rates of the levels from the three runs, which hold for all temperatures up to the hottest.
#[derive(Clone, Debug)]
pub(super) struct AllWidths {
    runs: [Widths; 3],
    hottest: f64,
}

fn no_rate(reason: &str) -> SiError {
    SiError::runtime(reason)
}

impl Widths {
    /// `ln k`, and the share of the levels in the last `within` of the energy.
    fn rate(&self, beta: f64, within: f64) -> (f64, f64) {
        let lowest = self.levels[0];
        let weight = |level: &f64| exp_certified(-beta * (level - lowest));
        let partition: f64 = self.levels.iter().map(weight).sum();
        let parts = self.levels.iter().zip(&self.rates);
        let parts: Vec<f64> = parts.map(|(level, rate)| weight(level) * rate).collect();
        let last = self.levels[self.rates.len() - 1] - within;
        let sum: f64 = parts.iter().sum();
        let high = self.levels.iter().zip(&parts);
        let high: f64 = high
            .filter(|(level, _)| **level > last)
            .map(|(_, own)| own)
            .sum();
        (ln_certified(sum / partition), high / sum)
    }

    /// The next order in the coupling over the rate, as the sum of the sizes of its parts. The parts of
    /// two levels that mix are one part, because they cancel where the levels meet.
    fn next_order(&self, beta: f64) -> f64 {
        let levels = &self.levels;
        let weight: Vec<f64> = (levels.iter())
            .map(|level| exp_certified(-beta * (level - levels[0])))
            .collect();
        let known = self.next_orders.iter().zip(&weight);
        let mean = known.map(|(own, p)| p * own.shift).sum::<f64>() / weight.iter().sum::<f64>();
        let size = |n: usize| {
            let own = &self.next_orders[n];
            let pairs = (0..levels.len()).filter(|m| *m > n).map(|m| {
                let other = self.next_orders.get(m);
                let back = other.map_or(0.0, |other| weight[m] * other.mixing[n]);
                let apart = (levels[m] - levels[n]).max(LEAST_APART);
                (back - weight[n] * own.mixing[m]) / apart
            });
            let by_shift = beta * (mean - own.shift) * self.rates[n] * weight[n];
            (weight[n] * own.own + pairs.sum::<f64>()).abs() + by_shift.abs()
        };
        let all: f64 = (0..self.next_orders.len()).map(size).sum();
        let rates = self.rates.iter().zip(&weight);
        all / rates.map(|(rate, p)| rate * p).sum::<f64>()
    }
}

impl AllWidths {
    pub fn rate(&self, beta: f64) -> Result<WaveRate, SiError> {
        let [main, step, end] =
            (self.runs.each_ref()).map(|run| run.rate(beta, LAST / self.hottest));
        // The rate at a step of zero.
        let change = (step.0 - main.0) / (1.0 - FINER.powi(-4));
        let rate = WaveRate {
            log: main.0 + change,
            step: change.abs(),
            end: (end.0 - main.0).abs(),
            top: main.1,
            next_order: (self.runs.iter())
                .map(|run| run.next_order(beta))
                .fold(0.0, f64::max),
        };
        let error = rate.log_error();
        // Also refuses one that is not a number.
        if error <= LARGEST_ERROR && rate.log.is_finite() {
            return Ok(rate);
        }
        Err(no_rate(&format!(
            "the error of ln k from the outgoing waves is {error:.2}, and at most {LARGEST_ERROR} \
             is accepted"
        )))
    }
}

/// A polynomial in two coordinates, by the power of the second one and then that of the first.
struct Turned(Vec<Vec<f64>>);

impl Turned {
    fn new(of: &Polynomial, waves: &Waves, angle: f64, bottom: f64) -> Self {
        let (sin, cos) = angle.sin_cos();
        let scale = [waves.masses[0].sqrt(), waves.masses[1].sqrt()];
        let directions = [
            cos / scale[0],
            -sin / scale[0],
            sin / scale[1],
            cos / scale[1],
        ];
        let mut own = vec![vec![0.0]];
        for (powers, coefficient) in of.turned(waves.minimum, &directions) {
            let (i, j) = (powers[0], powers[1]);
            if own.len() <= j {
                own.resize(j + 1, vec![0.0]);
            }
            if own[j].len() <= i {
                own[j].resize(i + 1, 0.0);
            }
            own[j][i] += coefficient;
        }
        own[0][0] -= bottom;
        Self(own)
    }

    /// The coefficients of the polynomial in the second coordinate.
    fn across(&self, u: f64) -> Vec<f64> {
        self.0.iter().map(|own| value(own, u)).collect()
    }

    fn across_complex(&self, u: c64) -> Vec<c64> {
        let own = self.0.iter();
        own.map(|own| {
            let start = c64::new(0.0, 0.0);
            own.iter().rev().fold(start, |sum, c| sum * u + c)
        })
        .collect()
    }

    fn at(&self, [u, v]: [f64; 2]) -> f64 {
        value(&self.across(u), v)
    }
}

fn value(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

fn value_complex(coefficients: &[c64], x: f64) -> c64 {
    let start = c64::new(0.0, 0.0);
    coefficients.iter().rev().fold(start, |sum, c| sum * x + c)
}

/// Where the wave leaves.
#[derive(Clone, Copy, Debug)]
pub(super) struct Way {
    /// Highest energy on the way.
    high: f64,
    /// A place behind all wells and barriers, from the minimum of the reactant, mass-weighted.
    exit: [f64; 2],
    /// Energy of the product below which the line lies.
    below: f64,
}

struct Step {
    cost: f64,
    place: usize,
}

impl PartialEq for Step {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Step {}

impl PartialOrd for Step {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Step {
    /// The cheapest step is the largest one, which the heap gives first.
    fn cmp(&self, other: &Self) -> Ordering {
        let cost = other.cost.total_cmp(&self.cost);
        cost.then_with(|| other.place.cmp(&self.place))
    }
}

/// The well that the way down from `start` ends in, or `None` when it falls below `stop`.
fn downhill(product: &Turned, start: [f64; 2], stop: f64) -> Option<f64> {
    const NEAR: f64 = 0.05;
    let mut q = start;
    let mut energy = product.at(q);
    let mut length: f64 = 2.0;
    for _ in 0..20_000 {
        let slope = [[NEAR, 0.0], [0.0, NEAR]].map(|[a, b]| {
            let sides = [[q[0] + a, q[1] + b], [q[0] - a, q[1] - b]].map(|q| product.at(q));
            (sides[0] - sides[1]) / (2.0 * NEAR)
        });
        let size = slope[0].hypot(slope[1]);
        if size < 1e-9 || length < 1e-3 {
            return Some(energy);
        }
        let next = [0, 1].map(|i| q[i] - length * slope[i] / size);
        let below = product.at(next);
        if below < energy {
            (q, energy) = (next, below);
            length = (1.3 * length).min(4.0);
        } else {
            length *= 0.4;
        }
        if energy < stop {
            return None;
        }
    }
    Some(energy)
}

const AROUND: [(isize, isize); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

impl Waves<'_> {
    fn bottom(&self) -> f64 {
        self.reactant.energy(self.minimum)
    }

    fn surfaces(&self, angle: f64) -> [Turned; 2] {
        [self.reactant, self.product].map(|own| Turned::new(own, self, angle, self.bottom()))
    }

    /// The way of least action, on the lower one of both states, from the reactant to a place where
    /// the product lies below all of its wells and goes on falling.
    pub fn way_out(&self, frequencies: &[f64]) -> Result<Way, SiError> {
        const SIDE: usize = 2 * HALF + 1;
        let zero_point = 0.5 * frequencies.iter().sum::<f64>();
        let across = 0.5 * frequencies.iter().copied().fold(0.0, f64::max);
        let [reactant, product] = self.surfaces(0.0);
        let reached = zero_point + REACHED;

        let mut box_: f64 = 20.0;
        let around = |radius: f64| {
            let angles = (0..72).map(|k| 2.0 * PI * f64::from(k) / 72.0);
            let own = angles.map(|a| reactant.at([radius * a.cos(), radius * a.sin()]));
            own.fold(f64::INFINITY, f64::min)
        };
        while around(box_) < reached {
            box_ *= 1.15;
            if box_ > 1e5 {
                return Err(no_rate("the reactant is open"));
            }
        }
        let mut met = f64::INFINITY;
        for _ in 0..MOST_BOXES {
            let cell = box_ / HALF as f64;
            let at = |i: usize| (i as f64 - HALF as f64) * cell;
            let grid = |of: &Turned| -> Vec<f64> {
                let rows = (0..SIDE).map(|i| of.across(at(i)));
                rows.flat_map(|row| (0..SIDE).map(move |j| value(&row, at(j))))
                    .collect()
            };
            let (a, b) = (grid(&reactant), grid(&product));
            let next = |place: usize, (di, dj): (isize, isize)| {
                let i = (place / SIDE)
                    .checked_add_signed(di)
                    .filter(|i| *i < SIDE)?;
                let j = (place % SIDE)
                    .checked_add_signed(dj)
                    .filter(|j| *j < SIDE)?;
                Some(i * SIDE + j)
            };
            let is_well = |place: usize| {
                b[place] < reached
                    && AROUND
                        .iter()
                        .all(|step| next(place, *step).is_some_and(|other| b[place] <= b[other]))
            };
            let wells = (0..SIDE * SIDE).filter(|place| is_well(*place));
            let well = wells.map(|place| b[place]).fold(met, f64::min);
            let below =
                (well - 0.1 * (zero_point - well).max(0.0) - 0.003).min(zero_point - DEEP - across);

            // The barrier under the way, and the slowness that it gives.
            let under: Vec<f64> = a
                .iter()
                .zip(&b)
                .map(|(a, b)| (a.min(*b) - zero_point).max(0.0))
                .collect();
            let slow = |place: usize| (2.0 * under[place]).sqrt() + 0.01;
            let start = HALF * SIDE + HALF;
            let mut best = vec![f64::INFINITY; SIDE * SIDE];
            let mut before = vec![start; SIDE * SIDE];
            best[start] = 0.0;
            let mut heap = BinaryHeap::from([Step {
                cost: 0.0,
                place: start,
            }]);
            let mut hit = None;
            while let Some(Step { cost, place }) = heap.pop() {
                if cost > best[place] {
                    continue;
                }
                if b[place] < below {
                    hit = Some(place);
                    break;
                }
                for step in AROUND {
                    let Some(other) = next(place, step) else {
                        continue;
                    };
                    let length = cell * (step.0 as f64).hypot(step.1 as f64);
                    let cost = cost + 0.5 * (slow(place) + slow(other)) * length;
                    if cost < best[other] {
                        best[other] = cost;
                        before[other] = place;
                        heap.push(Step { cost, place: other });
                    }
                }
            }
            let Some(hit) = hit else {
                box_ *= 1.3;
                continue;
            };
            let mut way = vec![hit];
            while let Some(last) = way.last().copied().filter(|last| *last != start) {
                way.push(before[last]);
            }
            let far = |place: &usize| {
                (place / SIDE)
                    .abs_diff(HALF)
                    .max((place % SIDE).abs_diff(HALF))
            };
            let is_inside = way.iter().map(far).max().unwrap_or(0) < 62;
            let exit = [at(hit / SIDE), at(hit % SIDE)];
            // A place in a well of the product that this box does not show yet is no way out.
            let end = match is_inside {
                true => downhill(&product, exit, below - 0.1),
                false => None,
            };
            if is_inside && end.is_none() {
                let high = way.iter().map(|place| under[*place]).fold(0.0, f64::max);
                return Ok(Way {
                    high: zero_point + high,
                    exit,
                    below,
                });
            }
            met = end.map_or(met, |end| met.min(end));
            box_ *= 1.3;
        }
        Err(no_rate("the product has no way out"))
    }

    /// The rates of the levels of the reactant that count up to `1 / hottest`.
    pub fn widths(
        &self,
        way: &Way,
        frequencies: &[f64],
        hottest: f64,
    ) -> Result<AllWidths, SiError> {
        let zero_point = 0.5 * frequencies.iter().sum::<f64>();
        let top = way.high.max(zero_point) + TOP / hottest;
        let levels =
            |most: usize| ReactantLevels::new(self.reactant, self.masses, self.minimum, top, most);
        let [main, step] = [
            levels(RUNS[0].most_functions)?,
            levels(RUNS[1].most_functions)?,
        ];
        if main.energies.len() > MOST_LEVELS {
            return Err(no_rate(
                "the reactant has too many levels for the outgoing waves",
            ));
        }
        // The energy along the axis when the other vibration keeps the most of it.
        let along = 0.5 * frequencies.iter().copied().fold(f64::INFINITY, f64::min);
        let (angle, first) = Frame::smallest(self, way, along, top)?;
        let run = |settings: &Settings, levels: &ReactantLevels| -> Result<Widths, SiError> {
            let own = match settings.turn == 0.0 {
                true => None,
                false => {
                    let angle = angle + settings.turn;
                    Some(Frame::new(self, way, along, top, settings, angle)?)
                }
            };
            let frame = own.as_ref().unwrap_or(&first);
            let grid = Grid::new(self, frame, frequencies, top, settings)?;
            let is_main = std::ptr::eq(settings, &RUNS[0]);
            if is_main && grid.work() * levels.energies.len() as f64 > MOST_WORK {
                return Err(no_rate("the outgoing waves take too long for this model"));
            }
            grid.widths(levels)
        };
        Ok(AllWidths {
            runs: [
                run(&RUNS[0], &main)?,
                run(&RUNS[1], &step)?,
                run(&RUNS[2], &main)?,
            ],
            hottest,
        })
    }
}

/// How the axis turns into the complex plane behind the line at `start`.
struct Contour {
    start: f64,
    rise: f64,
}

impl Contour {
    /// `dz/du` behind the line, with the term that the turn adds to the equation.
    fn slope(&self, u: f64) -> (c64, c64) {
        let x = ((u - self.start) / self.rise).clamp(0.0, 1.0);
        let angle = THETA * x.powi(3) * (10.0 - 15.0 * x + 6.0 * x * x);
        let first = THETA * 30.0 * (x * (1.0 - x)).powi(2) / self.rise;
        let second = THETA * 60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / (self.rise * self.rise);
        let extra = c64::new(0.25 * first * first, 0.5 * second);
        (c64::new(angle.cos(), angle.sin()), extra)
    }

    /// `z(to) - z(from)`.
    fn step(&self, from: f64, to: f64) -> c64 {
        let parts = 4;
        let h = (to - from) / f64::from(parts);
        let sum = (0..parts).map(|k| {
            let at = from + f64::from(k) * h;
            self.slope(at).0 + self.slope(at + 0.5 * h).0 * 4.0 + self.slope(at + h).0
        });
        sum.fold(c64::new(0.0, 0.0), |a, b| a + b) * (h / 6.0)
    }
}

/// The lowest vibrations across the axis at one of its points.
struct Slice {
    /// Points of the second axis on which they are.
    points: Range<usize>,
    energies: Vec<f64>,
    /// A column for each vibration.
    vectors: Mat<f64>,
}

impl Slice {
    fn len(&self) -> usize {
        self.energies.len()
    }

    /// `<own| weight |other>`.
    fn overlap(&self, other: &Self, weight: Option<&[f64]>) -> Mat<f64> {
        let first = self.points.start.max(other.points.start);
        let end = self.points.end.min(other.points.end).max(first);
        let part = |of: &Self| {
            let start = (first - of.points.start).min(of.vectors.nrows());
            (start, end - first)
        };
        let mut overlap = Mat::zeros(self.len(), other.len());
        if end == first {
            return overlap;
        }
        let ((a, n), (b, _)) = (part(self), part(other));
        let left = self.vectors.as_ref().subrows(a, n);
        let right = other.vectors.as_ref().subrows(b, n);
        let weighted = weight
            .map(|weight| Mat::from_fn(n, other.len(), |i, k| weight[first + i] * right[(i, k)]));
        let right = weighted.as_ref().map_or(right, |own| own.as_ref());
        multiply(&mut overlap, Accum::Replace, left.transpose(), right, 1.0);
        overlap
    }
}

fn multiply(to: &mut Mat<f64>, how: Accum, a: MatRef<f64>, b: MatRef<f64>, factor: f64) {
    matmul(to.as_mut(), how, a, b, factor, Par::Seq);
}

/// `M^-1 right`.
fn solve<T: faer::traits::ComplexField>(matrix: &Mat<T>, mut right: Mat<T>) -> Mat<T> {
    let factors = matrix.partial_piv_lu();
    factors.solve_in_place_with_conj(Conj::No, right.as_mut());
    right
}

/// What a slice behind the line has in place of its energies.
struct Behind {
    /// `<own| H |other>` of the vibrations.
    matrix: Mat<c64>,
    square: c64,
    extra: c64,
}

/// The axes, the line and the region of one run.
struct Frame {
    angle: f64,
    states: [Turned; 2],
    contour: Contour,
    end: f64,
    /// Energy of the lowest point of the product on the axis.
    lowest: f64,
    /// First and last place of the region along and across the axis.
    reached: [f64; 4],
}

impl Frame {
    /// The axis at `angle` to the way out. The line comes behind the way out and behind the last
    /// place that a level of the reactant below `top` has a part in.
    fn new(
        waves: &Waves,
        way: &Way,
        along: f64,
        top: f64,
        settings: &Settings,
        angle: f64,
    ) -> Result<Self, SiError> {
        let exit = way.exit;
        let angle = exit[1].atan2(exit[0]) + angle;
        let (sin, cos) = angle.sin_cos();
        let states = waves.surfaces(angle);
        let [a, b] = &states;
        let at_exit = exit[0] * cos + exit[1] * sin;
        let least = exit[0].hypot(exit[1]).max(60.0);

        let mut decay = 0.0;
        let mut reactant_ends = 0.0;
        while decay < GONE {
            let own = a.across(reactant_ends);
            let rows = (-300..=300).map(|j| value(&own, 0.01 * least * f64::from(j)));
            let above = rows.fold(f64::INFINITY, f64::min) - top;
            decay = match above > 0.0 {
                true => decay + (2.0 * above).sqrt(),
                false => 0.0,
            };
            reactant_ends += 1.0;
            if reactant_ends > 4.0 * least {
                return Err(no_rate("the reactant is too long for the outgoing waves"));
            }
        }

        // The valley of the product near `v`.
        let valley = |u: f64, v: f64| {
            let own = b.across(u);
            let near = (-40..=40).map(|k| v + f64::from(k));
            near.min_by(|v, w| value(&own, *v).total_cmp(&value(&own, *w)))
                .unwrap_or(v)
        };
        let mut v = exit[1] * cos - exit[0] * sin;
        let mut first = at_exit;
        while first < reactant_ends {
            first += 1.0;
            v = valley(first, v);
        }
        let kinetic = along - b.at([first, v]);
        if kinetic.is_nan() || kinetic < 0.5 * DEEP {
            return Err(no_rate("the product rises again behind the way out"));
        }
        let length = 2.0 * PI / (2.0 * kinetic).sqrt();
        let contour = Contour {
            start: first + settings.later * length,
            rise: length,
        };
        let line = contour.start;

        // Where the wave has died out.
        let part = 0.1 * contour.rise;
        let mut z = c64::new(line, 0.0);
        let (mut decay, mut lowest) = (0.0, way.below);
        let mut end = None;
        for k in 0..200 {
            let u = line + f64::from(k) * part;
            v = valley(z.re, v);
            let own = value_complex(&b.across_complex(z), v);
            lowest = f64::min(lowest, own.re);
            let wave = ((c64::new(along, 0.0) - own) * 2.0).sqrt() * contour.slope(u).0;
            decay += wave.im * part;
            if decay > DECAY * settings.farther {
                end = Some(u);
                break;
            }
            z += contour.step(u, u + part);
        }
        let end = end.ok_or_else(|| no_rate("the outgoing wave does not die out on the grid"))?;
        let last = line + 0.3 * (end - line);
        let size = (exit[0].hypot(exit[1]) + end - line).max(60.0).max(line);
        let reached = BOXES
            .iter()
            .find_map(|larger| region([a, b], [last, end], larger * size, top + REACHED));
        let reached = reached.ok_or_else(|| {
            no_rate("the region that the levels reach is open to more than one side, or too large")
        })?;
        Ok(Self {
            angle,
            states,
            contour,
            end,
            lowest,
            reached,
        })
    }

    /// The smallest one of the frames that turn the axis away from the way out.
    fn smallest(waves: &Waves, way: &Way, along: f64, top: f64) -> Result<(f64, Self), SiError> {
        let mut found: Option<(f64, Self)> = None;
        let mut refusal = None;
        for turn in TURNS {
            match Self::new(waves, way, along, top, &MAIN, turn) {
                Ok(frame)
                    if found
                        .as_ref()
                        .is_none_or(|(_, own)| frame.size() < own.size()) =>
                {
                    found = Some((turn, frame));
                }
                Ok(_) => {}
                Err(error) => refusal = refusal.or(Some(error)),
            }
        }
        found.ok_or_else(|| refusal.unwrap_or_else(|| no_rate("there is no axis")))
    }

    /// Grows like the time that the frame takes.
    fn size(&self) -> f64 {
        let [first, _, low, high] = self.reached;
        let points = (self.end - first) * (2.0 * -self.lowest).max(DEEP).sqrt();
        points * (high - low).powi(2)
    }
}

/// First and last place, along and across the axis, that a level below `top` reaches from the
/// minimum of the reactant. `None` when they are not all inside a box with this `size`. The product
/// ends at the first one of `ends`, and the box at the second one.
fn region(states: [&Turned; 2], ends: [f64; 2], size: f64, top: f64) -> Option<[f64; 4]> {
    let cell = 0.01 * size;
    let columns = (0..301).map(|i| f64::from(i - 150) * cell);
    let columns: Vec<f64> = columns.take_while(|u| *u < ends[1]).collect();
    let rows: Vec<f64> = (0..601).map(|j| f64::from(j - 300) * cell).collect();
    let is_reached = |u: &f64| -> Vec<bool> {
        let [a, b] = states.map(|own| own.across(*u));
        let is_open = *u <= ends[0];
        let reached = |v: &f64| value(&a, *v) < top || (is_open && value(&b, *v) < top);
        rows.iter().map(reached).collect()
    };
    let reached: Vec<Vec<bool>> = columns.iter().map(is_reached).collect();
    let [first, last, low, high] = extent(&reached, [150, 300])?;
    let is_inside = first > 0 && low > 0 && high + 1 < rows.len();
    is_inside.then(|| [columns[first], columns[last], rows[low], rows[high]])
}

struct Grid {
    /// `1 / 12` of the squared step along the axis.
    twelfth: f64,
    step: f64,
    /// Points of the first axis up to the last one in front of the line.
    places: Vec<f64>,
    across: Vec<f64>,
    /// Square root of the step across the axis.
    root: f64,
    angle: f64,
    reactant: Vec<Slice>,
    product: Vec<Slice>,
    /// Overlaps of each slice with the next one.
    of_reactant: Vec<Mat<f64>>,
    of_product: Vec<Mat<f64>>,
    /// The coupling between the vibrations of both states.
    couplings: Vec<Mat<f64>>,
    behind: Vec<Behind>,
}

/// Kinetic energy across the axis on points with the distance `h`.
fn kinetic(h: f64, i: usize, k: usize) -> f64 {
    let own = match i.abs_diff(k) {
        0 => PI * PI / 3.0,
        away if away % 2 == 0 => 2.0 / (away * away) as f64,
        away => -2.0 / (away * away) as f64,
    };
    own / (2.0 * h * h)
}

/// The limits of the energy for the slices.
struct Limits {
    top: f64,
    zero_point: f64,
    step: f64,
}

impl Limits {
    /// The vibrations of a slice with the energies `surface`, which are cut off high above the levels.
    fn slice(&self, surface: &mut [f64], cut: f64, least: usize) -> Result<Slice, SiError> {
        let n = surface.len();
        let lowest = surface.iter().copied().fold(f64::INFINITY, f64::min);
        let down = (lowest - self.top - LID).max(0.0);
        let lowest = lowest - down;
        let ceiling = self.top.max(lowest);
        for own in surface.iter_mut() {
            *own = (*own - down).min(ceiling + CEILING);
        }
        let inside = |own: &f64| *own < ceiling + 0.9 * CEILING;
        let outside = || no_rate("a slice of the product has no energies that are numbers");
        let first = surface.iter().position(inside).ok_or_else(outside)?;
        let last = surface.iter().rposition(inside).ok_or_else(outside)?;
        let margin = (MARGIN / self.step).ceil() as usize;
        let mut points = first.saturating_sub(margin)..(last + margin + 1).min(n);
        let needed = (least + 4).min(n);
        if points.len() < needed {
            let start = points
                .start
                .saturating_sub((needed - points.len()).div_ceil(2));
            let start = start.min(n - needed);
            points = start..start + needed;
        }
        let matrix = Mat::from_fn(points.len(), points.len(), |i, k| {
            let own = kinetic(self.step, i, k);
            if i == k {
                own + surface[points.start + i]
            } else {
                own
            }
        });
        let found = matrix
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| no_rate("the vibrations of a slice were not found"))?;
        let energies = found.S().column_vector();
        let lowest = energies[0];
        let above = (self.top - lowest).max(0.0);
        let limit = (self.top.max(lowest))
            .min(lowest + self.top - self.zero_point + 0.01 + 0.06 * above)
            + cut;
        let count = energies.iter().filter(|own| **own < limit).count();
        let count = count.max(least).min(points.len());
        Ok(Slice {
            energies: energies.iter().take(count).copied().collect(),
            vectors: found.U().subcols(0, count).to_owned(),
            points,
        })
    }
}

impl Grid {
    fn new(
        waves: &Waves,
        frame: &Frame,
        frequencies: &[f64],
        top: f64,
        settings: &Settings,
    ) -> Result<Self, SiError> {
        let zero_point = 0.5 * frequencies.iter().sum::<f64>();
        let coupling = Turned::new(waves.coupling, waves, frame.angle, 0.0);
        let Frame {
            angle,
            ref states,
            ref contour,
            end,
            lowest,
            reached: [first, _, low, high],
        } = *frame;
        let [a, b] = states;
        let line = contour.start;
        let margin = 5.0 / 0.06_f64.sqrt();
        let start = first - margin;
        let sides = [low - margin, high + margin];

        let shortest = (2.0 * (top - lowest)).sqrt() * settings.finer;
        let step = STEP_ALONG / shortest;
        let step_across = STEP_ACROSS / shortest;
        let count = ((end - start) / step).ceil() as usize + 1;
        let all: Vec<f64> = (0..count).map(|i| start + i as f64 * step).collect();
        let count = ((sides[1] - sides[0]) / step_across).ceil() as usize + 1;
        let across: Vec<f64> = (0..count)
            .map(|j| sides[0] + j as f64 * step_across)
            .collect();
        let places: Vec<f64> = all.iter().copied().take_while(|u| *u <= line).collect();
        if places.len() < 3 || all.len() < places.len() + 3 {
            return Err(no_rate("the grid of the outgoing waves is too short"));
        }

        let limits = Limits {
            top,
            zero_point,
            step: step_across,
        };
        let on_grid = |of: &Turned, u: f64| -> Vec<f64> {
            let own = of.across(u);
            across.iter().map(|v| value(&own, *v)).collect()
        };
        let reactant: Vec<Slice> = (places.par_iter())
            .map(|u| limits.slice(&mut on_grid(a, *u), settings.cut, LEAST_OF_REACTANT))
            .collect::<Result<_, _>>()?;
        let mut product: Vec<Slice> = (places.par_iter())
            .map(|u| limits.slice(&mut on_grid(b, *u), settings.cut, settings.least))
            .collect::<Result<_, _>>()?;

        let turned = &all[places.len()..];
        let mut from = c64::new(line, 0.0);
        let mut last = line;
        let turned: Vec<(f64, c64)> = (turned.iter())
            .map(|u| {
                from += contour.step(last, *u);
                last = *u;
                (*u, from)
            })
            .collect();
        let behind: Vec<(Slice, Behind)> = (turned.par_iter())
            .map(|(u, z)| {
                let own = b.across_complex(*z);
                let own: Vec<c64> = across.iter().map(|v| value_complex(&own, *v)).collect();
                let mut real: Vec<f64> = own.iter().map(|own| own.re).collect();
                let slice = limits.slice(&mut real, settings.cut, settings.least)?;
                let (slope, extra) = contour.slope(*u);
                let rest = |j: usize| own[j] - real[j];
                Ok((Behind::new(&slice, rest, slope * slope, extra), slice))
            })
            .map(|found: Result<_, SiError>| found.map(|(behind, slice)| (slice, behind)))
            .collect::<Result<_, _>>()?;
        let (slices, behind): (Vec<Slice>, Vec<Behind>) = behind.into_iter().unzip();
        product.extend(slices);

        let overlaps = |of: &[Slice]| -> Vec<Mat<f64>> {
            let pairs: Vec<&[Slice]> = of.windows(2).collect();
            pairs
                .par_iter()
                .map(|pair| pair[0].overlap(&pair[1], None))
                .collect()
        };
        let (of_reactant, of_product) = (overlaps(&reactant), overlaps(&product));
        let couplings = (places.par_iter().enumerate())
            .map(|(i, u)| {
                let weight = on_grid(&coupling, *u);
                product[i].overlap(&reactant[i], Some(&weight))
            })
            .collect();
        Ok(Self {
            twelfth: step * step / 12.0,
            step,
            places,
            root: step_across.sqrt(),
            across,
            angle,
            reactant,
            product,
            of_reactant,
            of_product,
            couplings,
            behind,
        })
    }

    /// Number of multiplications for one level.
    fn work(&self) -> f64 {
        let cube = |own: &Slice| (own.len() as f64).powi(3);
        let real = self.reactant.iter().chain(&self.product).map(cube);
        let complex = self.product[self.places.len()..].iter().map(cube);
        5.0 * real.sum::<f64>() + 30.0 * complex.sum::<f64>()
    }

    fn widths(&self, levels: &ReactantLevels) -> Result<Widths, SiError> {
        let parts: Vec<Mat<f64>> = (0..self.places.len())
            .into_par_iter()
            .map(|i| self.on_slice(i, levels))
            .collect();
        let numbers: Vec<usize> = (0..levels.energies.len()).collect();
        let sources: Vec<Result<Vec<Vec<f64>>, SiError>> = (numbers.par_iter())
            .map(|level| self.source(levels.energies[*level], *level, &parts))
            .collect();
        let waves: Vec<(f64, NextOrder)> = (numbers.par_iter())
            .map(|level| self.width(levels.energies[*level], *level, &sources))
            .collect::<Result<_, _>>()?;
        let (rates, next_orders) = waves.into_iter().unzip();
        Ok(Widths {
            levels: levels.energies.clone(),
            rates,
            next_orders,
        })
    }

    /// The levels of the reactant in the vibrations of its slice `i`, with a column for each.
    fn on_slice(&self, i: usize, levels: &ReactantLevels) -> Mat<f64> {
        let slice = &self.reactant[i];
        let mut parts = Mat::zeros(slice.len(), levels.energies.len());
        if slice.energies[0] > levels.top + 2.0 * LID {
            return parts;
        }
        let (sin, cos) = self.angle.sin_cos();
        let places = self.across[slice.points.clone()].iter();
        let places: Vec<[f64; 2]> = places
            .map(|v| {
                let u = self.places[i];
                [u * cos - v * sin, u * sin + v * cos]
            })
            .collect();
        let values = levels.at(&places);
        let vectors = slice.vectors.transpose();
        multiply(
            &mut parts,
            Accum::Replace,
            vectors,
            values.as_ref(),
            self.root,
        );
        parts
    }

    /// `1 - T` of Numerov's formula for a vibration with the `energy`.
    fn weight(&self, level: f64, energy: f64) -> f64 {
        1.0 + 2.0 * self.twelfth * (level - energy)
    }

    /// A level of the reactant in the vibrations of all slices in front of the line. The tail comes
    /// from the equation, because the levels have only the rounding error there.
    fn level(
        &self,
        level: f64,
        number: usize,
        parts: &[Mat<f64>],
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let mut own: Vec<Vec<f64>> = (parts.iter())
            .map(|part| part.col(number).iter().copied().collect())
            .collect();
        let size = |part: &Vec<f64>| part.iter().fold(0.0_f64, |most, own| most.max(own.abs()));
        let largest = own.iter().map(size).fold(0.0, f64::max);
        let start = own.iter().rposition(|part| size(part) > TAIL * largest);
        let last = own.len() - 1;
        let start = start
            .filter(|start| *start + 2 < last)
            .ok_or_else(|| no_rate("the reactant reaches the line where the wave leaves"))?;
        let weights = |i: usize| -> Vec<f64> {
            let energies = self.reactant[i].energies.iter();
            energies.map(|energy| self.weight(level, *energy)).collect()
        };
        let mut steps: Vec<Mat<f64>> = Vec::with_capacity(last - start);
        for i in (start + 1..=last).rev() {
            let weights = weights(i);
            let mut matrix = diagonal(&weights);
            if let Some(next) = steps.last() {
                let overlap = self.of_reactant[i].as_ref();
                multiply(&mut matrix, Accum::Add, overlap, next.as_ref(), -1.0);
            }
            let back = self.of_reactant[i - 1].transpose().to_owned();
            steps.push(solve(&matrix, back));
        }
        let mut before: Vec<f64> = (own[start].iter().zip(weights(start)))
            .map(|(part, weight)| part * weight)
            .collect();
        for i in start + 1..=last {
            let step = &steps[last - i];
            before = times(step.as_ref(), &before);
            own[i] = before
                .iter()
                .zip(weights(i))
                .map(|(part, weight)| part / weight)
                .collect();
        }
        Ok(own)
    }

    /// The coupling times a level of the reactant, in the vibrations of the product.
    fn source(
        &self,
        level: f64,
        number: usize,
        parts: &[Mat<f64>],
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let own = self.level(level, number, parts)?;
        let slices = self.couplings.iter().zip(&own);
        Ok(slices
            .map(|(coupling, own)| times(coupling.as_ref(), own))
            .collect())
    }

    /// Flux of the outgoing wave that a level of the reactant feeds, and the next order from it. A
    /// level that reaches the line has no source. It is an error only where its own wave is needed.
    fn width(
        &self,
        level: f64,
        number: usize,
        all: &[Result<Vec<Vec<f64>>, SiError>],
    ) -> Result<(f64, NextOrder), SiError> {
        let sources = all[number].as_ref().map_err(SiError::clone)?;
        let last = self.places.len() - 1;
        // Numerov's formula has the source of three points.
        let source = |i: usize| -> Vec<f64> {
            let mut sum: Vec<f64> = sources[i].iter().map(|own| 10.0 * own).collect();
            if i > 0 {
                let before = times(self.of_product[i - 1].transpose(), &sources[i - 1]);
                sum.iter_mut()
                    .zip(before)
                    .for_each(|(sum, own)| *sum += own);
            }
            if i < last {
                let next = times(self.of_product[i].as_ref(), &sources[i + 1]);
                sum.iter_mut().zip(next).for_each(|(sum, own)| *sum += own);
            }
            sum.iter().map(|own| -2.0 * self.twelfth * own).collect()
        };

        let mut inside: Vec<Mat<f64>> = Vec::with_capacity(last + 1);
        for i in 0..=last {
            let weights = self.product[i].energies.iter();
            let weights: Vec<f64> = weights.map(|own| self.weight(level, *own)).collect();
            let mut matrix = diagonal(&weights);
            let n = self.product[i].len();
            let mut right = source(i);
            if let Some(before) = inside.last() {
                let overlap = self.of_product[i - 1].transpose();
                let columns = before.ncols() - 1;
                let back = before.as_ref().subcols(0, columns);
                multiply(&mut matrix, Accum::Add, overlap, back, -1.0);
                let values: Vec<f64> = before.col(columns).iter().copied().collect();
                let own = times(overlap, &values);
                right.iter_mut().zip(own).for_each(|(sum, own)| *sum += own);
            }
            let next = &self.of_product[i];
            let columns = next.ncols();
            let right = Mat::from_fn(n, columns + 1, |k, l| match l < columns {
                true => next[(k, l)],
                false => right[k],
            });
            inside.push(solve(&matrix, right));
        }

        let real = inside.last();
        let real = real.expect("the grid has places in front of the line");
        let real = Mat::from_fn(real.nrows(), real.ncols(), |a, b| {
            c64::new(real[(a, b)], 0.0)
        });
        let mut waves: Vec<Mat<c64>> = Vec::with_capacity(self.behind.len());
        let mut inverses: Vec<Mat<c64>> = Vec::with_capacity(self.behind.len());
        for (k, behind) in self.behind.iter().enumerate() {
            let i = last + 1 + k;
            let overlap = &self.of_product[i - 1];
            let n = self.product[i].len();
            let mut matrix = behind.matrix(level, self.twelfth);
            inverses.push(matrix.clone());
            let before = waves.last().unwrap_or(&real);
            let right = real_times(overlap.transpose(), before.as_ref());
            let columns = right.ncols() - 1;
            for b in 0..columns {
                for a in 0..n {
                    matrix[(a, b)] -= right[(a, b)];
                }
            }
            let next = self.of_product.get(i);
            let after = next.map_or(0, Mat::ncols);
            let right = Mat::from_fn(n, after + 1, |a, b| match next {
                Some(next) if b < after => c64::new(next[(a, b)], 0.0),
                _ => right[(a, columns)],
            });
            waves.push(solve(&matrix, right));
        }
        let mut wave: Option<Vec<c64>> = None;
        let mut squared = c64::new(0.0, 0.0);
        for (k, own) in waves.iter().enumerate().rev() {
            let own = back(own.as_ref(), wave.as_deref());
            squared += self.behind[k].square * square_behind(&inverses[k], &own);
            wave = Some(own);
        }
        let wave = wave.expect("the grid has places behind the line");
        let front = back(real.as_ref(), Some(&wave));
        let next = real_times(
            self.of_product[last].as_ref(),
            Mat::from_fn(wave.len(), 1, |a, _| wave[a]).as_ref(),
        );
        let flux = front.iter().enumerate().map(|(k, own)| {
            let next = next[(k, 0)];
            own.re * next.im - own.im * next.re
        });
        let flux = flux.sum::<f64>() / self.step;
        if !(flux.is_finite() && flux >= 0.0) {
            return Err(no_rate(
                "the flux of an outgoing wave is no positive number",
            ));
        }

        let mut overlaps = vec![c64::new(0.0, 0.0); all.len()];
        let mut wave = front;
        for i in (0..=last).rev() {
            if i < last {
                wave = back_real(inside[i].as_ref(), &wave);
            }
            let energies = self.product[i].energies.iter();
            let own = wave.iter().zip(energies);
            let own: Vec<c64> = own
                .map(|(own, energy)| *own / self.weight(level, *energy))
                .collect();
            squared += own.iter().map(|own| own * own).sum::<c64>();
            for (sum, source) in overlaps.iter_mut().zip(all) {
                let source = source.iter().flat_map(|source| &source[i]);
                *sum += own.iter().zip(source).map(|(a, b)| a * b).sum::<c64>();
            }
        }
        Ok((flux, self.next_order(flux, number, &overlaps, squared)))
    }

    /// The next order from the `overlaps` of the wave of the level `number` with all sources and from
    /// the sum of its square over the slices.
    fn next_order(&self, flux: f64, number: usize, overlaps: &[c64], squared: c64) -> NextOrder {
        // The flux has digits that the overlap has lost.
        let own = c64::new(overlaps[number].re * self.step, -0.5 * flux);
        let mixing = overlaps.iter().map(|other| *other * self.step);
        NextOrder {
            shift: own.re,
            own: 2.0 * (own * squared * self.step).im,
            mixing: mixing.map(|other| -2.0 * (other * other).im).collect(),
        }
    }
}

/// `12 / w - 10` of Numerov's formula on the diagonal.
fn diagonal(weights: &[f64]) -> Mat<f64> {
    let n = weights.len();
    Mat::from_fn(n, n, |i, k| match i == k {
        true => 12.0 / weights[i] - 10.0,
        false => 0.0,
    })
}

fn times(matrix: MatRef<f64>, vector: &[f64]) -> Vec<f64> {
    let mut product = vec![0.0; matrix.nrows()];
    for (k, own) in vector.iter().enumerate() {
        let column = matrix.col(k).iter();
        (product.iter_mut().zip(column)).for_each(|(sum, entry)| *sum += entry * own);
    }
    product
}

fn real_times(real: MatRef<f64>, complex: MatRef<c64>) -> Mat<c64> {
    let of = |part: fn(&c64) -> f64| {
        let own = Mat::from_fn(complex.nrows(), complex.ncols(), |a, b| {
            part(&complex[(a, b)])
        });
        let mut product = Mat::zeros(real.nrows(), complex.ncols());
        multiply(&mut product, Accum::Replace, real, own.as_ref(), 1.0);
        product
    };
    let (re, im) = (of(|own| own.re), of(|own| own.im));
    Mat::from_fn(real.nrows(), complex.ncols(), |a, b| {
        c64::new(re[(a, b)], im[(a, b)])
    })
}

/// The wave at a place from that at the next one.
fn back(own: MatRef<c64>, next: Option<&[c64]>) -> Vec<c64> {
    let columns = own.ncols() - 1;
    let mut wave: Vec<c64> = own.col(columns).iter().copied().collect();
    for (k, next) in next.unwrap_or_default().iter().enumerate() {
        let column = own.col(k).iter();
        (wave.iter_mut().zip(column)).for_each(|(sum, entry)| *sum += *entry * *next);
    }
    wave
}

/// The same with real matrices, so that the small imaginary part keeps its digits.
fn back_real(own: MatRef<f64>, next: &[c64]) -> Vec<c64> {
    let columns = own.ncols() - 1;
    let constant = own.col(columns).iter();
    let mut wave: Vec<c64> = constant.map(|own| c64::new(*own, 0.0)).collect();
    for (k, next) in next.iter().enumerate() {
        let column = own.col(k).iter();
        (wave.iter_mut().zip(column)).for_each(|(sum, entry)| *sum += *next * *entry);
    }
    wave
}

/// Sum of the squares of a wave behind the line, from Numerov's variable and the matrix
/// `12 (1 - T)^-1 - 10`.
fn square_behind(inverse: &Mat<c64>, variable: &[c64]) -> c64 {
    let rows = (0..variable.len()).map(|i| {
        let sum = variable[i] * 10.0;
        let parts = variable.iter().enumerate();
        parts.fold(sum, |sum, (k, own)| sum + inverse[(i, k)] * own) / 12.0
    });
    rows.map(|own| own * own).sum()
}

impl Behind {
    fn new(slice: &Slice, rest: impl Fn(usize) -> c64, square: c64, extra: c64) -> Self {
        let n = slice.len();
        let of = |part: fn(c64) -> f64| {
            let weighted = Mat::from_fn(slice.vectors.nrows(), n, |j, k| {
                part(rest(slice.points.start + j)) * slice.vectors[(j, k)]
            });
            let mut product = Mat::zeros(n, n);
            let left = slice.vectors.transpose();
            multiply(&mut product, Accum::Replace, left, weighted.as_ref(), 1.0);
            product
        };
        let (re, im) = (of(|own| own.re), of(|own| own.im));
        let matrix = Mat::from_fn(n, n, |i, k| {
            let own = match i == k {
                true => slice.energies[i],
                false => 0.0,
            };
            c64::new(re[(i, k)] + own, im[(i, k)])
        });
        Self {
            matrix,
            square,
            extra,
        }
    }

    /// `12 (1 - T)^-1 - 10` of Numerov's formula.
    fn matrix(&self, level: f64, twelfth: f64) -> Mat<c64> {
        let n = self.matrix.nrows();
        let one = |i: usize, k: usize| f64::from(u8::from(i == k));
        let weight = Mat::from_fn(n, n, |i, k| {
            let own = c64::new(level * one(i, k), 0.0) - self.matrix[(i, k)];
            let own = self.square * own * 2.0 + self.extra * one(i, k);
            own * twelfth + one(i, k)
        });
        let twelve = Mat::from_fn(n, n, |i, k| c64::new(12.0 * one(i, k), 0.0));
        let mut matrix = solve(&weight, twelve);
        for i in 0..n {
            matrix[(i, i)] -= c64::new(10.0, 0.0);
        }
        matrix
    }
}

/// First and last column and row of the part of a map that hangs together with `from`.
fn extent(map: &[Vec<bool>], from: [usize; 2]) -> Option<[usize; 4]> {
    let inside = |[i, j]: [usize; 2]| map.get(i).and_then(|row| row.get(j)) == Some(&true);
    if !inside(from) {
        return None;
    }
    let mut seen: Vec<Vec<bool>> = map.iter().map(|row| vec![false; row.len()]).collect();
    seen[from[0]][from[1]] = true;
    let mut open = VecDeque::from([from]);
    let mut extent = [from[0], from[0], from[1], from[1]];
    while let Some([i, j]) = open.pop_front() {
        extent = [
            extent[0].min(i),
            extent[1].max(i),
            extent[2].min(j),
            extent[3].max(j),
        ];
        let next = [
            [i.wrapping_sub(1), j],
            [i + 1, j],
            [i, j.wrapping_sub(1)],
            [i, j + 1],
        ];
        for place in next.into_iter().filter(|place| inside(*place)) {
            let seen = &mut seen[place[0]][place[1]];
            if !*seen {
                *seen = true;
                open.push_back(place);
            }
        }
    }
    Some(extent)
}
