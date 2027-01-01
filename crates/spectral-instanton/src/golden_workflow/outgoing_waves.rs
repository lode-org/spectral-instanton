//! Exact golden-rule rate of two or three coupled coordinates into a product that is open.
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
//!
//! [`coupled`] has the rate with the coupling to all orders on the same grid.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::f64::consts::PI;
use std::ops::{Add, Mul, Range};

use faer::linalg::matmul::matmul;
use faer::linalg::solvers::SolveCore;
use faer::{c64, Accum, Conj, Mat, MatRef, Par, Side};
use rayon::prelude::*;
use rgsafemath_core::{blue_norm2, exp_certified, ln_certified};
use serde::Serialize;

use super::coupled_levels::{Center, ReactantLevels};
use super::diabatic::Diabatic;
use super::known_rate::KnownRate;
use crate::diabatic_states::Polynomial;
use crate::error::SiError;
use crate::linalg;
use crate::units::KB_HARTREE;
use crate::workflow::Refusal;

mod coupled;

pub(super) use coupled::AllOrders;
pub use coupled::LevelsNotFound;
use coupled::Both;

/// Largest error of `ln k` with which a rate is given.
const LARGEST_ERROR: f64 = 0.02;
/// Least error. Rates of models whose exact rate is known were off by up to 0.0007.
const LEAST_ERROR: f64 = 1e-3;
/// How often the change with the second run and the share of the highest levels are in the error of a
/// rate that is that of the second run. What this run leaves out was up to as much as the change, and
/// so were the levels above the highest one to their share.
const OFTEN: f64 = 2.0;

/// The share of the levels in the last this many `k_B T` is in the error. A small share of some levels
/// says nothing about the next ones: one that meets a level of the product can have 1000 times their
/// part.
const LAST: f64 = 3.0;

/// Least kinetic energy at the line, in hartree.
const DEEP: f64 = 0.01;
/// How far above the levels a place still belongs to the region that they reach, in hartree.
const REACHED: f64 = 0.03;
/// Angle by which the axis turns into the complex plane.
const THETA: f64 = 0.5;
/// Decay of the wave until the grid ends, as an exponent.
const DECAY: f64 = 9.0;

/// Energy above the levels at which a slice ends, in hartree.
const CEILING: f64 = 0.25;
/// What a vibration along the third axis can have above the vibrations of its slice, in hartree.
const ABOVE_LINE: f64 = 0.02;

/// What the slices have of a state that lies far above the levels.
#[derive(Clone, Copy)]
struct High {
    /// Energy above the levels at which a slice is cut off, in hartree.
    lid: f64,
    /// Least vibrations of a slice of the reactant.
    least: usize,
}

/// The same in each of the three runs.
const LOWEST_ORDER: [High; 3] = [High {
    lid: 0.2,
    least: 16,
}; 3];
/// The product now takes a part of every vibration of the reactant, with one over its height. A lower
/// lid would send waves back, and fewer vibrations would leave out those near the product. So the
/// second run has more of both, and the error shows whether they were enough.
const ALL_ORDERS: [High; 3] = {
    let few = High {
        lid: 1.0,
        least: 24,
    };
    let many = High {
        lid: 2.0,
        least: 40,
    };
    [few, many, few]
};

/// Decay of a level behind which it is less than its rounding error, as an exponent.
const NOTHING: f64 = 25.0;
/// Part of the largest value of a level below which its tail comes from the equation itself.
const TAIL: f64 = 1e-5;

/// Two levels of the reactant that are closer count as this far apart, in hartree.
const LEAST_APART: f64 = 1e-9;

/// Decay of a level of the reactant behind which it has no part, as an exponent.
const GONE: f64 = 12.0;
/// Angles between the axis and the way out that are tried.
const TURNS: [f64; 9] = [0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0];
/// The same with three coordinates, and the sides to which the axis turns.
const ANGLES: [f64; 3] = [0.3, 0.6, 0.9];
const SIDES: u32 = 6;
/// Sizes of the box for the region that the levels reach.
const BOXES: [f64; 3] = [1.0, 1.7, 3.0];

/// Cells to each side of the grid of the search for the way out, for two and for three coordinates.
const HALF: [usize; 2] = [80, 40];
const MOST_BOXES: usize = 24;
/// More levels take too long.
const MOST_LEVELS: usize = 500;

/// One in this many slices shows how much work a run is.
const SOME: usize = 16;

/// Largest part of a temperature without widths at which they are tried again.
const COLDER: f64 = 0.8;

/// What a file says about the outgoing waves of its states, or what they gave.
pub(super) enum ByWaves<T = AllWidths> {
    /// The states have another number of coordinates, or a rate that is known without the waves. For
    /// `any-coupling` they can also have several wells.
    NotThese,
    SwitchedOff,
    /// With the highest temperature that they hold for.
    Widths(Vec<(f64, Result<T, SiError>)>),
}

impl ByWaves {
    pub const NOT_CHECKED: &'static str =
        "outgoing_waves is off, so nothing has checked what comes back from the product";

    pub fn new(states: &Diabatic, temperatures: &[f64], is_on: bool) -> Self {
        Self::when(
            Diabatic::can_have_waves,
            lowest_order,
            states,
            temperatures,
            is_on,
        )
    }

    /// The same for three coordinates and one well only.
    pub fn of_one_well(states: &Diabatic, temperatures: &[f64], is_on: bool) -> Self {
        let can =
            |own: &Diabatic| own.masses.len() == 3 && own.has_one_well() && own.can_have_waves();
        Self::when(can, lowest_order, states, temperatures, is_on)
    }

    /// The rate at `temperature`, or `None` when the waves were not looked at.
    pub fn rate(&self, temperature: f64) -> Option<Result<WaveRate, SiError>> {
        let widths = self.at(temperature)?;
        Some(match widths {
            Ok(widths) => widths.rate(1.0 / (KB_HARTREE * temperature)),
            Err(error) => Err(error),
        })
    }
}

impl ByWaves<Vec<AllOrders>> {
    /// With the coupling to all orders for each of its `factors`, for two coordinates and one well.
    pub fn to_all_orders(
        states: &Diabatic,
        temperatures: &[f64],
        factors: &[f64],
        is_on: bool,
    ) -> Self {
        let can =
            |own: &Diabatic| own.masses.len() == 2 && own.has_one_well() && own.can_have_waves();
        // The functions for the levels lie around one minimum, so all runs miss levels at another.
        let lacks = states.flat_minima("the set of levels of the outgoing waves");
        let widths = |waves: &Waves, way: &Way, hottest: f64| match &lacks {
            Some(reason) => Err(no_rate(reason)),
            None => waves.all_orders(way, hottest, factors),
        };
        Self::when(can, widths, states, temperatures, is_on)
    }

    /// The rate at `temperature` with the factor `number`, or `None` when the waves were not looked at.
    pub fn rate(&self, temperature: f64, number: usize) -> Option<Result<WaveRate, SiError>> {
        let levels = self.at(temperature)?;
        Some(levels.map(|levels| levels[number].rate(1.0 / (KB_HARTREE * temperature))))
    }
}

impl<T> ByWaves<T> {
    fn when(
        can: impl Fn(&Diabatic) -> bool,
        find: impl Fn(&Waves, &Way, f64) -> Result<T, SiError>,
        states: &Diabatic,
        temperatures: &[f64],
        is_on: bool,
    ) -> Self {
        // A coordinate that takes no part cancels in the rate.
        let without = states.without_spectators().ok().flatten();
        let states = without.as_ref().unwrap_or(states);
        if !can(states) {
            return Self::NotThese;
        }
        if !is_on {
            return Self::SwitchedOff;
        }
        let waves = states.waves();
        let mut left = temperatures.to_vec();
        left.sort_by(|a, b| b.total_cmp(a));
        let way = match waves.way_out() {
            Ok(way) => way,
            Err(error) => return Self::Widths(vec![(f64::INFINITY, Err(error))]),
        };
        let mut found: Vec<(f64, Result<T, SiError>)> = Vec::new();
        for hottest in left {
            let is_near = |(last, _): &(f64, Result<T, SiError>)| hottest > COLDER * last;
            if found.last().is_some_and(is_near) {
                continue;
            }
            let widths = find(&waves, &way, 1.0 / (KB_HARTREE * hottest));
            let is_done = widths.is_ok();
            found.push((hottest, widths));
            if is_done {
                break;
            }
        }
        Self::Widths(found)
    }

    /// What holds for the `temperature`, or `None` when the waves were not looked at.
    fn at(&self, temperature: f64) -> Option<Result<&T, SiError>> {
        let Self::Widths(found) = self else {
            return None;
        };
        let (_, widths) = found
            .iter()
            .rev()
            .find(|(hottest, _)| temperature <= *hottest)?;
        Some(widths.as_ref().map_err(|error| no_rate(&error.to_string())))
    }
}

/// The rates of the levels to the lowest order in the coupling.
fn lowest_order(waves: &Waves, way: &Way, hottest: f64) -> Result<AllWidths, SiError> {
    waves.widths(way, hottest)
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

/// How the waves are calculated for one number of coordinates.
#[derive(Debug)]
struct Method {
    /// Levels go up to this many `k_B T` above the pass.
    top: f64,
    /// Whether the pass has the zero-point energy of the vibrations across it.
    has_zero_point: bool,
    /// Steps along and across the axis, in the shortest wave length over `2 pi`.
    along: f64,
    across: f64,
    /// Energy above the levels up to which a slice has points, in hartree.
    inside: f64,
    /// How far they go on beyond, in mass-weighted bohr.
    margin: f64,
    /// Whether the rate is that at a step of zero. Else it is that of the second run.
    is_continued: bool,
    /// Most multiplications of the first run.
    most_work: f64,
    runs: [Settings; 3],
}

/// One of the three runs.
#[derive(Debug)]
struct Settings {
    /// How much shorter the steps along and across the axis are. The error of `ln k` goes with the
    /// fourth power of the step along it.
    finer: [f64; 2],
    /// Energy above the levels up to which the vibrations of a slice are taken, in hartree.
    cut: f64,
    least: usize,
    /// How much later the line comes, in wave lengths.
    later: f64,
    farther: f64,
    /// By how much the axis misses the way out.
    turn: f64,
    /// Energy above the levels up to which the functions of the reactant are taken, in hartree.
    functions: f64,
    most_functions: usize,
}

const FINER: f64 = 1.22;

const MAIN: Settings = Settings {
    finer: [1.0; 2],
    cut: 0.07,
    least: 24,
    later: 0.15,
    farther: 1.0,
    turn: 0.0,
    functions: f64::INFINITY,
    most_functions: 900,
};
const TWO: Method = Method {
    top: 15.0,
    has_zero_point: false,
    along: 0.28,
    across: 2.2,
    inside: 0.9 * CEILING,
    margin: 25.0,
    is_continued: true,
    most_work: 2e11,
    runs: [
        MAIN,
        Settings {
            finer: [FINER; 2],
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
    ],
};

const MAIN_OF_THREE: Settings = Settings {
    cut: 0.04,
    functions: 0.03,
    most_functions: 1_500,
    ..MAIN
};
/// The slices have two vibrations, so they are the most work, and the first run is less exact.
const THREE: Method = Method {
    top: 12.0,
    has_zero_point: true,
    along: 0.38,
    across: 2.5,
    inside: 0.06,
    margin: 6.0,
    is_continued: false,
    most_work: 1e12,
    runs: [
        MAIN_OF_THREE,
        Settings {
            finer: [FINER, 1.1],
            cut: 0.055,
            least: 30,
            functions: 0.045,
            most_functions: 2_000,
            ..MAIN_OF_THREE
        },
        Settings {
            later: 0.3,
            farther: 1.3,
            turn: 0.07,
            ..MAIN_OF_THREE
        },
    ],
};

/// A well of the reactant besides the lowest one.
pub(super) struct OtherWell {
    /// From the lowest minimum, mass-weighted.
    place: Point,
    /// Its lowest level above that minimum, from the frequencies.
    level: f64,
}

impl OtherWell {
    /// `minima` are those of the lowest well and of this one, in bohr.
    pub fn new(minima: [&[f64]; 2], masses: &[f64], level: f64) -> Self {
        let mut place = [0.0; 3];
        for (i, mass) in masses.iter().enumerate() {
            place[i] = (minima[1][i] - minima[0][i]) * mass.sqrt();
        }
        Self { place, level }
    }
}

/// The states, with two or three masses in atomic units.
pub(super) struct Waves<'a> {
    pub reactant: &'a Polynomial,
    pub product: &'a Polynomial,
    pub coupling: &'a Polynomial,
    pub masses: &'a [f64],
    /// The lowest minimum of the reactant and the frequencies there.
    pub minimum: &'a [f64],
    pub frequencies: &'a [f64],
    pub others: Vec<OtherWell>,
}

/// The rate and the parts of its error.
#[derive(Clone, Copy, Debug)]
pub(super) struct WaveRate {
    /// `ln k` in atomic units.
    pub log: f64,
    step: f64,
    end: f64,
    top: f64,
    /// Sum of the sizes of all parts of the next order in the coupling, over the rate. Zero with the
    /// coupling to all orders.
    pub next_order: f64,
    /// With the coupling to all orders: what is not known of the levels, and how much larger the rate
    /// is than that of particles that cross once in a vibration.
    passes: f64,
    once: f64,
    /// By how much the rate changes when a level that is in several solutions counts in each of them.
    shared: f64,
    pub not_found: Option<LevelsNotFound>,
}

impl WaveRate {
    pub fn log_error(&self) -> f64 {
        let error = self.step + self.end + self.top + self.passes + self.once + self.shared;
        match error <= LEAST_ERROR {
            true => LEAST_ERROR,
            false => error,
        }
    }
}

/// The calculation with outgoing waves in a row, or why the row has no rate from it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OutgoingWavesRecord {
    /// Parts of `ln_rate_error`: the change with a shorter step and more vibrations, the one with
    /// another end, and the share of the highest levels. With three coordinates the first and the last
    /// one are twice as large.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_step_change: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_end_change: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub share_of_highest: Option<f64>,
    /// With the coupling to all orders, three more parts: what is not known of levels that did not
    /// settle, that were lost or that empty within a vibration, how far the sum over the levels is above
    /// the rate of particles that cross once in a vibration, and how much the rate changes when a level
    /// that is shared with the product counts in each solution that it is in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub share_of_unsettled: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_sum_over_once: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_shared_levels: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub levels_not_found: Option<LevelsNotFound>,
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
                ..Self::default()
            },
            Err(error) => Self {
                refusal: Some(super::refused(error)),
                ..Self::default()
            },
        }
    }

    pub(super) fn to_all_orders(found: &Result<WaveRate, SiError>) -> Self {
        let rate = found.as_ref().ok();
        Self {
            share_of_unsettled: rate.map(|rate| rate.passes),
            ln_sum_over_once: rate.map(|rate| rate.once),
            ln_shared_levels: rate.map(|rate| rate.shared),
            levels_not_found: rate.and_then(|rate| rate.not_found),
            ..Self::new(found)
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
    is_continued: bool,
    hottest: f64,
}

fn no_rate(reason: &str) -> SiError {
    SiError::runtime(reason)
}

impl Widths {
    /// `ln k`, and the share of the levels in the last `within` of the energy. A level in a well without
    /// a way to the product has a rate of almost zero, which can come out below zero. The share has
    /// also the sizes of these.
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
            .filter(|(level, own)| **level > last || **own < 0.0)
            .map(|(_, own)| own.abs())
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
        let (change, often) = match self.is_continued {
            true => ((step.0 - main.0) / (1.0 - FINER.powi(-4)), 1.0),
            false => (step.0 - main.0, OFTEN),
        };
        let rate = WaveRate {
            log: main.0 + change,
            step: often * change.abs(),
            end: (end.0 - main.0).abs(),
            top: often * main.1,
            next_order: (self.runs.iter())
                .map(|run| run.next_order(beta))
                .fold(0.0, f64::max),
            passes: 0.0,
            once: 0.0,
            shared: 0.0,
            not_found: None,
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

/// Place from the minimum of the reactant, mass-weighted. Two coordinates leave the third one zero.
type Point = [f64; 3];

/// The unit vectors of the first axis and of the two across it.
#[derive(Clone, Copy, Debug)]
struct Axes([Point; 3]);

impl Axes {
    const OWN: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    /// The first axis turned by `angle` towards a direction across it, which `side` turns from the
    /// second axis to the third one.
    fn turned(&self, angle: f64, side: f64) -> Self {
        let ((sin, cos), (up, along)) = (angle.sin_cos(), side.sin_cos());
        let [u, v, w] = self.0;
        let mix = |a: f64, x: Point, b: f64, y: Point| [0, 1, 2].map(|i| a * x[i] + b * y[i]);
        let (towards, beside) = (mix(along, v, up, w), mix(-up, v, along, w));
        let moved = mix(-sin, u, cos, towards);
        Self([
            mix(cos, u, sin, towards),
            mix(along, moved, -up, beside),
            mix(up, moved, along, beside),
        ])
    }

    /// The axes with the first one to `exit`.
    fn to(exit: Point) -> Self {
        let across = exit[1].hypot(exit[2]);
        let side = exit[2].atan2(exit[1]);
        match exit[2] == 0.0 {
            true => Self::OWN.turned(exit[1].atan2(exit[0]), 0.0),
            false => Self::OWN.turned(across.atan2(exit[0]), side),
        }
    }

    /// The two axes across the first one, turned by `angle`.
    fn turned_across(&self, angle: f64) -> Self {
        let (sin, cos) = angle.sin_cos();
        let [u, v, w] = self.0;
        let mix = |a: f64, b: f64| [0, 1, 2].map(|i| a * v[i] + b * w[i]);
        Self([u, mix(cos, sin), mix(-sin, cos)])
    }

    fn place(&self, parts: Point) -> Point {
        [0, 1, 2].map(|i| (0..3).map(|k| parts[k] * self.0[k][i]).sum())
    }

    fn parts(&self, place: Point) -> Point {
        self.0.map(|axis| (0..3).map(|i| axis[i] * place[i]).sum())
    }
}

/// A polynomial along the axes, by the power of the third one, then of the second and of the first.
struct Turned(Vec<Vec<Vec<f64>>>);

impl Turned {
    fn new(of: &Polynomial, waves: &Waves, axes: &Axes, bottom: f64) -> Self {
        let d = waves.masses.len();
        let entry = |cell: usize| axes.0[cell % d][cell / d] / waves.masses[cell / d].sqrt();
        let directions: Vec<f64> = (0..d * d).map(entry).collect();
        let mut own = vec![vec![vec![0.0]]];
        for (powers, coefficient) in of.turned(waves.minimum, &directions) {
            let (i, j) = (powers[0], powers[1]);
            let k = powers.get(2).copied().unwrap_or(0);
            if own.len() <= k {
                own.resize(k + 1, vec![vec![0.0]]);
            }
            if own[k].len() <= j {
                own[k].resize(j + 1, vec![0.0]);
            }
            if own[k][j].len() <= i {
                own[k][j].resize(i + 1, 0.0);
            }
            own[k][j][i] += coefficient;
        }
        own[0][0][0] -= bottom;
        Self(own)
    }

    fn across(&self, u: f64) -> Across<f64> {
        self.with(|own| value(own, u))
    }

    fn across_complex(&self, u: c64) -> Across<c64> {
        self.with(|own| {
            let start = c64::new(0.0, 0.0);
            own.iter().rev().fold(start, |sum, c| sum * u + c)
        })
    }

    fn with<T>(&self, value: impl Fn(&Vec<f64>) -> T) -> Across<T> {
        let rows = self.0.iter();
        Across(rows.map(|own| own.iter().map(&value).collect()).collect())
    }

    fn at(&self, [u, v, w]: Point) -> f64 {
        self.across(u).at([v, w])
    }
}

/// A polynomial across the first axis, by the power of the third axis and then of the second one.
struct Across<T>(Vec<Vec<T>>);

impl<T: Copy + Default + Mul<f64, Output = T> + Add<Output = T>> Across<T> {
    /// The coefficients along the third axis.
    fn along(&self, v: f64) -> Vec<T> {
        self.0.iter().map(|own| value(own, v)).collect()
    }

    fn at(&self, [v, w]: [f64; 2]) -> T {
        value(&self.along(v), w)
    }

    /// The values on a grid, row by row.
    fn on(&self, [rows, columns]: &[Vec<f64>; 2]) -> Vec<T> {
        let rows = rows.iter().map(|v| self.along(*v));
        rows.flat_map(|own| columns.iter().map(move |w| value(&own, *w)))
            .collect()
    }

    /// The place on the grid with the lowest value.
    fn lowest(&self, grid: &[Vec<f64>; 2], size: impl Fn(T) -> f64) -> ([f64; 2], f64) {
        let mut lowest = ([grid[0][0], grid[1][0]], f64::INFINITY);
        for v in &grid[0] {
            let own = self.along(*v);
            for w in &grid[1] {
                let energy = size(value(&own, *w));
                if energy < lowest.1 {
                    lowest = ([*v, *w], energy);
                }
            }
        }
        lowest
    }
}

fn value<T: Copy + Default + Mul<f64, Output = T> + Add<Output = T>>(
    coefficients: &[T],
    x: f64,
) -> T {
    (coefficients.iter().rev()).fold(T::default(), |sum, c| sum * x + *c)
}

/// Where the wave leaves.
#[derive(Clone, Copy, Debug)]
pub(super) struct Way {
    /// Highest energy on the way.
    high: f64,
    /// A place behind all wells and barriers, from the minimum of the reactant, mass-weighted.
    exit: Point,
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
fn downhill(product: &Turned, start: Point, stop: f64) -> Option<f64> {
    const NEAR: f64 = 0.05;
    let mut q = start;
    let mut energy = product.at(q);
    let mut length: f64 = 2.0;
    for _ in 0..20_000 {
        let slope = [0, 1, 2].map(|i| {
            let sides = [NEAR, -NEAR].map(|step| {
                let mut beside = q;
                beside[i] += step;
                product.at(beside)
            });
            (sides[0] - sides[1]) / (2.0 * NEAR)
        });
        let size = blue_norm2(&slope);
        if size < 1e-9 || length < 1e-3 {
            return Some(energy);
        }
        let next = [0, 1, 2].map(|i| q[i] - length * slope[i] / size);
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

/// The cells of a box around the minimum of the reactant.
struct Cells {
    /// Cells to each side of the middle, along each coordinate.
    half: [usize; 3],
    around: Vec<([isize; 3], f64)>,
}

impl Cells {
    fn new(coordinates: usize) -> Self {
        let half = match coordinates {
            2 => [HALF[0], HALF[0], 0],
            _ => [HALF[1]; 3],
        };
        let steps = (0..27).map(|k| [k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1]);
        let is_step = |step: &[isize; 3]| {
            let inside = step.iter().zip(&half).all(|(s, half)| *s == 0 || *half > 0);
            inside && *step != [0; 3]
        };
        let length = |step: &[isize; 3]| blue_norm2(&step.map(|own| own as f64));
        Self {
            half,
            around: (steps.filter(is_step))
                .map(|step| (step, length(&step)))
                .collect(),
        }
    }

    fn side(&self, i: usize) -> usize {
        2 * self.half[i] + 1
    }

    fn len(&self) -> usize {
        (0..3).map(|i| self.side(i)).product()
    }

    fn number(&self, [i, j, k]: [usize; 3]) -> usize {
        (i * self.side(1) + j) * self.side(2) + k
    }

    fn cell(&self, number: usize) -> [usize; 3] {
        let (rest, k) = (number / self.side(2), number % self.side(2));
        [rest / self.side(1), rest % self.side(1), k]
    }

    /// The cells next to one, with their distances.
    fn next(&self, number: usize) -> impl Iterator<Item = Option<(usize, f64)>> + '_ {
        let cell = self.cell(number);
        self.around.iter().map(move |(step, length)| {
            let mut other = [0; 3];
            for i in 0..3 {
                let own = cell[i].checked_add_signed(step[i])?;
                other[i] = (own < self.side(i)).then_some(own)?;
            }
            Some((self.number(other), *length))
        })
    }

    fn points(&self, i: usize, cell: f64) -> Vec<f64> {
        let half = self.half[i] as f64;
        (0..self.side(i))
            .map(|k| (k as f64 - half) * cell)
            .collect()
    }

    /// Whether a cell is well inside the box.
    fn is_inside(&self, number: usize) -> bool {
        let cell = self.cell(number);
        (0..3).all(|i| 40 * cell[i].abs_diff(self.half[i]) < 31 * self.half[i].max(1))
    }
}

/// Directions in which the reactant is looked at.
fn directions(coordinates: usize) -> Vec<Point> {
    let turn = |k: u32, count: u32| 2.0 * PI * f64::from(k) / f64::from(count);
    if coordinates == 2 {
        let around = (0..72).map(|k| turn(k, 72));
        return around.map(|a| [a.cos(), a.sin(), 0.0]).collect();
    }
    let around = (0..=18).flat_map(|i| (0..36).map(move |k| (turn(i, 36), turn(k, 36))));
    around
        .map(|(a, b)| [a.cos(), a.sin() * b.cos(), a.sin() * b.sin()])
        .collect()
}

impl Waves<'_> {
    fn method(&self) -> &'static Method {
        match self.masses.len() {
            2 => &TWO,
            _ => &THREE,
        }
    }

    fn bottom(&self) -> f64 {
        self.reactant.energy(self.minimum)
    }

    fn surfaces(&self, axes: &Axes) -> [Turned; 2] {
        [self.reactant, self.product].map(|own| Turned::new(own, self, axes, self.bottom()))
    }

    /// By how much the vibrations of the reactant across the first axis are turned.
    fn angle_across(&self, axes: &Axes) -> f64 {
        let own = Turned::new(self.reactant, self, axes, self.bottom())
            .across(0.0)
            .0;
        let of = |k: usize, j: usize| own.get(k).and_then(|own| own.get(j)).copied();
        let of = |k: usize, j: usize| of(k, j).unwrap_or(0.0);
        0.5 * of(1, 1).atan2(of(0, 2) - of(2, 0))
    }

    /// The way of least action, on the lower one of both states, from the reactant to a place where
    /// the product lies below all of its wells and goes on falling.
    pub fn way_out(&self) -> Result<Way, SiError> {
        let frequencies = self.frequencies;
        let zero_point = 0.5 * frequencies.iter().sum::<f64>();
        let across = zero_point - 0.5 * frequencies.iter().copied().fold(f64::INFINITY, f64::min);
        let [reactant, product] = self.surfaces(&Axes::OWN);
        let reached = zero_point + REACHED;

        let mut box_: f64 = 20.0;
        let directions = directions(self.masses.len());
        let around = |radius: f64| {
            let own = directions.iter();
            own.map(|way| reactant.at(way.map(|part| radius * part)))
                .fold(f64::INFINITY, f64::min)
        };
        while around(box_) < reached {
            box_ *= 1.15;
            if box_ > 1e5 {
                return Err(no_rate("the reactant is open"));
            }
        }
        let cells = Cells::new(self.masses.len());
        let mut met = f64::INFINITY;
        for _ in 0..MOST_BOXES {
            let cell = box_ / cells.half[0] as f64;
            let points = [0, 1, 2].map(|i| cells.points(i, cell));
            let at = |number: usize| {
                let own = cells.cell(number);
                [0, 1, 2].map(|i| points[i][own[i]])
            };
            let plane = [points[1].clone(), points[2].clone()];
            let grid = |of: &Turned| -> Vec<f64> {
                (points[0].iter())
                    .flat_map(|u| of.across(*u).on(&plane))
                    .collect()
            };
            let (a, b) = (grid(&reactant), grid(&product));
            let is_well = |place: usize| {
                let mut around = cells.next(place);
                b[place] < reached
                    && around.all(|next| next.is_some_and(|(other, _)| b[place] <= b[other]))
            };
            let wells = (0..cells.len()).filter(|place| is_well(*place));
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
            let start = cells.number(cells.half);
            let mut best = vec![f64::INFINITY; cells.len()];
            let mut before = vec![start; cells.len()];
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
                for (other, length) in cells.next(place).flatten() {
                    let cost = cost + 0.5 * (slow(place) + slow(other)) * cell * length;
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
            let is_inside = way.iter().all(|place| cells.is_inside(*place));
            let exit = at(hit);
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

    /// The quadratic surface that reaches the energy `top` where the reactant does, on the mean over
    /// the region of all wells. An ellipsoid with these half axes `a` in `d` coordinates has the
    /// variances `a^2 / (d + 2)`.
    fn center(&self, top: f64) -> Result<Center, SiError> {
        let d = self.masses.len();
        let [reactant, _] = self.surfaces(&Axes::OWN);
        let directions = directions(d);
        let farthest = self.others.iter().map(|well| blue_norm2(&well.place));
        let mut size: f64 = farthest.fold(20.0, f64::max);
        let is_open = |radius: f64| {
            let mut own = directions.iter();
            own.any(|way| reactant.at(way.map(|part| radius * part)) < top)
        };
        while is_open(size) {
            size *= 1.15;
            if size > 1e5 {
                return Err(no_rate("the reactant is open"));
            }
        }
        let cells = Cells::new(d);
        let cell = size / cells.half[0] as f64;
        let points = [0, 1, 2].map(|i| cells.points(i, cell));
        let plane = [points[1].clone(), points[2].clone()];
        let energies = (points[0].iter()).flat_map(|u| reactant.across(*u).on(&plane));
        let inside: Vec<Point> = energies
            .enumerate()
            .filter(|(_, energy)| *energy < top)
            .map(|(number, _)| {
                let own = cells.cell(number);
                [0, 1, 2].map(|i| points[i][own[i]])
            })
            .collect();
        let count = inside.len() as f64;
        let mean = [0, 1, 2].map(|i| inside.iter().map(|own| own[i]).sum::<f64>() / count);
        let variance = |cell: usize| {
            let (i, k) = (cell / d, cell % d);
            let own = inside
                .iter()
                .map(|own| (own[i] - mean[i]) * (own[k] - mean[k]));
            own.sum::<f64>() / count
        };
        let variances: Vec<f64> = (0..d * d).map(variance).collect();
        let (squares, vectors) = linalg::eigh(&variances, d)?;
        if !squares.iter().all(|square| *square > 0.0) {
            return Err(no_rate("the reactant is too narrow for the grid"));
        }
        let hessian = (0..d * d).map(|cell| {
            let (i, k) = (cell / d, cell % d);
            let part = |n: usize| vectors[i * d + n] * vectors[k * d + n] / squares[n];
            2.0 * top / (d + 2) as f64 * (0..d).map(part).sum::<f64>()
        });
        Ok(Center {
            place: mean[..d].to_vec(),
            hessian: hessian.collect(),
        })
    }

    /// The rates of the levels of the reactant that count up to `1 / hottest`.
    fn widths(&self, way: &Way, hottest: f64) -> Result<AllWidths, SiError> {
        let runs = self.three_runs(way, hottest, LOWEST_ORDER, Grid::widths)?;
        Ok(AllWidths {
            runs,
            is_continued: self.method().is_continued,
            hottest,
        })
    }

    /// The same with the coupling to all orders, for each of its `factors`.
    fn all_orders(
        &self,
        way: &Way,
        hottest: f64,
        factors: &[f64],
    ) -> Result<Vec<AllOrders>, SiError> {
        let crossings = coupled::crossings(self.frequencies);
        let runs = self.three_runs(way, hottest, ALL_ORDERS, |grid, levels| {
            let own = factors.iter();
            own.map(|factor| Both::new(grid, levels, *factor, crossings)?.decaying())
                .collect::<Result<Vec<_>, _>>()
        })?;
        let number = 0..factors.len();
        Ok(number
            .map(|k| AllOrders {
                runs: runs.each_ref().map(|run| run[k].clone()),
                hottest,
                crossings,
            })
            .collect())
    }

    /// What `find` has for the levels of the reactant that count up to `1 / hottest`, on the grids of
    /// the three runs.
    fn three_runs<T>(
        &self,
        way: &Way,
        hottest: f64,
        high: [High; 3],
        find: impl Fn(&Grid, &ReactantLevels) -> Result<T, SiError>,
    ) -> Result<[T; 3], SiError> {
        let method = self.method();
        let frequencies = self.frequencies;
        let zero_point = 0.5 * frequencies.iter().sum::<f64>();
        let least = 0.5 * frequencies.iter().copied().fold(f64::INFINITY, f64::min);
        let across = f64::from(u8::from(method.has_zero_point)) * (zero_point - least);
        let highest = self.others.iter().map(|well| well.level);
        let highest = highest.fold(way.high.max(zero_point), f64::max);
        let top = highest + across + method.top / hottest;
        let center = (!self.others.is_empty()).then(|| self.center(top));
        let center = center.transpose()?;
        let levels = |run: &Settings| {
            let limit = run.functions + top - zero_point;
            let limit = limit.is_finite().then_some(limit);
            // The functions that several wells share are not as close to the levels, so all of them
            // are taken, as many for each well as for a single one.
            let limit = limit.filter(|_| center.is_none());
            let most = run.most_functions * (1 + self.others.len());
            let center = center.as_ref();
            ReactantLevels::new(
                self.reactant,
                self.masses,
                self.minimum,
                center,
                top,
                limit,
                most,
            )
        };
        let runs = &method.runs;
        let (main, step) = (levels(&runs[0])?, levels(&runs[1])?);
        if main.energies.len() > MOST_LEVELS {
            return Err(no_rate(
                "the reactant has too many levels for the outgoing waves",
            ));
        }
        // `least` is the energy along the axis when the other vibrations keep the most of it.
        let first = Frame::smallest(self, way, least, top)?;
        let run = |number: usize, levels: &ReactantLevels| -> Result<T, SiError> {
            let settings = &runs[number];
            let own = match settings.turn == 0.0 {
                true => None,
                false => {
                    let axes = first.axes.turned(settings.turn, 0.0);
                    Some(Frame::new(self, way, least, top, settings, axes)?)
                }
            };
            let frame = own.as_ref().unwrap_or(&first);
            find(
                &Grid::new(self, frame, zero_point, settings, levels, high[number])?,
                levels,
            )
        };
        Ok([run(0, &main)?, run(1, &step)?, run(2, &main)?])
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

/// A rectangle of points across the axis.
#[derive(Clone, Debug)]
struct Window {
    rows: Range<usize>,
    columns: Range<usize>,
    /// Columns of the whole grid.
    stride: usize,
}

impl Window {
    fn len(&self) -> usize {
        self.rows.len() * self.columns.len()
    }

    fn common(&self, other: &Self) -> Self {
        let both = |a: &Range<usize>, b: &Range<usize>| {
            let start = a.start.max(b.start);
            start..a.end.min(b.end).max(start)
        };
        Self {
            rows: both(&self.rows, &other.rows),
            columns: both(&self.columns, &other.columns),
            stride: self.stride,
        }
    }

    /// The places of its points on the whole grid, row by row.
    fn places(&self) -> impl Iterator<Item = usize> + '_ {
        let rows = self.rows.clone();
        rows.flat_map(move |row| self.columns.clone().map(move |k| row * self.stride + k))
    }
}

/// The lowest vibrations across the axis at one of its points.
struct Slice {
    /// Points across the axis on which they are.
    window: Window,
    energies: Vec<f64>,
    /// A column for each vibration.
    vectors: Mat<f64>,
    /// Size of the matrix that gave them, where that takes time.
    size: usize,
}

impl Slice {
    /// Multiplications for the slice and for all levels, with `each` for three vibrations.
    fn work(&self, each: f64) -> f64 {
        10.0 * (self.size as f64).powi(3) + each * (self.len() as f64).powi(3)
    }

    fn len(&self) -> usize {
        self.energies.len()
    }

    /// The vibrations on a part of their points.
    fn within(&self, part: &Window) -> Mat<f64> {
        let own = &self.window;
        let columns = part.columns.len().max(1);
        let first = [
            part.rows.start - own.rows.start,
            part.columns.start - own.columns.start,
        ];
        Mat::from_fn(part.len(), self.len(), |i, k| {
            let (row, column) = (first[0] + i / columns, first[1] + i % columns);
            self.vectors[(row * own.columns.len() + column, k)]
        })
    }

    /// `<own| weight |other>`.
    fn overlap(&self, other: &Self, weight: Option<&[f64]>) -> Mat<f64> {
        let common = self.window.common(&other.window);
        let mut overlap = Mat::zeros(self.len(), other.len());
        if common.len() == 0 {
            return overlap;
        }
        let (left, mut right) = (self.within(&common), other.within(&common));
        if let Some(weight) = weight {
            let weight: Vec<f64> = common.places().map(|place| weight[place]).collect();
            for k in 0..other.len() {
                let column = right.col_mut(k).iter_mut();
                column.zip(&weight).for_each(|(own, weight)| *own *= weight);
            }
        }
        let left = left.transpose();
        multiply(&mut overlap, Accum::Replace, left, right.as_ref(), 1.0);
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
    axes: Axes,
    states: [Turned; 2],
    contour: Contour,
    end: f64,
    /// Energy of the lowest point of the product on the axis.
    lowest: f64,
    /// First and last place of the region along each axis.
    reached: [[f64; 2]; 3],
}

/// Points with the distance `step` to both sides of a place across the axis.
fn beside(place: [f64; 2], count: [i32; 2], step: f64) -> [Vec<f64>; 2] {
    [0, 1].map(|i| {
        let own = -count[i]..=count[i];
        own.map(|k| place[i] + step * f64::from(k)).collect()
    })
}

impl Frame {
    /// The line comes behind the way out and behind the last place that a level of the reactant
    /// below `top` has a part in.
    fn new(
        waves: &Waves,
        way: &Way,
        along: f64,
        top: f64,
        settings: &Settings,
        axes: Axes,
    ) -> Result<Self, SiError> {
        let is_flat = waves.masses.len() == 2;
        let states = waves.surfaces(&axes);
        let [a, b] = &states;
        let [at_exit, v, w] = axes.parts(way.exit);
        let distance = blue_norm2(&way.exit);
        let least = distance.max(60.0);
        let plane = match is_flat {
            true => beside([0.0; 2], [300, 0], 0.01 * least),
            false => beside([0.0; 2], [60, 60], 0.05 * least),
        };

        let mut decay = 0.0;
        let wells = waves.others.iter().map(|well| axes.parts(well.place));
        let wells: Vec<Point> = wells.collect();
        let mut reactant_ends = wells.iter().map(|well| well[0]).fold(0.0, f64::max);
        while decay < GONE {
            let above = a.across(reactant_ends).lowest(&plane, |own| own).1 - top;
            decay = match above > 0.0 {
                true => decay + (2.0 * above).sqrt(),
                false => 0.0,
            };
            reactant_ends += 1.0;
            if reactant_ends > 4.0 * least {
                return Err(no_rate("the reactant is too long for the outgoing waves"));
            }
        }

        let near = match is_flat {
            true => ([40, 0], 1.0),
            false => ([10, 10], 2.0),
        };
        // The valley of the product near a place across the axis.
        let valley = |u: f64, place: [f64; 2]| {
            let points = beside(place, near.0, near.1);
            b.across(u).lowest(&points, |own| own).0
        };
        let mut place = [v, w];
        let mut first = at_exit;
        while first < reactant_ends {
            first += 1.0;
            place = valley(first, place);
        }
        let kinetic = along - b.at([first, place[0], place[1]]);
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
            place = valley(z.re, place);
            let own = b.across_complex(z).at(place);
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
        let size = (distance + end - line).max(60.0).max(line);
        let farthest = wells.iter().map(|well| blue_norm2(well));
        let size = farthest.fold(size, f64::max);
        let reached = BOXES.iter().find_map(|larger| {
            let region = Region::new(waves.masses.len(), larger * size, end);
            region.reached([a, b], &wells, last, top + REACHED)
        });
        let reached = reached.ok_or_else(|| {
            no_rate("the region that the levels reach is open to more than one side, or too large")
        })?;
        Ok(Self {
            axes,
            states,
            contour,
            end,
            lowest,
            reached,
        })
    }

    /// The smallest one of the frames that turn the axis away from the way out.
    fn smallest(waves: &Waves, way: &Way, along: f64, top: f64) -> Result<Self, SiError> {
        let axes = Axes::to(way.exit);
        let tried: Vec<Axes> = match waves.masses.len() {
            2 => TURNS.iter().map(|turn| axes.turned(*turn, 0.0)).collect(),
            _ => {
                let axes = axes.turned_across(waves.angle_across(&axes));
                let sides = |angle: f64| {
                    (0..SIDES).map(move |k| {
                        axes.turned(angle, 2.0 * PI * f64::from(k) / f64::from(SIDES))
                    })
                };
                let away = ANGLES.into_iter().flat_map(sides);
                std::iter::once(axes).chain(away).collect()
            }
        };
        let frames: Vec<Result<Self, SiError>> = (tried.into_par_iter())
            .map(|axes| Self::new(waves, way, along, top, &waves.method().runs[0], axes))
            .collect();
        let mut found: Option<Self> = None;
        let mut refusal = None;
        for frame in frames {
            match frame {
                Ok(frame) if found.as_ref().is_none_or(|own| frame.size() < own.size()) => {
                    found = Some(frame);
                }
                Ok(_) => {}
                Err(error) => refusal = refusal.or(Some(error)),
            }
        }
        found.ok_or_else(|| refusal.unwrap_or_else(|| no_rate("there is no axis")))
    }

    /// Grows like the time that the frame takes.
    fn size(&self) -> f64 {
        let [along, second, third] = self.reached;
        let points = (self.end - along[0]) * (2.0 * -self.lowest).max(DEEP).sqrt();
        let across = (second[1] - second[0]) * (third[1] - third[0]).max(1.0);
        points * across.powi(2)
    }
}

/// The cells in which the region that the levels reach is looked for.
struct Region {
    /// Places along each axis.
    points: [Vec<f64>; 3],
    cell: f64,
    /// The cell of the lowest minimum of the reactant.
    middle: [usize; 3],
}

impl Region {
    /// A box with this `size`, which ends at `end` along the axis.
    fn new(coordinates: usize, size: f64, end: f64) -> Self {
        let (middle, cell) = match coordinates {
            2 => ([150, 300, 0], 0.01),
            _ => ([75, 150, 150], 0.02),
        };
        let points = [0, 1, 2].map(|i| {
            let own = (0..=2 * middle[i]).map(|k| (k as f64 - middle[i] as f64) * cell * size);
            own.take_while(|x| i > 0 || *x < end).collect()
        });
        Self {
            points,
            cell: cell * size,
            middle,
        }
    }

    /// The cell of a place, or `None` outside the box.
    fn cell_of(&self, place: Point) -> Option<[usize; 3]> {
        let mut cell = self.middle;
        for i in 0..3 {
            let away = (place[i] / self.cell).round() as isize;
            let own = cell[i].checked_add_signed(away)?;
            cell[i] = (own < self.points[i].len()).then_some(own)?;
        }
        Some(cell)
    }

    /// First and last place, along each axis, that a level below `top` reaches from the lowest
    /// minimum of the reactant and from its other `wells`. `None` when they are not all inside the
    /// box. The product ends at `last`.
    fn reached(
        &self,
        [a, b]: [&Turned; 2],
        wells: &[Point],
        last: f64,
        top: f64,
    ) -> Option<[[f64; 2]; 3]> {
        let of = |state: &Turned| -> Vec<Across<f64>> {
            self.points[0].iter().map(|u| state.across(*u)).collect()
        };
        let (a, b) = (of(a), of(b));
        let is_reached = |[i, j, k]: [usize; 3]| {
            let place = [self.points[1][j], self.points[2][k]];
            a[i].at(place) < top || (self.points[0][i] <= last && b[i].at(place) < top)
        };
        if !is_reached(self.middle) {
            return None;
        }
        let sides = [0, 1, 2].map(|i| self.points[i].len());
        let number = |[i, j, k]: [usize; 3]| (i * sides[1] + j) * sides[2] + k;
        let mut open = VecDeque::from([self.middle]);
        for well in wells {
            open.push_back(self.cell_of(*well)?);
        }
        let mut seen = vec![false; sides.iter().product()];
        open.iter().for_each(|cell| seen[number(*cell)] = true);
        let mut extent = self.middle.map(|own| [own, own]);
        while let Some(cell) = open.pop_front() {
            for i in 0..3 {
                extent[i] = [extent[i][0].min(cell[i]), extent[i][1].max(cell[i])];
                for step in [-1, 1] {
                    let mut next = cell;
                    next[i] = match cell[i].checked_add_signed(step) {
                        Some(own) if own < sides[i] => own,
                        _ => continue,
                    };
                    if !seen[number(next)] {
                        seen[number(next)] = true;
                        if is_reached(next) {
                            open.push_back(next);
                        }
                    }
                }
            }
        }
        let is_inside = |i: usize| {
            let is_end_open = i == 0 || extent[i][1] + 1 < sides[i];
            sides[i] == 1 || (extent[i][0] > 0 && is_end_open)
        };
        (0..3)
            .all(is_inside)
            .then(|| [0, 1, 2].map(|i| extent[i].map(|k| self.points[i][k])))
    }
}

struct Grid {
    /// `1 / 12` of the squared step along the axis.
    twelfth: f64,
    step: f64,
    /// Points of the first axis up to the last one in front of the line.
    places: Vec<f64>,
    /// Points along the second and the third axis.
    across: [Vec<f64>; 2],
    /// Square root of the length or the area across the axis that belongs to a point.
    root: f64,
    axes: Axes,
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
    /// Rows and columns of the grid across the axis.
    grid: [usize; 2],
    /// Energy above the levels up to which a slice has points, and how many it has beyond.
    inside: f64,
    margin: usize,
    /// Energy above the levels at which a slice is cut off.
    lid: f64,
}

impl Limits {
    /// Highest energy that the vibrations of a slice with the lowest energy `lowest` need.
    fn in_slice(top: f64, zero_point: f64, lowest: f64) -> f64 {
        lowest + top - zero_point + 0.01 + 0.06 * (top - lowest).max(0.0)
    }

    /// The vibrations of a slice with the energies `surface`, which are cut off high above the levels.
    fn slice(&self, surface: &mut [f64], cut: f64, least: usize) -> Result<Slice, SiError> {
        let lowest = surface.iter().copied().fold(f64::INFINITY, f64::min);
        let down = (lowest - self.top - self.lid).max(0.0);
        let lowest = lowest - down;
        let ceiling = self.top.max(lowest);
        for own in surface.iter_mut() {
            *own = (*own - down).min(ceiling + CEILING);
        }
        let window = self.window(surface, ceiling + self.inside, least)?;
        let lines = self.lines(surface, &window, ceiling + cut + ABOVE_LINE)?;
        let found = (lines.matrix(self.step).self_adjoint_eigen(Side::Lower))
            .map_err(|_| no_rate("the vibrations of a slice were not found"))?;
        let energies = found.S().column_vector();
        let lowest = energies[0];
        let limit = (self.top.max(lowest)).min(Self::in_slice(self.top, self.zero_point, lowest));
        let limit = limit + cut;
        let count = energies.iter().filter(|own| **own < limit).count();
        let count = count.max(least).min(lines.energies.len());
        Ok(Slice {
            energies: energies.iter().take(count).copied().collect(),
            vectors: lines.on_points(found.U().subcols(0, count)),
            size: match self.grid[1] {
                1 => 0,
                _ => lines.energies.len(),
            },
            window,
        })
    }

    /// The points on which the `surface` is lower than `limit`, with a margin.
    fn window(&self, surface: &[f64], limit: f64, least: usize) -> Result<Window, SiError> {
        let [n, stride] = self.grid;
        let mut inside = [n..0, stride..0];
        for (place, _) in surface.iter().enumerate().filter(|(_, own)| **own < limit) {
            for (range, k) in inside.iter_mut().zip([place / stride, place % stride]) {
                *range = range.start.min(k)..range.end.max(k + 1);
            }
        }
        let [rows, columns] = inside;
        if rows.is_empty() {
            return Err(no_rate(
                "a slice of the product has no energies that are numbers",
            ));
        }
        let margin = self.margin;
        let wider = |own: Range<usize>, n: usize| {
            own.start.saturating_sub(margin)..(own.end + margin).min(n)
        };
        let columns = wider(columns, stride);
        let mut rows = wider(rows, n);
        let needed = (least + 4).div_ceil(columns.len()).min(n);
        if rows.len() < needed {
            let start = rows.start;
            let start = start.saturating_sub((needed - rows.len()).div_ceil(2));
            let start = start.min(n - needed);
            rows = start..start + needed;
        }
        Ok(Window {
            rows,
            columns,
            stride,
        })
    }

    /// The vibrations along the third axis on each row of the window, up to `limit`.
    fn lines(&self, surface: &[f64], window: &Window, limit: f64) -> Result<Lines, SiError> {
        let points = window.columns.clone();
        let n = points.len();
        let mut lines = Lines {
            starts: vec![0],
            energies: Vec::new(),
            functions: Mat::zeros(n, 0),
        };
        if n == 1 {
            let rows = window.places();
            lines.energies = rows.map(|place| surface[place]).collect();
            lines.starts = (0..=lines.energies.len()).collect();
            lines.functions = Mat::from_fn(1, lines.energies.len(), |_, _| 1.0);
            return Ok(lines);
        }
        let mut columns: Vec<f64> = Vec::new();
        for row in window.rows.clone() {
            let own = &surface[row * window.stride..][points.clone()];
            let matrix = Mat::from_fn(n, n, |i, k| match i == k {
                true => kinetic(self.step, i, k) + own[i],
                false => kinetic(self.step, i, k),
            });
            let found = (matrix.self_adjoint_eigen(Side::Lower))
                .map_err(|_| no_rate("the vibrations of a slice were not found"))?;
            let energies = found.S().column_vector();
            let count = energies.iter().filter(|own| **own < limit).count().max(1);
            lines.energies.extend(energies.iter().take(count));
            for k in 0..count {
                columns.extend(found.U().col(k).iter());
            }
            lines.starts.push(lines.energies.len());
        }
        lines.functions = Mat::from_fn(n, lines.energies.len(), |i, k| columns[k * n + i]);
        Ok(lines)
    }
}

/// Vibrations along the third axis on each row of a window. In them a slice has a much smaller
/// matrix than on its points.
struct Lines {
    /// The first vibration of each row, and their number at the end.
    starts: Vec<usize>,
    energies: Vec<f64>,
    /// On the points of its row, with a column for each vibration.
    functions: Mat<f64>,
}

impl Lines {
    /// The energy across the axis, on rows with the distance `step`.
    fn matrix(&self, step: f64) -> Mat<f64> {
        let n = self.energies.len();
        let mut matrix = Mat::zeros(n, n);
        let own = self.functions.as_ref();
        multiply(&mut matrix, Accum::Replace, own.transpose(), own, 1.0);
        for (i, rows) in self.starts.windows(2).enumerate() {
            for (k, columns) in self.starts.windows(2).enumerate() {
                let between = kinetic(step, i, k);
                for column in columns[0]..columns[1] {
                    for row in rows[0]..rows[1] {
                        let own = match i == k {
                            true => f64::from(u8::from(row == column)),
                            false => matrix[(row, column)],
                        };
                        matrix[(row, column)] = between * own;
                    }
                }
            }
        }
        for (k, energy) in self.energies.iter().enumerate() {
            matrix[(k, k)] += energy;
        }
        matrix
    }

    /// `vectors` in these vibrations, on the points of the window.
    fn on_points(&self, vectors: MatRef<f64>) -> Mat<f64> {
        let n = self.functions.nrows();
        let mut points = Mat::zeros(n * (self.starts.len() - 1), vectors.ncols());
        for (row, own) in self.starts.windows(2).enumerate() {
            let (first, count) = (own[0], own[1] - own[0]);
            matmul(
                points.as_mut().subrows_mut(row * n, n),
                Accum::Replace,
                self.functions.as_ref().subcols(first, count),
                vectors.subrows(first, count),
                1.0,
                Par::Seq,
            );
        }
        points
    }
}

impl Grid {
    fn new(
        waves: &Waves,
        frame: &Frame,
        zero_point: f64,
        settings: &Settings,
        levels: &ReactantLevels,
        high: High,
    ) -> Result<Self, SiError> {
        let method = waves.method();
        let top = levels.top;
        let coupling = Turned::new(waves.coupling, waves, &frame.axes, 0.0);
        let Frame {
            axes,
            ref states,
            ref contour,
            end,
            lowest,
            reached: [[first, _], second, third],
        } = *frame;
        let [a, b] = states;
        let line = contour.start;
        let margin = 5.0 / 0.06_f64.sqrt();
        let start = first - margin;

        let is_flat = waves.masses.len() == 2;
        let shortest = (2.0 * (top - lowest)).sqrt();
        let step = method.along / (shortest * settings.finer[0]);
        let shortest = match is_flat {
            true => shortest,
            false => {
                let limits = Limits::in_slice(top, zero_point, lowest);
                (2.0 * (limits - lowest + settings.cut)).sqrt()
            }
        };
        let step_across = method.across / (shortest * settings.finer[1]);
        let count = ((end - start) / step).ceil() as usize + 1;
        let all: Vec<f64> = (0..count).map(|i| start + i as f64 * step).collect();
        let across = |[low, high]: [f64; 2]| -> Vec<f64> {
            let count = ((high - low + 2.0 * margin) / step_across).ceil() as usize + 1;
            (0..count)
                .map(|j| low - margin + j as f64 * step_across)
                .collect()
        };
        let across = match is_flat {
            true => [across(second), vec![0.0]],
            false => [across(second), across(third)],
        };
        let places: Vec<f64> = all.iter().copied().take_while(|u| *u <= line).collect();
        if places.len() < 3 || all.len() < places.len() + 3 {
            return Err(no_rate("the grid of the outgoing waves is too short"));
        }

        let limits = Limits {
            top,
            zero_point,
            step: step_across,
            grid: across.each_ref().map(Vec::len),
            inside: method.inside,
            margin: (method.margin / step_across).ceil() as usize,
            lid: high.lid,
        };
        let on_grid = |of: &Turned, u: f64| of.across(u).on(&across);
        let mut from = c64::new(line, 0.0);
        let mut last = line;
        let turned: Vec<(f64, c64)> = (all[places.len()..].iter())
            .map(|u| {
                from += contour.step(last, *u);
                last = *u;
                (*u, from)
            })
            .collect();
        let of_reactant = |u: &f64| limits.slice(&mut on_grid(a, *u), settings.cut, high.least);
        let of_product = |u: &f64| limits.slice(&mut on_grid(b, *u), settings.cut, settings.least);
        let of_behind = |(u, z): &(f64, c64)| -> Result<(Slice, Behind), SiError> {
            let own = b.across_complex(*z).on(&across);
            let mut real: Vec<f64> = own.iter().map(|own| own.re).collect();
            let slice = limits.slice(&mut real, settings.cut, settings.least)?;
            let (slope, extra) = contour.slope(*u);
            let rest = |j: usize| own[j] - real[j];
            let behind = Behind::new(&slice, rest, slope * slope, extra);
            Ok((slice, behind))
        };
        if std::ptr::eq(settings, &method.runs[0]) {
            let count = levels.energies.len() as f64;
            let front = (places.par_iter().step_by(SOME))
                .map(|u| Ok(of_reactant(u)?.work(5.0 * count) + of_product(u)?.work(5.0 * count)));
            let behind = (turned.par_iter().step_by(SOME))
                .map(|place| Ok(of_behind(place)?.0.work(35.0 * count)));
            let parts: Vec<f64> = front.chain(behind).collect::<Result<_, SiError>>()?;
            if SOME as f64 * parts.iter().sum::<f64>() > method.most_work {
                return Err(no_rate("the outgoing waves take too long for this model"));
            }
        }
        let reactant: Vec<Slice> =
            (places.par_iter().map(of_reactant)).collect::<Result<_, _>>()?;
        let mut product: Vec<Slice> =
            (places.par_iter().map(of_product)).collect::<Result<_, _>>()?;
        let behind: Vec<(Slice, Behind)> =
            (turned.par_iter().map(of_behind)).collect::<Result<_, _>>()?;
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
            root: match is_flat {
                true => step_across.sqrt(),
                false => step_across,
            },
            across,
            axes,
            reactant,
            product,
            of_reactant,
            of_product,
            couplings,
            behind,
        })
    }

    fn widths(&self, levels: &ReactantLevels) -> Result<Widths, SiError> {
        let within = self.within(levels.top);
        let parts: Vec<Mat<f64>> = (0..self.places.len())
            .into_par_iter()
            .map(|i| match within.contains(&i) {
                true => self.on_slice(i, levels),
                false => Mat::zeros(self.reactant[i].len(), levels.energies.len()),
            })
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

    /// The slices in which the levels below `top` have more than the rounding error.
    fn within(&self, top: f64) -> Range<usize> {
        let own = |slice: &Slice| self.step * (2.0 * (slice.energies[0] - top).max(0.0)).sqrt();
        let is_out = |decay: &mut f64, slice: &Slice| {
            *decay += own(slice);
            *decay > NOTHING
        };
        let is_in = |slice: &Slice| slice.energies[0] < top;
        let first = self.reactant.iter().position(is_in).unwrap_or(0);
        let last = self.reactant.iter().rposition(is_in).unwrap_or(0);
        let (mut right, mut left) = (0.0, 0.0);
        let mut after = self.reactant[last..].iter();
        let after = after.position(|slice| is_out(&mut right, slice));
        let mut before = self.reactant[..first].iter();
        let before = before.rposition(|slice| is_out(&mut left, slice));
        let end = after.map_or(self.places.len(), |own| last + own);
        before.map_or(0, |own| own + 1)..end
    }

    /// The levels of the reactant in the vibrations of its slice `i`, with a column for each.
    fn on_slice(&self, i: usize, levels: &ReactantLevels) -> Mat<f64> {
        let slice = &self.reactant[i];
        let mut parts = Mat::zeros(slice.len(), levels.energies.len());
        let columns = self.across[1].len();
        let places = slice.window.places();
        let places: Vec<Point> = places
            .map(|place| {
                let across = [
                    self.across[0][place / columns],
                    self.across[1][place % columns],
                ];
                self.axes.place([self.places[i], across[0], across[1]])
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
            let mut matrix = behind.matrix(c64::new(level, 0.0), self.twelfth);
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
        if !flux.is_finite() {
            return Err(no_rate("the flux of an outgoing wave is no number"));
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
        let rest: Vec<c64> = slice.window.places().map(rest).collect();
        let of = |part: fn(c64) -> f64| {
            let weighted = Mat::from_fn(slice.vectors.nrows(), n, |j, k| {
                part(rest[j]) * slice.vectors[(j, k)]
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

    /// `1 - T` of Numerov's formula.
    fn weight(&self, level: c64, twelfth: f64) -> Mat<c64> {
        let n = self.matrix.nrows();
        let one = |i: usize, k: usize| f64::from(u8::from(i == k));
        Mat::from_fn(n, n, |i, k| {
            let own = level * one(i, k) - self.matrix[(i, k)];
            let own = self.square * own * 2.0 + self.extra * one(i, k);
            own * twelfth + one(i, k)
        })
    }

    /// `12 (1 - T)^-1 - 10`.
    fn matrix(&self, level: c64, twelfth: f64) -> Mat<c64> {
        let n = self.matrix.nrows();
        let twelve = Mat::from_fn(n, n, |i, k| match i == k {
            true => c64::new(12.0, 0.0),
            false => c64::new(0.0, 0.0),
        });
        let mut matrix = solve(&self.weight(level, twelfth), twelve);
        for i in 0..n {
            matrix[(i, i)] -= c64::new(10.0, 0.0);
        }
        matrix
    }
}
