//! Check of an inverted instanton in one coordinate.
//!
//! The leading order can be far too small or too large in the inverted regime. One reason is a
//! branch point of the correlation function between time zero and the instanton, another one is
//! the interference of two complex hops. Neither shows in the path or in its fluctuations. In one
//! coordinate the exact rate is known, so the check takes the states on the straight line from the
//! minimum of the reactant to the hop, in mass-weighted coordinates, and compares the instanton
//! with the exact rate there.

use rgsafemath_core::blue_norm2;

use super::bound_to_free::BoundToFree;
use super::diabatic::Diabatic;
use super::KCAL_MOL;
use crate::diabatic_states::{DiabaticStates, Polynomial};
use crate::error::SiError;

/// `int |p| dx` behind the turning point at the energy of the hop up to which the product is taken
/// as it is.
const REACH: f64 = 6.0;
/// Smallest slope of the product relative to that at the hop. A product that is bound on the line
/// goes on as a straight line from there, since the reaction leaves it in another coordinate.
const SMALLEST_SLOPE: f64 = 0.3;
/// Points on the line where the slope and the gap of the states are looked at.
const SAMPLES: usize = 2_000;
/// Step of the search for the end of the reactant, by the inverse momentum at its minimum.
const STEP: f64 = 0.02;
/// Largest term of a state at the hop, by the largest of all, that is left out as a rounding error
/// of the direction of the line.
const ROUNDING: f64 = 1e-12;
/// The check takes these parts of the thermal time, one after the other, until both rates on the
/// line are known. The exact rate of deep tunnelling is lost in rounding errors, and in the cold
/// the ratio hardly changes with the temperature.
const WARMER: [f64; 4] = [1.0, 0.8, 0.65, 0.5];
/// Largest distance from the minimum, by that of the hop.
const FARTHEST: f64 = 100.0;
/// Range of the search for other wells on the line, by the distance of the hop.
const WELLS_WITHIN: f64 = 10.0;
/// Halvings of the stretch that has such a well.
const HALVINGS: usize = 60;

/// The states on the line, with the mass 1. The minimum of the reactant is at 0.
pub(super) struct Line {
    model: Diabatic,
    hop: f64,
}

impl Line {
    pub fn new(states: &DiabaticStates, minimum: &[f64], hop: &[f64]) -> Result<Self, SiError> {
        let roots: Vec<f64> = states.masses.iter().map(|mass| mass.sqrt()).collect();
        let way = hop.iter().zip(minimum).zip(&roots);
        let way: Vec<f64> = way.map(|((x, start), root)| (x - start) * root).collect();
        let length = blue_norm2(&way);
        if !(length > 0.0 && length.is_finite()) {
            return Err(SiError::value("the hop is at the minimum of the reactant"));
        }
        let direction: Vec<f64> = way
            .iter()
            .zip(&roots)
            .map(|(part, root)| part / length / root)
            .collect();
        let on_line = |surface: &Polynomial| surface.on_line(minimum, &direction, length, ROUNDING);
        let mut states = DiabaticStates {
            coordinates: vec!["line".to_string()],
            masses_amu: vec![1.0 / crate::dft::AMU_TO_AU],
            masses: vec![1.0],
            names: states.names.clone(),
            states: states.states.each_ref().map(on_line),
            coupling: on_line(&states.coupling),
            minimum: vec![0.0],
            other_minima: Vec::new(),
            crossings: vec![vec![length]],
        };
        states.other_minima = other_minima(&states.states[0], length);
        let model = Diabatic::of_states(states)?;
        Ok(Self { model, hop: length })
    }

    /// `ln` of the instanton rate over the exact rate on the line.
    pub fn log_ratio(&self, beta: f64) -> Result<f64, SiError> {
        let within = self.kept_product()?;
        let [reactant, product] = &self.model.states;
        let minima = std::iter::once(0.0).chain(self.model.other_minima.iter().map(|x| x[0]));
        let exact = BoundToFree {
            reactant,
            product,
            coupling: &self.model.coupling,
            mass: 1.0,
            minima: [
                minima.clone().fold(f64::INFINITY, f64::min),
                minima.fold(f64::NEG_INFINITY, f64::max),
            ],
            crossing: reactant.energy(&[self.hop]),
            product_within: Some(within),
        };
        let at = |part: &f64| -> Result<f64, SiError> {
            let log_rate = self.model.log_rate_of_paths(part * beta)?;
            Ok(log_rate - exact.log_rate(part * beta)?.log_rate)
        };
        let mut warmer = WARMER[1..].iter().map(at);
        at(&WARMER[0]).or_else(|error| warmer.find_map(Result::ok).ok_or(error))
    }

    /// Where the reactant ends on the side `sign`: behind its turning point at the energy of the
    /// hop.
    fn end(&self, sign: f64) -> Result<f64, SiError> {
        let reactant = &self.model.states[0];
        let height = reactant.energy(&[self.hop]);
        let momentum = |x: f64| (2.0 * (reactant.energy(&[x]) - height)).max(0.0).sqrt();
        let step = STEP
            / (2.0 * (height - reactant.energy(&[0.0])).abs())
                .sqrt()
                .max(1.0 / self.hop);
        let (mut x, mut decay) = (0.0_f64, 0.0);
        while decay < REACH {
            x += sign * step;
            decay += step * momentum(x);
            if x.abs() > FARTHEST * self.hop {
                return Err(SiError::value(
                    "the reactant is not bound on the line from its minimum to the hop",
                ));
            }
        }
        Ok(x)
    }

    /// Region of the line where the product is taken as it is.
    fn kept_product(&self) -> Result<[f64; 2], SiError> {
        let product = &self.model.states[1];
        let slope = product.along(self.hop)[1];
        let steep = |x: f64| product.along(x)[1] / slope >= SMALLEST_SLOPE;
        // The product falls from the hop towards `open`.
        let open = -slope.signum();
        let ends = [open, -open].map(|sign| -> Result<f64, SiError> {
            let end = self.end(sign)?;
            let points =
                (0..=SAMPLES).map(|i| self.hop + (end - self.hop) * i as f64 / SAMPLES as f64);
            Ok(points.take_while(|x| steep(*x)).last().unwrap_or(self.hop))
        });
        let [falling, rising] = ends;
        let (falling, rising) = (falling?, rising?);
        // The minimum of the reactant is at 0.
        if falling * open < 0.0 || rising * open > 0.0 {
            return Err(SiError::value(
                "the product turns between the hop and the minimum of the reactant, on the line \
                 through both",
            ));
        }
        Ok([falling.min(rising), falling.max(rising)])
    }

    /// Lowest other crossing on the line, if it is below the hop: its energy.
    pub fn lower_crossing(&self) -> Option<f64> {
        let [reactant, product] = &self.model.states;
        let gap = |x: f64| product.energy(&[x]) - reactant.energy(&[x]);
        let [first, last] = [self.end(-1.0).ok()?, self.end(1.0).ok()?];
        let place = |i: usize| first + (last - first) * i as f64 / SAMPLES as f64;
        let width = (last - first) / SAMPLES as f64;
        let height = reactant.energy(&[self.hop]);
        (0..SAMPLES)
            .map(|i| (place(i), place(i + 1)))
            .filter(|(a, b)| gap(*a) * gap(*b) <= 0.0 && (a - self.hop).abs() > 2.0 * width)
            .map(|(a, b)| {
                let (from, to) = (gap(a), gap(b));
                let x = if from == to {
                    a
                } else {
                    a + (b - a) * from / (from - to)
                };
                reactant.energy(&[x])
            })
            .filter(|energy| *energy < height - 1e-3 * KCAL_MOL)
            .min_by(f64::total_cmp)
    }
}

/// The wells of a state on the line that are lower than its energy at the hop, without the one at
/// 0. The levels in them are part of the exact rate. A well counts only if its lowest level is
/// below the barrier around it, since the harmonic partition function of a flatter one has no
/// meaning.
fn other_minima(reactant: &Polynomial, hop: f64) -> Vec<Vec<f64>> {
    let height = reactant.energy(&[hop]);
    let slope = |x: f64| reactant.along(x)[1];
    let range = WELLS_WITHIN * hop;
    let width = 2.0 * range / SAMPLES as f64;
    let place = |i: usize| i as f64 * width - range;
    (0..SAMPLES)
        .map(|i| (place(i), place(i + 1)))
        .filter(|(a, b)| a.abs() > width && b.abs() > width && slope(*a) < 0.0 && slope(*b) >= 0.0)
        .map(|(mut a, mut b)| {
            for _ in 0..HALVINGS {
                let middle = 0.5 * (a + b);
                if slope(middle) < 0.0 {
                    a = middle;
                } else {
                    b = middle;
                }
            }
            b
        })
        .filter(|x| {
            let [energy, _, curvature] = reactant.along(*x);
            let level = energy + 0.5 * curvature.max(0.0).sqrt();
            energy < height && level < barrier_around(reactant, *x, width, range)
        })
        .map(|x| vec![x])
        .collect()
}

/// Lowest energy that leads from the well at `x` to a lower point, in steps of `width` and up to
/// the distance `range` from 0.
fn barrier_around(reactant: &Polynomial, x: f64, width: f64, range: f64) -> f64 {
    let bottom = reactant.energy(&[x]);
    let top = |sign: f64| {
        let mut top = bottom;
        for y in (1..).map(|i| x + sign * f64::from(i) * width) {
            let energy = reactant.energy(&[y]);
            if energy < bottom {
                return top;
            }
            if y.abs() > range {
                break;
            }
            top = top.max(energy);
        }
        f64::INFINITY
    };
    top(-1.0).min(top(1.0))
}
