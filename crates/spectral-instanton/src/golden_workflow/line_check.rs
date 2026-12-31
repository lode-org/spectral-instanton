//! Check of an instanton in one coordinate.
//!
//! Steepest descent fails where the hop is less than about one quantum above the bottom of the
//! well. In the inverted regime the leading order can be far too small or too large too. One
//! reason is a branch point of the correlation function between time zero and the instanton, another one is
//! the interference of two complex hops. Neither shows in the path or in its fluctuations. In one
//! coordinate the exact rate is known, so the check takes the states on the straight line from the
//! minimum of the reactant to the hop, in mass-weighted coordinates, and compares the instanton
//! with the exact rate there.

use rgsafemath_core::blue_norm2;

use super::bound_to_free::BoundToFree;
use super::diabatic::Diabatic;
use super::unlisted_wells::{minima_below, HIGHEST_WELL, SAME_WELL};
use super::KCAL_MOL;
use crate::diabatic_states::{DiabaticStates, Polynomial, Surface};
use crate::error::SiError;
use crate::rearrangements::distance;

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
pub(super) const ROUNDING: f64 = 1e-12;
/// The check takes these parts of the thermal time, one after the other, until both rates on the
/// line are known. The exact rate of deep tunnelling is lost in rounding errors, and in the cold
/// the ratio hardly changes with the temperature.
const WARMER: [f64; 4] = [1.0, 0.8, 0.65, 0.5];
/// Largest distance from the minimum, by that of the hop.
const FARTHEST: f64 = 100.0;
/// Range of the search for the way out of a product that is closed next to the reactant, by the
/// distance of the hop, and the smallest step of it relative to the distance so far.
const WAY_OUT: f64 = 1e4;
const SMALLEST_GROWTH: f64 = 2e-3;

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
        let wells = || std::iter::once(&states.minimum).chain(&states.other_minima);
        let energies = wells().map(|well| states.states[0].energy(well));
        let lowest = energies.fold(f64::INFINITY, f64::min);
        let known = |x: f64| {
            let place = minimum
                .iter()
                .zip(&direction)
                .map(|(start, e)| start + x * e);
            let place: Vec<f64> = place.collect();
            wells().any(|well| distance(well, &place) <= SAME_WELL)
        };
        let mut on_line_states = DiabaticStates {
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
        on_line_states.other_minima =
            other_minima(&on_line_states.states[0], length, lowest, known);
        let model = Diabatic::of_states(on_line_states)?;
        Ok(Self { model, hop: length })
    }

    pub fn states(&self) -> &Diabatic {
        &self.model
    }

    /// Energy of the hop above the bottom of the well, over that of a quantum on the line.
    pub fn quanta_to_hop(&self) -> f64 {
        let reactant = &self.model.states[0];
        let [bottom, _, curvature] = reactant.along(0.0);
        (reactant.energy(&[self.hop]) - bottom) / curvature.max(0.0).sqrt()
    }

    /// `ln` of the instanton rate over the exact rate on the line, or `None` where the path runs
    /// past the part of the product that the exact rate has. The product of the path turns up
    /// there, and that of the exact rate goes on falling, so the two are of different states.
    pub fn log_ratio(&self, beta: f64) -> Result<Option<f64>, SiError> {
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
        let at = |part: &f64| -> Result<Option<f64>, SiError> {
            let (log_rate, turns) = self.model.paths_on_line(part * beta)?;
            if turns.iter().any(|x| !(within[0]..=within[1]).contains(x)) {
                return Ok(None);
            }
            Ok(Some(log_rate - exact.log_rate(part * beta)?.log_rate))
        };
        let mut warmer = WARMER[1..].iter().map(at);
        at(&WARMER[0]).or_else(|error| warmer.find_map(Result::ok).ok_or(error))
    }

    fn end(&self, sign: f64) -> Result<f64, SiError> {
        end(&self.model.states[0], self.hop, sign)
    }

    fn kept_product(&self) -> Result<[f64; 2], SiError> {
        let [reactant, product] = &self.model.states;
        kept_product(reactant, product, self.hop)
    }

    /// Height of the barrier that closes the product, above the lowest level of the reactant or above
    /// `energy` when that is higher. `None` for a product that is open there or that rises on both
    /// sides for good.
    ///
    /// The integral over real time ends before the system comes back, and the instanton has only the
    /// first pass, so both take such a product for an open one.
    pub fn closing_barrier(&self, energy: f64) -> Option<f64> {
        let level = energy.max(self.lowest_level());
        let lowest = self.lowest_top(level);
        (lowest > level && lowest.is_finite()).then_some(lowest - level)
    }

    /// Whether the product is open and rises somewhere before each way out, so that a part of the
    /// system comes back at every energy.
    pub fn sends_back(&self) -> bool {
        self.lowest_top(self.lowest_level()).is_finite()
    }

    fn lowest_level(&self) -> f64 {
        let [bottom, _, curvature] = self.model.states[0].along(0.0);
        bottom + 0.5 * curvature.max(0.0).sqrt()
    }

    /// The lower one of [`Self::top_before_way_out`] on both sides, and infinity for a product
    /// without a way out.
    fn lowest_top(&self, level: f64) -> f64 {
        let falling = -self.model.states[1].along(self.hop)[1].signum();
        let ways = [falling, -falling].map(|sign| self.top_before_way_out(sign, level));
        ways.into_iter().flatten().fold(f64::INFINITY, f64::min)
    }

    /// Highest point of the product between the hop and the place on the side `sign` from where it
    /// stays below `level`, without the way down from the hop itself. `None` where it has no such
    /// place.
    fn top_before_way_out(&self, sign: f64, level: f64) -> Option<f64> {
        let product = &self.model.states[1];
        let mut last = product.energy(&[self.hop]);
        let (mut turned, mut top) = (false, f64::NEG_INFINITY);
        let mut step = 1.0 / SAMPLES as f64;
        let mut way = 0.0;
        while way < WAY_OUT {
            way += step;
            step = step.max(way * SMALLEST_GROWTH);
            let energy = product.energy(&[self.hop * (1.0 + sign * way)]);
            turned |= energy > last;
            if turned {
                top = top.max(energy);
            }
            last = energy;
        }
        (last < level).then_some(top)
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

/// Where the reactant ends on the side `sign`: behind its turning point at the energy of the
/// hop.
fn end(reactant: &dyn Surface, hop: f64, sign: f64) -> Result<f64, SiError> {
    let height = reactant.energy(&[hop]);
    let momentum = |x: f64| (2.0 * (reactant.energy(&[x]) - height)).max(0.0).sqrt();
    let step = STEP
        / (2.0 * (height - reactant.energy(&[0.0])).abs())
            .sqrt()
            .max(1.0 / hop);
    let (mut x, mut decay) = (0.0_f64, 0.0);
    while decay < REACH {
        x += sign * step;
        decay += step * momentum(x);
        if x.abs() > FARTHEST * hop {
            return Err(SiError::value(
                "the reactant is not bound on the line from its minimum to the hop",
            ));
        }
    }
    Ok(x)
}

/// Region of the line where the product is taken as it is.
pub(super) fn kept_product(
    reactant: &dyn Surface,
    product: &dyn Surface,
    hop: f64,
) -> Result<[f64; 2], SiError> {
    let slope = product.along(hop)[1];
    let steep = |x: f64| product.along(x)[1] / slope >= SMALLEST_SLOPE;
    // The product falls from the hop towards `open`.
    let open = -slope.signum();
    let ends = [open, -open].map(|sign| -> Result<f64, SiError> {
        let end = end(reactant, hop, sign)?;
        let points = (0..=SAMPLES).map(|i| hop + (end - hop) * i as f64 / SAMPLES as f64);
        Ok(points.take_while(|x| steep(*x)).last().unwrap_or(hop))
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

/// The wells of the reactant on the line, without the one at 0. The exact rate has the levels of
/// all of them. A well without a level below the barrier around it has no population of its own, and
/// it counts only if it is one of the `known` wells, since the paths to compare have it then as well.
fn other_minima(
    reactant: &Polynomial,
    hop: f64,
    lowest: f64,
    known: impl Fn(f64) -> bool,
) -> Vec<Vec<f64>> {
    let highest = reactant.energy(&[hop]).max(lowest + HIGHEST_WELL);
    minima_below(reactant, hop, highest)
        .into_iter()
        .filter(|(x, is_flat)| !is_flat || known(*x))
        .map(|(x, _)| vec![x])
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;
    use crate::diabatic_states::StatesConfig;
    use crate::units::KB_HARTREE;

    fn term(coefficient: f64, name: &str, power: i32) -> Value {
        json!({"coefficient": coefficient, "powers": {name: power}})
    }

    fn mixed(coefficient: f64, x: i32, y: i32) -> Value {
        json!({"coefficient": coefficient, "powers": {"x": x, "y": y}})
    }

    /// The line from the minimum at zero to `hop`. The product has the energy `height` at zero.
    fn line(
        name: &str,
        reactant: Vec<Value>,
        height: f64,
        mut product: Vec<Value>,
        mass: f64,
        hop: &[f64],
    ) -> Result<Line, SiError> {
        let coordinates = &["x", "y"][..hop.len()];
        product.push(json!({"coefficient": height}));
        let file = std::env::temp_dir().join(format!("line-check-{}-{name}", std::process::id()));
        let zero = vec![0.0; hop.len()];
        let states = json!({
            "coordinates": coordinates,
            "states": [
                {"name": "r", "energy_hartree": reactant, "minima_bohr": [zero]},
                {"name": "p", "energy_hartree": product},
            ],
            "couplings": [{
                "between": ["r", "p"],
                "energy_hartree": [{"coefficient": 2e-4}],
                "crossings_bohr": [hop],
            }],
        });
        std::fs::write(&file, states.to_string()).unwrap();
        let config = StatesConfig::Polynomial {
            file: file.clone(),
            reactant: "r".to_string(),
            product: "p".to_string(),
        };
        let read = DiabaticStates::read(&vec![mass; hop.len()], &config).unwrap();
        std::fs::remove_file(file).unwrap();
        Line::new(&read, &zero, hop)
    }

    fn ratio(line: Result<Line, SiError>, temperature: f64) -> f64 {
        let beta = 1.0 / (KB_HARTREE * temperature);
        line.unwrap().log_ratio(beta).unwrap().unwrap().exp()
    }

    /// The exact rate of the first model is that of a grid.
    #[test]
    fn the_ratio_is_that_of_the_rates_in_one_coordinate() {
        let soft = vec![
            term(0.041_179_654_4, "x", 2),
            term(0.041_862_750_5, "x", 3),
            term(0.024_091_675_6, "x", 4),
            term(0.013_779_330_3, "x", 5),
            term(0.004_679_950_5, "x", 6),
        ];
        let falling = vec![term(-0.020_129_786_2, "x", 1)];
        let far = line(
            "far",
            soft,
            -0.006_247_765_9,
            falling,
            1.007_192_7,
            &[-1.052_306_544_8],
        );
        let far = ratio(far, 526.3);
        assert!((far - 0.2086).abs() < 1e-3, "{far}");
        // The hop is a little beside the minimum in the second case. On such a line the highest
        // term of the reactant is lost in the rounding, and the one that is left does not bind it.
        for (name, quartic, y) in [("straight", 0.0, 0.0), ("beside", 0.01, 2e-4)] {
            let reactant = vec![
                term(0.17, "x", 2),
                term(0.02, "y", 2),
                mixed(0.01, 1, 2),
                term(quartic, "y", 4),
            ];
            let product = vec![term(0.18, "x", 1), term(0.02, "y", 2)];
            let near = line(name, reactant, -0.03, product, 1.008, &[0.2, y]);
            let near = ratio(near, 300.0);
            assert!((near - 1.08).abs() < 0.02, "{name}: {near}");
        }
    }

    /// The slope of the reactant is `k x ((x - 0.8)^2 - flat)`, so that it has a shelf at 0.8 and,
    /// with `flat` above zero, a well there that is too flat for a level.
    #[test]
    fn a_shelf_on_the_line_is_no_well() {
        let [without, with] = [("shelf", -1e-5), ("flat-well", 1e-5)].map(|(name, flat)| {
            let (k, shelf, hop) = (0.293, 0.8, 1.1_f64);
            let square = shelf * shelf - flat;
            let parts = [0.5 * k * square, -2.0 * k * shelf / 3.0, 0.25 * k];
            let height = hop * hop * (parts[0] + hop * (parts[1] + hop * parts[2]));
            let reactant = (2..).zip(parts).map(|(n, c)| term(c, "x", n)).collect();
            let product = vec![term(0.06, "x", 1)];
            let own = line(name, reactant, height - 0.06 * hop, product, 1.008, &[hop]);
            ratio(own, 1000.0)
        });
        assert!((with / without - 1.0).abs() < 1e-2, "{without} {with}");
    }

    /// Three products that cross the reactant at 1 with the slope 0.2. The cubic one has its top of
    /// 0.09686 at -3.25, and goes down behind it. The lowest level is at 0.0041.
    #[test]
    fn a_product_is_closed_only_by_a_barrier_before_its_way_out() {
        let above = |energy: f64, name: &str, level: f64, parts: [f64; 3]| {
            let reactant = vec![term(0.0618, "x", 2)];
            let product = (1..).zip(parts);
            let product = product
                .map(|(power, part)| term(part, "x", power))
                .collect();
            let own = line(name, reactant, level, product, 1.008, &[1.0]).unwrap();
            own.closing_barrier(energy)
        };
        let barrier = |name: &str, level: f64, parts| above(f64::NEG_INFINITY, name, level, parts);
        assert!(barrier("falling", -0.1382, [0.2, 0.0, 0.0]).is_none());
        assert!(barrier("holding", -0.0382, [0.0, 0.1, 0.0]).is_none());
        let closed = barrier("closed", -0.0502, [0.036, 0.064, 0.012]).unwrap();
        assert!((closed - (0.09686 - 0.0041)).abs() < 1e-5, "{closed}");
        // A path that is higher than the lowest level sees less of the barrier, or nothing.
        let from = |energy: f64| above(energy, "path", -0.0502, [0.036, 0.064, 0.012]);
        assert_eq!(from(0.002), Some(closed));
        let lower = from(0.05).unwrap();
        assert!((lower - (0.09686 - 0.05)).abs() < 1e-5, "{lower}");
        assert!(from(0.1).is_none());
    }

    #[test]
    fn a_product_that_turns_before_the_minimum_has_no_ratio() {
        let reactant = vec![
            term(0.031_085_874, "x", 2),
            term(-0.048_781_260_9, "x", 3),
            term(0.037_490_471_4, "x", 4),
            term(-0.023_505_451_6, "x", 5),
            term(0.016_465_634_9, "x", 6),
            term(0.020_070_372_8, "y", 2),
            mixed(0.011_598_282_7, 2, 1),
            mixed(-0.018_397_454_9, 1, 2),
            term(0.006_894_150_6, "y", 4),
        ];
        let product = vec![
            term(0.023_065_446_9, "x", 1),
            term(0.079_635_990_2, "y", 2),
            term(-0.000_380_288, "y", 1),
        ];
        let hop = [0.1987, -0.2842];
        let own = line(
            "turns",
            reactant,
            -0.008_986_526_1,
            product,
            1.007_825_03,
            &hop,
        );
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let error = own.unwrap().log_ratio(beta).unwrap_err().to_string();
        assert!(error.contains("turns between the hop"), "{error}");
    }
}
