//! Paths of two states along straight lines from their crossing.
//!
//! On a line from the crossing to a well of the reactant, and on one along the slope of the
//! product, a path of the energy `E` needs only integrals:
//! ```text
//! beta(E) = 2 t_R(E) + 2 sigma t_P(E),   t(E) = int ds / sqrt(2 (V - E)).
//! ```
//! `s` is the mass-weighted distance from the crossing up to the turning point. The product
//! counts with `sigma = 1` when it goes on in the direction that comes from the well, and with
//! `sigma = -1` when it turns back (the inverted regime). With one coordinate these are the
//! exact paths and all of them are found. With more coordinates they are where a solve starts.
//!
//! Next to a barrier `beta(E)` can rise and fall, so one temperature can have several paths or
//! none. Those where `beta` falls with the energy carry the rate. On the others the second
//! derivative of the action over both the path and the time has the wrong sign, and the rate
//! would be imaginary.
//!
//! The transition amplitude at one energy is `exp(-W_R - sigma W_P)` with the decays
//! `W = int ds sqrt(2 (V - E))`. It is at most one, so a path that turns back with a larger decay
//! on the product carries no rate. Such paths go over a barrier of the product.

use rgsafemath_core::{blue_norm2, exact_dot_f64, exp_certified};

use crate::diabatic_states::Surface;
use crate::pes::{Pes, PesDeriv};
use crate::rearrangements::distance;

/// Samples of the energy on a line.
const SAMPLES: usize = 4_000;
/// Range of the line on the product, over the distance from the crossing to the farthest well.
const PRODUCT_RANGE: f64 = 20.0;
/// `ln` of the last distance between two samples on the product over the first one. A stiff
/// product can turn much closer to the crossing than the well of the reactant is.
const STRETCH: f64 = 14.0;
/// Integration points between the turning point and the crossing.
const POINTS: usize = 400;
/// Range of `ln((E - V_min) / (V_crossing - E))`, and its step.
const ENERGIES: f64 = 26.0;
const ENERGY_STEP: f64 = 0.1;
const BISECTIONS: usize = 60;
/// Height of a barrier that is none, over the height of the crossing.
const FLAT: f64 = 1e-9;
/// Distance of two places that are one, in the units of the coordinates.
const SAME_PLACE: f64 = 1e-6;
/// Depth of a well below the crossing, over its quantum, from which on the integral over the energy
/// corrects its path. The value is from models with three wells: up to 1.23 the path was closer to
/// the exact rate, and at 1.37 a path that merges was 2.9 times too high and the integral right.
const ENOUGH_LEVELS: f64 = 1.25;

/// A state along a straight line from the crossing.
struct Line<'a> {
    state: &'a dyn Surface,
    crossing: &'a [f64],
    /// Change of the coordinates with the mass-weighted distance.
    direction: Vec<f64>,
    length: f64,
    /// `ln` of the last distance between two samples over the first one.
    stretch: f64,
    energies: Vec<f64>,
    /// Distance and energy of the bottom, which lies between two samples.
    bottom: [f64; 2],
}

/// A state as a surface of the mass-weighted distance from the crossing alone.
pub(super) struct OnLine<'a>(&'a Line<'a>);

impl Pes for OnLine<'_> {
    fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
        let by_distance = |order: usize| xs.iter().map(|s| self.0.slopes(*s)[order]).collect();
        PesDeriv {
            energy: xs.iter().map(|s| self.0.energy(*s)).collect(),
            gradient: (deriv >= 1).then(|| by_distance(0)),
            hessian: (deriv >= 2).then(|| by_distance(1)),
        }
    }
}

/// A path of one energy on a line, from the turning point back to the crossing.
struct Leg {
    turning: f64,
    /// Time from the turning point at equal steps of `w`.
    times: Vec<f64>,
    /// `int ds sqrt(2 (V - E))`.
    decay: f64,
    /// `y = b sinh(w asinh(1 / b))` with the distance `turning y^2` from the turning point.
    b: f64,
}

/// A path along both lines at one temperature.
pub(super) struct LinePath<'a> {
    lines: [&'a Line<'a>; 2],
    legs: [Leg; 2],
    /// `sigma` of the product.
    sigma: f64,
    /// Below zero for a path with a negative time on the reactant in place of the product.
    sign: f64,
    pub(super) energy: f64,
    /// Half of the time on the reactant.
    half: f64,
    /// Time on the reactant.
    pub tau: f64,
}

impl<'a> Line<'a> {
    fn new(
        state: &'a dyn Surface,
        crossing: &'a [f64],
        direction: Vec<f64>,
        length: f64,
        stretch: f64,
    ) -> Self {
        let mut line = Self {
            state,
            crossing,
            direction,
            length,
            stretch,
            energies: Vec::new(),
            bottom: [0.0; 2],
        };
        line.energies = (0..=SAMPLES).map(|i| line.energy(line.sample(i))).collect();
        line.bottom = line.lowest();
        line
    }

    fn lowest(&self) -> [f64; 2] {
        let energies = self.energies.iter().enumerate();
        let least = energies.min_by(|a, b| a.1.total_cmp(b.1));
        let least = least.map_or(0, |(i, _)| i);
        let mut inner = self.sample(least.saturating_sub(1));
        let mut outer = self.sample((least + 1).min(SAMPLES));
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (inner + outer);
            if self.slopes(middle)[0] < 0.0 {
                inner = middle;
            } else {
                outer = middle;
            }
        }
        let (own, sampled) = (self.energy(inner), self.energies[least]);
        if own < sampled {
            [inner, own]
        } else {
            [self.sample(least), sampled]
        }
    }

    /// Distance of a sample from the crossing.
    fn sample(&self, i: usize) -> f64 {
        let part = i as f64 / SAMPLES as f64;
        if self.stretch == 0.0 {
            return self.length * part;
        }
        self.length * rgsafemath_core::expm1_certified(self.stretch * part)
            / rgsafemath_core::expm1_certified(self.stretch)
    }

    fn place(&self, s: f64) -> Vec<f64> {
        let parts = self.crossing.iter().zip(&self.direction);
        parts.map(|(x, e)| x + s * e).collect()
    }

    fn energy(&self, s: f64) -> f64 {
        self.state.energy(&self.place(s))
    }

    /// First and second derivative by the distance.
    fn slopes(&self, s: f64) -> [f64; 2] {
        let (x, e) = (self.place(s), &self.direction);
        let bend: Vec<f64> = self
            .state
            .hessian(&x)
            .chunks_exact(e.len())
            .map(|row| exact_dot_f64(row, e))
            .collect();
        [
            exact_dot_f64(&self.state.gradient(&x), e),
            exact_dot_f64(&bend, e),
        ]
    }

    /// Where a path of `energy` turns. With `to_the_end` the state has to stay below this
    /// energy from there to the end of the line, which is the well.
    fn turning(&self, energy: f64, to_the_end: bool) -> Option<f64> {
        let sampled = self.energies.iter().position(|value| *value <= energy);
        let (mut above, mut below) = match sampled {
            Some(0) => return None,
            Some(first) if to_the_end && self.energies[first..].iter().any(|v| *v > energy) => {
                return None;
            }
            Some(first) => (self.sample(first - 1), self.sample(first)),
            // Only the bottom between two samples is below this energy.
            None if !to_the_end && self.bottom[1] < energy => {
                let next = (0..=SAMPLES).find(|i| self.sample(*i) >= self.bottom[0])?;
                (self.sample(next.checked_sub(1)?), self.bottom[0])
            }
            None => return None,
        };
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (above + below);
            if self.energy(middle) > energy {
                above = middle;
            } else {
                below = middle;
            }
        }
        Some(above)
    }

    fn leg(&self, energy: f64, to_the_end: bool) -> Option<Leg> {
        let turning = self.turning(energy, to_the_end)?;
        let [slope, bend] = self.slopes(turning).map(f64::abs);
        if !(turning > 0.0 && slope > 0.0) {
            return None;
        }
        // A path that turns next to the well spends its time there.
        let b = (2.0 * slope / (bend * turning).max(slope)).sqrt().min(1.0);
        let mut leg = Leg {
            turning,
            times: vec![0.0],
            decay: 0.0,
            b,
        };
        let stretch = rgsafemath_core::asinh_certified(b.recip());
        // Time and decay by `w`.
        let rates = |i: usize| {
            let w = i as f64 / POINTS as f64;
            let y = b * rgsafemath_core::sinh_certified(w * stretch);
            let height = self.energy(turning * (1.0 - y * y)) - energy;
            let slowness = if i == 0 {
                (2.0 * slope * turning).sqrt().recip()
            } else {
                y / (2.0 * height).sqrt()
            };
            let time = 2.0
                * turning
                * slowness
                * b
                * stretch
                * rgsafemath_core::cosh_certified(w * stretch);
            [time, if i == 0 { 0.0 } else { 2.0 * height * time }]
        };
        let mut before = rates(0);
        let mut time = 0.0;
        for i in 1..=POINTS {
            let own = rates(i);
            time += 0.5 * (before[0] + own[0]) / POINTS as f64;
            leg.decay += 0.5 * (before[1] + own[1]) / POINTS as f64;
            leg.times.push(time);
            before = own;
        }
        time.is_finite().then_some(leg)
    }
}

impl Leg {
    fn time(&self) -> f64 {
        self.times[POINTS]
    }

    /// Distance from the crossing at a time from the turning point.
    fn at(&self, time: f64) -> f64 {
        let next = self.times.partition_point(|own| *own < time);
        let next = next.clamp(1, POINTS);
        let (low, high) = (self.times[next - 1], self.times[next]);
        let w = (next as f64 - 1.0 + (time - low) / (high - low)) / POINTS as f64;
        let y = self.b
            * rgsafemath_core::sinh_certified(
                w.min(1.0) * rgsafemath_core::asinh_certified(self.b.recip()),
            );
        self.turning * (1.0 - y * y).max(0.0)
    }
}

impl LinePath<'_> {
    /// `W = 2 W_R + 2 sigma W_P`.
    pub(super) fn decay(&self) -> f64 {
        self.sign * 2.0 * (self.legs[0].decay + self.sigma * self.legs[1].decay)
    }

    /// `beta(E)`.
    pub(super) fn period(&self) -> f64 {
        self.sign * 2.0 * (self.legs[0].time() + self.sigma * self.legs[1].time())
    }

    /// Whether the transition amplitude is at most one.
    pub(super) fn carries_rate(&self) -> bool {
        self.sigma > 0.0 || self.decay() > 0.0
    }

    /// Mass-weighted distance from the crossing to the well.
    pub(super) fn length(&self) -> f64 {
        self.lines[0].length
    }

    /// Both states along the lines, for a path that turns back.
    pub(super) fn states(&self) -> [OnLine<'_>; 2] {
        self.lines.map(OnLine)
    }

    /// Geometry on one state at a part of the way in time from the crossing to the turning
    /// point, and its derivative by that part.
    pub fn at(&self, alpha: usize, part: f64, beta: f64) -> [Vec<f64>; 2] {
        let line = self.lines[alpha];
        let [s, slope] = self.distance_at(alpha, part, beta);
        [
            line.place(s),
            line.direction.iter().map(|e| slope * e).collect(),
        ]
    }

    /// [`Self::at`] as the mass-weighted distance from the crossing.
    pub(super) fn distance_at(&self, alpha: usize, part: f64, beta: f64) -> [f64; 2] {
        let (line, leg) = (self.lines[alpha], &self.legs[alpha]);
        let half = if alpha == 0 {
            self.half
        } else {
            0.5 * beta - self.half
        };
        // A path colder than the lowest energy rests at the turning point.
        let time = ((1.0 - part) * half.abs() - (half.abs() - leg.time())).max(0.0);
        let s = leg.at(time);
        let speed = if time > 0.0 {
            (2.0 * (line.energy(s) - self.energy)).max(0.0).sqrt()
        } else {
            0.0
        };
        [s, speed * half.abs()]
    }
}

/// The lines from one crossing to one well, and both ways along the slope of the product.
pub(super) struct CrossingLines<'a> {
    reactant: Line<'a>,
    products: [(f64, Line<'a>); 2],
    /// Energies of the well and of the crossing.
    pub(super) bottom: f64,
    pub(super) top: f64,
    /// Whether the states cross again between the crossing and the well.
    crosses_again: bool,
    sign: f64,
}

/// Direction of a mass-weighted vector by the coordinates, for a distance of one.
fn unit(weighted: &[f64], masses: &[f64]) -> Vec<f64> {
    let size = blue_norm2(weighted);
    let parts = weighted.iter().zip(masses);
    parts.map(|(e, mass)| e / size / mass.sqrt()).collect()
}

impl<'a> CrossingLines<'a> {
    /// `range` is the mass-weighted distance from the crossing to the farthest well.
    pub fn new(
        states: [&'a dyn Surface; 2],
        masses: &[f64],
        crossing: &'a [f64],
        well: &[f64],
        range: f64,
    ) -> Self {
        let away: Vec<f64> = (well.iter().zip(crossing).zip(masses))
            .map(|((w, x), mass)| (w - x) * mass.sqrt())
            .collect();
        let gradient = states[1].gradient(crossing);
        let slope: Vec<f64> = (gradient.iter().zip(masses))
            .map(|(g, mass)| -g / mass.sqrt())
            .collect();
        let onward = -exact_dot_f64(&away, &slope).signum();
        let product = |sign: f64| {
            let slope: Vec<f64> = slope.iter().map(|g| sign * g).collect();
            let line = Line::new(
                states[1],
                crossing,
                unit(&slope, masses),
                PRODUCT_RANGE * range,
                STRETCH,
            );
            (sign * onward, line)
        };
        let length = blue_norm2(&away);
        let gap = |i: usize| {
            let part = i as f64 / SAMPLES as f64;
            let place = crossing.iter().zip(well).map(|(x, w)| x + part * (w - x));
            let place: Vec<f64> = place.collect();
            states[1].energy(&place) - states[0].energy(&place)
        };
        let near = SAMPLES / 100;
        let crosses_again = (near..=SAMPLES).any(|i| gap(i) * gap(near) < 0.0);
        Self {
            crosses_again,
            reactant: Line::new(states[0], crossing, unit(&away, masses), length, 0.0),
            products: [product(1.0), product(-1.0)],
            bottom: states[0].energy(well),
            top: states[0].energy(crossing),
            sign: 1.0,
        }
    }

    /// Mass-weighted distance of the well from the crossing.
    pub(super) fn distance(&self) -> f64 {
        self.reactant.length
    }

    /// The same lines for the inverted paths that turn on the reactant. They have the time on the
    /// product and lose that on the reactant, which is the steeper state at the crossing.
    pub(super) fn turning_on_the_reactant(mut self) -> Self {
        self.sign = -1.0;
        self
    }

    /// Whether the reactant is higher between the crossing and the well than at the crossing.
    pub(super) fn is_behind_barrier(&self) -> bool {
        self.barrier() - self.top > FLAT * (self.top - self.bottom)
    }

    /// Whether both states fall on the way to the well with no barrier in between, and the integral
    /// over the energies below the crossing has no meaning for it: the well has about one
    /// level there, or the states cross again before it.
    pub(super) fn has_no_flow_below(&self) -> bool {
        let shallow = self.top - self.bottom < ENOUGH_LEVELS * self.frequency();
        self.products[0].0 < 0.0 && !self.is_behind_barrier() && (shallow || self.crosses_again)
    }

    fn barrier(&self) -> f64 {
        let energies = self.reactant.energies.iter().copied();
        energies.fold(f64::NEG_INFINITY, f64::max)
    }

    /// Transmission through the barrier at an energy above the crossing, and `None` above it.
    pub(super) fn transmission(&self, energy: f64) -> Option<f64> {
        if energy >= self.barrier() {
            return None;
        }
        let heights = self.reactant.energies.iter().map(|own| own - energy);
        let step = self.reactant.length / SAMPLES as f64;
        let decay: f64 = heights
            .filter(|height| *height > 0.0)
            .map(|height| 2.0 * (2.0 * height).sqrt() * step)
            .sum();
        Some(exp_certified(-decay))
    }

    /// Where the region of the well ends on the way to the crossing at this energy, and `None`
    /// when nothing is in the way.
    fn region_end(&self, energy: f64) -> Option<Vec<f64>> {
        let line = &self.reactant;
        let last = line.energies.iter().rposition(|value| *value > energy)?;
        let (mut above, mut below) = (line.sample(last), line.sample((last + 1).min(SAMPLES)));
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (above + below);
            if line.energy(middle) > energy {
                above = middle;
            } else {
                below = middle;
            }
        }
        Some(line.place(above))
    }

    /// Whether this well is one with the other at this energy, as seen from the crossing.
    pub(super) fn is_one_with(&self, other: &Self, energy: f64) -> bool {
        match (self.region_end(energy), other.region_end(energy)) {
            (Some(own), Some(other)) => distance(&own, &other) < SAME_PLACE,
            (None, None) => true,
            _ => false,
        }
    }

    /// Second derivative of the reactant at the crossing on the way to the well.
    pub(super) fn bend_at_crossing(&self) -> f64 {
        self.reactant.slopes(0.0)[1]
    }

    /// Frequency along the line at the well.
    pub(super) fn frequency(&self) -> f64 {
        self.reactant.slopes(self.reactant.length)[1]
            .max(0.0)
            .sqrt()
    }

    /// The path of one energy along the product with this place in the list. `level` is
    /// `ln((E - V_min) / (V_crossing - E))`.
    pub(super) fn path(&'a self, product: usize, level: f64) -> Option<LinePath<'a>> {
        self.path_of(product, self.energy(level))
    }

    fn energy(&self, level: f64) -> f64 {
        self.bottom + (self.top - self.bottom) / (1.0 + rgsafemath_core::exp_certified(-level))
    }

    /// [`Self::path`] with the energy below the crossing. The time is that of its own period.
    pub(super) fn path_of(&'a self, product: usize, energy: f64) -> Option<LinePath<'a>> {
        let (sigma, line) = &self.products[product];
        let legs = [self.reactant.leg(energy, true)?, line.leg(energy, false)?];
        let half = legs[0].time();
        Some(LinePath {
            lines: [&self.reactant, line],
            sigma: *sigma,
            sign: self.sign,
            energy,
            half,
            tau: 2.0 * half,
            legs,
        })
    }

    /// The paths that carry the rate at `beta`.
    pub fn paths(&'a self, beta: f64) -> Vec<LinePath<'a>> {
        let mut found = Vec::new();
        for product in 0..self.products.len() {
            let mut keep = |path: Option<LinePath<'a>>| {
                found.extend(path.filter(LinePath::carries_rate));
            };
            let path = |level: f64| {
                let mut path = self.path(product, level)?;
                let excess = path.period() - beta;
                // What a path colder than the lowest energy lacks is spent on the reactant.
                path.half = 0.5 * beta - path.sigma * path.legs[1].time();
                path.tau = 2.0 * path.half;
                Some((excess, path))
            };
            let mut before = path(-ENERGIES);
            if let Some((excess, _)) = &before {
                if *excess < 0.0 {
                    keep(before.take().map(|(_, path)| path));
                    before = path(-ENERGIES);
                }
            }
            let steps = (2.0 * ENERGIES / ENERGY_STEP) as usize;
            let level = |i: usize| -ENERGIES + i as f64 * ENERGY_STEP;
            for i in 1..=steps {
                let own = path(level(i));
                match (&before, &own) {
                    (Some((low, _)), Some((high, _))) if *low >= 0.0 && *high < 0.0 => {
                        keep(root(&path, level(i - 1), level(i)));
                    }
                    // The bottom of a product that lies higher than the well is between them.
                    (None, Some((high, _))) if *high < 0.0 => {
                        keep(self.above_product(product, beta, [i - 1, i].map(level)));
                    }
                    _ => {}
                }
                before = own;
            }
        }
        found
    }

    /// The path at `beta` with an energy just above the bottom of the product, when this bottom
    /// is between two levels. The time on the product has no limit there.
    fn above_product(
        &'a self,
        product: usize,
        beta: f64,
        levels: [f64; 2],
    ) -> Option<LinePath<'a>> {
        let (sigma, line) = &self.products[product];
        let mut low = line.bottom[1];
        let [before, mut high] = levels.map(|level| self.energy(level));
        if *sigma < 0.0 || !(before..high).contains(&low) {
            return None;
        }
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (low + high);
            match self.path_of(product, middle) {
                Some(path) if path.period() < beta => high = middle,
                _ => low = middle,
            }
        }
        // What a path colder than the lowest energy lacks is spent on the product.
        self.path_of(product, high)
    }
}

/// Bisection between an energy with too long a time and one with too short a time.
fn root<'a>(
    path: &impl Fn(f64) -> Option<(f64, LinePath<'a>)>,
    mut low: f64,
    mut high: f64,
) -> Option<LinePath<'a>> {
    for _ in 0..BISECTIONS {
        let middle = 0.5 * (low + high);
        if path(middle)?.0 >= 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    path(low).map(|(_, path)| path)
}
