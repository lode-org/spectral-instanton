//! The rate at an energy between two levels.
//!
//! The reactant has no state there. On the side of the crossing its function only has to decay
//! outward, so it depends on the energy alone, and
//! ```text
//! a(E) = 2 pi V sqrt(rho) int phi psi dq
//! ```
//! with it. The wall on the other side sets which energies are levels. So `a(E)` is that of a bond
//! whose wall is moved until it has a level at `E`: the level below with the wall pushed in, or the
//! level above with the wall pulled out. Where the curves cross on one side only, both are the same
//! number. With crossings on both sides, or a wall that has to go far, its place and its shape
//! matter. The amplitude goes from one level to the other on the way between them. The difference
//! of the two and that to a wall of another shape are parts of the error.

use std::f64::consts::PI;

use rgsafemath_core::{exact_dot_f64, exp_certified, ln_certified};

use super::super::{bisect, DIFFERENCE};
use super::{in_logarithms, Bound, Probability, Signed, Turned, LEAST};

/// `ln` of the largest stretch of a wall, and of the smallest one. Behind that the steep wall moves
/// through the minimum.
const STRETCH: [f64; 2] = [-3.0, 2.5];
/// Farthest place of a steep wall behind the minimum.
const FARTHEST_WALL: f64 = 4.0;
/// First step to a wall with a level at an energy.
const FIRST_STRETCH: f64 = 0.2;
/// Largest distance of that level to the energy.
const SAME_ENERGY: f64 = 1e-9;
const SEARCHES: usize = 60;
/// Largest cubic part of a wall that is pushed in, and its first step.
const MOST_CUBIC: f64 = 300.0;
const FIRST_CUBIC: f64 = 0.02;
/// What other shapes of the wall change in the middle between two levels, over the amplitude. Walls
/// with a flat piece at the minimum and hard ones gave up to 0.007 more than the two here.
const OTHER_SHAPES: f64 = 0.01;
/// Length of a wall with such a part behind the samples, over that of the samples.
const LONGER: f64 = 0.3;
/// Levels on each side that the density of states at a level is taken from.
const NEIGHBOURS: usize = 2;
/// A wall higher than this above the lowest energy is as good as one without end.
const HIGHEST_WALL: f64 = 2_000.0;

struct Between {
    /// `a(E) / sqrt(rho(E))`.
    amplitude: f64,
    log_density: f64,
    /// What the place of the wall leaves open.
    open: f64,
    rounding: f64,
}

/// The wall of the reactant that is moved.
#[derive(Clone, Copy)]
struct Wall {
    minimum: f64,
    bottom: f64,
    /// `1` for the wall at the longer bonds.
    side: f64,
}

/// How the wall is moved.
#[derive(Clone, Copy)]
enum Shape {
    /// By a factor that all distances from the minimum get.
    Stretched,
    /// By a part that grows with the cube of the distance from the minimum.
    Cubic,
}

/// The rate at an energy between the levels `lower` and `upper`, and `ln rho(E)`. `outward` is whether the states
/// cross at a bond longer than that of the minimum.
pub(super) fn rate_between(
    grids: &[Turned<'_>; 2],
    energy: f64,
    [lower, upper]: [&Signed; 2],
    outward: bool,
) -> Option<(Probability, f64)> {
    let part = (energy - lower.energy) / (upper.energy - lower.energy);
    let number = lower.level.level.number;
    let [found, coarse] = grids
        .each_ref()
        .map(|grid| grid.between(energy, number, part, outward));
    let (found, coarse) = (found?, coarse?);
    let value = found.amplitude;
    let samples = (value - coarse.amplitude).abs() + LEAST * value.abs();
    let error = samples + found.open + found.rounding;
    let least = if value.abs() > error {
        0.0
    } else {
        error * error / 3.0
    };
    let row = in_logarithms(value * value + least, (2.0 * value.abs() + error) * error)?;
    let between = Some([lower.level.level, upper.level.level]);
    Some((Probability { between, ..row }, found.log_density))
}

impl Turned<'_> {
    fn between(&self, energy: f64, number: usize, part: f64, outward: bool) -> Option<Between> {
        let wall = self.wall_to_move(outward)?;
        let own = [number, number + 1].map(|number| self.density(number, energy));
        let [lower, upper] = own.map(|density| density.map(ln_certified));
        let log_density = (1.0 - part) * lower? + part * upper?;
        let density = exp_certified(log_density);
        let amplitude = |number: usize, shape: Shape| {
            let (moved, bound) = self.with_level(wall, shape, number, energy)?;
            let [overlap, rounding] = moved.overlap(&bound)?;
            // The function of the level is positive on the side of the crossing.
            let sign = if outward && number % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            let scale = 2.0 * PI * (moved.density(number, energy)? / density).sqrt();
            Some([sign * scale * overlap, scale * rounding])
        };
        // From one level, with the difference that the shape of the wall makes.
        let from = |number: usize| match [Shape::Stretched, Shape::Cubic]
            .map(|shape| amplitude(number, shape))
        {
            [Some([one, rounding]), Some([other, _])] => Some([one, (one - other).abs(), rounding]),
            [Some([one, rounding]), None] | [None, Some([one, rounding])] => {
                Some([one, 0.0, rounding])
            }
            [None, None] => None,
        };
        let (amplitude, open, rounding) = match [from(number), from(number + 1)] {
            [Some([below, one, first]), Some([above, other, second])] => (
                (1.0 - part) * below + part * above,
                // Zero at both levels, and half the difference in the middle.
                2.0 * part * (1.0 - part) * (below - above).abs()
                    + (one * (2.0 - 2.0 * part).min(1.0)).max(other * (2.0 * part).min(1.0)),
                first.max(second),
            ),
            // The other wall would be too far away.
            [Some([only, shape, rounding]), None] | [None, Some([only, shape, rounding])] => {
                (only, part * (1.0 - part) * only.abs() + shape, rounding)
            }
            [None, None] => return None,
        };
        Some(Between {
            amplitude,
            log_density,
            open: open + 4.0 * part * (1.0 - part) * OTHER_SHAPES * amplitude.abs(),
            rounding,
        })
    }

    /// The reactant with its rotation, and its slope.
    fn reactant_at(&self, place: f64) -> [f64; 2] {
        let steps = self.steps;
        let [value, slope] = steps.near.with_tangents(place);
        let arm = steps.length[0] + steps.length[1] * place;
        let turning = 0.5 * self.square / (arm * arm * steps.omega);
        [
            value + turning,
            slope - 2.0 * turning * steps.length[1] / arm,
        ]
    }

    /// The wall on the other side of the crossing.
    fn wall_to_move(&self, outward: bool) -> Option<Wall> {
        let last = self.reactant.len() - 1;
        let lowest = (0..=last).min_by(|a, b| self.reactant[*a].total_cmp(&self.reactant[*b]))?;
        if lowest == 0 || lowest == last {
            return None;
        }
        let [from, to] =
            [lowest - 1, lowest + 1].map(|i| self.steps.start + i as f64 * self.steps.step);
        let minimum = bisect(from, to, |place| self.reactant_at(place)[1] < 0.0);
        Some(Wall {
            minimum,
            bottom: self.reactant_at(minimum)[0],
            side: if outward { -1.0 } else { 1.0 },
        })
    }

    /// The states with a wall that is moved by `by`, in for a negative one. For a stretched wall this
    /// is the logarithm of the factor by which it is wider.
    fn with_wall(&self, wall: Wall, shape: Shape, by: f64) -> Self {
        let Wall {
            minimum,
            bottom,
            side,
        } = wall;
        let (stretch, cubic) = match shape {
            Shape::Stretched => (by, 0.0),
            Shape::Cubic => (0.0, by),
        };
        let [steepest, _] = STRETCH;
        let factor = exp_certified(stretch.max(steepest));
        let behind = (steepest - stretch).max(0.0);
        let corner = minimum - side * behind;
        let height = self.reactant_at(corner)[0];
        let moved = |place: f64| {
            let far = (place - corner) * side;
            let value = if far > 0.0 {
                height + self.reactant_at(minimum + side * far / factor)[0]
                    - bottom
                    - cubic * far.powi(3)
            } else {
                self.reactant_at(place)[0]
            };
            value.min(bottom + HIGHEST_WALL)
        };
        let (start, step) = (self.steps.start, self.steps.step);
        let last = self.reactant.len() - 1;
        let end = if side < 0.0 {
            start
        } else {
            start + last as f64 * step
        };
        let longer = if cubic > 0.0 { LONGER } else { factor - 1.0 };
        let more = (longer.max(0.0) * (end - minimum).abs() / step).ceil() as usize;
        let [before, after] = if side < 0.0 { [more, 0] } else { [0, more] };
        let place = |i: usize| start + (i as f64 - before as f64) * step;
        let product = (1..=before)
            .rev()
            .map(|back| self.before_samples(back))
            .chain(self.product.iter().copied())
            .chain((1..=after).map(|i| self.far(end + i as f64 * step)[0]));
        Self {
            steps: self.steps,
            square: self.square,
            before,
            reactant: (0..=last + more).map(|i| moved(place(i))).collect(),
            product: product.collect(),
            wall: self.wall.iter().skip(before).copied().collect(),
        }
    }

    /// The largest cubic part that can be taken from the wall. With more it turns down and is the
    /// side of another well.
    fn most_cubic(&self, wall: Wall) -> f64 {
        let last = self.reactant.len() - 1;
        let end = if wall.side < 0.0 { 0 } else { last };
        let place = |i: usize| self.steps.start + i as f64 * self.steps.step;
        let length = (place(end) - wall.minimum).abs() * (1.0 + LONGER);
        let count = (length / self.steps.step) as usize;
        let rises = (1..=count).map(|i| {
            let far = i as f64 * self.steps.step;
            let slope = self.reactant_at(wall.minimum + wall.side * far)[1] * wall.side;
            slope / (3.0 * far * far)
        });
        rises.fold(MOST_CUBIC, f64::min)
    }

    /// The bond with the wall where the level `number` has this energy.
    fn with_level(
        &self,
        wall: Wall,
        shape: Shape,
        number: usize,
        energy: f64,
    ) -> Option<(Self, Bound)> {
        let at = |by: f64| {
            let moved = self.with_wall(wall, shape, by);
            let bound = moved.any_level(number, energy)?;
            Some((bound.energy - energy, moved, bound))
        };
        let (miss, moved, bound) = at(0.0)?;
        if miss.abs() < SAME_ENERGY {
            return Some((moved, bound));
        }
        let [steepest, widest] = STRETCH;
        let (direction, most) = match (shape, miss < 0.0) {
            (Shape::Stretched, true) => (-1.0, FARTHEST_WALL - steepest),
            (Shape::Stretched, false) => (1.0, widest),
            (Shape::Cubic, true) => (-1.0, MOST_CUBIC),
            (Shape::Cubic, false) => (1.0, self.most_cubic(wall)),
        };
        // Two places with their energies, in the end on both sides of the one that is asked for.
        let mut known = [(0.0, miss), (0.0, miss)];
        let (mut step, growth) = match shape {
            Shape::Stretched => (FIRST_STRETCH, 1.5),
            Shape::Cubic => (FIRST_CUBIC, 3.0),
        };
        while known[1].1 * miss > 0.0 {
            let by = known[1].0 + direction * step;
            if by.abs() > most {
                return None;
            }
            known = [known[1], (by, at(by)?.0)];
            step *= growth;
        }
        let mut last = 0;
        for _ in 0..SEARCHES {
            let [(a, f), (b, g)] = known;
            let by = b - g * (b - a) / (g - f);
            let (miss, moved, bound) = at(by)?;
            if miss.abs() < SAME_ENERGY || (b - a).abs() < SAME_ENERGY {
                return Some((moved, bound));
            }
            let own = usize::from(miss * g > 0.0);
            known[own] = (by, miss);
            if own == last {
                known[1 - own].1 *= 0.5;
            }
            last = own;
        }
        None
    }

    /// A level at any height. The search starts at `guess`.
    fn any_level(&self, number: usize, guess: f64) -> Option<Bound> {
        let last = self.reactant.len() - 1;
        let top = self.reactant[0].min(self.reactant[last]);
        self.level(number, [self.bottom(), top], guess)
            .filter(Bound::ends_inside)
    }

    /// `dn/dE` at a level, from the polynomial through the energies of its neighbours.
    pub(super) fn density(&self, number: usize, near: f64) -> Option<f64> {
        let own = self.any_level(number, near)?.energy;
        let mut levels = vec![(0.0, own)];
        for direction in [-1.0, 1.0] {
            let mut guess = own + direction;
            for away in 1..=NEIGHBOURS {
                let other = if direction < 0.0 {
                    number.checked_sub(away)
                } else {
                    Some(number + away)
                };
                let Some(found) = other.and_then(|other| self.any_level(other, guess)) else {
                    break;
                };
                guess = found.energy + direction;
                levels.push((direction * away as f64, found.energy));
            }
        }
        let mut slope = Vec::with_capacity(levels.len());
        let mut energies = Vec::with_capacity(levels.len());
        for (i, (place, energy)) in levels.iter().enumerate() {
            let others = || (levels.iter().enumerate()).filter(move |(j, _)| *j != i);
            let below: f64 = others().map(|(_, (other, _))| place - other).product();
            // The derivative at zero of the polynomial that is one here and zero at the others.
            let above: f64 = others()
                .map(|(left_out, _)| {
                    let rest = others().filter(|(j, _)| *j != left_out);
                    rest.map(|(_, (other, _))| -other).product::<f64>()
                })
                .sum();
            slope.push(above / below);
            energies.push(*energy);
        }
        let change = exact_dot_f64(&slope, &energies);
        (change > DIFFERENCE).then(|| 1.0 / change)
    }
}
