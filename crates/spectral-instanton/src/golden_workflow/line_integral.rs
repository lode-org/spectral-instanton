//! How far the steepest descent over the energy holds for the paths along straight lines.
//!
//! The thermal rate through one crossing is an integral over the energy,
//! ```text
//! k Z ~ int dE exp(-beta E) N(E),   N(E) = exp(-W(E)) / sqrt(|V_crossing - E|)
//! ```
//! below the crossing, where `W = 2 W_R + 2 sigma W_P` and `beta(E) = -W'(E)`. An instanton
//! rate takes it by steepest descent at the energy with `beta(E) = beta`. Next to a barrier
//! `beta(E)` can be flat or have an extremum. The instanton rate is infinite at the
//! temperature of an extremum, and on its other side the well has no path but still a share of
//! the rate. The integral stays finite and smooth, so the ratio of both tells where steepest
//! descent fails, and by how much. The common factor of the coupling and the slopes cancels.
//!
//! `N(E)` is uniform at the two energies where the exponential form fails:
//!
//! - At the crossing. For a well on its own side of the barrier `exp(-W)` is
//!   `4 pi sqrt(z) Ai^2(z)` with `z = (3 W / 4)^(2/3)`, as for two straight lines, and `z` goes
//!   on in a straight line above the crossing.
//! - At the top of the barrier. A well behind it is reached with the weight
//!   `T / (1 + T)`, where `T` is `exp(-W)` below the crossing and the transmission of the barrier
//!   above it, and the well before it has the rest.
//!
//! Wells without a barrier between them at an energy are one well there and count once.
//!
//! A path less than one quantum above its minimum has the sum over levels in its rate, which the
//! integral does not. Its instanton rate is taken as it is.

use std::f64::consts::PI;

use rgsafemath_core::{exp_certified, ln_certified};

use super::diabatic::log_sum;
use super::line_paths::{CrossingLines, LinePath};
use crate::crossed_lines::ln_airy_square;

/// Range and step of `ln((E - V_min) / (V_crossing - E))` and of `ln((E - V_crossing) / k_B T)`.
const LEVELS: f64 = 26.0;
const STEP: f64 = 0.1;
/// `ln 40`, the largest energy above the crossing over `k_B T`.
const HIGHEST: f64 = 3.7;
/// Where the argument of the Airy function is read for its line above the crossing. The energy
/// is 2 % of the height below it.
const NEAR_CROSSING: f64 = 3.9;
/// Arguments of the Airy function beyond which its mean square and its decay are taken.
const OSCILLATES: f64 = -8.0;
const DECAYS: f64 = 30.0;
/// Change of the level for the derivative of `beta(E)`.
const DIFFERENCE: f64 = 0.02;
const BISECTIONS: usize = 60;
/// `ln` of the largest part over one that is left out.
const NEGLIGIBLE: f64 = 20.0;

/// `ln(4 pi sqrt|z| Ai^2(z) exp(4/3 z^(3/2)))`, without the exponential for a negative `z`.
fn ln_uniform(z: f64) -> f64 {
    if z > DECAYS {
        return 0.0;
    }
    if z < OSCILLATES {
        return rgsafemath_core::ln_certified(2.0_f64);
    }
    let decay = 4.0 / 3.0 * rgsafemath_core::pow_certified(z.max(0.0), 1.5);
    let size = z.abs().max(1e-12);
    ln_certified(4.0 * PI * size.sqrt()) + ln_airy_square(z) + decay
}

fn uniform_argument(decay: f64) -> f64 {
    rgsafemath_core::pow_certified(0.75 * decay.abs(), 2.0 / 3.0).copysign(decay)
}

/// Whether a barrier of the reactant is near enough to the crossing to change its paths.
pub(super) fn beside_barrier<'a>(wells: impl IntoIterator<Item = &'a CrossingLines<'a>>) -> bool {
    wells
        .into_iter()
        .any(|well| well.is_behind_barrier() || well.bend_at_crossing() < 0.0)
}

/// The integral over the energy, divided by its value by steepest descent, for the `counted` wells
/// of one crossing. The other ones only share the energies with them. `None` when the lines have no
/// path at this temperature.
pub(super) fn integral_over_leading(
    wells: &[CrossingLines<'_>],
    counted: &[bool],
    beta: f64,
) -> Option<f64> {
    let order = nearest_first(wells, counted);
    let crossing = Integral::new(wells, &order, beta)?;
    let (mut leading, mut points) = (Vec::new(), Vec::new());
    for place in (0..order.len()).filter(|place| counted[order[*place]]) {
        crossing.below(place, &mut leading, &mut points)?;
        crossing.above(place, &mut points)?;
    }
    if leading.is_empty() {
        return None;
    }
    let largest = points
        .iter()
        .map(|(_, log)| *log)
        .fold(f64::NEG_INFINITY, f64::max);
    let parts: Vec<f64> = (points.into_iter())
        .filter(|(_, log)| *log > largest - NEGLIGIBLE)
        .map(|(energy, log)| log - energy.map_or(0.0, |energy| crossing.ln_shared(energy)))
        .collect();
    let ratio = exp_certified(log_sum(&parts) - log_sum(&leading));
    ratio.is_finite().then_some(ratio)
}

/// `ln` of the integral over the energy for one well, over the classical rate through the crossing.
/// It needs no path at this temperature. `None` where the lines have no path at some energy.
pub(super) fn ln_over_classical(
    wells: &[CrossingLines<'_>],
    well: usize,
    beta: f64,
) -> Option<f64> {
    let order = nearest_first(wells, &vec![true; wells.len()]);
    let place = order.iter().position(|other| *other == well)?;
    let crossing = Integral::new(wells, &order, beta)?;
    // Another well can stand for this one above the crossing, so that `above` does not see this.
    if !wells[well].is_behind_barrier() {
        crossing.slope_near_crossing(&wells[well])?;
    }
    let mut points = Vec::new();
    crossing.below(place, &mut Vec::new(), &mut points)?;
    crossing.above(place, &mut points)?;
    let shared = |(energy, log): (Option<f64>, f64)| {
        log - energy.map_or(0.0, |energy| crossing.ln_shared(energy))
    };
    let parts: Vec<f64> = points.into_iter().map(shared).collect();
    // The classical path passes the crossing twice at every energy above it.
    let log = log_sum(&parts) - ln_certified(2.0 * (PI / beta).sqrt());
    log.is_finite().then_some(log)
}

/// The places of the wells in the order in which one stands for those that are one with it: the
/// `counted` ones first, and then the nearest, as its path has all energies.
fn nearest_first(wells: &[CrossingLines<'_>], counted: &[bool]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..wells.len()).collect();
    order.sort_by(|&a, &b| {
        let [own, other] = [a, b].map(|i| (!counted[i], wells[i].is_behind_barrier()));
        let nearer = wells[a].distance().total_cmp(&wells[b].distance());
        own.cmp(&other).then(nearer)
    });
    order
}

/// [`ln_over_classical`] for the path of these wells whose action at `beta` is closest to `action`,
/// by steepest descent. `None` when the lines have no path at this temperature.
pub(super) fn ln_of_path(wells: &[CrossingLines<'_>], beta: f64, action: f64) -> Option<f64> {
    let order: Vec<usize> = (0..wells.len()).collect();
    let crossing = &Integral::new(wells, &order, beta)?;
    let of = |well| (0..2).flat_map(move |product| crossing.levels(well, product));
    let own = wells
        .iter()
        .flat_map(|well| of(well).map(move |own| (well, own)));
    let own = own.filter_map(|(well, (product, level))| {
        let path = well.path(product, level)?;
        let away = (beta * (path.energy - well.bottom) + path.decay() - action).abs();
        Some((away, crossing.steepest_descent(well, product, level)?))
    });
    let (_, log) = own.min_by(|(a, _), (b, _)| a.total_cmp(b))?;
    Some(log - ln_certified(2.0 * (PI / beta).sqrt()))
}

/// An energy between the wells and `ln` of its part of the integral without the factor
/// `1 / (1 + T)`, or no energy for a path that is taken as it is.
type Point = (Option<f64>, f64);

struct Integral<'a> {
    wells: Vec<&'a CrossingLines<'a>>,
    beta: f64,
    top: f64,
}

impl<'a> Integral<'a> {
    fn new(wells: &'a [CrossingLines<'a>], order: &[usize], beta: f64) -> Option<Self> {
        Some(Self {
            wells: order.iter().map(|place| &wells[*place]).collect(),
            beta,
            top: wells.first()?.top,
        })
    }

    /// Whether a well before this one in the list stands for both at this energy.
    fn is_part_of_another(&self, well: usize, energy: f64) -> bool {
        let mut before = self.wells[..well].iter();
        before.any(|other| self.wells[well].is_one_with(other, energy))
    }

    /// `ln(1 + T)` with the transmission from all wells behind the barrier.
    fn ln_shared(&self, energy: f64) -> f64 {
        let behind = (self.wells.iter().enumerate())
            .filter(|(i, well)| well.is_behind_barrier() && !self.is_part_of_another(*i, energy));
        let transmission: f64 = behind
            .map(|(_, well)| {
                if energy >= self.top {
                    return well.transmission(energy).unwrap_or(0.0);
                }
                let ways = (0..2).filter_map(|product| well.path_of(product, energy));
                ways.filter(LinePath::carries_rate)
                    .map(|path| exp_certified(-path.decay()))
                    .sum()
            })
            .sum();
        rgsafemath_core::ln1p_certified(transmission)
    }

    /// `ln` of the rate of a path by steepest descent.
    fn steepest_descent(
        &self,
        well: &'a CrossingLines<'a>,
        product: usize,
        level: f64,
    ) -> Option<f64> {
        let path = well.path(product, level)?;
        let [low, high] = [-DIFFERENCE, DIFFERENCE].map(|shift| well.path(product, level + shift));
        let (low, high) = (low?, high?);
        let mut above = path.energy - well.bottom;
        let slope = (low.period() - high.period()) / (high.energy - low.energy);
        // `beta` falls as `-ln(E - V_min) / omega` close to the minimum, which gives the energy
        // of a colder path.
        let colder = (self.beta - path.period()).max(0.0) * slope * above;
        let slope = slope * exp_certified(colder);
        above *= exp_certified(-colder);
        let depth = self.top - well.bottom - above;
        let value = 0.5 * ln_certified(2.0 * PI / slope) - 0.5 * ln_certified(depth)
            + self.beta * depth
            - path.decay();
        value.is_finite().then_some(value)
    }

    /// The level between two energies where `beta(E)` falls through `beta`.
    fn level_of_path(
        &self,
        well: &'a CrossingLines<'a>,
        product: usize,
        mut low: f64,
        mut high: f64,
    ) -> Option<f64> {
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (low + high);
            if well.path(product, middle)?.period() >= self.beta {
                low = middle;
            } else {
                high = middle;
            }
        }
        Some(low)
    }

    /// The product and the level of every path at `beta` that carries a rate.
    fn levels(&self, well: &'a CrossingLines<'a>, product: usize) -> Vec<(usize, f64)> {
        let level = |i: usize| -LEVELS + i as f64 * STEP;
        let mut found = Vec::new();
        let mut before = None;
        for i in 0..=(2.0 * LEVELS / STEP) as usize {
            let path = well.path(product, level(i));
            let longer = path.as_ref().map(|path| path.period() >= self.beta);
            let place = match (before, longer) {
                (None, Some(false)) if i == 0 => Some(level(0)),
                (Some(true), Some(false)) => {
                    self.level_of_path(well, product, level(i - 1), level(i))
                }
                _ => None,
            };
            before = longer;
            let carries = path.is_some_and(|path| path.carries_rate());
            found.extend(place.filter(|_| carries).map(|level| (product, level)));
        }
        found
    }

    /// Energies between the minimum of a well and the crossing.
    fn below(&self, place: usize, leading: &mut Vec<f64>, points: &mut Vec<Point>) -> Option<()> {
        let well = self.wells[place];
        let steps = (2.0 * LEVELS / STEP) as usize;
        let level = |i: usize| -LEVELS + i as f64 * STEP;
        for product in 0..2 {
            let paths: Vec<Option<LinePath<'_>>> =
                (0..=steps).map(|i| well.path(product, level(i))).collect();
            let longer = |i: usize| paths[i].as_ref().map(|path| path.period() >= self.beta);
            // The points below this one belong to a cold path.
            let mut first = 0;
            for (i, path) in paths.iter().enumerate() {
                let Some(path) = path.as_ref().filter(|path| path.carries_rate()) else {
                    continue;
                };
                let root = match (i, longer(i)) {
                    (0, Some(false)) => level(0),
                    (1.., Some(false)) if longer(i - 1) == Some(true) => {
                        self.level_of_path(well, product, level(i - 1), level(i))?
                    }
                    _ => continue,
                };
                if self.is_part_of_another(place, path.energy) {
                    continue;
                }
                let own = self.steepest_descent(well, product, root)?;
                leading.push(own);
                if path.energy - well.bottom < well.frequency() {
                    points.push((None, own));
                    first = (i..=steps)
                        .find(|i| longer(*i) != Some(false))
                        .unwrap_or(steps + 1);
                }
            }
            let rest = paths.iter().skip(first).flatten();
            let rest = rest.filter(|path| !self.is_part_of_another(place, path.energy));
            points.extend(rest.filter_map(|path| self.point_below(well, path)));
        }
        Some(())
    }

    /// `ln` of one step of the integral.
    fn point_below(&self, well: &CrossingLines<'_>, path: &LinePath<'_>) -> Option<Point> {
        let decay = path.decay();
        let uniform = if !well.is_behind_barrier() {
            ln_uniform(uniform_argument(decay))
        } else if path.carries_rate() {
            0.0
        } else {
            return None;
        };
        let (above, depth) = (path.energy - well.bottom, self.top - path.energy);
        let step = STEP * above / (self.top - well.bottom);
        let log = ln_certified(step) + 0.5 * ln_certified(depth) + self.beta * depth
            - decay.max(0.0)
            + uniform;
        Some((Some(path.energy), log))
    }

    /// Change of the argument of the Airy function with the energy, where the decay grows below the
    /// crossing.
    fn slope_near_crossing(&self, well: &CrossingLines<'_>) -> Option<f64> {
        // The product falls along the first of its lines.
        let path = well.path(0, NEAR_CROSSING)?;
        let slope = uniform_argument(path.decay()) / (self.top - path.energy);
        (slope > 0.0).then_some(slope)
    }

    /// Energies above the crossing.
    fn above(&self, place: usize, points: &mut Vec<Point>) -> Option<()> {
        let well = self.wells[place];
        let near = (!well.is_behind_barrier()).then(|| self.slope_near_crossing(well));
        let steps = ((LEVELS + HIGHEST) / STEP) as usize;
        for i in 0..=steps {
            let level = -LEVELS + i as f64 * STEP;
            let excess = exp_certified(level) / self.beta;
            let energy = self.top + excess;
            if self.is_part_of_another(place, energy) {
                continue;
            }
            let passed = match near {
                Some(slope) => ln_uniform(-slope? * excess),
                None => ln_certified(2.0 * well.transmission(energy).unwrap_or(1.0)),
            };
            let log = ln_certified(STEP) + 0.5 * ln_certified(excess) - self.beta * excess + passed;
            points.push((Some(energy), log));
        }
        Some(())
    }
}
