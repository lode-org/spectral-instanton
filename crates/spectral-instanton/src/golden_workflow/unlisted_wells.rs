//! Wells of the reactant that a file does not list.
//!
//! The levels of every well belong to the reactant. A well behind the barrier next to a crossing
//! can carry nearly all of the rate, and one that is deeper than the others has nearly all of the
//! population. Without it the rate is off by powers of ten, and nothing in the paths from the
//! listed wells shows that.

use rgsafemath_core::{blue_norm2, exact_dot_f64};

use super::line_check::ROUNDING;
use crate::diabatic_states::{DiabaticStates, Polynomial};
use crate::linalg;
use crate::rearrangements::distance;

/// Distance of two minima that are one, in the units of the coordinates.
pub(super) const SAME_WELL: f64 = 1e-3;
/// Energy above the crossing, in hartree, at which the search on a line ends. A well behind a
/// higher barrier is not in equilibrium with the others.
const HIGHEST_BARRIER: f64 = 0.1;
/// Energy above the lowest known well, in hartree, up to which a well counts that is not below the
/// crossing. At 1000 K a higher one has less than 0.2 % of the population of an equal well.
pub(super) const HIGHEST_WELL: f64 = 0.02;
/// Step of the search over the distance from the well, the smallest one over the distance of the
/// crossing, and the largest distance over that of the crossing. A crossing can be much closer to
/// the well than the next well is, so the distance of the crossing is no measure for the range.
const STEP: f64 = 0.01;
const FARTHEST: f64 = 1e3;
const HALVINGS: usize = 60;
const MOST_STEPS: usize = 200;
/// Longest step on the way down, by the distance from the well to the crossing.
const LONGEST_STEP: f64 = 0.1;
/// Energy by which a step has to go down, in hartree.
const NO_GAIN: f64 = 1e-14;

/// What the lines from the known wells through the crossings have more.
#[derive(Default)]
pub(super) struct Unlisted {
    pub wells: Vec<Vec<f64>>,
    /// Minima without a level below the barrier around them. They have no population of their own,
    /// but one next to a crossing changes the rate through it.
    pub flat: Vec<Vec<f64>>,
}

/// The wells on the straight lines from the known wells through the crossings that are below a
/// crossing or can have a part of the population, each moved to its minimum. In one coordinate
/// these are all wells around the crossings. With more a well away from the lines is not found.
pub(super) fn unlisted_wells(states: &DiabaticStates) -> Unlisted {
    let listed: Vec<Vec<f64>> = std::iter::once(&states.minimum)
        .chain(&states.other_minima)
        .cloned()
        .collect();
    let is_new =
        |known: &[Vec<f64>], x: &[f64]| known.iter().all(|own| distance(own, x) > SAME_WELL);
    let mut known = listed.clone();
    let mut flat: Vec<Vec<f64>> = Vec::new();
    let mut next = 0;
    while next < known.len() {
        let energies = known.iter().map(|x| states.states[0].energy(x));
        let highest = energies.fold(f64::INFINITY, f64::min) + HIGHEST_WELL;
        for crossing in &states.crossings {
            for (minimum, is_flat) in on_the_line(states, &known[next], crossing, highest) {
                let own = if is_flat { &mut flat } else { &mut known };
                if is_new(own, &minimum) {
                    own.push(minimum);
                }
            }
        }
        next += 1;
    }
    flat.retain(|x| is_new(&known, x));
    Unlisted {
        wells: known.split_off(listed.len()),
        flat,
    }
}

fn on_the_line(
    states: &DiabaticStates,
    well: &[f64],
    crossing: &[f64],
    highest: f64,
) -> Vec<(Vec<f64>, bool)> {
    let roots: Vec<f64> = states.masses.iter().map(|mass| mass.sqrt()).collect();
    let ends = crossing.iter().zip(well).zip(&roots);
    let way: Vec<f64> = ends.map(|((x, start), root)| (x - start) * root).collect();
    let length = blue_norm2(&way);
    if !(length > 0.0 && length.is_finite()) {
        return Vec::new();
    }
    let direction: Vec<f64> = (way.iter().zip(&roots))
        .map(|(part, root)| part / length / root)
        .collect();
    let reactant = &states.states[0];
    let along = reactant.on_line(well, &direction, length, ROUNDING);
    let top = reactant.energy(crossing);
    let longest = LONGEST_STEP * distance(well, crossing);
    let counts = |energy: f64, is_flat: bool| energy < top || (!is_flat && energy < highest);
    minima_below(&along, length, top.max(highest))
        .into_iter()
        .filter_map(|(part, is_flat)| {
            let place = well.iter().zip(&direction).map(|(x, e)| x + part * e);
            let minimum = lowest_point(reactant, place.collect(), longest)?;
            counts(reactant.energy(&minimum), is_flat).then_some((minimum, is_flat))
        })
        .collect()
}

/// The minima of a state on the line that are lower than `highest`, without the one at 0, and
/// whether the lowest level of each is above the barrier around it.
pub(super) fn minima_below(reactant: &Polynomial, crossing: f64, highest: f64) -> Vec<(f64, bool)> {
    let top = reactant.energy(&[crossing]);
    let side = |sign: f64| {
        let next = |s: &f64| Some(s + STEP * s.max(crossing));
        std::iter::successors(Some(0.0), next)
            .take_while(|s| *s <= FARTHEST * crossing)
            .map(|s| (sign * s, reactant.energy(&[sign * s])))
            .take_while(|(_, energy)| *energy <= top + HIGHEST_BARRIER)
            .collect::<Vec<_>>()
    };
    let mut points = side(-1.0);
    points.reverse();
    let start = points.len() - 1;
    points.extend(side(1.0).into_iter().skip(1));
    let slope = |x: f64| reactant.along(x)[1];
    let mut minima = Vec::new();
    for i in 1..points.len() {
        let (mut low, mut high) = (points[i - 1].0, points[i].0);
        // The well itself is next to 0.
        if (start..=start + 1).contains(&i) || slope(low) >= 0.0 || slope(high) < 0.0 {
            continue;
        }
        for _ in 0..HALVINGS {
            let middle = 0.5 * (low + high);
            if slope(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        let [bottom, _, curvature] = reactant.along(high);
        if bottom < highest {
            let level = bottom + 0.5 * curvature.max(0.0).sqrt();
            let before = barrier(points[..i].iter().rev(), bottom);
            let barrier = before.min(barrier(points[i..].iter(), bottom));
            minima.push((high, level >= barrier));
        }
    }
    minima
}

/// Highest energy on the way from a minimum to a point below it, or infinity without such a point.
fn barrier<'a>(way: impl Iterator<Item = &'a (f64, f64)>, bottom: f64) -> f64 {
    let mut top = bottom;
    for (_, energy) in way {
        if *energy < bottom {
            return top;
        }
        top = top.max(*energy);
    }
    f64::INFINITY
}

/// The minimum below `x`, by Newton steps that go down along every mode of the Hessian.
fn lowest_point(state: &Polynomial, mut x: Vec<f64>, longest: f64) -> Option<Vec<f64>> {
    let d = x.len();
    for _ in 0..MOST_STEPS {
        let (curvatures, modes) = linalg::eigh(&state.hessian(&x), d).ok()?;
        let gradient = state.gradient(&x);
        let mut step = vec![0.0; d];
        for (k, curvature) in curvatures.iter().enumerate() {
            let mode: Vec<f64> = modes.iter().skip(k).step_by(d).copied().collect();
            let part = -exact_dot_f64(&gradient, &mode) / curvature.abs().max(f64::MIN_POSITIVE);
            for (own, e) in step.iter_mut().zip(&mode) {
                *own += part.clamp(-longest, longest) * e;
            }
        }
        let energy = state.energy(&x);
        let lower = (0..40).find_map(|halvings| {
            let part = 0.5_f64.powi(halvings);
            let to: Vec<f64> = x.iter().zip(&step).map(|(x, s)| x + part * s).collect();
            (state.energy(&to) < energy - NO_GAIN).then_some(to)
        });
        match lower {
            Some(lower) => x = lower,
            None if curvatures.iter().all(|curvature| *curvature > 0.0) => {
                // The last step is below the rounding error of the energy.
                return Some(x.iter().zip(&step).map(|(x, s)| x + s).collect());
            }
            None => return None,
        }
    }
    None
}
