//! Rate of a cold reactant from its vibrational levels.
//!
//! A path with little energy above the wells stands for one or two levels of the reactant, and
//! an integral over its energy does not give their sum. Every level `n` of the diabatic reactant
//! decays into the product with a width, and
//! ```text
//! k Z_R = sum_n Gamma_n G_n exp(-beta E'_n) / hbar,
//! Gamma_n = 2 pi Delta^2 |<n | chi(E_n)>|^2.
//! ```
//! `Gamma_n` is the golden rule with the product wave `chi` at the energy `E_n` of the level,
//! so at weak coupling the rate is exact. Two things change with the coupling:
//!
//! - The energy is `E'_n = E_n + Delta^2 Re <n| 1 / (E'_n - H_1) |n>`, with the Hamiltonian `H_1`
//!   of an open product.
//! - `G_n` is the growth of the width. It has two parts. The level comes to the crossing once in
//!   each period, and the period changes with the distance of the levels, by `dE'_n / dE_n`. The
//!   other part is that of the decay in one period, see [`super::growth::level_growth`]. Far below
//!   the barrier it is `B(d') exp(-W(E'_n) / hbar) / (2 pi d exp(-W_0(E_n) / hbar))` with the
//!   action `W` of the closed orbit on the lower adiabatic surface and `W_0` of that on the
//!   diabatic states.
//!
//! Nothing here is fitted.
//!
//! The product is open: its potential is constant beyond the minimum of the lower adiabatic
//! surface. When the product well is the higher one, its levels react instead. By detailed balance
//! both directions have the same `k Z_R`.
//!
//! A reactant that is open too has the levels of a wide box, and those that the coupling pulls
//! below its edge. Both states are then [`lowered`] in their wells, which takes the place of the
//! change to `E'_n`, and `W_0` belongs to the lowered states.

use std::iter;

use super::growth::{
    graded, half_gaps, level_growth, lowered, path_rate, Barrier, PathRate, CLOSE_ENERGY_RATIO,
};
use super::model::{GeneralizedNaModel, Reduced};
use super::{GeneralizedLobattoOptions, GeneralizedNaRate, GeneralizedNaRefusal, LEAST_ENERGY_RATIO};

/// Distances between the points of the meshes in units of `sqrt(hbar / (m omega))`. The error of
/// the finite differences is of second order, and two meshes give its limit.
const STEPS: [f64; 2] = [0.024, 0.012];

/// Largest step times the wave number of the product.
const LARGEST_PHASE: f64 = 0.15;

/// The levels end this far above the crossing, in units of `1 / beta` and of a quantum.
const TAIL: [f64; 2] = [14.0, 2.0];

/// Exponent of a wave function below which it has died out.
const DIED_OUT: f64 = 20.0;

/// Width of the box for an open reactant, and farthest end of a potential that falls for ever.
const BOX: f64 = 60.0;
const FARTHEST_END: f64 = 40.0;

/// Change of the product potential over one unit of length, in quanta, that does not matter.
const FLAT: f64 = 3e-5;

/// The potentials are cut at this many quanta above the highest level.
const CUT: f64 = 40.0;

const MOST_LEVELS: usize = 400;

/// Parts of the error for [`LevelSum::uncertain`], up to a largest one, and for the logarithm of
/// the growth, and the error of the energies and widths.
const UNCERTAIN_ERROR: f64 = 0.5;
const LARGEST_UNCERTAIN_ERROR: f64 = 0.125;
const GROWTH_ERROR: f64 = 0.04;
const LEAST_ERROR: f64 = 0.01;

/// Part of the error for the depth of the lowered well over `1 / beta`, times a quantum over the
/// gap to the other state. The rate was up to 0.8 times the exact one in the cold by about this.
const LOWERING_ERROR: f64 = 0.65;

/// Part of the reaction over the top of the lower surface or close below it from which the levels
/// replace a growth, and between which both are computed.
const LOW_BARRIER: f64 = 0.2;
const CLOSE_LOW_BARRIER: [f64; 2] = [0.1, 0.3];

/// Limits of the change of the distance between two levels by the coupling. The second order means
/// nothing beyond them.
const SPACING: [f64; 2] = [0.5, 2.0];

/// Iterations for the energy of a level in the open product.
const SHIFTS: usize = 12;

/// The sum over the levels.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelSum {
    /// `ln` of the rate in reduced units.
    pub(super) ln_rate: f64,
    /// The rate over that with the widths and energies of second order in the coupling.
    pub(super) growth: f64,
    /// Part of the levels above the barrier, plus `exp(-W)` of every other one with its share. A
    /// level counts less where its hop is close to the golden rule, which needs no barrier.
    pub(super) uncertain: f64,
    /// Number of levels with an equal share that the sum stands for.
    pub(super) number: f64,
    /// Relative error by the lowered wells of an open reactant.
    pub(super) lowering_error: f64,
    /// Relative change of the rate from the last mesh to the limit.
    pub(super) mesh_error: f64,
}

/// The record of a reaction without a rate from a path.
fn without_path(system: &Reduced) -> GeneralizedNaRate {
    GeneralizedNaRate {
        rate_zr: f64::NAN,
        growth: None,
        growth_error: None,
        other_change: None,
        other_way: None,
        levels: None,
        path_refusal: None,
        correction: None,
        correction_left: None,
        c0_total: f64::NAN,
        x_alpha_star: f64::NAN,
        crossing: system.centre(),
        rate_nn: f64::NAN,
        rate_ne_en: f64::NAN,
        rate_ee: f64::NAN,
        frac_nn: f64::NAN,
        frac_ne_en: f64::NAN,
        frac_ee: f64::NAN,
        neglected_fraction: f64::NAN,
        unknown_fraction: f64::NAN,
        action_margin: f64::NAN,
        expansion_change: None,
        energy_ratio: None,
        product_energy_ratio: None,
        next_order: None,
        residual: f64::NAN,
        paths: Vec::new(),
        refused: Vec::new(),
        elems_per_panel: 0,
        mesh_error: None,
        position_error: None,
        surface_change: None,
        time_error: 0.0,
        theory_error: 0.0,
        return_excess: None,
        pot_evals: 0,
        hess_evals: 0,
        quad_nodes_per_instanton: 0,
    }
}

/// `None` without a well for the reactant, without a barrier on the lower surface and with more
/// than [`MOST_LEVELS`] levels.
pub(super) fn level_sum(system: &Reduced, rule: &[(f64, f64)]) -> Option<LevelSum> {
    let barriers = [true, false].map(|weak| Barrier::new(*system, weak, rule));
    let [Some(weak), Some(strong)] = barriers else {
        return None;
    };
    let range = Range::new(system, &strong)?;
    let weak = if range.open {
        weak.with_lowered_wells()
    } else {
        weak
    };
    let [coarse, fine] = STEPS.map(|step| range.sum(system, [&weak, &strong], step));
    let (coarse, fine) = (coarse?, fine?);
    let change = (fine.ln_rate - coarse.ln_rate) / 3.0;
    Some(LevelSum {
        ln_rate: fine.ln_rate + change,
        mesh_error: change.abs(),
        ..fine
    })
}

/// Reactant and product potential of the direction in which the reaction runs downhill, as
/// functions of the distance from the crossing towards the product.
struct Range<'a> {
    system: &'a Reduced<'a>,
    /// -1 when the product reacts.
    side: f64,
    /// Energy of a quantum of the well.
    quantum: f64,
    /// Energy of the highest level.
    highest: f64,
    /// First and last place of the mesh, and the one beyond which the product is constant.
    wall: f64,
    last: f64,
    end: f64,
    /// Whether the wall stands in a potential that has no end.
    open: bool,
    /// Of the reactant and of the product of this direction.
    half_gaps: [f64; 2],
    fastest: f64,
}

/// One level of the reactant.
struct Level {
    energy: f64,
    wave: Vec<f64>,
}

struct Mesh {
    step: f64,
    reactant: Vec<f64>,
    product: Vec<f64>,
}

impl<'a> Range<'a> {
    fn new(system: &'a Reduced<'a>, barrier: &Barrier) -> Option<Self> {
        let [left, right] = system.wells;
        let value = |state: usize, x: f64| system.states(x)[state][0];
        let crossing = value(0, 0.0);
        let [_, slope, stiffness] = system.states(right)[1];
        let closed = value(1, right + (right - left)) > crossing;
        let well = stiffness > 0.0 && slope.abs() < 1e-6 * stiffness * system.span();
        let uphill = well && closed && value(1, right) > value(0, left);
        let mut half_gaps = half_gaps(system);
        let (side, place, quantum) = if uphill {
            half_gaps.reverse();
            (-1.0, -right, stiffness.sqrt())
        } else {
            let well = system.reactant_well()?;
            (1.0, left, well.frequency)
        };
        let length = quantum.sqrt().recip();
        let mut out = Self {
            system,
            side,
            quantum,
            highest: crossing + TAIL[0] + TAIL[1] * quantum,
            wall: place,
            last: 0.0,
            end: f64::INFINITY,
            open: false,
            half_gaps,
            fastest: 0.0,
        };
        let step = 0.05 * length;
        let decay = |x: f64| step * (2.0 * (out.potentials(x)[0] - out.highest).max(0.0)).sqrt();
        let died_out = |from: f64, step: f64, most: f64| {
            let steps = (most * length / step.abs()) as usize;
            let mut exponent = 0.0;
            (1..=steps).map(|i| from + i as f64 * step).find(|&x| {
                exponent += decay(x);
                exponent > DIED_OUT
            })
        };
        let wall = died_out(place, -step, BOX);
        let last = died_out(0.0, step, FARTHEST_END).unwrap_or(FARTHEST_END * length);
        let end = barrier.minimum(side).map(|x| side * x);
        let flat = |x: &f64| {
            let change = out.potentials(*x)[1] - out.potentials(x + length)[1];
            change.abs() < FLAT * quantum
        };
        let flat_from = end.unwrap_or_else(|| {
            let mut places = (1..(FARTHEST_END / 0.5) as usize).map(|i| 0.5 * i as f64 * length);
            places.find(flat).unwrap_or(FARTHEST_END * length)
        });
        out.open = wall.is_none();
        out.wall = wall.unwrap_or(place - BOX * length);
        out.last = last.max(flat_from + 2.0 * step);
        out.end = end.unwrap_or(f64::INFINITY);
        let lowest = out.potentials(out.end.min(out.last))[1];
        out.fastest = (2.0 * (crossing - lowest).max(0.0)).sqrt();
        Some(out)
    }

    fn potentials(&self, x: f64) -> [f64; 2] {
        let [a, b] = self.system.states(self.side * x);
        let [own, other] = if self.side > 0.0 { [a, b] } else { [b, a] };
        if self.open {
            let coupling = self.system.coupling;
            return [
                lowered(own, other, self.half_gaps[0], coupling)[0],
                lowered(other, own, self.half_gaps[1], coupling)[0],
            ];
        }
        [own[0], other[0]]
    }

    fn mesh(&self, step: f64) -> Mesh {
        let step = (step / self.quantum.sqrt()).min(step / STEPS[0] * LARGEST_PHASE / self.fastest);
        let points = ((self.last - self.wall) / step).round();
        let step = (self.last - self.wall) / points;
        let cut = self.highest + CUT * self.quantum;
        let place = |i: usize| self.wall + i as f64 * step;
        let on_mesh = |value: &dyn Fn(f64) -> f64| {
            (1..=points as usize)
                .map(|i| value(place(i)).min(cut))
                .collect()
        };
        Mesh {
            step,
            reactant: on_mesh(&|x| self.potentials(x)[0]),
            product: on_mesh(&|x| self.potentials(x.min(self.end))[1]),
        }
    }

    /// Relative error of the rate by the energies of the levels in lowered wells.
    fn lowering_error(&self) -> f64 {
        if !self.open {
            return 0.0;
        }
        let half_gap = self.half_gaps[0];
        let depth = half_gap.hypot(self.system.coupling) - half_gap;
        LOWERING_ERROR * depth * self.quantum / (2.0 * half_gap)
    }

    fn sum(&self, system: &Reduced, barriers: [&Barrier; 2], step: f64) -> Option<LevelSum> {
        let mesh = self.mesh(step);
        let levels = mesh.levels(self.highest)?;
        let [_, strong] = barriers;
        let square = system.coupling * system.coupling;
        // Of the energies, so that no exponential leaves the range of `f64`.
        let zero = levels.first()?.energy;
        let mut sums = [0.0; 3];
        let mut golden = 0.0;
        // The lowered wells have the shifts already.
        let shifts: Vec<f64> = levels
            .iter()
            .map(|level| {
                if self.open {
                    0.0
                } else {
                    mesh.shift(level, square)
                }
            })
            .collect();
        // The bottom of the well stands for the quantum number -1/2.
        let [bottom, below] = barriers.map(|barrier| barrier.lowest(-self.side));
        let own = levels.iter().map(|level| level.energy).zip(shifts);
        let points: Vec<_> = iter::once((bottom, below - bottom)).chain(own).collect();
        for (n, level) in levels.iter().enumerate() {
            let width = square * mesh.width(level);
            let energy = level.energy + points[n + 1].1;
            let spacing = if self.open {
                1.0
            } else {
                1.0 + slope(&points[n..points.len().min(n + 3)])
            };
            let growth = spacing.clamp(SPACING[0], SPACING[1])
                * level_growth(barriers, level.energy, energy, self.open)?;
            let over = if energy < strong.height {
                (-strong.action(energy)).exp()
            } else {
                1.0
            };
            let uncertain = over * strong.strength(energy);
            let part = width * growth * (zero - energy).exp();
            golden += width * (zero - level.energy).exp();
            let values = [1.0, uncertain, part];
            for (sum, value) in sums.iter_mut().zip(values) {
                *sum += part * value;
            }
        }
        let [rate, uncertain, squares] = sums;
        (rate > 0.0 && rate.is_finite()).then(|| LevelSum {
            ln_rate: rate.ln() - zero,
            growth: rate / golden,
            uncertain: uncertain / rate,
            number: rate * rate / squares,
            lowering_error: self.lowering_error(),
            mesh_error: 0.0,
        })
    }
}

/// Rate of a two-state model for any diabatic coupling `delta`.
///
/// There are three ways to it, see [`GeneralizedNaRate::way`]:
///
/// - The golden rule of the solver times its growth with the coupling, a ratio of two rates of
///   one orbit each. It holds while the reaction over the top of the lower adiabatic surface is at
///   most a fifth of the rate, and without the levels up to [`LARGEST_UNCERTAIN_GROWTH`].
/// - The rate of a dividing surface, [`super::lobatto_generalized_na_rate`], where this does not
///   hold.
/// - The sum over the decays of the levels of the reactant, where the path of the first two has an
///   energy of less than [`LEAST_ENERGY_RATIO`] above both the reactant and the product. An
///   integral over its energy is 0.6 to 1.4 times this sum there. It also replaces a growth over a
///   low barrier at any energy, and stands in for paths without a rate where its own estimated
///   error is below 1.
///
/// Close to the limits between them two ways are computed, and their difference is
/// [`GeneralizedNaRate::other_change`]. A given position of the dividing surface always has the
/// rate of this surface.
///
/// # Errors
///
/// As for [`super::lobatto_generalized_na_rate`], when no other way holds either.
pub fn any_coupling_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    let PathRate {
        rate: found,
        uncertain,
    } = path_rate(model, beta, delta, opts);
    let clear = |energy: f64| energy >= CLOSE_ENERGY_RATIO[1] && uncertain <= CLOSE_LOW_BARRIER[0];
    let holds = match &found {
        Ok(rate) => rate.path_energy().is_none_or(clear),
        Err(refusal) => matches!(refusal, GeneralizedNaRefusal::Invalid(_)),
    };
    if holds || !opts.xa_grid.is_empty() {
        return found;
    }
    let system = Reduced::new(model, beta, delta)?;
    let Some(sum) = level_sum(&system, &graded()?) else {
        return found;
    };
    match found {
        Ok(mut path) => {
            let Some(mut levels) = sum.rate(&system, Some(&path)) else {
                return Ok(path);
            };
            let energy = path.path_energy().unwrap_or(0.0);
            if energy >= LEAST_ENERGY_RATIO && uncertain <= LOW_BARRIER {
                path.compare(&levels);
                return Ok(path);
            }
            if energy >= CLOSE_ENERGY_RATIO[0] && uncertain <= CLOSE_LOW_BARRIER[1] {
                levels.compare(&path);
            }
            Ok(levels)
        }
        Err(refusal) => {
            let holds = sum.error() < 1.0;
            let Some(mut rate) = holds.then(|| sum.rate(&system, None)).flatten() else {
                return Err(refusal);
            };
            rate.path_refusal = Some(Box::new(refusal));
            Ok(rate)
        }
    }
}

impl LevelSum {
    /// Estimated relative error without that of the mesh.
    fn error(&self) -> f64 {
        (UNCERTAIN_ERROR * self.uncertain).min(LARGEST_UNCERTAIN_ERROR)
            + GROWTH_ERROR * self.growth.ln().abs()
            + self.lowering_error
            + LEAST_ERROR
    }

    /// The sum as a rate, with what is known of the `path` that it replaces.
    fn rate(
        &self,
        system: &Reduced,
        path: Option<&GeneralizedNaRate>,
    ) -> Option<GeneralizedNaRate> {
        let rate_zr = (self.ln_rate - system.time.ln()).exp();
        if !rate_zr.is_normal() {
            return None;
        }
        let mut out = path.cloned().unwrap_or_else(|| without_path(system));
        let ratio = rate_zr / out.rate_zr;
        for part in [&mut out.rate_nn, &mut out.rate_ne_en, &mut out.rate_ee] {
            *part *= ratio;
        }
        let error = self.error();
        Some(GeneralizedNaRate {
            rate_zr,
            growth: Some(self.growth),
            growth_error: Some(error),
            levels: Some(self.number),
            theory_error: error,
            time_error: 0.0,
            mesh_error: Some(self.mesh_error),
            // These are errors of the path.
            other_change: None,
            other_way: None,
            correction: None,
            correction_left: None,
            position_error: None,
            surface_change: None,
            expansion_change: None,
            next_order: None,
            return_excess: None,
            ..out
        })
    }
}

/// Derivative at the second one of two or three points by the parabola through them.
fn slope(points: &[(f64, f64)]) -> f64 {
    let part = |i: usize| {
        let (from, to) = (points[i], points[i + 1]);
        (to.0 - from.0, (to.1 - from.1) / (to.0 - from.0))
    };
    let (before, first) = part(0);
    if points.len() < 3 {
        return first;
    }
    let (after, second) = part(1);
    (first * after + second * before) / (before + after)
}

/// `H` in units of `1 / (2 step^2)` has -1 beside its diagonal, with this on it.
fn diagonal(potential: f64, energy: f64, step: f64) -> f64 {
    2.0 + 2.0 * step * step * (potential - energy)
}

/// Pivot that is no zero.
fn pivot(value: f64) -> f64 {
    if value.abs() < 1e-150 {
        1e-150
    } else {
        value
    }
}

impl Mesh {
    /// Number of levels below an energy: the negative pivots of the elimination.
    fn count(&self, energy: f64) -> usize {
        let mut last = f64::INFINITY;
        let negative = self.reactant.iter().filter(|&&potential| {
            last = pivot(diagonal(potential, energy, self.step) - 1.0 / last);
            last < 0.0
        });
        negative.count()
    }

    fn levels(&self, highest: f64) -> Option<Vec<Level>> {
        let count = self.count(highest);
        if count == 0 || count > MOST_LEVELS {
            return None;
        }
        let lowest = self.reactant.iter().copied().fold(f64::INFINITY, f64::min);
        let mut from = lowest;
        let level = |n: usize| {
            let (mut low, mut high) = (from, highest);
            loop {
                let middle = 0.5 * (low + high);
                if middle <= low || middle >= high || high - low < 1e-13 * (high - lowest) {
                    break;
                }
                if self.count(middle) > n {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            from = low;
            Level {
                energy: high,
                wave: self.wave(high),
            }
        };
        Some((0..count).map(level).collect())
    }

    /// Normalized wave function of a level, from both ends to the place where the two
    /// eliminations fit best.
    fn wave(&self, energy: f64) -> Vec<f64> {
        let points = self.reactant.len();
        let diagonals: Vec<f64> = self
            .reactant
            .iter()
            .map(|&potential| diagonal(potential, energy, self.step))
            .collect();
        let eliminate = |last: &mut f64, value: f64| {
            *last = pivot(value - 1.0 / *last);
            Some(*last)
        };
        let up: Vec<f64> = diagonals
            .iter()
            .copied()
            .scan(f64::INFINITY, eliminate)
            .collect();
        let mut down: Vec<f64> = diagonals
            .iter()
            .rev()
            .copied()
            .scan(f64::INFINITY, eliminate)
            .collect();
        down.reverse();
        let rest = |i: &usize| (up[*i] + down[*i] - diagonals[*i]).abs();
        let place = (0..points)
            .min_by(|a, b| rest(a).total_cmp(&rest(b)))
            .unwrap_or(0);
        let mut wave = vec![0.0; points];
        wave[place] = 1.0;
        for i in (0..place).rev() {
            wave[i] = wave[i + 1] / up[i];
        }
        for i in place + 1..points {
            wave[i] = wave[i - 1] / down[i];
        }
        let square: f64 = wave.iter().map(|a| a * a).sum();
        let factor = (square * self.step).sqrt().recip();
        wave.iter_mut().for_each(|a| *a *= factor);
        wave
    }

    /// Width of a level by the golden rule over the square of the coupling.
    fn width(&self, level: &Level) -> f64 {
        let (points, step) = (self.product.len(), self.step);
        let end = self.product[points - 1];
        let turn = 0.5 * diagonal(end, level.energy, step);
        if turn >= 1.0 {
            return 0.0;
        }
        // Outward from the wall. The wave grows below the product potential, and the overlap
        // is scaled with it.
        let (mut before, mut wave, mut overlap) = (0.0, 1.0, 0.0);
        for (i, (&potential, own)) in self.product.iter().zip(&level.wave).enumerate() {
            overlap += own * wave;
            if i + 1 == points {
                break;
            }
            let next = diagonal(potential, level.energy, step) * wave - before;
            (before, wave) = (wave, next);
            if wave.abs() > 1e150 {
                for value in [&mut before, &mut wave, &mut overlap] {
                    *value *= 1e-150;
                }
            }
        }
        let sine = (1.0 - turn * turn).sqrt();
        let amplitude =
            (before * before + wave * wave - 2.0 * before * wave * turn) / (sine * sine);
        4.0 * (overlap * step).powi(2) * step / (sine * amplitude)
    }

    /// Change of the energy of a level by the coupling to the open product.
    fn shift(&self, level: &Level, square: f64) -> f64 {
        let mut shift = 0.0;
        for _ in 0..SHIFTS {
            let next = -square * self.resolvent(level, level.energy + shift);
            let done = (next - shift).abs() < 1e-9;
            shift = next;
            if done {
                break;
            }
        }
        shift
    }

    /// Real part of `<n| 1 / (H_1 - E) |n>` with outgoing waves behind the end.
    fn resolvent(&self, level: &Level, energy: f64) -> f64 {
        let (points, step) = (self.product.len(), self.step);
        let (mut last, mut carried, mut sum) = (f64::INFINITY, 0.0, 0.0);
        for (i, (&potential, own)) in self.product.iter().zip(&level.wave).enumerate() {
            let value = diagonal(potential, energy, step);
            let side = own + carried / last;
            let real = value - 1.0 / last;
            if i + 1 < points {
                last = pivot(real);
                carried = side;
                sum += side * side / last;
                continue;
            }
            // The next point is the last one times a phase, or times a factor below 1.
            let turn = 0.5 * value;
            let [re, im] = if turn < 1.0 {
                [real - turn, -(1.0 - turn * turn).sqrt()]
            } else {
                [real - turn + (turn * turn - 1.0).sqrt(), 0.0]
            };
            sum += side * side * re / (re * re + im * im);
        }
        2.0 * step.powi(3) * sum
    }
}

#[cfg(test)]
mod tests {
    use super::super::growth::graded;
    use super::*;
    use crate::nonadiabatic_generalized::{BiasedDoubleHarmonic, PI};

    const WALL: f64 = -8.0;
    const FLOOR: f64 = -0.3;

    /// A harmonic level above a constant product potential with a hard wall.
    fn harmonic_above_free_waves() -> Mesh {
        let points = 1600;
        let step = -2.0 * WALL / f64::from(points);
        let place = |i: i32| WALL + f64::from(i) * step;
        Mesh {
            step,
            reactant: (1..=points).map(|i| 0.5 * place(i).powi(2)).collect(),
            product: vec![FLOOR; points as usize],
        }
    }

    /// The same width from the overlap of a Gaussian and a sine.
    fn width_of_the_gaussian(wave_number: f64) -> f64 {
        let sine = (wave_number * WALL).sin();
        8.0 * PI.sqrt() / wave_number * (sine * (-0.5 * wave_number * wave_number).exp()).powi(2)
    }

    #[test]
    fn a_harmonic_level_has_its_width_in_free_waves() {
        let mesh = harmonic_above_free_waves();
        let levels = mesh.levels(3.0).unwrap();
        assert_eq!(levels.len(), 3);
        for (n, level) in levels.iter().enumerate() {
            assert!(
                (level.energy - 0.5 - n as f64).abs() < 2e-4,
                "{}",
                level.energy
            );
        }
        let expected = width_of_the_gaussian((2.0 * (0.5 - FLOOR)).sqrt());
        let found = mesh.width(&levels[0]);
        assert!((found / expected - 1.0).abs() < 1e-3, "{found} {expected}");
    }

    /// The resolvent is the integral over the widths, with a principal value above the floor.
    #[test]
    fn the_shift_of_a_level_belongs_to_its_widths() {
        let mesh = harmonic_above_free_waves();
        let level = &mesh.levels(1.0).unwrap()[0];
        for (energy, pole) in [(-0.7, 0.0), (0.72, 1.2), (-0.3 + 0.5 * 0.7 * 0.7, 0.7)] {
            let pole: f64 = pole;
            let energy = if pole > 0.0 {
                FLOOR + 0.5 * pole * pole
            } else {
                energy
            };
            // The points lie symmetrically about the pole.
            let step = if pole > 0.0 { pole / 400.0 } else { 0.003 };
            let sum: f64 = (0..(8.0 / step) as usize)
                .map(|i| (i as f64 + 0.5) * step)
                .map(|k| k * width_of_the_gaussian(k) / (FLOOR + 0.5 * k * k - energy))
                .sum();
            let expected = sum * step / (2.0 * PI);
            let found = mesh.resolvent(level, energy);
            assert!(
                (found - expected).abs() < 2e-3,
                "{energy}: {found} {expected}"
            );
        }
    }

    #[test]
    fn the_slope_of_a_parabola_is_exact() {
        let points = [-0.4, 0.3, 1.7].map(|x: f64| (x, 2.0 - x + 3.0 * x * x));
        assert!((slope(&points) - 0.8).abs() < 1e-13);
        assert!((slope(&[(1.0, 2.0), (3.0, 1.0)]) + 0.5).abs() < 1e-15);
    }

    fn biased(bias: f64) -> BiasedDoubleHarmonic {
        BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 3.0,
            bias,
        }
    }

    fn sum(bias: f64, beta: f64, coupling: f64) -> LevelSum {
        let model = biased(bias);
        let system = Reduced::new(&model, beta, coupling).unwrap();
        level_sum(&system, &graded().unwrap()).unwrap()
    }

    /// The product reacts when its well is the higher one, with the same rate times the partition
    /// function.
    #[test]
    fn both_directions_have_one_rate() {
        let (beta, bias) = (10.0, 0.3);
        let [down, up] = [bias, -bias].map(|bias| sum(bias, beta, 0.1).ln_rate);
        let shift = (down - up).abs();
        assert!((shift - beta * bias).abs() < 1e-9, "{down} {up}");
    }

    #[test]
    fn a_cold_reactant_has_one_level_and_a_warm_one_has_more() {
        let [cold, warm] = [20.0, 3.0].map(|beta| sum(0.3, beta, 0.1));
        assert!(cold.number < 1.05 && warm.number > 1.5, "{cold:?} {warm:?}");
        assert!(cold.uncertain < warm.uncertain, "{cold:?} {warm:?}");
        assert!(cold.mesh_error < 1e-3 && warm.mesh_error < 1e-3);
    }

    /// `x0`, `bias`, `beta`, the coupling and the exact rate from the widths of the levels in both
    /// coupled states, by separate code. The lowest level lies at the crossing.
    const AT_THE_CROSSING: [[f64; 5]; 4] = [
        [2.201685, 5.202708, 13.000536, 0.459969, 1.96996e-04],
        [2.041153, 4.120383, 14.653900, 0.384624, 5.80926e-05],
        [2.235293, 5.312089, 4.503154, 0.343225, 4.10174e-03],
        [1.708178, 3.072543, 2.913709, 0.330602, 1.80159e-02],
    ];

    #[test]
    fn a_level_at_the_crossing_has_its_exact_width() {
        for [x0, bias, beta, coupling, exact] in AT_THE_CROSSING {
            let model = BiasedDoubleHarmonic { x0, ..biased(bias) };
            let system = Reduced::new(&model, beta, coupling).unwrap();
            let sum = level_sum(&system, &graded().unwrap()).unwrap();
            let ratio = sum.ln_rate.exp() / system.time / exact;
            assert!((ratio - 1.0).abs() < 0.05, "{x0} {bias}: {ratio}");
            assert!((ratio - 1.0).abs() < sum.error(), "{x0} {bias}: {ratio}");
        }
    }

    #[test]
    fn the_growth_of_the_levels_starts_at_one() {
        let growths = [1e-4, 0.03, 0.1, 0.3].map(|coupling| sum(0.3, 10.0, coupling).growth);
        assert!((growths[0] - 1.0).abs() < 1e-4, "{growths:?}");
        assert!(
            growths.windows(2).all(|pair| pair[0] < pair[1]),
            "{growths:?}"
        );
    }
}
