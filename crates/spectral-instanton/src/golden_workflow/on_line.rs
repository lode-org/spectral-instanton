//! Structures of a linear molecule that a file or an optimization has a little off their line.
//!
//! The bends of a linear molecule are pairs, and a rate needs both bends of a pair along the
//! whole path. Off the line one of them would be a turn, which knows the curvature of one place
//! only. So such a structure goes onto its line before anything else is calculated.
//!
//! Off the line the two bends have different curvatures when the energy has a fourth order,
//! `k - t = 8 a r^2`. The noise of a Hessian makes them different too, and next to the line even a
//! small difference would be a very large `a`. The Hessian does not tell the two apart. Energies
//! along the bend do.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, ln_certified};
use serde::Serialize;

use super::molecule::State;
use super::near_line::log_change_by_fourth_order;
use crate::error::SiError;
use crate::line::MolecularLine;

/// Largest change of `ln k` by a fourth order of the bend that is only a part of the error.
const SMALL: f64 = 0.1;
/// `r^2` of the energies along the bend, by its mean in the lowest level.
const ALONG: [f64; 3] = [1.0, 2.0, 4.0];

/// The two bends of a linear molecule off its line, in mass-weighted atomic units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pair {
    pub curvatures: [f64; 2],
    /// The `a` of `a r^4` that would make them different.
    pub fourth_order: f64,
}

#[derive(Clone, Copy, Debug)]
enum FourthOrder {
    /// The difference of the two curvatures would be this one.
    IfNotNoise(f64),
    /// From energies along the bend.
    Known(f64),
}

/// A structure that is on its line now.
#[derive(Clone, Copy, Debug)]
pub(super) struct Moved {
    /// Largest distance of an atom from the line before, in bohr.
    distance: f64,
    /// Change of the energy, in hartree.
    pub energy: f64,
    /// The curvatures of the pair of bends before, in mass-weighted atomic units. On the line
    /// they are one.
    pair: [f64; 2],
    fourth_order: FourthOrder,
}

/// What a row says about it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct MovedOntoLine {
    /// Largest distance of an atom from the line in the file or after the optimization.
    pub distance_bohr: f64,
    /// Its part of the error of the logarithm of the rate.
    pub ln_error: f64,
    /// Change of the logarithm of the rate by the fourth order of the bend. With engines it comes
    /// from energies along the bend. With files it is the one that the difference of the two
    /// curvatures would have if it were not noise.
    pub ln_fourth_order: f64,
}

/// The structures of a rate that were moved onto their line, and null for the others.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct OntoLine {
    pub reactant: Option<MovedOntoLine>,
    pub crossing: Option<MovedOntoLine>,
}

impl OntoLine {
    /// `None` when no structure was moved.
    pub(super) fn at(moved: &[Option<Moved>; 2], beta: f64) -> Option<Self> {
        let [reactant, crossing] = moved.map(|moved| {
            moved.map(|moved| MovedOntoLine {
                distance_bohr: moved.distance,
                ln_error: moved.log_error(beta),
                ln_fourth_order: moved.log_fourth_order(beta),
            })
        });
        (reactant.is_some() || crossing.is_some()).then_some(Self { reactant, crossing })
    }
}

impl Moved {
    /// Puts the atoms at `x` onto their line and the states there to second order. `weights` are
    /// the shares of the states in the energy of the structure. The gap between the states stays.
    /// `energy` has the surfaces of engines, with the same shares.
    pub fn onto_line(
        x: &mut [f64],
        states: &mut [State],
        weights: &[f64],
        masses: &[f64],
        pair: Pair,
        energy: Option<&mut dyn FnMut(&[f64]) -> Result<f64, SiError>>,
    ) -> Result<Self, SiError> {
        let line = MolecularLine::through(x)?;
        let before = x.to_vec();
        line.collect(x);
        let step: Vec<f64> = x.iter().zip(&before).map(|(new, old)| new - old).collect();
        let n = x.len();
        let mut changes = Vec::with_capacity(states.len());
        for state in &mut *states {
            let force: Vec<f64> = (state.hessian.chunks_exact(n))
                .map(|row| exact_dot_f64(row, &step))
                .collect();
            changes
                .push(exact_dot_f64(&state.gradient, &step) + 0.5 * exact_dot_f64(&force, &step));
            let gradient: Vec<f64> = (state.gradient.iter().zip(&force))
                .map(|(gradient, change)| gradient + change)
                .collect();
            let across = line.across(&gradient);
            state.gradient = gradient.iter().zip(across).map(|(g, a)| g - a).collect();
            line.average_about(&mut state.hessian);
        }
        let change = exact_dot_f64(weights, &changes);
        for state in &mut *states {
            state.energy += change;
        }
        let fourth_order = match energy {
            Some(energy) => {
                let bend = Bend::new(&line, x, &step, masses);
                let hessians = states.iter().map(|state| &state.hessian[..]);
                let curvature = bend.curvature(weights, hessians);
                let quantum = pair.curvatures[0].sqrt();
                FourthOrder::Known(bend.fourth_order(curvature, quantum, energy)?)
            }
            None => FourthOrder::IfNotNoise(pair.fourth_order),
        };
        Ok(Self {
            distance: line.off_axis,
            energy: change,
            pair: pair.curvatures,
            fourth_order,
        })
    }

    /// Error of the logarithm of the rate. It is zero on the line.
    pub fn log_error(&self, beta: f64) -> f64 {
        let bend = self.log_fourth_order(beta);
        let known = matches!(self.fourth_order, FourthOrder::Known(_)) || bend <= SMALL;
        let bend = if known { bend } else { 0.0 };
        beta * self.energy.abs() + log_change_of_pair(self.pair, beta) + bend
    }

    /// Change of the logarithm of the rate by the fourth order of the bend.
    fn log_fourth_order(&self, beta: f64) -> f64 {
        let (FourthOrder::IfNotNoise(quartic) | FourthOrder::Known(quartic)) = self.fourth_order;
        log_change_by_fourth_order(self.pair[0], quartic, beta)
    }

    /// Whether the fourth order of the bend can make the rate wrong.
    pub fn is_doubtful(&self, beta: f64) -> bool {
        self.log_fourth_order(beta) > SMALL
    }

    /// What a row says then. `place` is the structure.
    pub fn warning(&self, place: &str, beta: f64) -> Option<String> {
        if !self.is_doubtful(beta) {
            return None;
        }
        let change = self.log_fourth_order(beta);
        Some(match self.fourth_order {
            FourthOrder::IfNotNoise(_) => format!(
                "the curvatures of the two bends of the {place} differ by {:.1e} of their size, \
                 which is taken for noise of its Hessian: a real fourth order of the bend would \
                 change ln k by {change:.1}, and energies along the bend would tell",
                1.0 - self.pair[1] / self.pair[0]
            ),
            FourthOrder::Known(_) => format!(
                "energies along the bend of the {place} have a fourth order that changes ln k by \
                 up to {change:.1}, and the rate does not have it"
            ),
        })
    }
}

/// The bend of a molecule on its line, with bonds that keep their lengths.
struct Bend<'a> {
    line: &'a MolecularLine,
    x: &'a [f64],
    places: Vec<f64>,
    /// The atoms from one end of the line to the other.
    order: Vec<usize>,
    /// Step of the atoms away from the line for `r = 1`, in bohr.
    step: Vec<f64>,
}

impl<'a> Bend<'a> {
    /// Along `away`, without its rigid motions.
    fn new(line: &'a MolecularLine, x: &'a [f64], away: &[f64], masses: &[f64]) -> Self {
        let mass: Vec<f64> = masses.iter().step_by(3).copied().collect();
        let places = line.places(x);
        let mean = |values: &[f64]| exact_dot_f64(values, &mass) / exact_sum_f64(&mass);
        let centre = mean(&places);
        let from: Vec<f64> = places.iter().map(|place| place - centre).collect();
        let squares: Vec<f64> = from.iter().map(|place| place * place).collect();
        let mut step = away.to_vec();
        for k in 0..3 {
            let own: Vec<f64> = away.iter().skip(k).step_by(3).copied().collect();
            let turned: Vec<f64> = own.iter().zip(&from).map(|(a, b)| a * b).collect();
            let (shift, turn) = (mean(&own), mean(&turned) / mean(&squares));
            for (value, place) in step.iter_mut().skip(k).step_by(3).zip(&from) {
                *value -= shift + turn * place;
            }
        }
        let size = step
            .iter()
            .zip(masses)
            .map(|(value, mass)| mass * value * value);
        let size = size.sum::<f64>().sqrt();
        step.iter_mut().for_each(|value| *value /= size);
        let mut order: Vec<usize> = (0..places.len()).collect();
        order.sort_by(|&i, &j| places[i].total_cmp(&places[j]));
        Self {
            line,
            x,
            places,
            order,
            step,
        }
    }

    /// The second derivative of the energy of the states.
    fn curvature<'b>(&self, weights: &[f64], hessians: impl Iterator<Item = &'b [f64]>) -> f64 {
        let along = |hessian: &[f64]| -> f64 {
            let force: Vec<f64> = (hessian.chunks_exact(self.x.len()))
                .map(|row| exact_dot_f64(row, &self.step))
                .collect();
            exact_dot_f64(&force, &self.step)
        };
        weights
            .iter()
            .zip(hessians)
            .map(|(share, hessian)| share * along(hessian))
            .sum()
    }

    /// The atoms at the distance `r`. `None` where a bond is shorter than its step.
    fn at(&self, r: f64) -> Option<Vec<f64>> {
        let away: Vec<f64> = self.step.iter().map(|step| r * step).collect();
        let mut shifts = vec![0.0; self.places.len()];
        for pair in self.order.windows(2) {
            let bond = self.places[pair[1]] - self.places[pair[0]];
            let side: f64 = (0..3)
                .map(|k| (away[3 * pair[1] + k] - away[3 * pair[0] + k]).powi(2))
                .sum();
            let left = bond * bond - side;
            if !(left > 0.0) {
                return None;
            }
            shifts[pair[1]] = shifts[pair[0]] + left.sqrt() - bond;
        }
        let bent = self.line.shifted(self.x, &shifts);
        Some(bent.iter().zip(&away).map(|(x, step)| x + step).collect())
    }

    /// The largest `a` of `c r^2 / 2 + a r^4` at a few distances, without its sign.
    fn fourth_order(
        &self,
        curvature: f64,
        quantum: f64,
        energy: &mut dyn FnMut(&[f64]) -> Result<f64, SiError>,
    ) -> Result<f64, SiError> {
        let bottom = energy(self.x)?;
        let mut largest = 0.0_f64;
        for square in ALONG.map(|part| part / quantum) {
            let Some(x) = self.at(square.sqrt()) else {
                break;
            };
            let rise = energy(&x)? - bottom;
            largest = largest.max((rise / square - 0.5 * curvature).abs() / square);
        }
        Ok(largest)
    }
}

/// Change of the logarithm of the partition function when both bends of a pair have the other
/// one of these curvatures.
pub(super) fn log_change_of_pair(pair: [f64; 2], beta: f64) -> f64 {
    let [one, other] = pair.map(|curvature| log_bend(curvature.sqrt(), beta));
    2.0 * (one - other).abs()
}

/// Logarithm of the partition function of a harmonic bend.
fn log_bend(quantum: f64, beta: f64) -> f64 {
    let x = beta * quantum;
    -0.5 * x - (-(-x).exp_m1()).ln()
}

/// The same for one bend that has the curvatures `states` of the reactant and the product for the
/// times `times`, as on a path of a rate. Not a number where it has no value.
fn log_bend_along([reactant, product]: [f64; 2], [before, after]: [f64; 2]) -> f64 {
    // The cosine and the sine over the frequency, of hyperbolic functions where the energy rises.
    let waves = |curvature: f64, time: f64| {
        let w = curvature.abs().sqrt();
        if w * time < 1e-6 {
            (1.0, time)
        } else if curvature > 0.0 {
            ((w * time).cosh(), (w * time).sinh() / w)
        } else {
            ((w * time).cos(), (w * time).sin() / w)
        }
    };
    let ((c, s), (d, t)) = (waves(reactant, before), waves(product, after));
    let square = 2.0 * exact_sum_f64(&[c * d, -1.0, 0.5 * (reactant + product) * s * t]);
    if square > 0.0 {
        -0.5 * ln_certified(square)
    } else {
        f64::NAN
    }
}

/// How much the bend of a crossing with the curvature `along` and the curvatures `states` of its
/// two states differs from the same bend along a path with these times on the states. Infinite
/// where the bend along the path has no value.
pub(super) fn log_change_along_path(along: f64, states: [f64; 2], times: [f64; 2]) -> f64 {
    let change = log_bend(along.sqrt(), times[0] + times[1]) - log_bend_along(states, times);
    if change.is_finite() {
        change.abs()
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One curvature on both states is a harmonic bend, and a slow one has the classical limit.
    #[test]
    fn a_bend_along_a_path_is_the_one_of_its_states() {
        for beta in [0.3, 4.0, 40.0] {
            let same = log_change_along_path(1.7, [1.7, 1.7], [0.7 * beta, 0.3 * beta]);
            assert!(same < 1e-9, "{beta}: {same}");
        }
        // In the classical limit the curvature is the mean over the times.
        let slow = log_change_along_path(1.0, [1.5, 0.5], [5e-3, 5e-3]);
        assert!(slow < 1e-5, "{slow}");
        // In the cold most of the time belongs to the stiffer reactant.
        let cold = log_change_along_path(1.0, [1.5, 0.5], [35.0, 5.0]);
        let expected = 0.5 * (35.0 * 1.5_f64.sqrt() + 5.0 * 0.5_f64.sqrt() - 40.0);
        assert!((cold - expected).abs() < 0.1, "{cold} {expected}");
        // A product that falls along the bend.
        assert!(log_change_along_path(1.0, [1.5, -0.2], [35.0, 2.0]).is_finite());
        // One that falls for longer than half a period.
        assert!(log_change_along_path(1.0, [0.1, -1.0], [0.1, 6.0]).is_infinite());
    }

    #[test]
    fn the_error_is_zero_on_the_line() {
        let at = |energy: f64, change: f64| {
            let moved = Moved {
                distance: 1e-3,
                energy,
                pair: [1.0, 1.0 - change],
                fourth_order: FourthOrder::Known(0.0),
            };
            moved.log_error(8.0)
        };
        assert_eq!(at(0.0, 0.0), 0.0);
        assert!(at(0.0, 1e-3) < 1e-2 && at(0.0, 1e-3) > 1e-3);
        assert!((at(-1e-3, 0.0) - 8e-3).abs() < 1e-12);
    }

    /// Files leave open what a difference of the curvatures is, and energies do not.
    #[test]
    fn a_fourth_order_is_in_the_error_only_where_it_is_known_or_small() {
        let moved = |fourth_order| Moved {
            distance: 1e-3,
            energy: 0.0,
            pair: [1.0; 2],
            fourth_order,
        };
        let unknown = moved(FourthOrder::IfNotNoise(3.0));
        assert!(unknown.log_fourth_order(8.0) > 1.0);
        assert_eq!(unknown.log_error(8.0), 0.0);
        assert!(unknown
            .warning("crossing point", 8.0)
            .unwrap()
            .contains("noise"));
        let known = moved(FourthOrder::Known(3.0));
        assert_eq!(known.log_error(8.0), unknown.log_fourth_order(8.0));
        assert!(known.warning("crossing point", 8.0).is_some());
        let small = moved(FourthOrder::IfNotNoise(1e-3));
        assert!(small.log_error(8.0) > 0.0 && small.warning("crossing point", 8.0).is_none());
    }

    /// The energy depends on the angle between two bonds, and a straight step of the atoms would
    /// also stretch them.
    #[test]
    fn energies_along_the_bend_tell_its_fourth_order() {
        let masses: Vec<f64> = [2.0, 3.0, 4.0].iter().flat_map(|m| [*m; 3]).collect();
        let x = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 5.0];
        let line = MolecularLine::through(&x).unwrap();
        let away = [0.3, 0.0, 0.0, 1.7, 0.0, 0.0, 0.1, 0.0, 0.0];
        let bend = Bend::new(&line, &x, &away, &masses);
        let turn = (bend.step[3] - bend.step[0]) / 2.0 - (bend.step[6] - bend.step[3]) / 3.0;
        let of = |quartic: f64| {
            let mut energy = |x: &[f64]| {
                let side = |k: usize| [0, 1, 2].map(|i| x[3 * k + i] - x[3 * k + 3 + i]);
                let (one, other) = (side(0), side(1));
                let length = |v: &[f64; 3]| exact_dot_f64(v, v).sqrt();
                assert!((length(&one) - 2.0).abs() < 1e-12 && (length(&other) - 3.0).abs() < 1e-12);
                let cosine = exact_dot_f64(&one, &other) / 6.0;
                let square = 2.0 * (1.0 - cosine) / (turn * turn);
                Ok(0.5 * 1e4 * square + quartic * square * square)
            };
            bend.fourth_order(1e4, 100.0, &mut energy).unwrap()
        };
        // What is left without it is the third order of the arc sine.
        let (without, with) = (of(0.0), of(1e6));
        assert!(
            without < 0.05 * with && (with / 1e6 - 1.0).abs() < 0.05,
            "{without} {with}"
        );
    }
}
