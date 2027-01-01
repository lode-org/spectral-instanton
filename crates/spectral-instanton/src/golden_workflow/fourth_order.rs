//! The fourth order of the bends of a linear molecule, which a harmonic rate leaves out.
//!
//! The energy of a pair of bends is `c r^2 / 2 + a r^4` at the mass-weighted distance `r` from the
//! line. The Hessian on the line has `c` only. With engines `a` comes from energies along the
//! bend, with bonds that keep their lengths. The forces there tell how far the bonds would give
//! way, and at a crossing point also how the two states stay equal, so the energy is the one of
//! the floor of the valley.
//!
//! Files have no such energies. A little off the line the two bends have different curvatures when
//! `a` is not zero, `k - t = 8 a r^2`. The noise of a Hessian makes them different too, and next to
//! the line even a small difference would be a very large `a`. So a file does not tell the two
//! apart, and on the line it says nothing.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64};
use serde::Serialize;

use super::joined;
use super::molecule::State;
use super::near_line::{log_ratio_by_fourth_order, NearLine};
use super::on_line::{log_bend, Pair};
use crate::error::SiError;
use crate::line::MolecularLine;
use crate::linalg;

/// Largest change of `ln k` that has no warning. With files it is also the largest one that is
/// only a part of the error.
const SMALL: f64 = 0.1;
/// `r^2` at one place along the bend over the one before.
const FARTHER: f64 = 4.0;
/// `k_B T` in hartree up to which the places reach as far as the bend does.
const HOTTEST: f64 = 5e-3;
/// Largest square of the step across a bond over that of its length.
const STEEPEST: f64 = 0.5;
/// Share of each change that the error has beyond their sum. The sum of the two changes misses the
/// classical integral of 100 random linear molecules on springs by less than 0.3 of their sizes.
const UNSURE: f64 = 0.3;
/// Share of its curvature that a bend with a falling fourth order has to keep.
const SOFTEST: f64 = 0.05;

/// Energies and gradients of all states at a geometry, `None` where an engine fails.
pub(super) type Forces<'a> = dyn FnMut(&[f64]) -> Option<Vec<(f64, Vec<f64>)>> + 'a;

/// A pair of bends, in mass-weighted atomic units.
#[derive(Clone, Debug)]
pub(super) struct Bends {
    curvature: f64,
    /// `r^2` and the fourth order from there.
    places: Vec<[f64; 2]>,
}

/// The fourth order of the bends of one linear structure.
#[derive(Clone, Debug)]
pub(super) enum FourthOrder {
    /// The structure is on its line in the files.
    Unknown,
    /// The files have it off its line, and the difference of the two curvatures would be this one.
    IfNotNoise { bends: Bends, difference: f64 },
    /// From energies along every pair of bends, the softest one first.
    Known(Vec<Bends>),
}

/// Change of the logarithm of a rate by the fourth orders at its two structures.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct FourthOrders {
    /// Null for a structure that is not linear and where it is not known.
    pub reactant: Option<f64>,
    pub crossing: Option<f64>,
    /// What the error of the rate has of it.
    pub ln_error: f64,
}

impl Bends {
    /// Mean of `r^2` in the harmonic bends.
    fn width(curvature: f64, beta: f64) -> f64 {
        let quantum = curvature.sqrt();
        1.0 / (quantum * rgsafemath_core::tanh_certified(0.5 * beta * quantum))
    }

    /// Change of the logarithm of the partition function, by the places on both sides of the
    /// width of the bend. Infinite where it has no value.
    fn log_change(&self, beta: f64) -> f64 {
        let width = Self::width(self.curvature, beta);
        let below = self.places.iter().rposition(|[square, _]| *square <= width);
        let places = self.places.iter().skip(below.unwrap_or(0)).take(2);
        places
            .map(|[_, quartic]| self.log_change_by(*quartic, beta))
            .fold(0.0, |a: f64, b| if b.abs() > a.abs() { b } else { a })
    }

    fn log_change_by(&self, quartic: f64, beta: f64) -> f64 {
        if quartic >= 0.0 {
            return log_ratio_by_fourth_order(self.curvature, quartic, beta);
        }
        // The best harmonic bend for an energy that falls below its own.
        let mut curvature = self.curvature;
        for _ in 0..200 {
            let last = curvature;
            curvature = self.curvature + 8.0 * quartic * Self::width(last, beta);
            if !(curvature > SOFTEST * self.curvature) {
                return f64::INFINITY;
            }
            if (curvature - last).abs() < 1e-12 * last {
                break;
            }
        }
        let width = Self::width(curvature, beta);
        let [with, without] = [curvature, self.curvature].map(|c| 2.0 * log_bend(c.sqrt(), beta));
        let left = 0.5 * (self.curvature - curvature) * width + 2.0 * quartic * width * width;
        with - without - beta * left
    }
}

impl FourthOrder {
    /// Of a file. `pair` has the two bends that it has off the line.
    pub fn of_file(pair: Option<Pair>) -> Self {
        let Some(Pair {
            curvatures: [along, across],
            fourth_order,
        }) = pair
        else {
            return Self::Unknown;
        };
        Self::IfNotNoise {
            bends: Bends {
                curvature: along,
                places: vec![[along.sqrt().recip(), fourth_order]],
            },
            difference: (1.0 - across / along).abs(),
        }
    }

    /// Of the engines at the linear structure `x`. `weights` are the shares of the `states` in its
    /// energy. They are equal there when there are two of them. `None` when the energies along a
    /// bend fail.
    pub fn of_engines(
        x: &[f64],
        states: &[State],
        weights: &[f64],
        masses: &[f64],
        forces: &mut Forces<'_>,
    ) -> Result<Option<Self>, SiError> {
        let floor = Floor::new(x, states, weights, masses)?;
        let mut known = Vec::new();
        for (curvature, step) in floor.bends()? {
            let Some(places) = floor.places(curvature, &step, forces) else {
                return Ok(None);
            };
            known.push(Bends { curvature, places });
        }
        Ok(Some(Self::Known(known)))
    }

    /// Change of the logarithm of the partition function of the structure. With `integrated` the
    /// rate has an integral over the softest pair of bends.
    fn log_change(&self, beta: f64, integrated: bool) -> Option<f64> {
        match self {
            Self::Unknown => None,
            Self::IfNotNoise { bends, .. } => Some(bends.log_change(beta)),
            Self::Known(bends) => {
                let left = bends.iter().skip(usize::from(integrated));
                Some(left.map(|bends| bends.log_change(beta)).sum())
            }
        }
    }

    /// Whether the difference of the two curvatures in a file would matter if it were not noise.
    fn is_doubtful(&self, beta: f64) -> bool {
        matches!(self, Self::IfNotNoise { bends, .. } if bends.log_change(beta).abs() > SMALL)
    }
}

impl FourthOrders {
    /// `orders` are those of the minimum of the reactant and of the crossing point. The factor in
    /// `near_line` has a fourth order already.
    pub(super) fn new(
        orders: &[Option<FourthOrder>; 2],
        near_line: &NearLine,
        beta: f64,
        integrated: bool,
    ) -> Self {
        // The integral over all angles has every order.
        if near_line.over_all_angles {
            return Self::default();
        }
        let factors = [near_line.reactant, near_line.crossing];
        let mut changes = [None; 2];
        let (mut sum, mut sizes) = (0.0, 0.0);
        for (place, order) in orders.iter().enumerate() {
            let Some(order) = order else {
                continue;
            };
            let sign = if place == 0 { -1.0 } else { 1.0 };
            let Some(change) = order.log_change(beta, integrated && place == 1) else {
                continue;
            };
            changes[place] = Some(sign * change);
            if !order.is_doubtful(beta) {
                let factor = factors[place].unwrap_or_default();
                // Both are of the partition function of the structure.
                let left = sign * (change - factor.ln_factor);
                let size = (left.abs() - factor.ln_error).max(0.0);
                sum += size.copysign(left);
                sizes += size;
            }
        }
        let error = if sizes.is_finite() {
            f64::abs(sum) + UNSURE * sizes
        } else {
            f64::INFINITY
        };
        let [reactant, crossing] = changes;
        Self {
            reactant,
            crossing,
            ln_error: error,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.reactant.is_none() && self.crossing.is_none()
    }

    /// Whether the error is above a factor of 2.
    pub(super) fn is_large(&self) -> bool {
        self.ln_error > std::f64::consts::LN_2
    }

    fn is_small(&self) -> bool {
        self.ln_error <= SMALL
    }
}

/// Whether the bends in the files make a rate at `beta` only approximate.
pub(super) fn is_doubtful(orders: &[Option<FourthOrder>; 2], beta: f64) -> bool {
    let mut orders = orders.iter().flatten();
    orders.any(|order| order.is_doubtful(beta))
}

/// What a row says about the bends of its linear structures. `largest` has the largest error. The
/// row `has_error` or has none.
pub(super) fn warning(
    orders: &[Option<FourthOrder>; 2],
    largest: Option<FourthOrders>,
    beta: f64,
    has_error: bool,
) -> Option<String> {
    let places = || ["reactant", "crossing point"].into_iter().zip(orders);
    let doubtful = places().find_map(|(place, order)| match order {
        Some(order @ FourthOrder::IfNotNoise { bends, difference }) if order.is_doubtful(beta) => {
            let change = bends.log_change(beta).abs();
            let by = if change.is_finite() {
                format!("by {change:.1}")
            } else {
                "by more than can be calculated".into()
            };
            Some(format!(
                "the curvatures of the two bends of the {place} differ by {difference:.1e} of \
                 their size, and this is taken for noise of the Hessian. A real fourth order of \
                 the bend would change ln k {by}. Energies along the bend, which engines have, \
                 would tell"
            ))
        }
        _ => None,
    });
    let known = || {
        let largest = largest.filter(|largest| !largest.is_small())?;
        let from_energies = |order: &FourthOrder| matches!(order, FourthOrder::Known(_));
        if !orders.iter().flatten().any(from_energies) {
            return None;
        }
        let changes = [largest.reactant, largest.crossing];
        let change = if largest.ln_error.is_finite() {
            let at = places().zip(changes).filter_map(|((place, _), change)| {
                change.map(|change| format!("by {change:+.2} at the {place}"))
            });
            format!("changes ln k {}", at.collect::<Vec<_>>().join(" and "))
        } else {
            "lets the energy fall along the bend, so its change of ln k has no value".into()
        };
        let error = if has_error {
            "the error does"
        } else {
            "the row has no error"
        };
        Some(format!(
            "energies along the bends of the linear molecule have a fourth order, which {change}. \
             The rate does not have it, and {error}"
        ))
    };
    let unknown = || {
        let unknown = |order: &FourthOrder| !matches!(order, FourthOrder::Known(_));
        orders.iter().flatten().any(unknown).then(|| {
            let misses = if has_error {
                "the error of the rate can miss its part"
            } else {
                "the rate misses its part. The row has no error"
            };
            format!("the fourth order of the bends of a linear structure is not known, so {misses}")
        })
    };
    doubtful.or_else(|| joined(known().into_iter().chain(unknown())))
}

/// The floor of the valley along the bends of a linear structure.
struct Floor<'a> {
    x: &'a [f64],
    line: MolecularLine,
    /// The shares of the states in the energy.
    weights: &'a [f64],
    energies: Vec<f64>,
    masses: Vec<f64>,
    places: Vec<f64>,
    /// The atoms from one end of the line to the other.
    order: Vec<usize>,
    /// Second derivatives for steps of the atoms across the line.
    bending: Vec<f64>,
    /// Those along the line, with borders for what no step may change: the place of the molecule,
    /// and the gap between two states beyond that of the bend.
    bordered: Vec<f64>,
}

impl<'a> Floor<'a> {
    fn new(
        x: &'a [f64],
        states: &[State],
        weights: &'a [f64],
        masses: &[f64],
    ) -> Result<Self, SiError> {
        let line = MolecularLine::through(x)?;
        let atoms = x.len() / 3;
        let mut hessian = vec![0.0; x.len() * x.len()];
        for (state, weight) in states.iter().zip(weights) {
            for (sum, value) in hessian.iter_mut().zip(&state.hessian) {
                *sum += weight * value;
            }
        }
        let [stretching, bending] = line.along_and_across(&hessian);
        let mut borders = vec![vec![1.0; atoms]];
        if let [one, other] = states {
            let gap = one.gradient.iter().zip(&other.gradient);
            let gap: Vec<f64> = gap.map(|(a, b)| a - b).collect();
            borders.push(line.along(&gap));
        }
        let n = atoms + borders.len();
        let mut bordered = vec![0.0; n * n];
        for i in 0..atoms {
            bordered[n * i..n * i + atoms].copy_from_slice(&stretching[atoms * i..][..atoms]);
            for (k, border) in borders.iter().enumerate() {
                bordered[n * i + atoms + k] = border[i];
                bordered[n * (atoms + k) + i] = border[i];
            }
        }
        let places = line.places(x);
        let mut order: Vec<usize> = (0..atoms).collect();
        order.sort_by(|&i, &j| places[i].total_cmp(&places[j]));
        Ok(Self {
            x,
            line,
            weights,
            energies: states.iter().map(|state| state.energy).collect(),
            masses: masses.iter().step_by(3).copied().collect(),
            places,
            order,
            bending,
            bordered,
        })
    }

    /// The curvature of every bend that holds, and its step of the atoms across the line for
    /// `r = 1`.
    fn bends(&self) -> Result<Vec<(f64, Vec<f64>)>, SiError> {
        let n = self.masses.len();
        let roots: Vec<f64> = self.masses.iter().map(|mass| mass.sqrt()).collect();
        let total = exact_sum_f64(&self.masses);
        let centre = exact_dot_f64(&self.masses, &self.places) / total;
        let turn: Vec<f64> = (self.places.iter().zip(&roots))
            .map(|(place, root)| root * (place - centre))
            .collect();
        let inertia = exact_dot_f64(&turn, &turn);
        let rigid = |i: usize, j: usize| roots[i] * roots[j] / total + turn[i] * turn[j] / inertia;
        // A step of the whole molecule changes no energy, so it only needs a place above the bends.
        let matrix: Vec<f64> = (0..n * n)
            .map(|k| self.bending[k] / (roots[k / n] * roots[k % n]))
            .collect();
        let above = 1.0 + 2.0 * n as f64 * matrix.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        let matrix: Vec<f64> = (matrix.iter().enumerate())
            .map(|(k, value)| value + above * rigid(k / n, k % n))
            .collect();
        let (curvatures, modes) = linalg::eigh(&matrix, n)?;
        Ok((0..n - 2)
            .filter(|k| curvatures[*k] > 0.0)
            .map(|k| {
                let mode = modes.iter().skip(k).step_by(n).zip(&roots);
                (
                    curvatures[k],
                    mode.map(|(part, root)| part / root).collect(),
                )
            })
            .collect())
    }

    /// The atoms at the distance `r`, with bonds that keep their lengths. `None` where a bond
    /// would be steep against the line.
    fn at(&self, r: f64, step: &[f64]) -> Option<Vec<f64>> {
        let mut shifts = vec![0.0; step.len()];
        for pair in self.order.windows(2) {
            let square = (self.places[pair[1]] - self.places[pair[0]]).powi(2);
            let side = (r * (step[pair[1]] - step[pair[0]])).powi(2);
            if !(side <= STEEPEST * square) {
                return None;
            }
            // `sqrt(square - side) - sqrt(square)` without its rounding error.
            let shorter = -side / ((square - side).sqrt() + square.sqrt());
            shifts[pair[1]] = shifts[pair[0]] + shorter;
        }
        let away: Vec<f64> = step.iter().map(|step| r * step).collect();
        Some(self.line.shifted(self.x, &shifts, &away))
    }

    /// The fourth order at a few distances. `None` when no energy is known.
    fn places(
        &self,
        curvature: f64,
        step: &[f64],
        forces: &mut Forces<'_>,
    ) -> Option<Vec<[f64; 2]>> {
        let quantum = curvature.sqrt();
        let farthest = (FARTHER * 2.0 * HOTTEST / curvature).max(FARTHER / quantum);
        let mut places = Vec::new();
        let mut square = quantum.recip();
        while square <= farthest * (1.0 + 1e-9) {
            let rise = (self.at(square.sqrt(), step)).and_then(|x| self.rise(&forces(&x)?));
            let Some(rise) = rise else {
                break;
            };
            places.push([square, (rise / square - 0.5 * curvature) / square]);
            square *= FARTHER;
        }
        (!places.is_empty()).then_some(places)
    }

    /// Energy of the floor next to a geometry with these energies and gradients.
    fn rise(&self, found: &[(f64, Vec<f64>)]) -> Option<f64> {
        let atoms = self.masses.len();
        let rises: Vec<f64> = (found.iter().zip(&self.energies))
            .map(|((energy, _), bottom)| energy - bottom)
            .collect();
        let mut force = vec![0.0; atoms];
        for ((_, gradient), weight) in found.iter().zip(self.weights) {
            for (sum, part) in force.iter_mut().zip(self.line.along(gradient)) {
                *sum -= weight * part;
            }
        }
        let mut target = force.clone();
        target.push(0.0);
        if let [one, other] = rises[..] {
            target.push(other - one);
        }
        let step = linalg::solve(&self.bordered, target.len(), &target).ok()?;
        let step = &step[..atoms];
        let n = target.len();
        let pull: Vec<f64> = (0..atoms)
            .map(|i| exact_dot_f64(&self.bordered[n * i..][..atoms], step))
            .collect();
        let rise = exact_dot_f64(&rises, self.weights) - exact_dot_f64(&force, step)
            + 0.5 * exact_dot_f64(&pull, step);
        rise.is_finite().then_some(rise)
    }
}

#[cfg(test)]
mod tests {
    use super::super::near_line::AlmostStraight;
    use super::*;

    const BETA: f64 = 8.0;

    fn bends(quartic: f64) -> Bends {
        Bends {
            curvature: 1.0,
            places: vec![[1.0, quartic]],
        }
    }

    /// Small fourth orders of both signs change the partition function by their mean.
    #[test]
    fn a_small_fourth_order_changes_the_partition_function_by_its_mean() {
        for beta in [0.05, 1.0, BETA] {
            let width = Bends::width(1.0, beta);
            let mean = 2.0 * beta * width * width;
            for quartic in [1e-4 / mean, -1e-4 / mean] {
                let change = bends(quartic).log_change(beta);
                assert!(
                    (change / (-quartic * mean) - 1.0).abs() < 2e-2,
                    "{beta} {quartic}: {change}"
                );
            }
        }
        assert!(bends(-1.0).log_change(BETA).is_infinite());
    }

    /// A wide bend takes the places at its width, and the largest change of them.
    #[test]
    fn the_places_at_the_width_of_the_bend_count() {
        let far = Bends {
            curvature: 1.0,
            places: vec![[1.0, 9.0], [4.0, 1e-3], [16.0, 2e-3], [64.0, 9.0]],
        };
        assert_eq!(far.log_change(0.25), bends(2e-3).log_change(0.25));
    }

    /// Files leave open what a difference of the curvatures is, and energies do not. The warning
    /// speaks of an error only in a row that has one.
    #[test]
    fn a_fourth_order_is_in_the_error_only_where_it_is_known_or_small() {
        let none = NearLine::default();
        let at = |order: &FourthOrder| {
            let orders = [None, Some(order.clone())];
            let found = FourthOrders::new(&orders, &none, BETA, false);
            (
                found,
                warning(&orders, Some(found), BETA, found.ln_error.is_finite()),
                is_doubtful(&orders, BETA),
            )
        };
        let file = |quartic| FourthOrder::IfNotNoise {
            bends: bends(quartic),
            difference: 1e-2,
        };
        let (large, says, doubtful) = at(&file(3.0));
        assert!(large.crossing.unwrap() < -1.0 && large.ln_error == 0.0 && doubtful);
        assert!(says.unwrap().contains("noise"));
        let (small, says, doubtful) = at(&file(1e-3));
        assert!(small.ln_error > 0.0 && !doubtful && says.unwrap().contains("not known"));
        let (unknown, says, doubtful) = at(&FourthOrder::Unknown);
        assert!(unknown.is_empty() && unknown.ln_error == 0.0 && !doubtful);
        assert!(says.unwrap().contains("not known"));
        let (known, says, doubtful) = at(&FourthOrder::Known(vec![bends(3.0)]));
        assert!(known.crossing == large.crossing && known.is_large() && !doubtful);
        let size = -large.crossing.unwrap();
        assert!((known.ln_error / size - 1.0 - UNSURE).abs() < 1e-12);
        let both = [(); 2].map(|()| Some(FourthOrder::Known(vec![bends(3.0)])));
        let equal = FourthOrders::new(&both, &none, BETA, false);
        assert!((equal.ln_error / size - 2.0 * UNSURE).abs() < 1e-12);
        assert!(says.unwrap().contains("crossing point"));
        let (falls, says, _) = at(&FourthOrder::Known(vec![bends(-1.0)]));
        assert!(falls.is_large());
        let says = says.unwrap();
        assert!(
            says.contains("no value") && says.ends_with("and the row has no error"),
            "{says}"
        );
        let (zero, says, _) = at(&FourthOrder::Known(vec![bends(0.0)]));
        assert!(zero.ln_error == 0.0 && says.is_none());
        let failed = [
            Some(FourthOrder::Unknown),
            Some(FourthOrder::Known(vec![bends(3.0)])),
        ];
        let found = FourthOrders::new(&failed, &none, BETA, false);
        let [with, without] =
            [true, false].map(|has_error| warning(&failed, Some(found), BETA, has_error).unwrap());
        for says in [&with, &without] {
            assert!(
                !says.contains("reactant") && says.contains("not known"),
                "{says}"
            );
        }
        for says in ["and the error does", "the error of the rate can miss"] {
            assert!(with.contains(says), "{with}");
            assert!(!without.contains(says), "{without}");
        }
        assert!(!with.contains("no error"), "{with}");
        assert_eq!(
            without.matches("the row has no error").count(),
            1,
            "{without}"
        );
        assert!(
            without.contains("misses its part. The row has no error"),
            "{without}"
        );
    }

    /// The factor of a structure has a part of its fourth order, at the reactant as at the crossing.
    #[test]
    fn a_factor_of_either_structure_takes_its_part_out_of_the_error() {
        let order = Some(FourthOrder::Known(vec![bends(3.0)]));
        let change = bends(3.0).log_change(BETA);
        let factor = Some(AlmostStraight {
            ln_factor: change,
            ..AlmostStraight::default()
        });
        for place in 0..2 {
            let mut orders = [None, None];
            orders[place].clone_from(&order);
            let mut near_line = NearLine::default();
            *[&mut near_line.reactant, &mut near_line.crossing][place] = factor;
            let found = FourthOrders::new(&orders, &near_line, BETA, false);
            assert!(found.ln_error.abs() < 1e-12, "{place}: {}", found.ln_error);
        }
    }

    /// A falling bend changes the rate by more than a rising one with the same difference.
    #[test]
    fn a_file_keeps_the_sign_of_the_difference() {
        let of = |curvatures: [f64; 2]| {
            let fourth_order = (curvatures[0] - curvatures[1]) / 8.0;
            let pair = Pair {
                curvatures,
                fourth_order,
            };
            FourthOrder::of_file(Some(pair))
                .log_change(BETA, false)
                .unwrap()
        };
        let [rising, falling] = [of([1.0, 0.98]), of([1.0, 1.02])];
        assert!(rising < 0.0 && falling > -rising, "{rising} {falling}");
    }

    /// Two bonds that give way, and a bend that ties them with a force along the bend. The energy
    /// is `k h + q h^2 + g h (b1 + b2 - 5) + 2 (b1 - 2)^2 + 2 (b2 - 3)^2` with `h = 1 + cos` of the
    /// angle, and its floor has `q - g^2 / 4`.
    #[test]
    fn energies_along_the_bend_have_the_fourth_order_of_the_floor() {
        let masses: Vec<f64> = [2e3, 3e3, 4e3].iter().flat_map(|m| [*m; 3]).collect();
        let x = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 5.0];
        let surface = |x: &[f64], q: f64, g: f64| -> f64 {
            let side = |k: usize, l: usize| [0, 1, 2].map(|i| x[3 * k + i] - x[3 * l + i]);
            let (one, other) = (side(0, 1), side(2, 1));
            let [a, b] = [&one, &other].map(|v| exact_dot_f64(v, v).sqrt());
            let h = 1.0 + exact_dot_f64(&one, &other) / (a * b);
            0.1 * h
                + q * h * h
                + g * h * (a + b - 5.0)
                + 2.0 * ((a - 2.0).powi(2) + (b - 3.0).powi(2))
        };
        let of = |q: f64, g: f64| {
            let gradient = |x: &[f64]| -> Vec<f64> {
                (0..9)
                    .map(|k| {
                        let at = |step: f64| {
                            let mut x = x.to_vec();
                            x[k] += step;
                            surface(&x, q, g)
                        };
                        (8.0 * (at(1e-3) - at(-1e-3)) - at(2e-3) + at(-2e-3)) / 12e-3
                    })
                    .collect()
            };
            let hessian = (0..9)
                .flat_map(|k| {
                    let at = |step: f64| {
                        let mut x = x.to_vec();
                        x[k] += step;
                        gradient(&x)
                    };
                    let (up, down) = (at(1e-3), at(-1e-3));
                    let row = up
                        .into_iter()
                        .zip(down)
                        .map(|(up, down)| (up - down) / 2e-3);
                    row.collect::<Vec<f64>>()
                })
                .collect();
            let state = State {
                energy: 0.0,
                gradient: vec![0.0; 9],
                hessian,
            };
            let mut calls = 0;
            let mut forces = |x: &[f64]| {
                calls += 1;
                Some(vec![(surface(x, q, g), gradient(x))])
            };
            let states = std::slice::from_ref(&state);
            let found = FourthOrder::of_engines(&x, states, &[1.0], &masses, &mut forces);
            let Some(FourthOrder::Known(known)) = found.unwrap() else {
                panic!("no energies");
            };
            assert!(known.len() == 1 && known[0].places.len() == calls && calls <= 4);
            let Bends { curvature, places } = &known[0];
            // `c r^2 / 2` is `0.1 h`.
            places[0][1] * (0.2 / curvature).powi(2)
        };
        let bare = of(0.0, 0.0);
        assert!(bare.abs() < 0.01, "{bare}");
        for (q, g) in [(0.1, 0.0), (0.0, 0.4), (0.1, 0.4)] {
            // Longer bonds have a smaller angle for the same step across the line. That gives a part
            // that is linear in `g`.
            let found = 0.5 * (of(q, g) + of(q, -g)) - bare;
            let expected = q - 0.25 * g * g;
            assert!(
                (found - expected).abs() < 0.05 * (q + g * g),
                "{q} {g}: {found} {expected}"
            );
        }
    }

    /// An engine that fails along the bend leaves its fourth order open.
    #[test]
    fn a_bend_without_energies_is_not_known() {
        let x = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 5.0];
        let mut hessian = vec![0.0; 81];
        for axis in 0..3 {
            for (i, a) in [1.0, -2.0, 1.0].iter().enumerate() {
                for (j, b) in [1.0, -2.0, 1.0].iter().enumerate() {
                    hessian[9 * (3 * i + axis) + 3 * j + axis] = 0.1 * a * b;
                }
            }
        }
        let state = State {
            energy: 0.0,
            gradient: vec![0.0; 9],
            hessian,
        };
        let states = std::slice::from_ref(&state);
        let found = FourthOrder::of_engines(&x, states, &[1.0], &[2e3; 9], &mut |_| None);
        assert!(found.unwrap().is_none());
    }
}
