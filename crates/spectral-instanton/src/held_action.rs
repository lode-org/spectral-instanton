//! Whether the action of rings held at a bend, at an angle or along a soft direction
//! belongs to its slope.
//!
//! The forces alone hold a ring there, and the force of the constraint is the slope
//! of the action. The action itself takes the energies. A step of the energy between two rings that leaves the forces as they are moves
//! the action and not the slope, so the integral of the slope shows it.

use rgsafemath_core::log_sum_exp_certified;

use crate::error::SiError;
use crate::forcegate::{LARGEST_ENERGY_JUMP, WRONG_STATE};
use crate::quad::gauss_legendre_rule;

/// Most rings whose slopes give the slope between two neighbours.
const WINDOW: usize = 8;

/// Largest sum of the sizes of their weights, over the length of the interval. The first
/// of even steps has 4.7. The polynomial through a long step and many short ones swings,
/// and has far more.
const LARGEST_SWING: f64 = 5.0;

/// In the reason of a refused integral whose energies do not belong to its forces.
/// The rate that is left does not hold what the soft mode does.
pub(crate) const MISFIT: &str =
    "between the orbit and the same orbit bent, turned or moved do not fit its gradients";

/// A ring held at a bend, at an angle or at a place along a direction.
#[derive(Clone, Copy, Default)]
pub(crate) struct Place {
    pub(crate) at: f64,
    /// Only read beside a gap.
    pub(crate) action: f64,
    pub(crate) slope: f64,
}

/// The slope of the action at some places, in rising order.
pub(crate) struct Slopes {
    places: Vec<f64>,
    slopes: Vec<f64>,
    /// First and last place, plus one, of the places without a gap around each one.
    unbroken: Vec<(usize, usize)>,
    /// Integral of the slope from the first place to each one.
    work: Vec<f64>,
    rule: Vec<(f64, f64)>,
}

impl Slopes {
    /// `gaps` are places where the ring was lost. The slope between the two rings
    /// beside such a place is not known, and their actions stand for it.
    pub(crate) fn new(mut held: Vec<Place>, gaps: &[f64]) -> Result<Self, SiError> {
        if held.is_empty() {
            return Err(SiError::value(
                "no ring to take the slope of the action from",
            ));
        }
        held.sort_by(|a, b| a.at.total_cmp(&b.at));
        let broken = |i: usize| {
            let (from, to) = (held[i - 1].at, held[i].at);
            gaps.iter().any(|gap| from < *gap && *gap < to)
        };
        let mut unbroken = Vec::with_capacity(held.len());
        let mut first = 0;
        for i in 1..=held.len() {
            if i == held.len() || broken(i) {
                unbroken.resize(i, (first, i));
                first = i;
            }
        }
        let rule = gauss_legendre_rule(WINDOW / 2)?;
        let mut out = Self {
            work: vec![0.0; held.len()],
            places: held.iter().map(|ring| ring.at).collect(),
            slopes: held.iter().map(|ring| ring.slope).collect(),
            unbroken,
            rule: rule.nodes.into_iter().zip(rule.weights).collect(),
        };
        for i in 1..held.len() {
            let rise = if out.unbroken[i].0 == i {
                held[i].action - held[i - 1].action
            } else {
                out.between(i, held[i - 1].at, held[i].at)
            };
            out.work[i] = out.work[i - 1] + rise;
        }
        Ok(out)
    }

    /// Integral of the slope from the first place to `place`.
    pub(crate) fn work(&self, place: f64) -> f64 {
        let next = self.places.partition_point(|at| *at < place);
        if self.places.get(next) == Some(&place) {
            return self.work[next];
        }
        let next = next.clamp(1, self.places.len().max(2) - 1);
        if self.places.len() == 1 {
            return self.slopes[0] * (place - self.places[0]);
        }
        self.work[next - 1] + self.between(next, self.places[next - 1], place)
    }

    /// Integral over a part of the interval that ends at the place `next`.
    fn between(&self, next: usize, from: f64, to: f64) -> f64 {
        let (low, high) = self.unbroken[next - 1];
        let mut count = (high - low).min(WINDOW);
        loop {
            let first = next.saturating_sub(count / 2).clamp(low, high - count);
            let weights = self.weights(&self.places[first..first + count], from, to);
            let swing: f64 = weights.iter().map(|weight| weight.abs()).sum();
            if count <= 2 || swing <= LARGEST_SWING * (to - from).abs() {
                let slopes = &self.slopes[first..];
                return weights.iter().zip(slopes).map(|(w, slope)| w * slope).sum();
            }
            count -= 1;
        }
    }

    /// Weight of the slope at each of the places `at` in the integral of the polynomial
    /// through all of them.
    fn weights(&self, at: &[f64], from: f64, to: f64) -> Vec<f64> {
        let half = 0.5 * (to - from);
        let mut weights = vec![0.0; at.len()];
        for (x, w) in &self.rule {
            let place = from + half * (1.0 + x);
            for (i, weight) in weights.iter_mut().enumerate() {
                let others = (0..at.len()).filter(|j| *j != i);
                *weight += half
                    * w
                    * others
                        .map(|j| (place - at[j]) / (at[i] - at[j]))
                        .product::<f64>();
            }
        }
        weights
    }
}

/// How much an integral moves when each action is replaced by the one that its slope
/// gives. `logs` are the logarithms of its terms and `misfits` the actions less those
/// of the slope.
pub(crate) fn change(logs: &[f64], misfits: &[f64]) -> f64 {
    let sum = |with: f64| {
        let terms = logs
            .iter()
            .zip(misfits)
            .map(|(log, miss)| log + with * miss);
        log_sum_exp_certified(&terms.collect::<Vec<_>>())
    };
    sum(0.0) - sum(1.0)
}

/// Largest effect of `changes` of the integral on a rate. The rate stands on an orbit
/// whose action less the one of the slope is `reference`. Its own action drops out of
/// the rate, so the change of the integral is the whole error, unless the energies jump
/// before the way of the integral begins. The misfit between the saddle and that orbit
/// tells: `reference` is then what is left without it.
pub(crate) fn largest(changes: &[f64], reference: f64) -> f64 {
    changes.iter().fold(0.0, |most, change| {
        most.max(change.abs()).max((change + reference).abs())
    })
}

/// The bar of the orbit that the rate stands on, and [`largest`]. `from_saddle` is what the
/// energies between the saddle and that orbit are off, which `bar` holds. The way of the
/// integral has the same jump, so it counts here and is taken out of `bar`.
pub(crate) fn beside_orbit(
    bar: f64,
    from_saddle: f64,
    changes: &[f64],
    reference: f64,
    beta: f64,
) -> Result<[f64; 2], SiError> {
    let energies = within_limit(largest(changes, reference - from_saddle), beta)?;
    Ok([bar - from_saddle.abs(), energies])
}

/// `misfit`, the change of a rate at `beta` by its energies. Refused where that is more
/// than [`LARGEST_ENERGY_JUMP`] does to a rate.
pub(crate) fn within_limit(misfit: f64, beta: f64) -> Result<f64, SiError> {
    let energy = misfit / beta;
    if energy <= LARGEST_ENERGY_JUMP {
        return Ok(misfit);
    }
    Err(SiError::runtime(format!(
        "the energies of the surface {MISFIT}: that moves the integral by as much as {energy:.1e} hartree. {WRONG_STATE}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slope(x: f64) -> f64 {
        1.0 - 3.0 * x * x + 0.5 * x.powi(7)
    }

    fn action(x: f64) -> f64 {
        x - x.powi(3) + x.powi(8) / 16.0
    }

    fn ring(at: f64, slope: f64) -> Place {
        let action = action(at);
        Place { at, action, slope }
    }

    #[test]
    fn the_work_is_the_integral_of_the_slope() {
        for count in [1, 2, 3, 8, 11] {
            let places = (0..count).map(|i| 0.2 * i as f64 + 0.01 * (i * i) as f64);
            let linear =
                Slopes::new(places.clone().rev().map(|x| ring(x, 2.0)).collect(), &[]).unwrap();
            assert!((linear.work(0.15) - 0.3).abs() < 1e-14, "{count}");
            if count < WINDOW {
                continue;
            }
            let slopes = Slopes::new(places.map(|x| ring(x, slope(x))).collect(), &[]).unwrap();
            for x in [0.0, 0.07, 0.21, 0.9, 1.4] {
                let miss = slopes.work(x) - action(x);
                assert!(miss.abs() < 1e-12, "{count} {x}: {miss:e}");
            }
        }
        assert!(Slopes::new(Vec::new(), &[]).is_err());
    }

    #[test]
    fn the_actions_stand_for_the_slope_where_a_ring_was_lost() {
        // The slope turns within the gap, so the polynomials of either side fail there.
        let bent = |x: f64| if x < 1.0 { slope(x) } else { -4.0 * slope(x) };
        let places = (0..24)
            .filter(|i| !(9..14).contains(i))
            .map(|i| 0.1 * f64::from(i));
        let held: Vec<Place> = places.map(|x| ring(x, bent(x))).collect();
        let beyond = 0.1 * 14.0;
        let with = Slopes::new(held.clone(), &[1.0, 1.2]).unwrap();
        let rise = with.work(beyond) - with.work(0.8);
        assert!(
            (rise - (action(beyond) - action(0.8))).abs() < 1e-12,
            "{rise}"
        );
        let farther = with.work(1.85) - with.work(beyond);
        assert!((farther + 4.0 * (action(1.85) - action(beyond))).abs() < 1e-10);
        let without = Slopes::new(held, &[]).unwrap();
        assert!((without.work(beyond) - without.work(0.8) - rise).abs() > 1e-2);
    }

    /// Each step is shorter than the one before, as next to the end of a path.
    #[test]
    fn a_long_step_beside_short_ones_does_not_look_like_a_jump() {
        let places = [0.0, 72.6, 127.3, 143.7, 155.0, 163.0, 168.2, 171.7, 173.9];
        let slope = |x: f64| 1.5e-5 * x + 1e-3 * (x / 60.0).sin();
        let action = |x: f64| 0.75e-5 * x * x + 0.06 * (1.0 - (x / 60.0).cos());
        let held = places.map(|at| Place {
            at,
            action: action(at),
            slope: slope(at) - 2.6e-3 / (1.0 + ((173.9 - at) / 4.0).powi(2)),
        });
        let slopes = Slopes::new(held.to_vec(), &[]).unwrap();
        let miss = slopes.work(72.6) - action(72.6);
        assert!(miss.abs() < 0.02, "{miss}");
        let swing = |at: &[f64]| -> f64 {
            let weights = slopes.weights(at, at[0], at[1]);
            weights.iter().map(|w| w.abs()).sum::<f64>() / (at[1] - at[0])
        };
        assert!(swing(&places[..8]) > 100.0, "{}", swing(&places[..8]));
        let even: Vec<f64> = (0..8).map(f64::from).collect();
        assert!((swing(&even) - 4.67).abs() < 0.01, "{}", swing(&even));
    }

    #[test]
    fn a_misfit_moves_an_integral_by_its_weight() {
        let logs = [0.0, 0.0, -30.0];
        assert_eq!(change(&logs, &[0.0; 3]), 0.0);
        // Half of the integral is too small by exp(-0.2).
        let half = -(0.5 * (1.0 + 0.2_f64.exp())).ln();
        assert!((change(&logs, &[0.0, 0.2, 5.0]) - half).abs() < 1e-9);
        assert!((change(&logs, &[0.3; 3]) + 0.3).abs() < 1e-14);
    }

    #[test]
    fn the_misfit_of_the_orbit_takes_nothing_off_the_integral() {
        assert_eq!(largest(&[0.11, -0.05], -0.21), 0.26);
        assert_eq!(largest(&[0.11], -0.21), 0.11);
        assert_eq!(largest(&[], 0.3), 0.0);
    }

    #[test]
    fn a_jump_on_the_way_to_the_orbit_counts_once() {
        let near = |[bar, energies]: [f64; 2], expected: [f64; 2]| {
            assert!((bar - expected[0]).abs() < 1e-14 && (energies - expected[1]).abs() < 1e-14);
        };
        let of = |from_saddle, reference| {
            beside_orbit(0.21, from_saddle, &[-0.2], reference, 1e4).unwrap()
        };
        near(of(0.2, 0.2), [0.01, 0.2]);
        near(of(-0.2, -0.2), [0.01, 0.2]);
        // Only the way of the integral has the jump, or only the other one.
        near(of(0.0, -0.2), [0.21, 0.4]);
        near(of(0.2, 0.0), [0.01, 0.4]);
        beside_orbit(0.21, 0.2, &[-0.2], 0.2, 1e3).unwrap_err();
    }

    #[test]
    fn a_large_misfit_is_refused() {
        assert_eq!(within_limit(0.1, 1100.0).unwrap(), 0.1);
        let reason = within_limit(0.1, 900.0).unwrap_err().to_string();
        assert!(reason.contains("1.1e-4 hartree"), "{reason}");
    }
}
