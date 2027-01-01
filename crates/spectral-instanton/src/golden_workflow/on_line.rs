//! Structures of a linear molecule that a file or an optimization has a little off their line.
//!
//! The bends of a linear molecule are pairs, and a rate needs both bends of a pair along the
//! whole path. Off the line one of them would be a turn, which knows the curvature of one place
//! only. So such a structure goes onto its line before anything else is calculated.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, ln_certified};
use serde::Serialize;

use super::molecule::State;
use crate::error::SiError;
use crate::line::MolecularLine;

/// The two bends of a linear molecule off its line, in mass-weighted atomic units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pair {
    pub curvatures: [f64; 2],
    /// The `a` of an energy `a r^4` that would make them different.
    pub fourth_order: f64,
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
}

/// What a row says about it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct MovedOntoLine {
    /// Largest distance of an atom from the line in the file or after the optimization.
    pub distance_bohr: f64,
    /// Its part of the error of the logarithm of the rate.
    pub ln_error: f64,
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
            })
        });
        (reactant.is_some() || crossing.is_some()).then_some(Self { reactant, crossing })
    }
}

impl Moved {
    /// Puts the atoms at `x` onto their line and the states there to second order. `pair` has the
    /// curvatures of the bend, and `weights` the shares of the states in the energy of the
    /// structure. The gap between the states stays.
    pub fn onto_line(
        x: &mut [f64],
        states: &mut [State],
        weights: &[f64],
        pair: [f64; 2],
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
        let energy = exact_dot_f64(weights, &changes);
        for state in states {
            state.energy += energy;
        }
        Ok(Self {
            distance: line.off_axis,
            energy,
            pair,
        })
    }

    /// Error of the logarithm of the rate. It is zero on the line.
    pub fn log_error(&self, beta: f64) -> f64 {
        beta * self.energy.abs() + log_change_of_pair(self.pair, beta)
    }
}

/// Change of the logarithm of the partition function when both bends of a pair have the other
/// one of these curvatures.
pub(super) fn log_change_of_pair(pair: [f64; 2], beta: f64) -> f64 {
    let [one, other] = pair.map(|curvature| log_bend(curvature.sqrt(), beta));
    2.0 * (one - other).abs()
}

/// Logarithm of the partition function of a harmonic bend.
pub(super) fn log_bend(quantum: f64, beta: f64) -> f64 {
    let x = beta * quantum;
    -0.5 * x - rgsafemath_core::ln_certified(-rgsafemath_core::expm1_certified(-x))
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
            (
                rgsafemath_core::cosh_certified(w * time),
                rgsafemath_core::sinh_certified(w * time) / w,
            )
        } else {
            (
                rgsafemath_core::cos_certified(w * time),
                rgsafemath_core::sin_certified(w * time) / w,
            )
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
            };
            moved.log_error(8.0)
        };
        assert_eq!(at(0.0, 0.0), 0.0);
        assert!(at(0.0, 1e-3) < 1e-2 && at(0.0, 1e-3) > 1e-3);
        assert!((at(-1e-3, 0.0) - 8e-3).abs() < 1e-12);
    }
}
