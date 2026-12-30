//! How far noise of the forces pushes an orbit aside.
//!
//! The target of a search that knows of noise turns it into an error of `ln κ`
//! with one factor for all orbits, [`super::LARGEST_ORBIT_FACTOR`]. A vibration
//! across the path that is almost unstable gives way far more, and the determinant
//! follows it. The saddle need not show such a vibration: beside a corner of the
//! curvature it can be soft on the orbit alone.
//!
//! [`Machine::pushed_by_noise`] takes the softest direction of the orbit and the
//! distance that the noise typically moves it there. `finish` calculates the
//! determinant on both sides, at twice that distance, at half of this and at the
//! step that the forces still ask for. Forces without noise make no call.
//! [`scatter`] tells from the forces at hand which ones have it.

use super::force_points::SOFTEST_ORBIT_FACTOR;
use super::noise::scatter;
use super::{
    dot, mass_scaled, norm, project, system_motion_for, Local, Machine, Point, ORBIT_ERROR_SHARE,
    SOFT,
};
use crate::carried::NodalCurvature;
use crate::chirp;
use crate::error::SiError;
use crate::pes::Pes;
use crate::spectral;

/// Largest error of `ln κ` that a push may leave.
pub(super) const LARGEST_PUSH: f64 = 0.1;

/// Length of the measured step in typical pushes.
const MEASURED_PUSH: f64 = 2.0;

/// Shares of the measured step at which the change of `ln κ` is taken. The change
/// is not monotone, and can be small at the whole step but large on the way.
const SHARES: [f64; 2] = [1.0, 0.5];

/// Relative accuracy of the solves.
const SOLVE: f64 = 1e-3;

/// Inverse iterations for the softest direction.
const ITERATIONS: usize = 8;

/// Relative change of the eigenvalue at which the direction is good enough. The
/// push only has to be right to a few per cent.
const SETTLED: f64 = 0.02;

/// Overlap from which the softest direction is that of the shift of the jumps
/// against each other, which hardly changes `ln κ`.
const SHIFT: f64 = 0.9;

/// Error of an eigenvalue, relative to it, up to which the interpolated Hessians
/// are taken for its direction.
const MODEL_ERROR: f64 = 0.25;

/// 2⁶⁴ over the golden ratio. The highest bits of its multiples are signs without
/// a pattern.
const SIGNS: u64 = 0x9E37_79B9_7F4A_7C15;

/// The weights of the nodes in the residual.
fn node_weights(local: &Local) -> impl Iterator<Item = f64> + '_ {
    (local.grid.weights.iter().zip(&local.grid.rate)).map(|(w, rate)| 2.0 * w / rate)
}

/// What noise of the forces does to the place of an orbit.
#[derive(Clone)]
pub(super) struct Push {
    /// Typical error of one component of a force in hartree/bohr.
    pub noise: f64,
    /// Step of the coefficients to one side.
    pub step: Vec<f64>,
    /// Step along the same direction that the forces at the orbit still ask for.
    /// A push that is larger than the typical one shows here.
    pub left: Vec<f64>,
}

impl Push {
    /// The largest change of `ln κ` that the push makes on the two sides, plus that
    /// of the step which the forces still ask for, and the products of both.
    /// `beside` calculates one side.
    pub fn error(
        &self,
        beside: &mut impl FnMut(&[f64], f64) -> Result<(f64, u64), SiError>,
    ) -> Result<(f64, u64), SiError> {
        let (pushed, products) = largest_change(&self.step, &SHARES, beside)?;
        let (left, more) = largest_change(&self.left, &[1.0], beside)?;
        Ok((pushed + left, products + more))
    }

    /// The refusal of a rate that a push changes by `error`, where `target` was
    /// asked for. A larger change than a factor `e` tells no size. The change
    /// falls at most with the square of the noise, so no more than `allowed` will do.
    pub fn refusal(&self, error: f64, target: f64) -> SiError {
        let error = error.min(1.0);
        SiError::ForceNoise {
            noise: self.noise,
            allowed: self.noise * (target / error).sqrt(),
            target: error,
        }
    }
}

/// The largest change of `ln κ` at the `shares` of `step` on both sides, and the
/// products it took. Where the determinant refuses a side the change has no size.
fn largest_change(
    step: &[f64],
    shares: &[f64],
    beside: &mut impl FnMut(&[f64], f64) -> Result<(f64, u64), SiError>,
) -> Result<(f64, u64), SiError> {
    let (mut largest, mut products) = (0.0_f64, 0);
    for share in shares.iter().flat_map(|share| [-share, *share]) {
        match beside(step, share) {
            Ok((change, more)) => {
                let change = if change.is_finite() {
                    change.abs()
                } else {
                    f64::INFINITY
                };
                largest = largest.max(change);
                products += more;
            }
            Err(SiError::Sector(_)) => largest = f64::INFINITY,
            Err(other) => return Err(other),
        }
    }
    Ok((largest, products))
}

impl<P: Pes> Machine<'_, '_, '_, P> {
    /// The push along the softest direction of the orbit at `point`, or `None`
    /// where the forces show no noise or it cannot matter for `tol` of `ln κ`.
    pub(super) fn pushed_by_noise(
        &mut self,
        point: &Point,
        local: &Local,
        tol: f64,
    ) -> Result<Option<Push>, SiError> {
        // More points show the noise of a path with a corner more clearly.
        let finest = self.linear.noise.finest.take();
        let found = finest.and_then(|forces| scatter(&forces, self.d()));
        let Some(noise) = found.or_else(|| scatter(&local.eval.gradient, self.d())) else {
            return Ok(None);
        };
        // The search has measured both sides of a soft motion already. The check
        // for a corner measures two sides too, but not along the softest direction.
        let measured = local.correction.as_ref();
        if self.carry || measured.is_some_and(|last| last.ahead.is_some() && !last.measure) {
            return Ok(None);
        }
        let k_count = point.k_count;
        let pre = self.saddle_precond(local, k_count)?;
        let soft = SOFT * self.omega_b.powi(2) * node_weights(local).sum::<f64>();
        let mut beside = local.clone();
        let mut softest = None;
        if let Some(model) = &local.curvature {
            let found = self.softest_direction(&beside, &pre, k_count)?;
            let error = self.model_error(model, local, k_count, &found.0)?;
            if found.1 - error > soft {
                return Ok(None);
            }
            softest = (error <= MODEL_ERROR * found.1).then_some(found);
        }
        let (mut direction, mut eigenvalue) = match softest {
            Some(found) => found,
            // The solves need many products, and whole Hessians answer all of them.
            None => {
                let molecule = matches!(
                    system_motion_for(self.pes, self.system)?,
                    spectral::ExternalMotion::Molecule { .. }
                );
                beside.curvature = Some(NodalCurvature::surface(
                    &mut *self.pes,
                    self.system.masses,
                    molecule,
                    &local.eval.path,
                    &local.eval.gradient,
                    &mut self.counter,
                )?);
                self.softest_direction(&beside, &pre, k_count)?
            }
        };
        let along = self.velocity_direction(point, local)?;
        if dot(&direction, &along).abs() > SHIFT * norm(&along) {
            beside.rigid.push(direction);
            (direction, eigenvalue) = self.softest_direction(&beside, &pre, k_count)?;
        }
        // The target of the search holds what noise does to a stiffer orbit.
        if eigenvalue > soft {
            return Ok(None);
        }
        // The residual is a sum over the nodes with these weights, and the
        // errors of the nodes are independent.
        let d = self.d();
        let along = chirp::grid_series(&direction, k_count, d, &local.grid, 0)?;
        let variance: f64 = (along.chunks_exact(d).zip(node_weights(local)))
            .map(|(u, weight)| {
                let size: f64 = (u.iter().zip(self.system.masses))
                    .map(|(u, mass)| u * u / mass)
                    .sum();
                weight.powi(2) * size
            })
            .sum();
        let push = MEASURED_PUSH * noise * variance.sqrt() / eigenvalue;
        let mut rest = mass_scaled(&local.eval.residual, self.system.masses);
        project(&mut rest, &local.rigid);
        let left = dot(&rest, &direction) / eigenvalue;
        let along =
            |length: f64| -> Vec<f64> { direction.iter().map(|value| length * value).collect() };
        let (step, left) = (along(push), along(left));
        let size =
            self.correction_norm(&step, 0.0, k_count) + self.correction_norm(&left, 0.0, k_count);
        if !size.is_finite() {
            return Err(SiError::runtime(
                "the push of the noise on the orbit was not finite",
            ));
        }
        Ok(
            (size * SOFTEST_ORBIT_FACTOR > ORBIT_ERROR_SHARE * tol).then(|| Push {
                noise,
                step: self.scaled(&step, k_count),
                left: self.scaled(&left, k_count),
            }),
        )
    }

    /// How far an eigenvalue like that of `direction` can be off with the Hessians
    /// of `model`, by one product of the surface at each node.
    ///
    /// The products are along signs without a pattern, so they show the size of the
    /// whole error, and the largest one of any node counts. Beside a corner
    /// interpolated Hessians can miss a vibration that is almost unstable, and
    /// `direction` is then another one, with little of its weight at the corner.
    fn model_error(
        &mut self,
        model: &NodalCurvature,
        local: &Local,
        k_count: usize,
        direction: &[f64],
    ) -> Result<f64, SiError> {
        let d = self.d();
        let masses = self.system.masses;
        let steps: Vec<f64> = (0..local.eval.path.len())
            .map(|at| {
                let sign = if (at as u64 + 1).wrapping_mul(SIGNS) >> 63 == 0 {
                    1.0
                } else {
                    -1.0
                };
                sign / masses[at % d].sqrt()
            })
            .collect();
        let nodes = || local.eval.path.chunks_exact(d).zip(steps.chunks_exact(d));
        self.pes
            .expect_products(&mut nodes().map(|(x, v)| (x.to_vec(), v.to_vec())));
        self.counter.hessian += local.grid.nodes() as u64;
        let along = chirp::grid_series(direction, k_count, d, &local.grid, 0)?;
        let (mut largest, mut size) = (0.0_f64, 0.0);
        for (t, ((x, v), weight)) in nodes().zip(node_weights(local)).enumerate() {
            let there = self.pes.product(x, v)?;
            if there.len() != d {
                return Err(SiError::value("directional product length"));
            }
            let apart: f64 = (there.iter().zip(model.product(t, v, masses)).zip(masses))
                .map(|((a, b), mass)| (a - b).powi(2) / mass)
                .sum();
            let u = &along[t * d..(t + 1) * d];
            size += weight * dot(u, u);
            largest = largest.max(apart.sqrt());
        }
        Ok(size * largest)
    }

    /// The unit vector of the Jacobian at `local` with the eigenvalue closest to
    /// zero, and the size of that eigenvalue. The directions in `local.rigid` are left out.
    fn softest_direction(
        &mut self,
        local: &Local,
        pre: &super::Precond,
        k_count: usize,
    ) -> Result<(Vec<f64>, f64), SiError> {
        // Every coordinate at every cosine, falling off as smooth paths do.
        let d = self.d();
        let mut direction: Vec<f64> = (0..k_count * d)
            .map(|at| {
                let k = (at / d + 1) as f64;
                (1.0 + 0.5 * (at as f64 * 2.399_963).sin()) / (k * k)
            })
            .collect();
        let mut stiffness = f64::INFINITY;
        for _ in 0..ITERATIONS {
            project(&mut direction, &local.rigid);
            super::keep_mirrored(&mut direction, self.linear.mirror.as_deref());
            let length = norm(&direction);
            direction.iter_mut().for_each(|value| *value /= length);
            self.solve_guess = None;
            let next = self.try_solve(local, pre, k_count, &direction, SOLVE)?;
            let before = stiffness;
            // The projection on `direction` cancels where it mixes eigenvalues of
            // both signs, and the length does not.
            stiffness = norm(&next).recip();
            direction = next;
            if before - stiffness <= SETTLED * stiffness {
                break;
            }
        }
        let length = norm(&direction);
        direction.iter_mut().for_each(|value| *value /= length);
        Ok((direction, stiffness))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_push_takes_the_larger_side() -> Result<(), SiError> {
        let push = Push {
            noise: 1e-8,
            step: vec![1.0],
        };
        let mut sides = |step: &[f64], sign: f64| Ok((sign * step[0] - 2.0, 5));
        assert_eq!(push.error(&mut sides)?, (3.0, 10));
        let mut lost = |_: &[f64], _: f64| Ok((f64::NAN, 5));
        assert_eq!(push.error(&mut lost)?.0, f64::INFINITY);
        let mut stops = |_: &[f64], _: f64| Err(SiError::value("the engine stopped"));
        assert!(push.error(&mut stops).is_err());
        Ok(())
    }

    #[test]
    fn a_refused_push_names_the_noise() {
        let push = Push {
            noise: 1e-8,
            step: vec![],
        };
        for (error, target) in [(0.25, 0.25), (f64::INFINITY, 1.0)] {
            match push.refusal(error, 1e-4) {
                SiError::ForceNoise {
                    noise,
                    allowed,
                    target: least,
                } => {
                    assert_eq!((noise, least), (1e-8, target));
                    assert!((allowed / noise * (target / 1e-4).sqrt() - 1.0).abs() < 1e-12);
                }
                other => panic!("{other}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push() -> Push {
        Push {
            noise: 1e-9,
            step: vec![1.0],
            left: vec![3.0],
        }
    }

    #[test]
    fn a_change_that_vanishes_at_the_whole_step_counts_from_the_way_to_it() {
        let mut calls = 0;
        let (error, products) = push()
            .error(&mut |step: &[f64], share: f64| {
                calls += 1;
                let at = share * step[0];
                let change = if step[0] == 3.0 { 0.5 } else { at * (1.0 - at) };
                Ok((change, 10))
            })
            .unwrap();
        // 2 at the whole step to the left, and the step that is left.
        assert_eq!(error, 2.5);
        assert_eq!((calls, products), (6, 60));

        let (error, _) = push()
            .error(&mut |step: &[f64], share: f64| {
                let whole = step[0] == 3.0 || share.abs() == 1.0;
                Ok((if whole { 0.0 } else { -0.25 }, 1))
            })
            .unwrap();
        assert_eq!(error, 0.25);
    }

    #[test]
    fn a_change_that_is_no_number_has_no_size() {
        let (error, _) = push().error(&mut |_, _| Ok((f64::NAN, 1))).unwrap();
        assert_eq!(error, f64::INFINITY);
    }
}
