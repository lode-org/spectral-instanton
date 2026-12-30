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
//! determinant at twice that distance on both sides. Forces without noise make
//! no call. [`scatter`] tells from the forces at hand which ones have it.

use super::force_points::SOFTEST_ORBIT_FACTOR;
use super::{dot, norm, system_motion_for, Local, Machine, Point, ORBIT_ERROR_SHARE, SOFT};
use crate::carried::NodalCurvature;
use crate::chirp;
use crate::error::SiError;
use crate::pes::Pes;
use crate::spectral;

/// Largest error of `ln κ` that a push may leave.
pub(super) const LARGEST_PUSH: f64 = 0.1;

/// Length of the measured step in typical pushes.
const MEASURED_PUSH: f64 = 2.0;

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

/// Orders of the two differences whose sizes are compared. Noise has the same size
/// in both, and a smooth path far less in the higher one.
const ORDERS: [usize; 2] = [6, 10];

/// Least share of the lower difference that the higher one has where it is noise.
const NOISE_STAYS: f64 = 0.1;

/// Fewest points that show noise.
const FEWEST: usize = 25;

/// Scatter over the largest force that is not taken for noise. The last cosines of
/// a path that ends just beyond a corner leave up to 5e-10 on model barriers.
const ROUNDING: f64 = 2e-9;

/// Median of the size of a normal variable, in standard deviations.
const MEDIAN: f64 = 0.6745;

/// Typical error of one component of the forces at evenly spaced points of a path,
/// or `None` where they are smooth but for a few places.
///
/// Noise is in the differences at every point. A corner of the curvature is in
/// those of the points next to it, which do not change the median. The last cosine
/// of a path is a ripple with a period of four points. The higher difference leaves
/// that period out, and a ripple beside it is weaker in one half of the path.
pub(super) fn scatter(forces: &[f64], d: usize) -> Option<f64> {
    if forces.len() < FEWEST * d {
        return None;
    }
    // The size of the difference at every point, a list for each component.
    let sizes = |order: usize, ripple: bool| -> Vec<Vec<f64>> {
        let mut weights = vec![1.0];
        let steps = std::iter::repeat_n(&[-1.0, 1.0][..], order);
        for step in steps.chain(ripple.then_some(&[1.0, 0.0, 1.0][..])) {
            weights = convolved(&weights, step);
        }
        let gain = norm(&weights);
        (0..d)
            .map(|a| {
                let along: Vec<f64> = forces.iter().skip(a).step_by(d).copied().collect();
                (along.windows(weights.len()))
                    .map(|part| dot(part, &weights).abs() / gain)
                    .collect()
            })
            .collect()
    };
    let level = |sizes: &mut dyn Iterator<Item = &[f64]>| {
        let sum: f64 = sizes.map(|part| median(part).powi(2)).sum();
        (sum / d as f64).sqrt() / MEDIAN
    };
    let low = level(&mut sizes(ORDERS[0], false).iter().map(Vec::as_slice));
    let high = sizes(ORDERS[1], true);
    let half = high.first()?.len() / 2;
    let first = level(&mut high.iter().map(|part| &part[..half]));
    let second = level(&mut high.iter().map(|part| &part[half..]));
    let found = level(&mut high.iter().map(Vec::as_slice));
    let largest = (forces.iter()).fold(0.0_f64, |most, value| most.max(value.abs()));
    (found > ROUNDING * largest && first.min(second) >= NOISE_STAYS * low).then_some(found)
}

fn convolved(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, a) in a.iter().enumerate() {
        for (j, b) in b.iter().enumerate() {
            out[i + j] += a * b;
        }
    }
    out
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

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
}

impl Push {
    /// The larger change of `ln κ` on the two sides, and the products it took.
    /// `beside` calculates one side. Where the determinant refuses a side the
    /// change has no size.
    pub fn error(
        &self,
        beside: &mut impl FnMut(&[f64], f64) -> Result<(f64, u64), SiError>,
    ) -> Result<(f64, u64), SiError> {
        let (mut error, mut products) = (0.0_f64, 0);
        for sign in [-1.0, 1.0] {
            match beside(&self.step, sign) {
                Ok((change, more)) => {
                    let change = if change.is_finite() {
                        change.abs()
                    } else {
                        f64::INFINITY
                    };
                    error = error.max(change);
                    products += more;
                }
                Err(SiError::Sector(_)) => error = f64::INFINITY,
                Err(other) => return Err(other),
            }
        }
        Ok((error, products))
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
        let step: Vec<f64> = direction.iter().map(|value| push * value).collect();
        let size = self.correction_norm(&step, 0.0, k_count);
        if !size.is_finite() {
            return Err(SiError::runtime(
                "the push of the noise on the orbit was not finite",
            ));
        }
        Ok(
            (size * SOFTEST_ORBIT_FACTOR > ORBIT_ERROR_SHARE * tol).then(|| Push {
                noise,
                step: self.scaled(&step, k_count),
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
            super::project(&mut direction, &local.rigid);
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

    /// Forces along half a period with a corner at `corner` and noise of `size`.
    fn forces(points: usize, corner: f64, size: f64) -> Vec<f64> {
        let mut state = 1_u64;
        (0..=points)
            .flat_map(|at| {
                let x = (std::f64::consts::PI * at as f64 / points as f64).cos();
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let noise = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                [
                    x * (-x * x).exp() + (x - corner).max(0.0) + size * noise,
                    0.0,
                ]
            })
            .collect()
    }

    #[test]
    fn a_corner_is_no_scatter_and_noise_is() {
        for points in [48, 96, 384] {
            for corner in [0.2, 0.7, 0.99, 0.999, 0.9999] {
                assert_eq!(
                    scatter(&forces(points, corner, 0.0), 2),
                    None,
                    "{points}, {corner}"
                );
                // Evenly drawn from an interval of this length, in one of two components.
                let typical = 1e-6 / 24_f64.sqrt();
                let found = scatter(&forces(points, corner, 1e-6), 2).expect("noise");
                assert!(
                    (found / typical - 1.0).abs() < 0.5,
                    "{points}, {corner}: {found:e}"
                );
            }
        }
    }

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
