//! Start of a path for the Newton iteration, from a search along its split.
//!
//! With the path relaxed at a fixed time `tau` on the reactant, the action is a function
//! `S(tau)` of one variable. The leading golden-rule instanton is its maximum, so the
//! slope `S'(tau)` falls through zero there. A slope at two times on either side of the
//! zero brackets it. The iteration of all variables together has no such guard: at low
//! temperature a small change of `tau` moves the soft coordinates by more than its trust
//! radius, and it creeps.
//!
//! Every step relaxes the path at one `tau` and moves `tau` by a Newton step with `S''`,
//! or to the middle of the bracket when that step leaves it or the steps shrink too
//! slowly.
//!
//! # The vertical transition
//!
//! At `tau = beta hbar` the path has no time on the product. It rests at the reactant
//! minimum, and the slope there is the energy between the surfaces at this geometry. The
//! sign of that energy tells the normal from the inverted regime of any pair of surfaces,
//! and with an energy of zero the instanton is this path. Nothing is singular there except
//! the coordinates of a panel without a length. The search therefore stops at `min_split`
//! on either side. The other end, `tau = 0`, is the same for the product.
//!
//! A zero close to such a time is not resolved. The path at a distance `w` from it, as a
//! part of `beta hbar`, stands for the instanton. Its action misses the maximum by at most
//! `2 S'' (w beta hbar)^2`, while the rounding error of the prefactor grows as `1 / w`. The
//! distance is therefore not `min_split` but the one where the action misses by [`REST`].
//! The search can come from a path up to half as far again from the stop. That one is kept
//! when the closer one does not relax, and its action misses by at most 1.6 times as much.
//!
//! In the inverted regime a stiff mode grows as `exp(omega |T|)` with the negative
//! duration `T` and a start that is too long is lost in its rounding error. The search
//! begins at the stop there, where every mode is well conditioned. On an anharmonic surface
//! it can come to another path on the long way from the stop, so a start that is known to be
//! close is taken as it is.
//!
//! # A split without a path
//!
//! A panel without a length is stiffer than the softest mode by `1 / (omega^2 beta hbar |T|)`.
//! For a soft bath this is beyond the precision of a number, and the linear system at the
//! stop is singular. The search then keeps ten times farther away from the stops. A start
//! that lies between the stop and the first split with a path is moved out in the same way.
//!
//! A step that is too long for a stiff mode can end where no path relaxes, or where the
//! action has no maximum in `tau`. The slope there can have either sign in the rounding
//! error of that mode, so it is not used. Such a split is an end of the bracket, and the
//! search goes back towards the last path that it had.

use ndarray::Array2;

use super::mesh::total_time_derivatives;
use super::newton::{
    find_stationary_path, ActionGradient, DiscreteAction, NewtonOptions, LARGEST_TOLERANCE,
};
use crate::error::{GoldenRefusal, SiError};

/// Largest step of `tau / (beta hbar)`.
const SPLIT_STEP: f64 = 0.45;
/// Newton step of `tau`, relative to the smaller of both times, where the search ends. The
/// iteration of all variables converges from there.
const SMALL_STEP: f64 = 1e-3;
/// Largest component of the gradient by the coordinates of a relaxed path.
const RELAXED: f64 = 1e-8;
const MAX_SPLITS: usize = 60;
/// Factor of the distance from the stops when the path there cannot be resolved.
const WIDEN: f64 = 10.0;
/// Largest difference of `S / hbar` between a path beside a stop and the maximum that it
/// stands for.
const REST: f64 = 2e-9;

/// The action at a fixed `tau`, with a decoupled last variable.
pub(super) struct FixedSplit<'a, A>(pub &'a mut A);

impl<A: DiscreteAction> DiscreteAction for FixedSplit<'_, A> {
    type Samples = A::Samples;

    fn period(&self) -> f64 {
        self.0.period()
    }

    fn hbar(&self) -> f64 {
        self.0.hbar()
    }

    fn sample(&mut self, z: &[f64]) -> Result<A::Samples, SiError> {
        self.0.sample(z)
    }

    fn gradient(&self, z: &[f64], samples: &A::Samples) -> ActionGradient {
        let mut state = self.0.gradient(z, samples);
        let last = state.gradient.len() - 1;
        state.gradient[last] = 0.0;
        state.tau_magnitude = 0.0;
        state
    }

    fn hessian(&mut self, z: &[f64], samples: &A::Samples) -> Result<Array2<f64>, SiError> {
        let mut hessian = self.0.hessian(z, samples)?;
        let last = hessian.nrows() - 1;
        let own = hessian[[0, 0]].abs() / self.0.period().powi(2);
        hessian.row_mut(last).fill(0.0);
        hessian.column_mut(last).fill(0.0);
        hessian[[last, last]] = own;
        Ok(hessian)
    }

    fn rigid_basis(&self, z: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        self.0.rigid_basis(z)
    }
}

/// Slope and curvature of `S / hbar` by `x = tau / (beta hbar)` with the path relaxed.
#[derive(Clone, Copy)]
struct Slope {
    slope: f64,
    curvature: f64,
    /// Largest gradient by the coordinates that counts as relaxed.
    tolerance: f64,
}

/// The stops `x = 0` and `x = 1`. The search does not come closer to them than `width`.
#[derive(Clone, Copy)]
struct Stops {
    width: f64,
}

impl Stops {
    /// `x` moved out of the intervals around the stops. In the inverted regime it is moved
    /// to the interval too, unless the path is `near` it.
    fn start(self, x: f64, near: bool) -> f64 {
        if x < 0.0 {
            (-self.width).min(if near { x } else { 0.0 })
        } else if x > 1.0 {
            (1.0 + self.width).max(if near { x } else { 1.0 })
        } else {
            x.clamp(self.width, 1.0 - self.width)
        }
    }

    /// Ends of the interval that lies on the way from `from` to `to`, the one that comes
    /// first and the one behind it.
    fn between(self, from: f64, to: f64) -> Option<(f64, f64)> {
        let ends = |stop: f64| {
            let side = self.width.copysign(from - stop);
            (stop + side, stop - side)
        };
        [0.0, 1.0]
            .into_iter()
            .filter(|stop| (to - ends(*stop).0) * (from - stop) < 0.0)
            .min_by(|a, b| (from - a).abs().total_cmp(&(from - b).abs()))
            .map(ends)
    }

    /// Wider intervals and their end on the side of `x`, where no path relaxes. While the
    /// search has no path, any `x` can be too close to its stop, and the new end is farther
    /// away than it. Later only an end of these intervals is moved, and only when the last
    /// path at `kept` is not between it and the stop.
    fn wider(self, x: f64, kept: Option<f64>) -> Option<(Self, f64)> {
        let stop = if x.abs() < (x - 1.0).abs() { 0.0 } else { 1.0 };
        let distance = (x - stop).abs();
        let mut width = WIDEN * self.width;
        if let Some(path) = kept {
            let closer = (0.0..1.0).contains(&((path - stop) / (x - stop)));
            if distance >= 1.5 * self.width || closer {
                return None;
            }
        } else {
            while width <= distance {
                width *= WIDEN;
            }
        }
        (width < SPLIT_STEP).then(|| (Self { width }, stop + width.copysign(x - stop)))
    }

    /// The split beside a stop that stands for a zero of the slope at `zero`, when `x` and
    /// the zero are both closer to the stop than it. `curvature` is that of the slope.
    fn rest(self, x: f64, zero: f64, curvature: f64) -> Option<f64> {
        let allowed = (REST / (2.0 * curvature.abs())).sqrt();
        let resolved = LARGEST_TOLERANCE / (2.0 * curvature.abs());
        let width = allowed.min(resolved).max(self.width);
        [0.0, 1.0]
            .into_iter()
            .find(|stop| (x - stop).abs() < 1.5 * width && (zero - stop).abs() <= width)
            .map(|stop| stop + width.copysign(x - stop))
    }
}

/// Distance from `x` to the closest stop.
fn shorter(x: f64) -> f64 {
    x.abs().min((1.0 - x).abs())
}

/// Bracket of the zero of the slope in `x`. The slope is positive below it.
#[derive(Clone, Copy)]
struct Bracket {
    low: f64,
    high: f64,
}

impl Bracket {
    fn contains(self, x: f64) -> bool {
        self.low < x && x < self.high
    }

    fn middle(self) -> Option<f64> {
        let middle = 0.5 * (self.low + self.high);
        middle.is_finite().then_some(middle)
    }

    /// Whether no split is left between the ends.
    fn is_closed(self) -> bool {
        let smallest = shorter(self.low).min(shorter(self.high));
        self.high - self.low <= SMALL_STEP * smallest
    }
}

/// Where the search has ended.
#[derive(Default)]
pub(super) struct SplitSearch {
    /// Largest gradient that a path at the end of the interval around a stop can have, when
    /// the zero of the slope lies in the interval and the path is the one at its end.
    pub at_stop: Option<f64>,
    /// Newton iterations of all relaxations.
    pub iterations: usize,
}

/// Move the path `z` close to the stationary one, from the split that it has. `near` is that
/// of [`LobattoGoldenOptions::near_seed`](super::LobattoGoldenOptions::near_seed).
pub(super) fn search_split<A: DiscreteAction>(
    action: &mut A,
    z: &mut [f64],
    near: bool,
    options: &NewtonOptions,
) -> Result<SplitSearch, SiError> {
    let period = action.period();
    let mut stops = Stops {
        width: options.min_split + 4.0 * f64::EPSILON,
    };
    let last = z.len() - 1;
    let mut x = stops.start(z[last] / period, near);
    let mut bracket = Bracket {
        low: f64::NEG_INFINITY,
        high: f64::INFINITY,
    };
    let mut iterations = 0;
    let mut slope = f64::NAN;
    // The last two steps, for the test of the shrinking.
    let mut steps = [f64::INFINITY; 2];
    // The last relaxed path and its split, or the path of the start.
    let mut kept = (None::<f64>, z.to_vec());
    for _ in 0..MAX_SPLITS {
        z[last] = x * period;
        let relaxed = match relaxed_slope(action, z, options, &mut iterations)? {
            Ok(relaxed) => relaxed,
            Err(refusal) => {
                if let Some(label) = options.trace {
                    eprintln!("[{label}] split tau/B={x:.10} has no path: {refusal}");
                }
                z.copy_from_slice(&kept.1);
                steps = [f64::INFINITY; 2];
                if let Some((wider, end)) = stops.wider(x, kept.0) {
                    (stops, x) = (wider, end);
                    continue;
                }
                let Some(from) = kept.0 else {
                    return Err(refusal);
                };
                if x > from {
                    bracket.high = x;
                } else {
                    bracket.low = x;
                }
                if bracket.is_closed() || stops.between(from, x).is_some() {
                    return Err(refusal);
                }
                x = 0.5 * (from + x);
                continue;
            }
        };
        kept = (Some(x), z.to_vec());
        slope = relaxed.slope;
        if let Some(label) = options.trace {
            eprintln!(
                "[{label}] split tau/B={x:.10} slope={slope:+.3e} curvature={:.3e}",
                relaxed.curvature
            );
        }
        if slope > 0.0 {
            bracket.low = x;
        } else {
            bracket.high = x;
        }
        let step = -slope / relaxed.curvature;
        if let Some(rest) = stops.rest(x, x + step, relaxed.curvature) {
            z[last] = rest * period;
            let (at, relaxed) = match relaxed_slope(action, z, options, &mut iterations)? {
                Ok(there) => (rest, there),
                Err(_) if shorter(x) > shorter(rest) => {
                    z.copy_from_slice(&kept.1);
                    (x, relaxed)
                }
                Err(refusal) => return Err(refusal),
            };
            let resolution = 2.0 * shorter(at) * relaxed.curvature.abs();
            return Ok(SplitSearch {
                at_stop: Some(relaxed.tolerance.max(resolution)),
                iterations,
            });
        }
        let crossed = stops.between(x, x + step);
        if step.abs() <= SMALL_STEP * shorter(x) && crossed.is_none() {
            return Ok(SplitSearch {
                at_stop: None,
                iterations,
            });
        }
        if bracket.is_closed() {
            break;
        }
        let mut next = x + step.clamp(-SPLIT_STEP, SPLIT_STEP);
        if step.abs() > 0.5 * steps[0].abs() || !bracket.contains(next) {
            next = bracket.middle().unwrap_or(next);
        }
        steps = [steps[1], next - x];
        if let Some((near, far)) = stops.between(x, next) {
            steps = [f64::INFINITY; 2];
            next = if x != near {
                near
            } else if !bracket.contains(far) {
                break;
            } else {
                far
            };
        }
        x = next;
    }
    Err(SiError::golden(GoldenRefusal::StationaryTau {
        residual: slope.abs(),
        tolerance: options.tolerance,
        iterations,
    }))
}

/// Relax `z` at its `tau`, and count the Newton steps in `iterations`. The inner error is
/// that of a split without a path or a maximum, and the outer one that of a surface.
fn relaxed_slope<A: DiscreteAction>(
    action: &mut A,
    z: &mut [f64],
    options: &NewtonOptions,
    iterations: &mut usize,
) -> Result<Result<Slope, SiError>, SiError> {
    let relax = NewtonOptions {
        tolerance: options.tolerance.max(RELAXED),
        whole_steps: true,
        ..*options
    };
    let path = find_stationary_path(&mut FixedSplit(action), z, None, &relax)?;
    *iterations += path.iterations;
    if !path.converged() {
        return Ok(Err(path.refusal()));
    }
    let scale = action.period() / action.hbar();
    let state = action.gradient(z, &path.samples);
    let hessian = action.hessian(z, &path.samples)?;
    let rigid = action.rigid_basis(z)?;
    let derivatives = total_time_derivatives(&state.gradient, &hessian, rigid.as_ref());
    Ok(derivatives.map(|[slope, curvature]| Slope {
        slope: slope * scale,
        curvature: curvature * scale * action.period(),
        tolerance: path.tolerance,
    }))
}
