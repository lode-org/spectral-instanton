//! The integral over the times on the bridge for three quadratic surfaces around one point.
//!
//! The propagator of each surface is a Gaussian, so the integral over all points of the closed
//! path has a closed form. It is finite for flat directions, and for those that curve down as long
//! as the time is short.

use std::f64::consts::PI;

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use super::{over_bridge_times, BridgeTimes, Integral};
use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::Local;
use crate::spin_boson::log_vibrational_partition;

/// `(w T / 2)^2` below which the propagator is a series in it.
const FLAT: f64 = 1e-4;
/// `w T / 2` above which its hyperbolic functions are exponentials.
const LONG: f64 = 150.0;
/// Starts for the time on the second surface of a path, over `beta`.
const STARTS: [f64; 7] = [0.5, 0.3, 0.7, 0.15, 0.85, 0.05, 0.95];
/// Nodes over the total time on the bridge, and over the difference of its two parts.
const NODES: [usize; 2] = [16, 4];
const DESCENT_STEPS: usize = 60;
/// Step of the differences by the time over the shorter one of the two, and the last step of the
/// search over all of the time.
const STEP: f64 = 1e-3;
const SETTLED: f64 = 1e-6;
/// Largest difference of the energies of the two states along the path of a step, over the thermal
/// energy.
const STATIONARY: f64 = 0.1;
/// Part of the whole time from its ends where the search has only found the end.
const END: f64 = 1e-4;
/// Starts for the negative time of an inverted step, over `beta`, and the step of the differences
/// by it, over itself.
const INVERTED_STARTS: [f64; 5] = [0.05, 0.2, 0.01, 0.6, 1.2];
const INVERTED_STEP: f64 = 1e-2;

/// A surface along the directions of its own curvatures.
struct Principal {
    energy: f64,
    slopes: Vec<f64>,
    curvatures: Vec<f64>,
    /// Row-major with the directions in its columns.
    axes: Vec<f64>,
}

/// The exponent `-(x A x + y A y) / 2 - x B y - v (x + y) - constant` of a propagator, and
/// `ln` of its prefactor without the powers of `2 pi`.
struct Gaussian {
    own: Vec<f64>,
    between: Vec<f64>,
    pull: Vec<f64>,
    constant: f64,
    log_prefactor: f64,
}

impl Principal {
    fn new(surface: &Local) -> Result<Self, SiError> {
        let d = surface.gradient.len();
        let (curvatures, axes) = linalg::eigh(&surface.hessian, d)?;
        let column = |k: usize| axes.iter().skip(k).step_by(d).copied().collect::<Vec<_>>();
        Ok(Self {
            energy: surface.energy,
            slopes: (0..d)
                .map(|k| exact_dot_f64(&column(k), &surface.gradient))
                .collect(),
            curvatures,
            axes,
        })
    }

    /// `None` where a direction that curves down has turned by half of a period.
    fn propagator(&self, time: f64) -> Option<Gaussian> {
        let d = self.slopes.len();
        let mut diagonal = vec![0.0; d];
        let mut spring = vec![0.0; d];
        let mut pulls = vec![0.0; d];
        let mut constant = self.energy * time;
        let mut log_prefactor = 0.0;
        for k in 0..d {
            let (curvature, slope) = (self.curvatures[k], self.slopes[k]);
            let y = 0.25 * curvature * time * time;
            let root = y.abs().sqrt();
            // tanh(u) / u and sinh(2 u) / (2 u) with u = w T / 2.
            let (tangent, sine) = if y.abs() < FLAT {
                (1.0 - y / 3.0 + 2.0 * y * y / 15.0, 1.0 + 2.0 * y / 3.0)
            } else if y > 0.0 {
                let long = 2.0 * root.min(LONG);
                (
                    rgsafemath_core::tanh_certified(root) / root,
                    rgsafemath_core::sinh_certified(long) / (2.0 * root),
                )
            } else if root < 0.5 * PI {
                (
                    rgsafemath_core::tan_certified(root) / root,
                    rgsafemath_core::sin_certified(2.0 * root) / (2.0 * root),
                )
            } else {
                return None;
            };
            if sine <= 0.0 {
                return None;
            }
            let pull = 0.5 * time * tangent;
            let gain = if y.abs() < FLAT {
                time.powi(3) / 24.0 * (1.0 - 0.4 * y)
            } else {
                (0.5 * time - pull) / curvature
            };
            spring[k] = 1.0 / (time * sine);
            diagonal[k] = spring[k] + curvature * pull;
            pulls[k] = pull * slope;
            constant -= gain * slope * slope;
            log_prefactor -= 0.5
                * if root > LONG {
                    2.0 * root - ln_certified(2.0 * curvature.sqrt())
                } else {
                    ln_certified(time.abs() * sine)
                };
        }
        let turned = |values: &[f64]| -> Vec<f64> {
            (0..d * d)
                .map(|cell| {
                    let rows = [cell / d, cell % d].map(|row| &self.axes[row * d..(row + 1) * d]);
                    let parts = (0..d).map(|k| rows[0][k] * values[k] * rows[1][k]);
                    parts.sum()
                })
                .collect()
        };
        Some(Gaussian {
            own: turned(&diagonal),
            between: turned(&spring).iter().map(|value| -value).collect(),
            pull: (self.axes.chunks_exact(d))
                .map(|row| exact_dot_f64(row, &pulls))
                .collect(),
            constant,
            log_prefactor,
        })
    }
}

/// `ln` of the integral over all points of a closed path with these times on the surfaces.
/// `None` where it is infinite.
fn log_trace(pieces: &[(&Principal, f64)]) -> Option<f64> {
    let d = pieces.first()?.0.slopes.len();
    let size = pieces.len() * d;
    let mut matrix = vec![0.0; size * size];
    let mut pull = vec![0.0; size];
    let mut logs = Vec::with_capacity(2 * pieces.len() + 2);
    for (k, (surface, time)) in pieces.iter().enumerate() {
        let own = surface.propagator(*time)?;
        let [here, next] = [k * d, (k + 1) % pieces.len() * d];
        for i in 0..d {
            for j in 0..d {
                let cell = i * d + j;
                matrix[(here + i) * size + here + j] += own.own[cell];
                matrix[(next + i) * size + next + j] += own.own[cell];
                matrix[(here + i) * size + next + j] += own.between[cell];
                matrix[(next + j) * size + here + i] += own.between[cell];
            }
            pull[here + i] += own.pull[i];
            pull[next + i] += own.pull[i];
        }
        logs.extend([own.log_prefactor, -own.constant]);
    }
    let factor = linalg::factor_spd(&matrix, size).ok()?;
    let shift = linalg::solve_spd(&factor, &pull).ok()?;
    logs.extend([-0.5 * factor.log_det(), 0.5 * exact_dot_f64(&pull, &shift)]);
    Some(exact_sum_f64(&logs))
}

/// The same between two surfaces, with the place where the state changes. One of the two times may
/// be negative. Both changes of the state are then further apart along the imaginary axis of the
/// coordinates and not along the real one, and the integral over their distance has the other sign
/// in its exponent.
fn between_two(surfaces: [&Principal; 2], times: [f64; 2]) -> Option<(f64, Hop)> {
    let d = surfaces[0].slopes.len();
    let [first, second] = [0, 1].map(|k| surfaces[k].propagator(times[k]));
    let pieces = [first?, second?];
    let inverted = if times[0].min(times[1]) < 0.0 {
        -1.0
    } else {
        1.0
    };
    // Along the mean of both places and along their distance, which do not mix.
    let along = |sign: f64, of_all: f64| -> Option<linalg::SpdFactor> {
        let cells = |k: usize| -> f64 {
            let parts = pieces.each_ref();
            let [a, b] = parts.map(|piece| piece.own[k] + sign * piece.between[k]);
            of_all * (a + b)
        };
        let matrix: Vec<f64> = (0..d * d).map(cells).collect();
        linalg::factor_spd(&matrix, d).ok()
    };
    let (mean, distance) = (along(1.0, 1.0)?, along(-1.0, inverted)?);
    let pull: Vec<f64> = (pieces[0].pull.iter().zip(&pieces[1].pull))
        .map(|(a, b)| a + b)
        .collect();
    let shift = linalg::solve_spd(&mean, &pull).ok()?;
    let mut spread = Vec::with_capacity(d * d);
    for k in 0..d {
        let mut unit = vec![0.0; d];
        unit[k] = 1.0;
        let [a, b] = [&mean, &distance].map(|factor| linalg::solve_spd(factor, &unit).ok());
        spread.extend(a?.iter().zip(&b?).map(|(a, b)| 0.5 * (a + b)));
    }
    let log = exact_sum_f64(&[
        pieces[0].log_prefactor,
        pieces[1].log_prefactor,
        -pieces[0].constant,
        -pieces[1].constant,
        -0.5 * mean.log_det(),
        -0.5 * distance.log_det(),
        exact_dot_f64(&pull, &shift),
    ]);
    let hop = Hop {
        mean: shift.iter().map(|shift| -shift).collect(),
        spread,
        time: times[1],
    };
    log.is_finite().then_some((log, hop))
}

/// `ln` of the integral of `exp(value)` over the real time by steepest descent, and the place on
/// the axis of the imaginary one where `value` is smallest, from `start` on.
fn over_real_time(value: impl Fn(f64) -> Option<f64>, end: f64, start: f64) -> Option<(f64, f64)> {
    let mut place = start;
    for _ in 0..DESCENT_STEPS {
        let h = STEP * place.min(end - place);
        let [before, here, after] = [value(place - h)?, value(place)?, value(place + h)?];
        let slope = (after - before) / (2.0 * h);
        let curvature = (after + before - 2.0 * here) / (h * h);
        if !(curvature > 0.0) {
            return None;
        }
        let step = (-slope / curvature).clamp(-0.5 * place, 0.5 * (end - place));
        if step.abs() < SETTLED * end {
            let width = 0.5 * ln_certified(2.0 * PI / curvature);
            return Some((here + width - 0.5 * slope * slope / curvature, place));
        }
        place += step;
    }
    None
}

/// `ln(k Z)` of the golden rule between two quadratic surfaces at a coupling of 1, and the time
/// on the second one, from each start. The path that starts from `near` comes first.
fn between<'a>(
    [first, second]: [&'a Principal; 2],
    beta: f64,
    near: Option<f64>,
) -> impl Iterator<Item = (f64, f64)> + 'a {
    let value = move |time: f64| log_trace(&[(first, beta - time), (second, time)]);
    let starts = near.into_iter().chain(STARTS.map(|share| share * beta));
    let inside = starts.filter(move |time| *time > 0.0 && *time < beta);
    inside.filter_map(move |start| over_real_time(value, beta, start))
}

/// The same for an inverted step, whose two surfaces slope the same way at their crossing. The
/// integral is smallest where the time on one of them is negative.
fn inverted(states: [&Principal; 2], beta: f64) -> Option<QuadraticStep> {
    [0, 1].into_iter().find_map(|negative| {
        let times = |past: f64| {
            let mut times = [beta + past; 2];
            times[negative] = -past;
            times
        };
        let value = |past: f64| Some(between_two(states, times(past))?.0);
        let found = |start: &f64| {
            let mut past = start * beta;
            for _ in 0..DESCENT_STEPS {
                let h = INVERTED_STEP * past;
                let [before, here, after] = [value(past - h)?, value(past)?, value(past + h)?];
                let slope = (after - before) / (2.0 * h);
                let curvature = (after + before - 2.0 * here) / (h * h);
                if !(curvature > 0.0) {
                    return None;
                }
                let step = (-slope / curvature).clamp(-0.5 * past, past);
                if past < END * beta {
                    return None;
                }
                if step.abs() < SETTLED * past.max(beta) {
                    return Some(QuadraticStep {
                        log: here + 0.5 * ln_certified(2.0 * PI / curvature),
                        time: times(past)[1],
                    });
                }
                past += step;
            }
            None
        };
        INVERTED_STARTS.iter().find_map(found)
    })
}

/// Three quadratic surfaces in mass-weighted coordinates.
struct Surfaces {
    reactant: Principal,
    bridge: Principal,
    product: Principal,
    beta: f64,
}

impl BridgeTimes for Surfaces {
    /// Time on the product.
    type Start = f64;

    fn log_weight(&mut self, s: f64, r: f64, from: &f64) -> Option<(f64, f64)> {
        let left = self.beta - s;
        let value = |time: f64| {
            log_trace(&[
                (&self.reactant, left - time),
                (&self.bridge, 0.5 * s * (1.0 + r)),
                (&self.product, time),
                (&self.bridge, 0.5 * s * (1.0 - r)),
            ])
        };
        over_real_time(value, left, from.min(0.9 * left))
    }
}

/// What the bridge does to the rate at a crossing point.
pub(crate) struct AtCrossing {
    /// The rate through the bridge over that of a direct coupling of 1, for couplings of 1.
    pub factor: Option<Integral<f64>>,
    /// The first and the second step, where they have a path. Only the second one may be inverted.
    pub steps: [Option<QuadraticStep>; 2],
}

/// A step between two quadratic surfaces.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuadraticStep {
    /// `ln(k Z)` at a coupling of 1.
    pub log: f64,
    /// Time of its path on the second surface.
    pub time: f64,
}

/// Rates between the quadratic surfaces of the reactant, the bridge and the product.
/// `product_time` is where the path without the bridge is searched for.
pub(crate) fn at_crossing(
    surfaces: [&Local; 3],
    beta: f64,
    product_time: Option<f64>,
) -> Result<AtCrossing, SiError> {
    let gap = surfaces[1].energy - surfaces[0].energy;
    let mut principal = Surfaces {
        reactant: Principal::new(surfaces[0])?,
        bridge: Principal::new(surfaces[1])?,
        product: Principal::new(surfaces[2])?,
        beta,
    };
    let Surfaces {
        reactant,
        bridge,
        product,
        ..
    } = &principal;
    let first = with_path([reactant, bridge], beta);
    let second = with_path([bridge, product], beta).or_else(|| inverted([bridge, product], beta));
    let direct = between([reactant, product], beta, product_time).next();
    let factor = direct.and_then(|direct| {
        let mut found = over_bridge_times(&mut principal, beta, gap, NODES, direct).ok()?;
        found.log -= direct.0;
        Some(found)
    });
    Ok(AtCrossing {
        factor,
        steps: [first, second],
    })
}

/// Without a time where the path is stationary, the search can stop close to one of the ends, where
/// the curvature is only noise.
fn with_path(states: [&Principal; 2], beta: f64) -> Option<QuadraticStep> {
    let value = |time: f64| log_trace(&[(states[0], beta - time), (states[1], time)]);
    let stationary = |time: f64| {
        let from_end = time.min(beta - time);
        let h = STEP * from_end;
        from_end > END * beta
            && (value(time + h).zip(value(time - h)))
                .is_some_and(|(after, before)| beta * (after - before).abs() < STATIONARY * 2.0 * h)
    };
    let mut found = between(states, beta, None);
    let (log, time) = found.find(|(_, time)| stationary(*time))?;
    Some(QuadraticStep { log, time })
}

/// The step between two surfaces that are quadratic around its own hop, inverted or not.
pub(crate) fn step_between(states: [&Local; 2], beta: f64) -> Option<QuadraticStep> {
    let [first, second] = states.map(|state| Principal::new(state).ok());
    let states = [&first?, &second?];
    with_path(states, beta).or_else(|| inverted(states, beta))
}

/// The inverted step between two surfaces that are quadratic around its own hop.
pub(crate) fn inverted_between(states: [&Local; 2], beta: f64) -> Option<QuadraticStep> {
    let [first, second] = states.map(|state| Principal::new(state).ok());
    inverted([&first?, &second?], beta)
}

/// Where the paths between two surfaces change the state.
#[derive(Debug, Clone)]
pub(crate) struct Hop {
    pub mean: Vec<f64>,
    /// Row-major covariance of the place, thermal and of the zero-point motion.
    pub spread: Vec<f64>,
    /// Time of the paths on the second surface.
    pub time: f64,
}

/// The hop of the paths that are on the second surface for this time.
pub(crate) fn hop_between(surfaces: [&Local; 2], beta: f64, time: f64) -> Option<Hop> {
    let [first, second] = surfaces.map(|surface| Principal::new(surface).ok());
    Some(between_two([&first?, &second?], [beta - time, time])?.1)
}

/// The paths from this hop back to it after a time on one surface, halfway. They go to infinity
/// where a direction that curves down has turned by half of a period, and there is `None` then.
pub(crate) fn halfway(surface: &Local, hop: &Hop, time: f64) -> Option<Hop> {
    let own = Principal::new(surface).ok()?;
    let d = own.slopes.len();
    // What is left there of the distance at the hop, the pull of the slope, and the spread of
    // paths with the same ends.
    let parts = |k: usize| -> Option<(f64, f64, f64)> {
        let curvature = own.curvatures[k];
        let y = 0.25 * curvature * time * time;
        let root = y.abs().sqrt();
        let (left, tangent) = if y.abs() < FLAT {
            (1.0 - 0.5 * y, 1.0 - y / 3.0)
        } else if y > 0.0 {
            (
                1.0 / rgsafemath_core::cosh_certified(root.min(LONG)),
                rgsafemath_core::tanh_certified(root) / root,
            )
        } else if root < 0.5 * PI {
            (
                1.0 / rgsafemath_core::cos_certified(root),
                rgsafemath_core::tan_certified(root) / root,
            )
        } else {
            return None;
        };
        let pull = if y.abs() < FLAT {
            0.125 * time * time
        } else {
            (1.0 - left) / curvature
        };
        Some((left, pull * own.slopes[k], 0.25 * time.abs() * tangent))
    };
    let parts: Vec<_> = (0..d).map(parts).collect::<Option<_>>()?;
    let turned = |value: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..d * d)
            .map(|cell| {
                let axis = |row: usize, k: usize| own.axes[row * d + k];
                let one = |k: usize| axis(cell / d, k) * value(k) * axis(cell % d, k);
                (0..d).map(one).sum()
            })
            .collect()
    };
    let left = turned(&|k| parts[k].0);
    let paths = turned(&|k| parts[k].2);
    let row = |matrix: &[f64], i: usize| matrix[i * d..(i + 1) * d].to_vec();
    let mean = (0..d)
        .map(|i| {
            let pulled = (0..d).map(|k| own.axes[i * d + k] * parts[k].1);
            exact_dot_f64(&row(&left, i), &hop.mean) - pulled.sum::<f64>()
        })
        .collect();
    let kept: Vec<Vec<f64>> = (0..d)
        .map(|j| {
            (0..d)
                .map(|i| exact_dot_f64(&row(&hop.spread, i), &row(&left, j)))
                .collect()
        })
        .collect();
    let spread = (0..d * d)
        .map(|cell| paths[cell] + exact_dot_f64(&row(&left, cell / d), &kept[cell % d]))
        .collect();
    Some(Hop { mean, spread, time })
}

/// `ln(k Z)` at a coupling of 1, as from `between`, for a first step without a path. It is the
/// golden rule `2 pi D^2 beta Z_B`: the levels of a bridge with a minimum, populated as in
/// equilibrium, each with one level of the reactant within the thermal energy.
pub(crate) fn log_step_from_levels(bridge: &Local, beta: f64) -> Option<f64> {
    let d = bridge.gradient.len();
    let curvatures = linalg::eigvalsh_values(&bridge.hessian, d).ok()?;
    if !curvatures.iter().all(|curvature| *curvature > 0.0) {
        return None;
    }
    let frequencies: Vec<f64> = curvatures
        .iter()
        .map(|curvature| curvature.sqrt())
        .collect();
    let shift = linalg::solve(&bridge.hessian, d, &bridge.gradient).ok()?;
    let lowest = bridge.energy - 0.5 * exact_dot_f64(&bridge.gradient, &shift)
        + 0.5 * exact_sum_f64(&frequencies);
    Some(
        ln_certified(2.0 * PI * beta) - beta * lowest
            + log_vibrational_partition(&frequencies, beta),
    )
}

/// `ln(exp(a) + exp(b))`.
pub(crate) fn log_add(a: f64, b: f64) -> f64 {
    let (more, less) = (a.max(b), a.min(b));
    more + ln_certified(1.0 + exp_certified(less - more))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge_state::End;

    const BETA: f64 = 1200.0;

    fn local(energy: f64, gradient: [f64; 2], hessian: [f64; 4]) -> Local {
        Local {
            energy,
            gradient: gradient.to_vec(),
            hessian: hessian.to_vec(),
        }
    }

    /// A reactant, a bridge above it with other vibrations, and a product, at their crossing.
    fn surfaces(gap: f64) -> [Local; 3] {
        [
            local(0.02, [9e-4, 0.0], [2.5e-5, 0.0, 0.0, 9e-6]),
            local(0.02 + gap, [2e-4, 1e-4], [2.0e-5, 1e-6, 1e-6, 1.1e-5]),
            local(0.02, [-6e-4, 1e-4], [0.0, 0.0, 0.0, 8e-6]),
        ]
    }

    #[test]
    fn a_closed_path_on_one_surface_has_its_partition_function() {
        let [reactant, ..] = surfaces(0.0);
        let one = Principal::new(&reactant).unwrap();
        let found = log_trace(&[(&one, 0.3 * BETA), (&one, 0.5 * BETA), (&one, 0.2 * BETA)]);
        let lowest = 0.02 - 0.5 * 9e-4 * 9e-4 / 2.5e-5;
        let frequencies = [2.5e-5_f64.sqrt(), 9e-6_f64.sqrt()];
        let expected = log_vibrational_partition(&frequencies, BETA)
            - BETA * (lowest + 0.5 * (frequencies[0] + frequencies[1]));
        assert!(
            (found.unwrap() - expected).abs() < 1e-9,
            "{found:?} {expected}"
        );
    }

    #[test]
    fn the_first_step_changes_the_state_at_the_crossing() {
        // Equal curvatures, so that all paths of the step change the state at the same place
        // along the first coordinate, and as in equilibrium along the second one.
        let hessian = [2.5e-5, 0.0, 0.0, 9e-6];
        let reactant = local(0.02, [9e-4, 0.0], hessian);
        let bridge = local(0.026, [-3e-4, 0.0], hessian);
        let found = at_crossing([&reactant, &bridge, &reactant], BETA, None).unwrap();
        let time = found.steps[0].unwrap().time;
        let hop = hop_between([&reactant, &bridge], BETA, time).unwrap();
        let mean = &hop.mean;
        assert!(
            (mean[0] - 5.0).abs() < 1e-4 && mean[1].abs() < 1e-9,
            "{mean:?}"
        );
        let frequency = 9e-6_f64.sqrt();
        let width = 0.5 / (frequency * (0.5 * BETA * frequency).tanh());
        assert!(
            (hop.spread[3] / width - 1.0).abs() < 1e-9,
            "{:?}",
            hop.spread
        );
    }

    #[test]
    fn a_first_step_without_a_stationary_time_has_no_path() {
        // The bridge is half as stiff and above the reactant, which it meets in the spread only.
        let reactant = local(0.0, [0.0, 0.0], [2e-5, 0.0, 0.0, 2e-5]);
        let bridge = |above: f64| local(above, [0.0, 0.0], [1e-5, 0.0, 0.0, 1e-5]);
        for (above, met) in [(1.4e-3, true), (5e-3, false)] {
            let found = at_crossing([&reactant, &bridge(above), &reactant], BETA, None).unwrap();
            assert_eq!(found.steps[0].is_some(), met);
        }
    }

    #[test]
    fn the_end_of_the_times_is_no_path() {
        let one = |energy: f64, slope: f64, curvature: f64| Local {
            energy,
            gradient: vec![slope],
            hessian: vec![curvature],
        };
        // The search over the times stops at 1199.989 with a rate that is 200 times too low, and the
        // path of this step is past their end.
        let states = [
            one(0.0, -5.703_427e-4, 3.599_975e-5),
            one(1.866_940e-3, -8.875_983e-4, 5.607_680e-5),
        ];
        let step = step_between(states.each_ref(), BETA).unwrap();
        assert!((step.time - 1228.5).abs() < 0.5, "{step:?}");
        // Here it stops at 0.086, and there is no path past the end either.
        let states = [
            one(0.0, 4.102_902e-5, 1.183_380e-5),
            one(3.406_461e-3, 6.768_630e-4, -2.916_336e-6),
        ];
        assert!(step_between(states.each_ref(), BETA).is_none());
    }

    #[test]
    fn an_inverted_second_step_has_the_rate_of_harmonic_states() {
        // With equal curvatures the trace over the levels of both states is known at any time,
        // also at a negative one.
        let hessian = [2.5e-5, 0.0, 0.0, 9e-6];
        let frequencies = [5e-3, 3e-3];
        let state = |slope: f64| local(0.02, [slope, 0.0], hessian);
        for (slopes, on_product) in [([5e-4, 9e-4], true), ([9e-4, 5e-4], false)] {
            let [bridge, product] = slopes.map(state);
            let found = at_crossing([&bridge, &bridge, &product], BETA, None).unwrap();
            let step = found.steps[1].unwrap();

            let bottom = |slope: f64| 0.02 - 0.5 * slope * slope / hessian[0];
            let w = frequencies[0];
            let distance = (slopes[0] - slopes[1]) / hessian[0];
            let quanta = 0.5 * w * distance * distance;
            let mean = 1.0 / (BETA * w).exp_m1();
            let gap = bottom(slopes[1]) - bottom(slopes[0]);
            let log = |t: f64| {
                let (lost, won) = ((-w * t).exp_m1(), (w * t).exp_m1());
                -t * gap + quanta * ((mean + 1.0) * lost + mean * won)
            };
            let t = step.time;
            assert_eq!((t < 0.0, t > BETA), (on_product, !on_product), "{t}");
            let h = 0.5;
            let slope = (log(t + h) - log(t - h)) / (2.0 * h);
            let curvature = (log(t + h) + log(t - h) - 2.0 * log(t)) / (h * h);
            assert!((slope / curvature).abs() < 1.0, "{t} {slope} {curvature}");
            let partition = log_vibrational_partition(&frequencies, BETA)
                - BETA * (bottom(slopes[0]) + 0.5 * (frequencies[0] + frequencies[1]));
            let expected = partition + log(t) + 0.5 * (2.0 * PI / curvature).ln();
            assert!(
                (step.log - expected).abs() < 1e-3,
                "{} {expected}",
                step.log
            );
            // The states change where they cross, as in a step that is not inverted.
            let hop = hop_between([&bridge, &product], BETA, t).unwrap();
            assert!(hop.mean.iter().all(|x| x.abs() < 1e-2), "{:?}", hop.mean);
        }
    }

    #[test]
    fn a_path_is_halfway_farther_from_a_maximum_until_it_has_none() {
        let surface = local(0.0, [9e-4, 0.0], [-2.5e-5, 0.0, 0.0, 1e-5]);
        let hop = Hop {
            mean: vec![4.0, 0.0],
            spread: vec![7.0, 0.0, 0.0, 3.0],
            time: 0.0,
        };
        // Up to a right angle of half the path, which is at 628.3.
        for time in [300.0_f64, 590.0, 610.0, 627.0, -627.0] {
            let found = halfway(&surface, &hop, time).unwrap();
            let angle = 2.5e-3 * time.abs();
            let (maximum, more) = (36.0, 1.0 / angle.cos());
            let expected = maximum + (4.0 - maximum) * more;
            assert!((found.mean[0] / expected - 1.0).abs() < 1e-9, "{time}");
            let expected = 7.0 * more * more + angle.tan() / (2.0 * 5e-3);
            assert!((found.spread[0] / expected - 1.0).abs() < 1e-9, "{time}");
        }
        for time in [629.0, -629.0, 2000.0] {
            assert!(halfway(&surface, &hop, time).is_none(), "{time}");
        }
    }

    #[test]
    fn a_path_is_halfway_nearer_to_the_minimum() {
        let surface = local(0.0, [9e-4, 2e-4], [2.5e-5, 0.0, 0.0, 0.0]);
        let hop = Hop {
            mean: vec![4.0, 1.0],
            spread: vec![7.0, 0.0, 0.0, 3.0],
            time: 0.0,
        };
        for time in [600.0, -600.0] {
            let found = halfway(&surface, &hop, time).unwrap();
            // Around the minimum of the first coordinate, and falling along the second one.
            let (minimum, left) = (-36.0, 1.0 / 1.5_f64.cosh());
            let expected = [minimum + (4.0 - minimum) * left, 1.0 - 2e-4 * 600.0 * 75.0];
            for (found, expected) in found.mean.iter().zip(expected) {
                assert!((found - expected).abs() < 1e-9, "{found} {expected}");
            }
            let expected = [
                7.0 * left * left + 1.5_f64.tanh() / (2.0 * 5e-3),
                0.0,
                0.0,
                3.0 + 0.25 * 600.0,
            ];
            for (found, expected) in found.spread.iter().zip(expected) {
                assert!((found - expected).abs() < 1e-9, "{found} {expected}");
            }
        }
    }

    #[test]
    fn a_bridge_far_above_is_the_coupling_over_the_gap() {
        for (gap, largest) in [(0.1, 0.05), (0.4, 0.005)] {
            let [reactant, bridge, product] = surfaces(gap);
            let found = at_crossing([&reactant, &bridge, &product], BETA, None).unwrap();
            let factor = found.factor.unwrap();
            assert_eq!(factor.end, End::Complete);
            let off = factor.log + 2.0 * gap.ln();
            assert!(off.abs() < largest, "{gap}: {off}");
        }
    }

    #[test]
    fn a_bridge_below_the_crossing_has_no_integral_that_ends() {
        let [reactant, bridge, product] = surfaces(-0.01);
        let found = at_crossing([&reactant, &bridge, &product], BETA, None).unwrap();
        assert!(found.steps.iter().all(Option::is_some));
        assert!(found
            .factor
            .map_or(true, |factor| factor.end != End::Complete));
    }
}
