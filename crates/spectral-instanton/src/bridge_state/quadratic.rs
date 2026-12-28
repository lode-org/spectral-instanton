//! The integral over the times on the bridge for three quadratic surfaces around one point.
//!
//! The propagator of each surface is a Gaussian, so the integral over all points of the closed
//! path has a closed form. It is finite for flat directions, and for those that curve down as long
//! as the time is short.

use std::f64::consts::PI;

use rgsafemath_core::{
    exp_certified, ln_certified, repro_dot, repro_sum, sin_certified, sinh_certified,
    tan_certified, tanh_certified,
};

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
                .map(|k| repro_dot(&column(k), &surface.gradient))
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
                    tanh_certified(root) / root,
                    sinh_certified(long) / (2.0 * root),
                )
            } else if root < 0.5 * PI {
                (
                    tan_certified(root) / root,
                    sin_certified(2.0 * root) / (2.0 * root),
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
                    ln_certified(time * sine)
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
                .map(|row| repro_dot(row, &pulls))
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
    logs.extend([-0.5 * factor.log_det(), 0.5 * repro_dot(&pull, &shift)]);
    Some(repro_sum(&logs))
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
/// on the second one. The path that starts from `near` comes first.
fn between([first, second]: [&Principal; 2], beta: f64, near: Option<f64>) -> Option<(f64, f64)> {
    let value = |time: f64| log_trace(&[(first, beta - time), (second, time)]);
    let starts = near.into_iter().chain(STARTS.map(|share| share * beta));
    let mut inside = starts.filter(|time| *time > 0.0 && *time < beta);
    inside.find_map(|start| over_real_time(value, beta, start))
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
    /// `ln(k Z)` of the first and of the second step at couplings of 1.
    pub steps: [Option<f64>; 2],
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
    let first = between([reactant, bridge], beta, None)
        .map(|(log, _)| log)
        .or_else(|| log_step_from_levels(surfaces[1], beta));
    let second = between([bridge, product], beta, None).map(|(log, _)| log);
    let factor = between([reactant, product], beta, product_time).and_then(|direct| {
        let mut found = over_bridge_times(&mut principal, beta, gap, NODES, direct).ok()?;
        found.log -= direct.0;
        Some(found)
    });
    Ok(AtCrossing {
        factor,
        steps: [first, second],
    })
}

/// `ln(k Z)` at a coupling of 1, as from `between`, for a first step without a path. It is the
/// golden rule `2 pi D^2 beta Z_B`: the levels of a bridge with a minimum, populated as in
/// equilibrium, each with one level of the reactant within the thermal energy.
fn log_step_from_levels(bridge: &Local, beta: f64) -> Option<f64> {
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
    let lowest =
        bridge.energy - 0.5 * repro_dot(&bridge.gradient, &shift) + 0.5 * repro_sum(&frequencies);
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
