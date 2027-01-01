//! A path of lower action beside a path with an unstable fluctuation.
//!
//! Two surfaces with a common symmetry, such as a mirror plane, have a path that keeps
//! it. When the temperature falls, the even fluctuation out of the symmetry can become
//! unstable. With its amplitude `a` the action is then
//! ```text
//! S(a) = S(0) + lambda a^2 / 2 + c a^4 / 4,   lambda < 0 < c,
//! ```
//! and two paths without the symmetry lie near `a = +-sqrt(-lambda / c)`. The symmetry
//! maps one on the other, so both have the same rate, and their contributions to `k Z_R`
//! add. [`lobatto_golden_rule_broken_orbit`] finds one of them.
//!
//! The harmonic rate of such a path needs a distance to the other one. It has no limit as
//! `lambda` goes to zero. Compared with the integral of `exp(-S(a) / hbar)`, the two
//! harmonic peaks are too large by 50 % at `S(0) - S(a) = 0.1 hbar` and by 17 % at
//! `0.25 hbar`, and from `0.5 hbar` on they agree within 12 %.

use super::mesh::{LobattoAction, SurfaceCalls};
use super::newton::{lowest_fluctuation, DiscreteAction, Fluctuation};
use super::path_curvature::{sample_path_curvature, Curvature, PathHessians};
use super::{set_phase, surrogate_orbit_from, LobattoGoldenOrbit, LobattoSurrogateOptions};
use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::pes::{Pes, Phase};

/// First displacement along the fluctuation, in units of the largest step of a pass.
const FIRST_REACH: f64 = 0.25;
/// Largest displacement in the same units.
const LARGEST_REACH: f64 = 2.0;
/// Start of the passes over the estimated minimum along the fluctuation. The other
/// coordinates are not relaxed there, which makes the estimate too small, and an iteration
/// that starts well inside the minimum goes back to the unstable path.
const OVERSHOOT: f64 = 1.5;
/// Part of the first displacement that a path without the symmetry has to keep.
const KEPT: f64 = 0.25;

/// Stationary path of lower action beside `orbit`, which has an unstable even fluctuation.
///
/// This is the way on from a path that [`super::lobatto_golden_rule_path_rate`] refuses with
/// [`crate::error::GoldenRefusal::OrbitIndex`] and a positive `even`. `2 (order + 1)`
/// Hessians along `orbit` give the fluctuation of the lowest curvature. Gradients of at
/// least two displaced paths locate the minimum of the action along it, and passes like
/// those of [`super::lobatto_golden_rule_surrogate_orbit`] start behind that minimum. They
/// do not use `initial_curvature`, because the Hessians along `orbit` have the wrong sign
/// along the fluctuation.
///
/// The path is stationary and has left `orbit`. The caller has to check its index, and
/// whether its action is lower by more than the error of the energies, see
/// [`LobattoGoldenOrbit::action_error`]. Its `calls` count this search alone. The surfaces
/// are left in [`Phase::Saddle`].
///
/// Refused when `orbit` belongs to another pair, when all its even fluctuations are stable,
/// when the passes do not converge, and when they return to `orbit`.
pub fn lobatto_golden_rule_broken_orbit<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    options: &LobattoSurrogateOptions,
    order: usize,
    hessians: &mut PathHessians<'_, R, P>,
) -> Result<LobattoGoldenOrbit, SiError> {
    let broken = broken_orbit(pair, orbit, options, order, hessians);
    set_phase(pair, Phase::Saddle);
    broken
}

fn broken_orbit<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    options: &LobattoSurrogateOptions,
    order: usize,
    hessians: &mut PathHessians<'_, R, P>,
) -> Result<LobattoGoldenOrbit, SiError> {
    options.validate()?;
    if order == 0 {
        return Err(SiError::value(
            "the order of the path curvature is positive",
        ));
    }
    set_phase(pair, Phase::Saddle);
    let mut calls = SurfaceCalls::default();
    orbit.require_pair(pair, options.base.free_cartesian, &mut calls)?;
    let (mesh, z, samples) = (&orbit.mesh, &orbit.dofs, &orbit.samples);
    let free = options.base.free_cartesian;
    let (curvature, _) =
        sample_path_curvature(pair, mesh, z, samples, free, order, None, hessians)?;
    calls.hessians += curvature.hessians();
    set_phase(pair, Phase::Orbit);
    let mut action = LobattoAction {
        pair: &mut *pair,
        mesh,
        free_cartesian: options.base.free_cartesian,
        curvature: Curvature::Path(&curvature),
        calls,
    };
    let fluctuation = lowest_fluctuation(&mut action, z, samples)?;
    if fluctuation.curvature >= 0.0 {
        return Err(SiError::value(
            "every even fluctuation of the path is stable",
        ));
    }
    let amplitude = behind_the_minimum(&mut action, z, &fluctuation, options.max_pass_coord_step)?;
    let calls = action.calls;
    let start = displaced(z, &fluctuation, amplitude);
    let from_the_start = LobattoSurrogateOptions {
        initial_curvature: None,
        ..options.clone()
    };
    let mesh = mesh.clone();
    let broken = surrogate_orbit_from(pair, mesh, start, &from_the_start, Some(hessians), calls)?;
    let along = |change: &mut dyn Iterator<Item = f64>| -> f64 {
        change.zip(&fluctuation.direction).map(|(a, b)| a * b).sum()
    };
    let moved = along(&mut broken.dofs.iter().zip(z).map(|(new, old)| new - old));
    let first = amplitude * along(&mut fluctuation.direction.iter().copied());
    if moved / first < KEPT {
        return Err(SiError::runtime(
            "the displaced path returned to the one with the unstable fluctuation",
        ));
    }
    Ok(broken)
}

/// The path coordinates `z` with `amplitude` times the fluctuation. `tau` stays.
fn displaced(z: &[f64], fluctuation: &Fluctuation, amplitude: f64) -> Vec<f64> {
    let mut path = z.to_vec();
    for (value, change) in path.iter_mut().zip(&fluctuation.direction) {
        *value += amplitude * change;
    }
    path
}

/// Signed amplitude of an unstable fluctuation behind the minimum of the action along it,
/// on the side with the lower action. `step` is the largest change of a coordinate in one
/// pass.
fn behind_the_minimum<A: DiscreteAction>(
    action: &mut A,
    z: &[f64],
    fluctuation: &Fluctuation,
    step: f64,
) -> Result<f64, SiError> {
    let hbar = action.hbar();
    // S and the derivative of S / hbar by the amplitude.
    let mut at = |amplitude: f64| -> Result<(f64, f64), SiError> {
        let path = displaced(z, fluctuation, amplitude);
        let samples = action.sample(&path)?;
        let state = action.gradient(&path, &samples);
        let slope: f64 = state
            .gradient
            .iter()
            .zip(&fluctuation.direction)
            .map(|(g, v)| g * v)
            .sum();
        Ok((state.action, slope / hbar))
    };
    let largest = LARGEST_REACH * step;
    let mut reach = FIRST_REACH * step;
    let (above, below) = (at(reach)?, at(-reach)?);
    let side = if above.0 <= below.0 { 1.0 } else { -1.0 };
    let mut slope = if side > 0.0 { above.1 } else { -below.1 };
    loop {
        // The slope is lambda a + c a^3, so c a^2 follows from the one at `reach`.
        let quartic = slope / reach - fluctuation.curvature;
        let minimum = if quartic > 0.0 {
            reach * (-fluctuation.curvature / quartic).sqrt()
        } else {
            f64::INFINITY
        };
        if minimum <= 2.0 * reach || 2.0 * reach > largest {
            return Ok(side * (OVERSHOOT * minimum).min(largest));
        }
        reach *= 2.0;
        slope = side * at(side * reach)?.1;
    }
}
