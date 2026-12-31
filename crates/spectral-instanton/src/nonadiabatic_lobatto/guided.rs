//! Rate of the path next to one that is known roughly at every time.
//!
//! The search along the split of the period looks for a maximum of the action. A path next
//! to a barrier can be a minimum there with one unstable fluctuation, and the search leaves
//! it. The iteration of all variables together finds a stationary path of any kind, but only
//! from a start that is close.

use super::mesh::{LobattoAction, PanelMesh, SurfaceCalls};
use super::newton::find_stationary_path;
use super::path_curvature::Curvature;
use super::refused::RefusedPaths;
use super::{
    lobatto_golden_rule_orbit, prefactor, LobattoGoldenOptions, LobattoGoldenOrbit,
    LobattoGoldenRate, LobattoGoldenSeed,
};
use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::pes::Pes;

/// Geometry on the reactant (0) or the product (1) at a part of the way in time from the hop
/// to the turning point, and its derivative by that part.
pub(crate) type Guide<'a> = dyn Fn(usize, f64) -> [Vec<f64>; 2] + 'a;

/// `guide` in the basis of `mesh`, with the time `tau` on the reactant.
pub(super) fn guided_start(mesh: &PanelMesh, guide: &Guide<'_>, tau: f64) -> Vec<f64> {
    let d = mesh.layout.dim;
    let mut z = vec![0.0; mesh.layout.n_coord + 1];
    for alpha in 0..2 {
        let mut first = 0.0;
        for (element, &width) in mesh.shares[alpha].iter().enumerate() {
            let at = |xi: f64| guide(alpha, first + 0.5 * width * (xi + 1.0));
            let offsets = mesh.layout.element_offsets(alpha, element);
            for (&offset, end) in offsets.iter().zip([-1.0, 1.0]) {
                z[offset..offset + d].copy_from_slice(&at(end)[0]);
            }
            // The derivatives of the bubbles are orthonormal.
            for ((&xi, weight), shape) in mesh
                .element
                .nodes
                .iter()
                .zip(&mesh.element.weights)
                .zip(&mesh.element.shapes)
            {
                let [_, slope] = at(xi);
                for (&offset, own) in offsets.iter().zip(&shape.derivatives).skip(2) {
                    for (value, slope) in z[offset..].iter_mut().zip(&slope) {
                        *value += 0.5 * width * weight * own * slope;
                    }
                }
            }
            first += width;
        }
    }
    z[mesh.layout.n_coord] = tau;
    z
}

/// [`super::lobatto_golden_rule_rate`] of the path next to `guide`. The time on the reactant
/// and the minimum are those of the seed.
pub(crate) fn lobatto_golden_rule_guided_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    guide: &Guide<'_>,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenRate, SiError> {
    let orbit = guided_orbit(pair, seed, guide, options)?;
    prefactor(pair, &orbit, seed, options, Curvature::Surface, orbit.calls)
}

/// [`super::lobatto_golden_rule_rate`], or [`lobatto_golden_rule_guided_rate`] with a `guide`, on
/// files. `refused` learns which path the search ended on.
pub(crate) fn lobatto_golden_rule_recorded_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    guide: Option<&Guide<'_>>,
    options: &LobattoGoldenOptions,
    refused: &mut RefusedPaths,
) -> Result<LobattoGoldenRate, SiError> {
    let free = options.free_cartesian;
    let found = match guide {
        Some(guide) => guided_orbit(pair, seed, guide, options),
        None => lobatto_golden_rule_orbit(pair, seed, options),
    };
    let orbit = found.inspect_err(|_| refused.record(None, free))?;
    let rate = prefactor(pair, &orbit, seed, options, Curvature::Surface, orbit.calls);
    refused.record(Some((&orbit, rate.as_ref().err())), free);
    rate
}

fn guided_orbit<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    guide: &Guide<'_>,
    options: &LobattoGoldenOptions,
) -> Result<LobattoGoldenOrbit, SiError> {
    options.validate()?;
    let mesh = options.mesh(pair.masses.len())?;
    let mut z = guided_start(&mesh, guide, seed.tau);
    let mut action = LobattoAction {
        pair,
        mesh: &mesh,
        free_cartesian: options.free_cartesian,
        curvature: Curvature::Surface,
        calls: SurfaceCalls::default(),
    };
    let path = find_stationary_path(&mut action, &mut z, None, &options.newton())?;
    let calls = action.calls;
    LobattoGoldenOrbit::new(pair, mesh, z, path, calls, options.free_cartesian)
}
