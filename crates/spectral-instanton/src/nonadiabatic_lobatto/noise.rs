//! Change of `ln(k Z_R)` by noise in the Hessians of a solve, without a call to the surfaces.
//!
//! Hessians from differences of forces carry the noise of the forces over the step. Every
//! Hessian that the surfaces gave has noise of its own. `S''` has them at the nodes of the
//! path and the determinant at the nodes of its elements, and both are put together again
//! with drawn noise. Where the Hessians at all these nodes lie between a few of the surfaces,
//! the noise is that of the few and lies between them in the same way. Noise of its own at
//! every node would cancel along the path, and the change would be too small. The position of
//! the path has no part in this: it comes from the forces alone, and `S` does not change with
//! it in first order.

use std::collections::HashMap;

use super::dtn::{sweep_path, SurfacePart, SweepMesh};
use super::path_hessian::only_diagonal;
use super::mesh::path_time_curvature;
use super::path_curvature::{path_points, OrbitCurvature};
use super::LobattoGoldenRate;
use crate::error::SiError;
use crate::ward::ward_project_hessian;

/// Hessians at the nodes of the elements of a determinant.
#[derive(Debug, Default)]
pub(super) struct SweptHessians {
    hessians: [Vec<Vec<f64>>; 2],
    /// The nodes of `hessians`, in the same order.
    nodes: [Vec<(usize, f64)>; 2],
}

impl SweptHessians {
    pub fn add(&mut self, alpha: usize, nodes: &[(usize, f64)], hessians: &[Vec<f64>]) {
        for (&node, hessian) in nodes.iter().zip(hessians) {
            if !self.nodes[alpha].contains(&node) {
                self.nodes[alpha].push(node);
                self.hessians[alpha].push(hessian.clone());
            }
        }
    }

    fn at(&self, alpha: usize, node: &(usize, f64)) -> Option<&Vec<f64>> {
        let place = self.nodes[alpha].iter().position(|kept| kept == node)?;
        self.hessians[alpha].get(place)
    }
}

/// Hessians that a solve has put together.
#[derive(Debug)]
pub(super) struct TakenHessians {
    /// At the quadrature nodes of the path.
    pub path: [Vec<Vec<f64>>; 2],
    /// Those of the surfaces that all others lie between, or `None` when each one is of a
    /// surface.
    pub sampled: Option<OrbitCurvature>,
    /// Empty without [`LobattoGoldenOptions::keep_hessians`](super::LobattoGoldenOptions::keep_hessians).
    pub swept: SweptHessians,
    pub sweep: SweepMesh,
    pub free: bool,
    pub hop_held: bool,
}

/// [`OrbitCurvature::shares`] by the surface, the element and the bits of the place in it.
type Shares = HashMap<(usize, usize, u64), Vec<f64>>;

impl LobattoGoldenRate {
    /// Changes of `ln(k Z_R)` for `draws` times new noise on every Hessian along the path.
    /// `noise` draws that of one Cartesian Hessian on the reactant, `0`, or the product. It
    /// has to be small enough for a change of first order. The solve needs
    /// [`LobattoGoldenOptions::keep_hessians`](super::LobattoGoldenOptions::keep_hessians).
    pub(crate) fn changes_by_hessian_noise(
        &self,
        draws: usize,
        noise: &mut dyn FnMut(usize) -> Vec<f64>,
    ) -> Result<Vec<f64>, SiError> {
        let mut shares = Shares::new();
        (0..draws)
            .map(|_| self.change_by(noise, &mut shares))
            .collect()
    }

    /// `shares` are those that an earlier draw has found.
    fn change_by(
        &self,
        noise: &mut dyn FnMut(usize) -> Vec<f64>,
        shares: &mut Shares,
    ) -> Result<f64, SiError> {
        let (mesh, z) = (&self.orbit.mesh, &self.orbit.dofs);
        let sampled = self
            .hessians
            .as_ref()
            .and_then(|taken| taken.sampled.as_ref());
        let Some(sampled) = sampled else {
            return self.change_by_hessians(&mut |alpha, _| noise(alpha));
        };
        let sampled = sampled.only_noise(noise);
        self.change_at_nodes(&mut |alpha, nodes, _| {
            let place = |&(element, xi): &(usize, f64)| (alpha, element, xi.to_bits());
            if !nodes.iter().all(|node| shares.contains_key(&place(node))) {
                let found = sampled.shares(mesh, z, alpha, nodes)?;
                shares.extend(nodes.iter().map(place).zip(found));
            }
            let one = |node: &(usize, f64)| sampled.with_shares(alpha, &shares[&place(node)]);
            Ok(nodes.iter().map(one).collect())
        })
    }

    /// Change of `ln(k Z_R)` when `change` is added to the Hessian on the reactant, `0`, or the
    /// product at each geometry of the path, which stays. The solve needs
    /// [`LobattoGoldenOptions::keep_hessians`](super::LobattoGoldenOptions::keep_hessians).
    pub(crate) fn change_by_hessians(
        &self,
        change: &mut dyn FnMut(usize, &[f64]) -> Vec<f64>,
    ) -> Result<f64, SiError> {
        let d = self.orbit.masses.len();
        self.change_at_nodes(&mut |alpha, _, points| {
            Ok(points.chunks_exact(d).map(|x| change(alpha, x)).collect())
        })
    }

    /// The same with the changes at some nodes of one surface, whose geometries come with them.
    fn change_at_nodes(
        &self,
        changes: &mut dyn FnMut(usize, &[(usize, f64)], &[f64]) -> Result<Vec<Vec<f64>>, SiError>,
    ) -> Result<f64, SiError> {
        let orbit = &self.orbit;
        let taken = (self.hessians.as_ref())
            .ok_or_else(|| SiError::value("the Hessians of this path were not kept"))?;
        let (mesh, z, masses) = (&orbit.mesh, &orbit.dofs, &orbit.masses);
        let d = masses.len();
        // The solve leaves nothing of the noise in the rigid motions of a free molecule.
        let still = vec![0.0; d];
        let mut changed = |alpha: usize, nodes: &[(usize, f64)], hessians: &[Vec<f64>]| {
            let points = path_points(mesh, z, alpha, nodes)?;
            let changes = changes(alpha, nodes, &points)?;
            let one = |((x, hessian), mut change): ((&[f64], &Vec<f64>), Vec<f64>)| {
                if taken.free {
                    change = ward_project_hessian(x, &still, masses, &change)?;
                }
                Ok(hessian.iter().zip(change).map(|(h, c)| h + c).collect())
            };
            let points = points.chunks_exact(d);
            let known = points.zip(hessians).zip(changes);
            known.map(one).collect::<Result<Vec<_>, SiError>>()
        };
        let along = [
            changed(0, &mesh.nodes(0), &taken.path[0])?,
            changed(1, &mesh.nodes(1), &taken.path[1])?,
        ];
        let time = path_time_curvature(
            masses,
            orbit.period,
            mesh,
            z,
            &orbit.samples,
            &along,
            taken.free,
            taken.hop_held,
        )?;
        let swept = sweep_path(
            &taken.sweep,
            orbit.hop(),
            mesh.half_durations(z, orbit.period),
            masses,
            taken.free,
            &time,
            &mut |alpha, nodes, part| {
                let own = mesh.nodes(alpha);
                let hessians = if let Some(first) =
                    own.windows(nodes.len()).position(|own| own == nodes)
                {
                    along[alpha][first..first + nodes.len()].to_vec()
                } else {
                    let mut known = Vec::with_capacity(nodes.len());
                    for node in nodes {
                        let hessian = (taken.swept.at(alpha, node))
                            .ok_or_else(|| SiError::value("a swept node has no stored Hessian"))?;
                        known.push(hessian.clone());
                    }
                    changed(alpha, nodes, &known)?
                };
                match part {
                    SurfacePart::Whole => Ok(hessians),
                    SurfacePart::Diagonal => hessians
                        .iter()
                        .map(|hessian| only_diagonal(hessian, d))
                        .collect(),
                }
            },
        )?;
        Ok(swept.log_prefactor_ratio
            - self.dtn.log_prefactor_ratio
            - 0.5 * rgsafemath_core::ln_certified(time.value / self.tau_curvature))
    }
}
