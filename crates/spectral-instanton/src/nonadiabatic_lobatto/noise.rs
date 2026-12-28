//! Change of `ln(k Z_R)` by noise in the Hessians of a solve, without a call to the surfaces.
//!
//! Hessians from differences of forces carry the noise of the forces over the step. Every
//! Hessian of a solve has noise of its own, those of `S''` at the nodes of the path and
//! those of the determinant at the nodes of its elements. Both are put together again with
//! drawn noise on each Hessian. The position of the path has no part in this: it comes from
//! the forces alone, and `S` does not change with it in first order.

use super::dtn::{sweep_path, SurfacePart, SweepMesh};
use super::path_hessian::only_diagonal;
use super::mesh::path_time_curvature;
use super::path_curvature::path_points;
use super::LobattoGoldenRate;
use crate::error::SiError;
use crate::ward::ward_project_hessian;

/// Hessians that a solve has put together.
#[derive(Debug, Clone)]
pub(super) struct TakenHessians {
    /// At the quadrature nodes of the path.
    pub path: [Vec<Vec<f64>>; 2],
    /// At those of the elements of the determinant.
    pub swept: [Vec<Vec<f64>>; 2],
    /// The nodes of `swept`, in the same order.
    pub swept_nodes: [Vec<(usize, f64)>; 2],
    pub sweep: SweepMesh,
    pub free: bool,
    pub hop_held: bool,
}

/// What noise in the Hessians of a path changes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HessianChange {
    /// `ln(k Z_R)`.
    pub log: f64,
    /// [`LobattoGoldenRate::relaxed_time_curvature`].
    pub time_curvature: f64,
}

impl LobattoGoldenRate {
    /// `S''` with the whole path relaxed. [`Self::tau_curvature`] is another number where the
    /// hop is held, and the determinant has the rest.
    pub(crate) fn relaxed_time_curvature(&self) -> Result<f64, SiError> {
        self.relaxed_with(&self.hessians.path)
    }

    fn relaxed_with(&self, hessians: &[Vec<Vec<f64>>; 2]) -> Result<f64, SiError> {
        let orbit = &self.orbit;
        let time = path_time_curvature(
            &orbit.masses,
            orbit.period,
            &orbit.mesh,
            &orbit.dofs,
            &orbit.samples,
            hessians,
            self.hessians.free,
            false,
        )?;
        Ok(time.value)
    }

    /// Changes of the rate for `draws` times new noise on every Hessian along the path.
    /// `noise` draws that of one Cartesian Hessian on the reactant, `0`, or the product. It
    /// has to be small enough for a change of first order.
    pub(crate) fn changes_by_hessian_noise(
        &self,
        draws: usize,
        noise: &mut dyn FnMut(usize) -> Vec<f64>,
    ) -> Result<Vec<HessianChange>, SiError> {
        let relaxed = self.relaxed_time_curvature()?;
        (0..draws).map(|_| self.change_by(noise, relaxed)).collect()
    }

    fn change_by(
        &self,
        noise: &mut dyn FnMut(usize) -> Vec<f64>,
        relaxed: f64,
    ) -> Result<HessianChange, SiError> {
        let (orbit, taken) = (&self.orbit, &self.hessians);
        let (mesh, z, masses) = (&orbit.mesh, &orbit.dofs, &orbit.masses);
        let d = masses.len();
        // The solve leaves nothing of the noise in the rigid motions of a free molecule.
        let still = vec![0.0; d];
        let mut noisy = |alpha: usize, points: &[f64], hessians: &[Vec<f64>]| {
            let one = |(x, hessian): (&[f64], &Vec<f64>)| -> Result<Vec<f64>, SiError> {
                let mut change = noise(alpha);
                if taken.free {
                    change = ward_project_hessian(x, &still, masses, &change)?;
                }
                Ok(hessian.iter().zip(change).map(|(h, c)| h + c).collect())
            };
            let points = points.chunks_exact(d);
            points.zip(hessians).map(one).collect::<Result<Vec<_>, _>>()
        };
        let along = [
            noisy(0, &orbit.samples[0].x, &taken.path[0])?,
            noisy(1, &orbit.samples[1].x, &taken.path[1])?,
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
                        let at = taken.swept_nodes[alpha]
                            .iter()
                            .position(|kept| kept == node)
                            .ok_or_else(|| SiError::value("a swept node has no stored Hessian"))?;
                        known.push(taken.swept[alpha][at].clone());
                    }
                    noisy(alpha, &path_points(mesh, z, alpha, nodes)?, &known)?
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
        Ok(HessianChange {
            log: swept.log_prefactor_ratio
                - self.dtn.log_prefactor_ratio
                - 0.5 * (time.value / self.tau_curvature).ln(),
            time_curvature: self.relaxed_with(&along)? - relaxed,
        })
    }
}
