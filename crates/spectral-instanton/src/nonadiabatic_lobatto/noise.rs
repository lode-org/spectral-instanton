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
    /// Empty without [`LobattoGoldenOptions::keep_hessians`](super::LobattoGoldenOptions::keep_hessians).
    pub swept: SweptHessians,
    pub sweep: SweepMesh,
    pub free: bool,
    pub hop_held: bool,
}

/// What noise in the Hessians of a path changes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HessianChange {
    /// `ln(k Z_R)`.
    pub log: f64,
    /// [`LobattoGoldenRate::relaxed_time_curvature`](super::LobattoGoldenRate).
    pub time_curvature: f64,
}

impl LobattoGoldenRate {
    /// Changes of the rate for `draws` times new noise on every Hessian along the path.
    /// `noise` draws that of one Cartesian Hessian on the reactant, `0`, or the product. It
    /// has to be small enough for a change of first order. The solve needs
    /// [`LobattoGoldenOptions::keep_hessians`](super::LobattoGoldenOptions::keep_hessians).
    pub(crate) fn changes_by_hessian_noise(
        &self,
        draws: usize,
        noise: &mut dyn FnMut(usize) -> Vec<f64>,
    ) -> Result<Vec<HessianChange>, SiError> {
        (0..draws).map(|_| self.change_by(noise)).collect()
    }

    fn change_by(
        &self,
        noise: &mut dyn FnMut(usize) -> Vec<f64>,
    ) -> Result<HessianChange, SiError> {
        let orbit = &self.orbit;
        let taken = (self.hessians.as_ref())
            .ok_or_else(|| SiError::value("the Hessians of this path were not kept"))?;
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
        let curvature = |hop_held: bool| {
            let (period, samples) = (orbit.period, &orbit.samples);
            path_time_curvature(
                masses, period, mesh, z, samples, &along, taken.free, hop_held,
            )
        };
        let time = curvature(taken.hop_held)?;
        let relaxed = self.relaxed_time_curvature.ok_or_else(|| {
            SiError::value("the action of this path has no curvature in the time")
        })?;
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
            time_curvature: curvature(false)?.value - relaxed,
        })
    }
}
