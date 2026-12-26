//! How much the rate changes when the potentials are not harmonic over the fluctuations.
//!
//! The rate of a path has the potentials only as their quadratic expansion at every node.
//! The nodes also reach places where the potentials differ from it, for example behind
//! the minimum of a well. The first terms of the cumulant expansion in this difference
//! need no derivative of the potentials beyond the second one, so they also hold with a
//! kink. With the covariance `G` of the nodes and the averages `D0`, `D1` and `D3` of the
//! difference, of its first and of its third derivative over the fluctuations of a node,
//! ```text
//! d ln c(0) = - sum_i D0_i + sum_ij (D1_i G_ij D1_j / 2 + D3_i G_ij^3 D3_j / 12).
//! ```
//! For a smooth potential this is the next order in `hbar`, without the terms from a
//! change of the electronic state. Both sums matter: in a Morse well they nearly cancel.

use super::branch::Branch;
use super::closed_ring::{free_vertices, Ring};
use super::nested::Rules;
use super::stationary::Problem;
use super::Refusal;
use crate::quad::gauss_legendre_rule;
use rgsafemath_core::exp_certified;

/// Nodes of the average over the fluctuations of one node of the path.
const AVERAGE_NODES: usize = 24;

/// Range of this average in standard deviations.
const AVERAGE_RANGE: f64 = 6.0;

/// Change of `c(0)` of a path by the anharmonic part of the potentials.
#[derive(Debug, Clone, Copy)]
pub(super) struct Anharmonicity {
    pub(super) ln_change: f64,
    /// Node of the path with the largest part of the first sum.
    pub(super) node: usize,
}

impl Problem<'_> {
    /// `path` is the stationary path of `branch` at the division `sigma` of the time.
    pub(super) fn anharmonicity(
        &self,
        branch: &Branch,
        x_alpha: f64,
        sigma: f64,
        path: &[f64],
        rules: &Rules,
    ) -> Result<Anharmonicity, Refusal> {
        let ring = self.ring(branch, sigma, path.to_vec())?;
        let reduction = ring.reduce(&self.mesh, 0.0)?;
        let bounds = branch.bounds(x_alpha);
        let free = free_vertices(&bounds);
        let moments = ring
            .boxed(&reduction, &bounds, &free, &reduction.gradient)
            .moments(rules)?;
        let (mut mean, mut spread) = ([0.0; 4], [[0.0; 4]; 4]);
        for (i, &v) in free.iter().enumerate() {
            mean[v] = moments.mean[i];
            for (j, &w) in free.iter().enumerate() {
                spread[v][w] = moments.covariance[i * free.len() + j];
            }
        }
        let shift = ring.follow_vertices(&reduction, &mean);
        let covariance = ring.covariance(&reduction, &spread)?;
        let n = path.len();
        let averages = self.averages(path, &shift, |i| covariance[i * n + i])?;

        let along = |order: usize| {
            let values: Vec<[f64; 2]> = averages.iter().map(|a| a[order]).collect();
            self.ring_evaluations.set(self.ring_evaluations.get() + 1);
            Ring::electronic_mean(&self.system, &self.mesh, branch, sigma, path, &values)
        };
        let (value, force, third) = (along(0)?, along(1)?, along(2)?);
        let mut ln_change = -value.iter().sum::<f64>();
        for i in 0..n {
            for j in 0..n {
                let g = covariance[i * n + j];
                ln_change += 0.5 * force[i] * g * force[j] + third[i] * g.powi(3) * third[j] / 12.0;
            }
        }
        let larger = |a: usize, b: usize| {
            if value[b].abs() > value[a].abs() {
                b
            } else {
                a
            }
        };
        Ok(Anharmonicity {
            ln_change,
            node: (0..n).fold(0, larger),
        })
    }

    /// Averages of the difference between the potentials and their quadratic expansions,
    /// and of its first and third derivative, for every node and both diabatic states.
    fn averages(
        &self,
        path: &[f64],
        shift: &[f64],
        variance: impl Fn(usize) -> f64,
    ) -> Result<Vec<[[f64; 2]; 3]>, Refusal> {
        let rule = gauss_legendre_rule(AVERAGE_NODES)
            .map_err(|error| Refusal::Algebra(error.to_string()))?;
        let mut points: Vec<[f64; 2]> = rule
            .nodes
            .iter()
            .zip(&rule.weights)
            .map(|(t, w)| {
                let z = AVERAGE_RANGE * t;
                [z, w * exp_certified(-0.5 * z * z)]
            })
            .collect();
        let total: f64 = points.iter().map(|[_, w]| w).sum();
        points.iter_mut().for_each(|[_, w]| *w /= total);
        self.ring_evaluations
            .set(self.ring_evaluations.get() + AVERAGE_NODES + 1);
        let at = |i: usize| {
            let mut out = [[0.0; 2]; 3];
            let width = variance(i).max(0.0).sqrt();
            if width == 0.0 {
                return out;
            }
            let centre = self.system.states(path[i]);
            for &[z, w] in &points {
                let u = shift[i] + width * z;
                let states = self.system.states(path[i] + u);
                for s in 0..2 {
                    let [v, slope, curvature] = centre[s];
                    let part = w * (states[s][0] - v - u * (slope + 0.5 * u * curvature));
                    out[0][s] += part;
                    out[1][s] += part * z / width;
                    out[2][s] += part * z * (z * z - 3.0) / width.powi(3);
                }
            }
            out
        };
        Ok((0..path.len()).map(at).collect())
    }
}
