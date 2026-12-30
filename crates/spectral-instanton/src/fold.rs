//! Patterns copied from the surveys, not linked as GPL.
//!
//! Featom: the Clenshaw-Curtis nodes are tabulated once per `(M, beta)`.
//! OpenFOAM: the quadrature rows, the bead springs, and the Hill faces are
//! three different graphs. A lift is not a graph partitioner.
//! gpridge: a two-sum is the stable dot for a predictive mean. It is not
//! on the CBE or double-well path.

use crate::galerkin::cc_grid;
use crate::harmonics::half_turns;
use rgsafemath_core::cospi_certified;

/// Quadrature nodes and weights, built once for a fixed half-period grid.
#[derive(Clone, Debug)]
pub struct CcTable {
    pub theta: Vec<f64>,
    pub weights: Vec<f64>,
}

impl CcTable {
    pub fn tabulate(m: usize, beta: f64) -> Result<Self, gauss_jacobi_quad::SpectralError> {
        let (theta, _, weights) = cc_grid(m, beta)?;
        Ok(Self { theta, weights })
    }
}

/// The three graphs of one spectral instanton. They are not one mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiGraph {
    /// Quadrature rows, binned by weight.
    Quadrature,
    /// Bead springs: a degree-2 cycle, contiguous arcs, one-bead patch.
    BeadArc,
    /// Hill matrix faces. Only this graph has a face-list halo.
    HillFace,
}

/// The three graphs, in the order a partitioner would see them.
pub fn si_graphs() -> [SiGraph; 3] {
    [SiGraph::Quadrature, SiGraph::BeadArc, SiGraph::HillFace]
}

/// Kahan compensated sum. A later gpridge mean can dot with this.
pub fn exact_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut c = 0.0;
    for &v in values {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Cosine of `k * theta` on a tabulated grid. Same values as a fresh `cos`.
pub fn tabulated_cosine(table: &CcTable, k: usize) -> Vec<f64> {
    table
        .theta
        .iter()
        .map(|theta| cospi_certified(k as f64 * half_turns(*theta)))
        .collect()
}
