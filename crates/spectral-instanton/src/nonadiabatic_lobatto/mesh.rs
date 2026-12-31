//! Folded two-panel path in hierarchical Lobatto elements, its surface samples,
//! and the discrete action with exact first and second derivatives.

use ndarray::{s, Array2};
use rgsafemath_core::{exact_dot_f64, exact_sum_f64};

use super::dense::{combination, from_row_major, row_major};
use super::element_hessian::ElementHessian;
use super::newton::{ActionGradient, DiscreteAction};
use super::path_curvature::{orbit_hessians, Curvature};
use super::path_hessian::{self, Entries, PathHessian, SeparateHessian, ShapePair, Whole};
use super::{set_phase, LobattoGoldenSeed};
use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::pes::{dense_hessian, Pes, PesDeriv, Phase};
use crate::quad::{gauss_legendre_rule, lobatto_shapes_at, LobattoShapes};
use crate::rigid::cartesian_rigid_symmetry;
use crate::spectral::rotation_axes;
use crate::ward::mass_center;

/// Evaluations of the true surfaces, counted point by point.
///
/// What a learning surface answers from its fit is not counted. A surface that
/// does not learn is evaluated in every phase.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SurfaceCalls {
    /// Points without a Hessian: an energy, or an energy and a gradient.
    pub gradients: usize,
    /// Points with a Hessian. The energy and the gradient of the same evaluation
    /// belong to it. So do the products along every coordinate, with which a
    /// surface without batched Hessians answers.
    pub hessians: usize,
}

impl SurfaceCalls {
    /// Count the evaluation that `pes` is about to make at `points` geometries in
    /// its phase, with their Hessians if `hessian`.
    pub(crate) fn count(&mut self, pes: &dyn Pes, points: usize, hessian: bool) {
        if hessian && !pes.curvature_without_surface_calls() {
            self.hessians += points;
        } else if !pes.values_without_surface_calls() {
            self.gradients += points;
        }
    }
}

impl std::ops::AddAssign for SurfaceCalls {
    fn add_assign(&mut self, other: Self) {
        self.gradients += other.gradients;
        self.hessians += other.hessians;
    }
}

/// The surface of one panel: `0` is the reactant and `1` the product.
pub(super) fn surface<'a, R: Pes, P: Pes>(
    pair: &'a mut DiabaticPair<R, P>,
    alpha: usize,
) -> &'a mut (dyn Pes + 'a) {
    if alpha == 0 {
        &mut pair.reactant
    } else {
        &mut pair.product
    }
}

/// Energies, gradients with one row per point, and the Hessians `H`.
type SurfaceValues<H> = (Vec<f64>, Vec<f64>, H);

fn checked_batch(
    result: PesDeriv,
    points: usize,
    d: usize,
) -> Result<SurfaceValues<Option<Vec<f64>>>, SiError> {
    let gradient = result
        .gradient
        .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
    let sized = result.energy.len() == points
        && gradient.len() == points * d
        && result
            .hessian
            .as_ref()
            .is_none_or(|h| h.len() == points * d * d);
    if !sized {
        return Err(SiError::runtime(
            "the surface returned a batch of the wrong size",
        ));
    }
    if result
        .energy
        .iter()
        .chain(&gradient)
        .chain(result.hessian.iter().flatten())
        .any(|value| !value.is_finite())
    {
        return Err(SiError::runtime("the surface returned a non-finite value"));
    }
    Ok((result.energy, gradient, result.hessian))
}

/// Energies and gradients at the rows of `points`.
pub(super) fn surface_gradients(
    pes: &mut dyn Pes,
    points: &[f64],
    d: usize,
    calls: &mut SurfaceCalls,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let count = points.len() / d;
    calls.count(pes, count, false);
    let (energy, gradient, _) = checked_batch(pes.try_evaluate(points, count, d, 1)?, count, d)?;
    Ok((energy, gradient))
}

/// Energies, gradients and dense Hessians at the rows of `points`. A surface
/// without a batched Hessian answers through [`dense_hessian`].
pub(super) fn surface_hessians(
    pes: &mut dyn Pes,
    points: &[f64],
    d: usize,
    calls: &mut SurfaceCalls,
) -> Result<SurfaceValues<Vec<Vec<f64>>>, SiError> {
    let count = points.len() / d;
    calls.count(pes, count, true);
    let (energy, gradient, batch) =
        checked_batch(pes.try_evaluate(points, count, d, 2)?, count, d)?;
    let hessians = match batch {
        Some(values) => values.chunks_exact(d * d).map(<[f64]>::to_vec).collect(),
        None => points
            .chunks_exact(d)
            .map(|point| dense_hessian(pes, point))
            .collect::<Result<_, _>>()?,
    };
    Ok((energy, gradient, hessians))
}

/// Lobatto shapes of one degree at the nodes of a Gauss rule on `[-1, 1]`.
#[derive(Debug, Clone)]
pub(super) struct ReferenceElement {
    pub degree: usize,
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
    pub shapes: Vec<LobattoShapes>,
}

impl ReferenceElement {
    pub fn new(degree: usize, quadrature: usize) -> Result<Self, SiError> {
        if degree < 2 || quadrature <= degree {
            return Err(SiError::value(
                "a Lobatto element needs a degree of at least 2 and more quadrature nodes than that",
            ));
        }
        let rule = gauss_legendre_rule(quadrature)?;
        let shapes = rule
            .nodes
            .iter()
            .map(|&xi| lobatto_shapes_at(degree, xi))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            degree,
            nodes: rule.nodes,
            weights: rule.weights,
            shapes,
        })
    }
}

/// Position of every vertex and bubble in the variable vector.
///
/// The shared hop vertex comes first. Then each panel has its other vertices in
/// order from the hop to the turning point, followed by the bubbles of its
/// elements. The last variable is `tau`.
#[derive(Debug, Clone, Copy)]
pub(super) struct PanelLayout {
    pub dim: usize,
    pub elements: [usize; 2],
    pub degree: usize,
    /// Number of path coordinates, and the index of `tau`.
    pub n_coord: usize,
}

impl PanelLayout {
    fn new(dim: usize, elements: [usize; 2], degree: usize) -> Result<Self, SiError> {
        let n_coord = elements[0]
            .checked_add(elements[1])
            .and_then(|count| count.checked_mul(degree))
            .and_then(|count| count.checked_add(1))
            .and_then(|count| count.checked_mul(dim));
        match n_coord {
            Some(n_coord) if dim > 0 && elements[0] > 0 && elements[1] > 0 => Ok(Self {
                dim,
                elements,
                degree,
                n_coord,
            }),
            _ => Err(SiError::value(
                "a two-panel path needs coordinates and at least one element per panel",
            )),
        }
    }

    fn panel_offset(&self, alpha: usize) -> usize {
        if alpha == 0 {
            self.dim
        } else {
            self.dim + self.elements[0] * self.degree * self.dim
        }
    }

    fn vertex_offset(&self, alpha: usize, vertex: usize) -> usize {
        if vertex == 0 {
            0
        } else {
            self.panel_offset(alpha) + (vertex - 1) * self.dim
        }
    }

    fn bubble_offset(&self, alpha: usize, element: usize, bubble: usize) -> usize {
        self.panel_offset(alpha)
            + self.elements[alpha] * self.dim
            + (element * (self.degree - 1) + bubble) * self.dim
    }

    /// Blocks of one element in the order of [`LobattoShapes`]: the vertex on
    /// the hop side, the vertex on the turning-point side, then the bubbles.
    pub fn element_offsets(&self, alpha: usize, element: usize) -> Vec<usize> {
        [
            self.vertex_offset(alpha, element),
            self.vertex_offset(alpha, element + 1),
        ]
        .into_iter()
        .chain((0..self.degree - 1).map(|bubble| self.bubble_offset(alpha, element, bubble)))
        .collect()
    }
}

/// Lengths of the elements of a panel as parts of its duration, from the hop outward.
pub(super) type Shares = Vec<f64>;

/// `elements` of one length on each panel.
pub(super) fn equal_shares(elements: [usize; 2]) -> [Shares; 2] {
    elements.map(|count| vec![(count as f64).recip(); count])
}

/// Elements of both folded panels, from the hop to the turning points.
#[derive(Debug, Clone)]
pub(super) struct PanelMesh {
    pub layout: PanelLayout,
    pub element: ReferenceElement,
    pub shares: [Shares; 2],
}

impl PanelMesh {
    pub fn new(
        dim: usize,
        shares: [Shares; 2],
        degree: usize,
        extra_nodes: usize,
    ) -> Result<Self, SiError> {
        let element = ReferenceElement::new(degree, degree.saturating_add(1 + extra_nodes))?;
        Ok(Self {
            layout: PanelLayout::new(dim, [shares[0].len(), shares[1].len()], degree)?,
            element,
            shares,
        })
    }

    /// Signed folded durations `tau / 2` and `(beta hbar - tau) / 2`.
    pub fn half_durations(&self, z: &[f64], period: f64) -> [f64; 2] {
        let tau = z[self.layout.n_coord];
        [0.5 * tau, 0.5 * (period - tau)]
    }

    /// Signed length of an element of a panel, and its derivative by `tau`.
    pub fn element_length(
        &self,
        z: &[f64],
        period: f64,
        alpha: usize,
        element: usize,
    ) -> (f64, f64) {
        let share = self.shares[alpha][element];
        let rate = if alpha == 0 { 0.5 } else { -0.5 };
        (self.half_durations(z, period)[alpha] * share, rate * share)
    }

    /// `sum_i c_i z_i` over the vertices and bubbles of one element.
    pub fn combine(
        &self,
        z: &[f64],
        alpha: usize,
        element: usize,
        coefficients: &[f64],
    ) -> Vec<f64> {
        let offsets = self.layout.element_offsets(alpha, element);
        combination(
            offsets.iter().map(|&offset| &z[offset..]),
            coefficients,
            self.layout.dim,
        )
    }

    pub fn turning_point<'z>(&self, z: &'z [f64], alpha: usize) -> &'z [f64] {
        let offset = self
            .layout
            .vertex_offset(alpha, self.layout.elements[alpha]);
        &z[offset..offset + self.layout.dim]
    }

    /// Quadrature nodes `(element, xi)` of a panel from the hop outward.
    pub fn nodes(&self, alpha: usize) -> Vec<(usize, f64)> {
        (0..self.layout.elements[alpha])
            .flat_map(|e| self.element.nodes.iter().map(move |&xi| (e, xi)))
            .collect()
    }

    /// Coordinates at [`Self::nodes`], one row per point, and their derivatives by the
    /// reference coordinate of the element.
    pub fn positions(&self, z: &[f64], alpha: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut x, mut dx) = (Vec::new(), Vec::new());
        for e in 0..self.layout.elements[alpha] {
            for shape in &self.element.shapes {
                x.extend(self.combine(z, alpha, e, &shape.values));
                dx.extend(self.combine(z, alpha, e, &shape.derivatives));
            }
        }
        (x, dx)
    }

    /// Offsets of all blocks, and whether a block is a position of the path.
    fn rigid_blocks(&self) -> Vec<(usize, bool)> {
        let layout = &self.layout;
        let mut blocks = vec![(0, true)];
        for alpha in 0..2 {
            for e in 0..layout.elements[alpha] {
                blocks.push((layout.vertex_offset(alpha, e + 1), true));
                blocks.extend(
                    (0..layout.degree - 1).map(|b| (layout.bubble_offset(alpha, e, b), false)),
                );
            }
        }
        blocks
    }

    /// Straight panels through the seed geometries.
    pub fn seed(
        &self,
        seed: &LobattoGoldenSeed,
        period: f64,
        min_split: f64,
    ) -> Result<Vec<f64>, SiError> {
        let d = self.layout.dim;
        let turning = seed_turning_points(seed, d, period, min_split)?;
        let mut z = vec![0.0; self.layout.n_coord + 1];
        z[..d].copy_from_slice(&seed.hop);
        for (alpha, end) in turning.into_iter().enumerate() {
            let mut fraction = 0.0;
            for (element, share) in self.shares[alpha].iter().enumerate() {
                fraction += share;
                let offset = self.layout.vertex_offset(alpha, element + 1);
                for a in 0..d {
                    z[offset + a] = seed.hop[a] + fraction * (end[a] - seed.hop[a]);
                }
            }
        }
        z[self.layout.n_coord] = seed.tau;
        Ok(z)
    }

    /// Panel times of [`Self::nodes`], from zero at the hop.
    pub fn times(&self, z: &[f64], period: f64, alpha: usize) -> Vec<f64> {
        let mut start = 0.0;
        let mut times = Vec::with_capacity(self.shares[alpha].len() * self.element.nodes.len());
        for element in 0..self.shares[alpha].len() {
            let (h, _) = self.element_length(z, period, alpha, element);
            times.extend(
                self.element
                    .nodes
                    .iter()
                    .map(|xi| start + h * 0.5 * (xi + 1.0)),
            );
            start += h;
        }
        times
    }

    /// Orthonormal rigid motions of the path of a free molecule.
    pub fn rigid_basis(&self, z: &[f64], masses: &[f64]) -> Result<Array2<f64>, SiError> {
        let blocks = self.rigid_blocks();
        orthonormal_columns(&path_rigid_generators(
            z,
            masses,
            &blocks,
            self.layout.n_coord,
        )?)
    }
}

/// Turning points of a seed, and the hop where the seed has none. Every
/// geometry has to have `d` coordinates and the split has to be allowed.
pub(super) fn seed_turning_points(
    seed: &LobattoGoldenSeed,
    d: usize,
    period: f64,
    min_split: f64,
) -> Result<[&[f64]; 2], SiError> {
    let turning = [
        seed.turning_reactant.as_ref().unwrap_or(&seed.hop),
        seed.turning_product.as_ref().unwrap_or(&seed.hop),
    ];
    for geometry in [&seed.hop, &seed.reactant, turning[0], turning[1]] {
        if geometry.len() != d {
            return Err(SiError::golden(GoldenRefusal::SeedLength {
                expected: d,
                found: geometry.len(),
            }));
        }
    }
    if !split_allowed(seed.tau, period, min_split) {
        return Err(SiError::golden(GoldenRefusal::DegenerateSplit {
            tau: seed.tau,
            period,
        }));
    }
    Ok([turning[0], turning[1]])
}

/// True when neither duration is a fraction below `min_split` of the period.
pub(super) fn split_allowed(tau: f64, period: f64, min_split: f64) -> bool {
    tau.is_finite() && tau.abs().min((period - tau).abs()) >= min_split * period
}

/// Path points of one panel, element by element from the hop to the turning
/// point, and the surface there.
#[derive(Debug, Clone)]
pub(crate) struct PanelSamples {
    /// Coordinates, one row per point.
    pub x: Vec<f64>,
    /// Derivative of the coordinates by the reference coordinate of the element.
    pub dx: Vec<f64>,
    pub energy: Vec<f64>,
    pub gradient: Vec<f64>,
}

pub(crate) type OrbitSamples = [PanelSamples; 2];

/// `sum_a m_a v_a^2`.
pub(super) fn weighted_square(masses: &[f64], v: &[f64]) -> f64 {
    masses.iter().zip(v).map(|(m, v)| m * v * v).sum()
}

/// Action of a sampled path and its first derivatives by the path coordinates and `tau`.
pub(super) fn assemble_gradient(
    masses: &[f64],
    period: f64,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
) -> ActionGradient {
    let d = mesh.layout.dim;
    let n = mesh.layout.n_coord;
    let quadrature = mesh.element.nodes.len();
    let mut gradient = vec![0.0; n + 1];
    let (mut action, mut tau_terms) = (Vec::new(), Vec::new());
    let mut tau_magnitude = 0.0;
    for (alpha, panel) in samples.iter().enumerate() {
        for e in 0..mesh.layout.elements[alpha] {
            let (h, dh) = mesh.element_length(z, period, alpha, e);
            let offsets = mesh.layout.element_offsets(alpha, e);
            let (mut kinetic, mut potential) = (0.0, 0.0);
            for (q, shape) in mesh.element.shapes.iter().enumerate() {
                let point = e * quadrature + q;
                let w = mesh.element.weights[q];
                let dx = &panel.dx[point * d..(point + 1) * d];
                let force = &panel.gradient[point * d..(point + 1) * d];
                kinetic += w * (2.0 / h) * weighted_square(masses, dx);
                potential += w * h * panel.energy[point];
                for (i, &offset) in offsets.iter().enumerate() {
                    let momentum = 4.0 * w / h * shape.derivatives[i];
                    let load = w * h * shape.values[i];
                    for a in 0..d {
                        gradient[offset + a] += momentum * masses[a] * dx[a] + load * force[a];
                    }
                }
            }
            action.extend([kinetic, potential]);
            tau_terms.push(dh * (potential - kinetic) / h);
            tau_magnitude += (dh / h).abs() * (potential.abs() + kinetic.abs());
        }
    }
    gradient[n] = exact_sum_f64(&tau_terms);
    ActionGradient {
        action: exact_sum_f64(&action),
        gradient,
        tau_magnitude,
    }
}

/// Second derivatives of the action by the path coordinates and `tau`.
/// `curvatures[alpha][point]` is the Cartesian Hessian at a sampled point.
///
/// Refused with [`SiError::Memory`] when the system has not enough memory for the matrix.
pub(super) fn assemble_hessian(
    masses: &[f64],
    period: f64,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    curvatures: &[Vec<Vec<f64>>; 2],
    free: bool,
) -> Result<PathHessian, SiError> {
    let (d, n) = (mesh.layout.dim, mesh.layout.n_coord);
    let large = path_hessian::is_large(n);
    let durations = mesh.half_durations(z, period);
    let long = |alpha: usize| path_hessian::is_long(&curvatures[alpha], masses, durations[alpha]);
    if (large || long(0) || long(1)) && !free && path_hessian::all_diagonal(curvatures, d) {
        let separate = SeparateHessian::new(d, n);
        return Ok(assemble(
            separate, masses, period, mesh, z, samples, curvatures,
        ));
    }
    let elements = mesh.layout.elements.iter().sum();
    if large {
        path_hessian::require_elements(d, (mesh.layout.degree - 1) * d, elements)?;
        let blocks = ElementHessian::new(&mesh.layout);
        return Ok(assemble(
            blocks, masses, period, mesh, z, samples, curvatures,
        ));
    }
    path_hessian::require_memory(d, n, elements)?;
    let whole = Whole::new(n);
    Ok(assemble(
        whole, masses, period, mesh, z, samples, curvatures,
    ))
}

pub(super) fn assemble<E: Entries>(
    mut hessian: E,
    masses: &[f64],
    period: f64,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    curvatures: &[Vec<Vec<f64>>; 2],
) -> PathHessian {
    let d = mesh.layout.dim;
    let quadrature = mesh.element.nodes.len();
    let mut tau_terms = Vec::new();
    for (alpha, panel) in samples.iter().enumerate() {
        for e in 0..mesh.layout.elements[alpha] {
            let (h, dh) = mesh.element_length(z, period, alpha, e);
            let offsets = mesh.layout.element_offsets(alpha, e);
            let mut kinetic = 0.0;
            for (q, shape) in mesh.element.shapes.iter().enumerate() {
                let point = e * quadrature + q;
                let w = mesh.element.weights[q];
                let dx = &panel.dx[point * d..(point + 1) * d];
                let gradient = &panel.gradient[point * d..(point + 1) * d];
                let curvature = &curvatures[alpha][point];
                kinetic += w * (2.0 / h) * weighted_square(masses, dx);
                for (i, &row) in offsets.iter().enumerate() {
                    let (value, slope) = (shape.values[i], shape.derivatives[i]);
                    for a in 0..d {
                        let change =
                            value * gradient[a] - 4.0 / (h * h) * slope * masses[a] * dx[a];
                        hessian.add_time(row + a, w * dh * change);
                    }
                    for (j, &column) in offsets.iter().enumerate() {
                        let stiffness = 4.0 * w / h * slope * shape.derivatives[j];
                        let load = w * h * value * shape.values[j];
                        let at = ShapePair {
                            element: alpha * mesh.layout.elements[0] + e,
                            shapes: [i, j],
                            offsets: [row, column],
                        };
                        hessian.add_shapes(&at, stiffness, masses, load, curvature);
                    }
                }
            }
            tau_terms.push(2.0 * (dh / h).powi(2) * kinetic);
        }
    }
    hessian.finish(exact_sum_f64(&tau_terms))
}

/// Rigid translations and rotations of a whole path, one column per motion.
///
/// A position block moves by `t + axis x (x - c)` about the centre of mass `c`
/// of the hop. A bubble block is a difference of positions, so it only rotates.
/// Every position has to have the rigid symmetry of the hop.
pub(super) fn path_rigid_generators(
    z: &[f64],
    masses: &[f64],
    blocks: &[(usize, bool)],
    length: usize,
) -> Result<Array2<f64>, SiError> {
    let d = masses.len();
    let hop = &z[..d];
    let symmetry = cartesian_rigid_symmetry(hop, masses, 3)?;
    let axes = rotation_axes(hop, masses, symmetry.rotations)?;
    let center = mass_center(hop, masses)?;
    let mut generators = Array2::<f64>::zeros((length, 3 + axes.len()));
    for &(offset, is_position) in blocks {
        let block = &z[offset..offset + d];
        if is_position && cartesian_rigid_symmetry(block, masses, 3)? != symmetry {
            return Err(SiError::value(
                "the points of a path have to share one rigid symmetry",
            ));
        }
        let origin = if is_position { center } else { [0.0; 3] };
        for (atom, point) in block.chunks_exact(3).enumerate() {
            let row = offset + 3 * atom;
            let r = [
                point[0] - origin[0],
                point[1] - origin[1],
                point[2] - origin[2],
            ];
            if is_position {
                for axis in 0..3 {
                    generators[[row + axis, axis]] = 1.0;
                }
            }
            for (k, w) in axes.iter().enumerate() {
                generators[[row, 3 + k]] = w[1] * r[2] - w[2] * r[1];
                generators[[row + 1, 3 + k]] = w[2] * r[0] - w[0] * r[2];
                generators[[row + 2, 3 + k]] = w[0] * r[1] - w[1] * r[0];
            }
        }
    }
    Ok(generators)
}

/// Orthonormal basis of the columns of `a`, which have to be independent.
pub(super) fn orthonormal_columns(a: &Array2<f64>) -> Result<Array2<f64>, SiError> {
    let (rows, columns) = a.dim();
    let (basis, rank) = linalg::orthonormal_span(&row_major(a), rows, columns)?;
    if rank != columns {
        return Err(SiError::runtime(
            "the rigid motions of the path are dependent",
        ));
    }
    from_row_major(rows, columns, basis)
}

/// Second derivative by `tau` of the action with the path relaxed.
///
/// The orthonormal rigid motions of a free molecule border the system, so the
/// relaxation has no rigid part. The action has to be a maximum in `tau`.
pub(super) fn total_time_curvature(
    hessian: &PathHessian,
    rigid: Option<&Array2<f64>>,
) -> Result<f64, SiError> {
    Ok(time_relaxation(hessian, rigid)?.0)
}

/// First and second derivative by `tau` of the action with the path relaxed, from its
/// `gradient` close to the relaxed path. What is left of the gradient by the coordinates
/// enters to first order.
pub(super) fn total_time_derivatives(
    gradient: &[f64],
    hessian: &PathHessian,
    rigid: Option<&Array2<f64>>,
) -> Result<[f64; 2], SiError> {
    let (curvature, relaxation) = time_relaxation(hessian, rigid)?;
    let n = relaxation.len();
    let slope = gradient[n] - exact_dot_f64(&gradient[..n], &relaxation);
    Ok([slope, curvature])
}

/// [`total_time_curvature`], and the change `H_cc^-1 h_ct` of the relaxed coordinates with
/// a shorter `tau`.
fn time_relaxation(
    hessian: &PathHessian,
    rigid: Option<&Array2<f64>>,
) -> Result<(f64, Vec<f64>), SiError> {
    let hessian = match hessian {
        PathHessian::Whole(whole) => whole,
        PathHessian::Separate(separate) => {
            let (curvature, relaxation) = separate.relaxation()?;
            return Ok((maximum(curvature)?, relaxation));
        }
        PathHessian::Elements(elements) => {
            let (curvature, relaxation) = elements.relaxation(rigid)?;
            return Ok((maximum(curvature)?, relaxation));
        }
    };
    let n = hessian.nrows() - 1;
    let size = n + rigid.map_or(0, Array2::ncols);
    let block = hessian.slice(s![..n, ..n]);
    let mut system = Array2::<f64>::zeros((size, size));
    system.slice_mut(s![..n, ..n]).assign(&block);
    if let Some(basis) = rigid {
        let scale = block.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let border = basis * scale;
        system.slice_mut(s![..n, n..]).assign(&border);
        system.slice_mut(s![n.., ..n]).assign(&border.t());
    }
    let coupling = hessian.slice(s![..n, n]).to_vec();
    let mut load = coupling.clone();
    load.resize(size, 0.0);
    let mut relaxation = linalg::solve(&linalg::into_row_major(system), size, &load)?;
    relaxation.truncate(n);
    let curvature = hessian[[n, n]] - exact_dot_f64(&coupling, &relaxation);
    Ok((maximum(curvature)?, relaxation))
}

/// The second derivative by `tau` of an action that is a maximum in it.
fn maximum(curvature: f64) -> Result<f64, SiError> {
    if curvature.is_finite() && curvature < 0.0 {
        Ok(curvature)
    } else {
        Err(SiError::golden(GoldenRefusal::NonMaximumCurvature {
            curvature,
        }))
    }
}

/// Second derivative of the action by `tau`, and what it leaves for the determinant.
///
/// With the block `A` of the hop and `c`, `s` for its coupling to `tau` and for `tau`
/// itself, both with the rest of the path relaxed,
/// ```text
/// det [A c; c^T s] = det(A) (s - c^T A^-1 c) = s det(A - c c^T / s).
/// ```
/// The first form has the hop relaxed and the second one has it held. `A` is singular
/// when both surfaces are flat or straight along one direction, such as two lines that
/// cross, and only the second form exists there.
#[derive(Debug, Clone)]
pub(crate) struct TimeCurvature {
    /// `S''` with the hop relaxed, or `s`.
    pub value: f64,
    /// `c` by the Cartesian coordinates of the hop, when the hop is held.
    pub hop_coupling: Option<Vec<f64>>,
}

impl From<f64> for TimeCurvature {
    fn from(value: f64) -> Self {
        Self {
            value,
            hop_coupling: None,
        }
    }
}

impl TimeCurvature {
    /// The hop held, from the second derivatives of the action.
    pub(super) fn with_hop_held(hessian: &PathHessian, d: usize) -> Result<Self, SiError> {
        let (value, hop_coupling) = match hessian {
            PathHessian::Separate(separate) => separate.at_held_hop()?,
            PathHessian::Elements(elements) => elements.at_held_hop()?,
            PathHessian::Whole(hessian) => {
                let n = hessian.nrows() - 1;
                let rest = hessian.slice(s![d..n, d..n]).to_owned();
                let load = hessian.slice(s![d..n, n]).to_vec();
                let relaxation = linalg::solve(&linalg::into_row_major(rest), n - d, &load)?;
                let value = hessian[[n, n]] - exact_dot_f64(&load, &relaxation);
                let hop_coupling = (0..d)
                    .map(|a| {
                        let row = hessian.slice(s![a, d..n]).to_vec();
                        hessian[[a, n]] - exact_dot_f64(&row, &relaxation)
                    })
                    .collect();
                (value, hop_coupling)
            }
        };
        // `sweep_path` has the number of unstable fluctuations that belongs to either sign.
        if value.is_finite() && value != 0.0 {
            Ok(Self {
                value,
                hop_coupling: Some(hop_coupling),
            })
        } else {
            Err(SiError::golden(GoldenRefusal::NonMaximumCurvature {
                curvature: value,
            }))
        }
    }

    /// `-M^-1/2 c c^T M^-1/2 / 2 s`, what a held hop adds to `S_+`. The boundary
    /// operators belong to half of the action.
    pub fn on_hop(&self, masses: &[f64]) -> Option<Array2<f64>> {
        let coupling = self.hop_coupling.as_ref()?;
        let weighted: Vec<f64> = coupling
            .iter()
            .zip(masses)
            .map(|(c, m)| c / m.sqrt())
            .collect();
        let d = masses.len();
        Some(Array2::from_shape_fn((d, d), |(a, b)| {
            -weighted[a] * weighted[b] / (2.0 * self.value)
        }))
    }
}

/// [`TimeCurvature`] of a sampled path. `curvatures[alpha][point]` is the Cartesian
/// Hessian at a sampled point.
#[allow(clippy::too_many_arguments)]
pub(super) fn path_time_curvature(
    masses: &[f64],
    period: f64,
    mesh: &PanelMesh,
    z: &[f64],
    samples: &OrbitSamples,
    curvatures: &[Vec<Vec<f64>>; 2],
    free: bool,
    hop_held: bool,
) -> Result<TimeCurvature, SiError> {
    let hessian = assemble_hessian(masses, period, mesh, z, samples, curvatures, free)?;
    if hop_held {
        return TimeCurvature::with_hop_held(&hessian, mesh.layout.dim);
    }
    let rigid = free.then(|| mesh.rigid_basis(z, masses)).transpose()?;
    Ok(total_time_curvature(&hessian, rigid.as_ref())?.into())
}

/// Full-period action of a two-panel Lobatto path.
pub(super) struct LobattoAction<'a, R, P> {
    pub pair: &'a mut DiabaticPair<R, P>,
    pub mesh: &'a PanelMesh,
    pub free_cartesian: bool,
    /// Source of the surface Hessians in the Newton matrix.
    pub curvature: Curvature<'a>,
    pub calls: SurfaceCalls,
}

impl<R: Pes, P: Pes> LobattoAction<'_, R, P> {
    fn sample_panel(&mut self, z: &[f64], alpha: usize) -> Result<PanelSamples, SiError> {
        let (x, dx) = self.mesh.positions(z, alpha);
        let d = self.mesh.layout.dim;
        let (energy, gradient) =
            surface_gradients(surface(self.pair, alpha), &x, d, &mut self.calls)?;
        Ok(PanelSamples {
            x,
            dx,
            energy,
            gradient,
        })
    }
}

impl<R: Pes, P: Pes> DiscreteAction for LobattoAction<'_, R, P> {
    type Samples = OrbitSamples;

    fn period(&self) -> f64 {
        self.pair.period
    }

    fn hbar(&self) -> f64 {
        self.pair.hbar
    }

    fn sample(&mut self, z: &[f64]) -> Result<OrbitSamples, SiError> {
        Ok([self.sample_panel(z, 0)?, self.sample_panel(z, 1)?])
    }

    fn gradient(&self, z: &[f64], samples: &OrbitSamples) -> ActionGradient {
        assemble_gradient(&self.pair.masses, self.pair.period, self.mesh, z, samples)
    }

    fn hessian(&mut self, z: &[f64], samples: &OrbitSamples) -> Result<PathHessian, SiError> {
        // The surface's own Hessian is the exact Jacobian and stays as it is.
        let complete = self.free_cartesian && !matches!(self.curvature, Curvature::Surface);
        let curvatures = orbit_hessians(
            self.pair,
            self.mesh,
            z,
            samples,
            self.curvature,
            complete,
            &mut self.calls,
        )?;
        if matches!(self.curvature, Curvature::Surrogate) {
            // The next samples are true gradients of the path.
            set_phase(self.pair, Phase::Orbit);
        }
        assemble_hessian(
            &self.pair.masses,
            self.pair.period,
            self.mesh,
            z,
            samples,
            &curvatures,
            self.free_cartesian,
        )
    }

    fn rigid_basis(&self, z: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        self.free_cartesian
            .then(|| self.mesh.rigid_basis(z, &self.pair.masses))
            .transpose()
    }

    fn has_exact_hessian(&self) -> bool {
        matches!(self.curvature, Curvature::Surface)
    }
}
