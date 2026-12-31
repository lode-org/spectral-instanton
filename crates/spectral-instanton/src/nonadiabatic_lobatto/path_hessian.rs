//! Second derivatives of the action of a path, in one matrix or in smaller ones.
//!
//! A path of `m` shapes in `d` coordinates has `n = d m` unknowns and `tau`, and the matrix
//! of its second derivatives has `(n + 1)^2` numbers. This matrix and its eigenvectors are
//! most of the memory of a path.
//!
//! Many surfaces do not couple their coordinates. The normal modes of a harmonic bath are
//! the common example. Their Hessians are diagonal, and only `tau` connects the coordinates
//! of the path:
//! ```text
//!     [ A_1             b_1 ]
//! H = [       ...       ... ]
//!     [            A_d  b_d ]
//!     [ b_1^T ... b_d^T  s  ]
//! ```
//! The blocks `A_a` have `d m^2` numbers together. With their eigenvectors `V`, eigenvalues
//! `lambda`, `beta = V^T b` and `gamma = V^T g`, the step of the iteration follows from one
//! complex number `q`, because `(H^2 + mu)^-1 H` is the real part of `(H + i sqrt(mu))^-1`:
//! ```text
//! q = s + i sqrt(mu) - sum beta^2 / (lambda + i sqrt(mu)),
//! x_tau = (g_tau - sum beta gamma / (lambda + i sqrt(mu))) / q,
//! x = V (gamma - beta x_tau) / (lambda + i sqrt(mu)).
//! ```
//!
//! Where the surfaces couple their coordinates, the elements of the path still have blocks of
//! their own, see [`super::element_hessian`].
//!
//! All forms solve the same equations, but not with the same rounding. The blocks are used
//! where one array of the whole matrix would be larger than [`LARGEST_ARRAY`], so the rates
//! of smaller paths keep all their digits. Those of the coordinates are also used for a long
//! path whose determinant treats the coordinates one by one, see [`LARGEST_PANEL`].

use faer::c64;
use ndarray::{s, Array2};
use rgsafemath_core::{blue_norm2, exact_dot_f64};

use super::dense::{row_major, symmetrize_in_place};
use super::element_hessian::ElementHessian;
use crate::error::SiError;
use crate::linalg;
use crate::memory;

/// Bytes of the Hessians at all nodes of the determinant of a panel from which coordinates that
/// are not coupled are treated one by one. A soft coordinate needs a small part of the elements
/// of the stiffest one, so this takes much less time.
pub(super) const LARGEST_PANEL: f64 = 1e9;
/// Phase and nodes of an element of the determinant with the usual options.
const ELEMENT: [f64; 2] = [2.5, 12.0];
/// Bytes of the whole matrix from which the coordinates or the elements have blocks of their
/// own. With [`ARRAYS_AT_ONCE`] this keeps a path of many modes near half a gigabyte.
pub(super) const LARGEST_ARRAY: f64 = 4e7;
/// Bytes of an array from which the system is asked whether it has enough memory. The work with
/// a smaller one is about as short as the question.
const ASKED_FROM: f64 = 1e7;
/// Matrices of the size of the whole one that its eigenvectors need at the same time. Itself, a
/// copy and the result are three of them. The others belong to the refinement that
/// `rgsaddle::eigensolve::faer_eigh` adds where the first result is not accurate enough.
const ARRAYS_AT_ONCE: f64 = 13.0;
/// Copies of the Hessians along a path that a rate and its error need at the same time.
const HESSIANS_AT_ONCE: f64 = 5.0;

const NUMBER: usize = size_of::<f64>();

/// Whether every one of these row-major Hessians is diagonal.
pub(super) fn all_diagonal(hessians: &[Vec<Vec<f64>>; 2], d: usize) -> bool {
    hessians
        .iter()
        .flatten()
        .all(|hessian| is_diagonal(hessian, d))
}

fn is_diagonal(hessian: &[f64], d: usize) -> bool {
    hessian.chunks_exact(d).enumerate().all(|(a, row)| {
        row[..a]
            .iter()
            .chain(&row[a + 1..])
            .all(|value| *value == 0.0)
    })
}

/// The diagonal of a row-major Hessian that has no other entries.
pub(super) fn only_diagonal(hessian: &[f64], d: usize) -> Result<Vec<f64>, SiError> {
    if is_diagonal(hessian, d) {
        Ok(hessian.iter().step_by(d + 1).copied().collect())
    } else {
        Err(SiError::runtime(
            "a surface couples its coordinates between points of the path where it does not",
        ))
    }
}

/// Whether the determinant of a panel of `duration` with these diagonal Hessians is longer than
/// [`LARGEST_PANEL`].
pub(super) fn is_long(hessians: &[Vec<f64>], masses: &[f64], duration: f64) -> bool {
    let d = masses.len();
    let stiffest = hessians
        .iter()
        .flat_map(|hessian| hessian.iter().step_by(d + 1).zip(masses))
        .map(|(value, mass)| value.abs() / mass)
        .fold(0.0, f64::max);
    let [phase, nodes] = ELEMENT;
    duration.abs() * stiffest.sqrt() / phase * nodes * bytes(d) > LARGEST_PANEL
}

/// Whether the matrix of a path with `unknowns` and `tau` is larger than [`LARGEST_ARRAY`].
pub(super) fn is_large(unknowns: usize) -> bool {
    bytes(unknowns + 1) > LARGEST_ARRAY
}

/// Bytes of a square matrix.
pub(super) fn bytes(rows: usize) -> f64 {
    (rows as f64).powi(2) * NUMBER as f64
}

/// Refuses the Hessians at `points` of a path in `d` coordinates when the system has not
/// enough memory for them and for what is made of them.
pub(super) fn require_hessians(d: usize, points: usize) -> Result<(), SiError> {
    let one = points as f64 * bytes(d);
    if one <= ASKED_FROM {
        return Ok(());
    }
    memory::require((HESSIANS_AT_ONCE * one) as usize, || {
        format!(
            "a path in {d} coordinates with the Hessian of a surface at each of {points} points"
        )
    })
}

/// Refuses the whole matrix of a path of `d` coordinates on `elements` when the system has
/// not enough memory for it.
pub(super) fn require_memory(d: usize, unknowns: usize, elements: usize) -> Result<(), SiError> {
    let one = bytes(unknowns + 1);
    if one <= ASKED_FROM {
        return Ok(());
    }
    memory::require((ARRAYS_AT_ONCE * one) as usize, || {
        format!(
            "a path in {d} coupled coordinates on {elements} elements has {unknowns} unknowns, and \
             the matrix of their second derivatives"
        )
    })
}

/// Refuses a path of `d` coordinates on elements with `bubbles` unknowns each when the system
/// has not enough memory for the blocks of its second derivatives.
pub(super) fn require_elements(d: usize, bubbles: usize, elements: usize) -> Result<(), SiError> {
    let one = bytes(bubbles);
    if one <= ASKED_FROM {
        return Ok(());
    }
    // The block, its eigenvectors, and the coupling to both vertices before and after them.
    let each = 2.0 * one + 4.0 * (bubbles * d * NUMBER) as f64;
    memory::require(
        (elements as f64 * each + ARRAYS_AT_ONCE * one) as usize,
        || {
            format!(
                "a path in {d} coupled coordinates on {elements} elements has {bubbles} unknowns \
                 inside each of them, and the matrices of their second derivatives"
            )
        },
    )
}

/// Second derivatives of an action by the path coordinates and by `tau`, the last variable.
pub(super) enum PathHessian {
    Whole(Array2<f64>),
    Separate(SeparateHessian),
    Elements(ElementHessian),
}

impl From<Array2<f64>> for PathHessian {
    fn from(whole: Array2<f64>) -> Self {
        Self::Whole(whole)
    }
}

impl PathHessian {
    /// `sum_j |h_ij z_j|` of every row.
    pub fn magnitudes(&self, z: &[f64]) -> Vec<f64> {
        let size = |h: &f64, value: &f64| (h * value).abs();
        match self {
            Self::Whole(whole) => whole
                .rows()
                .into_iter()
                .map(|row| row.iter().zip(z).map(|(h, value)| size(h, value)).sum())
                .collect(),
            Self::Separate(separate) => {
                let d = separate.dim();
                let mut sums = vec![0.0; z.len()];
                let last = z.len() - 1;
                for (a, (block, coupling)) in separate.parts().enumerate() {
                    for (k, (row, coupling)) in block.rows().into_iter().zip(coupling).enumerate() {
                        let own = z[a..last].iter().step_by(d);
                        let own: f64 = row.iter().zip(own).map(|(h, value)| size(h, value)).sum();
                        sums[k * d + a] = own + size(coupling, &z[last]);
                        sums[last] += size(coupling, &z[k * d + a]);
                    }
                }
                sums[last] += size(&separate.time, &z[last]);
                sums
            }
            Self::Elements(elements) => elements.magnitudes(z),
        }
    }

    /// Decouples `tau`, and gives it a second derivative of its own.
    pub fn hold_time(&mut self, period: f64) {
        let own = |first: f64| first.abs() / period.powi(2);
        match self {
            Self::Whole(whole) => {
                let last = whole.nrows() - 1;
                let own = own(whole[[0, 0]]);
                whole.row_mut(last).fill(0.0);
                whole.column_mut(last).fill(0.0);
                whole[[last, last]] = own;
            }
            Self::Separate(separate) => {
                separate.coupling.fill(0.0);
                separate.time = own(separate.blocks[0][[0, 0]]);
            }
            Self::Elements(elements) => elements.hold_time(own),
        }
    }
}

/// Second derivatives where the coordinates `a` of the surfaces are not coupled. The path
/// has the shape `k` of the coordinate `a` at the position `k d + a`.
pub(super) struct SeparateHessian {
    /// Between the shapes of each coordinate.
    blocks: Vec<Array2<f64>>,
    /// Between `tau` and the shapes, a row for each coordinate.
    coupling: Array2<f64>,
    time: f64,
}

/// Two shapes of one element, those of the rows and of the columns.
pub(super) struct ShapePair {
    /// Number of the element, with those of the product after those of the reactant.
    pub element: usize,
    /// In the order of [`super::mesh::PanelLayout::element_offsets`].
    pub shapes: [usize; 2],
    /// Their positions in the path.
    pub offsets: [usize; 2],
}

/// Where the second derivatives of a path are added up.
pub(super) trait Entries {
    /// Adds `stiffness masses + load curvature` to the derivative by two shapes, with the
    /// row-major `curvature` of the surface.
    fn add_shapes(
        &mut self,
        at: &ShapePair,
        stiffness: f64,
        masses: &[f64],
        load: f64,
        curvature: &[f64],
    );
    /// Adds to the derivative by a path coordinate and `tau`.
    fn add_time(&mut self, row: usize, value: f64);
    /// The derivatives with the one by `tau` alone.
    fn finish(self, time: f64) -> PathHessian;
}

/// Entries of the whole matrix.
pub(super) struct Whole {
    matrix: Array2<f64>,
}

impl Whole {
    pub fn new(unknowns: usize) -> Self {
        Self {
            matrix: Array2::zeros((unknowns + 1, unknowns + 1)),
        }
    }
}

impl Entries for Whole {
    fn add_shapes(
        &mut self,
        at: &ShapePair,
        stiffness: f64,
        masses: &[f64],
        load: f64,
        curvature: &[f64],
    ) {
        let d = masses.len();
        let [row, column] = at.offsets;
        for (a, mass) in masses.iter().enumerate() {
            self.matrix[[row + a, column + a]] += stiffness * mass;
            for b in 0..d {
                self.matrix[[row + a, column + b]] += load * curvature[a * d + b];
            }
        }
    }

    fn add_time(&mut self, row: usize, value: f64) {
        let last = self.matrix.nrows() - 1;
        self.matrix[[row, last]] += value;
    }

    fn finish(mut self, time: f64) -> PathHessian {
        let n = self.matrix.nrows() - 1;
        let coupling = self.matrix.slice(s![..n, n]).to_owned();
        self.matrix.slice_mut(s![n, ..n]).assign(&coupling);
        self.matrix[[n, n]] = time;
        symmetrize_in_place(&mut self.matrix);
        PathHessian::Whole(self.matrix)
    }
}

impl SeparateHessian {
    pub fn new(d: usize, unknowns: usize) -> Self {
        let shapes = unknowns / d;
        Self {
            blocks: vec![Array2::zeros((shapes, shapes)); d],
            coupling: Array2::zeros((d, shapes)),
            time: 0.0,
        }
    }

    fn dim(&self) -> usize {
        self.blocks.len()
    }

    /// Block and coupling to `tau` of each coordinate.
    fn parts(&self) -> impl Iterator<Item = (&Array2<f64>, ndarray::ArrayView1<'_, f64>)> {
        self.blocks.iter().zip(self.coupling.rows())
    }

    /// `D H D / hbar` in the units of the iteration, with `period` for `tau`.
    pub fn scaled(mut self, period: f64, hbar: f64) -> Self {
        for block in &mut self.blocks {
            *block /= hbar;
        }
        self.coupling
            .map_inplace(|value| *value = *value / hbar * period);
        self.time = self.time / hbar * period * period;
        self
    }

    /// `H_cc^-1 h_ct` in the order of the path, and `h_tt - h_tc H_cc^-1 h_ct`.
    pub fn relaxation(&self) -> Result<(f64, Vec<f64>), SiError> {
        let d = self.dim();
        let mut relaxation = vec![0.0; self.coupling.len()];
        let mut load = relaxation.clone();
        for (a, (block, coupling)) in self.parts().enumerate() {
            let own = linalg::solve(&row_major(block), block.nrows(), &coupling.to_vec())?;
            for (k, (value, coupling)) in own.into_iter().zip(coupling).enumerate() {
                (relaxation[k * d + a], load[k * d + a]) = (value, *coupling);
            }
        }
        Ok((self.time - exact_dot_f64(&load, &relaxation), relaxation))
    }

    /// Second derivatives by `tau`, and by `tau` and the hop, with the rest of the path
    /// relaxed. The hop is the first shape.
    pub fn at_held_hop(&self) -> Result<(f64, Vec<f64>), SiError> {
        let (mut loads, mut relaxations) = (Vec::new(), Vec::new());
        let mut hop = Vec::with_capacity(self.dim());
        for (block, coupling) in self.parts() {
            let rest = block.slice(s![1.., 1..]).to_owned();
            let load = coupling.slice(s![1..]).to_vec();
            let relaxation = linalg::solve(&row_major(&rest), load.len(), &load)?;
            let row = block.slice(s![0, 1..]).to_vec();
            hop.push(coupling[0] - exact_dot_f64(&row, &relaxation));
            loads.extend(load);
            relaxations.extend(relaxation);
        }
        Ok((self.time - exact_dot_f64(&loads, &relaxations), hop))
    }
}

impl Entries for SeparateHessian {
    fn add_shapes(
        &mut self,
        at: &ShapePair,
        stiffness: f64,
        masses: &[f64],
        load: f64,
        curvature: &[f64],
    ) {
        let d = self.dim();
        let [row, column] = at.offsets.map(|offset| offset / d);
        for (a, (block, mass)) in self.blocks.iter_mut().zip(masses).enumerate() {
            block[[row, column]] += stiffness * mass;
            block[[row, column]] += load * curvature[a * (d + 1)];
        }
    }

    fn add_time(&mut self, row: usize, value: f64) {
        let d = self.dim();
        self.coupling[[row % d, row / d]] += value;
    }

    fn finish(mut self, time: f64) -> PathHessian {
        self.time = time;
        self.blocks.iter_mut().for_each(symmetrize_in_place);
        PathHessian::Separate(self)
    }
}

/// Eigenvectors of the blocks, with the gradient and the coupling to `tau` along them.
pub(super) struct SeparateSpectrum {
    /// Row-major eigenvectors of each block, one per column.
    vectors: Vec<Vec<f64>>,
    /// Eigenvalues, coupling and gradient along the eigenvectors, one block after another.
    values: Vec<f64>,
    coupling: Vec<f64>,
    gradient: Vec<f64>,
    time: f64,
    time_gradient: f64,
}

/// A damped step, with that of `tau` last.
pub(super) struct Response {
    pub step: Vec<f64>,
    /// What the linear model leaves of the gradient.
    pub left: Vec<f64>,
}

impl SeparateSpectrum {
    pub fn new(hessian: &SeparateHessian, gradient: &[f64]) -> Result<Self, SiError> {
        let d = hessian.dim();
        let n = gradient.len() - 1;
        let mut spectrum = Self {
            vectors: Vec::with_capacity(d),
            values: Vec::with_capacity(n),
            coupling: Vec::with_capacity(n),
            gradient: Vec::with_capacity(n),
            time: hessian.time,
            time_gradient: gradient[n],
        };
        for (a, (block, coupling)) in hessian.parts().enumerate() {
            let own: Vec<f64> = gradient[a..n].iter().step_by(d).copied().collect();
            let shapes = own.len();
            let (values, vectors) = linalg::eigh(&row_major(block), shapes)?;
            spectrum.values.extend(values);
            spectrum.coupling.extend(linalg::apply_qt(
                &vectors,
                shapes,
                shapes,
                &coupling.to_vec(),
            ));
            spectrum
                .gradient
                .extend(linalg::apply_qt(&vectors, shapes, shapes, &own));
            spectrum.vectors.push(vectors);
        }
        Ok(spectrum)
    }

    /// Size of the largest eigenvalue of the whole matrix, within a factor of three.
    pub fn largest(&self) -> f64 {
        self.values
            .iter()
            .fold(self.time.abs(), |largest, value| largest.max(value.abs()))
            .max(blue_norm2(&self.coupling))
    }

    /// Length of the product with the gradient.
    pub fn slope(&self) -> f64 {
        let along = self.values.iter().zip(&self.coupling).zip(&self.gradient);
        let mut product: Vec<f64> = along
            .map(|((value, coupling), gradient)| value * gradient + coupling * self.time_gradient)
            .collect();
        product
            .push(exact_dot_f64(&self.coupling, &self.gradient) + self.time * self.time_gradient);
        blue_norm2(&product)
    }

    /// Whether the blocks and what is left for `tau` are regular.
    pub fn is_regular(&self) -> bool {
        let smallest = 1e-12 * self.largest();
        self.values.iter().all(|value| value.abs() > smallest)
            && self.time_pivot(0.0).re.abs() > smallest
    }

    fn time_pivot(&self, shift: f64) -> c64 {
        let along = self.values.iter().zip(&self.coupling);
        c64::new(self.time, shift)
            - along
                .map(|(value, coupling)| {
                    c64::new(coupling * coupling, 0.0) / c64::new(*value, shift)
                })
                .sum::<c64>()
    }

    /// `-(H^2 + mu)^-1 H g` for the damping `mu`.
    pub fn response(&self, damping: f64) -> Response {
        let shift = damping.sqrt();
        let along = || self.values.iter().zip(&self.coupling).zip(&self.gradient);
        let load: c64 = along()
            .map(|((value, coupling), gradient)| {
                c64::new(coupling * gradient, 0.0) / c64::new(*value, shift)
            })
            .sum();
        let time = (c64::new(self.time_gradient, 0.0) - load) / self.time_pivot(shift);
        let solution = along()
            .map(|((value, coupling), gradient)| {
                (c64::new(*gradient, 0.0) - time * *coupling) / c64::new(*value, shift)
            })
            .chain([time]);
        let (step, left) = solution.map(|x| (-x.re, shift * x.im)).unzip();
        Response { step, left }
    }

    /// Decrease of `|g|^2 / 2` in the linear model.
    pub fn predicted(&self, response: &Response) -> f64 {
        let squares = |values: &[f64]| -> f64 { values.iter().map(|value| value * value).sum() };
        let gradient = squares(&self.gradient) + self.time_gradient.powi(2);
        0.5 * (gradient - squares(&response.left))
    }

    /// A vector along the eigenvectors in the order of the path.
    pub fn in_path_order(&self, along: &[f64]) -> Vec<f64> {
        let d = self.vectors.len();
        let n = self.values.len();
        let shapes = n / d;
        let mut path = along.to_vec();
        for (a, (vectors, own)) in self
            .vectors
            .iter()
            .zip(along.chunks_exact(shapes))
            .enumerate()
        {
            let own = linalg::apply_q(vectors, shapes, shapes, own);
            for (k, value) in own.into_iter().enumerate() {
                path[k * d + a] = value;
            }
        }
        path
    }

    /// The lowest eigenvalue at fixed `tau`, and its eigenvector in the order of the path.
    pub fn lowest(&self) -> (f64, Vec<f64>) {
        let (at, value) = self
            .values
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or((0, f64::NAN), |(at, value)| (at, *value));
        let mut along = vec![0.0; self.values.len()];
        along[at] = 1.0;
        (value, self.in_path_order(&along))
    }
}
