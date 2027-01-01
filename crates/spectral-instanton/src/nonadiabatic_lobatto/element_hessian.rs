//! Second derivatives of the action of a path in one block for each element.
//!
//! The bubbles of an element are coupled to its two vertices and to `tau`, and to nothing
//! else. The vertices are a chain from one turning point through the hop to the other. With
//! `d` coordinates and elements of degree `p`, the blocks of `m` elements have about
//! `m ((p - 1) d)^2` numbers, and the whole matrix has `(m p d)^2`.
//!
//! The iteration needs `(H^2 + mu)^-1 H g`, the real part of `(H + i sqrt(mu))^-1 g`. The
//! shift is the same for all unknowns, so one set of eigenvectors `V` for the bubbles `A` of
//! each element serves every damping:
//! ```text
//! (A + i sqrt(mu))^-1 = V (lambda + i sqrt(mu))^-1 V^T.
//! ```
//! This removes the bubbles. The vertices follow one after another from the turning points to
//! the hop, in blocks of `d` rows. The last block has the hop, `tau` and the rigid motions of
//! a free molecule. A rigid motion moves the hop, so everything before it is regular.
//!
//! The rigid motions `Q` border the matrix. With the condition `Q^T x = 0` the solution is the
//! same as with the projector `1 - Q Q^T` on both sides of the matrix.

use std::borrow::Borrow;

use faer::linalg::matmul::matmul;
use faer::linalg::solvers::{PartialPivLu, Solve};
use faer::{c64, Accum, Mat, MatMut, MatRef, Par};
use ndarray::Array2;
use rgsafemath_core::{blue_norm2, exact_dot_f64};

use super::mesh::PanelLayout;
use super::path_hessian::{require_memory, Entries, PathHessian, Response, ShapePair};
use crate::error::SiError;
use crate::linalg;

/// What the solution of a regular matrix may leave of the right-hand side.
const LARGEST_REST: f64 = 1e-6;

struct Vertex {
    /// Its position in the path.
    first: usize,
    block: Mat<f64>,
}

struct Element {
    /// Its vertices on the side of the hop and of the turning point.
    ends: [usize; 2],
    /// Position of the first bubble in the path. The others follow it.
    first: usize,
    /// Between the two vertices, a row for each coordinate of the first one.
    link: Mat<f64>,
    /// Between the bubbles and both vertices, a row for each bubble.
    cross: Mat<f64>,
    bubbles: Mat<f64>,
}

/// Second derivatives of a path with the blocks of its elements.
pub(super) struct ElementHessian {
    d: usize,
    /// The hop first.
    vertices: Vec<Vertex>,
    /// Of both panels, each from the hop to its turning point.
    elements: Vec<Element>,
    /// Between `tau` and the path.
    coupling: Vec<f64>,
    time: f64,
}

fn symmetrize(a: &mut Mat<f64>) {
    for j in 0..a.ncols() {
        for i in 0..j {
            let mean = 0.5 * (a[(i, j)] + a[(j, i)]);
            (a[(i, j)], a[(j, i)]) = (mean, mean);
        }
    }
}

/// `y += factor a x`.
fn add_product<T: faer::traits::ComplexField>(
    y: MatMut<'_, T>,
    a: MatRef<'_, T>,
    x: MatRef<'_, T>,
    factor: T,
) {
    matmul(y, Accum::Add, a, x, factor, Par::Seq);
}

fn product(a: MatRef<'_, f64>, x: MatRef<'_, f64>) -> Mat<f64> {
    let mut y = Mat::zeros(a.nrows(), x.ncols());
    add_product(y.as_mut(), a, x, 1.0);
    y
}

fn norm(a: &Mat<f64>) -> f64 {
    let columns: Vec<f64> = (0..a.ncols())
        .map(|j| blue_norm2(a.col_as_slice(j)))
        .collect();
    blue_norm2(&columns)
}

impl ElementHessian {
    pub fn new(layout: &PanelLayout) -> Self {
        let (d, bubbles) = (layout.dim, (layout.degree - 1) * layout.dim);
        let vertex = |first| Vertex {
            first,
            block: Mat::zeros(d, d),
        };
        let mut vertices = vec![vertex(0)];
        let mut elements = Vec::new();
        for alpha in 0..2 {
            let mut inner = 0;
            for e in 0..layout.elements[alpha] {
                let offsets = layout.element_offsets(alpha, e);
                let outer = vertices.len();
                vertices.push(vertex(offsets[1]));
                elements.push(Element {
                    ends: [inner, outer],
                    first: offsets[2],
                    link: Mat::zeros(d, d),
                    cross: Mat::zeros(bubbles, 2 * d),
                    bubbles: Mat::zeros(bubbles, bubbles),
                });
                inner = outer;
            }
        }
        Self {
            d,
            vertices,
            elements,
            coupling: vec![0.0; layout.n_coord],
            time: 0.0,
        }
    }

    fn blocks_mut(&mut self) -> impl Iterator<Item = &mut Mat<f64>> {
        let vertices = self.vertices.iter_mut().map(|vertex| &mut vertex.block);
        let elements = self.elements.iter_mut();
        vertices.chain(elements.flat_map(|e| [&mut e.link, &mut e.cross, &mut e.bubbles]))
    }

    /// Every block with the positions of its first row and column in the path, and whether
    /// its transpose is another part of the matrix. The two halves of `cross` are apart.
    fn blocks(&self) -> impl Iterator<Item = (usize, usize, bool, MatRef<'_, f64>)> {
        let d = self.d;
        let at = move |vertex: usize| self.vertices[vertex].first;
        let vertices = self
            .vertices
            .iter()
            .map(|vertex| (vertex.first, vertex.first, false, vertex.block.as_ref()));
        let elements = self.elements.iter().flat_map(move |e| {
            let half = |k: usize| e.cross.as_ref().subcols(k * d, d);
            [
                (at(e.ends[0]), at(e.ends[1]), true, e.link.as_ref()),
                (e.first, at(e.ends[0]), true, half(0)),
                (e.first, at(e.ends[1]), true, half(1)),
                (e.first, e.first, false, e.bubbles.as_ref()),
            ]
        });
        vertices.chain(elements)
    }

    /// `D H D / hbar` in the units of the iteration, with `period` for `tau`.
    pub fn scaled(mut self, period: f64, hbar: f64) -> Self {
        for block in self.blocks_mut() {
            for j in 0..block.ncols() {
                for value in block.col_as_slice_mut(j) {
                    *value /= hbar;
                }
            }
        }
        for value in &mut self.coupling {
            *value = *value / hbar * period;
        }
        self.time = self.time / hbar * period * period;
        self
    }

    /// Decouples `tau`, and gives it the second derivative `own` of the first coordinate.
    pub fn hold_time(&mut self, own: impl Fn(f64) -> f64) {
        self.coupling.fill(0.0);
        self.time = own(self.vertices[0].block[(0, 0)]);
    }

    /// `sum_j |h_ij z_j|` of every row.
    pub fn magnitudes(&self, z: &[f64]) -> Vec<f64> {
        let n = self.coupling.len();
        let mut sums = vec![0.0; n + 1];
        for (row, column, twice, block) in self.blocks() {
            for j in 0..block.ncols() {
                for i in 0..block.nrows() {
                    let value = block[(i, j)];
                    sums[row + i] += (value * z[column + j]).abs();
                    if twice {
                        sums[column + j] += (value * z[row + i]).abs();
                    }
                }
            }
        }
        for (k, coupling) in self.coupling.iter().enumerate() {
            sums[k] += (coupling * z[n]).abs();
            sums[n] += (coupling * z[k]).abs();
        }
        sums[n] += (self.time * z[n]).abs();
        sums
    }

    /// The whole matrix. Refused with [`SiError::Memory`] when the system has not enough
    /// memory for it.
    pub fn whole(&self) -> Result<Array2<f64>, SiError> {
        let n = self.coupling.len();
        require_memory(self.d, n, self.elements.len())?;
        let mut whole = Array2::zeros((n + 1, n + 1));
        for (row, column, twice, block) in self.blocks() {
            for j in 0..block.ncols() {
                for i in 0..block.nrows() {
                    whole[[row + i, column + j]] = block[(i, j)];
                    if twice {
                        whole[[column + j, row + i]] = block[(i, j)];
                    }
                }
            }
        }
        for (k, coupling) in self.coupling.iter().enumerate() {
            (whole[[k, n]], whole[[n, k]]) = (*coupling, *coupling);
        }
        whole[[n, n]] = self.time;
        Ok(whole)
    }

    /// Product of the part without `tau` with the columns of `x`.
    fn apply(&self, x: MatRef<'_, f64>) -> Mat<f64> {
        let mut y = Mat::zeros(x.nrows(), x.ncols());
        for (row, column, twice, block) in self.blocks() {
            let (rows, columns) = block.shape();
            let own = x.subrows(column, columns);
            add_product(y.as_mut().subrows_mut(row, rows), block, own, 1.0);
            if twice {
                let own = x.subrows(row, rows);
                let to = y.as_mut().subrows_mut(column, columns);
                add_product(to, block.transpose(), own, 1.0);
            }
        }
        y
    }

    /// Size of the largest eigenvalue of a vertex.
    fn largest_vertex(&self) -> Result<f64, SiError> {
        let mut largest = 0.0_f64;
        for vertex in &self.vertices {
            let block = Array2::from_shape_fn((self.d, self.d), |(i, j)| vertex.block[(i, j)]);
            let (values, _) = linalg::eigh_of(block)?;
            largest = values.iter().fold(largest, |m, value| m.max(value.abs()));
        }
        Ok(largest)
    }

    /// `H_cc^-1 h_ct` in the order of the path, and `h_tt - h_tc H_cc^-1 h_ct`. The
    /// relaxation has no part along the `rigid` motions.
    pub fn relaxation(&self, rigid: Option<&Array2<f64>>) -> Result<(f64, Vec<f64>), SiError> {
        let n = self.coupling.len();
        let border = Border::of_rigid(rigid, n, self.largest_vertex()?);
        let solver = Bordered::new(self, border)?;
        let load = Mat::from_fn(solver.size(), 2, |i, j| {
            if i < n && j == 0 {
                self.coupling[i]
            } else {
                0.0
            }
        });
        let relaxation = solver.solution(0.0, &load).col_as_slice(0)[..n].to_vec();
        if relaxation.iter().any(|value| !value.is_finite()) {
            return Err(SiError::runtime(
                "the second derivatives by the path are singular",
            ));
        }
        let curvature = self.time - exact_dot_f64(&self.coupling, &relaxation);
        Ok((curvature, relaxation))
    }

    /// Second derivatives by `tau`, and by `tau` and the hop, with the rest of the path
    /// relaxed.
    pub fn at_held_hop(&self) -> Result<(f64, Vec<f64>), SiError> {
        let solver = Bordered::new(self, Border::of_time(self))?;
        let left = solver.without_bubbles_and_vertices(0.0);
        let coupling = (0..self.d).map(|a| left.hop_border[(a, 0)].re).collect();
        Ok((left.corner[(0, 0)].re, coupling))
    }
}

impl Entries for ElementHessian {
    fn add_shapes(
        &mut self,
        at: &ShapePair,
        stiffness: f64,
        masses: &[f64],
        load: f64,
        curvature: &[f64],
    ) {
        let d = self.d;
        let element = &mut self.elements[at.element];
        let [i, j] = at.shapes;
        // A block on one side of the diagonal is the mean of both.
        let (block, row, column, transposed, part) = match (i, j) {
            (0 | 1, 0 | 1) if i == j => {
                let vertex = &mut self.vertices[element.ends[i]];
                (&mut vertex.block, 0, 0, false, 1.0)
            }
            (0 | 1, 0 | 1) => (&mut element.link, 0, 0, i == 1, 0.5),
            (_, 0 | 1) => (&mut element.cross, (i - 2) * d, j * d, false, 0.5),
            (0 | 1, _) => (&mut element.cross, (j - 2) * d, i * d, true, 0.5),
            _ => (&mut element.bubbles, (i - 2) * d, (j - 2) * d, false, 1.0),
        };
        let (stiffness, load) = (part * stiffness, part * load);
        for (b, mass) in masses.iter().enumerate() {
            let slots = &mut block.col_as_slice_mut(column + b)[row..row + d];
            for (a, slot) in slots.iter_mut().enumerate() {
                let at = if transposed { b * d + a } else { a * d + b };
                *slot += load * curvature[at];
            }
            slots[b] += stiffness * mass;
        }
    }

    fn add_time(&mut self, row: usize, value: f64) {
        self.coupling[row] += value;
    }

    fn finish(mut self, time: f64) -> PathHessian {
        self.time = time;
        for vertex in &mut self.vertices {
            symmetrize(&mut vertex.block);
        }
        for element in &mut self.elements {
            symmetrize(&mut element.bubbles);
        }
        PathHessian::Elements(self)
    }
}

/// Unknowns after those of the path: `tau`, and the forces along the rigid motions.
struct Border {
    /// Between the path and them.
    columns: Mat<f64>,
    /// Second derivative by `tau`, if it is one of them. It is the first one.
    time: Option<f64>,
}

impl Border {
    fn of_time(hessian: &ElementHessian) -> Self {
        let coupling = &hessian.coupling;
        Self {
            columns: Mat::from_fn(coupling.len(), 1, |i, _| coupling[i]),
            time: Some(hessian.time),
        }
    }

    /// The rigid motions times `scale`, the size of the matrix.
    fn of_rigid(rigid: Option<&Array2<f64>>, n: usize, scale: f64) -> Self {
        let count = rigid.map_or(0, Array2::ncols);
        Self {
            columns: Mat::from_fn(n, count, |i, k| {
                rigid.map_or(0.0, |basis| scale * basis[[i, k]])
            }),
            time: None,
        }
    }

    /// `tau` before the rigid motions.
    fn with_time(self, hessian: &ElementHessian) -> Self {
        let time = Self::of_time(hessian);
        let columns = Mat::from_fn(self.columns.nrows(), 1 + self.columns.ncols(), |i, k| {
            if k == 0 {
                time.columns[(i, 0)]
            } else {
                self.columns[(i, k - 1)]
            }
        });
        Self {
            columns,
            time: time.time,
        }
    }

    fn len(&self) -> usize {
        self.columns.ncols()
    }
}

/// Eigenvectors of the bubbles of an element.
struct Modes {
    values: Vec<f64>,
    /// Row-major, one eigenvector per column.
    vectors: Vec<f64>,
    /// Between the eigenvectors and the two vertices and the border.
    cross: Mat<f64>,
}

impl Modes {
    fn new(element: &Element, border: &Border) -> Result<Self, SiError> {
        let (rows, ends) = element.cross.shape();
        let bubbles = Array2::from_shape_fn((rows, rows), |(i, j)| element.bubbles[(i, j)]);
        let (values, vectors) = linalg::eigh_of(bubbles)?;
        let mut cross = Mat::zeros(rows, ends + border.len());
        let along = MatRef::from_row_major_slice(&vectors, rows, rows).transpose();
        let (to_ends, to_border) = cross.as_mut().split_at_col_mut(ends);
        add_product(to_ends, along, element.cross.as_ref(), 1.0);
        let own = border.columns.as_ref().subrows(element.first, rows);
        add_product(to_border, along, own, 1.0);
        Ok(Self {
            values,
            vectors,
            cross,
        })
    }

    fn vectors(&self) -> MatRef<'_, f64> {
        let rows = self.values.len();
        MatRef::from_row_major_slice(&self.vectors, rows, rows)
    }

    /// `(lambda + i shift)^-1`.
    fn weights(&self, shift: f64) -> Vec<c64> {
        let inverse = |value: &f64| c64::new(1.0, 0.0) / c64::new(*value, shift);
        self.values.iter().map(inverse).collect()
    }

    /// `C^T (lambda + i shift)^-1 C` for the coupling `C` to everything else.
    fn of_the_rest(&self, weights: &[c64]) -> Mat<c64> {
        let cross = self.cross.as_ref();
        let part = |of: fn(&c64) -> f64| {
            let weighted = Mat::from_fn(cross.nrows(), cross.ncols(), |i, j| {
                of(&weights[i]) * cross[(i, j)]
            });
            product(cross.transpose(), weighted.as_ref())
        };
        let real = part(|w| w.re);
        if weights.iter().all(|w| w.im == 0.0) {
            return Mat::from_fn(real.nrows(), real.ncols(), |i, j| {
                c64::new(real[(i, j)], 0.0)
            });
        }
        let imaginary = part(|w| w.im);
        Mat::from_fn(real.nrows(), real.ncols(), |i, j| {
            c64::new(real[(i, j)], imaginary[(i, j)])
        })
    }
}

/// A vertex in terms of the next one towards the hop and of the border.
struct Outer {
    pivot: PartialPivLu<c64>,
    inner: Mat<c64>,
    border: Mat<c64>,
}

/// The matrix without the bubbles and without all vertices but the hop.
struct AtHop {
    weights: Vec<Vec<c64>>,
    /// The outer vertex of each element.
    outer: Vec<Outer>,
    hop: Mat<c64>,
    hop_border: Mat<c64>,
    corner: Mat<c64>,
}

struct Factors {
    weights: Vec<Vec<c64>>,
    outer: Vec<Outer>,
    /// Of the hop and the border.
    last: PartialPivLu<c64>,
}

/// The second derivatives by the path with a border.
struct Bordered<H> {
    hessian: H,
    border: Border,
    modes: Vec<Modes>,
}

/// One column of complex numbers from the real and the imaginary parts, and back.
fn joined(parts: MatRef<'_, f64>) -> Mat<c64> {
    Mat::from_fn(parts.nrows(), 1, |i, _| {
        c64::new(parts[(i, 0)], parts[(i, 1)])
    })
}

fn parted(column: MatRef<'_, c64>) -> Mat<f64> {
    Mat::from_fn(column.nrows(), 2, |i, j| {
        let value = column[(i, 0)];
        if j == 0 {
            value.re
        } else {
            value.im
        }
    })
}

fn weighted(weights: &[c64], parts: MatRef<'_, f64>) -> Mat<f64> {
    let mut column = joined(parts);
    for (value, weight) in column.col_as_slice_mut(0).iter_mut().zip(weights) {
        *value *= *weight;
    }
    parted(column.as_ref())
}

impl<H: Borrow<ElementHessian>> Bordered<H> {
    fn new(hessian: H, border: Border) -> Result<Self, SiError> {
        let elements = hessian.borrow().elements.iter();
        let modes = elements
            .map(|element| Modes::new(element, &border))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            hessian,
            border,
            modes,
        })
    }

    /// Number of unknowns.
    fn size(&self) -> usize {
        self.border.columns.nrows() + self.border.len()
    }

    fn without_bubbles_and_vertices(&self, shift: f64) -> AtHop {
        let hessian = self.hessian.borrow();
        let (d, m) = (hessian.d, self.border.len());
        let minus = c64::new(-1.0, 0.0);
        let on_diagonal = |i: usize, j: usize| if i == j { shift } else { 0.0 };
        let mut blocks: Vec<Mat<c64>> = Vec::with_capacity(hessian.vertices.len());
        let mut borders: Vec<Mat<c64>> = Vec::with_capacity(hessian.vertices.len());
        for vertex in &hessian.vertices {
            blocks.push(Mat::from_fn(d, d, |i, j| {
                c64::new(vertex.block[(i, j)], on_diagonal(i, j))
            }));
            borders.push(Mat::from_fn(d, m, |i, k| {
                c64::new(self.border.columns[(vertex.first + i, k)], 0.0)
            }));
        }
        let mut corner = Mat::<c64>::zeros(m, m);
        if let Some(time) = self.border.time {
            corner[(0, 0)] = c64::new(time, shift);
        }
        let mut weights = Vec::with_capacity(self.modes.len());
        let mut outer = Vec::with_capacity(self.modes.len());
        for (element, modes) in hessian.elements.iter().zip(&self.modes).rev() {
            let own = modes.weights(shift);
            let rest = modes.of_the_rest(&own);
            weights.push(own);
            let part = |row, column, rows, columns| rest.submatrix(row, column, rows, columns);
            for (k, &end) in element.ends.iter().enumerate() {
                blocks[end] -= part(k * d, k * d, d, d);
                borders[end] -= part(k * d, 2 * d, d, m);
            }
            corner -= part(2 * d, 2 * d, m, m);
            let link = Mat::from_fn(d, d, |i, j| {
                c64::new(element.link[(i, j)], 0.0) - rest[(i, d + j)]
            });

            let [near, far] = element.ends;
            let pivot = blocks[far].partial_piv_lu();
            let mut inner = link.transpose().to_owned();
            pivot.solve_in_place(inner.as_mut());
            let mut border = borders[far].clone();
            pivot.solve_in_place(border.as_mut());
            let link = link.as_ref();
            add_product(blocks[near].as_mut(), link, inner.as_ref(), minus);
            add_product(borders[near].as_mut(), link, border.as_ref(), minus);
            let own = borders[far].transpose();
            add_product(corner.as_mut(), own, border.as_ref(), minus);
            outer.push(Outer {
                pivot,
                inner,
                border,
            });
        }
        weights.reverse();
        outer.reverse();
        AtHop {
            weights,
            outer,
            hop: blocks.swap_remove(0),
            hop_border: borders.swap_remove(0),
            corner,
        }
    }

    fn factors(&self, shift: f64) -> Factors {
        let AtHop {
            weights,
            outer,
            hop,
            hop_border,
            corner,
        } = self.without_bubbles_and_vertices(shift);
        let d = hop.nrows();
        let size = d + corner.nrows();
        let last = Mat::from_fn(size, size, |i, j| match (i < d, j < d) {
            (true, true) => hop[(i, j)],
            (true, false) => hop_border[(i, j - d)],
            (false, true) => hop_border[(j, i - d)],
            (false, false) => corner[(i - d, j - d)],
        });
        Factors {
            weights,
            outer,
            last: last.partial_piv_lu(),
        }
    }

    /// Solves for one right-hand side, its real and imaginary part in two columns.
    fn solve(&self, factors: &Factors, load: &Mat<f64>) -> Mat<f64> {
        let hessian = self.hessian.borrow();
        let (d, m) = (hessian.d, self.border.len());
        let n = load.nrows() - m;
        let minus = c64::new(-1.0, 0.0);
        let own = |first: usize, rows: usize| load.as_ref().subrows(first, rows);
        let mut at: Vec<Mat<c64>> = hessian
            .vertices
            .iter()
            .map(|vertex| joined(own(vertex.first, d)))
            .collect();
        let mut border = joined(own(n, m));
        let mut along = Vec::with_capacity(self.modes.len());
        for (k, (element, modes)) in hessian.elements.iter().zip(&self.modes).enumerate().rev() {
            let bubbles = own(element.first, modes.values.len());
            let bubbles = product(modes.vectors().transpose(), bubbles);
            let bubbles = weighted(&factors.weights[k], bubbles.as_ref());
            let rest = joined(product(modes.cross.transpose(), bubbles.as_ref()).as_ref());
            along.push(bubbles);
            for (side, &end) in element.ends.iter().enumerate() {
                at[end] -= rest.as_ref().subrows(side * d, d);
            }
            border -= rest.as_ref().subrows(2 * d, m);
            let [near, far] = element.ends;
            let outer = &factors.outer[k];
            let from = at[far].clone();
            let to_near = outer.inner.transpose();
            add_product(at[near].as_mut(), to_near, from.as_ref(), minus);
            let to_border = outer.border.transpose();
            add_product(border.as_mut(), to_border, from.as_ref(), minus);
            outer.pivot.solve_in_place(at[far].as_mut());
        }
        along.reverse();

        let mut last = Mat::from_fn(d + m, 1, |i, _| {
            if i < d {
                at[0][(i, 0)]
            } else {
                border[(i - d, 0)]
            }
        });
        factors.last.solve_in_place(last.as_mut());
        at[0] = last.as_ref().subrows(0, d).to_owned();
        let border = last.as_ref().subrows(d, m);
        let mut solution = Mat::zeros(n + m, 2);
        let mut set = |first: usize, values: Mat<f64>| {
            let mut slot = solution.as_mut().subrows_mut(first, values.nrows());
            slot.copy_from(&values);
        };
        set(n, parted(border));
        for (k, (element, modes)) in hessian.elements.iter().zip(&self.modes).enumerate() {
            let [near, far] = element.ends;
            let outer = &factors.outer[k];
            let inner = at[near].clone();
            add_product(
                at[far].as_mut(),
                outer.inner.as_ref(),
                inner.as_ref(),
                minus,
            );
            add_product(at[far].as_mut(), outer.border.as_ref(), border, minus);
            let rest = Mat::from_fn(2 * d + m, 1, |i, _| match i / d {
                0 => at[near][(i, 0)],
                1 => at[far][(i - d, 0)],
                _ => border[(i - 2 * d, 0)],
            });
            let pull = product(modes.cross.as_ref(), parted(rest.as_ref()).as_ref());
            let pull = weighted(&factors.weights[k], pull.as_ref());
            let bubbles = &along[k] - pull;
            set(element.first, product(modes.vectors(), bubbles.as_ref()));
        }
        for (vertex, values) in hessian.vertices.iter().zip(&at) {
            set(vertex.first, parted(values.as_ref()));
        }
        solution
    }

    /// What the solution `x` leaves of the right-hand side.
    fn rest(&self, shift: f64, load: &Mat<f64>, x: &Mat<f64>) -> Mat<f64> {
        let (n, m) = (self.border.columns.nrows(), self.border.len());
        let (path, border) = x.as_ref().split_at_row(n);
        let columns = self.border.columns.as_ref();
        let mut rest = load.clone();
        let (mut to_path, mut to_border) = rest.as_mut().split_at_row_mut(n);
        to_path -= self.hessian.borrow().apply(path);
        add_product(to_path, columns, border, -1.0);
        add_product(to_border.as_mut(), columns.transpose(), path, -1.0);
        let mut shifted = n;
        if let Some(time) = self.border.time {
            debug_assert!(m > 0);
            for j in 0..2 {
                to_border[(0, j)] -= time * border[(0, j)];
            }
            shifted += 1;
        }
        for i in 0..shifted {
            rest[(i, 0)] += shift * x[(i, 1)];
            rest[(i, 1)] -= shift * x[(i, 0)];
        }
        rest
    }

    /// Solution of the matrix with `i shift` on the diagonal of the path and of `tau`, with
    /// one step of iterative refinement.
    fn solution(&self, shift: f64, load: &Mat<f64>) -> Mat<f64> {
        let factors = self.factors(shift);
        let mut x = self.solve(&factors, load);
        x += self.solve(&factors, &self.rest(shift, load, &x));
        x
    }
}

/// The matrix in the form that is solved for every damping, with the gradient.
pub(super) struct ElementSpectrum {
    solver: Bordered<ElementHessian>,
    /// With zeros for the imaginary part and for the rigid motions.
    gradient: Mat<f64>,
    /// Number of variables, `tau` among them.
    n: usize,
    largest: f64,
    slope: f64,
    /// The solution without damping, which most steps are.
    undamped: Mat<f64>,
}

impl ElementSpectrum {
    /// The `gradient` has no part along the rigid motions of the `gauge`.
    pub fn new(
        hessian: ElementHessian,
        gradient: &[f64],
        gauge: Option<&Array2<f64>>,
    ) -> Result<Self, SiError> {
        let n = gradient.len();
        let vertex = hessian.largest_vertex()?;
        let border = Border::of_rigid(gauge, n - 1, vertex).with_time(&hessian);
        let solver = Bordered::new(hessian, border)?;
        let hessian = &solver.hessian;
        let bubbles = solver.modes.iter().flat_map(|modes| &modes.values);
        let largest = bubbles
            .fold(vertex, |m, value| m.max(value.abs()))
            .max(hessian.time.abs())
            .max(blue_norm2(&hessian.coupling));

        let (own, time) = (&gradient[..n - 1], gradient[n - 1]);
        let mut image = hessian.apply(MatRef::from_column_major_slice(own, n - 1, 1));
        for (value, coupling) in image.col_as_slice_mut(0).iter_mut().zip(&hessian.coupling) {
            *value += coupling * time;
        }
        if let Some(basis) = gauge {
            for q in basis.columns() {
                let along: f64 = q
                    .iter()
                    .zip(image.col_as_slice(0))
                    .map(|(q, v)| q * v)
                    .sum();
                for (value, q) in image.col_as_slice_mut(0).iter_mut().zip(q) {
                    *value -= along * q;
                }
            }
        }
        let at_time = exact_dot_f64(&hessian.coupling, own) + hessian.time * time;
        let slope = rgsafemath_core::hypot_certified(norm(&image), at_time);
        let gradient = Mat::from_fn(solver.size(), 2, |i, j| {
            if i < n && j == 0 {
                gradient[i]
            } else {
                0.0
            }
        });
        Ok(Self {
            undamped: solver.solution(0.0, &gradient),
            solver,
            gradient,
            n,
            largest,
            slope,
        })
    }

    /// Size of the largest eigenvalue of a block, about that of the whole matrix.
    pub fn largest(&self) -> f64 {
        self.largest
    }

    /// Length of the product with the gradient.
    pub fn slope(&self) -> f64 {
        self.slope
    }

    /// Whether the matrix without damping has a solution.
    pub fn is_regular(&self) -> bool {
        let x = &self.undamped;
        let left = norm(&self.solver.rest(0.0, &self.gradient, x));
        let gradient = norm(&self.gradient);
        left <= LARGEST_REST * gradient && 1e-12 * self.largest * norm(x) <= gradient
    }

    /// `-(H^2 + mu)^-1 H g` for the damping `mu`, in the order of the path.
    pub fn response(&self, damping: f64) -> Response {
        let shift = damping.sqrt();
        let damped = (shift > 0.0).then(|| self.solver.solution(shift, &self.gradient));
        let x = damped.as_ref().unwrap_or(&self.undamped);
        let part = |column: usize, factor: f64| -> Vec<f64> {
            let values = &x.col_as_slice(column)[..self.n];
            values.iter().map(|value| factor * value).collect()
        };
        Response {
            step: part(0, -1.0),
            left: part(1, shift),
        }
    }

    /// Decrease of `|g|^2 / 2` in the linear model.
    pub fn predicted(&self, response: &Response) -> f64 {
        0.5 * (norm(&self.gradient).powi(2) - blue_norm2(&response.left).powi(2))
    }
}
