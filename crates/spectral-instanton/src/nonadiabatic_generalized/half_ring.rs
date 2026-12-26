//! Action of the two panels around one flux operator.
//!
//! The projections `|kappa_1><kappa_1|` and `|kappa_2><kappa_2|` cut the
//! electronic trace of the ring into two amplitudes, one for each flux operator,
//! ```text
//! A = <start| U_1 ... X ... U_n |end>.
//! ```
//! `U_e` is the electronic propagator of an element. `X` is `|phi><phi|` for a nuclear
//! flux on the state `phi`, and `|0><1| - |1><0|` for the electronic flux. The action of
//! the half ring is its spring energy minus `ln |A|`.

use super::branch::Flux;
use super::mat2::{scale2x2, Mat2};
use super::propagator::Propagator;
use super::reference_element::Element;
use super::Refusal;
use rgsafemath_core::ln_certified;

/// Discretization of one panel, the same for all four panels.
#[derive(Debug, Clone)]
pub(super) struct Mesh {
    pub(super) elements: usize,
    pub(super) element: Element,
    /// Quadrature weights of the nodes of one panel for elements of length 2.
    site_weights: Vec<f64>,
}

impl Mesh {
    pub(super) fn new(elements: usize, element: Element) -> Self {
        let degree = element.degree;
        let mut site_weights = vec![0.0; elements * degree + 1];
        for e in 0..elements {
            for (i, w) in element.weights.iter().enumerate() {
                site_weights[e * degree + i] += w;
            }
        }
        Self {
            elements,
            element,
            site_weights,
        }
    }

    /// Nodes of one panel without its last one.
    pub(super) fn steps(&self) -> usize {
        self.elements * self.element.degree
    }

    /// Nodes of the closed ring.
    pub(super) fn ring_nodes(&self) -> usize {
        4 * self.steps()
    }

    /// Imaginary time that belongs to every node of a half ring.
    pub(super) fn half_ring_weights(&self, panels: &[PanelTime; 2]) -> Vec<f64> {
        let steps = self.steps();
        let mut out = vec![0.0; 2 * steps + 1];
        for (panel, time) in panels.iter().enumerate() {
            for (k, w) in self.site_weights.iter().enumerate() {
                out[panel * steps + k] += 0.5 * time.length * w;
            }
        }
        out
    }
}

/// Element length `h` of a panel and `d ln h / d sigma`.
#[derive(Debug, Clone, Copy)]
pub(super) struct PanelTime {
    pub(super) length: f64,
    pub(super) rate: f64,
}

/// Electronic labels and times of one half ring, in the order of the path.
#[derive(Debug, Clone, Copy)]
pub(super) struct HalfRingSpec {
    pub(super) start: usize,
    pub(super) flux: Flux,
    pub(super) end: usize,
    pub(super) panels: [PanelTime; 2],
}

/// Action of a half ring and its derivatives, in units with `m = hbar = 1`.
///
/// The path has `2 steps + 1` nodes. `sigma` is the fraction of the imaginary
/// time that belongs to the reactant panels.
#[derive(Debug, Clone)]
pub(super) struct HalfRing {
    pub(super) action: f64,
    /// Sign of the electronic amplitude.
    pub(super) sign: f64,
    pub(super) gradient: Vec<f64>,
    /// Row-major.
    pub(super) hessian: Vec<f64>,
    /// Mean of the second derivative of the diabatic potentials over the electronic
    /// state, times the imaginary time of the node. It is the part of the diagonal that
    /// stays at one time when the mesh is refined.
    pub(super) curvature: Vec<f64>,
    /// First and second derivative by `sigma` at a fixed path.
    pub(super) time: [f64; 2],
    /// Sum of the magnitudes in the first derivative by `sigma`.
    pub(super) time_scale: f64,
    /// Derivative of the gradient by `sigma`.
    pub(super) time_gradient: Vec<f64>,
    /// `dS_2/dx - dS_1/dx` of the two panel actions at the flux vertex, and its
    /// derivative by `sigma`. The nuclear flux is this difference over `2 m`.
    pub(super) momentum: [f64; 2],
}

fn row_times(row: [f64; 2], m: &Mat2) -> [f64; 2] {
    [0, 1].map(|j| row[0] * m[0][j] + row[1] * m[1][j])
}

fn times_column(m: &Mat2, column: [f64; 2]) -> [f64; 2] {
    m.map(|row| dot(row, column))
}

fn dot(row: [f64; 2], column: [f64; 2]) -> f64 {
    row[0] * column[0] + row[1] * column[1]
}

fn unit(state: usize) -> [f64; 2] {
    let mut out = [0.0; 2];
    out[state] = 1.0;
    out
}

impl Flux {
    fn after_row(self, [a, b]: [f64; 2]) -> [f64; 2] {
        match self {
            Flux::Nuclear(0) => [a, 0.0],
            Flux::Nuclear(_) => [0.0, b],
            Flux::Electronic => [-b, a],
        }
    }

    fn before_column(self, [a, b]: [f64; 2]) -> [f64; 2] {
        match self {
            Flux::Nuclear(0) => [a, 0.0],
            Flux::Nuclear(_) => [0.0, b],
            Flux::Electronic => [b, -a],
        }
    }
}

/// Largest entry of a row, or a refusal when no amplitude is left.
fn magnitude(v: [f64; 2]) -> Result<f64, Refusal> {
    let largest = v[0].abs().max(v[1].abs());
    if largest > 0.0 && largest.is_finite() {
        Ok(largest)
    } else {
        Err(Refusal::NoAmplitude)
    }
}

impl HalfRing {
    /// `states` are the diabatic potentials of [`Reduced::states`] on the path.
    ///
    /// [`Reduced::states`]: super::model::Reduced::states
    pub(super) fn new(
        mesh: &Mesh,
        spec: &HalfRingSpec,
        coupling: f64,
        path: &[f64],
        states: &[[[f64; 3]; 2]],
    ) -> Result<Self, Refusal> {
        let steps = mesh.steps();
        let nodes = 2 * steps + 1;
        let mut out = Self {
            action: 0.0,
            sign: 1.0,
            gradient: vec![0.0; nodes],
            hessian: vec![0.0; nodes * nodes],
            curvature: vec![0.0; nodes],
            time: [0.0; 2],
            time_scale: 0.0,
            time_gradient: vec![0.0; nodes],
            momentum: [0.0; 2],
        };
        out.add_springs(mesh, spec, path);
        out.add_electronic(mesh, spec, coupling, states)?;
        Ok(out)
    }

    /// Spring energy `sum_e q^T K q / h_e`.
    fn add_springs(&mut self, mesh: &Mesh, spec: &HalfRingSpec, path: &[f64]) {
        let element = &mesh.element;
        let (steps, degree) = (mesh.steps(), element.degree);
        let (n, nodes) = (degree + 1, path.len());
        for (panel, time) in spec.panels.iter().enumerate() {
            let side = if panel == 0 { -1.0 } else { 1.0 };
            for e in 0..mesh.elements {
                let first = panel * steps + e * degree;
                let q = &path[first..first + n];
                let mut energy = 0.0;
                for i in 0..n {
                    let row = &element.stiffness[i * n..(i + 1) * n];
                    // The rows of the stiffness add up to zero. With differences of the path,
                    // the terms do not grow with the mesh and with the distance from the origin.
                    let terms = row.iter().zip(q).map(|(k, x)| k * (x - q[i]));
                    let force = 2.0 / time.length * terms.sum::<f64>();
                    energy += 0.5 * (q[i] - q[0]) * force;
                    self.gradient[first + i] += force;
                    self.time_gradient[first + i] -= time.rate * force;
                    if first + i == steps {
                        self.momentum[0] += side * force;
                        self.momentum[1] -= side * time.rate * force;
                    }
                    let target = &mut self.hessian[(first + i) * nodes + first..][..n];
                    for (h, k) in target.iter_mut().zip(row) {
                        *h += 2.0 / time.length * k;
                    }
                }
                self.action += energy;
                self.time[0] -= time.rate * energy;
                self.time_scale += (time.rate * energy).abs();
                self.time[1] += 2.0 * time.rate * time.rate * energy;
            }
        }
    }

    /// `-ln |A|` from the propagators of the elements, with their product carried from
    /// both ends.
    fn add_electronic(
        &mut self,
        mesh: &Mesh,
        spec: &HalfRingSpec,
        coupling: f64,
        states: &[[[f64; 3]; 2]],
    ) -> Result<(), Refusal> {
        let nodes = states.len();
        let degree = mesh.element.degree;
        let n = degree + 1;
        // The flux operator stands in front of the first element of the second panel.
        let (elements, second) = (2 * mesh.elements, mesh.elements);
        let time_of = |e: usize| spec.panels[e / mesh.elements];
        let parts: Vec<Propagator> = (0..elements)
            .map(|e| {
                let at = &states[e * degree..e * degree + n];
                Propagator::new(&mesh.element, time_of(e).length, coupling, at)
            })
            .collect();

        // Rows <start| ... in front of an element, and their derivatives.
        let mut rows = vec![[0.0; 2]; elements];
        let mut time_rows = vec![[0.0; 2]; elements];
        let mut carry = vec![[[0.0; 2]; 2]; elements];
        let mut slopes = vec![[0.0; 2]; elements * n];
        let (mut row, mut row_t, mut row_tt) = (unit(spec.start), [0.0; 2], [0.0; 2]);
        let mut ln_amplitude = 0.0;
        for (e, part) in parts.iter().enumerate() {
            if e == second {
                row = spec.flux.after_row(row);
                row_t = spec.flux.after_row(row_t);
                row_tt = spec.flux.after_row(row_tt);
            }
            rows[e] = row;
            time_rows[e] = row_t;
            let rate = time_of(e).rate;
            let next = row_times(row, &part.value);
            let scale = magnitude(next)?;
            ln_amplitude += part.scale + ln_certified(scale);
            self.time_scale += (rate * part.scale).abs();
            let inverse = scale.recip();
            let [by_length, by_length_twice] = &part.by_length;
            let (a, b) = (row_times(row_t, &part.value), row_times(row, by_length));
            let (c, d) = (row_times(row_tt, &part.value), row_times(row_t, by_length));
            let f = row_times(row, by_length_twice);
            for i in 0..2 {
                row_tt[i] = (c[i] + 2.0 * rate * d[i] + rate * rate * f[i]) * inverse;
                row_t[i] = (a[i] + rate * b[i]) * inverse;
                row[i] = next[i] * inverse;
            }
            carry[e] = scale2x2(inverse, part.value);
            for (slope, d) in slopes[e * n..].iter_mut().zip(&part.first) {
                *slope = row_times(rows[e], d).map(|v| v * inverse);
            }
        }
        let amplitude = row[spec.end];
        if !(amplitude != 0.0 && amplitude.is_finite()) {
            return Err(Refusal::NoAmplitude);
        }
        let time = row_t[spec.end] / amplitude;
        self.sign = amplitude.signum();
        self.action -= ln_amplitude + ln_certified(amplitude.abs());
        self.time[0] -= time;
        self.time[1] -= row_tt[spec.end] / amplitude - time * time;

        // Columns behind an element, and the derivatives inside one element.
        let mut columns = vec![[0.0; 2]; elements * n];
        let mut first = vec![0.0; elements * n];
        let (mut column, mut column_t) = (unit(spec.end), [0.0; 2]);
        for (e, part) in parts.iter().enumerate().rev() {
            let (row, rate) = (rows[e], time_of(e).rate);
            let between =
                |row: [f64; 2], m: &Mat2, column: [f64; 2]| dot(row_times(row, m), column);
            let norm = between(row, &part.value, column).recip();
            for k in 0..n {
                let i = e * degree + k;
                let slope = between(row, &part.first[k], column) * norm;
                let mixed = (between(time_rows[e], &part.first[k], column)
                    + rate * between(row, &part.mixed[k], column)
                    + between(row, &part.first[k], column_t))
                    * norm
                    - slope * time;
                first[e * n + k] = slope;
                columns[e * n + k] = times_column(&part.first[k], column).map(|v| v * norm);
                self.gradient[i] -= slope;
                self.curvature[i] -= between(row, &part.bend[k], column) * norm;
                self.time_gradient[i] -= mixed;
                let side = if e + 1 == second && k == degree {
                    1.0
                } else if e == second && k == 0 {
                    -1.0
                } else {
                    0.0
                };
                self.momentum[0] += side * slope;
                self.momentum[1] += side * mixed;
            }
            for k in 0..n {
                for l in 0..n {
                    let value = between(row, &part.second[k * n + l], column) * norm
                        - first[e * n + k] * first[e * n + l];
                    self.hessian[(e * degree + k) * nodes + e * degree + l] -= value;
                }
            }

            let mut previous = times_column(&part.value, column);
            let (a, b) = (
                times_column(&part.value, column_t),
                times_column(&part.by_length[0], column),
            );
            let mut previous_t = [a[0] + rate * b[0], a[1] + rate * b[1]];
            if e == second {
                previous = spec.flux.before_column(previous);
                previous_t = spec.flux.before_column(previous_t);
            }
            let inverse = magnitude(previous)?.recip();
            column = previous.map(|v| v * inverse);
            column_t = previous_t.map(|v| v * inverse);
        }

        // Pairs of elements. A nuclear flux projects on one state, and the amplitude is
        // a product of one factor for each panel.
        let separate = matches!(spec.flux, Flux::Nuclear(_));
        for (j, start) in slopes.iter().enumerate() {
            let a = j / n * degree + j % n;
            let mut slope = *start;
            for e in j / n + 1..elements {
                if e == second {
                    if separate {
                        break;
                    }
                    slope = spec.flux.after_row(slope);
                }
                for l in 0..n {
                    let value = dot(slope, columns[e * n + l]) - first[j] * first[e * n + l];
                    let b = e * degree + l;
                    self.hessian[a * nodes + b] -= value;
                    self.hessian[b * nodes + a] -= value;
                }
                slope = row_times(slope, &carry[e]);
            }
        }
        Ok(())
    }
}
