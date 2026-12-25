//! The closed ring of a branch, reduced to its four vertices.
//!
//! The vertices are `v_0` and `v_2` with the flux operators, `v_1` with the
//! reactant projection and `v_3` with the product projection. All other nodes
//! belong to one half ring and are unbounded, so each half has its own Cholesky
//! factor and what is left couples at most four coordinates.

use super::boundary::{BoxMinimum, BoxedQuadratic, End};
use super::branch::{Bounds, Branch, Flux};
use super::half_ring::{HalfRing, HalfRingSpec, Mesh, PanelTime};
use super::model::Reduced;
use super::{Refusal, PI};
use crate::linalg::{self, SpdFactor};

/// Vertices of the two half rings: start, flux, end.
const CORNERS: [[usize; 3]; 2] = [[3, 0, 1], [1, 2, 3]];

/// Action of a branch for one path and one division of the imaginary time.
#[derive(Clone)]
pub(super) struct Ring {
    /// Fraction `sigma` of the imaginary time in the reactant panels.
    pub(super) sigma: f64,
    pub(super) path: Vec<f64>,
    pub(super) action: f64,
    /// Sign of the electronic trace.
    pub(super) sign: f64,
    halves: [HalfRing; 2],
}

/// Ring index of the first node of a half ring.
fn first_node(half: usize, steps: usize) -> usize {
    if half == 0 {
        3 * steps
    } else {
        steps
    }
}

/// Times of the reactant and of the product panels at `sigma`.
fn panel_times(sigma: f64, elements: usize) -> [PanelTime; 2] {
    let count = 2.0 * elements as f64;
    [
        PanelTime {
            length: sigma / count,
            rate: sigma.recip(),
        },
        PanelTime {
            length: (1.0 - sigma) / count,
            rate: -(1.0 - sigma).recip(),
        },
    ]
}

impl Ring {
    pub(super) fn new(
        system: &Reduced,
        mesh: &Mesh,
        branch: &Branch,
        sigma: f64,
        path: Vec<f64>,
    ) -> Result<Self, Refusal> {
        let states: Vec<_> = path.iter().map(|&x| system.states(x)).collect();
        Self::with_states(system, mesh, branch, sigma, path, &states)
    }

    /// Mean of `values` over the electronic state at every node, times the imaginary time
    /// of the node. `values` belong to the two diabatic states.
    pub(super) fn electronic_mean(
        system: &Reduced,
        mesh: &Mesh,
        branch: &Branch,
        sigma: f64,
        path: &[f64],
        values: &[[f64; 2]],
    ) -> Result<Vec<f64>, Refusal> {
        // A half ring averages the second derivatives of the potentials in this way.
        let states: Vec<_> = path
            .iter()
            .zip(values)
            .map(|(&x, value)| {
                let mut states = system.states(x);
                states[0][2] = value[0];
                states[1][2] = value[1];
                states
            })
            .collect();
        let ring = Self::with_states(system, mesh, branch, sigma, path.to_vec(), &states)?;
        let mut out = vec![0.0; path.len()];
        for (half, part) in ring.halves.iter().enumerate() {
            for (k, value) in part.curvature.iter().enumerate() {
                out[(first_node(half, ring.steps()) + k) % path.len()] += value;
            }
        }
        Ok(out)
    }

    fn with_states(
        system: &Reduced,
        mesh: &Mesh,
        branch: &Branch,
        sigma: f64,
        path: Vec<f64>,
        states: &[[[f64; 3]; 2]],
    ) -> Result<Self, Refusal> {
        let [reactant, product] = panel_times(sigma, mesh.elements);
        let [kappa_1, kappa_2] = branch.projection;
        let specs = [
            HalfRingSpec {
                start: kappa_2,
                flux: branch.flux[0],
                end: kappa_1,
                panels: [product, reactant],
            },
            HalfRingSpec {
                start: kappa_1,
                flux: branch.flux[1],
                end: kappa_2,
                panels: [reactant, product],
            },
        ];
        let steps = mesh.steps();
        let half_ring = |half: usize| {
            let nodes = (0..=2 * steps).map(|k| (first_node(half, steps) + k) % path.len());
            let (part, states): (Vec<_>, Vec<_>) = nodes.map(|i| (path[i], states[i])).unzip();
            HalfRing::new(mesh, &specs[half], system.coupling, &part, &states)
        };
        let halves = [half_ring(0)?, half_ring(1)?];
        Ok(Self {
            sigma,
            path,
            action: halves[0].action + halves[1].action,
            sign: halves[0].sign * halves[1].sign,
            halves,
        })
    }

    /// Share of diabatic state 1 in the electronic amplitude, averaged over the imaginary
    /// time of the reactant panels and over that of the product panels.
    pub(super) fn occupations(
        &self,
        system: &Reduced,
        mesh: &Mesh,
        branch: &Branch,
    ) -> Result<[f64; 2], Refusal> {
        let ones = vec![[0.0, 1.0]; self.path.len()];
        let shares = Self::electronic_mean(system, mesh, branch, self.sigma, &self.path, &ones)?;
        // A flux vertex has half of its time on either side.
        let side = |first: usize| -> f64 {
            let last = first + 2 * self.steps();
            let ends = shares[first] + shares[last % self.path.len()];
            shares[first + 1..last].iter().sum::<f64>() + 0.5 * ends
        };
        Ok([
            side(0) / self.sigma,
            side(2 * self.steps()) / (1.0 - self.sigma),
        ])
    }

    pub(super) fn steps(&self) -> usize {
        self.path.len() / 4
    }

    /// Position of vertex `v`.
    pub(super) fn vertex(&self, v: usize) -> f64 {
        self.path[v * self.steps()]
    }

    /// Eliminate the inner nodes of both halves from the quadratic model of the
    /// action. `shift` adds a multiple of the node weights to the Hessian.
    pub(super) fn reduce(&self, mesh: &Mesh, shift: f64) -> Result<Reduction, Refusal> {
        let mut out = Reduction {
            gradient: [0.0; 4],
            hessian: [[0.0; 4]; 4],
            time_gradient: [0.0; 4],
            time: self.halves[0].time[0] + self.halves[1].time[0],
            time_scale: self.halves[0].time_scale + self.halves[1].time_scale,
            time_curvature: self.halves[0].time[1] + self.halves[1].time[1],
            decrease: 0.0,
            log_det: 0.0,
            halves: Vec::with_capacity(2),
        };
        let times = panel_times(self.sigma, mesh.elements);
        for (half, ring) in self.halves.iter().enumerate() {
            let order = if half == 0 {
                [times[1], times[0]]
            } else {
                times
            };
            let weights = if shift > 0.0 {
                mesh.half_ring_weights(&order)
            } else {
                Vec::new()
            };
            out.add(half, ring, shift, &weights)?;
        }
        Ok(out)
    }

    /// Displacement of the whole path for a displacement `u` of the vertices and
    /// `time` of `sigma`. `newton` is the part of their Newton step that the inner
    /// nodes take.
    fn displacement(
        &self,
        reduction: &Reduction,
        u: &[f64; 4],
        newton: f64,
        time: f64,
    ) -> Vec<f64> {
        let steps = self.steps();
        let mut out = vec![0.0; self.path.len()];
        for (v, value) in u.iter().enumerate() {
            out[v * steps] = *value;
        }
        for (half, eliminated) in reduction.halves.iter().enumerate() {
            let first = first_node(half, steps);
            for (i, node) in inner_nodes(steps).enumerate() {
                let follow: f64 = (0..3)
                    .map(|c| eliminated.corners[c][i] * u[CORNERS[half][c]])
                    .sum();
                out[(first + node) % self.path.len()] =
                    -newton * eliminated.newton[i] - time * eliminated.drift[i] - follow;
            }
        }
        out
    }

    /// Mean displacement of the path when the vertices are displaced by `u`.
    pub(super) fn follow_vertices(&self, reduction: &Reduction, u: &[f64; 4]) -> Vec<f64> {
        self.displacement(reduction, u, 0.0, 0.0)
    }

    /// Covariance of all nodes in the quadratic model, row-major, with the covariance
    /// `of_vertices` of the vertices.
    pub(super) fn covariance(
        &self,
        reduction: &Reduction,
        of_vertices: &[[f64; 4]; 4],
    ) -> Result<Vec<f64>, Refusal> {
        let (steps, n) = (self.steps(), self.path.len());
        let unit = |v: usize| [0, 1, 2, 3].map(|w| if v == w { 1.0 } else { 0.0 });
        let follow = [0, 1, 2, 3].map(|v| self.follow_vertices(reduction, &unit(v)));
        let mut out = vec![0.0; n * n];
        for (v, row) in of_vertices.iter().enumerate() {
            for (w, value) in row.iter().enumerate().filter(|(_, value)| **value != 0.0) {
                for (i, a) in follow[v].iter().enumerate() {
                    for (total, b) in out[i * n..(i + 1) * n].iter_mut().zip(&follow[w]) {
                        *total += value * a * b;
                    }
                }
            }
        }
        for (half, ring) in self.halves.iter().enumerate() {
            let inner: Vec<usize> = inner_nodes(steps).collect();
            let count = inner.len();
            let factor = linalg::factor_spd(&inner_block(ring), count)?;
            let mut identity = vec![0.0; count * count];
            for i in 0..count {
                identity[i * (count + 1)] = 1.0;
            }
            let inverse = linalg::solve_spd_columns(&factor, &identity, count)?;
            let place = |i: usize| (first_node(half, steps) + inner[i]) % n;
            for i in 0..count {
                for j in 0..count {
                    out[place(i) * n + place(j)] += inverse[i * count + j];
                }
            }
        }
        Ok(out)
    }

    /// Displacement to the minimum of the quadratic model inside the bounds.
    /// `None` when the model is not convex.
    pub(super) fn newton_step(
        &self,
        reduction: &Reduction,
        bounds: &[Bounds; 4],
    ) -> Option<NewtonStep> {
        let free = free_vertices(bounds);
        let model = self.boxed(reduction, bounds, &free, &reduction.gradient);
        let minimum = model.minimum()?;
        let mut u = [0.0; 4];
        for (&v, &x) in free.iter().zip(&minimum.position) {
            u[v] = x;
        }
        Some(NewtonStep {
            displacement: self.displacement(reduction, &u, 1.0, 0.0),
            time: 0.0,
            decrease: reduction.decrease - model.value(&minimum.position),
            rest: resting(bounds, &free, &minimum),
        })
    }

    /// Newton step to the saddle of the action, a maximum in `sigma` and a minimum
    /// in the path and in the electronic flux vertices inside their interval.
    ///
    /// `reduction` belongs to a path at rest with fixed flux vertices, at its
    /// maximum in `sigma` and with the vertices `held` on the dividing surface.
    pub(super) fn saddle_step(
        &self,
        reduction: &Reduction,
        bounds: &[Bounds; 4],
        held: &[bool; 4],
    ) -> Result<NewtonStep, Refusal> {
        let interval: Vec<usize> = [0, 2]
            .into_iter()
            .filter(|&v| !bounds[v].is_pinned())
            .collect();
        let moving: Vec<usize> = [1, 3].into_iter().filter(|&v| !held[v]).collect();
        let coupling = &reduction.time_gradient;
        // Displacements of all vertices with `sigma` and with every flux vertex.
        let later = reduction.response(&moving, coupling)?;
        let curvature = reduction.time_curvature + dot(&later, coupling);
        let along = interval
            .iter()
            .map(|&w| {
                let mut u = reduction.response(&moving, &reduction.hessian[w])?;
                u[w] = 1.0;
                Ok(u)
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        let slopes: Vec<f64> = along.iter().map(|u| dot(u, coupling)).collect();
        let mut model = self.boxed(reduction, bounds, &interval, &reduction.gradient);
        let n = interval.len();
        for (a, u) in along.iter().enumerate() {
            model.gradient[a] =
                dot(u, &reduction.gradient) - slopes[a] * reduction.time / curvature;
            for (b, &w) in interval.iter().enumerate() {
                model.precision[a * n + b] =
                    dot(u, &reduction.hessian[w]) - slopes[a] * slopes[b] / curvature;
            }
        }
        let minimum = model.minimum().ok_or(Refusal::Unstable)?;
        let slope = minimum
            .position
            .iter()
            .zip(&slopes)
            .fold(reduction.time, |total, (x, s)| total + x * s);
        let time = -slope / curvature;
        let mut u = later.map(|x| time * x);
        for (x, direction) in minimum.position.iter().zip(&along) {
            for (total, d) in u.iter_mut().zip(direction) {
                *total += x * d;
            }
        }
        Ok(NewtonStep {
            displacement: self.displacement(reduction, &u, 1.0, time),
            time,
            decrease: -model.value(&minimum.position),
            rest: resting(bounds, &interval, &minimum),
        })
    }

    /// `d path / d sigma` along stationary paths, with the held vertices fixed,
    /// and the second derivative of the stationary action.
    pub(super) fn drift(
        &self,
        reduction: &Reduction,
        bounds: &[Bounds; 4],
        held: &[bool; 4],
    ) -> Result<(Vec<f64>, f64), Refusal> {
        let moving: Vec<usize> = free_vertices(bounds)
            .into_iter()
            .filter(|&v| !held[v])
            .collect();
        let u = reduction.response(&moving, &reduction.time_gradient)?;
        let curvature = reduction.time_curvature + dot(&u, &reduction.time_gradient);
        Ok((self.displacement(reduction, &u, 0.0, 1.0), curvature))
    }

    /// Quadratic model of the vertices `free` relative to their position.
    pub(super) fn boxed(
        &self,
        reduction: &Reduction,
        bounds: &[Bounds; 4],
        free: &[usize],
        gradient: &[f64; 4],
    ) -> BoxedQuadratic {
        BoxedQuadratic {
            precision: free
                .iter()
                .flat_map(|&v| free.iter().map(move |&w| reduction.hessian[v][w]))
                .collect(),
            gradient: free.iter().map(|&v| gradient[v]).collect(),
            low: free
                .iter()
                .map(|&v| bounds[v].low - self.vertex(v))
                .collect(),
            high: free
                .iter()
                .map(|&v| bounds[v].high - self.vertex(v))
                .collect(),
        }
    }

    /// Smallest `W h^2` of an element and the logarithm of the measure of all elements.
    ///
    /// `W` is the second derivative of the diabatic potentials, averaged over the
    /// electronic state and the inner nodes. The electronic trace also couples the forces
    /// at two different times. That part of the Hessian is a smooth function of both
    /// times, which the elements resolve without a correction.
    pub(super) fn measure(&self, mesh: &Mesh) -> (f64, f64) {
        let element = &mesh.element;
        let (degree, steps) = (element.degree, self.steps());
        let times = panel_times(self.sigma, mesh.elements);
        let weight: f64 = element.weights[1..degree].iter().sum();
        let (mut smallest, mut ln_measure) = (0.0_f64, 0.0);
        for (half, ring) in self.halves.iter().enumerate() {
            for panel in 0..2 {
                let length = times[(half + panel + 1) % 2].length;
                for e in 0..mesh.elements {
                    let first = panel * steps + e * degree;
                    let curvature: f64 = ring.curvature[first + 1..first + degree].iter().sum();
                    let z2 = if degree > 1 {
                        2.0 * length * curvature / weight
                    } else {
                        0.0
                    };
                    smallest = smallest.min(z2);
                    if z2 > -PI * PI {
                        ln_measure += element.log_measure(length, z2);
                    }
                }
            }
        }
        (smallest, ln_measure)
    }

    /// Momentum difference of the two panels at a flux vertex with the inner
    /// nodes relaxed: value, derivative by the four vertices and by `sigma`.
    pub(super) fn momentum(&self, reduction: &Reduction, half: usize) -> Momentum {
        let ring = &self.halves[half];
        let eliminated = &reduction.halves[half];
        let steps = self.steps();
        let nodes = 2 * steps + 1;
        let side = |node: usize| match node.cmp(&steps) {
            std::cmp::Ordering::Less => -1.0,
            std::cmp::Ordering::Equal => 0.0,
            std::cmp::Ordering::Greater => 1.0,
        };
        let row = &ring.hessian[steps * nodes..(steps + 1) * nodes];
        let mut out = Momentum {
            value: ring.momentum[0],
            slope: [0.0; 4],
            rate: ring.momentum[1],
        };
        for (c, node) in [(0, 0), (2, 2 * steps)] {
            out.slope[CORNERS[half][c]] = side(node) * row[node];
        }
        for (i, node) in inner_nodes(steps).enumerate() {
            let a = side(node) * row[node];
            out.value -= a * eliminated.newton[i];
            out.rate -= a * eliminated.drift[i];
            for c in [0, 2] {
                out.slope[CORNERS[half][c]] -= a * eliminated.corners[c][i];
            }
        }
        out
    }

    /// Whether the flux at vertex `v_0` (half 0) or `v_2` (half 1) is nuclear.
    pub(super) fn is_nuclear(branch: &Branch, half: usize) -> bool {
        matches!(branch.flux[half], Flux::Nuclear(_))
    }
}

/// Momentum difference `P = P_0 + slope.u + rate dsigma` at a flux vertex. A nuclear flux
/// pins this vertex, and its own entry of `slope` is zero.
#[derive(Debug, Clone, Copy)]
pub(super) struct Momentum {
    pub(super) value: f64,
    pub(super) slope: [f64; 4],
    pub(super) rate: f64,
}

/// Vertices that are not pinned by a nuclear flux.
pub(super) fn free_vertices(bounds: &[Bounds; 4]) -> Vec<usize> {
    (0..4).filter(|&v| !bounds[v].is_pinned()).collect()
}

/// Nodes of a half ring that are not vertices.
fn inner_nodes(steps: usize) -> impl Iterator<Item = usize> {
    (1..steps).chain(steps + 1..2 * steps)
}

/// Hessian of the inner nodes of a half ring, row-major.
fn inner_block(ring: &HalfRing) -> Vec<f64> {
    let nodes = ring.gradient.len();
    let steps = (nodes - 1) / 2;
    let mut block = Vec::with_capacity((nodes - 3) * (nodes - 3));
    for i in inner_nodes(steps) {
        let row = &ring.hessian[i * nodes..(i + 1) * nodes];
        block.extend_from_slice(&row[1..steps]);
        block.extend_from_slice(&row[steps + 1..2 * steps]);
    }
    block
}

/// Step of a constrained Newton iteration.
pub(super) struct NewtonStep {
    pub(super) displacement: Vec<f64>,
    /// Displacement of `sigma`.
    pub(super) time: f64,
    /// Decrease of the action in the quadratic model.
    pub(super) decrease: f64,
    /// Bounds on which vertices rest after the step.
    pub(super) rest: [Option<f64>; 4],
}

impl NewtonStep {
    /// Length of the gradient in the metric of the inverse Hessian.
    pub(super) fn decrement(&self) -> f64 {
        (2.0 * self.decrease.max(0.0)).sqrt()
    }
}

/// Bounds on which the `vertices` rest at a minimum of their quadratic model.
fn resting(bounds: &[Bounds; 4], vertices: &[usize], minimum: &BoxMinimum) -> [Option<f64>; 4] {
    let mut out = [None; 4];
    for (&v, held) in vertices.iter().zip(&minimum.held) {
        out[v] = held.map(|end| match end {
            End::Low => bounds[v].low,
            End::High => bounds[v].high,
        });
    }
    out
}

fn dot(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Quadratic model of the action in the four vertices.
#[derive(Clone)]
pub(super) struct Reduction {
    pub(super) gradient: [f64; 4],
    pub(super) hessian: [[f64; 4]; 4],
    pub(super) time_gradient: [f64; 4],
    /// Derivative of the action by `sigma`.
    pub(super) time: f64,
    /// Sum of the magnitudes in this derivative.
    pub(super) time_scale: f64,
    /// Second derivative by `sigma` with the inner nodes relaxed.
    pub(super) time_curvature: f64,
    /// Decrease of the action from the inner nodes alone.
    decrease: f64,
    /// `ln det` of the inner Hessian.
    pub(super) log_det: f64,
    halves: Vec<Eliminated>,
}

/// Inner nodes of one half ring, `H_ii^{-1}` applied to four vectors.
#[derive(Clone)]
struct Eliminated {
    /// Columns of `H_ii^{-1} H_iv` for start, flux and end vertex.
    corners: [Vec<f64>; 3],
    /// `H_ii^{-1} g_i`.
    newton: Vec<f64>,
    /// `H_ii^{-1} dg_i/dsigma`.
    drift: Vec<f64>,
}

impl Reduction {
    /// Displacement of the vertices `moving` under a force on all of them.
    fn response(&self, moving: &[usize], force: &[f64; 4]) -> Result<[f64; 4], Refusal> {
        let block: Vec<f64> = moving
            .iter()
            .flat_map(|&v| moving.iter().map(move |&w| self.hessian[v][w]))
            .collect();
        let rhs: Vec<f64> = moving.iter().map(|&v| -force[v]).collect();
        let factor = linalg::factor_spd(&block, moving.len())?;
        let mut out = [0.0; 4];
        for (&v, value) in moving.iter().zip(linalg::solve_spd(&factor, &rhs)?) {
            out[v] = value;
        }
        Ok(out)
    }

    fn add(
        &mut self,
        half: usize,
        ring: &HalfRing,
        shift: f64,
        weights: &[f64],
    ) -> Result<(), Refusal> {
        let nodes = ring.gradient.len();
        let steps = (nodes - 1) / 2;
        let inner: Vec<usize> = inner_nodes(steps).collect();
        let n = inner.len();
        let mut block = inner_block(ring);
        if shift > 0.0 {
            for (i, &node) in inner.iter().enumerate() {
                block[i * (n + 1)] += shift * weights[node];
            }
        }
        let factor: SpdFactor = linalg::factor_spd(&block, n)?;
        self.log_det += factor.log_det();
        let nodes_of = [0, steps, 2 * steps];
        let pick = |values: &dyn Fn(usize) -> f64| -> Vec<f64> {
            inner.iter().map(|&i| values(i)).collect()
        };
        let solve = |rhs: &[f64]| linalg::solve_spd(&factor, rhs);
        let couplings = nodes_of.map(|c| pick(&|i| ring.hessian[i * nodes + c]));
        let gradient = pick(&|i| ring.gradient[i]);
        let time_gradient = pick(&|i| ring.time_gradient[i]);
        let eliminated = Eliminated {
            corners: [
                solve(&couplings[0])?,
                solve(&couplings[1])?,
                solve(&couplings[2])?,
            ],
            newton: solve(&gradient)?,
            drift: solve(&time_gradient)?,
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        for (a, &v) in CORNERS[half].iter().enumerate() {
            let response = &eliminated.corners[a];
            self.gradient[v] += ring.gradient[nodes_of[a]] - dot(response, &gradient);
            self.time_gradient[v] +=
                ring.time_gradient[nodes_of[a]] - dot(response, &time_gradient);
            for (b, &w) in CORNERS[half].iter().enumerate() {
                self.hessian[v][w] +=
                    ring.hessian[nodes_of[a] * nodes + nodes_of[b]] - dot(response, &couplings[b]);
            }
            if shift > 0.0 {
                self.hessian[v][v] += shift * weights[nodes_of[a]];
            }
        }
        self.decrease += 0.5 * dot(&gradient, &eliminated.newton);
        self.time -= dot(&time_gradient, &eliminated.newton);
        self.time_curvature -= dot(&time_gradient, &eliminated.drift);
        self.halves.push(eliminated);
        Ok(())
    }
}
