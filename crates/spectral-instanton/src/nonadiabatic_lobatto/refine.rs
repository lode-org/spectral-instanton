//! Error of a rate from the elements of its path, without a call to the surfaces.
//!
//! A solve leaves the energies, gradients and Hessians of the surfaces at the
//! quadrature nodes of its path. They fix the surfaces in a tube around the path:
//! ```text
//! V(x0 + y) = V0 + g.y + y.H.y / 2,   V'(x0 + y) = g + H.y.
//! ```
//! Here `x0`, `V0`, `g` and `H` are functions of the time along the stored path. `H`
//! is the Lagrange interpolant of the stored Hessians, `g` the Hermite interpolant of
//! the gradients and their derivatives `H.x0'`, and `V0` the one of the energies and
//! their first two derivatives `g.x0'` and `x0'.H.x0' + g.x0''`. Energies and first
//! derivatives alone would not do. A Gauss rule integrates the polynomial through
//! them to its own sum, so the error of the rule would not show.
//!
//! In the tube the path is solved again with two more and with four more degrees.
//! With `L = ln F - 1/2 ln(-S'') + 2 ln Delta`, the index 2 for the finest path and
//! `L2'` for its value with the Hessians where that path runs, the error of `ln k` is
//! ```text
//! |S - S2| / hbar + |L - L2| + |L2' - L2| + r.
//! ```
//! The third term is the change of the curvature between the two paths. In the
//! tube it is of the same order as the error of the tube itself. The rest `r`
//! continues the two steps `|L - L1| + |S - S1| / hbar` and
//! `|L1 - L2| + |S1 - S2| / hbar` as a geometric series.
//!
//! The elements of the determinant have an error of their own. The value of the
//! solve, which has the Hessians of the surfaces at the nodes of these elements, is
//! compared in the same way with those of two and of four more degrees in the tube.

use ndarray::{s, Array1, Array2, ArrayView1, Axis};

use super::dense::from_row_major;
use super::dtn::{split_nodes, sweep_path, SurfacePart, SweepMesh};
use super::mesh::{
    assemble_gradient, assemble_hessian, path_time_curvature, OrbitSamples, PanelMesh,
    PanelSamples, Shares, TimeCurvature,
};
use super::newton::{find_stationary_path, ActionGradient, DiscreteAction, NewtonOptions};
use super::path_curvature::path_points;
use super::path_hessian::PathHessian;
use super::start::FixedSplit;
use super::LobattoGoldenOptions;
use crate::error::{GoldenRefusal, SiError};
use crate::quad::{barycentric_weights, lagrange_cardinals};

/// Quadrature nodes of a finer element beyond its degree plus one.
const EXTRA_NODES: usize = 3;
/// Largest accepted change of `S''` between the stored and the finest path, as a
/// fraction of the smaller one of the two.
const LARGEST_CHANGE: f64 = 0.25;
/// Largest ratio of a geometric series. A refinement whose second step is not smaller
/// than the first one counts nine times that step.
const LARGEST_RATIO: f64 = 0.9;

/// Coordinate of the stored nodes at a time inside an element of the path, and its
/// derivative by that time. Both run from -1 to 1.
pub(crate) type Clock<'a> = dyn Fn(f64) -> Result<(f64, f64), SiError> + 'a;

/// A stationary path as its solve has left it.
pub(crate) struct StoredPath<'a> {
    pub masses: &'a [f64],
    pub period: f64,
    pub hbar: f64,
    pub free: bool,
    pub hop: &'a [f64],
    pub tau: f64,
    pub action: f64,
    pub time: TimeCurvature,
    /// `tau` is beside a surface without time and stands for a stationary one that is
    /// closer to it. The finer paths keep it, because they cannot resolve the closer one.
    pub beside_stop: bool,
    /// Quadrature nodes of an element.
    pub nodes: &'a [f64],
    /// Lengths of the elements of both panels.
    pub shares: &'a [Shares; 2],
    /// Path and surfaces at these nodes. `dx` is the derivative by their coordinate.
    pub samples: &'a OrbitSamples,
    pub hessians: &'a [Vec<Vec<f64>>; 2],
    pub clock: &'a Clock<'a>,
}

impl StoredPath<'_> {
    /// `tau` at twice the distance from the stop that the path is beside.
    fn twice_as_far(&self) -> Option<f64> {
        let stop = if self.tau.abs() < 0.5 * self.period {
            0.0
        } else {
            self.period
        };
        self.beside_stop.then_some(2.0 * self.tau - stop)
    }
}

/// Interpolation from the quadrature nodes of an element.
struct Interpolation {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    /// `slopes[[i, j]]` is the derivative of the cardinal polynomial `j` at node `i`.
    slopes: Array2<f64>,
    /// Second derivative of every cardinal polynomial at its own node.
    bends: Vec<f64>,
}

/// Weights of the values at the nodes and of their derivatives for one point.
struct Stencil {
    lagrange: Array1<f64>,
    /// Hermite interpolation of values and first derivatives.
    first: [Array1<f64>; 2],
    /// Hermite interpolation of values and their first two derivatives.
    second: [Array1<f64>; 3],
}

impl Interpolation {
    fn new(nodes: &[f64]) -> Result<Self, SiError> {
        let weights = barycentric_weights(nodes)?;
        let n = nodes.len();
        let mut slopes = Array2::<f64>::zeros((n, n));
        let mut bends = Vec::with_capacity(n);
        for i in 0..n {
            let (mut slope, mut squares) = (0.0, 0.0);
            for j in (0..n).filter(|&j| j != i) {
                let inverse = (nodes[i] - nodes[j]).recip();
                slopes[[i, j]] = weights[j] / weights[i] * inverse;
                slope += inverse;
                squares += inverse * inverse;
            }
            slopes[[i, i]] = slope;
            bends.push(slope * slope - squares);
        }
        Ok(Self {
            nodes: nodes.to_vec(),
            weights,
            slopes,
            bends,
        })
    }

    fn at(&self, xi: f64) -> Result<Stencil, SiError> {
        let lagrange = Array1::from(lagrange_cardinals(&self.nodes, &self.weights, xi)?);
        let n = self.nodes.len();
        let mut first = [0; 2].map(|_| Array1::zeros(n));
        let mut second = [0; 3].map(|_| Array1::zeros(n));
        for (i, cardinal) in lagrange.iter().enumerate() {
            let t = xi - self.nodes[i];
            let (slope, bend) = (self.slopes[[i, i]], self.bends[i]);
            let (square, cube) = (cardinal.powi(2), cardinal.powi(3));
            first[0][i] = square * (1.0 - 2.0 * slope * t);
            first[1][i] = square * t;
            second[0][i] =
                cube * (1.0 - 3.0 * slope * t + (6.0 * slope * slope - 1.5 * bend) * t * t);
            second[1][i] = cube * (t - 3.0 * slope * t * t);
            second[2][i] = cube * 0.5 * t * t;
        }
        Ok(Stencil {
            lagrange,
            first,
            second,
        })
    }
}

/// The path and its surface at the nodes of one element, one row per node. All
/// derivatives are those by the coordinate of the nodes.
struct StoredElement {
    place: Array2<f64>,
    tangent: Array2<f64>,
    /// `V0` and its first two derivatives.
    energy: [Array1<f64>; 3],
    /// `g` and its derivative.
    gradient: [Array2<f64>; 2],
    /// `H` and its derivative, one row-major Hessian per row.
    hessian: [Array2<f64>; 2],
}

impl StoredElement {
    fn new(
        rule: &Interpolation,
        panel: &PanelSamples,
        hessians: &[Vec<f64>],
        element: usize,
        d: usize,
    ) -> Result<Self, SiError> {
        let n = rule.nodes.len();
        let rows = |values: &[f64], width: usize| {
            let start = element * n * width;
            from_row_major(n, width, values[start..start + n * width].to_vec())
        };
        let own = &hessians[element * n..(element + 1) * n];
        let hessian = from_row_major(n, d * d, own.concat())?;
        let (place, tangent) = (rows(&panel.x, d)?, rows(&panel.dx, d)?);
        let gradient = rows(&panel.gradient, d)?;
        let mut turn = Array2::<f64>::zeros((n, d));
        for ((mut row, hessian), tangent) in
            turn.rows_mut().into_iter().zip(own).zip(tangent.rows())
        {
            for (value, line) in row.iter_mut().zip(hessian.chunks_exact(d)) {
                *value = ArrayView1::from(line).dot(&tangent);
            }
        }
        let bend = rule.slopes.dot(&tangent);
        let contract = |a: &Array2<f64>, b: &Array2<f64>| (a * b).sum_axis(Axis(1));
        let energy = [
            rows(&panel.energy, 1)?.column(0).to_owned(),
            contract(&gradient, &tangent),
            contract(&turn, &tangent) + contract(&gradient, &bend),
        ];
        Ok(Self {
            place,
            tangent,
            energy,
            gradient: [gradient, turn],
            hessian: [hessian.clone(), rule.slopes.dot(&hessian)],
        })
    }
}

/// Stored path and surface at one time.
struct Expansion {
    place: Array1<f64>,
    /// Derivative of the place by the time inside the element of the path.
    velocity: Array1<f64>,
    energy: f64,
    gradient: Array1<f64>,
}

impl Expansion {
    /// Energy and gradient at `x` with the Hessian at that time.
    fn values(&self, hessian: &[f64], x: &[f64]) -> (f64, Vec<f64>) {
        let away = &ArrayView1::from(x) - &self.place;
        let pull: Array1<f64> = hessian
            .chunks_exact(x.len())
            .map(|line| ArrayView1::from(line).dot(&away))
            .collect();
        let energy = self.energy + self.gradient.dot(&away) + 0.5 * pull.dot(&away);
        (energy, (&self.gradient + &pull).to_vec())
    }
}

/// The surfaces around a stored path.
pub(super) struct Tube<'a> {
    path: &'a StoredPath<'a>,
    rule: Interpolation,
    panels: [Vec<StoredElement>; 2],
}

/// What a path contributes to `ln k`.
#[derive(Clone, Copy)]
struct Level {
    /// `S / hbar`.
    action: f64,
    /// `L = ln F - 1/2 ln(-S'') + 2 ln Delta`.
    prefactor: f64,
}

impl Level {
    fn distance(self, other: Self) -> f64 {
        (self.action - other.action).abs() + (self.prefactor - other.prefactor).abs()
    }
}

/// A path of the tube on finer elements.
struct Refined {
    mesh: PanelMesh,
    /// Parts of every element of the stored path.
    parts: [Vec<usize>; 2],
    z: Vec<f64>,
    samples: OrbitSamples,
    time: TimeCurvature,
    /// Without the coupling at its hop.
    level: Level,
}

impl Refined {
    fn hop(&self) -> &[f64] {
        &self.z[..self.mesh.layout.dim]
    }

    fn tau(&self) -> f64 {
        self.z[self.mesh.layout.n_coord]
    }
}

/// The refusal of a stored path that is too far from the exact one.
fn too_coarse(error: f64, curvature_change: f64) -> SiError {
    SiError::golden(GoldenRefusal::CoarsePath {
        error,
        curvature_change,
    })
}

/// A finer path that does not exist or is refused leaves the stored one without an
/// error. An eigenvalue inside its rounding error is no matter of the elements.
fn or_too_coarse<T>(finer: Result<T, SiError>) -> Result<T, SiError> {
    finer.map_err(|error| match error {
        SiError::Golden(_) => too_coarse(f64::INFINITY, f64::INFINITY),
        other => other,
    })
}

/// What is left behind two steps of a sequence, as a geometric series.
fn remainder([first, second]: [f64; 2]) -> f64 {
    let ratio = if first > 0.0 {
        (second / first).min(LARGEST_RATIO)
    } else {
        LARGEST_RATIO
    };
    second * ratio / (1.0 - ratio)
}

/// `(element, xi)` on elements that are equal parts of those of the path, `parts` for each.
fn within_parts((element, xi): (usize, f64), parts: &[usize]) -> (usize, f64) {
    let position = 0.5 * (xi + 1.0) * parts[element] as f64;
    let part = (position as usize).min(parts[element] - 1);
    let start = part as f64;
    let before: usize = parts[..element].iter().sum();
    (before + part, 2.0 * (position - start) - 1.0)
}

impl<'a> Tube<'a> {
    pub fn new(path: &'a StoredPath<'a>) -> Result<Self, SiError> {
        let rule = Interpolation::new(path.nodes)?;
        let d = path.masses.len();
        let panel = |alpha: usize| {
            let (samples, hessians) = (&path.samples[alpha], &path.hessians[alpha]);
            (0..hessians.len() / path.nodes.len())
                .map(|element| StoredElement::new(&rule, samples, hessians, element, d))
                .collect::<Result<Vec<_>, _>>()
        };
        let panels = [panel(0)?, panel(1)?];
        Ok(Self { path, rule, panels })
    }

    fn expansion(&self, alpha: usize, (element, time): (usize, f64)) -> Result<Expansion, SiError> {
        let (xi, rate) = (self.path.clock)(time)?;
        let (stored, stencil) = (&self.panels[alpha][element], self.rule.at(xi)?);
        let ([v0, v1, v2], [g0, g1]) = (&stored.energy, &stored.gradient);
        let ([s0, s1, s2], [f0, f1]) = (&stencil.second, &stencil.first);
        Ok(Expansion {
            place: stencil.lagrange.dot(&stored.place),
            velocity: stencil.lagrange.dot(&stored.tangent) * rate,
            energy: s0.dot(v0) + s1.dot(v1) + s2.dot(v2),
            gradient: f0.dot(g0) + f1.dot(g1),
        })
    }

    /// Hessian at one time on the stored path, or beside it at `x`. The surface is known
    /// to third order only along the path, so only that part of the way to `x` counts.
    /// `part` of it is given.
    fn hessian(
        &self,
        alpha: usize,
        (element, time): (usize, f64),
        x: Option<&[f64]>,
        part: SurfacePart,
    ) -> Result<Vec<f64>, SiError> {
        let (xi, _) = (self.path.clock)(time)?;
        let (stored, stencil) = (&self.panels[alpha][element], self.rule.at(xi)?.lagrange);
        let step = match part {
            SurfacePart::Whole => 1,
            SurfacePart::Diagonal => self.path.masses.len() + 1,
        };
        let entries = |stored: &Array2<f64>| stencil.dot(&stored.slice(s![.., ..;step]));
        let mut hessian = entries(&stored.hessian[0]);
        if let Some(x) = x {
            let (place, tangent) = (stencil.dot(&stored.place), stencil.dot(&stored.tangent));
            let (mut along, mut length) = (0.0, 0.0);
            for (a, mass) in self.path.masses.iter().enumerate() {
                along += mass * tangent[a] * (x[a] - place[a]);
                length += mass * tangent[a] * tangent[a];
            }
            if length > 0.0 {
                hessian.scaled_add(along / length, &entries(&stored.hessian[1]));
            }
        }
        Ok(hessian.to_vec())
    }

    /// `ln F` with the Hessians of the stored path, or with those where `finer` runs.
    fn log_fluctuation(
        &self,
        sweep: &SweepMesh,
        hop: &[f64],
        tau: f64,
        time: &TimeCurvature,
        finer: Option<&Refined>,
    ) -> Result<f64, SiError> {
        let (masses, free) = (self.path.masses, self.path.free);
        let durations = [0.5 * tau, 0.5 * (self.path.period - tau)];
        let swept = sweep_path(
            sweep,
            hop,
            durations,
            masses,
            free,
            time,
            &mut |alpha, nodes, part| {
                let moved = finer
                    .map(|finer| self.places(finer, alpha, nodes))
                    .transpose()?;
                nodes
                    .iter()
                    .enumerate()
                    .map(|(row, &node)| {
                        let d = masses.len();
                        let x = moved.as_ref().map(|places| &places[row * d..(row + 1) * d]);
                        self.hessian(alpha, node, x, part)
                    })
                    .collect()
            },
        );
        Ok(or_too_coarse(swept)?.log_prefactor_ratio)
    }

    /// Coordinates of a finer path at times of the stored one, one row per time.
    fn places(
        &self,
        finer: &Refined,
        alpha: usize,
        nodes: &[(usize, f64)],
    ) -> Result<Vec<f64>, SiError> {
        let nodes: Vec<_> = nodes
            .iter()
            .map(|&node| within_parts(node, &finer.parts[alpha]))
            .collect();
        path_points(&finer.mesh, &finer.z, alpha, &nodes)
    }

    /// Stationary path of the tube with the elements of the stored one in `parts` equal
    /// parts of `degree`. It starts from `tau`, and keeps it beside a stop.
    fn refine(
        &self,
        parts: &[Vec<usize>; 2],
        degree: usize,
        tau: f64,
        sweep: &SweepMesh,
    ) -> Result<Refined, SiError> {
        let path = self.path;
        let shares = [0, 1].map(|alpha| {
            path.shares[alpha]
                .iter()
                .zip(&parts[alpha])
                .flat_map(|(share, &parts)| std::iter::repeat_n(share / parts as f64, parts))
                .collect()
        });
        let mesh = PanelMesh::new(path.masses.len(), shares, degree, EXTRA_NODES)?;
        let nodes = [0, 1].map(|alpha| split_nodes(&parts[alpha], &mesh.element.nodes));
        let points = |alpha: usize| {
            let at = |&node: &(usize, f64)| self.expansion(alpha, node);
            nodes[alpha].iter().map(at).collect::<Result<Vec<_>, _>>()
        };
        let hessians = |alpha: usize| {
            let at = |&node: &(usize, f64)| self.hessian(alpha, node, None, SurfacePart::Whole);
            nodes[alpha].iter().map(at).collect::<Result<Vec<_>, _>>()
        };
        let mut action = TubeAction {
            path,
            mesh: &mesh,
            points: [points(0)?, points(1)?],
            hessians: [hessians(0)?, hessians(1)?],
        };
        let mut z = self.start(&action, parts)?;
        z[mesh.layout.n_coord] = tau;
        let newton = NewtonOptions {
            // The rounding error of the gradient decides.
            tolerance: 1e-13,
            max_iterations: 40,
            min_split: 0.0,
            whole_steps: false,
            trace: None,
        };
        let found = or_too_coarse(if path.beside_stop {
            find_stationary_path(&mut FixedSplit(&mut action), &mut z, None, &newton)
        } else {
            find_stationary_path(&mut action, &mut z, None, &newton)
        })?;
        if !found.converged() {
            return Err(too_coarse(f64::INFINITY, f64::INFINITY));
        }
        let time = or_too_coarse(path_time_curvature(
            path.masses,
            path.period,
            &mesh,
            &z,
            &found.samples,
            &action.hessians,
            path.free,
            path.time.hop_coupling.is_some(),
        ))?;
        let (hop, tau) = (&z[..mesh.layout.dim], z[mesh.layout.n_coord]);
        let log_fluctuation = self.log_fluctuation(sweep, hop, tau, &time, None)?;
        Ok(Refined {
            level: Level {
                action: found.action / path.hbar,
                prefactor: log_fluctuation - 0.5 * rgsafemath_core::ln_certified(time.value.abs()),
            },
            samples: found.samples,
            time,
            mesh,
            parts: parts.clone(),
            z,
        })
    }

    /// The stored path in the basis of `action`, without its `tau`.
    fn start(&self, action: &TubeAction<'_>, parts: &[Vec<usize>; 2]) -> Result<Vec<f64>, SiError> {
        let (mesh, d) = (action.mesh, self.path.masses.len());
        let mut z = vec![0.0; mesh.layout.n_coord + 1];
        for (alpha, parts) in parts.iter().enumerate() {
            let ends = split_nodes(parts, &[-1.0, 1.0]);
            for e in 0..mesh.layout.elements[alpha] {
                let offsets = mesh.layout.element_offsets(alpha, e);
                for (&offset, &end) in offsets.iter().zip(&ends[2 * e..2 * e + 2]) {
                    let vertex = self.expansion(alpha, end)?.place;
                    z[offset..offset + d].copy_from_slice(&vertex.to_vec());
                }
                // The derivatives of the bubbles are orthonormal.
                let first = e * mesh.element.nodes.len();
                for ((point, weight), shape) in action.points[alpha][first..]
                    .iter()
                    .zip(&mesh.element.weights)
                    .zip(&mesh.element.shapes)
                {
                    let share = weight / parts[ends[2 * e].0] as f64;
                    for (&offset, slope) in offsets.iter().zip(&shape.derivatives).skip(2) {
                        for (value, velocity) in z[offset..].iter_mut().zip(&point.velocity) {
                            *value += share * slope * velocity;
                        }
                    }
                }
            }
        }
        Ok(z)
    }

    /// Error of `ln k` from the elements of the stored path.
    ///
    /// The finer paths have two and four degrees more than `degree` on every element of
    /// the stored one, which is divided into its `parts`. The elements of `sweep`
    /// give the determinants of all paths and need a small error of their own. `coupling`
    /// is asked for its value at the hops.
    ///
    /// A path beside a stop has the change of `ln k` between it and the stationary one in its
    /// error too, from the path twice as far away.
    ///
    /// Refused with [`GoldenRefusal::CoarsePath`] when there is no finer path, when `S''`
    /// changes by more than a quarter, and when the error is one or more.
    pub fn path_error(
        &self,
        sweep: &SweepMesh,
        parts: &[Vec<usize>; 2],
        degree: usize,
        coupling: &mut dyn FnMut(&[f64]) -> Result<f64, SiError>,
    ) -> Result<f64, SiError> {
        let path = self.path;
        let log_fluctuation = self.log_fluctuation(sweep, path.hop, path.tau, &path.time, None)?;
        let stored = Level {
            action: path.action / path.hbar,
            prefactor: log_fluctuation - 0.5 * rgsafemath_core::ln_certified(path.time.value.abs()),
        };
        let middle = self.refine(parts, degree + 2, path.tau, sweep)?;
        let finest = self.refine(parts, degree + 4, path.tau, sweep)?;
        let farther = match path.twice_as_far() {
            Some(tau) => Some(self.refine(parts, degree + 4, tau, sweep)?),
            None => None,
        };
        let beside = (self.prefactor_there(&finest, sweep)? - finest.level.prefactor).abs();
        let mut with_coupling = |level: Level, hop: &[f64]| -> Result<Level, SiError> {
            let coupling = or_too_coarse(coupling(hop))?;
            Ok(Level {
                prefactor: level.prefactor + 2.0 * rgsafemath_core::ln_certified(coupling.abs()),
                ..level
            })
        };
        let levels = [
            with_coupling(stored, path.hop)?,
            with_coupling(middle.level, middle.hop())?,
            with_coupling(finest.level, finest.hop())?,
        ];
        let steps = [levels[0].distance(levels[1]), levels[1].distance(levels[2])];
        let mut error = levels[0].distance(levels[2]) + beside + remainder(steps);
        if let Some(farther) = farther {
            // The stationary path can be as far away on the other side of the stop.
            let farther = with_coupling(farther.level, farther.hop())?;
            error += 2.0 * levels[2].distance(farther);
        }
        let (own, finer) = (path.time.value, finest.time.value);
        let curvature_change = (own - finer).abs() / own.abs().min(finer.abs());
        if curvature_change <= LARGEST_CHANGE && error < 1.0 {
            Ok(error)
        } else {
            Err(too_coarse(error, curvature_change))
        }
    }

    /// Error of the `log_fluctuation` that the elements of `sweep` have given with the
    /// Hessians at their own nodes, by two and by four more degrees.
    pub fn determinant_error(
        &self,
        sweep: &SweepMesh,
        log_fluctuation: f64,
    ) -> Result<f64, SiError> {
        let finer = |more: usize| {
            let mesh = SweepMesh {
                degree: sweep.degree + more,
                ..sweep.clone()
            };
            let path = self.path;
            self.log_fluctuation(&mesh, path.hop, path.tau, &path.time, None)
        };
        let (middle, finest) = (finer(2)?, finer(4)?);
        let steps = [log_fluctuation - middle, middle - finest].map(f64::abs);
        Ok((log_fluctuation - finest).abs() + remainder(steps))
    }

    /// `L` of a finer path with the Hessians where it runs, without the coupling.
    fn prefactor_there(&self, finer: &Refined, sweep: &SweepMesh) -> Result<f64, SiError> {
        let (path, mesh) = (self.path, &finer.mesh);
        let hessians = |alpha: usize| {
            let nodes = split_nodes(&finer.parts[alpha], &mesh.element.nodes);
            nodes
                .iter()
                .zip(finer.samples[alpha].x.chunks_exact(path.masses.len()))
                .map(|(&node, x)| self.hessian(alpha, node, Some(x), SurfacePart::Whole))
                .collect::<Result<Vec<_>, _>>()
        };
        let time = or_too_coarse(path_time_curvature(
            path.masses,
            path.period,
            mesh,
            &finer.z,
            &finer.samples,
            &[hessians(0)?, hessians(1)?],
            path.free,
            path.time.hop_coupling.is_some(),
        ))?;
        let (hop, tau) = (finer.hop(), finer.tau());
        let log_fluctuation = self.log_fluctuation(sweep, hop, tau, &time, Some(finer))?;
        Ok(log_fluctuation - 0.5 * rgsafemath_core::ln_certified(time.value.abs()))
    }
}

/// Full-period action on the surfaces of a tube.
struct TubeAction<'a> {
    path: &'a StoredPath<'a>,
    mesh: &'a PanelMesh,
    /// The tube at the quadrature nodes of `mesh`.
    points: [Vec<Expansion>; 2],
    hessians: [Vec<Vec<f64>>; 2],
}

impl DiscreteAction for TubeAction<'_> {
    type Samples = OrbitSamples;

    fn period(&self) -> f64 {
        self.path.period
    }

    fn hbar(&self) -> f64 {
        self.path.hbar
    }

    fn sample(&mut self, z: &[f64]) -> Result<OrbitSamples, SiError> {
        Ok([0, 1].map(|alpha| {
            let (x, dx) = self.mesh.positions(z, alpha);
            let (energy, gradient): (Vec<_>, Vec<_>) = self.points[alpha]
                .iter()
                .zip(&self.hessians[alpha])
                .zip(x.chunks_exact(self.mesh.layout.dim))
                .map(|((point, hessian), x)| point.values(hessian, x))
                .unzip();
            PanelSamples {
                x,
                dx,
                energy,
                gradient: gradient.concat(),
            }
        }))
    }

    fn gradient(&self, z: &[f64], samples: &OrbitSamples) -> ActionGradient {
        assemble_gradient(self.path.masses, self.path.period, self.mesh, z, samples)
    }

    fn hessian(&mut self, z: &[f64], samples: &OrbitSamples) -> Result<PathHessian, SiError> {
        let (masses, period) = (self.path.masses, self.path.period);
        assemble_hessian(
            masses,
            period,
            self.mesh,
            z,
            samples,
            &self.hessians,
            self.path.free,
        )
    }

    fn rigid_basis(&self, z: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        self.path
            .free
            .then(|| self.mesh.rigid_basis(z, self.path.masses))
            .transpose()
    }
}

/// Error of `ln k` from the basis of a stored path with one element per panel.
///
/// The elements of the finer paths have the length that the determinant needs at
/// degree 8. The basis may be another one than that of Lobatto elements.
pub(crate) fn path_error(
    path: &StoredPath<'_>,
    coupling: &mut dyn FnMut(&[f64]) -> Result<f64, SiError>,
) -> Result<f64, SiError> {
    let durations = [0.5 * path.tau, 0.5 * (path.period - path.tau)];
    let options = LobattoGoldenOptions::default();
    let (masses, hessians, degree) = (path.masses, path.hessians, options.degree);
    let sweep = SweepMesh::new(path.shares, durations, masses, hessians, degree, &options)?;
    Tube::new(path)?.path_error(&sweep, &sweep.parts, degree, coupling)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quad::gauss_legendre_rule;

    /// A polynomial by its coefficients, and its first two derivatives.
    fn polynomial(coefficients: &[f64], xi: f64) -> [f64; 3] {
        coefficients.iter().rev().fold([0.0; 3], |[p, dp, ddp], c| {
            [p * xi + c, dp * xi + p, ddp * xi + 2.0 * dp]
        })
    }

    #[test]
    fn interpolants_are_exact_for_their_degree() {
        for n in [3, 5, 8, 12] {
            let nodes = gauss_legendre_rule(n).unwrap().nodes;
            let rule = Interpolation::new(&nodes).unwrap();
            let coefficients: Vec<f64> = (0..3 * n).map(|k| (1.3 * k as f64).cos()).collect();
            let check = |order: usize, value: &dyn Fn(&Stencil, &[[f64; 3]]) -> f64| {
                let own = &coefficients[..order * n];
                let data: Vec<_> = nodes.iter().map(|&xi| polynomial(own, xi)).collect();
                for xi in [-1.0, -0.77, 0.1, nodes[1], 1.0] {
                    let (got, expected) =
                        (value(&rule.at(xi).unwrap(), &data), polynomial(own, xi)[0]);
                    assert!(
                        (got - expected).abs() < 1e-11,
                        "{n} nodes, order {order}, {xi}: {got} and {expected}"
                    );
                }
            };
            let sum = |weights: &Array1<f64>, data: &[[f64; 3]], k: usize| -> f64 {
                weights
                    .iter()
                    .zip(data)
                    .map(|(w, values)| w * values[k])
                    .sum()
            };
            check(1, &|at, data| sum(&at.lagrange, data, 0));
            check(2, &|at, data| {
                (0..2).map(|k| sum(&at.first[k], data, k)).sum()
            });
            check(3, &|at, data| {
                (0..3).map(|k| sum(&at.second[k], data, k)).sum()
            });
            let own: Vec<_> = nodes
                .iter()
                .map(|&xi| polynomial(&coefficients[..n], xi))
                .collect();
            for (row, expected) in rule.slopes.rows().into_iter().zip(&own) {
                let slope = sum(&row.to_owned(), &own, 0);
                assert!((slope - expected[1]).abs() < 1e-11, "{n} nodes");
            }
        }
    }

    #[test]
    fn a_time_lies_in_the_part_that_contains_it() {
        for (node, parts, expected) in [
            ((1, -0.5), [1, 1, 1], (1, -0.5)),
            ((0, -1.0), [4, 1, 1], (0, -1.0)),
            ((0, 1.0), [4, 1, 1], (3, 1.0)),
            ((2, 0.25), [2, 2, 2], (5, -0.5)),
            ((2, 0.25), [1, 3, 2], (5, -0.5)),
            ((1, -0.4), [5, 5, 5], (6, 0.0)),
        ] {
            let (element, xi) = within_parts(node, &parts);
            assert_eq!(element, expected.0, "{node:?} in {parts:?} parts");
            assert!((xi - expected.1).abs() < 1e-15, "{xi} and {expected:?}");
        }
    }
}
