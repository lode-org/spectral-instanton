//! The closed path through the reactant, the bridge, the product and the bridge again, with a
//! given time on each.
//!
//! Each piece is a list of Gauss-Lobatto elements in mass-weighted coordinates. The points inside
//! of an element are eliminated first. What is left couples the ends of the elements, and its
//! determinant over those of the elements is the one of `M - 1`.

use rgsafemath_core::{exact_sum_f64, ln_certified};

use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::Local;
use crate::quad::{gauss_lobatto_rule, legendre_p_and_deriv};

/// Size of the last step over the reach of the path, and of the time over `beta`.
const CONVERGED: f64 = 1e-9;
/// Largest phase of the fastest vibration in the element at the end of a piece.
const PHASE: f64 = 5.0;
/// Length of an element over that of the one before it, towards the middle of a piece.
const GROWTH: f64 = 1.6;

/// A surface in mass-weighted coordinates.
pub(crate) trait Surface {
    fn local(&self, x: &[f64]) -> Local;
}

/// A surface whose higher derivatives are known too.
pub(crate) trait Smooth: Surface {
    /// Third and fourth derivatives, with the index of the first one running slowest.
    fn higher(&self, x: &[f64]) -> [Vec<f64>; 2];
}

/// The surfaces of a path by their place in [`Ring::surfaces`].
pub(crate) const REACTANT: usize = 0;
pub(crate) const BRIDGE: usize = 1;
pub(crate) const PRODUCT: usize = 2;

/// Path without a time on the bridge, and with it.
pub(crate) const DIRECT: [usize; 2] = [REACTANT, PRODUCT];
pub(crate) const THROUGH_BRIDGE: [usize; 4] = [REACTANT, BRIDGE, PRODUCT, BRIDGE];

/// How fine the paths and the integral over the times on the bridge are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    /// Degree of an element.
    pub degree: usize,
    /// Nodes over the total time on the bridge, and over the difference of its two parts.
    pub nodes: [usize; 2],
    pub newton_steps: usize,
}

pub(crate) struct Ring<'a, S> {
    pub surfaces: [&'a S; 3],
    pub dimension: usize,
    /// Degree of an element.
    pub degree: usize,
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
    /// `int phi_i' phi_j' dxi`, row-major.
    pub stiffness: Vec<f64>,
    /// Shares of the elements in a piece on each surface.
    shares: [Vec<f64>; 3],
    /// Largest step of a point.
    pub reach: f64,
    /// Newton steps after which a path is lost.
    pub newton_steps: usize,
    /// Whether a piece may have a negative time.
    pub inverted: bool,
}

/// One element of a solved path.
#[derive(Clone, Debug)]
pub(crate) struct Element {
    pub surface: usize,
    pub piece: usize,
    pub share: f64,
    /// Places of its points in the path.
    pub points: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct ClosedPath {
    pub x: Vec<f64>,
    pub times: Vec<f64>,
    pub action: f64,
    /// `ln |det(M - 1)|`.
    pub log_determinant: f64,
    /// Second derivative of the action by the time that moves from one piece to another.
    pub curvature: Option<f64>,
}

/// Equations of one element, row-major with the points of both ends in it.
struct Block {
    matrix: Vec<f64>,
    gradient: Vec<f64>,
    /// Derivative of the gradient by the time of its piece.
    by_time: Vec<f64>,
}

impl<'a, S: Surface> Ring<'a, S> {
    /// `fastest` is the largest frequency on the reactant and on the product.
    pub fn new(
        surfaces: [&'a S; 3],
        dimension: usize,
        grid: Grid,
        fastest: [f64; 2],
        beta: f64,
        reach: f64,
    ) -> Result<Self, SiError> {
        let degree = grid.degree;
        let rule = gauss_lobatto_rule(degree + 1)?;
        let n = degree + 1;
        let values: Vec<f64> = (rule.nodes.iter())
            .map(|x| legendre_p_and_deriv(degree, *x).0)
            .collect();
        let corner = 0.25 * (degree * (degree + 1)) as f64;
        let derivative = |i: usize, j: usize| match (i, j) {
            (0, 0) => -corner,
            (i, j) if i == j && i == degree => corner,
            (i, j) if i == j => 0.0,
            (i, j) => values[i] / values[j] / (rule.nodes[i] - rule.nodes[j]),
        };
        let stiffness = (0..n * n)
            .map(|cell| {
                let (a, b) = (cell / n, cell % n);
                let parts = (0..n).map(|k| rule.weights[k] * derivative(k, a) * derivative(k, b));
                exact_sum_f64(&parts.collect::<Vec<_>>())
            })
            .collect();
        Ok(Self {
            surfaces,
            dimension,
            degree,
            nodes: rule.nodes,
            weights: rule.weights,
            stiffness,
            shares: [
                shares(fastest[0] * beta),
                vec![0.5, 0.5],
                shares(fastest[1] * beta),
            ],
            reach,
            newton_steps: grid.newton_steps,
            inverted: false,
        })
    }

    pub fn elements(&self, pieces: &[usize]) -> Vec<Element> {
        let mut elements = Vec::new();
        let mut first = 0;
        for (piece, &surface) in pieces.iter().enumerate() {
            for &share in &self.shares[surface] {
                elements.push(Element {
                    surface,
                    piece,
                    share,
                    points: (first..=first + self.degree).collect(),
                });
                first += self.degree;
            }
        }
        if let Some(last) = elements.last_mut().and_then(|own| own.points.last_mut()) {
            *last = 0;
        }
        elements
    }

    /// Number of points on the pieces.
    pub fn count(&self, pieces: &[usize]) -> usize {
        let elements = pieces.iter().map(|surface| self.shares[*surface].len());
        self.degree * elements.sum::<usize>()
    }

    /// The point where the piece ends, by its place in the path.
    pub fn end_of(&self, pieces: &[usize], piece: usize) -> usize {
        self.count(&pieces[..=piece]) % self.count(pieces)
    }

    /// Part of the whole time that each point of a path stands for.
    pub fn shares_of_time(&self, pieces: &[usize], times: &[f64]) -> Vec<f64> {
        let whole: f64 = times.iter().sum();
        let mut shares = vec![0.0; self.count(pieces)];
        for element in self.elements(pieces) {
            for (point, weight) in element.points.iter().zip(&self.weights) {
                shares[*point] += 0.5 * weight * element.share * times[element.piece] / whole;
            }
        }
        shares
    }

    /// The path with these times. With `moving` time goes from the first of the two pieces to the
    /// second until the action is stationary.
    pub fn solve(
        &self,
        pieces: &[usize],
        moving: Option<[usize; 2]>,
        start: &[f64],
        times: &[f64],
    ) -> Result<ClosedPath, SiError> {
        let d = self.dimension;
        let elements = self.elements(pieces);
        let mut x = start.to_vec();
        let mut times = times.to_vec();
        for _ in 0..self.newton_steps {
            if !self.inverted && !times.iter().all(|time| *time > 0.0) {
                break;
            }
            let mut action = Vec::with_capacity(2 * elements.len());
            let mut by_time = vec![0.0; pieces.len()];
            let mut twice_by_time = vec![0.0; pieces.len()];
            let blocks: Vec<Block> = elements
                .iter()
                .map(|element| {
                    self.block(
                        element,
                        &x,
                        times[element.piece],
                        &mut action,
                        &mut by_time[element.piece],
                        &mut twice_by_time[element.piece],
                    )
                })
                .collect();
            let sign = |piece: usize| match moving {
                Some([from, _]) if piece == from => -1.0,
                Some([_, to]) if piece == to => 1.0,
                _ => 0.0,
            };
            let condensed =
                Condensed::new(&elements, &blocks, x.len() / d, d, |own| sign(own.piece))?;
            let [still, along] = &condensed.solutions;
            let (change, curvature) = match moving {
                None => (0.0, None),
                Some([from, to]) => {
                    let own = twice_by_time[from] + twice_by_time[to];
                    let coupled = condensed.by_time.iter();
                    let [still, along] = [still, along].map(|solution| {
                        let parts = coupled.clone().zip(solution).map(|(c, x)| c * x);
                        exact_sum_f64(&parts.collect::<Vec<_>>())
                    });
                    let curvature = own - along;
                    let slope = by_time[to] - by_time[from];
                    (-(slope - still) / curvature, Some(curvature))
                }
            };
            let step: Vec<f64> = (still.iter().zip(along))
                .map(|(still, along)| -(still + along * change))
                .collect();
            let largest = step.iter().fold(0.0_f64, |most, own| most.max(own.abs()));
            if !(largest.is_finite() && change.is_finite()) {
                break;
            }
            let shortest = moving.map_or(f64::INFINITY, |pair| {
                pair.iter()
                    .fold(f64::INFINITY, |least, k| least.min(times[*k]))
            });
            let part = (0.5 * shortest / change.abs())
                .min(self.reach / largest)
                .min(1.0);
            let part = if part.is_nan() { 1.0 } else { part };
            for (own, step) in x.iter_mut().zip(&step) {
                *own += part * step;
            }
            if let Some([from, to]) = moving {
                times[from] -= part * change;
                times[to] += part * change;
            }
            let longest = times.iter().copied().fold(0.0, f64::max);
            if part == 1.0 && (largest / self.reach).max(change.abs() / longest) < CONVERGED {
                return Ok(ClosedPath {
                    x,
                    times,
                    action: exact_sum_f64(&action),
                    log_determinant: condensed.log_determinant,
                    curvature,
                });
            }
        }
        Err(SiError::runtime(
            "the path through the bridge does not converge",
        ))
    }

    fn block(
        &self,
        element: &Element,
        x: &[f64],
        time: f64,
        action: &mut Vec<f64>,
        by_time: &mut f64,
        twice_by_time: &mut f64,
    ) -> Block {
        let (d, n) = (self.dimension, self.degree + 1);
        let length = element.share * time;
        let point = |a: usize| &x[element.points[a] * d..(element.points[a] + 1) * d];
        let mut matrix = vec![0.0; n * d * n * d];
        let mut gradient = vec![0.0; n * d];
        let mut slope = vec![0.0; n * d];
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        for a in 0..n {
            let own = point(a);
            let mut pull = vec![0.0; d];
            for b in 0..n {
                let stiffness = self.stiffness[a * n + b];
                for (i, (pull, other)) in pull.iter_mut().zip(point(b)).enumerate() {
                    *pull += 2.0 * stiffness * other / length;
                    matrix[(a * d + i) * n * d + b * d + i] = 2.0 * stiffness / length;
                }
            }
            let local = self.surfaces[element.surface].local(own);
            let weight = 0.5 * self.weights[a];
            kinetic += 0.5 * own.iter().zip(&pull).map(|(x, f)| x * f).sum::<f64>();
            potential += weight * local.energy;
            for i in 0..d {
                gradient[a * d + i] = pull[i] + length * weight * local.gradient[i];
                slope[a * d + i] = -pull[i] / time + element.share * weight * local.gradient[i];
                for j in 0..d {
                    matrix[(a * d + i) * n * d + a * d + j] +=
                        length * weight * local.hessian[i * d + j];
                }
            }
        }
        action.extend([kinetic, length * potential]);
        *by_time += -kinetic / time + element.share * potential;
        *twice_by_time += 2.0 * kinetic / (time * time);
        Block {
            matrix,
            gradient,
            by_time: slope,
        }
    }

    /// Second derivatives of the action by the points of a path, row-major.
    pub fn hessian(&self, pieces: &[usize], path: &ClosedPath) -> Vec<f64> {
        let d = self.dimension;
        let size = path.x.len();
        let mut all = vec![0.0; size * size];
        for element in self.elements(pieces) {
            let time = path.times[element.piece];
            let own = self.block(&element, &path.x, time, &mut Vec::new(), &mut 0.0, &mut 0.0);
            let places: Vec<usize> = (element.points.iter())
                .flat_map(|point| (0..d).map(move |i| point * d + i))
                .collect();
            for (row, values) in places.iter().zip(own.matrix.chunks_exact(places.len())) {
                for (column, value) in places.iter().zip(values) {
                    all[row * size + column] += value;
                }
            }
        }
        all
    }
}

/// Shares of the elements of a piece from which the path decays at both ends.
fn shares(phase: f64) -> Vec<f64> {
    let half = ((0.5 * phase / PHASE).ceil() as i32).max(1);
    let rising = (0..half).map(|k| GROWTH.powi(k));
    let sizes: Vec<f64> = rising.clone().chain(rising.rev()).collect();
    let total = exact_sum_f64(&sizes);
    sizes.iter().map(|size| size / total).collect()
}

/// The equations of a path without the points inside of the elements.
struct Condensed {
    /// `H^-1 g` and `H^-1 c` with the gradient and its derivative by the moving time.
    solutions: [Vec<f64>; 2],
    /// `c` itself.
    by_time: Vec<f64>,
    log_determinant: f64,
}

impl Condensed {
    fn new(
        elements: &[Element],
        blocks: &[Block],
        points: usize,
        d: usize,
        sign: impl Fn(&Element) -> f64,
    ) -> Result<Self, SiError> {
        let ends = elements.len() * d;
        let inside = blocks[0].gradient.len() - 2 * d;
        let size = inside + 2 * d;
        let mut matrix = vec![0.0; ends * ends];
        let mut sides = vec![0.0; ends * 2];
        let mut by_time = vec![0.0; points * d];
        let mut own_determinants = Vec::with_capacity(elements.len());
        let mut inner = Vec::with_capacity(elements.len());
        // Place of an end of an element: the first one, or the one after it.
        let end = |k: usize| if k < d { k } else { inside + k };
        for (e, (element, block)) in elements.iter().zip(blocks).enumerate() {
            let sign = sign(element);
            for (k, value) in block.by_time.iter().enumerate() {
                by_time[element.points[k / d] * d + k % d] += sign * value;
            }
            let cell = |i: usize, j: usize| block.matrix[i * size + j];
            let own: Vec<f64> = (0..inside * inside)
                .map(|k| cell(d + k / inside, d + k % inside))
                .collect();
            let columns = 2 * d + 2;
            let right: Vec<f64> = (0..inside * columns)
                .map(|k| match (d + k / columns, k % columns) {
                    (i, j) if j < 2 * d => cell(i, end(j)),
                    (i, j) if j == 2 * d => block.gradient[i],
                    (i, _) => sign * block.by_time[i],
                })
                .collect();
            let solved = linalg::solve_columns(&own, inside, &right, columns)?;
            let reduced = |i: usize, j: usize| {
                let parts = (0..inside).map(|k| cell(end(i), d + k) * solved[k * columns + j]);
                parts.sum::<f64>()
            };
            let place = |k: usize| {
                if k < d {
                    e * d + k
                } else {
                    (e + 1) % elements.len() * d + k - d
                }
            };
            let mut between = vec![0.0; d * d];
            for i in 0..2 * d {
                for j in 0..2 * d {
                    let value = cell(end(i), end(j)) - reduced(i, j);
                    matrix[place(i) * ends + place(j)] += value;
                    if i < d && j >= d {
                        between[i * d + j - d] = -value;
                    }
                }
                sides[place(i) * 2] += block.gradient[end(i)] - reduced(i, 2 * d);
                sides[place(i) * 2 + 1] += sign * block.by_time[end(i)] - reduced(i, 2 * d + 1);
            }
            own_determinants.push(linalg::lu_logabs(&between, d)?);
            inner.push(solved);
        }
        let at_ends = linalg::solve_columns(&matrix, ends, &sides, 2)?;
        let mut solutions = [vec![0.0; points * d], vec![0.0; points * d]];
        for (e, (element, solved)) in elements.iter().zip(&inner).enumerate() {
            let columns = 2 * d + 2;
            let next = (e + 1) % elements.len();
            for (side, solution) in solutions.iter_mut().enumerate() {
                let known = |k: usize| {
                    let place = if k < d { e * d + k } else { next * d + k - d };
                    at_ends[place * 2 + side]
                };
                for i in 0..d {
                    solution[element.points[0] * d + i] = known(i);
                }
                for k in 0..inside {
                    let from_ends: f64 =
                        (0..2 * d).map(|j| solved[k * columns + j] * known(j)).sum();
                    solution[element.points[1 + k / d] * d + k % d] =
                        solved[k * columns + 2 * d + side] - from_ends;
                }
            }
        }
        let all = linalg::lu_logabs(&matrix, ends)?;
        Ok(Self {
            solutions,
            by_time,
            log_determinant: all - exact_sum_f64(&own_determinants),
        })
    }
}

/// `ln` of the integral over the real time by steepest descent, without the couplings. `None`
/// where the action has no largest value over the time.
pub(crate) fn log_weight(path: &ClosedPath) -> Option<f64> {
    let curvature = -path.curvature?;
    (curvature > 0.0).then(|| {
        0.5 * (ln_certified(2.0 * std::f64::consts::PI / curvature) - path.log_determinant)
            - path.action
    })
}
