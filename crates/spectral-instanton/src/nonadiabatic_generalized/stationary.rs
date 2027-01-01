//! Stationary paths of a branch and their maximum in the imaginary time.
//!
//! At a fixed division `sigma` of the imaginary time and with fixed flux vertices, a
//! path is a minimum of the action inside the bounds of its projections. The rate
//! needs the `sigma` at which this minimum is largest. The search climbs with Newton
//! steps in `sigma`, and the path follows. Both derivatives of the stationary action
//! are analytic: the first one is the partial derivative at a fixed path, the second
//! one adds the response of the path.
//!
//! An electronic flux acts anywhere in its interval, and its vertex goes to the place
//! where this largest action is smallest. The order of the two matters. At strong
//! coupling the path is an orbit on the lower adiabatic surface, on which the flux
//! vertices slide while `sigma` changes with them. At fixed `sigma` such an orbit is a
//! maximum of the action in that direction.

use std::cell::Cell;

use super::branch::{Bounds, Branch};
use super::closed_ring::{NewtonStep, Reduction, Ring};
use super::half_ring::Mesh;
use super::model::Reduced;
use super::{Refusal, PI};

/// Longest step of `sigma`.
const LONGEST_STEP: f64 = 0.1;

/// Values of `sigma` at which a search for a maximum starts, 1/2 to 0.9 or 0.1.
const FEET: usize = 5;

/// Step of `sigma` below which a jump of the path is the end of its valley and
/// not the result of a step that was too long.
const SHORTEST_STEP: f64 = 5e-3;

/// Largest number of steps of `sigma`. Halving the interval 50 times reaches the
/// rounding error.
const LONGEST_CLIMB: usize = 100;

/// Smallest fraction of the imaginary time on either side of the surface.
const SMALLEST_PART: f64 = 1e-4;

/// Longest displacement in one step, as a fraction of the distance between the
/// wells. A tenth does not cross a barrier.
const LONGEST_MOVE: f64 = 0.1;

/// Below this decrease of the action the rounding error decides a comparison.
const RESOLVED_DECREASE: f64 = 1e-9;

/// Smallest part of an electronic amplitude that is taken from a difference of actions. The
/// rounding error of the difference is about `1e-14`.
const RESOLVED_PART: f64 = 1e-6;

/// Newton decrement at which a path at rest with an indefinite Hessian is taken
/// for a ridge between two valleys. A path that starts on the ridge by symmetry
/// would leave it only through rounding errors, to either side.
const RIDGE: f64 = 1e-6;

/// Largest negative curvature of a path at rest, in units of the node weights, that is taken
/// for the rounding error of a free direction and not for a ridge.
///
/// At low temperature the moment of a hop hardly changes the action, and the curvature falls
/// exponentially with `beta`. That of a free path between fixed ends is `pi^2`.
const FREE_CURVATURE: f64 = 1e-6;

/// First shift of a Hessian that is not positive definite, in units of the node
/// weights. The lowest eigenvalue of a free path between fixed ends is `pi^2`.
const FIRST_SHIFT: f64 = 10.0;

/// Largest shift of the Hessian, in units of the node weights.
const LARGEST_SHIFT: f64 = 1e9;

/// Discretised two-state problem in reduced units.
#[derive(Clone)]
pub(super) struct Problem<'a> {
    pub(super) system: Reduced<'a>,
    pub(super) mesh: Mesh,
    pub(super) max_newton_iters: usize,
    /// Tolerance of the Newton decrement, the square root of twice the decrease
    /// of the action that is left.
    pub(super) tolerance: f64,
    pub(super) ring_evaluations: Cell<usize>,
    /// Whether a path was refused because its elements are too long.
    pub(super) coarse: Cell<bool>,
}

/// A path at rest inside the bounds of its branch.
#[derive(Clone)]
pub(super) struct Stationary {
    pub(super) branch: Branch,
    pub(super) ring: Ring,
    pub(super) reduction: Reduction,
    /// Vertices that rest on a bound.
    pub(super) held: [bool; 4],
    /// `d path / d sigma`.
    drift: Vec<f64>,
    /// Second derivative of the stationary action by `sigma`.
    pub(super) curvature: f64,
    /// Distance from the stationary point in standard deviations of the fluctuations.
    pub(super) residual: f64,
    /// Whether the action does not change in some direction. The fluctuations then have the
    /// width of the distance between the wells there, which only gives the size of `c(0)`.
    pub(super) free: bool,
}

impl Stationary {
    /// Whether a projection holds the path on the dividing surface.
    pub(super) fn on_surface(&self) -> bool {
        self.held[1] || self.held[3]
    }
}

impl Problem<'_> {
    /// Positions at which the potentials were evaluated.
    pub(super) fn evaluations(&self) -> usize {
        self.ring_evaluations.get() * self.mesh.ring_nodes()
    }

    pub(super) fn ring(
        &self,
        branch: &Branch,
        sigma: f64,
        path: Vec<f64>,
    ) -> Result<Ring, Refusal> {
        self.ring_evaluations.set(self.ring_evaluations.get() + 1);
        Ring::new(&self.system, &self.mesh, branch, sigma, path)
    }

    /// Part of the electronic amplitude of `branch` on the path of `point` that visits the
    /// other diabatic state, for a branch with the same state at all vertices.
    ///
    /// Every term of the amplitude in powers of the coupling is positive, and the first
    /// one stays on this state. The difference to it is lost in the rounding error at a
    /// small coupling. A larger coupling gives the part there, which is proportional to
    /// the square of the coupling with a relative error of the part itself.
    pub(super) fn excursions(&self, branch: &Branch, point: &Stationary) -> Result<f64, Refusal> {
        let action = |coupling: f64| {
            let mut system = self.system;
            system.coupling = coupling;
            self.ring_evaluations.set(self.ring_evaluations.get() + 1);
            let path = point.ring.path.clone();
            Ring::new(&system, &self.mesh, branch, point.ring.sigma, path).map(|ring| ring.action)
        };
        let alone = action(0.0)?;
        let mut larger = 1.0_f64;
        while larger.is_finite() {
            let part =
                -rgsafemath_core::expm1_certified(action(larger * self.system.coupling)? - alone);
            if part >= RESOLVED_PART {
                return Ok(part / larger / larger);
            }
            larger *= 10.0;
        }
        Err(Refusal::NoAmplitude)
    }

    /// Whether the path of `point` is mostly on different diabatic states in its reactant
    /// and in its product half.
    ///
    /// A fluctuation inside one well can also have a maximum of the action in the imaginary
    /// time, and at low temperature its action can lie far below that of the reaction, so
    /// neither tells the two apart.
    pub(super) fn crosses(&self, point: &Stationary) -> Result<bool, Refusal> {
        self.ring_evaluations.set(self.ring_evaluations.get() + 1);
        let [reactant, product] =
            point
                .ring
                .occupations(&self.system, &self.mesh, &point.branch)?;
        Ok((reactant > 0.5) != (product > 0.5))
    }

    /// Exponent `2 pi Delta^2 / (hbar v |F_0 - F_1|)` of the Landau--Zener probability to stay
    /// on the diabatic state, the larger one of the two flux vertices.
    ///
    /// The speed `v` is that of the path, together with the thermal one. At high temperature
    /// the path is at rest, and the average of `1 / v` over the thermal flux is
    /// `sqrt(pi / 2)` in reduced units.
    pub(super) fn hop_exponent(&self, path: &[f64]) -> f64 {
        let nodes = path.len();
        let degree = nodes / (4 * self.mesh.elements);
        // One element of the reactant and one of the product panels lie next to the vertex.
        let time = 0.5 / self.mesh.elements as f64;
        let at = |v: usize| {
            let vertex = v * nodes / 4;
            let distance =
                path[(vertex + degree) % nodes] - path[(vertex + nodes - degree) % nodes];
            let speed = rgsafemath_core::hypot_certified(distance / time, (2.0 / PI).sqrt());
            let [reactant, product] = self.system.states(path[vertex]);
            2.0 * PI * self.system.coupling.powi(2) / (speed * (reactant[1] - product[1]).abs())
        };
        at(0).max(at(2))
    }

    /// Straight lines between the vertices.
    ///
    /// An electronic flux starts where the diabatic potentials cross. A projection
    /// starts in its well when it keeps the diabatic state of this well, and on the
    /// dividing surface otherwise.
    pub(super) fn seed(&self, branch: &Branch, bounds: &[Bounds; 4]) -> Vec<f64> {
        let [reactant, product] = self.system.wells;
        let [own_reactant, own_product] = branch.own_states();
        let flux = |v: usize| self.system.crossing(bounds[v].low, bounds[v].high);
        self.polygon([
            flux(0),
            if own_reactant {
                bounds[1].nearest(reactant)
            } else {
                bounds[1].high
            },
            flux(2),
            if own_product {
                bounds[3].nearest(product)
            } else {
                bounds[3].low
            },
        ])
    }

    /// Straight lines between the positions `corner` of the vertices.
    fn polygon(&self, corner: [f64; 4]) -> Vec<f64> {
        let steps = self.mesh.steps();
        let degree = self.mesh.element.degree;
        let mut path = vec![0.0; 4 * steps];
        for panel in 0..4 {
            let (from, to) = (corner[panel], corner[(panel + 1) % 4]);
            for k in 0..steps {
                let local = 0.5 * (self.mesh.element.nodes[k % degree] + 1.0);
                let t = ((k / degree) as f64 + local) / self.mesh.elements as f64;
                path[panel * steps + k] = if k == 0 { from } else { from + t * (to - from) };
            }
        }
        path
    }

    /// Action by which `point` lies below the path at rest on the barrier.
    ///
    /// That path has all vertices where the diabatic potentials cross, or as near to it as
    /// their bounds allow. The depth is infinite when its electronic amplitude vanishes.
    pub(super) fn depth(&self, point: &Stationary, bounds: &[Bounds; 4]) -> f64 {
        let [reactant, product] = self.system.wells;
        let top = self.system.crossing(reactant, product);
        let path = self.polygon(bounds.map(|bound| bound.nearest(top)));
        self.ring(&point.branch, point.ring.sigma, path)
            .map_or(f64::INFINITY, |rest| rest.action - point.ring.action)
    }

    /// Minimum of the action at fixed `sigma` that is reached from `path`.
    pub(super) fn relax(
        &self,
        branch: &Branch,
        bounds: &[Bounds; 4],
        sigma: f64,
        path: Vec<f64>,
    ) -> Result<Stationary, Refusal> {
        let point = self.rest(branch, bounds, sigma, path)?;
        if point.free {
            return Err(Refusal::Free);
        }
        Ok(point)
    }

    /// The same, or a path with a [free](Stationary::free) direction.
    pub(super) fn rest(
        &self,
        branch: &Branch,
        bounds: &[Bounds; 4],
        sigma: f64,
        path: Vec<f64>,
    ) -> Result<Stationary, Refusal> {
        let mut ring = self.ring(branch, sigma, path)?;
        let mut shift = 0.0;
        let mut decrement = f64::INFINITY;
        for _ in 0..=self.max_newton_iters {
            let (step, reduction) = loop {
                let found = ring.reduce(&self.mesh, shift).ok().and_then(|reduction| {
                    ring.newton_step(&reduction, bounds)
                        .map(|step| (step, reduction))
                });
                if let Some(found) = found {
                    break found;
                }
                shift = if shift == 0.0 {
                    FIRST_SHIFT
                } else {
                    4.0 * shift
                };
                if shift > LARGEST_SHIFT {
                    return Err(Refusal::Unstable);
                }
            };
            decrement = step.decrement();
            let free = shift > 0.0 && decrement <= RIDGE;
            let reduction = if free {
                self.free_direction(&ring, bounds)?
            } else {
                reduction
            };
            if free || decrement <= self.tolerance {
                let held = step.rest.map(|bound| bound.is_some());
                let (drift, curvature) = ring.drift(&reduction, bounds, &held)?;
                return Ok(Stationary {
                    branch: *branch,
                    ring,
                    reduction,
                    held,
                    drift,
                    curvature,
                    residual: decrement,
                    free,
                });
            }
            ring = self.descend(
                bounds,
                &ring,
                &step,
                |sigma, path| self.ring(branch, sigma, path).ok(),
                |next| next.action,
            )?;
            shift = if shift > FIRST_SHIFT {
                0.25 * shift
            } else {
                0.0
            };
        }
        Err(Refusal::NotConverged { decrement })
    }

    /// Quadratic model of the action for a path at rest with an indefinite Hessian, where
    /// this is the rounding error of a [free](Stationary::free) direction.
    fn free_direction(&self, ring: &Ring, bounds: &[Bounds; 4]) -> Result<Reduction, Refusal> {
        let model = |curvature: f64| {
            let model = ring.reduce(&self.mesh, curvature).ok()?;
            ring.newton_step(&model, bounds).map(|_| model)
        };
        model(FREE_CURVATURE)
            .and_then(|_| model(self.system.span().powi(-2)))
            .ok_or(Refusal::Unstable)
    }

    /// Result of `attempt` for the longest part of a step that decreases the action.
    /// `attempt` gets the new `sigma` and the new path.
    fn descend<T>(
        &self,
        bounds: &[Bounds; 4],
        ring: &Ring,
        step: &NewtonStep,
        attempt: impl Fn(f64, Vec<f64>) -> Option<T>,
        action: impl Fn(&T) -> f64,
    ) -> Result<T, Refusal> {
        let largest = step
            .displacement
            .iter()
            .fold(0.0_f64, |m, d| m.max(d.abs()));
        let mut length = (LONGEST_MOVE * self.system.span() / largest)
            .min(LONGEST_STEP / step.time.abs())
            .min(1.0);
        while length > 1e-9 {
            let mut path: Vec<f64> = ring
                .path
                .iter()
                .zip(&step.displacement)
                .map(|(x, d)| x + length * d)
                .collect();
            for (v, bound) in bounds.iter().enumerate() {
                let x = &mut path[v * ring.steps()];
                *x = match step.rest[v] {
                    Some(rest) if length == 1.0 => rest,
                    _ => bound.nearest(*x),
                };
            }
            if let Some(next) = attempt(ring.sigma + length * step.time, path) {
                if step.decrease < RESOLVED_DECREASE
                    || action(&next) <= ring.action - 1e-4 * length * step.decrease
                {
                    return Ok(next);
                }
            }
            length *= 0.5;
        }
        Err(Refusal::NotConverged {
            decrement: step.decrement(),
        })
    }

    /// Path at `sigma` that is reached from a neighbour, and its largest
    /// distance from the linear prediction.
    fn follow(
        &self,
        branch: &Branch,
        bounds: &[Bounds; 4],
        from: &Stationary,
        sigma: f64,
    ) -> Result<(Stationary, f64), Refusal> {
        let step = sigma - from.ring.sigma;
        let steps = from.ring.steps();
        let mut path: Vec<f64> = from
            .ring
            .path
            .iter()
            .zip(&from.drift)
            .map(|(x, d)| x + step * d)
            .collect();
        for (v, bound) in bounds.iter().enumerate() {
            path[v * steps] = bound.nearest(path[v * steps]);
        }
        let found = self.relax(branch, bounds, sigma, path.clone())?;
        let change = found
            .ring
            .path
            .iter()
            .zip(&path)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        Ok((found, change))
    }

    /// Stationary path in the direction of `sigma`, followed from another one.
    ///
    /// The step is shortened until the path changes continuously. `None` when it
    /// still jumps at the shortest step, which is the end of its valley.
    fn towards(
        &self,
        branch: &Branch,
        bounds: &[Bounds; 4],
        from: &Stationary,
        sigma: f64,
    ) -> Option<Stationary> {
        let mut step = sigma - from.ring.sigma;
        loop {
            match self.follow(branch, bounds, from, from.ring.sigma + step) {
                Ok((next, change)) if change < LONGEST_MOVE * self.system.span() => {
                    return Some(next)
                }
                _ if step.abs() <= SHORTEST_STEP => return None,
                _ => step *= 0.5,
            }
        }
    }

    /// Maximum of the stationary action in `sigma` that is reached from `point`.
    ///
    /// The error is the path at which the search ended because its valley ends there or
    /// because a projection takes hold of a vertex.
    fn climb(
        &self,
        branch: &Branch,
        bounds: &[Bounds; 4],
        mut point: Stationary,
    ) -> Result<Stationary, Stationary> {
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..LONGEST_CLIMB {
            let sigma = point.ring.sigma;
            if point.on_surface() || sigma.min(1.0 - sigma) < SMALLEST_PART {
                break;
            }
            let (slope, curvature) = (point.reduction.time, point.curvature);
            let rounding = 32.0 * f64::EPSILON * point.reduction.time_scale;
            let resolved = self.tolerance * (-curvature).max(0.0).sqrt();
            if curvature < 0.0 && slope.abs() <= resolved.max(rounding) {
                point.residual =
                    rgsafemath_core::hypot_certified(point.residual, slope / (-curvature).sqrt());
                return Ok(point);
            }
            let room = if slope > 0.0 {
                low = sigma;
                high - sigma
            } else {
                high = sigma;
                sigma - low
            };
            let newton = if curvature < 0.0 {
                (slope / curvature).abs()
            } else {
                f64::INFINITY
            };
            let bracketed = low > 0.0 && high < 1.0;
            let step = if bracketed && newton < room {
                newton.min(LONGEST_STEP)
            } else {
                newton.min(LONGEST_STEP).min(0.5 * room)
            };
            match self.towards(branch, bounds, &point, sigma + step.copysign(slope)) {
                Some(next) => point = next,
                None => break,
            }
        }
        Err(point)
    }

    /// First maximum of the action in `sigma` that is found from `path`.
    ///
    /// The search starts at `sigma = 1/2`. A path that has too little time to swing
    /// into its well ends on the dividing surface. The side whose vertex a projection
    /// holds then gets more of the imaginary time.
    fn highest(
        &self,
        branch: &Branch,
        bounds: &[Bounds; 4],
        path: &[f64],
    ) -> Result<Option<Stationary>, Refusal> {
        let (mut sigma, mut step) = (0.5, 0.0_f64);
        for _ in 0..FEET {
            let foot = self.relax(branch, bounds, sigma, path.to_vec())?;
            let end = match self.climb(branch, bounds, foot) {
                Ok(top) => return Ok(Some(top)),
                Err(end) => end,
            };
            let direction = match [end.held[1], end.held[3]] {
                [true, false] => 1.0,
                [false, true] => -1.0,
                _ => break,
            };
            step = if step == 0.0 {
                direction * LONGEST_STEP
            } else if step * direction < 0.0 {
                -0.5 * step
            } else {
                step
            };
            sigma += step;
        }
        Ok(None)
    }

    /// Path of a branch with the largest action in `sigma`, and with every electronic
    /// flux where this action is smallest. The search starts from `path`. `None` when
    /// the action has no maximum in `sigma`.
    pub(super) fn summit(
        &self,
        branch: &Branch,
        bounds: &[Bounds; 4],
        path: &[f64],
    ) -> Result<Option<Stationary>, Refusal> {
        let steps = self.mesh.steps();
        let with_flux_of = |path: &[f64]| {
            let mut fixed = *bounds;
            for v in [0, 2] {
                (fixed[v].low, fixed[v].high) = (path[v * steps], path[v * steps]);
            }
            fixed
        };
        let Some(mut point) = self.highest(branch, &with_flux_of(path), path)? else {
            return Ok(None);
        };
        let mut decrement = f64::INFINITY;
        for _ in 0..=self.max_newton_iters {
            let step = point
                .ring
                .saddle_step(&point.reduction, bounds, &point.held)?;
            decrement = step.decrement();
            if decrement <= self.tolerance {
                point.residual = rgsafemath_core::hypot_certified(point.residual, decrement);
                return Ok(Some(point));
            }
            let ended = Cell::new(false);
            let attempt = |sigma: f64, path: Vec<f64>| {
                ended.set(false);
                if sigma.min(1.0 - sigma) < SMALLEST_PART {
                    return None;
                }
                let fixed = with_flux_of(&path);
                let top = match self.relax(branch, &fixed, sigma, path) {
                    Ok(start) => self.climb(branch, &fixed, start).ok(),
                    Err(Refusal::Free) => None,
                    Err(_) => return None,
                };
                ended.set(top.is_none());
                top
            };
            let action = |next: &Stationary| next.ring.action;
            point = match self.descend(bounds, &point.ring, &step, attempt, action) {
                Ok(next) => next,
                // The path is left without a maximum, or with a free direction, also by the
                // smallest displacement.
                Err(_) if ended.get() => return Ok(None),
                Err(reason) => return Err(reason),
            };
        }
        Err(Refusal::NotConverged { decrement })
    }
}
