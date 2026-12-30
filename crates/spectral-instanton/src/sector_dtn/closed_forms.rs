//! [`dtn_ratio`] against fluctuation problems with determinants in closed form,
//! and against the Hill determinant of [`crate::hill`] where the directions do
//! not decouple.
//!
//! A problem in closed form is a set of decoupled directions seen through a
//! constant rotation and unequal masses: the code meets full matrices, and the
//! exact ratio is the sum over the directions. The one-dimensional ratios are
//!
//! ```text
//! −ln 2 sinh(βω/2)                    a constant curvature ω²
//! −½ ln(4 D_B D_C)                    no zero mode, D_B and D_C the end values
//!                                     of the Dirichlet and Neumann solutions
//! ln β − ½ ln(S₀ |dβ/dE|)             the kink of an orbit with action integral S₀
//! ln β − ½ ln(4 ∫r² ∫r⁻²)             a Neumann zero mode r(τ), integrals over [0, T]
//! 0                                   a free direction
//! ```
//!
//! References:
//! - Kirsten and McKane, J. Phys. A 37, 4649 (2004),
//!   doi:10.1088/0305-4470/37/16/014 (contour integration with zero modes).
//! - Falco, Fedorenko and Gruzberg, J. Phys. A 50, 485201 (2017),
//!   doi:10.1088/1751-8121/aa9205 (zero modes of the Gelfand–Yaglom ratio).

use std::cell::Cell;
use std::f64::consts::{LN_2, PI};
use std::rc::Rc;

use ndarray::{arr1, arr2, s, Array1, Array2};
use rgsafemath_core::log_sinh_positive;

use crate::error::{DtnRefusal, DtnStage, SectorRefusal, SiError};
use crate::hill::LN_KAPPA_CERTIFICATION_BAR;
use crate::pes::{Pes, PesDeriv};
use crate::quad::gauss_legendre_rule;
use crate::sector_det::{
    curvature_corner, sector_ratio_at_corner, sector_ratio_change, sector_ratio_with_options,
    sector_ratio_with_reflection, SectorDet, SectorModes, SectorOptions, SectorProblem,
};
use crate::sector_dtn::{dtn_ratio, DtnDet, DtnModes, DtnProblem};

type Function = Box<dyn Fn(f64) -> f64>;

enum Zero {
    None,
    Dirichlet,
    Neumann,
    /// Outside the propagated subspace.
    Free,
}

/// One decoupled direction of the operator `−∂² + w(τ)`.
struct Direction {
    w: Function,
    zero: Zero,
    /// The zero mode and the integral of its square over `[0, T]`.
    mode: Function,
    norm: f64,
    /// Its part of the ratio.
    raw: f64,
}

fn harmonic(omega: f64, beta: f64) -> Direction {
    Direction {
        w: Box::new(move |_| omega * omega),
        zero: Zero::None,
        mode: Box::new(|_| 0.0),
        norm: 0.0,
        raw: -LN_2 - log_sinh_positive(0.5 * beta * omega),
    }
}

/// Relative distance at which the arithmetic–geometric mean has converged: the
/// next step would square it.
const MEAN_CONVERGED: f64 = 1e-14;

/// `K` and `E` at the complementary modulus `k1`, by the arithmetic–geometric
/// mean.
fn complete_integrals(k1: f64) -> (f64, f64) {
    let (mut a, mut b, mut scale) = (1.0, k1, 0.5);
    let mut sum = scale * (1.0 - k1) * (1.0 + k1);
    while a - b > MEAN_CONVERGED * a {
        let c: f64 = 0.5 * (a - b);
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
        scale *= 2.0;
        sum += scale * c * c;
    }
    let k = 0.5 * PI / a;
    (k, k * (1.0 - sum))
}

/// `sn u` and `cn u` at the complementary modulus `k1`, by the descending
/// Landen sequence.
fn jacobi(u: f64, k1: f64) -> (f64, f64) {
    let (mut a, mut b) = (1.0, k1);
    let mut ratios = Vec::new();
    while a - b > MEAN_CONVERGED * a {
        let c = 0.5 * (a - b);
        (a, b) = (0.5 * (a + b), f64::sqrt(a * b));
        ratios.push(c / a);
    }
    let mut phase = 2.0_f64.powi(ratios.len() as i32) * a * u;
    for ratio in ratios.iter().rev() {
        phase = 0.5 * (phase + (ratio * phase.sin()).asin());
    }
    phase.sin_cos()
}

/// The kink of a pendulum of frequency `omega` at the complementary modulus
/// `k1`, with its period. `cn″ = (2k² sn² − 1) cn` is the Lamé equation of the
/// first order.
fn pendulum(omega: f64, k1: f64) -> (Direction, f64) {
    let (k, e) = complete_integrals(k1);
    let modulus = ((1.0 - k1) * (1.0 + k1)).sqrt();
    let norm = 2.0 * (e - k1 * k1 * k) / (modulus * modulus);
    let direction = Direction {
        w: Box::new(move |tau| {
            let sn = jacobi(omega * tau - k, k1).0;
            omega * omega * (2.0 * (modulus * sn).powi(2) - 1.0)
        }),
        zero: Zero::Dirichlet,
        mode: Box::new(move |tau| jacobi(omega * tau - k, k1).1),
        norm: norm / omega,
        raw: (4.0 * k).ln() - (2.0 * modulus * norm / k1).ln(),
    };
    (direction, 4.0 * k / omega)
}

/// A kink whose tails have left binary64: `sechⁿ(ωu/n)` in the Pöschl–Teller
/// well of `n` levels, the pendulum's kink for `n = 1` and that of the quartic
/// double well for `n = 2`. With `2ⁿ exp(−ω|u|)` its tail and `N` its norm, the
/// ratio is `ln β − βω/4 − ½ ln(2N/(4ⁿ ω))`.
fn far_kink(levels: u8, omega: f64, beta: f64) -> Direction {
    let n = f64::from(levels);
    assert!(beta * omega >= 75.0 * n);
    let sech = move |tau: f64| {
        let decay = (-(omega * (tau - 0.25 * beta) / n).abs()).exp();
        2.0 * decay / (1.0 + decay * decay)
    };
    let norm = match levels {
        1 => 2.0 / omega,
        2 => 8.0 / (3.0 * omega),
        _ => unreachable!("no norm for {levels} levels"),
    };
    Direction {
        w: Box::new(move |tau| omega * omega * (1.0 - (1.0 + 1.0 / n) * sech(tau).powi(2))),
        zero: Zero::Dirichlet,
        mode: Box::new(move |tau| sech(tau).powi(i32::from(levels))),
        norm,
        raw: beta.ln() - 0.25 * beta * omega - 0.5 * (2.0 * norm / (4.0_f64.powf(n) * omega)).ln(),
    }
}

/// End values of the solutions of `y″ = (level + slope s) y` with `(y, y′)`
/// equal to `(1, 0)` and to `(0, 1)` at `s = 0`, each with its derivative. The
/// terms of their power series are positive.
fn straight(level: f64, slope: f64, s: f64) -> [(f64, f64); 2] {
    assert!(level >= 0.0 && slope >= 0.0);
    [[1.0, 0.0], [0.0, s]].map(|[constant, linear]| {
        // The terms of degree `k − 3`, `k − 2` and `k − 1`.
        let mut terms = [0.0, constant, linear];
        let (mut value, mut slope_sum) = (constant + linear, linear);
        for degree in 2..600 {
            let k = f64::from(degree);
            let next = (level * s * s * terms[1] + slope * s * s * s * terms[0]) / (k * (k - 1.0));
            terms = [terms[1], terms[2], next];
            value += next;
            slope_sum += k * next;
        }
        (value, slope_sum / s)
    })
}

/// A curvature with a jump or a cusp at `at`: `level + slope |τ − at|`, with a
/// pair of numbers for the two sides.
fn bent(levels: [f64; 2], slopes: [f64; 2], at: f64, beta: f64) -> Direction {
    let [(p, dp), (q, dq)] = straight(levels[0], slopes[0], at);
    let [(r, dr), (s, ds)] = straight(levels[1], slopes[1], 0.5 * beta - at);
    let (dirichlet, neumann) = (q * r + p * s, dq * dr + dp * ds);
    Direction {
        w: Box::new(move |tau| {
            let side = usize::from(tau > at);
            levels[side] + slopes[side] * (tau - at).abs()
        }),
        zero: Zero::None,
        mode: Box::new(|_| 0.0),
        norm: 0.0,
        raw: -0.5 * (4.0 * dirichlet * neumann).ln(),
    }
}

/// A constant curvature on each of the equal elements that fill the half
/// period. `phases` holds the decay lengths in every one, from the outer end on.
fn stairs(phases: Vec<f64>, beta: f64) -> Direction {
    let h = 0.5 * beta / phases.len() as f64;
    // The value and `h` times the slope of the Dirichlet and of the Neumann
    // solution, over the exponential of the decay lengths behind them. Every
    // term is positive.
    let mut solutions = [[0.0, 1.0], [1.0, 0.0]];
    for phase in &phases {
        let sinh = -0.5 * (-2.0 * phase).exp_m1();
        let cosh = 1.0 - sinh;
        solutions = solutions.map(|[value, slope]| {
            [
                cosh * value + sinh / phase * slope,
                phase * sinh * value + cosh * slope,
            ]
        });
    }
    let [[dirichlet, _], [_, neumann]] = solutions;
    let raw = -0.5 * (4.0 * dirichlet * neumann).ln() - phases.iter().sum::<f64>();
    Direction {
        w: Box::new(move |tau| {
            let element = ((tau / h) as usize).min(phases.len() - 1);
            (phases[element] / h).powi(2)
        }),
        zero: Zero::None,
        mode: Box::new(|_| 0.0),
        norm: 0.0,
        raw,
    }
}

/// The bounce of the barrier `½ω² sech² x` of unit mass, `sinh x = R cos Ωτ`.
fn eckart(omega: f64, beta: f64) -> Direction {
    let turns = beta * omega / (2.0 * PI);
    assert!(turns > 1.0);
    let (rate, height) = (2.0 * PI / beta, (turns - 1.0) * (turns + 1.0));
    let sech2 = move |tau: f64| 1.0 / (1.0 + height * (rate * tau).cos().powi(2));
    Direction {
        w: Box::new(move |tau| {
            let s = sech2(tau);
            omega * omega * s * (2.0 - 3.0 * s)
        }),
        zero: Zero::Dirichlet,
        mode: Box::new(move |tau| height.sqrt() * rate * (rate * tau).sin() * sech2(tau).sqrt()),
        norm: PI * omega * (1.0 - 1.0 / turns),
        raw: -0.5 * (turns - 1.0).ln(),
    }
}

/// A rotation of radius `r = 1 + depth cos 4πτ/β`, whose curvature is `r″/r`.
fn rotation(depth: f64, beta: f64) -> Direction {
    let rate = 4.0 * PI / beta;
    let radius = move |tau: f64| 1.0 + depth * (rate * tau).cos();
    Direction {
        w: Box::new(move |tau| -rate * rate * depth * (rate * tau).cos() / radius(tau)),
        zero: Zero::Neumann,
        mode: Box::new(radius),
        norm: 0.5 * beta * (1.0 + 0.5 * depth * depth),
        raw: -0.5 * (0.5 * depth * depth).ln_1p() + 0.75 * (-depth * depth).ln_1p(),
    }
}

/// A rotation whose curvature is continuous with a kink at every multiple of
/// `T/6`: `r″` is a triangle wave.
fn kinked_rotation(depth: f64, beta: f64) -> Result<Direction, SiError> {
    let rate = 6.0 / beta;
    // Distance to the nearest crest of the wave, at most 1/2.
    let fold = move |tau: f64| {
        let phase = (rate * tau).fract();
        phase.min(1.0 - phase)
    };
    let radius = move |v: f64| 1.0 + depth * v * v * (16.0 * v - 12.0);
    let rule = gauss_legendre_rule(40)?;
    let mean = |power: i32| -> f64 {
        rule.nodes
            .iter()
            .zip(&rule.weights)
            .map(|(x, weight)| 0.5 * weight * radius(0.25 * (x + 1.0)).powi(power))
            .sum()
    };
    let square = mean(2);
    Ok(Direction {
        w: Box::new(move |tau| {
            let v = fold(tau);
            rate * rate * depth * (96.0 * v - 24.0) / radius(v)
        }),
        zero: Zero::Neumann,
        mode: Box::new(move |tau| radius(fold(tau))),
        norm: 0.5 * beta * square,
        raw: -0.5 * (square * mean(-2)).ln(),
    })
}

fn free() -> Direction {
    Direction {
        w: Box::new(|_| 0.0),
        zero: Zero::Free,
        mode: Box::new(|_| 0.0),
        norm: 0.0,
        raw: 0.0,
    }
}

/// An orthogonal matrix with no zero entry, a product of plane rotations.
fn frame(n: usize, seed: f64) -> Array2<f64> {
    let mut q = Array2::<f64>::eye(n);
    for i in 0..n {
        for j in i + 1..n {
            let (sin, cos) = (seed + 0.7 * i as f64 + 0.4 * j as f64).sin_cos();
            for row in 0..n {
                let (a, b) = (q[[row, i]], q[[row, j]]);
                q[[row, i]] = cos * a - sin * b;
                q[[row, j]] = sin * a + cos * b;
            }
        }
    }
    q
}

struct Problem {
    beta: f64,
    directions: Vec<Direction>,
    tau_star: f64,
    omega_max: f64,
    /// Whether the propagated determinant is a certified one.
    precise: bool,
    /// Factor on the reported zero modes.
    scale: f64,
    /// Angle by which the reported rotations lean into the first direction
    /// that has no zero mode.
    lean: f64,
    /// Error of the curvature in every direction.
    offset: f64,
}

/// `M^{1/2} Q diag(w) Qᵀ M^{1/2}`; the first coordinate is the time.
struct Surface<'p> {
    problem: &'p Problem,
    frame: &'p Array2<f64>,
    masses: &'p [f64],
}

impl Pes for Surface<'_> {
    fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    /// Some of the curvatures are averages, and the exact ratio is that of the sharp one.
    fn averages_over_a_step(&self) -> bool {
        true
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = self.masses.len();
        let mut out = vec![0.0; d];
        for (j, direction) in self.problem.directions.iter().enumerate() {
            let along: f64 = (0..d)
                .map(|a| self.frame[[a, j]] * self.masses[a].sqrt() * v[a])
                .sum();
            let force = (self.problem.offset + (direction.w)(x[0])) * along;
            for (a, value) in out.iter_mut().enumerate() {
                *value += self.masses[a].sqrt() * self.frame[[a, j]] * force;
            }
        }
        Ok(out)
    }
}

/// A problem in the coordinates the solvers meet: unequal masses, and a
/// second rotation inside the propagated subspace, `basis = Q_kept Rᵀ`.
struct Posed<'p> {
    problem: &'p Problem,
    masses: Vec<f64>,
    outer: Array2<f64>,
    inner: Array2<f64>,
    basis: Vec<f64>,
    kept: Vec<usize>,
    kinks: Vec<usize>,
    rotations: Vec<usize>,
    stiff: Option<usize>,
}

impl<'p> Posed<'p> {
    fn new(problem: &'p Problem) -> Self {
        let d = problem.directions.len();
        let of = |wanted: fn(&Zero) -> bool| -> Vec<usize> {
            (0..d)
                .filter(|j| wanted(&problem.directions[*j].zero))
                .collect()
        };
        let kept = of(|zero| !matches!(zero, Zero::Free));
        let dim = kept.len();
        let (outer, inner) = (frame(d, 0.3), frame(dim, 1.1));
        let mut basis = vec![0.0; d * dim];
        for a in 0..d {
            for column in 0..dim {
                basis[a * dim + column] = (0..dim)
                    .map(|k| outer[[a, kept[k]]] * inner[[column, k]])
                    .sum();
            }
        }
        Self {
            problem,
            masses: (0..d).map(|a| 1.0 + 2.5 * a as f64).collect(),
            outer,
            inner,
            basis,
            kept,
            kinks: of(|zero| matches!(zero, Zero::Dirichlet)),
            rotations: of(|zero| matches!(zero, Zero::Neumann)),
            stiff: of(|zero| matches!(zero, Zero::None)).first().copied(),
        }
    }

    fn at(&self, tau: f64) -> Vec<f64> {
        let mut x = vec![0.0; self.masses.len()];
        x[0] = tau;
        x
    }

    /// The unit vector of a direction in the propagated coordinates.
    fn along(&self, row: usize, j: usize) -> f64 {
        self.kept
            .iter()
            .position(|kept| *kept == j)
            .map_or(0.0, |k| self.inner[[row, k]])
    }

    fn columns(&self, which: &[usize], lean: f64, tau: f64) -> Vec<f64> {
        let dim = self.kept.len();
        let mut out = vec![0.0; dim * which.len()];
        for (c, j) in which.iter().enumerate() {
            for row in 0..dim {
                let aside = self
                    .stiff
                    .map_or(0.0, |stiff| lean.sin() * self.along(row, stiff));
                out[row * which.len() + c] = self.problem.scale
                    * (self.problem.directions[*j].mode)(tau)
                    * (lean.cos() * self.along(row, *j) + aside);
            }
        }
        out
    }

    fn norm(&self, which: &[usize]) -> Vec<f64> {
        let mut out = vec![0.0; which.len() * which.len()];
        for (c, j) in which.iter().enumerate() {
            out[c * which.len() + c] =
                self.problem.scale.powi(2) * self.problem.directions[*j].norm;
        }
        out
    }

    fn surface(&self) -> Surface<'_> {
        Surface {
            problem: self.problem,
            frame: &self.outer,
            masses: &self.masses,
        }
    }
}

impl Problem {
    /// Meshed by the largest curvature frequency, matched at `T/2`.
    fn new(beta: f64, omega_max: f64, directions: Vec<Direction>) -> Self {
        Self {
            beta,
            directions,
            tau_star: 0.25 * beta,
            omega_max,
            precise: true,
            scale: 1.0,
            lean: 0.0,
            offset: 0.0,
        }
    }

    fn exact(&self) -> f64 {
        self.directions.iter().map(|direction| direction.raw).sum()
    }

    /// A Dirichlet zero mode without an inner node has one negative mode below
    /// it, the even one. No other direction has any.
    fn index(&self) -> usize {
        self.directions
            .iter()
            .filter(|direction| matches!(direction.zero, Zero::Dirichlet))
            .count()
    }

    fn solve(&self, tol: f64) -> Result<DtnDet, SiError> {
        let posed = Posed::new(self);
        let problem = DtnProblem {
            beta: self.beta,
            masses: &posed.masses,
            basis: &posed.basis,
            dim: posed.kept.len(),
            free: self.directions.len() - posed.kept.len(),
            orbit_at: |tau: f64| Ok(posed.at(tau)),
            modes_at: |tau: f64| {
                Ok(DtnModes {
                    dirichlet: posed.columns(&posed.kinks, 0.0, tau),
                    neumann: posed.columns(&posed.rotations, self.lean, tau),
                })
            },
            dirichlet_count: posed.kinks.len(),
            neumann_count: posed.rotations.len(),
            dirichlet_norm: posed.norm(&posed.kinks),
            neumann_norm: posed.norm(&posed.rotations),
            tau_star: self.tau_star,
            omega_max: self.omega_max,
        };
        dtn_ratio(&problem, &mut posed.surface(), tol)
    }

    /// Panels of the coarsest grid of [`Problem::shoot`]. The zero modes are
    /// given at `τ* = T/2`, a node of every grid when this number is even.
    fn panels(&self) -> usize {
        2 * (0.25 * self.omega_max * self.beta).ceil() as usize
    }

    /// The same ratio by the propagated determinant of
    /// [`crate::sector_det::sector_ratio`]. Every zero mode here is even about
    /// `T/2`, so its velocity vanishes there.
    fn shoot(&self, panels: usize, tol: f64, doublings: u8) -> Result<SectorDet, SiError> {
        let options = SectorOptions {
            unbounded_grid_doublings: doublings,
            ..SectorOptions::default()
        };
        self.propagated(panels, self.tau_star, |problem, pes| {
            sector_ratio_with_options(problem, pes, tol, options)
        })
    }

    /// [`Problem::shoot`] over a quarter of the period, for curvatures that
    /// are even about `T/2`.
    fn shoot_reflected(&self, panels: usize, tol: f64) -> Result<SectorDet, SiError> {
        self.propagated(panels, self.tau_star, |problem, pes| {
            // The cold path admits a reflection only after it has checked the
            // orbit. This even curvature is the identity on the propagated
            // coordinates, and the determinant prices what that image leaves.
            let reflection = Array2::eye(problem.dim).into_raw_vec_and_offset().0;
            let options = SectorOptions::default();
            sector_ratio_with_reflection(problem, pes, tol, options, &reflection)
        })
    }

    /// The corner of the curvature and the determinant matched there.
    fn at_corner(&self, tol: f64) -> Result<(f64, SectorDet), SiError> {
        let options = SectorOptions::default();
        let panels = self.panels();
        let found = self.propagated(panels, self.tau_star, |problem, pes| {
            curvature_corner(problem, pes, options)
        })?;
        let corner = found.ok_or_else(|| SiError::runtime("no corner"))?;
        let det = self.propagated(panels, corner, |problem, pes| {
            sector_ratio_at_corner(problem, pes, tol, options)
        })?;
        Ok((corner, det))
    }

    /// Poses the propagated determinant with the match at `tau_star`.
    fn propagated<T>(
        &self,
        panels: usize,
        tau_star: f64,
        run: impl FnOnce(
            &SectorProblem<'_, &dyn Fn(f64) -> Result<Vec<f64>, SiError>>,
            &mut Surface<'_>,
        ) -> Result<T, SiError>,
    ) -> Result<T, SiError> {
        assert_eq!(self.tau_star, 0.25 * self.beta);
        let posed = Posed::new(self);
        let modes = |which: &[usize]| SectorModes {
            psi: posed.columns(which, 0.0, tau_star),
            psi_dot: vec![0.0; posed.kept.len() * which.len()],
            norm: posed.norm(which),
            count: which.len(),
        };
        let free = self.directions.len() - posed.kept.len();
        let orbit_at = |tau: f64| Ok(posed.at(tau));
        let problem = SectorProblem {
            beta: self.beta,
            masses: &posed.masses,
            basis: &posed.basis,
            dim: posed.kept.len(),
            free,
            orbit_at: &orbit_at as &dyn Fn(f64) -> Result<Vec<f64>, SiError>,
            tau_star,
            omega_max: (panels as f64 - 0.5) / (0.5 * self.beta),
            dirichlet: modes(&posed.kinks),
            neumann: modes(&posed.rotations),
            removed: posed.kinks.len() + posed.rotations.len() + free,
            precise: self.precise,
        };
        run(&problem, &mut posed.surface())
    }

    /// Asserts that the bar of a propagated determinant covers its error, and
    /// returns the error.
    fn covered_by(&self, name: &str, det: &SectorDet) -> f64 {
        let bar = det.bar + det.middle_error;
        let error = (det.raw - self.exact()).abs();
        assert!(
            error <= bar,
            "{name}: {} differs from {} by {error:e}, bar {:e}",
            det.raw,
            self.exact(),
            bar
        );
        error
    }

    /// Solves, asserts the index and that the reported bar covers the error,
    /// and returns both.
    fn covered(&self, name: &str, tol: f64) -> Result<(f64, DtnDet), SiError> {
        let det = self.solve(tol)?;
        assert_eq!(det.inertia.index, self.index(), "{name}");
        let error = (det.raw - self.exact()).abs();
        assert!(
            error <= det.estimate && det.estimate <= tol,
            "{name}: {} differs from {} by {error:e}, bar {:e}",
            det.raw,
            self.exact(),
            det.estimate
        );
        Ok((error, det))
    }

    /// Asks for less than each reported bar until the refinement refuses, so
    /// every degree that can be accepted is. Returns the error and the
    /// determinant of each.
    fn covered_at_every_degree(&self, name: &str) -> Result<Vec<(f64, DtnDet)>, SiError> {
        let mut accepted = Vec::new();
        let mut tol = f64::MAX;
        loop {
            match self.covered(name, tol) {
                Ok((error, det)) => {
                    tol = 0.99 * det.estimate;
                    accepted.push((error, det));
                }
                Err(SiError::Dtn(
                    DtnRefusal::NotConverged { .. }
                    | DtnRefusal::Roundoff { .. }
                    | DtnRefusal::CurvatureUnresolved { .. }
                    | DtnRefusal::ZeroModeResidual { .. }
                    | DtnRefusal::InertiaUnresolved {
                        stage: DtnStage::GaugedSchur,
                        ..
                    },
                )) => return Ok(accepted),
                Err(other) => panic!("{name} at {tol:e}: {other}"),
            }
        }
    }
}

#[test]
fn the_ratio_holds_in_log_space_to_a_hundred_thousand_decay_lengths() -> Result<(), SiError> {
    // `exp(−βω/2)`, the influence of the outer ends, leaves binary64 at 1420.
    for span in [150.0, 1.3e3, 1.5e3, 1e4, 1e5] {
        let omega = 0.8;
        let beta = span / omega;
        let beside = |direction, factor| vec![direction, harmonic(factor * omega, beta)];
        let cases = [
            ("harmonic", beside(harmonic(omega, beta), 0.6)),
            ("pendulum", beside(far_kink(1, omega, beta), 1.3)),
            ("double well", beside(far_kink(2, omega, beta), 1.0)),
            ("barrier", beside(eckart(omega, beta), 0.5)),
        ];
        for (name, directions) in cases {
            let problem = Problem::new(beta, 1.3 * omega, directions);
            // The roundoff bound grows with the number of elements.
            let tol = 1e-6 + 1e-10 * span;
            let (error, _) = problem.covered(&format!("{name} {span}"), tol)?;
            assert!(error < 1e-12 * span, "{name} {span}: {error:e}");
        }
    }
    Ok(())
}

/// Kinks from `βω = 7` to 90 beside a stiffer direction, on elements from three
/// decay lengths down to a third of one, matched at and off the kink. The first
/// number in the name is the kink.
fn meshes(
    rotation: impl Fn(f64) -> Result<Direction, SiError>,
) -> Result<Vec<(String, Problem)>, SiError> {
    let omega = 1.7;
    let mut out = Vec::new();
    for shape in 0..5 {
        for mesh in [0.33, 0.6, 1.0, 3.0] {
            for shift in [0.0, 0.07, -0.13] {
                let (kink, beta) = match shape {
                    0 => pendulum(omega, 0.4),
                    1 => pendulum(omega, 1e-3),
                    2 => (eckart(omega, 14.0 / omega), 14.0 / omega),
                    3 => (eckart(omega, 60.0 / omega), 60.0 / omega),
                    _ => (far_kink(1, omega, 90.0 / omega), 90.0 / omega),
                };
                let stiff = harmonic(1.4 * omega, beta);
                let mut problem =
                    Problem::new(beta, mesh * omega, vec![kink, stiff, rotation(beta)?]);
                problem.tau_star *= 1.0 + shift;
                let shorter = problem.tau_star.min(0.5 * beta - problem.tau_star);
                // The gauge window needs three elements on each side.
                if shorter * problem.omega_max > 2.0 {
                    out.push((format!("{shape} mesh {mesh} shift {shift}"), problem));
                }
            }
        }
    }
    Ok(out)
}

#[test]
fn the_bar_covers_the_error_on_every_mesh() -> Result<(), SiError> {
    type Rotation = fn(f64) -> Result<Direction, SiError>;
    let kinds: [(&str, Rotation); 2] = [
        ("smooth", |beta| Ok(rotation(0.3, beta))),
        ("kinked", |beta| kinked_rotation(0.3, beta)),
    ];
    for (kind, rotation) in kinds {
        let (mut worst, mut count) = (0.0_f64, 0);
        for (name, problem) in meshes(rotation)? {
            let accepted = problem.covered_at_every_degree(&format!("{kind} {name}"))?;
            // Past the kink the roundoff of the sweep grows like `1/ψ²`. The
            // gauge window gets there on elements longer than a decay length,
            // which hides the sign of a kink as far out as the last one.
            let long = name.starts_with("4 mesh 0.33");
            assert!(long || !accepted.is_empty(), "{kind} {name}");
            count += accepted.len();
            worst = accepted.iter().fold(worst, |m, (error, _)| m.max(*error));
        }
        // The coarsest meshes leave an error far above roundoff, so the sweep
        // tests the discretisation part of the bar as well.
        assert!(count > 80 && worst > 1e-9, "{kind}: {count} {worst:e}");
    }
    Ok(())
}

#[test]
fn a_jump_or_a_cusp_inside_an_element_is_covered() -> Result<(), SiError> {
    let beta = 16.0;
    let shapes = [
        ("cusp", [2.0, 2.0], [3.0, 3.0]),
        ("jump", [1.0, 6.0], [0.0, 0.0]),
        ("jump and bend", [0.5, 2.0], [1.5, 0.2]),
    ];
    let (mut worst, mut count) = (0.0_f64, 0);
    for (shape, levels, slopes) in shapes {
        for omega_max in [2.0, 3.5] {
            for step in 0..40 {
                // Across two elements, on the vertices and between them.
                let at = 3.9 + 0.03 * f64::from(step);
                let directions = vec![bent(levels, slopes, at, beta)];
                let problem = Problem::new(beta, omega_max, directions);
                let name = format!("{shape} {at} ω {omega_max}");
                let accepted = problem.covered_at_every_degree(&name)?;
                count += accepted.len();
                worst = accepted
                    .iter()
                    .fold(worst, |m, (error, det)| m.max(error / det.estimate));
            }
        }
    }
    // The bar is neither met by accident nor out of proportion everywhere.
    assert!(count > 100 && worst > 1e-3, "{count} {worst:e}");
    Ok(())
}

/// The coupling across such an element is exponentially small and the
/// polynomials give far more. At a constant curvature only the change with the
/// degree shows it.
#[test]
fn elements_many_decay_lengths_long_are_covered_by_the_degree() -> Result<(), SiError> {
    let beta = 12.0;
    let mut alone = 0.0_f64;
    for step in 16..=120 {
        // Decay lengths in one element, whose length is one.
        let omega = 0.5 * f64::from(step);
        let directions = vec![harmonic(omega, beta), harmonic(0.4 * omega, beta)];
        let problem = Problem::new(beta, 1.0, directions);
        for (error, det) in problem.covered_at_every_degree(&format!("ω {omega}"))? {
            alone = alone.max(error / (det.estimate - 0.5 * det.degree_remainder));
        }
    }
    assert!(alone > 5.0, "{alone}");
    Ok(())
}

/// An element that no degree resolves changes its pivots and its coupling by
/// powers of the degree that cancel in the determinants: exactly for one at an
/// outer end and for two side by side.
#[test]
fn elements_beyond_every_degree_are_refused_though_their_changes_cancel() -> Result<(), SiError> {
    let beta = 12.0;
    let mut accepted = 0;
    for long in [&[0][..], &[1], &[2], &[0, 1], &[1, 2], &[1, 3]] {
        for step in 0..=36 {
            // Decay lengths in the long elements, from 3 to 9.5e4.
            let phase = 3.0 * 10.0_f64.powf(0.125 * f64::from(step));
            let mut phases = vec![0.9; 6];
            for element in long {
                phases[*element] = phase;
            }
            let directions = vec![stairs(phases, beta), harmonic(0.5, beta)];
            let problem = Problem::new(beta, 1.0, directions);
            let found = problem.covered_at_every_degree(&format!("{long:?} of {phase}"))?;
            assert!(phase < 30.0 || found.is_empty(), "{long:?} of {phase}");
            accepted += found.len();
        }
    }
    assert!(accepted > 40, "{accepted}");
    Ok(())
}

#[test]
fn a_rotation_and_a_free_direction_carry_their_norms() -> Result<(), SiError> {
    let omega = 1.1;
    let (kink, beta) = pendulum(omega, 0.02);
    let with = |zero: Direction, kink| {
        Problem::new(
            beta,
            1.5 * omega,
            vec![kink, harmonic(1.5 * omega, beta), zero],
        )
    };
    // A constant Neumann mode is a free direction: `ln N − ln G = ln T` in the
    // matching block and `free ln T` outside of it are the same number.
    let inside = with(rotation(0.0, beta), kink);
    let outside = with(free(), pendulum(omega, 0.02).0);
    let (_, kept) = inside.covered("constant rotation", 1e-9)?;
    let (_, removed) = outside.covered("free direction", 1e-9)?;
    assert_eq!((kept.removed, removed.removed), (2, 2));
    assert!((kept.raw - removed.raw).abs() < 1e-10);
    // The ratio does not depend on the normalisation of the modes.
    for scale in [1e-3, 40.0] {
        let mut scaled = with(rotation(0.0, beta), pendulum(omega, 0.02).0);
        scaled.scale = scale;
        let scaled = scaled.solve(1e-9)?;
        assert!((scaled.raw - kept.raw).abs() < 1e-10, "{scale}");
    }
    // A breathing radius, two free directions, and a kink that is no unit
    // vector anywhere.
    for depth in [0.2, -0.6] {
        let (kink, beta) = pendulum(omega, 0.02);
        let problem = Problem::new(
            beta,
            1.5 * omega,
            vec![
                rotation(depth, beta),
                free(),
                kink,
                harmonic(0.9 * omega, beta),
                free(),
                rotation(0.5 * depth, beta),
            ],
        );
        let (_, det) = problem.covered("breathing rotation", 1e-9)?;
        assert_eq!(det.removed, 5);
    }
    Ok(())
}

#[test]
fn a_kink_steeper_than_its_neighbours_is_resolved_or_refused() -> Result<(), SiError> {
    // Against the softer direction the kink's part of the coupling to the
    // outer ends decays by `exp(−2(ω − ω_s)τ*)`. A matrix that holds both
    // loses it below its last bit, at `(ω − ω_s)β = 74`; the bar has to cover
    // the loss or the sign has to be refused.
    let (omega, soft) = (1.0, 0.35);
    let mut resolved = 0.0;
    for step in 0..30 {
        let beta = 80.0 + 10.0 * step as f64;
        let problem = Problem::new(
            beta,
            1.2 * omega,
            vec![far_kink(1, omega, beta), harmonic(soft * omega, beta)],
        );
        match problem.covered(&format!("β {beta}"), 1e-6) {
            Ok(_) => resolved = (omega - soft) * beta,
            Err(SiError::Dtn(
                DtnRefusal::Roundoff { .. }
                | DtnRefusal::InertiaUnresolved {
                    stage: DtnStage::GaugedSchur,
                    ..
                },
            )) => break,
            Err(other) => panic!("β {beta}: {other}"),
        }
    }
    assert!((74.0..180.0).contains(&resolved), "{resolved}");
    // Beside a rotation nothing decays with the kink. Far past the last bit
    // the bound of the loss itself leaves binary64.
    for beta in [200.0, 2000.0] {
        let directions = vec![
            far_kink(1, omega, beta),
            harmonic(1.2 * omega, beta),
            rotation(0.3, beta),
        ];
        let refused = Problem::new(beta, 1.2 * omega, directions).solve(1.0);
        assert!(
            matches!(
                refused,
                Err(SiError::Dtn(DtnRefusal::InertiaUnresolved {
                    stage: DtnStage::GaugedSchur,
                    ..
                }))
            ),
            "β {beta}: {refused:?}"
        );
    }
    Ok(())
}

// Reported zero modes that are not those of the operator.

#[test]
fn modes_and_a_curvature_that_disagree_are_covered_or_refused() -> Result<(), SiError> {
    let omega = 1.3;
    for k1 in [0.1, 1e-3, 1e-6] {
        let with = |lean: f64, offset: f64| {
            let (kink, beta) = pendulum(omega, k1);
            let directions = vec![kink, harmonic(1.4 * omega, beta), rotation(0.3, beta)];
            let mut problem = Problem::new(beta, 1.4 * omega, directions);
            (problem.lean, problem.offset) = (lean, offset);
            problem
        };
        let mut cases = Vec::new();
        for size in [1e-9, 1e-7, 1e-5, 1e-3, 0.03, 0.5] {
            cases.push((format!("lean {size:e}"), size, with(size, 0.0)));
            cases.push((format!("offset {size:e}"), size, with(0.0, size)));
        }
        for (name, size, problem) in cases {
            let mut accepted = Vec::new();
            for tol in [1e-6, 1e-4, 1e-2, 1.0] {
                match problem.covered(&format!("k₁ {k1:e} {name}"), tol) {
                    Ok(_) => accepted.push(tol),
                    // A curvature that is off by more than the kink's own
                    // eigenvalue has no zero mode left to match.
                    Err(SiError::Dtn(
                        DtnRefusal::ZeroModeResidual { .. }
                        | DtnRefusal::InertiaUnresolved { .. }
                        | DtnRefusal::InertiaDisagrees { .. },
                    )) => {}
                    Err(other) => panic!("k₁ {k1:e} {name} at {tol:e}: {other}"),
                }
            }
            // What is refused at one tolerance passes only at a looser one.
            if size >= 1e-5 {
                assert!(!accepted.contains(&1e-6), "k₁ {k1:e} {name}");
            }
            if size <= 1e-7 {
                assert!(accepted.contains(&1e-2), "k₁ {k1:e} {name}: {accepted:?}");
            }
            if k1 > 1e-5 && size <= 1e-9 {
                assert!(accepted.contains(&1e-6), "k₁ {k1:e} {name}: {accepted:?}");
            }
        }
    }
    Ok(())
}

/// Radial motion `r = 6 + q` across a central pendulum barrier `ω² cos q`,
/// with a stiff direction that softens along `q`, on the orbit `q` and on the
/// path `q + size · bump`. Kink, rotation and curvature are those of the path.
/// The ratio of the orbit is known but for the stiff direction.
fn central(omega: f64, k1: f64, bump: usize, size: f64) -> (Vec<Direction>, f64) {
    let modulus = ((1.0 - k1) * (1.0 + k1)).sqrt();
    let (exact, beta) = pendulum(omega, k1);
    let k = 0.25 * beta * omega;
    // Even about both ends of the half period: the orbit's own shape, a part
    // inside the kink, and two waves.
    let rate = 2.0 * PI / beta;
    let shape = move |tau: f64| -> (f64, f64) {
        let (sn, cn) = jacobi(omega * tau - k, k1);
        let dn = (1.0 - (modulus * sn).powi(2)).sqrt();
        let wave = |turns: f64| {
            let (sin, cos) = (turns * rate * tau).sin_cos();
            (cos, -turns * rate * sin)
        };
        match bump {
            0 => (sn, omega * cn * dn),
            1 => (cn * cn, -2.0 * omega * sn * cn * dn),
            2 => wave(2.0),
            _ => wave(7.0),
        }
    };
    let path = move |size: f64, tau: f64| -> (f64, f64) {
        let (sn, cn) = jacobi(omega * tau - k, k1);
        let (shift, slope) = shape(tau);
        (
            2.0 * (modulus * sn).asin() + size * shift,
            2.0 * modulus * omega * cn + size * slope,
        )
    };
    // The trapezoidal rule over the period of an analytic function.
    let integral = |f: &dyn Fn(f64) -> f64| -> f64 {
        let nodes = 2048;
        let sum: f64 = (0..nodes)
            .map(|j| f(beta * f64::from(j) / f64::from(nodes)))
            .sum();
        0.5 * beta * sum / f64::from(nodes)
    };
    let radius = |tau: f64| 6.0 + path(0.0, tau).0;
    let turning = beta.ln()
        - 0.5
            * (4.0 * integral(&|tau| radius(tau).powi(2)) * integral(&|tau| radius(tau).powi(-2)))
                .ln();
    let kink = Direction {
        w: Box::new(move |tau| -omega * omega * path(size, tau).0.cos()),
        zero: Zero::Dirichlet,
        mode: Box::new(move |tau| path(size, tau).1),
        norm: integral(&|tau| path(size, tau).1.powi(2)),
        raw: exact.raw,
    };
    let stiff = Direction {
        w: Box::new(move |tau| omega * omega * (2.0 + path(size, tau).0.sin())),
        zero: Zero::None,
        mode: Box::new(|_| 0.0),
        norm: 0.0,
        raw: 0.0,
    };
    let rotation = Direction {
        w: Box::new(move |tau| {
            let q = path(size, tau).0;
            -omega * omega * q.sin() / (6.0 + q)
        }),
        zero: Zero::Neumann,
        mode: Box::new(move |tau| 6.0 + path(size, tau).0),
        norm: integral(&|tau| (6.0 + path(size, tau).0).powi(2)),
        raw: turning,
    };
    (vec![kink, stiff, rotation], beta)
}

#[test]
fn a_path_that_is_no_orbit_is_covered_by_what_its_zero_modes_show() -> Result<(), SiError> {
    let omega = 0.9;
    let (mut worst, mut count) = (0.0_f64, 0);
    // Without the rotation only the kink shows the error, and a bump that is
    // even about the kink cancels in `S_D ψ`.
    for (k1, kept) in [0.3, 1e-2, 1e-4]
        .into_iter()
        .flat_map(|k1| [(k1, 3), (k1, 2)])
    {
        let on = |bump: usize, size: f64| {
            let (mut directions, beta) = central(omega, k1, bump, size);
            directions.truncate(kept);
            Problem::new(beta, 1.8 * omega, directions)
        };
        let orbit = on(0, 0.0);
        let exact = orbit.solve(1e-7)?;
        let stiff = Problem::new(
            orbit.beta,
            1.8 * omega,
            vec![central(omega, k1, 0, 0.0).0.remove(1)],
        );
        let alone = stiff.solve(1e-7)?;
        let error = (exact.raw - alone.raw - orbit.exact()).abs();
        assert!(
            error <= exact.estimate + alone.estimate,
            "k₁ {k1:e}: {error:e}"
        );
        for bump in 0..4 {
            for size in [1e-9, 1e-7, 1e-5, 1e-3] {
                let name = format!("k₁ {k1:e} of {kept} bump {bump} size {size:e}");
                let det = match on(bump, size).solve(1.0) {
                    Ok(det) => det,
                    Err(SiError::Dtn(
                        DtnRefusal::ZeroModeResidual { .. } | DtnRefusal::InertiaUnresolved { .. },
                    )) if size > 1e-6 => continue,
                    Err(other) => panic!("{name}: {other}"),
                };
                let error = (det.raw - exact.raw).abs();
                assert!(
                    error <= det.estimate + exact.estimate,
                    "{name}: {error:e} {:e}",
                    det.estimate
                );
                worst = worst.max(error / det.estimate);
                count += 1;
            }
        }
    }
    assert!(count > 60 && worst > 1e-3, "{count} {worst:e}");
    Ok(())
}

// Against the Hill determinant, which shares no matrix with the panels and
// removes its zero modes from the spectrum.

/// The ratio of the curvature `w`, even about both ends of the half period, on
/// grids doubled until two of them agree.
fn hill(w: &dyn Fn(f64) -> Array2<f64>, beta: f64, removed: usize) -> Result<f64, SiError> {
    let dim = w(0.0).nrows();
    let mut last = f64::NAN;
    for nq in [64_usize, 128, 256, 512, 1024, 2048] {
        let mut samples = Vec::with_capacity(nq * dim * dim);
        for j in 0..nq {
            let tau = beta * j as f64 / nq as f64;
            samples.extend(w(tau.min(beta - tau)));
        }
        match crate::hill::hill_log_ratio(&samples, nq, dim, beta, removed, None, true) {
            Ok(ratio) if (ratio.raw - last).abs() <= crate::hill::logdet_tolerance() => {
                return Ok(ratio.raw)
            }
            Ok(ratio) => last = ratio.raw,
            Err(SiError::Coarse(_)) => {}
            Err(error) => return Err(error),
        }
    }
    Err(SiError::runtime("the Hill determinants do not agree"))
}

/// A matrix curvature of coordinates with the given masses. The first
/// coordinate is the time.
struct Coupled<'c> {
    w: &'c dyn Fn(f64) -> Array2<f64>,
    masses: &'c [f64],
}

impl Pes for Coupled<'_> {
    fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let w = (self.w)(x[0]);
        let weighted = Array1::from_shape_fn(v.len(), |a| v[a] * self.masses[a].sqrt());
        let force = w.dot(&weighted);
        Ok((0..v.len())
            .map(|a| force[a] * self.masses[a].sqrt())
            .collect())
    }
}

#[test]
fn decoupled_zero_modes_of_every_kind_match_the_hill_determinant() -> Result<(), SiError> {
    let omega = 1.1;
    for k1 in [0.4, 0.05] {
        let (kink, beta) = pendulum(omega, k1);
        let stiff = harmonic(1.5 * omega, beta);
        let directions = vec![kink, stiff, free(), rotation(0.3, beta)];
        let problem = Problem::new(beta, 1.5 * omega, directions);
        let (_, det) = problem.covered("decoupled", 1e-8)?;
        assert_eq!(det.removed, 3);
        let outer = frame(4, 0.3);
        let w = |tau: f64| {
            let along: Array1<f64> = problem.directions.iter().map(|d| (d.w)(tau)).collect();
            outer.dot(&Array2::from_diag(&along)).dot(&outer.t())
        };
        let hill = hill(&w, beta, det.removed)?;
        let bar = det.estimate + crate::hill::logdet_tolerance();
        assert!((det.raw - hill).abs() <= bar, "{} vs {hill}", det.raw);
    }
    Ok(())
}

#[test]
fn a_kink_that_turns_matches_the_hill_determinant() -> Result<(), SiError> {
    // The velocity of `x = Σ A_k cos kθ`, `θ = 2πτ/β`, is `−rate sin θ · u`
    // with `u = Σ k A_k U_{k−1}(cos θ)`, and its second derivative is
    // `−rate sin θ · b`. `W` is the symmetric matrix that maps `u` to `b` and
    // is `stiff` across `u`. A fourth direction is free.
    let beta = 5.0;
    let rate = 2.0 * PI / beta;
    let path = [
        arr1(&[1.0, 0.0, 0.0]),
        arr1(&[0.02, 0.06, -0.03]),
        arr1(&[-0.03, 0.01, 0.015]),
    ];
    let chebyshev = |tau: f64| {
        let c = (rate * tau).cos();
        [1.0, 2.0 * c, 4.0 * c * c - 1.0]
    };
    let along = |tau: f64, power: i32| -> Array1<f64> {
        let u = chebyshev(tau);
        (0..3).fold(Array1::zeros(3), |sum, k| {
            sum + &path[k] * (f64::from(k as u8 + 1).powi(power) * u[k])
        })
    };
    let turning = |tau: f64| -> Array2<f64> {
        let (u, b) = (along(tau, 1), along(tau, 3) * (-rate * rate));
        let size = u.dot(&u).sqrt();
        let outer =
            |a: &Array1<f64>, b: &Array1<f64>| Array2::from_shape_fn((3, 3), |(i, j)| a[i] * b[j]);
        let (e, f) = (&u / size, &b / size);
        let across = Array2::<f64>::eye(3) - outer(&e, &e);
        let stiff = arr2(&[[3.0, 0.4, 0.1], [0.4, 5.0, -0.6], [0.1, -0.6, 4.0]])
            * (1.0 + 0.3 * (rate * tau).cos());
        outer(&f, &e) + outer(&e, &f) - outer(&e, &e) * e.dot(&f) + across.dot(&stiff).dot(&across)
    };
    let kept = frame(4, 0.9).slice(s![.., ..3]).to_owned();
    let w = |tau: f64| kept.dot(&turning(tau)).dot(&kept.t());
    let masses = [1.0, 1.7, 0.4, 3.0];
    let basis: Vec<f64> = kept.iter().copied().collect();
    let norm = 0.25
        * beta
        * rate
        * rate
        * (0..3)
            .map(|k| f64::from(k as u8 + 1).powi(2) * path[k].dot(&path[k]))
            .sum::<f64>();
    let hill = hill(&w, beta, 2)?;
    for tau_star in [0.25 * beta, 0.29 * beta] {
        let problem = DtnProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 3,
            free: 1,
            orbit_at: |tau: f64| Ok(vec![tau, 0.0, 0.0, 0.0]),
            modes_at: |tau: f64| {
                Ok(DtnModes {
                    dirichlet: (along(tau, 1) * (-rate * (rate * tau).sin())).to_vec(),
                    neumann: Vec::new(),
                })
            },
            dirichlet_count: 1,
            neumann_count: 0,
            dirichlet_norm: vec![norm],
            neumann_norm: Vec::new(),
            tau_star,
            omega_max: 3.0,
        };
        let mut surface = Coupled {
            w: &w,
            masses: &masses,
        };
        let det = dtn_ratio(&problem, &mut surface, 1e-8)?;
        assert_eq!((det.inertia.index, det.removed), (1, 2));
        let bar = det.estimate + crate::hill::logdet_tolerance();
        assert!((det.raw - hill).abs() <= bar, "{} vs {hill}", det.raw);
    }
    Ok(())
}

// The propagated determinant, whose extrapolation ends at its own rounding
// error where the tolerance is below it.

#[test]
fn a_shot_determinant_carries_its_rounding_error_in_the_bar() -> Result<(), SiError> {
    let omega = 1.0;
    let mut problems = Vec::new();
    for beta in [5.0, 20.0, 80.0, 320.0, 1280.0] {
        let one = vec![harmonic(omega, beta)];
        let two = vec![harmonic(omega, beta), harmonic(0.6 * omega, beta)];
        problems.push((format!("spring {beta}"), Problem::new(beta, omega, one)));
        problems.push((format!("springs {beta}"), Problem::new(beta, omega, two)));
    }
    for k1 in [0.4, 0.1, 1e-2, 1e-4] {
        let (kink, beta) = pendulum(omega, k1);
        let alone = Problem::new(beta, omega, vec![kink]);
        problems.push((format!("kink {beta}"), alone));
        let directions = vec![
            pendulum(omega, k1).0,
            harmonic(1.3 * omega, beta),
            rotation(0.3, beta),
        ];
        let turning = Problem::new(beta, 1.3 * omega, directions);
        problems.push((format!("kink and rotation {beta}"), turning));
    }
    for beta in [7.0, 14.0, 30.0, 60.0, 120.0] {
        let directions = vec![eckart(omega, beta), harmonic(1.3 * omega, beta)];
        let barrier = Problem::new(beta, 1.3 * omega, directions);
        problems.push((format!("barrier {beta}"), barrier));
    }
    let (mut beyond, mut worst) = (0, 0.0_f64);
    for (name, problem) in problems {
        // What a rate asks for, and two tolerances that rounding meets first.
        for tol in [5e-5, 1e-9, 1e-14] {
            let name = format!("{name} at {tol:e}");
            let det = match problem.shoot(problem.panels(), tol, 0) {
                Ok(det) => det,
                Err(SiError::Sector(
                    SectorRefusal::Stalled { .. } | SectorRefusal::UnboundedGap { .. },
                )) if tol < 5e-5 => continue,
                Err(other) => panic!("{name}: {other}"),
            };
            assert!(det.bar <= tol.max(LN_KAPPA_CERTIFICATION_BAR), "{name}");
            worst = worst.max(problem.covered_by(&name, &det) / det.bar);
            beyond += usize::from(det.bar > tol);
        }
    }
    assert!(beyond > 20 && worst > 1e-3, "{beyond} {worst:e}");
    Ok(())
}

#[test]
fn a_kink_is_refused_where_rounding_exceeds_what_a_rate_may_carry() {
    // The even block holds the negative mode of the kink, whose eigenvalue
    // falls as `exp(−βω/2)`. The rounding error grows by its inverse.
    for k1 in [1e-6, 1e-8, 1e-10] {
        let (kink, beta) = pendulum(1.0, k1);
        let problem = Problem::new(beta, 1.3, vec![kink, harmonic(1.3, beta)]);
        let refused = problem.shoot(problem.panels(), 5e-5, 0);
        assert!(
            matches!(
                refused,
                Err(SiError::Sector(SectorRefusal::Stalled {
                    roundoff: Some(roundoff),
                    ..
                })) if roundoff > LN_KAPPA_CERTIFICATION_BAR
            ),
            "β {beta}: {refused:?}"
        );
    }
}

#[test]
fn a_sharp_cusp_is_refused() {
    // The error depends on where between two nodes the cusp falls. It has no
    // expansion in `h²`, and the gaps do not contract.
    let beta = 16.0;
    for at in [3.9, 4.1, 4.33, 5.0] {
        let problem = Problem::new(beta, 3.5, vec![bent([2.0, 2.0], [3.0, 3.0], at, beta)]);
        let refused = problem.shoot(problem.panels(), 5e-5, 0);
        assert!(
            matches!(
                refused,
                Err(SiError::Sector(
                    SectorRefusal::Stalled { .. } | SectorRefusal::CurvatureUnresolved { .. }
                ))
            ),
            "{at}: {refused:?}"
        );
    }
}

#[test]
fn no_place_of_a_jump_or_a_cusp_gives_a_value_outside_its_bar() {
    let beta = 16.0;
    for (shape, levels, slopes) in [
        ("cusp", [2.0, 2.0], [3.0, 3.0]),
        ("soft cusp", [2.0, 2.0], [0.1, 0.1]),
        ("jump from 1 to 6", [1.0, 6.0], [0.0, 0.0]),
        ("jump and bend", [0.5, 2.0], [1.5, 0.2]),
        ("jump of 5 %", [2.0, 2.1], [0.0, 0.0]),
        ("jump of 0.5 %", [2.0, 2.01], [0.0, 0.0]),
        ("jump of 1e-4", [2.0, 2.0002], [0.0, 0.0]),
        ("jump of 1e-9", [2.0, 2.0 + 2e-9], [0.0, 0.0]),
    ] {
        for tol in [5e-5, 5e-8] {
            // The last place is the match.
            for at in (0..100)
                .map(|place| 0.3 + 0.0731 * f64::from(place))
                .chain([0.25 * beta])
            {
                let name = format!("{shape} at {at}, {tol:e}");
                let problem = Problem::new(beta, 3.5, vec![bent(levels, slopes, at, beta)]);
                match problem.shoot(problem.panels(), tol, 0) {
                    Ok(det) => {
                        problem.covered_by(&name, &det);
                    }
                    Err(SiError::Sector(
                        SectorRefusal::Stalled { .. }
                        | SectorRefusal::UnboundedGap { .. }
                        | SectorRefusal::LevelLimit { .. }
                        | SectorRefusal::CurvatureUnresolved { .. },
                    )) if shape.contains("cusp") => {}
                    Err(other) => panic!("{name}: {other}"),
                }
            }
        }
    }
}

/// A curvature that changes within `width` around `at`, or has a corner there. The
/// solutions are integrated in pieces with short steps near that place.
fn narrow(w: Function, at: f64, width: f64, beta: f64) -> Direction {
    let half = 0.5 * beta;
    let mut ends: Vec<f64> = [-40.0, -10.0, -3.0, 0.0, 3.0, 10.0, 40.0]
        .map(|k| at + k * width)
        .into_iter()
        .filter(|end| *end > 0.0 && *end < half)
        .collect();
    ends.extend([0.0, half]);
    ends.sort_by(f64::total_cmp);
    let solved = |steps: usize| {
        let mut y = [[1.0, 0.0], [0.0, 1.0]];
        for pair in ends.windows(2) {
            let n = steps.max(((pair[1] - pair[0]) * steps as f64 / 3.0) as usize);
            let h = (pair[1] - pair[0]) / n as f64;
            for i in 0..n {
                let s = pair[0] + h * i as f64;
                let [first, middle, last] = [s, s + 0.5 * h, s + h].map(&w);
                for [q, p] in &mut y {
                    let (k1, l1) = (*p, first * *q);
                    let (k2, l2) = (*p + 0.5 * h * l1, middle * (*q + 0.5 * h * k1));
                    let (k3, l3) = (*p + 0.5 * h * l2, middle * (*q + 0.5 * h * k2));
                    let (k4, l4) = (*p + h * l3, last * (*q + h * k3));
                    *q += h / 6.0 * (k1 + 2.0 * (k2 + k3) + k4);
                    *p += h / 6.0 * (l1 + 2.0 * (l2 + l3) + l4);
                }
            }
        }
        -0.5 * (4.0 * y[0][1] * y[1][0]).ln()
    };
    let (coarse, fine) = (solved(300), solved(600));
    assert!((fine - coarse).abs() < 1e-5, "{fine} {coarse}");
    Direction {
        w,
        zero: Zero::None,
        mode: Box::new(|_| 0.0),
        norm: 0.0,
        raw: fine + (fine - coarse) / 15.0,
    }
}

/// Half the step gives a value where the curvature is smooth or bends weakly, and
/// none at a corner whose defect falls too slowly.
#[test]
fn half_the_step_gives_no_value_outside_its_bar() {
    let beta = 16.0;
    let mut halved = [0; 4];
    for place in 0..25 {
        let at = 0.3 + 0.2946 * f64::from(place);
        let shapes: [(f64, Function); 4] = [
            (
                0.05,
                Box::new(move |s| 1.0 + 4.0 / ((s - at) / 0.05).cosh().powi(2)),
            ),
            (
                0.02,
                Box::new(move |s| 1.0 + 0.5 / (1.0 + ((s - at) / 0.02).exp())),
            ),
            (
                0.05,
                Box::new(move |s| {
                    let beyond = (s - at).clamp(0.0, 1.0);
                    1.0 + 2.0 * (beyond * (1.0 - beyond).powi(2)).powi(2)
                }),
            ),
            (0.05, Box::new(move |s| 2.0 + 0.03 * (s - at).abs())),
        ];
        for (shape, (width, w)) in shapes.into_iter().enumerate() {
            let problem = Problem::new(beta, 3.5, vec![narrow(w, at, width, beta)]);
            match problem.shoot(problem.panels(), 5e-5, 0) {
                Ok(det) => {
                    let error = problem.covered_by(&format!("{shape} at {at}"), &det);
                    if det.coarse_steps > problem.panels() {
                        halved[shape] += 1;
                        println!("{shape} at {at}: {:.2e}, bar {:.2e}", error, det.bar);
                    }
                }
                Err(SiError::Sector(_)) => {}
                Err(other) => panic!("{shape} at {at}: {other}"),
            }
        }
    }
    println!("{halved:?}");
    assert!(halved[..3].iter().all(|count| *count > 0), "{halved:?}");
}

/// The bend parts the courses of the two sides by more than the jump does, except
/// at the jump. In the third case the gaps of the table grow before it shows, and in
/// the last one it shows only across two steps.
#[test]
fn a_small_jump_is_found_where_the_curvature_bends_too() -> Result<(), SiError> {
    let beta = 16.0;
    for (jump, at, precise) in [
        (1e-4, 5.4555, true),
        (3e-4, 5.4555, true),
        (1e-4, 5.0136, true),
        (1e-4, 2.2149, false),
    ] {
        let direction = bent([1.0, 1.0 + jump], [0.3, 0.0], at, beta);
        let mut problem = Problem::new(beta, 3.5, vec![direction]);
        problem.precise = precise;
        let det = problem.shoot(problem.panels(), 5e-5, 0)?;
        problem.covered_by(&format!("{jump} at {at}"), &det);
    }
    Ok(())
}

#[test]
fn a_grid_is_divided_at_every_one_of_several_jumps() -> Result<(), SiError> {
    let beta = 16.0;
    // An even number of elements has a jump at the match.
    for elements in 2..=7 {
        for step in [0.01, 0.4] {
            let lengths: Vec<f64> = (0..elements)
                .map(|i| 8.0 / f64::from(elements) * (1.4 + step * f64::from(i * i % 3)))
                .collect();
            let name = format!("{elements} elements, step {step}");
            let directions = vec![stairs(lengths, beta), harmonic(1.1, beta)];
            let problem = Problem::new(beta, 2.3, directions);
            let det = problem.shoot(problem.panels(), 5e-5, 0)?;
            problem.covered_by(&name, &det);
        }
    }
    Ok(())
}

#[test]
fn a_cusp_is_found_and_its_determinant_is_covered() -> Result<(), SiError> {
    let beta = 16.0;
    for (levels, slopes) in [
        ([2.0, 2.0], [3.0, 3.0]),
        ([2.0, 2.0], [0.3, 0.3]),
        ([0.5, 0.5], [1.5, 0.2]),
    ] {
        for at in [1.7, 3.9, 4.0, 4.1, 4.33, 5.0, 6.1] {
            let name = format!("cusp {slopes:?} at {at}");
            let problem = Problem::new(beta, 3.5, vec![bent(levels, slopes, at, beta)]);
            let (corner, det) = problem.at_corner(5e-5)?;
            assert!((corner - at).abs() < 1e-3, "{name}: {corner}");
            problem.covered_by(&name, &det);
        }
    }
    Ok(())
}

/// The same surface along a path that runs a little ahead has its corner a
/// little earlier. With the match of both at the corner of the first, the
/// change of the determinant is right up to a share that falls with the step.
#[test]
fn the_change_of_a_determinant_with_a_cusp_is_measured_at_the_cusp() -> Result<(), SiError> {
    let (beta, ahead) = (16.0, 1e-4);
    for at in [3.9, 4.0, 4.33, 6.1] {
        let cusp = |at: f64| Problem::new(beta, 3.5, vec![bent([0.5, 0.5], [1.5, 0.2], at, beta)]);
        let problem = cusp(at);
        let exact = cusp(at - ahead).exact() - problem.exact();
        let panels = problem.panels();
        for (finer, share) in [(2, 0.08), (8, 0.02)] {
            let (change, _) = problem.propagated(panels, at, |here, pes| {
                let ran_ahead = |tau: f64| (here.orbit_at)(tau + ahead);
                let there = SectorProblem {
                    orbit_at: &ran_ahead as &dyn Fn(f64) -> Result<Vec<f64>, SiError>,
                    dirichlet: SectorModes::none(),
                    neumann: SectorModes::none(),
                    ..*here
                };
                sector_ratio_change(here, &there, pes, finer * panels, SectorOptions::default())
            })?;
            assert!(
                (change - exact).abs() < share * exact.abs(),
                "cusp at {at}: {change:e} for {exact:e}"
            );
        }
    }
    Ok(())
}

#[test]
fn a_jump_is_found_on_an_orbit_with_a_verified_reflection() -> Result<(), SiError> {
    let beta = 16.0;
    for lengths in [[2.8, 3.0, 2.8], [3.7, 3.72, 3.7], [2.0, 5.0, 2.0]] {
        let directions = vec![stairs(lengths.to_vec(), beta), harmonic(1.1, beta)];
        let problem = Problem::new(beta, 2.3, directions);
        let det = problem.shoot_reflected(problem.panels(), 5e-5)?;
        problem.covered_by(&format!("{lengths:?}"), &det);
    }
    Ok(())
}

#[test]
fn a_jump_that_force_differences_smear_out_is_certified() -> Result<(), SiError> {
    let beta = 16.0;
    // The smear keeps the integral of the curvature. The ratio moves by its
    // square.
    for smear in [1e-7, 1e-5, 1e-3] {
        for place in 0..20 {
            let at = 1.1 + 0.31 * f64::from(place);
            for levels in [[2.0, 2.01], [2.0, 2.3]] {
                let mut jump = bent(levels, [0.0, 0.0], at, beta);
                let sharp = jump.w;
                jump.w = Box::new(move |tau| 0.5 * (sharp(tau - smear) + sharp(tau + smear)));
                let problem = Problem::new(beta, 2.0, vec![jump, harmonic(1.1, beta)]);
                let det = problem.shoot(problem.panels(), 5e-5, 0)?;
                problem.covered_by(&format!("{levels:?} at {at}, smear {smear}"), &det);
            }
        }
    }
    Ok(())
}

/// A product from two force calls is the mean `a` of the curvature over its step
/// `h`, and one from four calls is `(4 a(h) - a(2h)) / 3`. Both shift the one node at
/// the corner. The exact ratio is that of the sharp corner.
#[test]
fn a_corner_that_force_differences_smear_out_has_a_value() -> Result<(), SiError> {
    let beta = 16.0;
    let mut refused = 0;
    for (smear, four) in [1e-4, 1e-3, 1e-2]
        .into_iter()
        .flat_map(|smear| [(smear, false), (smear, true)])
    {
        for place in 0..12 {
            let at = 2.1 + 0.31 * f64::from(place);
            for slopes in [[0.6, 0.6], [1.5, 0.2]] {
                let mut corner = bent([2.0, 2.0], slopes, at, beta);
                let integral = move |tau: f64| {
                    let slope = slopes[usize::from(tau > at)];
                    2.0 * tau + 0.5 * slope * (tau - at) * (tau - at).abs()
                };
                let mean =
                    move |tau: f64, h: f64| (integral(tau + h) - integral(tau - h)) / (2.0 * h);
                corner.w = Box::new(move |tau| match four {
                    true => (4.0 * mean(tau, smear) - mean(tau, 2.0 * smear)) / 3.0,
                    false => mean(tau, smear),
                });
                let problem = Problem::new(beta, 2.0, vec![corner, harmonic(1.1, beta)]);
                let name = format!("{slopes:?} at {at}, smear {smear}, four calls {four}");
                match problem.at_corner(5e-5) {
                    Ok((_, det)) => {
                        problem.covered_by(&name, &det);
                    }
                    // A step this long can leave the last levels too far apart.
                    Err(SiError::Sector(_)) if smear > 5e-3 => refused += 1,
                    Err(error) => return Err(SiError::runtime(format!("{name}: {error}"))),
                }
            }
        }
    }
    println!("refused {refused} of 48 long steps");
    assert!(refused < 24, "{refused} of 48 corners have no value");
    Ok(())
}

/// A direction without a closed form. Its two solutions are integrated in time, in
/// pieces that end at the `bends` of the curvature and at their half widths.
fn integrated(w: Function, bends: &[(f64, f64)], beta: f64) -> Direction {
    let half = 0.5 * beta;
    let mut ends = vec![0.0, half];
    for (at, wide) in bends {
        ends.extend([at - wide, *at, at + wide]);
    }
    ends.sort_by(f64::total_cmp);
    let mut y = [1.0, 0.0, 0.0, 1.0];
    for piece in ends.windows(2).filter(|piece| piece[1] - piece[0] > 1e-13) {
        let (from, to) = (piece[0], piece[1]);
        let steps = ((to - from) / 1e-3).ceil().max(8.0) as usize;
        let h = (to - from) / steps as f64;
        // No step reads the other side of a jump at its end.
        let slope = |tau: f64, y: [f64; 4]| {
            let k = w(tau.clamp(from + 1e-13, to - 1e-13));
            [y[1], k * y[0], y[3], k * y[2]]
        };
        let moved = |y: [f64; 4], k: [f64; 4], by: f64| std::array::from_fn(|i| y[i] + by * k[i]);
        for step in 0..steps {
            let tau = from + step as f64 * h;
            let first = slope(tau, y);
            let second = slope(tau + 0.5 * h, moved(y, first, 0.5 * h));
            let third = slope(tau + 0.5 * h, moved(y, second, 0.5 * h));
            let last = slope(tau + h, moved(y, third, h));
            y = std::array::from_fn(|i| {
                y[i] + h / 6.0 * (first[i] + 2.0 * (second[i] + third[i]) + last[i])
            });
        }
    }
    Direction {
        w,
        zero: Zero::None,
        mode: Box::new(|_| 0.0),
        norm: 0.0,
        raw: -0.5 * (4.0 * y[2] * y[1]).ln(),
    }
}

/// The ratio as the caller finds it: from the plain table, or with the corner that
/// is looked for after its refusal.
fn plain_or_at_corner(problem: &Problem, tol: f64) -> Result<SectorDet, SiError> {
    match problem.shoot(problem.panels(), tol, 1) {
        Err(refused) if refused.has_no_series() => Ok(problem.at_corner(tol)?.1),
        found => found,
    }
}

/// The curvature between two corners is on the course of neither side, and no step
/// is short enough to see it.
#[test]
fn two_corners_closer_than_every_step_are_not_one() -> Result<(), SiError> {
    let beta = 16.0;
    for apart in [1e-5, 1e-4, 1e-3, 5e-3] {
        for slopes in [[3.0, -2.5], [-1.0, 1.4], [40.0, -39.0]] {
            for at in [2.41, 4.27] {
                let next = at + apart;
                let w = move |tau: f64| {
                    2.0 + 0.1 * (0.3 * tau).sin()
                        + slopes[0] * (tau - at).max(0.0)
                        + slopes[1] * (tau - next).max(0.0)
                };
                let direction = integrated(Box::new(w), &[(at, 0.0), (next, 0.0)], beta);
                let problem = Problem::new(beta, 3.0, vec![direction, harmonic(1.1, beta)]);
                let det = plain_or_at_corner(&problem, 5e-5)?;
                problem.covered_by(&format!("{slopes:?} at {at}, {apart} apart"), &det);
            }
        }
    }
    Ok(())
}

/// Averaged over a short time, a corner beside a small jump bends the curvature in
/// up to four places within one step. The rows are half width, distance of the jump
/// in half widths, jump, slopes before and after, and place.
#[test]
fn an_averaged_corner_beside_an_averaged_jump_has_the_right_value() -> Result<(), SiError> {
    let beta = 16.0;
    for (wide, beside, jump, slopes, at) in [
        (0.02, 0.3, 0.03, [0.6, 0.6], 2.41),
        (0.02, 0.3, 0.03, [0.6, 0.6], 4.27),
        (0.02, -0.9, 0.03, [0.2, 0.2], 2.41),
        (0.02, 0.9, 0.05, [0.6, 0.6], 2.53),
        (0.05, 0.9, 0.05, [1.0, 0.4], 2.53),
        (0.03, 0.9, 0.07, [3.0, 1.0], 3.87),
        (0.03, 0.7, 0.03, [0.6, 0.6], 3.87),
        (0.02, 2.0, 0.015, [0.2, 0.2], 2.53),
        (0.01, 0.0, 0.1, [3.0, 1.0], 2.41),
        (1e-3, 4.0, 0.03, [0.6, 0.6], 4.27),
        (0.0, 0.0, 0.05, [0.6, 0.6], 3.3),
        (0.0, 0.0, 0.1, [1.5, 3.0], 2.77),
    ] {
        let there = at + beside * wide;
        let sharp = move |tau: f64| {
            let step = if tau > there { jump } else { 0.0 };
            2.0 + slopes[usize::from(tau > at)] * (tau - at).abs() + step
        };
        let area = move |tau: f64| {
            let slope = slopes[usize::from(tau > at)];
            2.0 * tau + 0.5 * slope * (tau - at) * (tau - at).abs() + jump * (tau - there).max(0.0)
        };
        let w = move |tau: f64| match wide {
            0.0 => sharp(tau),
            _ => (area(tau + wide) - area(tau - wide)) / (2.0 * wide),
        };
        let direction = integrated(Box::new(w), &[(at, wide), (there, wide)], beta);
        let problem = Problem::new(beta, 2.0, vec![direction, harmonic(1.1, beta)]);
        let det = plain_or_at_corner(&problem, 5e-5)?;
        let name = format!("{slopes:?} at {at}, jump {jump} {beside} beside it, half width {wide}");
        problem.covered_by(&name, &det);
    }
    Ok(())
}

/// Averaged over a short time, a corner and a small jump where the legs meet move the
/// one node there, on every level by the same area. Another jump on the way divides
/// the grid, and the end terms of its stretches then take away what the corner adds
/// to the node sums. The table settles on a wrong value.
///
/// A row has half width, distance of the jump from the corner in half widths, jump,
/// slopes before and after the corner, its place, and the other jump and its place.
fn at_the_meeting(row: &str, reflected: bool) -> Problem {
    let (beta, half) = (16.0, 8.0);
    let numbers: Vec<f64> = (row.split_whitespace())
        .map(|number| number.parse().expect("a number"))
        .collect();
    let [wide, beside, jump, before, after, at, other, elsewhere] = numbers[..] else {
        panic!("{row}: {} numbers", numbers.len());
    };
    let there = at + beside * wide;
    // Both sides are level at the turning points.
    let (left, right) = (0.5 * PI / at, 0.5 * PI / (half - at));
    let sharp = move |tau: f64| {
        let side = match tau > at {
            true => after / right * (right * (tau - at)).sin(),
            false => before / left * (left * (at - tau)).sin(),
        };
        2.0 + side + if tau > there { jump } else { 0.0 }
    };
    let area = move |tau: f64| {
        let side = match tau > at {
            true => after * ((1.0 - (right * (tau - at)).cos()) / right.powi(2)),
            false => -before * ((1.0 - (left * (at - tau)).cos()) / left.powi(2)),
        };
        2.0 * tau + side + jump * (tau - there).max(0.0)
    };
    let fold = move |tau: f64| if reflected { tau.min(half - tau) } else { tau };
    let w = move |tau: f64| {
        let tau = fold(tau);
        let mean = match wide > 0.0 {
            true => (area(tau + wide) - area(tau - wide)) / (2.0 * wide),
            false => sharp(tau),
        };
        mean + if tau > fold(elsewhere) { other } else { 0.0 }
    };
    let mut bends = vec![(at, wide), (there, wide), (elsewhere, 0.0)];
    if reflected {
        bends.extend(bends.clone().iter().map(|(at, wide)| (half - at, *wide)));
        // The mean of the mirrored path has its bend in the middle.
        bends.push((0.5 * half, 0.0));
    }
    let highest = before.max(after).max(0.0) * half / PI;
    let direction = integrated(Box::new(w), &bends, beta);
    let omega_max = (2.0 + highest + jump + other.abs()).sqrt();
    Problem::new(beta, omega_max, vec![direction, harmonic(1.1, beta)])
}

const WITHOUT_A_REFLECTION: &str = "\
0.0142531569 1.549443 0.07336319 0.211719 2.781417 4.024510877 0.02481048 1.909514
0.0154400479 0.94022 0.0818662 0.663425 2.545042 4.025516169 0.3894611 0.712431
0.0124999468 1.261365 0.06438728 1.561496 0.663024 4.028945128 0.04721954 2.852996
0.01328724 1.858069 0.03812546 0.239036 0.90008 4.033470375 -0.09759244 6.456686
0.0281281377 0.552013 0.03327743 1.141053 -0.328539 4.040960125 0.03386935 1.086737
0.0426281779 1.653577 0.07803537 1.030504 0.553039 3.962338047 0.09616002 5.717563
0.02546843 0.41579 0.04172013 0.618363 0.647419 4.032961414 0.08156683 4.983277
0.0302583626 1.558933 0.07066909 2.483669 0.90519 3.982296207 -0.2283048 1.117876
0.0224606676 -1.396178 0.01840869 -0.247286 -0.252265 3.963147768 -0.0399772 1.658548
0.0108600379 1.575794 0.05003574 2.538262 2.356147 4.010203238 0.3722224 6.364301
0.0141720968 0.733043 0.04675566 0.853425 1.40724 4.020682567 -0.1640824 2.95888
0.0224116232 0.479087 0.04296508 2.058132 -0.264284 4.023952398 -0.1533053 1.569978";

#[test]
fn a_corner_and_a_jump_where_the_legs_meet_are_read_beside_a_jump_elsewhere() -> Result<(), SiError>
{
    for row in WITHOUT_A_REFLECTION.lines() {
        let mut problem = at_the_meeting(row, false);
        for precise in [true, false] {
            problem.precise = precise;
            let det = plain_or_at_corner(&problem, 5e-5)?;
            problem.covered_by(row, &det);
        }
    }
    Ok(())
}

/// The first row was off by 2.1e-3 with a bar of 1.5e-6.
const WITH_A_REFLECTION: &str = "\
0.0252899112 -0.97303 0.05923662 -0.579962 -0.62777 3.950948741 -0.02045765 2.446642
0.0365528045 -1.326017 0.02004326 -0.302817 -0.581408 3.97898231 0.212731 0.831317
0.0436661476 -1.48941 0.008911579 -0.265934 -0.646114 4.002354128 -0.2158251 1.373453
0.022728964 -0.853719 0.01462595 -0.663084 -0.599264 3.99027304 -0.1008775 1.842742
0.046462688 -0.02896 0.02915711 -0.233247 -0.589955 3.974299791 0.3338263 0.937993
0.0448281913 -0.878552 0.009896406 -0.20021 -0.497347 3.994389905 0.1548901 2.345965
0.0179507245 -0.4607 0.01609682 -0.403448 -0.443117 3.980985466 0.1298694 3.265865
0.0115676933 -1.267749 0.0118498 -0.443659 -0.490494 3.987314851 -0.02602655 1.506388
0.00851179235 -1.558641 0.01042668 -0.371232 -0.253803 3.983318114 0.02689751 1.650604
0.0122876756 -0.691524 0.013488 -0.223178 -0.612434 3.983858384 -0.04452866 2.204228
0.0492195175 -0.502511 0.01098905 -0.607429 -0.213797 4.006836708 -0.4663896 0.69616
0.0212716183 -1.674969 0.005532774 -0.201551 -0.417896 3.993703877 0.3122396 0.548997
0.0307612543 -0.94928 0.006623819 -0.330919 -0.409648 3.997586593 -0.3706672 2.585876
0.0397222115 -1.405957 0.003393035 -0.254958 -0.30791 4.008773252 -0.02926789 2.646522
0.0112932849 1.797969 0.02774741 -0.595437 -0.250096 3.971092863 0.2019621 2.38153
0.0223682063 -0.881762 0.007081733 -0.275765 -0.610393 3.995628214 -0.09204392 1.95669
0.0280495415 1.691906 0.01491146 0.254748 -0.426338 3.945257999 0.03982955 2.539273
0.0288070907 -1.437055 0.003702478 -0.442055 -0.241458 4.003823411 0.09972875 3.190249
0.031103794 -1.55871 0.002907434 -0.225481 -0.246284 4.003413197 -0.06197927 2.569398
0.0181625925 -0.882261 0.006497848 -0.589982 -0.32563 3.995456174 -0.02426805 1.656036
0.0354912071 1.507694 0.09248488 0.370692 -0.599103 3.977883672 0.06205052 0.842629
0.00547824578 -1.267939 0.006722454 -0.301721 -0.280331 3.98845038 -0.03549719 1.937739
0.0112587851 -1.332802 0.00430579 -0.345208 -0.488118 3.996004385 -0.2699296 0.842078
0.0148471722 -1.947921 0.002427443 -0.4941 -0.289435 4.001282852 -0.05713092 2.126909
0.0161235926 -1.13353 0.003745641 -0.539382 -0.43506 4.000378444 -0.03290837 2.868419
0.00484984434 -0.787726 0.006688256 -0.258529 -0.649206 3.992631915 0.09475877 2.007111
0.0189909774 -1.709874 0.002020382 -0.313664 -0.622964 4.006190115 0.06119663 1.898052
0.00718352835 -1.865195 0.002868087 -0.20856 -0.416441 3.995700538 0.02513001 2.170406
0.00750750023 1.987565 0.08573233 -0.562594 -0.316629 3.99123639 -0.03027305 0.688051
0.010104073 -0.754719 0.004126764 -0.326643 -0.203231 3.992362289 0.1731678 1.229214
0.0282836672 1.62629 0.08098902 0.367785 -0.491125 3.98055149 0.04565258 0.716419
0.0182003274 -0.214998 0.007821263 -0.437176 -0.488015 3.998015278 -0.2634559 2.225135
0.00391396673 -1.675759 0.003807507 -0.295506 -0.425864 3.994721834 0.3681436 1.657943
0.0161859897 1.103632 0.09592395 -0.439006 -0.322751 3.996835912 -0.4659367 1.581831
0.0245210077 -0.487787 0.002408519 0.290165 -0.45754 3.986951282 0.0654916 1.857929
0.0495664832 0.659444 0.08589599 0.26063 -0.642679 4.01407929 -0.4083824 1.397153
0.00254741273 -1.179556 0.003944631 -0.320354 -0.640734 3.995895659 0.06486599 1.189822
0.0196978374 0.960469 0.07615309 -0.223025 -0.357119 3.999174236 0.1639723 1.102662
0.00866996569 -0.475758 0.004245359 -0.317203 -0.48847 3.995151829 0.2408809 2.944372
0.0126554292 1.939374 0.08766894 0.355702 -0.508032 3.987564902 -0.3420987 1.411018
0.0234818054 0.988495 0.04232069 0.236277 -0.539713 3.99792949 -0.05416834 2.50589
0.00558371766 1.803177 0.0843734 -0.344518 -0.43646 3.994996529 0.0905917 1.750503
0.00353576451 1.743279 0.009224495 -0.216145 -0.599739 3.992983262 -0.4506557 0.565446
0.00168279021 -1.067112 0.002727829 -0.351872 -0.634218 3.997233691 0.0849735 2.589678
0.00406268211 1.416464 0.01231043 -0.520682 -0.449558 3.995294936 -0.2347694 2.598518
0.00571169425 1.198494 0.01580856 -0.400579 -0.571569 3.995915668 0.118361 2.698039
0.00125805921 -1.541676 0.002031901 -0.581779 -0.230582 3.99749877 -0.2652814 1.683701
0.00398051358 1.712442 0.0109119 -0.208304 -0.410509 3.994830039 -0.02191569 2.604004
0.0048641912 1.479017 0.07029058 -0.229579 -0.596672 3.997336961 -0.02722417 0.51354
0.00490339618 1.405484 0.05972543 -0.263879 -0.58184 3.997638026 0.155421 2.104584
0.00375802716 1.48716 0.006356558 -0.539472 0.259732 3.997232152 0.07983172 2.16196
0.00154939598 1.417007 0.03863372 -0.647469 -0.484902 3.999278301 -0.02223841 0.558481
0.00246197025 1.61572 0.02929295 -0.582044 0.355995 3.998421113 -0.2556931 1.401157
0.00102510199 1.495915 0.0922082 -0.574751 0.20653 3.999486912 -0.1268963 1.262428";

#[test]
fn a_corner_and_a_jump_in_the_middle_of_a_reflected_path_are_read() -> Result<(), SiError> {
    for row in WITH_A_REFLECTION.lines() {
        let mut problem = at_the_meeting(row, true);
        for precise in [true, false] {
            problem.precise = precise;
            let det = problem.shoot_reflected(problem.panels(), 5e-5)?;
            problem.covered_by(row, &det);
        }
    }
    Ok(())
}

/// No reading settles this corner, so its whole size goes into an error of its own.
/// The more vibrations have it, the larger that is.
#[test]
fn a_corner_in_the_middle_that_stays_open_is_refused_only_where_it_is_large() -> Result<(), SiError>
{
    const ROW: &str =
        "0.0229795369 1.231086 0.0648213 1.196261 1.103603 4.028185808 -0.3162503 3.163695";
    let with = |vibrations: usize| {
        let mut directions = Vec::new();
        let mut omega_max = 0.0;
        for _ in 0..vibrations {
            let one = at_the_meeting(ROW, false);
            omega_max = one.omega_max;
            directions.extend(one.directions.into_iter().take(1));
        }
        let mut problem = Problem::new(16.0, omega_max, directions);
        problem.precise = false;
        problem
    };
    let one = with(1);
    let det = one.shoot(one.panels(), 5e-5, 1)?;
    println!("bar {:e} middle {:e}", det.bar, det.middle_error);
    one.covered_by("one", &det);
    assert!(
        det.middle_error > 1e-2 && det.middle_error < 0.05,
        "{det:?}"
    );
    // Neither the tolerance nor the noise knows of it.
    assert!(det.bar <= 5e-5 && det.noise == 0.0, "{det:?}");
    let many = with(12);
    let refused = many.shoot(many.panels(), 5e-5, 1);
    assert!(
        matches!(
            refused,
            Err(SiError::Sector(SectorRefusal::CurvatureUnresolved { defect, tol, .. }))
                if tol == 0.05 && defect > tol
        ),
        "{refused:?}"
    );
    Ok(())
}

/// The caller looks for the corner after the refusal. A finer grid shows no more
/// of it, and costs more than all levels before.
#[test]
fn a_corner_is_refused_without_a_finer_grid() {
    let beta = 16.0;
    for at in [3.1, 5.3] {
        let calls = Rc::new(Cell::new(0));
        let mut corner = bent([2.0, 2.0], [3.0, 3.0], at, beta);
        let (sharp, count) = (corner.w, Rc::clone(&calls));
        corner.w = Box::new(move |tau| {
            count.set(count.get() + 1);
            sharp(tau)
        });
        let problem = Problem::new(beta, 3.5, vec![corner]);
        let refused = problem.shoot(problem.panels(), 5e-5, 0);
        assert!(refused.is_err(), "{at} has a value");
        assert!(calls.get() < 3600, "{at}: {} calls", calls.get());
    }
}

/// One node on the wrong side of a small jump turns the course of its side, and
/// the two courses then cross as they do at a corner. The curvature changes along
/// the orbit, so that only a finer grid shows the jump.
#[test]
fn a_small_jump_beside_a_node_is_no_corner() -> Result<(), SiError> {
    for (turns, at) in [
        (1.1_f64, 0.7798),
        (1.1, 0.4252),
        (1.5, 0.4332),
        (2.5, 0.403),
    ] {
        let beta = 2.0 * PI * turns;
        let (rate, reach) = (2.0 * PI / beta, (turns * turns - 1.0).sqrt());
        let along = move |tau: f64| (reach * (rate * tau).cos()).asinh();
        let there = along(0.5 * beta * at);
        let mut jump = harmonic(1.2, beta);
        jump.w = Box::new(move |tau| {
            let q = along(tau);
            1.5 + 0.5 * q.tanh() + if q < there { 1e-4 } else { 0.0 }
        });
        let mut problem = Problem::new(beta, 2.0, vec![eckart(1.0, beta), jump]);
        let strict = problem.shoot(problem.panels(), 1e-7, 0)?;
        problem.precise = false;
        let det = problem.shoot(problem.panels(), 5e-5, 0)?;
        let apart = (det.raw - strict.raw).abs();
        assert!(apart <= det.bar + strict.bar, "a jump at {at}: {apart:e}");
    }
    Ok(())
}

#[test]
fn a_smooth_curvature_has_no_corner_that_stops_its_determinant() -> Result<(), SiError> {
    let (kink, beta) = pendulum(1.0, 0.1);
    let problem = Problem::new(beta, 1.3, vec![kink, harmonic(0.4, beta), free()]);
    let found = problem.propagated(problem.panels(), problem.tau_star, |problem, pes| {
        curvature_corner(problem, pes, SectorOptions::default())
    })?;
    assert_eq!(found, None);
    Ok(())
}

#[test]
fn a_gap_that_is_small_by_chance_is_followed_to_a_certificate() -> Result<(), SiError> {
    // The third gap of this table is larger than the second.
    let (kink, beta) = pendulum(1.0, 0.1);
    let problem = Problem::new(beta, 1.3, vec![kink, harmonic(0.4, beta), free()]);
    let det = problem.shoot(problem.panels(), 5e-5, 0)?;
    problem.covered_by("kink", &det);
    assert_eq!((det.levels, det.coarse_steps), (7, problem.panels()));
    // One temperature after another, as a scan of the rate asks for them.
    for tol in [5e-5, 5e-8] {
        for kelvin in 60..300 {
            let beta = 2.0 * PI * 300.0 / f64::from(kelvin);
            let bounce = Problem::new(beta, 1.0, vec![eckart(1.0, beta)]);
            let name = format!("{kelvin} K at {tol:e}");
            let det = bounce.shoot(bounce.panels(), tol, 0)?;
            bounce.covered_by(&name, &det);
            assert!(det.bar <= tol, "{name}: {:e}", det.bar);
        }
    }
    Ok(())
}

#[test]
fn a_table_that_began_outside_its_series_is_certified_late_or_on_a_finer_grid(
) -> Result<(), SiError> {
    // Four panels are a third of what the kink asks for. At level 7 the last
    // three ratios fit the tolerance, and the value is off by 1.6e-4.
    let panels = 4;
    let beside = |frequency: f64| {
        let (kink, beta) = pendulum(1.0, 0.03);
        Problem::new(beta, 1.3, vec![kink, harmonic(frequency, beta), free()])
    };
    let slow = beside(1.3);
    let det = slow.shoot(panels, 5e-5, 0)?;
    slow.covered_by("a third of the panels", &det);
    assert!(det.levels > 7 && det.coarse_steps == panels, "{det:?}");
    // Beside a fast vibration the gaps still fall at the last level.
    let fast = beside(12.0);
    let refused = fast.shoot(panels, 5e-8, 0);
    assert!(
        matches!(
            refused,
            Err(SiError::Sector(SectorRefusal::LevelLimit { level: 24, .. }))
        ),
        "{refused:?}"
    );
    let det = fast.shoot(panels, 5e-8, 1)?;
    fast.covered_by("twice the panels", &det);
    assert!(det.coarse_steps == 2 * panels && det.bar <= 1e-7, "{det:?}");
    Ok(())
}

#[test]
fn zero_modes_between_two_nodes_are_refused() -> Result<(), SiError> {
    let (kink, beta) = pendulum(1.0, 0.1);
    let kink = Problem::new(beta, 1.0, vec![kink]);
    let odd = kink.panels() + 1;
    let refused = kink.shoot(odd, 5e-5, 0);
    assert!(matches!(refused, Err(SiError::Value(_))), "{refused:?}");
    // Without a zero mode every node matches.
    let spring = Problem::new(beta, 1.0, vec![harmonic(1.0, beta)]);
    let det = spring.shoot(odd, 5e-5, 0)?;
    spring.covered_by("spring", &det);
    Ok(())
}
