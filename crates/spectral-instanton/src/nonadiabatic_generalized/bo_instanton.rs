//! Born--Oppenheimer instanton on the lower adiabatic surface.
//!
//! The rate is that of the instanton on one surface (Miller, J. Chem. Phys. 62, 1899
//! (1975), doi:10.1063/1.430676), here on a discretized ring (Richardson and Althorpe,
//! J. Chem. Phys. 131, 214106 (2009), doi:10.1063/1.3267318). Richardson, J. Chem. Phys.
//! 144, 114106 (2016), doi:10.1063/1.4943866, derives it from first principles.
//!
//! The instanton of a symmetric barrier runs from one turning point to the other
//! and back. It is even around a turning point and odd around the barrier top, so
//! a quarter of the period determines it. Among the paths with this symmetry the
//! instanton is a minimum of the action: its unstable mode and its time shift
//! both have another symmetry. Only the fluctuation determinant needs the whole
//! ring.

use super::model::Reduced;
use super::reference_element::Element;
use super::{normal, ZarotiadisDoubleHarmonic, PI};
use crate::error::SiError;
use crate::linalg;

/// Polynomial degree of the elements.
const DEGREE: usize = 6;

/// Smallest number of elements on a quarter of the period.
const FEWEST_ELEMENTS: usize = 5;

/// Change of `ln k` between two meshes that ends the refinement.
const RESOLVED_RATE: f64 = 1e-6;

/// Largest number of times that all elements are halved.
const REFINEMENTS: usize = 4;

/// Newton steps for one path.
const LONGEST_SEARCH: usize = 200;

/// Newton decrement of a converged path.
const TOLERANCE: f64 = 1e-10;

/// Born--Oppenheimer instanton rate `k_BO Z_R` on the lower adiabatic surface, or
/// `None` when there is no instanton.
///
/// [`bo_instanton_1d`] gives the reason.
pub fn bo_instanton_1d_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> Option<f64> {
    bo_instanton_1d(model, delta).ok()
}

/// Born--Oppenheimer instanton rate `k_BO Z_R` on the lower adiabatic surface
/// `(V_0 + V_1)/2 - sqrt((V_0 - V_1)^2/4 + Delta^2)`.
///
/// The mesh is graded towards the barrier top, where the surface bends over the
/// distance `Delta / |V_0' - V_1'|`, and halved until the rate does not change.
/// A rate therefore exists at every coupling, also where the reaction is not
/// adiabatic.
///
/// # Errors
///
/// Input outside its range, a temperature above the crossover temperature, where
/// no instanton exists, or a path that does not converge.
pub fn bo_instanton_1d(model: &ZarotiadisDoubleHarmonic, delta: f64) -> Result<f64, SiError> {
    let system = Reduced::new(model, model.beta, delta)?;
    let surface = Adiabat { system };
    let [barrier, _, curvature] = surface.jet(0.0);
    let frequency = (-curvature).max(0.0).sqrt();
    if frequency <= 2.0 * PI {
        return Err(SiError::value(format!(
            "no instanton: beta hbar times the barrier frequency is {frequency:.4}, not above 2 pi"
        )));
    }
    // The path crosses the barrier top at most with the speed of its descent into
    // the well.
    let bottom = surface.jet(-model.x0 / system.length)[0];
    let speed = (2.0 * (barrier - bottom)).sqrt();
    let width = (0.35 / frequency).min(surface.bend() / speed);

    let element = Element::new(DEGREE)?;
    let mut lengths = quarter_mesh(width);
    let mut before = f64::INFINITY;
    for _ in 0..=REFINEMENTS {
        let path = surface.quarter_path(&element, &lengths)?;
        let ln_rate = surface.ln_rate(&element, &lengths, &path)?;
        if (ln_rate - before).abs() < RESOLVED_RATE {
            return normal(
                "the rate",
                ln_rate - rgsafemath_core::ln_certified(system.time),
            );
        }
        before = ln_rate;
        lengths = lengths.iter().flat_map(|h| [0.5 * h; 2]).collect();
    }
    Err(SiError::runtime(format!(
        "the instanton rate still changes with {} elements on a quarter of the period",
        lengths.len() / 2
    )))
}

/// Element lengths from the turning point at time 0 to the barrier top at 1/4.
/// They double from `width` at the barrier top.
fn quarter_mesh(width: f64) -> Vec<f64> {
    let longest = 0.25 / FEWEST_ELEMENTS as f64;
    let (mut out, mut left, mut next) = (Vec::new(), 0.25, width);
    while left > 0.0 {
        let length = next.min(longest);
        // The last element takes a rest that is shorter than half of it.
        if left < 1.5 * length {
            out.push(left);
            break;
        }
        out.push(length);
        left -= length;
        next *= 2.0;
    }
    out.reverse();
    out
}

/// Lower adiabatic surface in reduced units.
struct Adiabat<'a> {
    system: Reduced<'a>,
}

impl Adiabat<'_> {
    /// Value, first and second derivative.
    fn jet(&self, x: f64) -> [f64; 3] {
        let [[v0, dv0, ddv0], [v1, dv1, ddv1]] = self.system.states(x);
        let (gap, dgap, ddgap) = (0.5 * (v0 - v1), 0.5 * (dv0 - dv1), 0.5 * (ddv0 - ddv1));
        let coupling = self.system.coupling;
        let r = rgsafemath_core::hypot_certified(gap, coupling);
        let bend = dgap * coupling / r;
        [
            0.5 * (v0 + v1) - r,
            0.5 * (dv0 + dv1) - gap * dgap / r,
            0.5 * (ddv0 + ddv1) - (bend * bend + gap * ddgap) / r,
        ]
    }

    /// Distance over which the two states mix at the barrier top.
    fn bend(&self) -> f64 {
        let [[_, dv0, _], [_, dv1, _]] = self.system.states(0.0);
        self.system.coupling / (0.5 * (dv0 - dv1)).abs()
    }

    /// Path from the turning point to the barrier top, which minimises the action.
    fn quarter_path(&self, element: &Element, lengths: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut path = Vec::with_capacity(lengths.len() * element.degree + 1);
        let mut start = 0.0;
        for h in lengths {
            for x in &element.nodes[..element.degree] {
                let t = start + 0.5 * h * (x + 1.0);
                path.push(self.system.wells[0] * rgsafemath_core::cos_certified(2.0 * PI * t));
            }
            start += h;
        }
        path.push(0.0);
        let free = path.len() - 1;

        let mut now = self.chain(element, lengths, &path, false);
        let mut shift = 0.0;
        for _ in 0..LONGEST_SEARCH {
            let n = path.len();
            let mut block = Vec::with_capacity(free * free);
            for i in 0..free {
                block.extend_from_slice(&now.hessian[i * n..i * n + free]);
                block[i * (free + 1)] += shift * now.weights[i];
            }
            let Ok(factor) = linalg::factor_spd(&block, free) else {
                shift = if shift == 0.0 { 10.0 } else { 4.0 * shift };
                continue;
            };
            let step = linalg::solve_spd(&factor, &now.gradient[..free]).map_err(SiError::Spd)?;
            let descent: f64 = step.iter().zip(&now.gradient).map(|(s, g)| s * g).sum();
            if descent.sqrt() <= TOLERANCE && shift == 0.0 {
                return Ok(path);
            }
            let largest = step.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
            let mut length = (0.1 * self.system.span() / largest).min(1.0);
            loop {
                let mut trial = path.clone();
                for (x, s) in trial.iter_mut().zip(&step) {
                    *x -= length * s;
                }
                let next = self.chain(element, lengths, &trial, false);
                // Below 1e-9 the rounding error decides the comparison.
                if descent < 1e-9 || next.action <= now.action - 1e-4 * length * descent {
                    (path, now) = (trial, next);
                    break;
                }
                length *= 0.5;
                if length < 1e-9 {
                    return Err(SiError::runtime(format!(
                        "the search for the instanton stopped at decrement {:.3e}",
                        descent.sqrt()
                    )));
                }
            }
            shift = if shift > 10.0 { 0.25 * shift } else { 0.0 };
        }
        Err(SiError::runtime(format!(
            "no instanton after {LONGEST_SEARCH} Newton steps"
        )))
    }

    /// Logarithm of the rate in units of `1 / (beta hbar)`.
    ///
    /// The unstable mode gives half of its Gaussian integral, and `k Z_R` is
    /// `2 Im Z / (beta hbar)`. The integral over the time shift is `beta hbar` times
    /// the norm of the velocity in the space of the nodes. Both factors of 2 and
    /// the period cancel.
    fn ln_rate(&self, element: &Element, lengths: &[f64], quarter: &[f64]) -> Result<f64, SiError> {
        let back = || lengths.iter().rev();
        let forth = || lengths.iter();
        let ring_lengths: Vec<f64> = forth()
            .chain(back())
            .chain(forth())
            .chain(back())
            .copied()
            .collect();
        let last = quarter.len() - 1;
        let ring: Vec<f64> = (0..4 * last)
            .map(|i| {
                let (turn, k) = (i / last, i % last);
                match turn {
                    0 => quarter[k],
                    1 => -quarter[last - k],
                    2 => -quarter[k],
                    _ => quarter[last - k],
                }
            })
            .collect();
        let chain = self.chain(element, &ring_lengths, &ring, true);
        let n = ring.len();
        let (degree, nodes) = (element.degree, element.degree + 1);

        let mut velocity = vec![0.0; n];
        let mut ln_measure = 0.0;
        let weight: f64 = element.weights[1..degree].iter().sum();
        for (e, h) in ring_lengths.iter().enumerate() {
            let node = |i: usize| (e * degree + i) % n;
            for i in 0..nodes {
                let slope: f64 = (0..nodes)
                    .map(|j| element.derivative[i * nodes + j] * ring[node(j)])
                    .sum();
                let share = if i == 0 || i == degree { 0.5 } else { 1.0 };
                velocity[node(i)] += share * 2.0 / h * slope;
            }
            let mean: f64 = (1..degree)
                .map(|i| element.weights[i] * self.jet(ring[node(i)])[2])
                .sum::<f64>()
                / weight;
            ln_measure += element.log_measure(*h, mean * h * h);
        }
        let (ln_det, negative) = linalg::bordered_primed_logabs(&chain.hessian, n, &velocity, 1)?;
        if negative != 1 {
            return Err(SiError::runtime(format!(
                "the instanton has {negative} unstable modes instead of one"
            )));
        }
        let norm = velocity.iter().map(|v| v * v).sum::<f64>().sqrt();
        Ok(ln_measure - chain.action
            + 0.5 * ((n - 1) as f64 * rgsafemath_core::ln_certified(2.0 * PI) - ln_det)
            + rgsafemath_core::ln_certified(norm))
    }

    /// Action of a chain of elements with its derivatives, closed or open.
    fn chain(&self, element: &Element, lengths: &[f64], path: &[f64], closed: bool) -> Chain {
        let n = path.len();
        let nodes = element.degree + 1;
        debug_assert_eq!(n, lengths.len() * element.degree + usize::from(!closed));
        let mut out = Chain {
            action: 0.0,
            gradient: vec![0.0; n],
            hessian: vec![0.0; n * n],
            weights: vec![0.0; n],
        };
        for (e, h) in lengths.iter().enumerate() {
            let node = |i: usize| (e * element.degree + i) % n;
            for i in 0..nodes {
                let a = node(i);
                out.weights[a] += 0.5 * h * element.weights[i];
                let mut force = 0.0;
                for j in 0..nodes {
                    let spring = 2.0 / h * element.stiffness[i * nodes + j];
                    force += spring * path[node(j)];
                    out.hessian[a * n + node(j)] += spring;
                }
                out.action += 0.5 * path[a] * force;
                out.gradient[a] += force;
            }
        }
        for (a, (&x, w)) in path.iter().zip(&out.weights).enumerate() {
            let [v, dv, ddv] = self.jet(x);
            out.action += w * v;
            out.gradient[a] += w * dv;
            out.hessian[a * (n + 1)] += w * ddv;
        }
        out
    }
}

struct Chain {
    action: f64,
    gradient: Vec<f64>,
    /// Row-major.
    hessian: Vec<f64>,
    /// Imaginary time that belongs to every node.
    weights: Vec<f64>,
}
