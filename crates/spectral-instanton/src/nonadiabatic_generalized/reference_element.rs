//! Gauss--Lobatto--Legendre reference element, its fluctuation measure and the
//! exponentials of its electronic propagator.

use rgsafemath_core::log_sinh_positive;

use super::PI;
use crate::error::SiError;
use crate::linalg;
use crate::quad::{
    barycentric_weights, gauss_legendre_rule, gauss_lobatto_rule, lagrange_cardinals,
    legendre_p_and_deriv, QuadratureRule,
};

/// Reference element on `[-1, 1]` with nodal polynomials of one degree.
#[derive(Debug, Clone)]
pub(super) struct Element {
    pub(super) degree: usize,
    pub(super) nodes: Vec<f64>,
    pub(super) weights: Vec<f64>,
    /// Row-major derivative matrix, `derivative[i * (degree + 1) + j] = l_j'(x_i)`.
    pub(super) derivative: Vec<f64>,
    /// Row-major stiffness `sum_k w_k l_i'(x_k) l_j'(x_k)`.
    pub(super) stiffness: Vec<f64>,
    /// Exponentials of the electronic propagator in the order of the path.
    pub(super) factors: Vec<Factor>,
    /// Eigenvalues of the interior stiffness with respect to the interior weights.
    bubbles: Vec<f64>,
    /// `ln det` of the interior weights.
    log_bubble_weight: f64,
}

/// One exponential of the electronic propagator, of a mean of the potential matrix over
/// a part of the element.
#[derive(Debug, Clone)]
pub(super) struct Factor {
    /// Part of the length of the element.
    pub(super) share: f64,
    /// Weights of the potentials at the nodes. Their sum is 1.
    pub(super) weights: Vec<f64>,
}

impl Element {
    /// Degree 1 has the end points as its only nodes and gives the primitive ring
    /// polymer.
    pub(super) fn new(degree: usize) -> Result<Self, SiError> {
        if degree == 0 {
            return Err(SiError::value("an element needs a degree of at least 1"));
        }
        let n = degree + 1;
        let QuadratureRule { nodes, weights } = gauss_lobatto_rule(n)?;
        let legendre: Vec<f64> = nodes
            .iter()
            .map(|&x| legendre_p_and_deriv(degree, x).0)
            .collect();
        let end = 0.25 * (degree * n) as f64;
        let mut derivative = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                derivative[i * n + j] = if i != j {
                    legendre[i] / (legendre[j] * (nodes[i] - nodes[j]))
                } else if i == 0 {
                    -end
                } else if i == degree {
                    end
                } else {
                    0.0
                };
            }
        }
        let mut stiffness = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                stiffness[i * n + j] = (0..n)
                    .map(|k| weights[k] * derivative[k * n + i] * derivative[k * n + j])
                    .sum();
            }
        }
        let inner = degree - 1;
        let mut scaled = vec![0.0; inner * inner];
        for i in 0..inner {
            for j in 0..inner {
                scaled[i * inner + j] =
                    stiffness[(i + 1) * n + j + 1] / (weights[i + 1] * weights[j + 1]).sqrt();
            }
        }
        let bubbles = if inner == 0 {
            Vec::new()
        } else {
            linalg::eigvalsh_values(&scaled, inner)?
        };
        let log_bubble_weight = weights[1..degree]
            .iter()
            .map(|w| rgsafemath_core::ln_certified(*w))
            .sum();
        let factors = electronic_factors(&nodes)?;
        Ok(Self {
            degree,
            nodes,
            weights,
            derivative,
            stiffness,
            factors,
            bubbles,
            log_bubble_weight,
        })
    }

    /// Logarithm of the measure of one element with `m = hbar = 1`.
    ///
    /// The interior nodes of a free element of length `h` integrate to the free
    /// propagator. For a potential, their finite number leaves a determinant that
    /// differs from the continuum. The ratio is removed for the mean curvature `W` of
    /// the element, with `z^2 = W h^2`:
    /// ```text
    /// ln M = -ln(2 pi h)/2 - (n_b/2) ln(2 pi) + ln det(H_free + W M_b)/2 - ln(sinh(z)/z)/2.
    /// ```
    /// It is real for `z^2 > -pi^2`. The mesh is refined long before that limit.
    pub(super) fn log_measure(&self, length: f64, z2: f64) -> f64 {
        let bubbles: f64 = self
            .bubbles
            .iter()
            .map(|l| rgsafemath_core::ln_certified(l + 0.25 * z2))
            .sum();
        let count = self.bubbles.len() as f64;
        0.5 * (bubbles + self.log_bubble_weight
            - count * rgsafemath_core::ln_certified(PI * length)
            - rgsafemath_core::ln_certified(2.0 * PI * length)
            - if count > 0.0 { log_sinhc(z2) } else { 0.0 })
    }
}

/// Exponentials whose product is the time-ordered propagator of an element with the
/// potential matrix `V(t) = sum_k l_k(t) V_k`.
///
/// An element of degree `p` is divided into `p` intervals of equal length. With the
/// centre `c` and the length `s` of an interval and
/// ```text
/// M_0 = int V(t) dt / s,   M_1 = int (t - c) V(t) dt / s^2,
/// ```
/// its propagator is `exp(-s (M_0 - 4 M_1) / 2) exp(-s (M_0 + 4 M_1) / 2)`, the
/// commutator-free Magnus rule of fourth order (Blanes and Moan, Appl. Numer. Math. 56,
/// 1519 (2006), doi:10.1016/j.apnum.2005.11.004). On a single diabatic state the
/// product is the exponential of the Lobatto quadrature of its potential.
///
/// An element of degree 1 has one exponential for each of its two nodes, which is the
/// primitive ring polymer.
fn electronic_factors(nodes: &[f64]) -> Result<Vec<Factor>, SiError> {
    let degree = nodes.len() - 1;
    if degree == 1 {
        let ends = [vec![1.0, 0.0], vec![0.0, 1.0]];
        return Ok(ends
            .map(|weights| Factor {
                share: 0.5,
                weights,
            })
            .into());
    }
    let barycentric = barycentric_weights(nodes)?;
    // Exact for the product of a nodal polynomial and `t`.
    let rule = gauss_legendre_rule(degree / 2 + 1)?;
    let intervals = degree as f64;
    let mut out = Vec::with_capacity(2 * degree);
    for interval in 0..degree {
        let centre = (2 * interval + 1) as f64 / intervals - 1.0;
        for side in [-1.0, 1.0] {
            let mut weights = vec![0.0; nodes.len()];
            for (y, w) in rule.nodes.iter().zip(&rule.weights) {
                let cardinals = lagrange_cardinals(nodes, &barycentric, centre + y / intervals)?;
                for (total, l) in weights.iter_mut().zip(cardinals) {
                    *total += 0.5 * w * (1.0 + 2.0 * side * y) * l;
                }
            }
            out.push(Factor {
                share: 0.5 / intervals,
                weights,
            });
        }
    }
    Ok(out)
}

/// `ln(sinh(z)/z)` as a function of `z^2`, which is negative for `ln(sin(|z|)/|z|)`.
fn log_sinhc(z2: f64) -> f64 {
    if z2.abs() < 1e-3 {
        z2 * (1.0 / 6.0 - z2 * (1.0 / 180.0 - z2 * (1.0 / 2835.0 - z2 / 37800.0)))
    } else if z2 > 0.0 {
        let z = z2.sqrt();
        log_sinh_positive(z) - rgsafemath_core::ln_certified(z)
    } else {
        let z = (-z2).sqrt();
        rgsafemath_core::ln_certified(rgsafemath_core::sin_certified(z) / z)
    }
}
