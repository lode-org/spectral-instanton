//! Gauss--Lobatto--Legendre reference element and its fluctuation measure.

use rgsafemath_core::log_sinh_positive;

use super::PI;
use crate::error::SiError;
use crate::linalg;
use crate::quad::{gauss_lobatto_rule, legendre_p_and_deriv, QuadratureRule};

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
    /// Eigenvalues of the interior stiffness with respect to the interior weights.
    bubbles: Vec<f64>,
    /// `ln det` of the interior weights.
    log_bubble_weight: f64,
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
        let log_bubble_weight = weights[1..degree].iter().map(|w| w.ln()).sum();
        Ok(Self {
            degree,
            nodes,
            weights,
            derivative,
            stiffness,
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
        let bubbles: f64 = self.bubbles.iter().map(|l| (l + 0.25 * z2).ln()).sum();
        let count = self.bubbles.len() as f64;
        0.5 * (bubbles + self.log_bubble_weight
            - count * (PI * length).ln()
            - (2.0 * PI * length).ln()
            - if count > 0.0 { log_sinhc(z2) } else { 0.0 })
    }
}

/// `ln(sinh(z)/z)` as a function of `z^2`, which is negative for `ln(sin(|z|)/|z|)`.
fn log_sinhc(z2: f64) -> f64 {
    if z2.abs() < 1e-3 {
        z2 * (1.0 / 6.0 - z2 * (1.0 / 180.0 - z2 * (1.0 / 2835.0 - z2 / 37800.0)))
    } else if z2 > 0.0 {
        let z = z2.sqrt();
        log_sinh_positive(z) - z.ln()
    } else {
        let z = (-z2).sqrt();
        (z.sin() / z).ln()
    }
}
