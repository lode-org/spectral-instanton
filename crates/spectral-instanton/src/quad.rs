//! Gauss--Legendre, Gauss--Lobatto--Legendre and Gauss--Jacobi quadrature
//! rules, barycentric interpolation and hierarchical Lobatto shape functions.
//!
//! The rules and the interpolation are those of [`gauss_jacobi_quad`]. Every
//! node and weight is a double-double value rounded once, for any order and any
//! exponents above -1. A default build uses the implementation in Rust. With
//! `--features gjp-native` the same rules come from the Fortran library
//! (`libgjp_cinterp`).

use gauss_jacobi_quad::Ends;
pub use gauss_jacobi_quad::rules::{barycentric_weights, lagrange_cardinals};

#[cfg(feature = "gjp-native")]
use gauss_jacobi_quad::gauss_jacobi_ends;
#[cfg(not(feature = "gjp-native"))]
use gauss_jacobi_quad::rules::gauss_jacobi_ends;

use crate::error::SiError;

/// Quadrature nodes and weights on `[-1, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadratureRule {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

/// Hierarchical Lobatto shape values and derivatives at one point `xi in [-1, 1]`.
///
/// Order: vertex hats `phi_0(xi) = (1 - xi)/2`, `phi_1(xi) = (1 + xi)/2`,
/// followed by integrated Legendre bubbles
/// `phi_j(xi) = (P_j(xi) - P_{j-2}(xi)) / sqrt(2 * (2*j - 1))` for `2 <= j <= degree`,
/// with `phi_j'(xi) = sqrt((2*j - 1) / 2) * P_{j-1}(xi)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LobattoShapes {
    pub values: Vec<f64>,
    pub derivatives: Vec<f64>,
}

/// Evaluate Legendre polynomial `P_n(x)` and its derivative `P_n'(x)` at `x in [-1, 1]`.
pub fn legendre_p_and_deriv(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        return (x, 1.0);
    }
    let mut p_prev = 1.0_f64;
    let mut p_curr = x;
    for k in 2..=n {
        let kf = k as f64;
        let p_next = ((2.0 * kf - 1.0) * x * p_curr - (kf - 1.0) * p_prev) / kf;
        p_prev = p_curr;
        p_curr = p_next;
    }
    let nf = n as f64;
    let deriv = if (1.0 - x * x).abs() < 1e-14 {
        let sign = if x < 0.0 && n.is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        0.5 * nf * (nf + 1.0) * sign
    } else {
        nf * (p_prev - x * p_curr) / (1.0 - x * x)
    };
    (p_curr, deriv)
}

/// Hierarchical Lobatto shape functions of polynomial `degree >= 1` at `xi in [-1, 1]`.
pub fn lobatto_shapes_at(degree: usize, xi: f64) -> Result<LobattoShapes, SiError> {
    if degree < 1 {
        return Err(SiError::value("Lobatto shape degree must be at least 1"));
    }
    if !(-1.0 - 1e-14..=1.0 + 1e-14).contains(&xi) {
        return Err(SiError::value("Lobatto coordinate xi must lie in [-1, 1]"));
    }
    let xi = xi.clamp(-1.0, 1.0);
    let mut values = Vec::with_capacity(degree + 1);
    let mut derivatives = Vec::with_capacity(degree + 1);
    values.push(0.5 * (1.0 - xi));
    values.push(0.5 * (1.0 + xi));
    derivatives.push(-0.5);
    derivatives.push(0.5);
    if degree >= 2 {
        let mut p = Vec::with_capacity(degree + 1);
        p.push(1.0_f64);
        p.push(xi);
        for k in 2..=degree {
            let kf = k as f64;
            let pk = ((2.0 * kf - 1.0) * xi * p[k - 1] - (kf - 1.0) * p[k - 2]) / kf;
            p.push(pk);
        }
        for j in 2..=degree {
            let two_j_minus_1 = (2 * j - 1) as f64;
            let scale_v = (2.0 * two_j_minus_1).sqrt();
            let scale_d = (0.5 * two_j_minus_1).sqrt();
            values.push((p[j] - p[j - 2]) / scale_v);
            derivatives.push(scale_d * p[j - 1]);
        }
    }
    Ok(LobattoShapes {
        values,
        derivatives,
    })
}

/// Gauss--Legendre quadrature rule of order `n >= 1` on `[-1, 1]`.
pub fn gauss_legendre_rule(n: usize) -> Result<QuadratureRule, SiError> {
    rule(n, 0.0, 0.0, Ends::None)
}

/// Gauss--Lobatto--Legendre quadrature rule of order `n >= 2` on `[-1, 1]`.
///
/// Endpoints are `-1.0` and `+1.0`; exact for polynomials of degree `<= 2*n - 3`.
pub fn gauss_lobatto_rule(n: usize) -> Result<QuadratureRule, SiError> {
    rule(n, 0.0, 0.0, Ends::Both)
}

/// Gauss--Jacobi quadrature rule of order `n >= 1` with `alpha > -1, beta > -1` on `[-1, 1]`.
pub fn gauss_jacobi_rule(n: usize, alpha: f64, beta: f64) -> Result<QuadratureRule, SiError> {
    rule(n, alpha, beta, Ends::None)
}

fn rule(n: usize, alpha: f64, beta: f64, ends: Ends) -> Result<QuadratureRule, SiError> {
    let rule = gauss_jacobi_ends(n, alpha, beta, ends)?;
    Ok(QuadratureRule {
        nodes: rule.nodes,
        weights: rule.weights,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn lagrange_cardinals_reproduce_polynomials_on_gauss_and_chebyshev_nodes() {
        let chebyshev: Vec<f64> = (0..=8)
            .map(|t| 0.5 * (1.0 - (PI * t as f64 / 8.0).cos()))
            .collect();
        let gauss = gauss_legendre_rule(11).unwrap().nodes;
        for nodes in [vec![0.3], chebyshev, gauss] {
            let weights = barycentric_weights(&nodes).unwrap();
            let degree = nodes.len() - 1;
            let (low, high) = (nodes[0], nodes[degree]);
            for step in 0..=20 {
                let at = low + (high - low) * f64::from(step) / 20.0;
                let cardinals = lagrange_cardinals(&nodes, &weights, at).unwrap();
                for power in 0..=degree {
                    let got: f64 = nodes
                        .iter()
                        .zip(&cardinals)
                        .map(|(x, c)| c * x.powi(power as i32))
                        .sum();
                    let exact = at.powi(power as i32);
                    assert!(
                        (got - exact).abs() < 1e-14,
                        "nodes {} power {power} at {at}: {got} against {exact}",
                        nodes.len()
                    );
                }
            }
            // A node returns its own sample without rounding.
            assert_eq!(
                lagrange_cardinals(&nodes, &weights, nodes[degree]).unwrap()[degree],
                1.0
            );
        }
        assert!(barycentric_weights(&[]).is_err());
        assert!(barycentric_weights(&[0.0, 1.0, 0.0]).is_err());
        assert!(barycentric_weights(&[0.0, f64::NAN]).is_err());
    }

    #[test]
    fn legendre_and_lobatto_rules_integrate_exact_degrees() {
        for n in [2usize, 4, 8, 16, 32] {
            let gl = gauss_legendre_rule(n).unwrap();
            assert_eq!(gl.nodes.len(), n);
            let deg = 2 * n - 1;
            let exact = 2.0 / (deg as f64);
            let got: f64 = gl
                .nodes
                .iter()
                .zip(&gl.weights)
                .map(|(x, w)| w * x.powi((deg - 1) as i32))
                .sum();
            assert!(
                (got - exact).abs() < 1e-13,
                "GL n={n} got={got} exact={exact}"
            );

            let gll = gauss_lobatto_rule(n).unwrap();
            assert_eq!(gll.nodes.len(), n);
            assert_eq!(gll.nodes[0], -1.0);
            assert_eq!(gll.nodes[n - 1], 1.0);
            let ldeg = 2 * n - 3;
            let lexact = if ldeg % 2 == 0 {
                2.0 / (ldeg as f64 + 1.0)
            } else {
                2.0 / (ldeg as f64)
            };
            let p = if ldeg % 2 == 0 { ldeg } else { ldeg - 1 };
            let lgot: f64 = gll
                .nodes
                .iter()
                .zip(&gll.weights)
                .map(|(x, w)| w * x.powi(p as i32))
                .sum();
            assert!(
                (lgot - lexact).abs() < 1e-13,
                "GLL n={n} got={lgot} exact={lexact}"
            );
        }
    }

    #[test]
    fn gauss_legendre_integrates_polynomials_below_degree_two_n() {
        for n in [1usize, 8, 12, 16, 24] {
            let rule = gauss_legendre_rule(n).unwrap();
            for power in 0..2 * n {
                let got: f64 = rule
                    .nodes
                    .iter()
                    .zip(&rule.weights)
                    .map(|(x, w)| w * x.powi(power as i32))
                    .sum();
                let exact = if power % 2 == 0 {
                    2.0 / (power as f64 + 1.0)
                } else {
                    0.0
                };
                assert!(
                    (got - exact).abs() < 1e-14,
                    "n={n} power={power}: {got} against {exact}"
                );
            }
        }
    }

    #[test]
    fn lobatto_bubbles_are_kinetically_orthonormal() {
        let p = 8;
        let gl = gauss_legendre_rule(p + 2).unwrap();
        let mut shapes = Vec::new();
        for &xi in &gl.nodes {
            shapes.push(lobatto_shapes_at(p, xi).unwrap());
        }
        // Check hat-bubble kinetic orthogonality and bubble-bubble kinetic orthonormality.
        for i in 0..=p {
            for j in 0..=p {
                let integral: f64 = gl
                    .weights
                    .iter()
                    .enumerate()
                    .map(|(q, &w)| w * shapes[q].derivatives[i] * shapes[q].derivatives[j])
                    .sum();
                let expected = if i < 2 && j < 2 {
                    if i == j {
                        0.5
                    } else {
                        -0.5
                    }
                } else if i >= 2 && j >= 2 {
                    if i == j {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                assert!(
                    (integral - expected).abs() < 1e-13,
                    "K[{i},{j}] got={integral} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn gauss_jacobi_handles_removable_singularities_and_large_params() {
        // Chebyshev first kind: alpha = beta = -0.5 (alpha + beta = -1).
        let cheb = gauss_jacobi_rule(8, -0.5, -0.5).expect("Chebyshev 1st kind");
        for (k, (&x, &w)) in cheb.nodes.iter().zip(&cheb.weights).enumerate() {
            let expected_x = -((2 * k + 1) as f64 * PI / 16.0).cos();
            assert!(
                (x - expected_x).abs() < 1e-13,
                "Cheb node {k}: got={x} exp={expected_x}"
            );
            assert!((w - PI / 8.0).abs() < 1e-13, "Cheb weight {k}: got={w}");
        }
        // Removable k=0 diagonal singularity: alpha + beta = 0, alpha != beta.
        let asym = gauss_jacobi_rule(6, 0.5, -0.5).expect("alpha=0.5, beta=-0.5");
        // Exact integral of (1-x)^0.5 (1+x)^(-0.5) * x over [-1, 1] is -pi/2.
        let int_x: f64 = asym
            .nodes
            .iter()
            .zip(&asym.weights)
            .map(|(x, w)| w * x)
            .sum();
        assert!((int_x - (-0.5 * PI)).abs() < 1e-12, "int x: got={int_x}");
        let mod_p = gauss_jacobi_rule(4, 10.0, 10.0).expect("moderate alpha=beta=10");
        assert!(mod_p.weights.iter().all(|w| w.is_finite() && *w > 0.0));
        // The factor 2^(alpha + beta + 1) of the moment is above the range of f64.
        let large = gauss_jacobi_rule(4, 512.0, 512.0).expect("large alpha=beta=512");
        assert!(large.weights.iter().all(|w| w.is_finite() && *w > 0.0));
    }

    /// The weight at a node is the moment over the sum of the squares of the
    /// orthonormal polynomials there. No term of the sum is negative, so the
    /// outer weights are as accurate as the inner ones, however small they are.
    #[test]
    fn gauss_jacobi_weights_are_christoffel_numbers() {
        for (n, a) in [(5, 0), (12, 1), (24, 10), (4, 512), (64, 512)] {
            let exponent = f64::from(a);
            let rule = gauss_jacobi_rule(n, exponent, exponent).unwrap();
            // int (1 - x^2)^a dx, the weights of the rule sum to it.
            let moment: f64 = 2.0
                * (1..=a)
                    .map(|k| f64::from(2 * k) / f64::from(2 * k + 1))
                    .product::<f64>();
            // r[k] p[k] = x p[k-1] - r[k-1] p[k-2] with p[0] = 1.
            let ratio = |k: usize| {
                let k = k as f64;
                let s = 2.0 * (k + exponent);
                (k * (k + 2.0 * exponent) / (s * s - 1.0)).sqrt()
            };
            // The derivative of a polynomial of degree n is at most n^2 times its
            // size on [-1, 1], which is what the rounding of the node adds to the
            // rounding errors of the recurrence.
            let tolerance = 4.0 * (n * n) as f64 * f64::EPSILON;
            for (x, w) in rule.nodes.iter().zip(&rule.weights) {
                let (mut before, mut value, mut sum) = (0.0, 1.0, 1.0);
                for k in 1..n {
                    let back = if k > 1 { ratio(k - 1) * before } else { 0.0 };
                    (before, value) = (value, (x * value - back) / ratio(k));
                    sum += value * value;
                }
                let relative = w * sum / moment - 1.0;
                assert!(
                    relative.abs() <= tolerance,
                    "n={n} a={a} x={x}: weight {w:e}, relative error {relative:e}"
                );
            }
        }
    }
}
