//! Certified Gauss--Legendre, Gauss--Lobatto--Legendre, and Gauss--Jacobi
//! quadrature rules and hierarchical Lobatto shape functions.
//!
//! When built with `--features gjp-native`, every Gauss--Legendre,
//! Gauss--Lobatto--Legendre, and Gauss--Jacobi rule dispatches directly to the
//! compiled Fortran 2018 `GaussJacobiQuad` C ABI (`libgjp_cinterp`) via
//! `gauss_jacobi_quad::{gauss_jacobi, gauss_lobatto}`. Without `gjp-native`,
//! this module provides compensated pure-Rust Newton-refined rules verified
//! with `rgsafemath_core::exact_sum_f64`.

use rgsafemath_core::exact_sum_f64;

use crate::error::SiError;

const PI: f64 = std::f64::consts::PI;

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

/// Evaluate `P_n'(x)` and `P_n''(x)` for interior Gauss--Lobatto Newton refinement.
#[cfg(not(feature = "gjp-native"))]
fn legendre_deriv12(n: usize, x: f64) -> (f64, f64) {
    let (p, dp) = legendre_p_and_deriv(n, x);
    let nf = n as f64;
    let d2p = (2.0 * x * dp - nf * (nf + 1.0) * p) / (1.0 - x * x);
    (dp, d2p)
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

/// Barycentric weights `w_j = 1 / prod_{k != j} (x_j - x_k)` of distinct nodes,
/// up to the common factor that the second barycentric formula divides out.
///
/// The differences are scaled by the capacity of the interval, so the products
/// stay near one for any order that is used here. See Berrut and Trefethen,
/// SIAM Review 46, 501 (2004), doi:10.1137/S0036144502417715.
pub fn barycentric_weights(nodes: &[f64]) -> Result<Vec<f64>, SiError> {
    if nodes.is_empty() || nodes.iter().any(|x| !x.is_finite()) {
        return Err(SiError::value("interpolation needs finite nodes"));
    }
    let (low, high) = nodes
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &x| {
            (low.min(x), high.max(x))
        });
    let scale = if nodes.len() == 1 {
        1.0
    } else {
        4.0 / (high - low)
    };
    nodes
        .iter()
        .enumerate()
        .map(|(j, &xj)| {
            let product: f64 = nodes
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != j)
                .map(|(_, &xk)| scale * (xj - xk))
                .product();
            if product.is_finite() && product != 0.0 {
                Ok(product.recip())
            } else {
                Err(SiError::value("interpolation nodes must be distinct"))
            }
        })
        .collect()
}

/// Values at `at` of the Lagrange cardinal polynomials of `nodes`.
///
/// `weights` are the [`barycentric_weights`] of the same nodes. The returned
/// coefficients sum to one, and `sum_j c_j f(x_j)` is the interpolating
/// polynomial of `f` at `at`.
pub fn lagrange_cardinals(nodes: &[f64], weights: &[f64], at: f64) -> Vec<f64> {
    if let Some(hit) = nodes.iter().position(|&x| x == at) {
        let mut cardinals = vec![0.0; nodes.len()];
        cardinals[hit] = 1.0;
        return cardinals;
    }
    let mut cardinals: Vec<f64> = nodes
        .iter()
        .zip(weights)
        .map(|(&x, &w)| w / (at - x))
        .collect();
    let sum = exact_sum_f64(&cardinals);
    for value in &mut cardinals {
        *value /= sum;
    }
    cardinals
}

/// Gauss--Legendre quadrature rule of order `n >= 1` on `[-1, 1]`.
pub fn gauss_legendre_rule(n: usize) -> Result<QuadratureRule, SiError> {
    if n == 0 {
        return Err(SiError::value("Gauss-Legendre order must be positive"));
    }
    #[cfg(feature = "gjp-native")]
    {
        let (nodes, weights) =
            gauss_jacobi_quad::gauss_jacobi(n, 0.0, 0.0, gauss_jacobi_quad::Method::Auto)
                .map_err(|e| SiError::runtime(format!("GaussJacobiQuad gauss_jacobi: {e}")))?;
        return validate_rule(nodes, weights, n, 2.0, n >= 2);
    }
    #[cfg(not(feature = "gjp-native"))]
    {
        gauss_legendre_pure_rust(n)
    }
}

/// Gauss--Lobatto--Legendre quadrature rule of order `n >= 2` on `[-1, 1]`.
///
/// Endpoints are `-1.0` and `+1.0`; exact for polynomials of degree `<= 2*n - 3`.
pub fn gauss_lobatto_rule(n: usize) -> Result<QuadratureRule, SiError> {
    if n < 2 {
        return Err(SiError::value("Gauss-Lobatto order must be at least 2"));
    }
    #[cfg(feature = "gjp-native")]
    {
        let (nodes, weights) = gauss_jacobi_quad::gauss_lobatto(n, gauss_jacobi_quad::Method::Auto)
            .map_err(|e| SiError::runtime(format!("GaussJacobiQuad gauss_lobatto: {e}")))?;
        return validate_rule(nodes, weights, n, 2.0, n >= 3);
    }
    #[cfg(not(feature = "gjp-native"))]
    {
        gauss_lobatto_pure_rust(n)
    }
}

/// Gauss--Jacobi quadrature rule of order `n >= 1` with `alpha > -1, beta > -1` on `[-1, 1]`.
pub fn gauss_jacobi_rule(n: usize, alpha: f64, beta: f64) -> Result<QuadratureRule, SiError> {
    if n == 0 {
        return Err(SiError::value("Gauss-Jacobi order must be positive"));
    }
    if !(alpha.is_finite() && beta.is_finite() && alpha > -1.0 && beta > -1.0) {
        return Err(SiError::value(
            "Gauss-Jacobi parameters must satisfy alpha > -1 and beta > -1",
        ));
    }
    #[cfg(feature = "gjp-native")]
    {
        let (nodes, weights) =
            gauss_jacobi_quad::gauss_jacobi(n, alpha, beta, gauss_jacobi_quad::Method::Auto)
                .map_err(|e| SiError::runtime(format!("GaussJacobiQuad gauss_jacobi: {e}")))?;
        let mu0 = jacobi_zero_moment(alpha, beta)?;
        return validate_rule(nodes, weights, n, mu0, false);
    }
    #[cfg(not(feature = "gjp-native"))]
    {
        if alpha == 0.0 && beta == 0.0 {
            return gauss_legendre_pure_rust(n);
        }
        gauss_jacobi_golub_welsch(n, alpha, beta)
    }
}

fn jacobi_zero_moment(alpha: f64, beta: f64) -> Result<f64, SiError> {
    let ab = alpha + beta;
    let log_mu0 =
        (ab + 1.0) * std::f64::consts::LN_2 + libm::lgamma(alpha + 1.0) + libm::lgamma(beta + 1.0)
            - libm::lgamma(ab + 2.0);
    let mu0 = log_mu0.exp();
    if !(mu0.is_finite() && mu0 > 0.0) {
        return Err(SiError::runtime(format!(
            "Gauss-Jacobi zero moment overflowed or vanished for alpha={alpha}, beta={beta}"
        )));
    }
    Ok(mu0)
}

fn validate_rule(
    nodes: Vec<f64>,
    weights: Vec<f64>,
    expected_n: usize,
    expected_sum: f64,
    check_symmetric_moments: bool,
) -> Result<QuadratureRule, SiError> {
    if nodes.len() != expected_n || weights.len() != expected_n || nodes.is_empty() {
        return Err(SiError::runtime(format!(
            "invalid quadrature rule length: got ({}, {}), expected {expected_n}",
            nodes.len(),
            weights.len()
        )));
    }
    if nodes
        .iter()
        .any(|x| !x.is_finite() || *x < -1.0 - 1e-13 || *x > 1.0 + 1e-13)
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(SiError::runtime(
            "non-finite, out-of-range, or non-positive quadrature node/weight",
        ));
    }
    if nodes.windows(2).any(|w| w[1] <= w[0]) {
        return Err(SiError::runtime(
            "quadrature nodes are not strictly increasing",
        ));
    }
    let w_sum = exact_sum_f64(&weights);
    if (w_sum - expected_sum).abs() > 1e-12 * expected_sum.abs().max(1.0) {
        return Err(SiError::runtime(format!(
            "quadrature weight sum mismatch: got {w_sum:.16e}, expected {expected_sum:.16e}"
        )));
    }
    if check_symmetric_moments {
        let m1_terms: Vec<f64> = nodes.iter().zip(&weights).map(|(x, w)| w * x).collect();
        let m1 = exact_sum_f64(&m1_terms);
        if m1.abs() > 1e-11 {
            return Err(SiError::runtime(format!(
                "quadrature first moment mismatch: got {m1:.16e}, expected 0"
            )));
        }
        let m2_terms: Vec<f64> = nodes.iter().zip(&weights).map(|(x, w)| w * x * x).collect();
        let m2 = exact_sum_f64(&m2_terms);
        let expected_m2 = 2.0 / 3.0;
        if (m2 - expected_m2).abs() > 1e-11 {
            return Err(SiError::runtime(format!(
                "quadrature second moment mismatch: got {m2:.16e}, expected {expected_m2:.16e}"
            )));
        }
    }
    Ok(QuadratureRule { nodes, weights })
}

#[cfg(not(feature = "gjp-native"))]
fn gauss_legendre_pure_rust(n: usize) -> Result<QuadratureRule, SiError> {
    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let m = n.div_ceil(2);
    let nf = n as f64;
    for i in 0..m {
        // Tricomi asymptotic initial guess (accurate to O(n^-4)).
        let theta = PI * (i as f64 + 0.75) / (nf + 0.5);
        let mut x = -(1.0
            - (nf - 1.0) / (8.0 * nf * nf * nf)
            - (39.0 - 28.0 / (theta.sin() * theta.sin())) / (384.0 * nf.powi(4)))
            * theta.cos();
        if i == m - 1 && n % 2 == 1 {
            x = 0.0;
        }
        for _ in 0..16 {
            let (p, dp) = legendre_p_and_deriv(n, x);
            let dx = p / dp;
            x -= dx;
            if dx.abs() <= 4.0 * f64::EPSILON * (1.0 + x.abs()) {
                break;
            }
        }
        let (_, dp) = legendre_p_and_deriv(n, x);
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[i] = x;
        weights[i] = w;
        nodes[n - 1 - i] = -x;
        weights[n - 1 - i] = w;
    }
    if n % 2 == 1 {
        nodes[m - 1] = 0.0;
    }
    validate_rule(nodes, weights, n, 2.0, n >= 2)
}

#[cfg(not(feature = "gjp-native"))]
fn gauss_lobatto_pure_rust(n: usize) -> Result<QuadratureRule, SiError> {
    let deg = n - 1;
    let nf = deg as f64;
    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let w_end = 2.0 / (nf * (nf + 1.0));
    nodes[0] = -1.0;
    weights[0] = w_end;
    nodes[n - 1] = 1.0;
    weights[n - 1] = w_end;
    let m = n / 2;
    for i in 1..m {
        // Chebyshev-Lobatto initial guess for interior roots of P'_{n-1}(x).
        let mut x = -(PI * (i as f64) / nf).cos();
        for _ in 0..24 {
            let (dp, d2p) = legendre_deriv12(deg, x);
            let dx = dp / d2p;
            x -= dx;
            if dx.abs() <= 4.0 * f64::EPSILON * (1.0 + x.abs()) {
                break;
            }
        }
        let (p, _) = legendre_p_and_deriv(deg, x);
        let w = 2.0 / (nf * (nf + 1.0) * p * p);
        nodes[i] = x;
        weights[i] = w;
        nodes[n - 1 - i] = -x;
        weights[n - 1 - i] = w;
    }
    if n % 2 == 1 {
        let mid = n / 2;
        nodes[mid] = 0.0;
        let (p0, _) = legendre_p_and_deriv(deg, 0.0);
        weights[mid] = 2.0 / (nf * (nf + 1.0) * p0 * p0);
    }
    validate_rule(nodes, weights, n, 2.0, n >= 3)
}

#[cfg(not(feature = "gjp-native"))]
fn gauss_jacobi_golub_welsch(n: usize, alpha: f64, beta: f64) -> Result<QuadratureRule, SiError> {
    let ab = alpha + beta;
    let mu0 = jacobi_zero_moment(alpha, beta)?;
    if n == 1 {
        return validate_rule(vec![(beta - alpha) / (ab + 2.0)], vec![mu0], 1, mu0, false);
    }
    let mut jmat = vec![0.0_f64; n * n];
    for k in 0..n {
        let diag = if k == 0 {
            // Removable singularity at alpha + beta == 0: exact limit is (beta - alpha) / (alpha + beta + 2).
            (beta - alpha) / (ab + 2.0)
        } else {
            let kf = k as f64;
            let denom = (2.0 * kf + ab) * (2.0 * kf + ab + 2.0);
            (beta * beta - alpha * alpha) / denom
        };
        jmat[k * n + k] = diag;
        if k + 1 < n {
            let off_sq = if k == 0 {
                // Removable singularity at alpha + beta == -1 (e.g. Chebyshev 1st kind alpha=beta=-0.5):
                // cancelling the (1 + alpha + beta) factor gives 4(1+alpha)(1+beta) / ((2+ab)^2 (3+ab)).
                4.0 * (1.0 + alpha) * (1.0 + beta) / ((2.0 + ab).powi(2) * (3.0 + ab))
            } else {
                let kp = (k + 1) as f64;
                let num = 4.0 * kp * (kp + alpha) * (kp + beta) * (kp + ab);
                let den = (2.0 * kp + ab).powi(2) * ((2.0 * kp + ab).powi(2) - 1.0);
                num / den
            };
            let off = off_sq.sqrt();
            jmat[k * n + (k + 1)] = off;
            jmat[(k + 1) * n + k] = off;
        }
    }
    let (nodes, vecs) = crate::linalg::eigh(&jmat, n)?;
    let mut weights = Vec::with_capacity(n);
    for v0 in &vecs[..n] {
        weights.push(mu0 * v0 * v0);
    }
    validate_rule(nodes, weights, n, mu0, false)
}

#[cfg(test)]
mod tests {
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
                let cardinals = lagrange_cardinals(&nodes, &weights, at);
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
                lagrange_cardinals(&nodes, &weights, nodes[degree])[degree],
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
        // Large alpha, beta: pure-Rust exp2(alpha+beta+1) would overflow without log-space mu0.
        #[cfg(not(feature = "gjp-native"))]
        {
            let large = gauss_jacobi_rule(4, 512.0, 512.0).expect("large alpha=beta=512");
            assert!(large.weights.iter().all(|w| w.is_finite() && *w > 0.0));
        }
    }
}
