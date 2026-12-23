//! Gaussians in a box against closed forms and a product rule.

use super::super::boundary::{BoxMoments, BoxedQuadratic, End};
use super::super::nested::Rules;
use super::super::{Refusal, PI};
use super::assert_close;
use crate::linalg;
use crate::quad::gauss_legendre_rule;

const FREE: f64 = f64::INFINITY;

fn moments(form: &BoxedQuadratic) -> BoxMoments {
    form.moments(&Rules::new().unwrap()).unwrap()
}

fn inverse(matrix: &[f64], n: usize) -> Vec<f64> {
    linalg::solve_columns(matrix, n, &linalg::eye(n), n).unwrap()
}

/// Precision of four vertices in the pattern of the ring. `opposite` couples the two
/// flux vertices, which the ring leaves uncoupled.
fn ring_precision(opposite: f64) -> Vec<f64> {
    vec![
        4.0, -1.2, opposite, -0.9, //
        -1.2, 3.0, -1.0, -0.6, //
        opposite, -1.0, 3.5, -1.1, //
        -0.9, -0.6, -1.1, 3.0,
    ]
}

/// Boxes with the origin inside, on a side to which `Q` pushes, and without it.
fn ring_cases(opposite: f64) -> Vec<BoxedQuadratic> {
    let form = |gradient: [f64; 4], low: [f64; 4], high: [f64; 4]| BoxedQuadratic {
        precision: ring_precision(opposite),
        gradient: gradient.to_vec(),
        low: low.to_vec(),
        high: high.to_vec(),
    };
    let inside = ([-0.3, -FREE, -0.3, -0.3], [0.3, 0.3, 0.3, FREE]);
    let outside = ([0.5, -FREE, -1.5, 0.7], [1.5, -0.4, -0.2, FREE]);
    vec![
        form([0.2, -1.5, -0.1, 2.0], inside.0, inside.1),
        form([3.0, -8.0, -2.0, 0.5], inside.0, inside.1),
        form([0.4, -0.3, 0.9, 0.1], outside.0, outside.1),
    ]
}

/// `ln Z`, mean and covariance from a product of composite Gauss--Legendre rules over
/// ten standard deviations around the minimum.
fn product_rule(form: &BoxedQuadratic) -> BoxMoments {
    let n = form.len();
    let rule = gauss_legendre_rule(16).unwrap();
    let centre = form.minimum().unwrap().position;
    let spread = inverse(&form.precision, n);
    let axes: Vec<Vec<(f64, f64)>> = (0..n)
        .map(|i| {
            let reach = 10.0 * spread[i * (n + 1)].sqrt();
            let low = form.low[i].max(centre[i] - reach);
            let half = 0.125 * (form.high[i].min(centre[i] + reach) - low);
            (0..4)
                .flat_map(|panel| {
                    let nodes = rule.nodes.iter().zip(&rule.weights);
                    let middle = low + (2 * panel + 1) as f64 * half;
                    nodes.map(move |(x, w)| (middle + half * x, half * w))
                })
                .collect()
        })
        .collect();

    /// Sum over the variables from `level` on, with `1`, `u` and `u u^T`.
    fn visit(
        form: &BoxedQuadratic,
        axes: &[Vec<(f64, f64)>],
        u: &mut Vec<f64>,
        weight: f64,
        out: &mut [f64; 21],
    ) {
        let (n, level) = (axes.len(), u.len());
        if level == n {
            out[0] += weight;
            for i in 0..n {
                out[1 + i] += weight * u[i];
                for j in 0..n {
                    out[5 + i * n + j] += weight * u[i] * u[j];
                }
            }
            return;
        }
        let row = &form.precision[level * n..];
        let pull = form.gradient[level] + u.iter().zip(row).map(|(x, a)| x * a).sum::<f64>();
        for &(x, w) in &axes[level] {
            let exponent = (pull + 0.5 * row[level] * x) * x;
            u.push(x);
            visit(form, axes, u, weight * w * (-exponent).exp(), out);
            u.pop();
        }
    }
    let mut sums = [0.0; 21];
    visit(form, &axes, &mut Vec::new(), 1.0, &mut sums);
    let mean: Vec<f64> = (0..n).map(|i| sums[1 + i] / sums[0]).collect();
    let covariance = (0..n * n)
        .map(|k| sums[5 + k] / sums[0] - mean[k / n] * mean[k % n])
        .collect();
    BoxMoments {
        ln_value: sums[0].ln(),
        mean,
        covariance,
    }
}

/// `ln int_a^b exp(-g u - u^2/2) du` and the mean and variance of `u`.
fn one_variable(g: f64, a: f64, b: f64) -> [f64; 3] {
    let (x, y) = ((a + g) / 2.0_f64.sqrt(), (b + g) / 2.0_f64.sqrt());
    let area = if x >= 0.0 {
        libm::erfc(x) - libm::erfc(y)
    } else if y <= 0.0 {
        libm::erfc(-y) - libm::erfc(-x)
    } else {
        2.0 - libm::erfc(-x) - libm::erfc(y)
    };
    let ln_value = 0.5 * g * g + 0.5 * (0.5 * PI).ln() + area.ln();
    let end = |u: f64| {
        if u.is_finite() {
            (-(g + 0.5 * u) * u - ln_value).exp()
        } else {
            0.0
        }
    };
    let far = if b.is_finite() { (b + g) * end(b) } else { 0.0 };
    let mean = end(a) - end(b);
    [
        ln_value,
        mean - g,
        1.0 + (a + g) * end(a) - far - mean * mean,
    ]
}

/// `exp(-x^2) int_0^x exp(t^2) dt` from its power series.
fn dawson(x: f64) -> f64 {
    let (mut term, mut sum) = (x, x);
    for k in 1..80 {
        term *= -2.0 * x * x / (2 * k + 1) as f64;
        sum += term;
    }
    sum
}

#[test]
fn one_bounded_variable_is_an_error_function() {
    for scale in [1e-6, 1.0, 1e6] {
        for g in [-20.0, -3.0, -1e-3, 0.0, 1e-3, 0.7, 3.0, 20.0] {
            for low in [-1.0, 0.0, 1.0] {
                for width in [0.4, 1.9, 2.1, 9.0, 60.0, FREE] {
                    let found = moments(&BoxedQuadratic {
                        precision: vec![scale * scale],
                        gradient: vec![scale * g],
                        low: vec![low / scale],
                        high: vec![(low + width) / scale],
                    });
                    let expected = one_variable(g, low, low + width);
                    let what = format!("g {g}, box {low} + {width}, scale {scale:e}");
                    let ln_scale = scale.ln();
                    assert_close(found.ln_value + ln_scale, expected[0], 1e-12, &what);
                    assert_close(scale * found.mean[0], expected[1], 1e-10, &what);
                    let variance = scale * scale * found.covariance[0];
                    assert_close(variance, expected[2], 1e-9, &what);
                }
            }
        }
    }
}

/// Orthant probability and moments of two variables with unit variance.
#[test]
fn orthant_of_two_variables() {
    for rho in [-0.95_f64, -0.5, 0.0, 0.3, 0.9] {
        let root = (1.0 - rho * rho).sqrt();
        let probability = 0.25 + rho.asin() / (2.0 * PI);
        let found = moments(&BoxedQuadratic {
            precision: inverse(&[1.0, rho, rho, 1.0], 2),
            gradient: vec![0.0; 2],
            low: vec![0.0; 2],
            high: vec![FREE; 2],
        });
        let what = format!("correlation {rho}");
        let share = 1.0 / (2.0 * PI * probability);
        let mean = 0.5 * (1.0 + rho) / (2.0 * PI).sqrt() / probability;
        assert_close(found.ln_value, (root / share).ln(), 1e-12, &what);
        for i in 0..2 {
            assert_close(found.mean[i], mean, 1e-12, &what);
            let variance = 1.0 + rho * root * share - mean * mean;
            assert_close(found.covariance[3 * i], variance, 1e-11, &what);
        }
        let product = rho + root * share - mean * mean;
        assert_close(found.covariance[1], product, 1e-11, &what);
    }
}

/// Orthant probability of three variables with unit variance. The mean of a variable is a
/// sum over the probabilities on the three faces.
#[test]
fn orthant_of_three_variables() {
    let rho = [[1.0, 0.3, -0.4], [0.3, 1.0, 0.5], [-0.4, 0.5, 1.0_f64]];
    let found = moments(&BoxedQuadratic {
        precision: inverse(&rho.concat(), 3),
        gradient: vec![0.0; 3],
        low: vec![0.0; 3],
        high: vec![FREE; 3],
    });
    let determinant: f64 = 1.0 + 2.0 * 0.3 * 0.5 * -0.4 - 0.09 - 0.25 - 0.16;
    let probability = 0.125 + (0.3_f64.asin() + 0.5_f64.asin() - 0.4_f64.asin()) / (4.0 * PI);
    let expected = ((2.0 * PI).powi(3) * determinant).sqrt() * probability;
    assert_close(found.ln_value, expected.ln(), 1e-12, "ln Z");
    let face = |j: usize| {
        let (k, l) = ((j + 1) % 3, (j + 2) % 3);
        let rest = (1.0 - rho[k][j].powi(2)) * (1.0 - rho[l][j].powi(2));
        0.25 + ((rho[k][l] - rho[k][j] * rho[l][j]) / rest.sqrt()).asin() / (2.0 * PI)
    };
    for i in 0..3 {
        let sum: f64 = (0..3).map(|j| rho[i][j] * face(j)).sum();
        let mean = sum / (2.0 * PI).sqrt() / probability;
        assert_close(found.mean[i], mean, 1e-12, "mean");
    }
}

#[test]
fn four_vertices_match_a_product_rule() {
    for opposite in [0.0, 0.7] {
        for form in ring_cases(opposite) {
            let (found, expected) = (moments(&form), product_rule(&form));
            let what = format!("{form:?}");
            assert_close(found.ln_value, expected.ln_value, 1e-11, &what);
            for (a, b) in found.mean.iter().zip(&expected.mean) {
                assert_close(*a, *b, 1e-10, &what);
            }
            for (a, b) in found.covariance.iter().zip(&expected.covariance) {
                assert_close(*a, *b, 1e-10, &what);
            }
        }
    }
}

#[test]
fn four_vertices_without_bounds_are_a_gaussian() {
    let precision = ring_precision(0.0);
    let gradient = vec![3.0, -8.0, -2.0, 0.5];
    let covariance = inverse(&precision, 4);
    let found = moments(&BoxedQuadratic {
        precision: precision.clone(),
        gradient: gradient.clone(),
        low: vec![-FREE; 4],
        high: vec![FREE; 4],
    });
    let mean: Vec<f64> = covariance
        .chunks(4)
        .map(|row| -row.iter().zip(&gradient).map(|(c, g)| c * g).sum::<f64>())
        .collect();
    let depth: f64 = mean.iter().zip(&gradient).map(|(m, g)| -0.5 * m * g).sum();
    let ln_det = linalg::factor_spd(&precision, 4).unwrap().log_det();
    let expected = depth + 2.0 * (2.0 * PI).ln() - 0.5 * ln_det;
    assert_close(found.ln_value, expected, 1e-13, "ln Z");
    for i in 0..4 {
        assert_close(found.mean[i], mean[i], 1e-13, "mean");
    }
    for (a, b) in found.covariance.iter().zip(&covariance) {
        assert_close(*a, *b, 1e-13, "covariance");
    }
}

/// `Q = g u - a u^2 / 2` rises from the bound to a barrier at `u = g/a`. What counts is
/// the integral up to the barrier over the integrand at the barrier.
#[test]
fn a_barrier_ends_the_range_of_a_held_vertex() {
    for g in [1e-2, 0.3, 1.0, 2.0, 2.8_f64] {
        let area = 2.0_f64.sqrt() * dawson(g / 2.0_f64.sqrt()) - g * (-0.5 * g * g).exp();
        for side in [1.0, -1.0] {
            let half_line = if side > 0.0 {
                (0.0, FREE)
            } else {
                (-FREE, 0.0)
            };
            let alone = BoxedQuadratic {
                precision: vec![-1.0],
                gradient: vec![side * g],
                low: vec![half_line.0],
                high: vec![half_line.1],
            };
            // The free partner leaves the curvature 1.25 - 1.5^2 = -1.
            let coupled = BoxedQuadratic {
                precision: vec![1.25, 1.5, 1.5, 1.0],
                gradient: vec![side * g, 0.0],
                low: vec![half_line.0, -FREE],
                high: vec![half_line.1, FREE],
            };
            let what = format!("slope {}", side * g);
            assert_close(moments(&alone).ln_value, area.ln(), 1e-8, &what);
            let expected = area.ln() + 0.5 * (2.0 * PI).ln();
            assert_close(moments(&coupled).ln_value, expected, 1e-8, &what);
        }
    }
}

/// An interval of an electronic flux is integrated as a whole, also over a maximum of
/// the action.
#[test]
fn an_interval_may_hold_a_maximum() {
    let (coupling, end) = (0.8, 1.5_f64);
    let found = moments(&BoxedQuadratic {
        precision: vec![-1.0, coupling, coupling, 2.0],
        gradient: vec![0.0; 2],
        low: vec![-end, -FREE],
        high: vec![end, FREE],
    });
    let a = 1.0 + 0.5 * coupling * coupling;
    let edge = (0.5 * a * end * end).exp();
    let area = 2.0 * edge * (2.0 / a).sqrt() * dawson(end * (0.5 * a).sqrt());
    let square = (2.0 * end * edge / area - 1.0) / a;
    let follow = -0.5 * coupling;
    assert_close(found.ln_value, (area * PI.sqrt()).ln(), 1e-12, "ln Z");
    for (value, expected) in [
        (found.mean[0], 0.0),
        (found.mean[1], 0.0),
        (found.covariance[0], square),
        (found.covariance[1], follow * square),
        (found.covariance[3], 0.5 + follow * follow * square),
    ] {
        assert_close(value, expected, 1e-12, "moment");
    }
}

#[test]
fn no_value_when_a_free_vertex_has_no_minimum() {
    let form = BoxedQuadratic {
        precision: vec![-1.0],
        gradient: vec![0.0],
        low: vec![-FREE],
        high: vec![FREE],
    };
    assert!(form.minimum().is_none());
    let found = form.moments(&Rules::new().unwrap());
    assert_eq!(found.unwrap_err(), Refusal::Unstable);
}

/// The slope at the minimum vanishes, or it points out of the box at a held variable.
#[test]
fn the_minimum_is_stationary_or_held() {
    for form in ring_cases(0.0).into_iter().chain(ring_cases(0.7)) {
        let found = form.minimum().unwrap();
        for i in 0..4 {
            let u = &found.position;
            let row = &form.precision[4 * i..4 * i + 4];
            let slope = form.gradient[i] + row.iter().zip(u).map(|(a, x)| a * x).sum::<f64>();
            match found.held[i] {
                None => {
                    assert!(form.low[i] <= u[i] && u[i] <= form.high[i]);
                    assert_close(slope, 0.0, 1e-13, "slope");
                }
                Some(End::Low) => assert!(u[i] == form.low[i] && slope >= 0.0),
                Some(End::High) => assert!(u[i] == form.high[i] && slope <= 0.0),
            }
        }
    }
}
