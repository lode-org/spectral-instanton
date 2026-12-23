//! Electronic propagator and fluctuation measure of one element.

use super::super::exponential::Exponential;
use super::super::mat2::{mul2x2, Mat2};
use super::super::model::Reduced;
use super::super::propagator::Propagator;
use super::super::reference_element::Element;
use super::super::{ZarotiadisDoubleHarmonic, PI};
use super::{assert_all_close, assert_close, derivative};
use crate::linalg;

/// `[a, b, d]` of `exp(-alpha [[a, Delta], [Delta, d]])` from hyperbolic functions.
fn closed_form([a, d]: [f64; 2], coupling: f64, alpha: f64) -> Vec<f64> {
    let half_gap = 0.5 * (a - d);
    let r = half_gap.hypot(coupling);
    let front = (-0.5 * alpha * (a + d)).exp();
    let (even, odd) = ((alpha * r).cosh(), (alpha * r).sinh() / r);
    [
        even - odd * half_gap,
        -odd * coupling,
        even + odd * half_gap,
    ]
    .map(|v| front * v)
    .to_vec()
}

#[test]
fn exponential_and_its_derivatives() {
    let h = 1e-3;
    for alpha in [0.02, 0.35, 1.7] {
        for coupling in [1e-3, 0.75, 3.0] {
            for [a, d] in [[1.8, 2.1], [0.4, -2.3], [-3.0, 1.5], [0.7, 0.7]] {
                let value = |[u, v, w]: [f64; 3]| closed_form([a + u, d + v], coupling, alpha + w);
                let first = |k: usize, at: [f64; 3]| {
                    derivative(h, |t| {
                        let mut at = at;
                        at[k] += t;
                        value(at)
                    })
                };
                let second = |k: usize, l: usize| {
                    derivative(h, |t| {
                        let mut at = [0.0; 3];
                        at[k] = t;
                        first(l, at)
                    })
                };
                let found = Exponential::new([a, d], coupling, alpha);
                let here = [0.0; 3];
                for (name, entry, expected, error) in [
                    ("value", found.value, value(here), 1e-13),
                    ("a", found.first[0], first(0, here), 1e-9),
                    ("d", found.first[1], first(1, here), 1e-9),
                    ("alpha", found.by_alpha[0], first(2, here), 1e-9),
                    ("a a", found.second[0], second(0, 0), 1e-7),
                    ("a d", found.second[1], second(0, 1), 1e-7),
                    ("d d", found.second[2], second(1, 1), 1e-7),
                    ("alpha alpha", found.by_alpha[1], second(2, 2), 1e-7),
                    ("alpha a", found.mixed[0], second(2, 0), 1e-7),
                    ("alpha d", found.mixed[1], second(2, 1), 1e-7),
                ] {
                    let what = format!("{name} at alpha {alpha}, Delta {coupling}, {a}, {d}");
                    let entry = entry.map(|v| v * found.scale.exp());
                    assert_all_close(&entry, &expected, error, &what);
                }
            }
        }
    }
}

#[test]
fn exponential_of_equal_and_of_distant_states() {
    let equal = Exponential::new([0.3, 0.3], 0.0, 2.0);
    assert_eq!((equal.scale, equal.value), (-0.6, [1.0, 0.0, 1.0]));
    assert_eq!(equal.first, [[-2.0, 0.0, 0.0], [0.0, 0.0, -2.0]]);
    // exp(12000) is outside the range of f64. The lower state is left, and it mixes with
    // the other one by the coupling over the gap.
    let distant = Exponential::new([-4000.0, 4000.0], 1.0, 3.0);
    assert_close(distant.scale, 3.0 * 4000.0_f64.hypot(1.0), 1e-15, "scale");
    assert_all_close(&distant.value, &[1.0, -1.25e-4, 0.0], 1e-7, "value");
}

/// Path of one element through the crossing of the diabatic states.
fn positions(element: &Element) -> Vec<f64> {
    let nodes = element.nodes.iter();
    nodes.map(|x| 0.1 + 0.7 * x - 0.15 * x * x).collect()
}

fn states_at(system: &Reduced, positions: &[f64]) -> Vec<[[f64; 3]; 2]> {
    positions.iter().map(|&x| system.states(x)).collect()
}

#[test]
fn propagator_derivatives() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let system = Reduced::new(&model, model.beta, 0.65).unwrap();
    for degree in [1, 3] {
        let element = Element::new(degree).unwrap();
        let (n, centre) = (degree + 1, positions(&element));
        let at = |k: usize, move_by: f64, ln_length: f64| {
            let mut positions = centre.clone();
            positions[k] += move_by;
            let states = states_at(&system, &positions);
            Propagator::new(&element, 0.2 * ln_length.exp(), system.coupling, &states)
        };
        let found = at(0, 0.0, 0.0);
        // Entries of `part` with the factor of this propagator relative to `found`.
        let entries = |p: &Propagator, part: &Mat2| -> Vec<f64> {
            let factor = (p.scale - found.scale).exp();
            part.concat().iter().map(|v| factor * v).collect()
        };
        let h = 1e-3;
        let by_length = derivative(h, |t| {
            let p = at(0, 0.0, t);
            entries(&p, &p.value)
        });
        assert_all_close(&found.by_length[0].concat(), &by_length, 1e-9, "h");
        let mut twice = derivative(h, |t| {
            let p = at(0, 0.0, t);
            entries(&p, &p.by_length[0])
        });
        for (x, y) in twice.iter_mut().zip(&by_length) {
            *x -= y;
        }
        assert_all_close(&found.by_length[1].concat(), &twice, 1e-8, "h h");
        let mut straight = states_at(&system, &centre);
        for v in straight.iter_mut().flatten() {
            v[2] = 0.0;
        }
        let straight = Propagator::new(&element, 0.2, system.coupling, &straight);
        for k in 0..n {
            let what = format!("degree {degree}, node {k}");
            let first = derivative(h, |t| {
                let p = at(k, t, 0.0);
                entries(&p, &p.value)
            });
            assert_all_close(&found.first[k].concat(), &first, 1e-8, &what);
            let mixed = derivative(h, |t| {
                let p = at(0, 0.0, t);
                entries(&p, &p.first[k])
            });
            assert_all_close(&found.mixed[k].concat(), &mixed, 1e-8, &what);
            for l in 0..n {
                let second = derivative(h, |t| {
                    let p = at(k, t, 0.0);
                    entries(&p, &p.first[l])
                });
                let what = format!("{what} and {l}");
                assert_all_close(&found.second[k * n + l].concat(), &second, 1e-7, &what);
                // What the curvature of the potentials at a node adds.
                let bend: Vec<f64> = (0..4)
                    .map(|i| {
                        let (i, j) = (i / 2, i % 2);
                        found.second[k * n + l][i][j] - straight.second[k * n + l][i][j]
                    })
                    .collect();
                let expected = if k == l { found.bend[k] } else { [[0.0; 2]; 2] };
                assert_all_close(&bend, &expected.concat(), 1e-12, &what);
            }
        }
    }
}

#[test]
fn uncoupled_states_have_the_quadrature_of_their_potentials() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let system = Reduced::new(&model, model.beta, 1.0).unwrap();
    for degree in [1, 2, 5, 8] {
        let element = Element::new(degree).unwrap();
        let states = states_at(&system, &positions(&element));
        let found = Propagator::new(&element, 0.3, 0.0, &states);
        for s in 0..2 {
            let terms = element.weights.iter().zip(&states);
            let integral: f64 = terms.map(|(w, v)| 0.15 * w * v[s][0]).sum();
            let ln_value = found.value[s][s].ln() + found.scale;
            assert_close(ln_value, -integral, 1e-13, &format!("degree {degree}"));
            assert_eq!(found.value[s][1 - s], 0.0);
        }
    }
}

#[test]
fn degree_one_is_the_primitive_ring_polymer() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let system = Reduced::new(&model, model.beta, 0.5).unwrap();
    let element = Element::new(1).unwrap();
    let states = states_at(&system, &[-0.4, 0.1]);
    let found = Propagator::new(&element, 0.02, system.coupling, &states);
    let half = |s: &[[f64; 3]; 2]| {
        let e = closed_form([s[0][0], s[1][0]], system.coupling, 0.01);
        [[e[0], e[1]], [e[1], e[2]]]
    };
    let expected = mul2x2(half(&states[0]), half(&states[1]));
    let value: Vec<f64> = found.value.concat();
    let value: Vec<f64> = value.iter().map(|v| v * found.scale.exp()).collect();
    assert_all_close(&value, &expected.concat(), 1e-14, "two half beads");
}

/// The error of the amplitude between the states falls 16 times when all elements are
/// halved. A product of one exponential for every node would lose only 4.
#[test]
fn propagator_is_of_fourth_order() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let element = Element::new(5).unwrap();
    for delta in [1e-3, 1.0] {
        let system = Reduced::new(&model, model.beta, delta).unwrap();
        let ln_amplitude = |elements: usize| {
            let length = 0.5 / elements as f64;
            let (mut product, mut scale) = ([[1.0, 0.0], [0.0, 1.0]], 0.0);
            for e in 0..elements {
                let times = element
                    .nodes
                    .iter()
                    .map(|x| (e as f64 + 0.5 * (x + 1.0)) * length);
                let path: Vec<f64> = times.map(|t| -1.2 * (2.0 * PI * t).cos()).collect();
                let states = states_at(&system, &path);
                let next = Propagator::new(&element, length, system.coupling, &states);
                product = mul2x2(product, next.value);
                scale += next.scale;
            }
            product[0][1].abs().ln() + scale
        };
        let exact = ln_amplitude(64);
        let errors = [4, 8, 16].map(|n| (ln_amplitude(n) - exact).abs());
        for pair in errors.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!((13.0..19.0).contains(&ratio), "Delta = {delta}: {errors:?}");
        }
    }
}

/// With a constant curvature `W`, the inner nodes integrate to the harmonic propagator
/// `sqrt(z / (2 pi h sinh(z)))` with `z^2 = W h^2`.
#[test]
fn measure_of_a_harmonic_element_is_exact() {
    let h = 0.37;
    for degree in [2, 5, 9] {
        let element = Element::new(degree).unwrap();
        let (n, inner) = (degree + 1, degree - 1);
        for z2 in [
            -6.0, -1.1e-3, -0.9e-3, 0.0, 1e-9, 0.9e-3, 1.1e-3, 3.0, 400.0_f64,
        ] {
            let mut block = vec![0.0; inner * inner];
            for i in 0..inner {
                for j in 0..inner {
                    block[i * inner + j] = 2.0 / h * element.stiffness[(i + 1) * n + j + 1];
                }
                block[i * (inner + 1)] += 0.5 * z2 / h * element.weights[i + 1];
            }
            let ln_det = linalg::factor_spd(&block, inner).unwrap().log_det();
            let nodes = 0.5 * (inner as f64 * (2.0 * PI).ln() - ln_det);
            let z = z2.abs().sqrt();
            let ratio = if z2 == 0.0 {
                1.0
            } else if z2 > 0.0 {
                z / z.sinh()
            } else {
                z / z.sin()
            };
            let expected = 0.5 * (ratio / (2.0 * PI * h)).ln();
            let what = format!("degree {degree}, z^2 = {z2}");
            assert_close(element.log_measure(h, z2) + nodes, expected, 1e-12, &what);
        }
    }
}
