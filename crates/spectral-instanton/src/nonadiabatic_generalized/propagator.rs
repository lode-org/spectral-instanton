//! Electronic propagator of one element.
//!
//! On an element, the diabatic potentials are the polynomials through their values at
//! the nodes. The propagator is the time-ordered exponential of `-V(t)` over the
//! element, a product of matrix exponentials with the potentials of
//! [`Factor`](super::reference_element::Factor).

use super::exponential::{Exponential, Symmetric};
use super::mat2::{add2x2, mul2x2, scale2x2, Mat2};
use super::reference_element::{Element, Factor};

/// Time-ordered product with its derivatives, all without the factor `exp(scale)`.
///
/// Earlier times stand on the left, in the order of the path.
#[derive(Debug, Clone)]
pub(super) struct Propagator {
    pub(super) scale: f64,
    pub(super) value: Mat2,
    /// `h d/dh` and `h^2 d^2/dh^2` for the length `h` of the element.
    pub(super) by_length: [Mat2; 2],
    /// Derivatives by the position of every node.
    pub(super) first: Vec<Mat2>,
    /// `h d/dh` of these derivatives.
    pub(super) mixed: Vec<Mat2>,
    /// The part of the second derivative by the position of one node that comes from the
    /// curvature of the potentials there.
    pub(super) bend: Vec<Mat2>,
    /// Second derivatives by the positions of two nodes, row-major.
    pub(super) second: Vec<Mat2>,
}

const ZERO: Mat2 = [[0.0; 2]; 2];

fn full([a, b, d]: Symmetric) -> Mat2 {
    [[a, b], [b, d]]
}

/// `x[0] m[0] + x[1] m[1]`.
fn combine(x: [f64; 2], m: &[Symmetric; 2]) -> Mat2 {
    full([0, 1, 2].map(|i| x[0] * m[0][i] + x[1] * m[1][i]))
}

fn sum(terms: &[Mat2]) -> Mat2 {
    terms.iter().copied().fold(ZERO, add2x2)
}

impl Propagator {
    /// `states` holds value, first and second derivative of both diabatic potentials at
    /// the nodes of the element.
    pub(super) fn new(
        element: &Element,
        length: f64,
        coupling: f64,
        states: &[[[f64; 3]; 2]],
    ) -> Self {
        let n = states.len();
        let mut out = Self {
            scale: 0.0,
            value: [[1.0, 0.0], [0.0, 1.0]],
            by_length: [ZERO; 2],
            first: vec![ZERO; n],
            mixed: vec![ZERO; n],
            bend: vec![ZERO; n],
            second: vec![ZERO; n * n],
        };
        for factor in &element.factors {
            out.append(factor, length, coupling, states);
        }
        out
    }

    /// Multiply by one exponential from the right.
    fn append(&mut self, factor: &Factor, length: f64, coupling: f64, states: &[[[f64; 3]; 2]]) {
        let n = states.len();
        let alpha = factor.share * length;
        let potential = [0, 1].map(|state| {
            let terms = factor.weights.iter().zip(states);
            terms.map(|(w, s)| w * s[state][0]).sum::<f64>()
        });
        let next = Exponential::new(potential, coupling, alpha);
        let value = full(next.value);
        let by_length = scale2x2(alpha, full(next.by_alpha[0]));
        // First and second derivative of the potentials of this factor by a node.
        let by_node = |order: usize| -> Vec<[f64; 2]> {
            let nodes = factor.weights.iter().zip(states);
            nodes
                .map(|(w, s)| [w * s[0][order], w * s[1][order]])
                .collect()
        };
        let slope = by_node(1);
        let first: Vec<Mat2> = slope.iter().map(|&s| combine(s, &next.first)).collect();
        let bend: Vec<Mat2> = by_node(2)
            .into_iter()
            .map(|b| combine(b, &next.first))
            .collect();

        for k in 0..n {
            for l in k..n {
                let ([a, b], [c, d]) = (slope[k], slope[l]);
                let weights = [a * c, a * d + b * c, b * d];
                let mut both = full([0, 1, 2].map(|i| {
                    let terms = weights.iter().zip(&next.second);
                    terms.map(|(w, m)| w * m[i]).sum::<f64>()
                }));
                if k == l {
                    both = add2x2(both, bend[k]);
                }
                let total = sum(&[
                    mul2x2(self.second[k * n + l], value),
                    mul2x2(self.first[k], first[l]),
                    mul2x2(self.first[l], first[k]),
                    mul2x2(self.value, both),
                ]);
                self.second[k * n + l] = total;
                self.second[l * n + k] = total;
            }
        }
        for k in 0..n {
            self.mixed[k] = sum(&[
                mul2x2(self.mixed[k], value),
                mul2x2(self.first[k], by_length),
                mul2x2(self.by_length[0], first[k]),
                mul2x2(self.value, scale2x2(alpha, combine(slope[k], &next.mixed))),
            ]);
        }
        for (totals, terms) in [(&mut self.first, &first), (&mut self.bend, &bend)] {
            for (total, d) in totals.iter_mut().zip(terms) {
                *total = add2x2(mul2x2(*total, value), mul2x2(self.value, *d));
            }
        }
        self.by_length = [
            add2x2(
                mul2x2(self.by_length[0], value),
                mul2x2(self.value, by_length),
            ),
            sum(&[
                mul2x2(self.by_length[1], value),
                scale2x2(2.0, mul2x2(self.by_length[0], by_length)),
                mul2x2(self.value, scale2x2(alpha * alpha, full(next.by_alpha[1]))),
            ]),
        ];
        self.value = mul2x2(self.value, value);
        self.scale += next.scale;
    }
}
