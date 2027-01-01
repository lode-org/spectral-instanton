//! Exponential of a symmetric 2x2 matrix with its derivatives.

use rgsafemath_core::{phi1_certified, phi2_certified};

/// Symmetric 2x2 matrix `[[a, b], [b, d]]` stored as `[a, b, d]`.
pub(super) type Symmetric = [f64; 3];

/// `exp(-alpha V)` for `V = [[a, Delta], [Delta, d]]` and its derivatives, all without
/// the factor `exp(scale)`.
///
/// `scale = -alpha E_-` with the lower eigenvalue `E_-` of `V`, so every entry stays
/// finite for any `alpha >= 0`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Exponential {
    pub(super) scale: f64,
    pub(super) value: Symmetric,
    /// By `a` and by `d`.
    pub(super) first: [Symmetric; 2],
    /// By `a a`, by `a d` and by `d d`.
    pub(super) second: [Symmetric; 3],
    /// First and second derivative by `alpha`.
    pub(super) by_alpha: [Symmetric; 2],
    /// By `alpha a` and by `alpha d`.
    pub(super) mixed: [Symmetric; 2],
}

impl Exponential {
    /// With the eigenvalues `v -+ r` and `z = 2 alpha r`, the derivatives by the entries
    /// of `V` are the divided differences of `exp(-alpha lambda)` in the eigenbasis:
    /// ```text
    /// f[0,1]   = -alpha phi_1(-z)
    /// f[0,0,1] = alpha^2 phi_2(-z)
    /// f[0,1,1] = alpha^2 exp(-z) phi_2(z)
    /// ```
    /// with `phi_1(x) = (exp(x) - 1)/x` and `phi_2(x) = (exp(x) - 1 - x)/x^2`.
    pub(super) fn new([a, d]: [f64; 2], coupling: f64, alpha: f64) -> Self {
        let half_gap = 0.5 * (a - d);
        let r = rgsafemath_core::hypot_certified(half_gap, coupling);
        let lower = 0.5 * (a + d) - r;
        let upper = 0.5 * (a + d) + r;

        // Eigenvector (c, s) of the lower state, from the row without cancellation.
        let (c, s) = if r == 0.0 {
            (1.0, 0.0)
        } else {
            let (x, y) = if half_gap >= 0.0 {
                (coupling, -(half_gap + r))
            } else {
                (r - half_gap, -coupling)
            };
            let norm = rgsafemath_core::hypot_certified(x, y);
            (x / norm, y / norm)
        };
        let (cc, ss, cs) = (c * c, s * s, c * s);

        let z = 2.0 * alpha * r;
        let decay = rgsafemath_core::exp_certified(-z);
        let phi1 = phi1_certified(-z);
        let square = alpha * alpha;
        let f001 = square * phi2_certified(-z);
        let f011 = if z > 1.0 {
            square * (phi1 - decay) / z
        } else {
            square * decay * phi2_certified(z)
        };

        // From the eigenbasis to the diabatic states.
        let back = |x00: f64, x01: f64, x11: f64| -> Symmetric {
            [
                cc * x00 - 2.0 * cs * x01 + ss * x11,
                cs * (x00 - x11) + (cc - ss) * x01,
                ss * x00 + 2.0 * cs * x01 + cc * x11,
            ]
        };
        // The entries `a` and `d` of `V` in the eigenbasis.
        let entries = [[cc, -cs, ss], [ss, cs, cc]];
        let second = |i: usize, j: usize| -> Symmetric {
            let ([x00, x01, x11], [y00, y01, y11]) = (entries[i], entries[j]);
            back(
                square * x00 * y00 + 2.0 * f001 * x01 * y01,
                f001 * (x00 * y01 + x01 * y00) + f011 * (x01 * y11 + x11 * y01),
                2.0 * f011 * x01 * y01 + square * decay * x11 * y11,
            )
        };
        Self {
            scale: -alpha * lower,
            value: back(1.0, 0.0, decay),
            first: entries.map(|[x00, x01, x11]| {
                back(-alpha * x00, -alpha * phi1 * x01, -alpha * decay * x11)
            }),
            second: [second(0, 0), second(0, 1), second(1, 1)],
            by_alpha: [
                back(-lower, 0.0, -upper * decay),
                back(lower * lower, 0.0, upper * upper * decay),
            ],
            mixed: entries.map(|[x00, x01, x11]| {
                back(
                    (alpha * lower - 1.0) * x00,
                    (alpha * lower * phi1 - decay) * x01,
                    (alpha * upper - 1.0) * decay * x11,
                )
            }),
        }
    }
}
