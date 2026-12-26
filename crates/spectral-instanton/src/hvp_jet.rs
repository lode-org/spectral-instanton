//! Third and fourth directional derivatives from a Hessian-vector product.
//!
//! A force evaluated on the line `x + t v` has a power series whose first
//! derivative is the Hessian-vector product `H(x) v`. Differentiating that
//! product along the same line produces the cubic and quartic vectors
//!
//! ```text
//! d/dt |_{0} H(x + t v) v = D³V[v, v],
//! d²/dt² |_{0} H(x + t v) v = D⁴V[v, v, v].
//! ```
//!
//! The arithmetic is the univariate Taylor recurrence. No difference step is
//! taken, and a potential that cannot be evaluated on these numbers is not
//! given a substitute.

use crate::error::{NextOrderRefusal, SiError};
use rgsafemath_core::exp_certified;

/// Coefficient of `t^k` in a univariate series, truncated after `t^3`.
///
/// `c[k]` is `f^{(k)}(0) / k!`.
#[derive(Clone, Copy, Debug)]
pub struct Tay {
    c: [f64; 4],
}

impl Tay {
    pub fn real(value: f64) -> Self {
        Self {
            c: [value, 0.0, 0.0, 0.0],
        }
    }

    pub fn from_coefficients(c: [f64; 4]) -> Self {
        Self { c }
    }

    pub fn coefficient(self, order: usize) -> f64 {
        self.c[order]
    }

    pub fn abs_scale(self) -> f64 {
        self.c
            .iter()
            .fold(0.0_f64, |scale, value| scale.max(value.abs()))
    }

    pub fn sqrt(self) -> Result<Self, SiError> {
        let root = libm::sqrt(self.c[0]);
        if !root.is_finite() || root == 0.0 {
            return Err(SiError::runtime("the Taylor square root left its domain"));
        }
        let mut w = [0.0; 4];
        w[0] = root;
        for k in 1..4 {
            let mut sum = 0.0;
            for j in 1..k {
                sum += w[j] * w[k - j];
            }
            w[k] = (self.c[k] - sum) / (root + root);
        }
        finite(w)
    }

    pub fn exp(self) -> Result<Self, SiError> {
        let mut w = [0.0; 4];
        w[0] = exp_certified(self.c[0]);
        if !w[0].is_finite() {
            return Err(SiError::runtime("the Taylor exponential overflowed"));
        }
        for k in 1..4 {
            let mut sum = 0.0;
            for j in 1..=k {
                sum += (j as f64) * self.c[j] * w[k - j];
            }
            w[k] = sum / (k as f64);
        }
        finite(w)
    }

    pub fn cosh(self) -> Result<Self, SiError> {
        let positive = self.exp()?;
        let negative = (-self).exp()?;
        finite(scale_add(0.5, positive.c, negative.c))
    }

    pub fn sinh(self) -> Result<Self, SiError> {
        let positive = self.exp()?;
        let negative = (-self).exp()?;
        finite(scale_add(0.5, positive.c, negate(negative.c)))
    }

    pub fn tanh(self) -> Result<Self, SiError> {
        Ok(self.sinh()? / self.cosh()?)
    }
}

fn finite(c: [f64; 4]) -> Result<Tay, SiError> {
    if c.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime("a Taylor coefficient was not finite"));
    }
    Ok(Tay { c })
}

fn negate(c: [f64; 4]) -> [f64; 4] {
    [-c[0], -c[1], -c[2], -c[3]]
}

fn scale_add(scale: f64, left: [f64; 4], right: [f64; 4]) -> [f64; 4] {
    [
        scale * (left[0] + right[0]),
        scale * (left[1] + right[1]),
        scale * (left[2] + right[2]),
        scale * (left[3] + right[3]),
    ]
}

impl std::ops::Neg for Tay {
    type Output = Self;
    fn neg(self) -> Self {
        Self { c: negate(self.c) }
    }
}

impl std::ops::Add for Tay {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            c: [
                self.c[0] + other.c[0],
                self.c[1] + other.c[1],
                self.c[2] + other.c[2],
                self.c[3] + other.c[3],
            ],
        }
    }
}

impl std::ops::Sub for Tay {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + (-other)
    }
}

impl std::ops::Mul for Tay {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        let mut c = [0.0; 4];
        for k in 0..4 {
            for j in 0..=k {
                c[k] += self.c[j] * other.c[k - j];
            }
        }
        Self { c }
    }
}

impl std::ops::Div for Tay {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        let mut w = [0.0; 4];
        w[0] = self.c[0] / other.c[0];
        for k in 1..4 {
            let mut sum = 0.0;
            for j in 0..k {
                sum += w[j] * other.c[k - j];
            }
            w[k] = (self.c[k] - sum) / other.c[0];
        }
        Self { c: w }
    }
}

/// `H v`, `D³V[v, v]` and `D⁴V[v, v, v]` at one geometry.
#[derive(Clone, Debug)]
pub struct HvpTower {
    pub hvp: Vec<f64>,
    pub cubic: Vec<f64>,
    pub quartic: Vec<f64>,
}

/// Directional derivatives of the Hessian-vector product of `force`.
///
/// `force` is the Cartesian gradient. Seeding `x + t v` makes the first
/// derivative of that gradient the HVP. The cubic and quartic vectors are
/// the first and second derivatives of that HVP at `t = 0`.
///
/// The tower is one-dimensional. A geometry with any other number of
/// coordinates is refused with [`NextOrderRefusal::Dimension`].
pub fn hvp_tower_from_force<F>(x: &[f64], v: &[f64], force: F) -> Result<HvpTower, SiError>
where
    F: FnOnce(&[Tay]) -> Result<Vec<Tay>, SiError>,
{
    if x.len() != v.len() {
        return Err(SiError::value("HVP tower length"));
    }
    if x.len() != 1 {
        return Err(SiError::next_order(NextOrderRefusal::Dimension {
            found: x.len(),
        }));
    }
    let seeded: Vec<Tay> = x
        .iter()
        .zip(v)
        .map(|(value, slope)| Tay {
            c: [*value, *slope, 0.0, 0.0],
        })
        .collect();
    let reacted = force(&seeded)?;
    if reacted.len() != x.len() {
        return Err(SiError::value("HVP tower length"));
    }
    let mut hvp = Vec::with_capacity(x.len());
    let mut cubic = Vec::with_capacity(x.len());
    let mut quartic = Vec::with_capacity(x.len());
    for component in reacted {
        if component.c.iter().any(|value| !value.is_finite()) {
            return Err(SiError::runtime("the HVP tower was not finite"));
        }
        // g(t) = Σ c[k] t^k, with c[k] = g^{(k)}/k!.
        // h(t) = g'(t) is the HVP along the line, so
        // h(0) = c[1], h'(0) = 2 c[2], h''(0) = 6 c[3].
        hvp.push(component.c[1]);
        cubic.push(2.0 * component.c[2]);
        quartic.push(6.0 * component.c[3]);
    }
    Ok(HvpTower {
        hvp,
        cubic,
        quartic,
    })
}
