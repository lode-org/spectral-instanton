//! Opt-in finite-bead actions from symmetric imaginary-time factorizations.
//!
//! The primitive action is the second-order symmetric Trotter trace.  The
//! Takahashi--Imada (TI) action adds
//! `eps^3 |grad V|^2_{M^-1} / 24` at every bead.  Its stationarity correction
//! is therefore `eps^3 H M^-1 grad(V) / 12`.
//!
//! The fluctuation operator is the Hessian of the same modified action.  If
//! `u = M^-1 grad(V)` and `z` is a Cartesian displacement, its TI part is
//! `eps^3 [D^3 V(z,u) + H M^-1 H z] / 12`.  `Pes::directional` supplies both
//! the Hessian-vector products and `D^3 V(v,v)`; polarization supplies the
//! mixed third derivative without forming a Hessian or a third-order tensor.

use std::fmt;

use crate::error::SiError;
use crate::pes::Pes;

/// A trace factorization available to the finite-bead action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factorization {
    /// Symmetric second-order Trotter beads.
    Primitive,
    /// Fourth-order Takahashi--Imada trace action.
    TakahashiImada,
    /// Suzuki's fourth-order fractal composition.
    SuzukiFractalFourth,
    /// A forward fourth-order Chin composition with extra potential stages.
    ChinForwardFourth,
}

/// A typed reason that a requested factorization cannot be evaluated.
#[derive(Debug, Clone)]
pub enum FactorizationRefusal {
    EmptyRing,
    Shape,
    NonPositiveBeta,
    NonPositiveMass {
        coordinate: usize,
    },
    /// An input or a returned action, product, or trace is not finite.
    NonFinite,
    MissingGradient,
    MissingThirdDerivative,
    Surface(SiError),
    /// Richardson extrapolation needs a positive even leading error order
    /// that fits in `i32`.
    InvalidRichardsonOrder {
        order: u32,
    },
    /// Sheng--Suzuki forces a negative coefficient in a fourth-order
    /// composition made only from kinetic and potential exponentials.
    NegativeTimeStep {
        scheme: Factorization,
    },
    /// Chin's forward scheme needs additional staged coordinates and
    /// commutator coefficients, rather than the one-coordinate TI trace.
    StagedCoordinates {
        scheme: Factorization,
    },
}

impl fmt::Display for FactorizationRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRing => f.write_str("a factorized action needs at least one bead"),
            Self::Shape => f.write_str("bead coordinates, direction, and masses do not match"),
            Self::NonPositiveBeta => f.write_str("the inverse temperature is not positive"),
            Self::NonPositiveMass { coordinate } => {
                write!(f, "mass at coordinate {coordinate} is not positive")
            }
            Self::NonFinite => f.write_str("a factorized value is not finite"),
            Self::MissingGradient => f.write_str("the surface returned no gradient"),
            Self::MissingThirdDerivative => {
                f.write_str("the surface returned no cubic directional product")
            }
            Self::Surface(error) => write!(f, "surface directional product: {error}"),
            Self::InvalidRichardsonOrder { order } => {
                if *order > i32::MAX as u32 {
                    write!(f, "Richardson order {order} is too large")
                } else {
                    write!(
                        f,
                        "Richardson order {order} is not a positive even leading error order"
                    )
                }
            }
            Self::NegativeTimeStep { scheme } => {
                write!(
                    f,
                    "{scheme:?} contains a negative imaginary-time coefficient"
                )
            }
            Self::StagedCoordinates { scheme } => {
                write!(
                    f,
                    "{scheme:?} needs staged coordinates not present in a bead ring"
                )
            }
        }
    }
}

impl std::error::Error for FactorizationRefusal {}

fn finite_scalar(value: f64) -> Result<f64, FactorizationRefusal> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(FactorizationRefusal::NonFinite)
    }
}

fn finite_slice(values: &[f64]) -> Result<(), FactorizationRefusal> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(FactorizationRefusal::NonFinite)
    }
}

/// A periodic finite-bead path. Coordinates are bead-major.
#[derive(Clone, Debug)]
pub struct FactorizedRing {
    pub beads: usize,
    pub dof: usize,
    pub beta: f64,
    pub masses: Vec<f64>,
    pub positions: Vec<f64>,
    pub factorization: Factorization,
}

impl FactorizedRing {
    pub fn beta_n(&self) -> f64 {
        self.beta / self.beads as f64
    }

    fn check(&self) -> Result<(), FactorizationRefusal> {
        if self.beads == 0 || self.dof == 0 {
            return Err(FactorizationRefusal::EmptyRing);
        }
        if !self.beta.is_finite() || self.beta <= 0.0 {
            return Err(FactorizationRefusal::NonPositiveBeta);
        }
        if self.positions.len() != self.beads * self.dof || self.masses.len() != self.dof {
            return Err(FactorizationRefusal::Shape);
        }
        for (coordinate, mass) in self.masses.iter().enumerate() {
            if !mass.is_finite() || *mass <= 0.0 {
                return Err(FactorizationRefusal::NonPositiveMass { coordinate });
            }
        }
        finite_slice(&self.positions)?;
        match self.factorization {
            Factorization::Primitive | Factorization::TakahashiImada => Ok(()),
            Factorization::SuzukiFractalFourth => Err(FactorizationRefusal::NegativeTimeStep {
                scheme: self.factorization,
            }),
            Factorization::ChinForwardFourth => Err(FactorizationRefusal::StagedCoordinates {
                scheme: self.factorization,
            }),
        }
    }

    fn index(&self, bead: usize, coordinate: usize) -> usize {
        bead * self.dof + coordinate
    }

    fn spring_action(&self) -> f64 {
        let eps = self.beta_n();
        let mut value = 0.0;
        for bead in 0..self.beads {
            let next = (bead + 1) % self.beads;
            for coordinate in 0..self.dof {
                let delta = self.positions[self.index(next, coordinate)]
                    - self.positions[self.index(bead, coordinate)];
                value += self.masses[coordinate] * delta * delta / (2.0 * eps);
            }
        }
        value
    }

    /// Modified finite-bead action relative to `v_ref`.
    pub fn action<P: Pes>(&self, pes: &mut P, v_ref: f64) -> Result<f64, FactorizationRefusal> {
        self.check()?;
        let eps = self.beta_n();
        let derivative = if self.factorization == Factorization::TakahashiImada {
            1
        } else {
            0
        };
        let values = pes.evaluate(&self.positions, self.beads, self.dof, derivative);
        if values.energy.len() != self.beads {
            return Err(FactorizationRefusal::Shape);
        }
        let mut action = self.spring_action();
        for energy in values.energy {
            action += eps * (energy - v_ref);
        }
        if self.factorization == Factorization::TakahashiImada {
            let gradient = values
                .gradient
                .ok_or(FactorizationRefusal::MissingGradient)?;
            if gradient.len() != self.positions.len() {
                return Err(FactorizationRefusal::Shape);
            }
            let coefficient = eps * eps * eps / 24.0;
            for bead in 0..self.beads {
                for coordinate in 0..self.dof {
                    let value = gradient[self.index(bead, coordinate)];
                    action += coefficient * value * value / self.masses[coordinate];
                }
            }
        }
        finite_scalar(action)
    }

    /// Cartesian stationarity residual `dS/dx`.
    pub fn gradient<P: Pes>(&self, pes: &mut P) -> Result<Vec<f64>, FactorizationRefusal> {
        self.check()?;
        let eps = self.beta_n();
        let values = pes.evaluate(&self.positions, self.beads, self.dof, 1);
        let gradient = values
            .gradient
            .ok_or(FactorizationRefusal::MissingGradient)?;
        if gradient.len() != self.positions.len() {
            return Err(FactorizationRefusal::Shape);
        }
        let mut residual = vec![0.0; self.positions.len()];
        for bead in 0..self.beads {
            let previous = (bead + self.beads - 1) % self.beads;
            let next = (bead + 1) % self.beads;
            for coordinate in 0..self.dof {
                let here = self.positions[self.index(bead, coordinate)];
                let before = self.positions[self.index(previous, coordinate)];
                let after = self.positions[self.index(next, coordinate)];
                residual[self.index(bead, coordinate)] =
                    self.masses[coordinate] * (2.0 * here - before - after) / eps
                        + eps * gradient[self.index(bead, coordinate)];
            }
        }
        if self.factorization == Factorization::TakahashiImada {
            let coefficient = eps * eps * eps / 12.0;
            for bead in 0..self.beads {
                let first = bead * self.dof;
                let geometry = &self.positions[first..first + self.dof];
                let grad = &gradient[first..first + self.dof];
                let mut inverse_mass_gradient = vec![0.0; self.dof];
                for coordinate in 0..self.dof {
                    inverse_mass_gradient[coordinate] = grad[coordinate] / self.masses[coordinate];
                }
                let image = pes
                    .product(geometry, &inverse_mass_gradient)
                    .map_err(FactorizationRefusal::Surface)?;
                if image.len() != self.dof {
                    return Err(FactorizationRefusal::Shape);
                }
                for coordinate in 0..self.dof {
                    residual[first + coordinate] += coefficient * image[coordinate];
                }
            }
        }
        finite_slice(&residual)?;
        Ok(residual)
    }

    /// Cartesian action-Hessian product.
    ///
    /// For TI this is exact when `Pes::directional` returns its documented
    /// Hessian and cubic directional products.
    pub fn hessian_product<P: Pes>(
        &self,
        pes: &mut P,
        direction: &[f64],
    ) -> Result<Vec<f64>, FactorizationRefusal> {
        self.check()?;
        if direction.len() != self.positions.len() {
            return Err(FactorizationRefusal::Shape);
        }
        let eps = self.beta_n();
        let gradient = if self.factorization == Factorization::TakahashiImada {
            let values = pes.evaluate(&self.positions, self.beads, self.dof, 1);
            let values = values
                .gradient
                .ok_or(FactorizationRefusal::MissingGradient)?;
            if values.len() != self.positions.len() {
                return Err(FactorizationRefusal::Shape);
            }
            values
        } else {
            Vec::new()
        };
        let mut image = vec![0.0; self.positions.len()];
        for bead in 0..self.beads {
            let previous = (bead + self.beads - 1) % self.beads;
            let next = (bead + 1) % self.beads;
            let first = bead * self.dof;
            let geometry = &self.positions[first..first + self.dof];
            let step = &direction[first..first + self.dof];
            let hz = pes
                .directional(geometry, step)
                .map_err(FactorizationRefusal::Surface)?;
            if hz.value.len() != self.dof {
                return Err(FactorizationRefusal::Shape);
            }
            for coordinate in 0..self.dof {
                let here = direction[self.index(bead, coordinate)];
                let before = direction[self.index(previous, coordinate)];
                let after = direction[self.index(next, coordinate)];
                image[first + coordinate] = self.masses[coordinate] * (2.0 * here - before - after)
                    / eps
                    + eps * hz.value[coordinate];
            }
            if self.factorization == Factorization::TakahashiImada {
                let mut u = vec![0.0; self.dof];
                let mut inverse_mass_hz = vec![0.0; self.dof];
                let mut plus = vec![0.0; self.dof];
                let mut minus = vec![0.0; self.dof];
                for coordinate in 0..self.dof {
                    u[coordinate] = gradient[first + coordinate] / self.masses[coordinate];
                    inverse_mass_hz[coordinate] = hz.value[coordinate] / self.masses[coordinate];
                    plus[coordinate] = step[coordinate] + u[coordinate];
                    minus[coordinate] = step[coordinate] - u[coordinate];
                }
                let hmhz = pes
                    .directional(geometry, &inverse_mass_hz)
                    .map_err(FactorizationRefusal::Surface)?;
                let cubic_plus = pes
                    .directional(geometry, &plus)
                    .map_err(FactorizationRefusal::Surface)?;
                let cubic_minus = pes
                    .directional(geometry, &minus)
                    .map_err(FactorizationRefusal::Surface)?;
                if hmhz.value.len() != self.dof {
                    return Err(FactorizationRefusal::Shape);
                }
                if cubic_plus.cubic.len() != self.dof || cubic_minus.cubic.len() != self.dof {
                    return Err(FactorizationRefusal::MissingThirdDerivative);
                }
                let coefficient = eps * eps * eps / 12.0;
                for coordinate in 0..self.dof {
                    let mixed =
                        0.25 * (cubic_plus.cubic[coordinate] - cubic_minus.cubic[coordinate]);
                    image[first + coordinate] += coefficient * (hmhz.value[coordinate] + mixed);
                }
            }
        }
        finite_slice(&image)?;
        Ok(image)
    }

    /// Mass-weighted fluctuation product `M^-1/2 S'' M^-1/2 / eps`.
    pub fn fluctuation_product<P: Pes>(
        &self,
        pes: &mut P,
        direction: &[f64],
    ) -> Result<Vec<f64>, FactorizationRefusal> {
        self.check()?;
        if direction.len() != self.positions.len() {
            return Err(FactorizationRefusal::Shape);
        }
        let mut cartesian = vec![0.0; direction.len()];
        for (index, value) in direction.iter().enumerate() {
            cartesian[index] = value / self.masses[index % self.dof].sqrt();
        }
        let acted = self.hessian_product(pes, &cartesian)?;
        let eps = self.beta_n();
        let mut weighted = vec![0.0; acted.len()];
        for (index, value) in acted.iter().enumerate() {
            weighted[index] = value / (eps * self.masses[index % self.dof].sqrt());
        }
        finite_slice(&weighted)?;
        Ok(weighted)
    }
}

/// Richardson extrapolation in bead count for an even-power error series.
///
/// `coarse` is the value at `P` beads and `fine` the value at `2P` beads.
pub fn richardson_in_beads(
    coarse: f64,
    fine: f64,
    leading_order: u32,
) -> Result<f64, FactorizationRefusal> {
    if leading_order == 0 || leading_order % 2 != 0 {
        return Err(FactorizationRefusal::InvalidRichardsonOrder {
            order: leading_order,
        });
    }
    let order =
        i32::try_from(leading_order).map_err(|_| FactorizationRefusal::InvalidRichardsonOrder {
            order: leading_order,
        })?;
    let ratio = 2.0_f64.powi(order);
    finite_scalar((ratio * fine - coarse) / (ratio - 1.0))
}

/// One-dimensional harmonic trace for the selected finite-bead action.
///
/// This is an analytic audit of normalization and convergence, not an
/// instanton rate. Unsupported compositions return their typed refusal.
pub fn harmonic_factorized_log_q(
    omega: f64,
    beta: f64,
    beads: usize,
    factorization: Factorization,
) -> Result<f64, FactorizationRefusal> {
    if beads == 0 {
        return Err(FactorizationRefusal::EmptyRing);
    }
    match factorization {
        Factorization::SuzukiFractalFourth => {
            return Err(FactorizationRefusal::NegativeTimeStep {
                scheme: factorization,
            });
        }
        Factorization::ChinForwardFourth => {
            return Err(FactorizationRefusal::StagedCoordinates {
                scheme: factorization,
            });
        }
        Factorization::Primitive | Factorization::TakahashiImada => {}
    }
    let eps = beta / beads as f64;
    let omega2 = omega * omega;
    let effective = if factorization == Factorization::TakahashiImada {
        omega2 + eps * eps * omega2 * omega2 / 12.0
    } else {
        omega2
    };
    let spring = 4.0 / (eps * eps);
    let mut log_determinant = 0.0;
    for mode in 0..beads {
        let angle = std::f64::consts::PI * mode as f64 / beads as f64;
        log_determinant += rgsafemath_core::ln_certified(
            effective + spring * rgsafemath_core::sin_certified(angle).powi(2),
        );
    }
    finite_scalar(-(beads as f64) * rgsafemath_core::ln_certified(eps) - 0.5 * log_determinant)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, PesDeriv};
    use std::cell::Cell;

    struct Quartic {
        products: Cell<u64>,
    }

    impl Pes for Quartic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = if deriv >= 1 {
                Some(vec![0.0; n_geom * n_dof])
            } else {
                None
            };
            for bead in 0..n_geom {
                for coordinate in 0..n_dof {
                    let index = bead * n_dof + coordinate;
                    let x = xs[index];
                    energy[bead] += 0.25 * x.powi(4) + 0.5 * x * x;
                    if let Some(values) = gradient.as_mut() {
                        values[index] = x.powi(3) + x;
                    }
                }
            }
            PesDeriv {
                energy,
                gradient,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.products.set(self.products.get() + 1);
            let mut value = vec![0.0; x.len()];
            let mut cubic = vec![0.0; x.len()];
            for coordinate in 0..x.len() {
                value[coordinate] = (3.0 * x[coordinate] * x[coordinate] + 1.0) * v[coordinate];
                cubic[coordinate] = 6.0 * x[coordinate] * v[coordinate] * v[coordinate];
            }
            Ok(DirectionalProduct {
                value,
                cubic,
                quartic: vec![0.0; x.len()],
                ops: x.len() as u64,
                scale: 1.0,
            })
        }
    }

    fn ring(factorization: Factorization) -> FactorizedRing {
        FactorizedRing {
            beads: 6,
            dof: 1,
            beta: 3.0,
            masses: vec![2.0],
            positions: vec![-0.7, -0.2, 0.4, 0.8, 0.3, -0.4],
            factorization,
        }
    }

    #[test]
    fn ti_gradient_is_the_derivative_of_the_modified_action() {
        let mut pes = Quartic {
            products: Cell::new(0),
        };
        let path = ring(Factorization::TakahashiImada);
        let gradient = path.gradient(&mut pes).expect("gradient");
        let step = 2.0e-6;
        for coordinate in 0..path.positions.len() {
            let mut plus = path.clone();
            let mut minus = path.clone();
            plus.positions[coordinate] += step;
            minus.positions[coordinate] -= step;
            let derivative = (plus.action(&mut pes, 0.0).expect("plus")
                - minus.action(&mut pes, 0.0).expect("minus"))
                / (2.0 * step);
            assert!((gradient[coordinate] - derivative).abs() < 2.0e-9);
        }
    }

    #[test]
    fn ti_fluctuation_is_the_derivative_of_stationarity() {
        let mut pes = Quartic {
            products: Cell::new(0),
        };
        let path = ring(Factorization::TakahashiImada);
        let direction = vec![0.4, -0.3, 0.2, -0.1, 0.5, -0.6];
        let product = path.hessian_product(&mut pes, &direction).expect("product");
        let step = 1.0e-6;
        let mut plus = path.clone();
        let mut minus = path.clone();
        for index in 0..path.positions.len() {
            plus.positions[index] += step * direction[index];
            minus.positions[index] -= step * direction[index];
        }
        let gradient_plus = plus.gradient(&mut pes).expect("plus gradient");
        let gradient_minus = minus.gradient(&mut pes).expect("minus gradient");
        for coordinate in 0..product.len() {
            let derivative =
                (gradient_plus[coordinate] - gradient_minus[coordinate]) / (2.0 * step);
            assert!((product[coordinate] - derivative).abs() < 2.0e-8);
        }
        assert!(pes.products.get() > path.beads as u64);
    }

    #[test]
    fn primitive_uses_one_hvp_per_bead_and_ti_uses_four() {
        let direction = vec![1.0; 6];
        let mut primitive_pes = Quartic {
            products: Cell::new(0),
        };
        ring(Factorization::Primitive)
            .hessian_product(&mut primitive_pes, &direction)
            .expect("primitive");
        assert_eq!(primitive_pes.products.get(), 6);
        let mut ti_pes = Quartic {
            products: Cell::new(0),
        };
        ring(Factorization::TakahashiImada)
            .hessian_product(&mut ti_pes, &direction)
            .expect("TI");
        assert_eq!(ti_pes.products.get(), 24);
    }

    #[test]
    fn unsupported_fourth_order_compositions_refuse_by_type() {
        let mut pes = Quartic {
            products: Cell::new(0),
        };
        let fractal = ring(Factorization::SuzukiFractalFourth)
            .action(&mut pes, 0.0)
            .expect_err("fractal");
        assert!(matches!(
            fractal,
            FactorizationRefusal::NegativeTimeStep {
                scheme: Factorization::SuzukiFractalFourth
            }
        ));
        let chin = ring(Factorization::ChinForwardFourth)
            .gradient(&mut pes)
            .expect_err("Chin");
        assert!(matches!(
            chin,
            FactorizationRefusal::StagedCoordinates {
                scheme: Factorization::ChinForwardFourth
            }
        ));
    }

    #[test]
    fn ti_refuses_a_surface_without_the_mixed_third_derivative() {
        struct ProductOnly;
        impl Pes for ProductOnly {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: Some(vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<DirectionalProduct, SiError> {
                Ok(DirectionalProduct {
                    value: v.to_vec(),
                    cubic: Vec::new(),
                    quartic: Vec::new(),
                    ops: v.len() as u64,
                    scale: 1.0,
                })
            }
        }
        let refusal = ring(Factorization::TakahashiImada)
            .hessian_product(&mut ProductOnly, &[1.0; 6])
            .expect_err("third derivative");
        assert!(matches!(
            refusal,
            FactorizationRefusal::MissingThirdDerivative
        ));
    }

    #[test]
    fn richardson_matches_the_requested_error_order() {
        let exact = 2.5;
        let second_coarse = exact + 0.25;
        let second_fine = exact + 0.25 / 4.0;
        let fourth_coarse = exact - 0.5;
        let fourth_fine = exact - 0.5 / 16.0;
        assert_eq!(
            richardson_in_beads(second_coarse, second_fine, 2).expect("second"),
            exact
        );
        assert_eq!(
            richardson_in_beads(fourth_coarse, fourth_fine, 4).expect("fourth"),
            exact
        );
    }

    #[test]
    fn richardson_refuses_an_odd_or_zero_order_by_type() {
        for order in [0_u32, 3] {
            assert!(matches!(
                richardson_in_beads(1.0, 2.0, order),
                Err(FactorizationRefusal::InvalidRichardsonOrder { order: got }) if got == order
            ));
        }
    }

    #[test]
    fn richardson_refuses_an_order_that_does_not_fit_in_i32() {
        let order = 2_147_483_648_u32;
        let refusal = richardson_in_beads(1.0, 3.0, order).expect_err("oversized order");
        assert!(matches!(
            &refusal,
            FactorizationRefusal::InvalidRichardsonOrder { order: got } if *got == order
        ));
        assert_eq!(
            refusal.to_string(),
            "Richardson order 2147483648 is too large"
        );
    }

    #[test]
    fn ti_harmonic_trace_is_fourth_order_and_reaches_the_target_earlier() {
        let beta = 20.0;
        let omega = 0.4;
        let exact = -(2.0 * (0.5_f64 * beta * omega).sinh()).ln();
        let primitive_64 = harmonic_factorized_log_q(omega, beta, 64, Factorization::Primitive)
            .expect("primitive");
        let ti_32 =
            harmonic_factorized_log_q(omega, beta, 32, Factorization::TakahashiImada).expect("TI");
        let ti_64 =
            harmonic_factorized_log_q(omega, beta, 64, Factorization::TakahashiImada).expect("TI");
        assert!((primitive_64 - exact).abs() > 1.0e-4);
        assert!((ti_32 - exact).abs() < 1.0e-4);
        let ti_ratio = (ti_32 - exact).abs() / (ti_64 - exact).abs();
        assert!((ti_ratio - 16.0).abs() < 0.2);
    }
}
