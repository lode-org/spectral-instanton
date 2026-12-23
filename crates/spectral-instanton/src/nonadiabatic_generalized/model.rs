//! Diabatic two-state models.

/// 1D two-state diabatic model for generalized nonadiabatic instanton rates.
pub trait GeneralizedNaModel {
    /// Diabatic reactant potential and derivatives `(V_0(x), V_0'(x), V_0''(x))`.
    fn v0_jet(&self, x: f64) -> (f64, f64, f64);
    /// Diabatic product potential and derivatives `(V_1(x), V_1'(x), V_1''(x))`.
    fn v1_jet(&self, x: f64) -> (f64, f64, f64);
    /// Nuclear mass `m`.
    fn mass(&self) -> f64;
    /// Reduced Planck constant `hbar`.
    fn hbar(&self) -> f64;
    /// Representative reactant-well coordinate for initial-guess seeding.
    fn x_reactant_guess(&self) -> f64;
    /// Representative product-well coordinate for initial-guess seeding.
    fn x_product_guess(&self) -> f64;
    /// Whether `V_1(x) = V_0(-x)` (enables exact symmetry reduction across branches).
    fn is_symmetric(&self) -> bool {
        false
    }
}

/// Symmetric truncated double-harmonic scattering model of
/// Zarotiadis, Lawrence, and Richardson (2025), Appendix A:
///
/// - `V_0(x) = 0.5 * m * omega^2 * (x + x0)^2` for `x > -x0`, else `0`
/// - `V_1(x) = 0.5 * m * omega^2 * (x - x0)^2` for `x < x0`, else `0`
#[derive(Debug, Clone, Copy)]
pub struct ZarotiadisDoubleHarmonic {
    pub hbar: f64,
    pub mass: f64,
    pub omega: f64,
    pub x0: f64,
    pub beta: f64,
}

impl ZarotiadisDoubleHarmonic {
    /// Canonical parameters from Zarotiadis et al. (2025):
    /// `hbar = 1, m = 1, omega = 1, x0 = 4, beta = 6`.
    pub fn paper_default() -> Self {
        Self {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 4.0,
            beta: 6.0,
        }
    }

    /// Reorganization energy `lambda = 2 m omega^2 x0^2`.
    pub fn reorganization_energy(&self) -> f64 {
        2.0 * self.mass * self.omega * self.omega * self.x0 * self.x0
    }
}

impl GeneralizedNaModel for ZarotiadisDoubleHarmonic {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        let k = self.mass * self.omega * self.omega;
        if x > -self.x0 {
            let d = x + self.x0;
            (0.5 * k * d * d, k * d, k)
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let k = self.mass * self.omega * self.omega;
        if x < self.x0 {
            let d = x - self.x0;
            (0.5 * k * d * d, k * d, k)
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    fn mass(&self) -> f64 {
        self.mass
    }

    fn hbar(&self) -> f64 {
        self.hbar
    }

    fn x_reactant_guess(&self) -> f64 {
        -0.575 * self.x0
    }

    fn x_product_guess(&self) -> f64 {
        0.575 * self.x0
    }

    fn is_symmetric(&self) -> bool {
        true
    }
}
