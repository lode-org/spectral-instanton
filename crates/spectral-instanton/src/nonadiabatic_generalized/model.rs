//! Diabatic two-state models.

use crate::error::SiError;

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

/// Steps of a twentieth of the distance between the wells in the search for the minimum of
/// one.
const FARTHEST_WELL: usize = 40;

/// Minimum of a potential in reduced units.
#[derive(Debug, Clone, Copy)]
pub(super) struct Well {
    pub(super) value: f64,
    pub(super) frequency: f64,
}

/// A model in units with `m = hbar = beta hbar = 1`.
///
/// The length unit is `hbar sqrt(beta / m)`, the energy unit `1 / beta` and the
/// time unit `beta hbar`. Every tolerance of the solver is a pure number here,
/// so a change of the units of the model changes no decision. Positions count from the
/// crossing of the diabatic potentials, where the dividing surface has its centre.
#[derive(Clone, Copy)]
pub(super) struct Reduced<'a> {
    pub(super) model: &'a dyn GeneralizedNaModel,
    beta: f64,
    /// Length unit in the units of the model.
    pub(super) length: f64,
    /// Time unit `beta hbar` in the units of the model.
    pub(super) time: f64,
    /// Electronic coupling `beta Delta`.
    pub(super) coupling: f64,
    /// Minima of the reactant and of the product well.
    pub(super) wells: [f64; 2],
    /// Position in the model where the diabatic potentials cross.
    centre: f64,
    /// Distance between the two well guesses, the length scale of a path.
    span: f64,
}

/// Largest number of steps from the guess for a well to its minimum.
const LONGEST_DESCENT: usize = 200;

impl<'a> Reduced<'a> {
    pub(super) fn new(
        model: &'a dyn GeneralizedNaModel,
        beta: f64,
        delta: f64,
    ) -> Result<Self, SiError> {
        let positive = |value: f64| value > 0.0 && value.is_finite();
        for (name, value) in [
            ("beta", beta),
            ("delta", delta),
            ("the mass", model.mass()),
            ("hbar", model.hbar()),
        ] {
            if !positive(value) {
                return Err(SiError::value(format!(
                    "{name} must be positive and finite, found {value}"
                )));
            }
        }
        let length = model.hbar() * (beta / model.mass()).sqrt();
        let guesses = [
            model.x_reactant_guess() / length,
            model.x_product_guess() / length,
        ];
        if !(guesses[0] < guesses[1]) || guesses.iter().any(|x| !x.is_finite()) {
            return Err(SiError::value(
                "the reactant guess must lie on the left of the product guess",
            ));
        }
        let mut out = Self {
            model,
            beta,
            length,
            time: beta * model.hbar(),
            coupling: beta * delta,
            wells: guesses,
            centre: 0.0,
            span: guesses[1] - guesses[0],
        };
        let wells = [0, 1].map(|state| out.minimum(state, guesses[state]));
        if wells[0] < wells[1] {
            out.wells = wells;
        }
        if !model.is_symmetric() {
            let crossing = out.crossing(out.wells[0], out.wells[1]);
            out.centre = crossing * length;
            out.wells = out.wells.map(|x| x - crossing);
        }
        Ok(out)
    }

    /// Minimum of a diabatic potential downhill of `guess`, or `guess` when there is none
    /// within twice the distance between the guesses.
    ///
    /// A guess can lie on the other side of the crossing, and the search for a path that
    /// starts there ends in the well of the other state.
    fn minimum(&self, state: usize, guess: f64) -> f64 {
        let mut x = guess;
        for _ in 0..LONGEST_DESCENT {
            let [_, slope, curvature] = self.states(x)[state];
            let longest = 0.1 * self.span;
            let step = if curvature > 0.0 {
                (-slope / curvature).clamp(-longest, longest)
            } else {
                -longest * slope.signum() * f64::from(u8::from(slope != 0.0))
            };
            let next = x + step;
            if !next.is_finite() || (next - guess).abs() > 2.0 * self.span {
                return guess;
            }
            if step.abs() <= f64::EPSILON * self.span {
                return next;
            }
            x = next;
        }
        guess
    }

    /// Minimum of the reactant potential near the guess for its well, or `None` when there
    /// is none. The frequency is that on the side of the barrier.
    pub(super) fn reactant_well(&self) -> Option<Well> {
        let slope = |x: f64| self.states(x)[0][1];
        let step = 0.05 * self.span();
        let (mut low, mut high) = (self.wells[0], self.wells[0]);
        for _ in 0..FARTHEST_WELL {
            if slope(high) <= 0.0 {
                high += step;
            } else if slope(low) > 0.0 {
                low -= step;
            } else {
                break;
            }
        }
        if !(slope(low) <= 0.0 && slope(high) > 0.0) {
            return None;
        }
        loop {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                break;
            }
            if slope(middle) > 0.0 {
                high = middle;
            } else {
                low = middle;
            }
        }
        let [value, _, curvature] = self.states(high)[0];
        (curvature > 0.0).then(|| Well {
            value,
            frequency: curvature.sqrt(),
        })
    }

    /// Frequency of the wells when both are closed, the larger one of the two.
    ///
    /// A well is closed when its potential is above the crossing at the distance between the
    /// wells behind its minimum. The motion in an open one does not come back.
    pub(super) fn closed_frequency(&self) -> Option<f64> {
        let [reactant, product] = self.wells;
        let value = |x: f64, state: usize| self.states(x)[state][0];
        let (top, distance) = (value(0.0, 0), product - reactant);
        if value(reactant - distance, 0) <= top || value(product + distance, 1) <= top {
            return None;
        }
        let stiffness = self.states(reactant)[0][2].max(self.states(product)[1][2]);
        (stiffness > 0.0).then(|| stiffness.sqrt())
    }

    /// Energy of the reactant minimum above the product minimum.
    pub(super) fn bias(&self) -> f64 {
        let [reactant, product] = self.wells;
        self.states(reactant)[0][0] - self.states(product)[1][0]
    }

    /// Smallest value of the product potential within twice the distance between the guesses
    /// for the wells, in steps of a twentieth. A repulsive potential has no minimum.
    pub(super) fn lowest_product(&self) -> f64 {
        let step = 0.05 * self.span();
        (0..=FARTHEST_WELL)
            .map(|i| self.states(self.wells[1] + i as f64 * step)[1][0])
            .fold(f64::INFINITY, f64::min)
    }

    /// Energy of the crossing of the diabatic potentials above the higher of the two wells.
    pub(super) fn barrier(&self) -> f64 {
        let crossing = self.crossing(self.wells[0], self.wells[1]);
        let [reactant, product] = [0, 1].map(|state| self.states(self.wells[state])[state][0]);
        self.states(crossing)[0][0] - reactant.max(product)
    }

    /// Value, first and second derivative of both diabatic potentials.
    pub(super) fn states(&self, x: f64) -> [[f64; 3]; 2] {
        let scale = |(v, dv, ddv): (f64, f64, f64)| {
            [
                self.beta * v,
                self.beta * self.length * dv,
                self.beta * self.length * self.length * ddv,
            ]
        };
        let position = self.length * x + self.centre;
        [
            scale(self.model.v0_jet(position)),
            scale(self.model.v1_jet(position)),
        ]
    }

    /// Position in `[low, high]` where the diabatic potentials cross, or the end with
    /// the smaller gap when they do not. A crossing between the wells comes first.
    pub(super) fn crossing(&self, low: f64, high: f64) -> f64 {
        let gap = |x: f64| {
            let [reactant, product] = self.states(x);
            reactant[0] - product[0]
        };
        let wells = self.wells.map(|x| x.clamp(low, high));
        for [mut a, mut b] in [wells, [low, high]] {
            if !(gap(a) <= 0.0 && gap(b) >= 0.0) {
                continue;
            }
            loop {
                let middle = 0.5 * (a + b);
                let excess = gap(middle);
                if excess == 0.0 || middle <= a || middle >= b {
                    return middle;
                } else if excess < 0.0 {
                    a = middle;
                } else {
                    b = middle;
                }
            }
        }
        if gap(low).abs() < gap(high).abs() {
            low
        } else {
            high
        }
    }

    pub(super) fn hbar(&self) -> f64 {
        self.model.hbar()
    }

    pub(super) fn span(&self) -> f64 {
        self.span
    }

    /// Position in the model where the diabatic potentials cross.
    pub(super) fn centre(&self) -> f64 {
        self.centre
    }
}
