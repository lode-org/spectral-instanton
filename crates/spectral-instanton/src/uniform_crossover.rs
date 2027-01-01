//! Opt-in uniform rate through the crossover.
//!
//! Standard instanton theory stops at `β_c = 2π/ω_b`, and the parabolic
//! barrier rate has a pole there. Lawrence's Bleistein connection (J. Chem.
//! Phys. 161, 184115 (2024), Eq. (51); [`10.1063/5.0237368`](https://doi.org/10.1063/5.0237368))
//! joins them with a complementary error function, which is the parabolic-cylinder
//! connection for an endpoint coalescence. The sum is one expression on both
//! sides of `T_c`. It is not a splice of the two formulas.
//!
//! The static saddle jet supplies the branch. `J_2` is the barrier curvature.
//! `J_3` and `J_4` fix the effective quartic of the soft Matsubara amplitude
//! after the constant shift and the cubic-driven second harmonic are
//! eliminated. A non-positive quartic is a first-order collapse and is
//! refused: the erfc connection assumes the orbit shrinks smoothly onto the
//! saddle. The opening `s_2 = d²ΔS/dβ²` at collapse cancels the parabolic
//! pole. On this Eckart family the jet, with that second harmonic kept,
//! and the reduced action give the same `s_2`.
//!
//! The Eckart family is the repository barrier `V‡ = 1`, opacity `γ`, product
//! asymptote `A ∈ [0, 1)`, with the reduced action used by
//! `certify/beyond_rpi_scoreboard.py`. Calling this module does not change
//! [`crate::cold_ln_kappa`] or [`crate::semiclassical_eckart_rate`].

use crate::gamma2::eckart_penetration;
use crate::jet::FluctuationJet;
use crate::spectral::PI;
use maryada::{Interval, IntervalOps};

/// Why the uniform connection was not evaluated.
#[derive(Debug, Clone, PartialEq)]
pub enum UniformRefusal {
    /// A coordinate, opacity, ratio, or intermediate was not finite.
    NonFinite { what: &'static str },
    /// The product asymptote is outside `[0, 1)`.
    Asymptote { value: f64 },
    /// Opacity is not positive, so `β_c` is not defined.
    Opacity { value: f64 },
    /// `T/T_c` is not positive.
    Ratio { value: f64 },
    /// The soft-mode quartic does not open a smooth second-order branch.
    FirstOrder { effective_quartic: f64 },
    /// The instanton, and the perturbative correction on it, exist only below `T_c`.
    AboveCrossover { ratio: f64 },
    /// The alternating orbit tail did not fall under roundoff before `n` left `f64`.
    OrbitTail { order: u32, term: f64 },
    /// `T/T_c > 2` has no pole certificate. The leading logarithm is not the quantum correction.
    Uncontrolled { ratio: f64 },
    /// A reduced-action root left the interval above the product asymptote.
    ActionRoot,
    /// `J_2` contains zero, so the Gaussian jet series has its crossover pole.
    Curvature,
    /// A jet component is an interval rather than a point value.
    Enclosure { what: &'static str },
    /// The jet does not reach the derivative this connection needs.
    JetOrder { order: usize },
}

impl std::fmt::Display for UniformRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UniformRefusal::NonFinite { what } => write!(f, "{what} is not finite"),
            UniformRefusal::Asymptote { value } => {
                write!(f, "Eckart asymptote {value} is outside [0, 1)")
            }
            UniformRefusal::Opacity { value } => write!(f, "opacity {value} is not positive"),
            UniformRefusal::Ratio { value } => write!(f, "T/Tc {value} is not positive"),
            UniformRefusal::FirstOrder { effective_quartic } => write!(
                f,
                "effective quartic {effective_quartic} is not a smooth second-order collapse"
            ),
            UniformRefusal::AboveCrossover { ratio } => {
                write!(f, "T/Tc {ratio} is not below the crossover")
            }
            UniformRefusal::OrbitTail { order, term } => {
                write!(f, "orbit tail at n={order} was still {term}")
            }
            UniformRefusal::Uncontrolled { ratio } => write!(
                f,
                "T/Tc {ratio} is above the pole neighborhood where the logarithm is certified"
            ),
            UniformRefusal::ActionRoot => write!(f, "the reduced-action root was not bracketed"),
            UniformRefusal::Curvature => {
                write!(f, "the saddle curvature contains zero")
            }
            UniformRefusal::Enclosure { what } => write!(f, "{what} is an enclosure, not a point"),
            UniformRefusal::JetOrder { order } => {
                write!(f, "the saddle jet stops before derivative {order}")
            }
        }
    }
}

impl std::error::Error for UniformRefusal {}

/// Eckart barrier in the normalization `V‡ = 1`, `ℏ = 1`.
#[derive(Debug, Clone, Copy)]
pub struct EckartFamily {
    asymptote: f64,
    opacity: f64,
    shape: f64,
    beta_c: f64,
    coefficient: f64,
}

/// One temperature on the uniform, instanton, and RPI+PC columns.
#[derive(Debug, Clone, Copy)]
pub struct CrossoverRow {
    pub ratio: f64,
    pub uniform_ln_kappa: f64,
    pub instanton_ln_kappa: Option<f64>,
    pub rpi_pc_ln_kappa: Option<f64>,
    pub jet_opening: f64,
    pub action_opening: f64,
}

struct OrbitPoint {
    delta_s: f64,
    /// `W''(E)` at the one-orbit energy.
    w2: f64,
}

fn gt(left: f64, right: f64) -> bool {
    left.partial_cmp(&right) == Some(std::cmp::Ordering::Greater)
}

fn ge(left: f64, right: f64) -> bool {
    matches!(
        left.partial_cmp(&right),
        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
    )
}

fn lt(left: f64, right: f64) -> bool {
    left.partial_cmp(&right) == Some(std::cmp::Ordering::Less)
}

fn finite(value: f64, what: &'static str) -> Result<f64, UniformRefusal> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(UniformRefusal::NonFinite { what })
    }
}

impl EckartFamily {
    /// `asymptote` is the product energy `A`. `opacity` is `γ`.
    pub fn new(asymptote: f64, opacity: f64) -> Result<Self, UniformRefusal> {
        if !asymptote.is_finite() {
            return Err(UniformRefusal::NonFinite {
                what: "Eckart asymptote",
            });
        }
        if asymptote < 0.0 || asymptote >= 1.0 {
            return Err(UniformRefusal::Asymptote { value: asymptote });
        }
        if !opacity.is_finite() {
            return Err(UniformRefusal::NonFinite {
                what: "Eckart opacity",
            });
        }
        if opacity <= 0.0 {
            return Err(UniformRefusal::Opacity { value: opacity });
        }
        let shape = 2.0 - asymptote + 2.0 * (1.0 - asymptote).sqrt();
        let length = opacity / (PI * shape.sqrt());
        let beta_c = PI * length * (1.0 + 1.0 / (1.0 - asymptote).sqrt());
        let coefficient = 2.0 * opacity / shape.sqrt();
        finite(shape, "Eckart shape")?;
        finite(length, "Eckart length")?;
        finite(beta_c, "crossover period")?;
        finite(coefficient, "reduced-action scale")?;
        Ok(Self {
            asymptote,
            opacity,
            shape,
            beta_c,
            coefficient,
        })
    }

    pub fn beta_c(self) -> f64 {
        self.beta_c
    }

    pub fn opacity(self) -> f64 {
        self.opacity
    }

    /// Static fluctuation jet `J_0 … J_4` at the barrier top.
    ///
    /// `J_2` is the bare curvature. The Matsubara spring is not included:
    /// at `β_c` that spring cancels `J_2`, and [`crate::resurgence::Series::from_jet`]
    /// refuses the resulting zero eigenvalue. The erfc connection is the
    /// replacement for that refusal.
    pub fn saddle_jet(self) -> Result<FluctuationJet, UniformRefusal> {
        let omega = 2.0 * PI / self.beta_c;
        let height_gap = self.shape * self.shape - self.asymptote * self.asymptote;
        if !gt(height_gap, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let alpha2 = omega * omega * 8.0 * self.shape.powi(3) / (height_gap * height_gap);
        let alpha = alpha2.sqrt();
        let u_star = (self.asymptote + self.shape) / (2.0 * self.shape);
        let peak = u_star * (1.0 - u_star);
        let curvature = -2.0 * self.shape * alpha2 * peak * peak;
        let cubic = 6.0 * alpha.powi(3) * peak * peak * self.asymptote;
        let quartic = -2.0
            * alpha2
            * alpha2
            * peak
            * peak
            * (9.0 * self.asymptote * self.asymptote - 2.0 * self.shape * self.shape)
            / self.shape;
        finite(curvature, "saddle curvature")?;
        finite(cubic, "saddle cubic")?;
        finite(quartic, "saddle quartic")?;
        Ok(FluctuationJet {
            derivatives: vec![
                Interval::new(1.0, 1.0),
                Interval::ZERO,
                Interval::new(curvature, curvature),
                Interval::new(cubic, cubic),
                Interval::new(quartic, quartic),
            ],
            epsilon: 1.0,
        })
    }

    /// Opening `s_2` implied by the jet's effective quartic.
    pub fn jet_opening(self) -> Result<f64, UniformRefusal> {
        let jet = self.saddle_jet()?;
        opening_from_jet(&jet, self.beta_c)
    }

    /// `d²ΔS/dβ²` at the barrier top, from the reduced action.
    pub fn action_opening(self) -> Result<f64, UniformRefusal> {
        let (w2, _) = self.top_derivatives()?;
        finite(1.0 / w2, "action opening")
    }

    fn top_derivatives(self) -> Result<(f64, f64), UniformRefusal> {
        let (w2, w3) = action_derivatives(self.coefficient, self.asymptote, 1.0)?;
        Ok((w2, w3))
    }

    /// Uniform `ln κ` at `temperature_over_crossover = T/T_c`.
    pub fn uniform_ln_kappa(self, temperature_over_crossover: f64) -> Result<f64, UniformRefusal> {
        let ratio = positive_ratio(temperature_over_crossover)?;
        let opening = self.jet_opening()?;
        if !gt(opening, 0.0) {
            return Err(UniformRefusal::FirstOrder {
                effective_quartic: opening,
            });
        }
        let beta = self.beta_c / ratio;
        let z = finite(beta / self.beta_c, "reduced period")?;
        // The accuracy certificate is agreement with the local expansion about
        // the nearest positive integer. That integer is absent for `z < 1/2`
        // (`T/T_c > 2`). The direct sum is still a finite floating-point value
        // there, and on this family its logarithm takes the opposite sign from
        // the exact thermal correction once the omitted high-temperature piece
        // dominates. A bare logarithm is refused rather than returned.
        if regular_parabolic(z) {
            return Err(UniformRefusal::Uncontrolled { ratio });
        }
        match self.uniform_kappa(beta) {
            Ok(kappa) if gt(kappa, 0.0) && self.direct_sum_accurate(beta, kappa) => {
                finite(rgsafemath_core::ln_certified(kappa), "uniform ln kappa")
            }
            // A cancelled sum is `NonFinite` or an `OrbitTail` that grows. The
            // stable pair is the same formula with the pole removed.
            Ok(_) | Err(UniformRefusal::NonFinite { .. } | UniformRefusal::OrbitTail { .. }) => {
                self.uniform_ln_stable(beta)
            }
            Err(error) => Err(error),
        }
    }

    /// Leading instanton `ln κ`. Refused at and above the crossover.
    pub fn instanton_ln_kappa(
        self,
        temperature_over_crossover: f64,
    ) -> Result<f64, UniformRefusal> {
        let ratio = positive_ratio(temperature_over_crossover)?;
        if ratio >= 1.0 {
            return Err(UniformRefusal::AboveCrossover { ratio });
        }
        let beta = self.beta_c / ratio;
        let point = self.orbit_at(beta)?;
        finite(
            rgsafemath_core::ln_certified(beta)
                + point.delta_s
                + 0.5 * rgsafemath_core::ln_certified(2.0 * PI / point.w2),
            "instanton ln kappa",
        )
    }

    /// RPI+PC `ln κ` where that correction is defined on this barrier.
    ///
    /// Symmetric barriers use [`eckart_penetration`], the correction already
    /// on the develop instanton. Asymmetric barriers use the same Laplace
    /// `Γ_1` as `certify/beyond_rpi_scoreboard.py`. Both refuse at and above
    /// the crossover, where the correction's steepest-descent saddle is not
    /// below the barrier.
    pub fn rpi_pc_ln_kappa(self, temperature_over_crossover: f64) -> Result<f64, UniformRefusal> {
        let ratio = positive_ratio(temperature_over_crossover)?;
        let instanton = self.instanton_ln_kappa(ratio)?;
        let correction = if self.asymptote == 0.0 {
            let width = self.opacity / (PI * 2.0_f64.sqrt());
            eckart_penetration(1.0, width, 1.0, 1.0 / ratio)
                .map_err(|_| UniformRefusal::AboveCrossover { ratio })?
        } else {
            self.laplace_gamma(self.beta_c / ratio)?
        };
        finite(instanton + correction, "RPI+PC ln kappa")
    }

    pub fn row(self, temperature_over_crossover: f64) -> Result<CrossoverRow, UniformRefusal> {
        let ratio = positive_ratio(temperature_over_crossover)?;
        let uniform_ln_kappa = self.uniform_ln_kappa(ratio)?;
        let instanton_ln_kappa = match self.instanton_ln_kappa(ratio) {
            Ok(value) => Some(value),
            Err(UniformRefusal::AboveCrossover { .. }) => None,
            Err(error) => return Err(error),
        };
        let rpi_pc_ln_kappa = match self.rpi_pc_ln_kappa(ratio) {
            Ok(value) => Some(value),
            Err(UniformRefusal::AboveCrossover { .. }) => None,
            Err(error) => return Err(error),
        };
        Ok(CrossoverRow {
            ratio,
            uniform_ln_kappa,
            instanton_ln_kappa,
            rpi_pc_ln_kappa,
            jet_opening: self.jet_opening()?,
            action_opening: self.action_opening()?,
        })
    }

    fn uniform_kappa(self, beta: f64) -> Result<f64, UniformRefusal> {
        let z = finite(beta / self.beta_c, "reduced period")?;
        let on_pole = z > 0.0 && z == z.trunc();
        let mut kappa = if on_pole {
            0.0
        } else {
            let parabolic = PI * z / rgsafemath_core::sin_certified(PI * z);
            finite(parabolic, "parabolic barrier rate")?
        };
        let mut n = 1u32;
        let mut previous = f64::INFINITY;
        let mut passed = false;
        loop {
            let term = self.orbit_term(beta, n, on_pole)?;
            kappa = finite(kappa + term, "uniform accumulator")?;
            let gap = n as f64 * self.beta_c - beta;
            if gap > 0.0 {
                passed = true;
            }
            let abs_term = term.abs();
            if passed && abs_term <= f64::EPSILON * (1.0 + kappa.abs()) && abs_term <= previous {
                break;
            }
            // The tail alternates and falls as 1/n². Growth is a failed cancellation,
            // not a reason to keep walking until `n` leaves `f64`.
            if passed && previous.is_finite() && abs_term > previous * 2.0 {
                return Err(UniformRefusal::OrbitTail { order: n, term });
            }
            if (n as f64) >= 1.0 / f64::EPSILON {
                return Err(UniformRefusal::OrbitTail { order: n, term });
            }
            previous = abs_term;
            n = n
                .checked_add(1)
                .ok_or(UniformRefusal::OrbitTail { order: n, term })?;
        }
        finite(kappa, "uniform kappa")
    }

    fn orbit_term(self, beta: f64, n: u32, on_pole: bool) -> Result<f64, UniformRefusal> {
        let sign = orbit_sign(n);
        let theta = beta / n as f64;
        if !theta.is_finite() || !gt(theta, 0.0) {
            return Err(UniformRefusal::NonFinite {
                what: "orbit period",
            });
        }
        let pole = n as f64 * self.beta_c;
        // `β/n == β_c` misses when `T/T_c = 1/n` is not a dyadic. The solver
        // then returns the barrier itself, and `ΔS = 0` is that collapsed orbit.
        if on_pole && theta == self.beta_c {
            return self.collapsed_connection(n);
        }
        let point = self.orbit_at(theta)?;
        let delta_n = n as f64 * point.delta_s;
        if delta_n == 0.0 {
            return self.collapsed_connection(n);
        }
        if !gt(delta_n, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let phi = delta_n.sqrt();
        let bare = beta * (2.0 * PI / point.w2).sqrt() / (n as f64).sqrt();
        finite(bare, "orbit bare prefactor")?;
        let below = beta > pole;
        if below {
            let kappa_n = bare * rgsafemath_core::exp_certified(delta_n);
            finite(kappa_n, "orbit instanton weight")?;
            let boundary = sign * bare / (2.0 * phi * PI.sqrt());
            let erfc_term = sign * kappa_n * rgsafemath_core::erfc_certified(-phi) / 2.0;
            finite(boundary + erfc_term, "orbit connection")
        } else {
            // Above this orbit's own crossover the boundary and the erfc
            // asymptotic share a leading `1/(φ √π)` piece. Subtracting them
            // after the fact overflows; the gap is the connection.
            above_connection(sign, bare, phi)
        }
    }

    /// Lawrence's finite pair plus half the collapsed instanton, at `ΔS_n = 0`.
    fn collapsed_connection(self, n: u32) -> Result<f64, UniformRefusal> {
        let (w2, w3) = self.top_derivatives()?;
        let s2 = 1.0 / w2;
        let s3 = w3 / (w2 * w2 * w2);
        let kappa_n = (n as f64).sqrt() * self.beta_c * (2.0 * PI * s2).sqrt();
        let sign = orbit_sign(n);
        let pair = sign * self.beta_c * s3 / (3.0 * s2);
        finite(pair + sign * kappa_n / 2.0, "crossover orbit")
    }

    fn orbit_at(self, beta: f64) -> Result<OrbitPoint, UniformRefusal> {
        let energy = self.invert_period(beta)?;
        let action = self.reduced_action(energy)?;
        let (w2, _) = action_derivatives(self.coefficient, self.asymptote, energy)?;
        if !gt(w2, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let direct = beta * (1.0 - energy) - action;
        // Both `β(1-E)` and `W(E)` cancel near the barrier. The error is an ulp
        // of the terms before that cancellation, not an ulp of the gap.
        let roots = energy.sqrt() + (energy - self.asymptote).sqrt();
        let scale = beta.abs() * (1.0 + energy.abs())
            + 2.0 * self.opacity
            + self.coefficient.abs() * roots.abs();
        let delta_s = if direct.is_finite() && gt(direct, f64::EPSILON * scale) {
            direct
        } else {
            // The subtraction has lost the gap. The on-shell identity is
            // `ΔS = (c/2) (1-E)² Q(E)` and does not cancel.
            self.stable_gap(energy)?
        };
        if !gt(delta_s, 0.0) && delta_s != 0.0 {
            return Err(UniformRefusal::ActionRoot);
        }
        Ok(OrbitPoint { delta_s, w2 })
    }

    /// `√E + √(E-A)` solves `p⁴ - (4/q) p³ - A² = 0` with `q = 2β/c`.
    fn closed_energy(self, beta: f64) -> Result<f64, UniformRefusal> {
        let q = finite(2.0 * beta / self.coefficient, "period quotient")?;
        if !gt(q, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let target = finite(4.0 / q, "period quotient")?;
        let mut p = target;
        let mut previous = f64::INFINITY;
        loop {
            let p2 = p * p;
            let value = p2 * p2 - target * p2 * p - self.asymptote * self.asymptote;
            let slope = 4.0 * p2 * p - 3.0 * target * p2;
            if !value.is_finite() || !slope.is_finite() || slope == 0.0 {
                return Err(UniformRefusal::ActionRoot);
            }
            let step = value / slope;
            if !step.is_finite() || step.abs() >= previous {
                break;
            }
            if step.abs() <= f64::EPSILON * p.abs() {
                break;
            }
            let next = p - step;
            if !next.is_finite() || !gt(next, 0.0) {
                return Err(UniformRefusal::ActionRoot);
            }
            previous = step.abs();
            p = next;
        }
        if !gt(p, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let root_gap = self.asymptote / p;
        let root = 0.5 * (p + root_gap);
        let energy = root * root;
        if !energy.is_finite() || !gt(energy, self.asymptote) {
            return Err(UniformRefusal::ActionRoot);
        }
        Ok(energy)
    }

    /// `ΔS = (c/2) (1-E)² Q(E)` along `period(E) = β`. Exact, and stable at the barrier.
    fn stable_gap(self, energy: f64) -> Result<f64, UniformRefusal> {
        let eps = 1.0 - energy;
        if eps == 0.0 {
            return Ok(0.0);
        }
        let root_e = energy.sqrt();
        let root_a = (energy - self.asymptote).sqrt();
        let root_top = (1.0 - self.asymptote).sqrt();
        if !root_e.is_finite()
            || !root_a.is_finite()
            || !root_top.is_finite()
            || root_e == 0.0
            || root_a == 0.0
            || root_top == 0.0
        {
            return Err(UniformRefusal::ActionRoot);
        }
        let left = 1.0 / (root_e * (1.0 + root_e) * (1.0 + root_e));
        let right = 1.0 / (root_a * (root_top + root_a) * (root_top + root_a));
        finite(
            0.5 * self.coefficient * eps * eps * (left + right),
            "action gap",
        )
    }

    fn invert_period(self, beta: f64) -> Result<f64, UniformRefusal> {
        if let Ok(energy) = self.closed_energy(beta) {
            if let Ok((period, w2)) = period_and_curvature(self.coefficient, self.asymptote, energy)
            {
                let resid = (period - beta).abs();
                let ulp_period = w2 * f64::EPSILON * energy.abs();
                if resid <= 16.0 * f64::EPSILON * (1.0 + beta)
                    || (ulp_period.is_finite() && resid <= ulp_period)
                {
                    return finite(energy, "orbit energy");
                }
            }
        }
        // `period(E) = -W'(E)` falls from +∞ just above the asymptote to 0 at infinity.
        // The symmetric seed `(c/β)²` lies above `A = 0`. For an endothermic barrier
        // that seed falls below `A` once `β > c/√A`, so the bracket has to be lifted
        // before it is expanded.
        let span = (self.coefficient / beta).powi(2);
        if !span.is_finite() {
            return Err(UniformRefusal::ActionRoot);
        }
        let mut corrected = false;
        let mut high = span;
        if !gt(high, self.asymptote) {
            high = self.asymptote + span;
            if !gt(high, self.asymptote) {
                high = self.asymptote + self.asymptote;
            }
            if !high.is_finite() || !gt(high, self.asymptote) {
                return Err(UniformRefusal::ActionRoot);
            }
            corrected = true;
        }
        let mut low = self.asymptote;
        while gt(period_of(self.coefficient, self.asymptote, high)?, beta) {
            low = high;
            let gap = high - self.asymptote;
            high = if corrected {
                self.asymptote + gap + gap
            } else {
                high * 2.0
            };
            if !high.is_finite() || !gt(high, low) {
                return Err(UniformRefusal::ActionRoot);
            }
        }
        let mut energy = if low > self.asymptote {
            0.5 * (low + high)
        } else {
            high
        };
        let mut previous_width = f64::INFINITY;
        loop {
            let measured = energy;
            let (period, w2) = period_and_curvature(self.coefficient, self.asymptote, measured)?;
            if (period - beta).abs() <= 16.0 * f64::EPSILON * (1.0 + beta) {
                return finite(measured, "orbit energy");
            }
            // `d(period)/dE = -W''`. Newton for `period(E) = beta` is
            // `E + (period - beta) / W''`.
            let next = measured + (period - beta) / w2;
            if period > beta {
                low = measured;
            } else {
                high = measured;
            }
            let width = high - low;
            let collapsed = !gt(width, 0.0) || ge(width, previous_width);
            if !collapsed {
                previous_width = width;
                energy = if next.is_finite() && next > low && next < high {
                    next
                } else if low > self.asymptote {
                    0.5 * (low + high)
                } else {
                    let mid = 0.5 * (self.asymptote + high);
                    if !gt(mid, self.asymptote) || mid == high {
                        measured
                    } else {
                        mid
                    }
                };
                if energy != low && energy != high && energy != measured {
                    continue;
                }
            }
            // The bracket has no representable point closer to the root.
            // `|period - β|` is then at most `|W''|` times one ulp of `E`.
            let ulp_period = w2 * f64::EPSILON * measured.abs();
            if ulp_period.is_finite() && (period - beta).abs() <= ulp_period {
                return finite(measured, "orbit energy");
            }
            return Err(UniformRefusal::ActionRoot);
        }
    }

    fn reduced_action(self, energy: f64) -> Result<f64, UniformRefusal> {
        let gap = energy - self.asymptote;
        if !(gt(energy, 0.0) && gt(gap, 0.0)) {
            return Err(UniformRefusal::ActionRoot);
        }
        let action = 2.0 * self.opacity - self.coefficient * (energy.sqrt() + gap.sqrt());
        finite(action, "reduced action")
    }

    fn laplace_gamma(self, beta: f64) -> Result<f64, UniformRefusal> {
        let energy = self.invert_period(beta)?;
        if energy >= 1.0 {
            return Err(UniformRefusal::AboveCrossover {
                ratio: self.beta_c / beta,
            });
        }
        let (_w2, w3, w4) = action_derivatives_fourth(self.coefficient, self.asymptote, energy)?;
        let (w2, _) = action_derivatives(self.coefficient, self.asymptote, energy)?;
        let w2_sq = w2 * w2;
        let gamma = PI * PI / (4.0 * self.opacity) - w4 / (8.0 * w2_sq)
            + 5.0 * w3 * w3 / (24.0 * w2_sq * w2);
        finite(gamma, "Laplace gamma_1")
    }

    /// The direct sum is kept when its parabolic-plus-boundary pair agrees with
    /// the cancellation-free pair to within the direct evaluation's own error.
    fn direct_sum_accurate(self, beta: f64, kappa: f64) -> bool {
        let z = beta / self.beta_c;
        if !z.is_finite() || !gt(z, 0.0) || !kappa.is_finite() {
            return false;
        }
        if z == z.trunc() {
            return true;
        }
        // The parabolic poles are the positive integers. On `(0, 1/2)` the
        // nearest integer is 0, `sin(πz)` stays order one, and the direct sum
        // has no cancellation for a local expansion to remove.
        if regular_parabolic(z) {
            return true;
        }
        let n = nearest_orbit(z);
        let Ok(stable) = self.stable_pair(z, n) else {
            return false;
        };
        let Ok(direct) = self.direct_focused_pair(beta, n) else {
            return false;
        };
        let sine = rgsafemath_core::sin_certified(PI * z);
        if sine == 0.0 || !sine.is_finite() {
            return false;
        }
        let parabolic = PI * z / sine;
        if !parabolic.is_finite() {
            return false;
        }
        let direct_err = f64::EPSILON * (parabolic.abs() + (direct - parabolic).abs());
        let tol = direct_err + f64::EPSILON * (1.0 + stable.abs());
        // Agreement inside a huge cancellation bound does not make the sum accurate.
        direct_err <= f64::EPSILON * (1.0 + kappa.abs()) && (direct - stable).abs() <= tol
    }

    fn direct_focused_pair(self, beta: f64, n: u32) -> Result<f64, UniformRefusal> {
        let z = beta / self.beta_c;
        let delta = z - n as f64;
        if delta == 0.0 || !delta.is_finite() {
            return Err(UniformRefusal::ActionRoot);
        }
        let sine = rgsafemath_core::sin_certified(PI * z);
        if sine == 0.0 {
            return Err(UniformRefusal::NonFinite {
                what: "parabolic barrier rate",
            });
        }
        let parabolic = finite(PI * z / sine, "parabolic barrier rate")?;
        let theta = beta / n as f64;
        let point = self.orbit_at(theta)?;
        let delta_n = n as f64 * point.delta_s;
        if !gt(delta_n, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let bare = beta * (2.0 * PI / point.w2).sqrt() / (n as f64).sqrt();
        let weight = finite(bare / (4.0 * PI * delta_n).sqrt(), "boundary weight")?;
        let sign = orbit_sign(n);
        let side = if gt(delta, 0.0) { 1.0 } else { -1.0 };
        finite(parabolic + sign * side * weight, "direct pair")
    }

    /// `κ_pb` plus the focused orbit's boundary, with the pole removed analytically.
    ///
    /// `π z / sin(π z) = (-1)^n z/δ + κ_rest(δ)`, and the boundary cancels `z/δ`.
    /// The regular factor is `π/sin(πδ) - 1/δ`. The boundary's finite piece is the
    /// power series of Lawrence Eqs. (56)–(60).
    fn stable_pair(self, z: f64, n: u32) -> Result<f64, UniformRefusal> {
        let delta = z - n as f64;
        let parity = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        if delta == 0.0 {
            return self.lawrence_finite_pair(n);
        }
        let regular = regular_csc(delta)?;
        let corr = self.boundary_correction(n, delta)?;
        finite(
            parity * z * regular.value + parity * (1.0 + corr),
            "stable pair",
        )
    }

    fn lawrence_finite_pair(self, n: u32) -> Result<f64, UniformRefusal> {
        let (w2, w3) = self.top_derivatives()?;
        let s2 = finite(1.0 / w2, "action opening")?;
        let s3 = finite(w3 / (w2 * w2 * w2), "action skew")?;
        finite(
            orbit_sign(n) * self.beta_c * s3 / (3.0 * s2),
            "crossover pair",
        )
    }

    fn collapsed_half(self, n: u32) -> Result<f64, UniformRefusal> {
        let (w2, _) = self.top_derivatives()?;
        let s2 = finite(1.0 / w2, "action opening")?;
        let kappa_n = (n as f64).sqrt() * self.beta_c * (2.0 * PI * s2).sqrt();
        finite(orbit_sign(n) * kappa_n / 2.0, "collapsed half")
    }

    fn boundary_correction(self, n: u32, delta: f64) -> Result<f64, UniformRefusal> {
        let eta = self.beta_c * delta / n as f64;
        let series = self.correction_series(eta)?;
        let theta = self.beta_c * (n as f64 + delta) / n as f64;
        if let Ok(point) = self.orbit_at(theta) {
            let delta_n = n as f64 * point.delta_s;
            if gt(delta_n, 0.0) {
                let bare = (n as f64 + delta) * self.beta_c * (2.0 * PI / point.w2).sqrt()
                    / (n as f64).sqrt();
                let weight = bare / (4.0 * PI * delta_n).sqrt();
                if weight.is_finite() {
                    let direct = (n as f64 - delta.abs() * weight) / delta;
                    let direct_err = f64::EPSILON * weight;
                    if direct.is_finite() && direct_err <= series.remainder {
                        return Ok(direct);
                    }
                }
            }
        }
        Ok(series.value)
    }

    fn correction_series(self, eta: f64) -> Result<Estimate, UniformRefusal> {
        let (w2, w3) = self.top_derivatives()?;
        let s2 = finite(1.0 / w2, "action opening")?;
        let s3 = finite(w3 / (w2 * w2 * w2), "action skew")?;
        let collapse = finite(-1.0 - self.beta_c * s3 / (3.0 * s2), "collapse correction")?;
        if eta == 0.0 {
            return Ok(Estimate {
                value: collapse,
                remainder: 0.0,
            });
        }
        let mut degree = 4usize;
        let mut best: Option<Estimate> = None;
        while let Ok(built) = self.correction_degree(eta, degree, collapse) {
            let keep = match &best {
                None => true,
                Some(previous) => built.remainder < previous.remainder,
            };
            if !keep {
                break;
            }
            let done = built.remainder <= f64::EPSILON * (1.0 + built.value.abs());
            best = Some(built);
            if done {
                break;
            }
            degree = degree.checked_add(2).ok_or(UniformRefusal::NonFinite {
                what: "action series",
            })?;
            if (degree as f64) >= 1.0 / f64::EPSILON {
                break;
            }
        }
        best.ok_or(UniformRefusal::NonFinite {
            what: "action series",
        })
    }

    fn correction_degree(
        self,
        eta: f64,
        degree: usize,
        collapse: f64,
    ) -> Result<Estimate, UniformRefusal> {
        let eta_of_u = self.period_shift_series(degree)?;
        let u_of_eta = revert_series(&eta_of_u, degree)?;
        let delta_u = self.gap_series_in_energy(degree)?;
        let delta_eta = delta_u.compose(&u_of_eta, degree);
        let w2_eta = self.curvature_series(degree)?.compose(&u_of_eta, degree);
        let theta_eta = self.period_series(degree)?.compose(&u_of_eta, degree);
        // Δ/η² starts at the quadratic coefficient.
        if delta_eta.coeff(2) == 0.0 {
            return Err(UniformRefusal::ActionRoot);
        }
        let over = Poly(delta_eta.0.iter().skip(2).copied().collect());
        let phi =
            (Poly::constant(2.0).mul(&w2_eta, degree).mul(&over, degree)).sqrt_series(degree)?;
        let f = theta_eta.div_series(&Poly::constant(self.beta_c).mul(&phi, degree), degree)?;
        // corr = β_c (1-f)/η, and 1-f starts at order 1.
        let mut value = 0.0;
        let mut power = 1.0;
        let mut previous = f64::INFINITY;
        let mut remainder = f64::INFINITY;
        let mut k = 1usize;
        while k < degree {
            let one_minus = if k == 0 { 0.0 } else { -f.coeff(k) };
            let term = self.beta_c * one_minus * power;
            if !term.is_finite() {
                break;
            }
            let abs_term = term.abs();
            if abs_term > previous {
                remainder = abs_term;
                break;
            }
            value += term;
            previous = abs_term;
            remainder = abs_term;
            power *= eta;
            if !power.is_finite() {
                break;
            }
            k += 1;
        }
        // The constant is the Laurent limit. The series supplies the deviation.
        let series_constant = self.beta_c * (-f.coeff(1));
        let deviation = value - series_constant;
        let value = finite(collapse + deviation, "boundary correction")?;
        Ok(Estimate { value, remainder })
    }

    fn period_shift_series(self, degree: usize) -> Result<Poly, UniformRefusal> {
        let mut coeff = vec![0.0; degree];
        let mut fact = 1.0;
        for (k, slot) in coeff.iter_mut().enumerate().skip(1) {
            fact *= k as f64;
            let deriv = 0.5
                * self.coefficient
                * (falling_power(0.0, -0.5, k)? + falling_power(self.asymptote, -0.5, k)?);
            let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            *slot = finite(deriv * sign / fact, "period series")?;
        }
        Ok(Poly(coeff))
    }

    fn period_series(self, degree: usize) -> Result<Poly, UniformRefusal> {
        let mut shift = self.period_shift_series(degree)?;
        shift.0[0] = self.beta_c;
        Ok(shift)
    }

    fn gap_series_in_energy(self, degree: usize) -> Result<Poly, UniformRefusal> {
        let theta = self.period_series(degree)?;
        let mut action = vec![0.0; degree];
        let mut fact = 1.0;
        for (k, slot) in action.iter_mut().enumerate().skip(1) {
            fact *= k as f64;
            let deriv = -self.coefficient
                * (falling_power(0.0, 0.5, k)? + falling_power(self.asymptote, 0.5, k)?);
            let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            *slot = finite(deriv * sign / fact, "action series")?;
        }
        let u = Poly::monomial(degree);
        Ok(theta.mul(&u, degree).sub(&Poly(action), degree))
    }

    fn curvature_series(self, degree: usize) -> Result<Poly, UniformRefusal> {
        let mut coeff = vec![0.0; degree];
        let mut fact = 1.0;
        for (k, slot) in coeff.iter_mut().enumerate() {
            if k > 0 {
                fact *= k as f64;
            }
            let deriv = 0.25
                * self.coefficient
                * (falling_power(0.0, -1.5, k)? + falling_power(self.asymptote, -1.5, k)?);
            let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            let divisor = if k == 0 { 1.0 } else { fact };
            *slot = finite(deriv * sign / divisor, "curvature series")?;
        }
        Ok(Poly(coeff))
    }

    fn uniform_ln_stable(self, beta: f64) -> Result<f64, UniformRefusal> {
        let z = finite(beta / self.beta_c, "reduced period")?;
        if !gt(z, 0.0) {
            return Err(UniformRefusal::NonFinite {
                what: "reduced period",
            });
        }
        let n_focus = nearest_orbit(z);
        if regular_parabolic(z) {
            // `T/T_c > 2` rounds to no positive integer. The direct sum is the
            // rate; refusing it as a tail was the high-temperature cutoff.
            let kappa = self.uniform_kappa(beta)?;
            if !gt(kappa, 0.0) {
                return Err(UniformRefusal::NonFinite {
                    what: "uniform kappa",
                });
            }
            return finite(rgsafemath_core::ln_certified(kappa), "uniform ln kappa");
        }
        if n_focus as f64 != nearest_real(z) {
            return Err(UniformRefusal::OrbitTail {
                order: n_focus,
                term: z,
            });
        }
        let mut acc = ScaledSum::new();
        acc.add_linear(self.stable_pair(z, n_focus)?)?;
        self.add_focused_erfc(&mut acc, beta, n_focus)?;
        let mut n = 1u32;
        let mut previous = f64::INFINITY;
        let mut passed = false;
        loop {
            if n != n_focus {
                let (sign, log_abs) = self.orbit_log(beta, n)?;
                acc.add_signed_log(sign, log_abs)?;
                let gap = n as f64 * self.beta_c - beta;
                if gap > 0.0 {
                    passed = true;
                }
                if passed && log_is_negligible(log_abs, &acc) && log_abs <= previous {
                    break;
                }
                if passed
                    && previous.is_finite()
                    && log_abs > previous + rgsafemath_core::ln_certified(2.0_f64)
                {
                    return Err(UniformRefusal::OrbitTail {
                        order: n,
                        term: log_abs,
                    });
                }
                if (n as f64) >= 1.0 / f64::EPSILON {
                    return Err(UniformRefusal::OrbitTail {
                        order: n,
                        term: log_abs,
                    });
                }
                previous = log_abs;
            } else if n as f64 * self.beta_c > beta {
                passed = true;
            }
            n = n
                .checked_add(1)
                .ok_or(UniformRefusal::OrbitTail { order: n, term: z })?;
        }
        acc.ln_kappa()
    }

    /// `sign κ_n erfc(∓φ)/2` for the orbit nearest to `β`, `κ_n = bare exp(φ²)`.
    /// Its boundary term `±bare/(2φ√π)` is part of [`Self::stable_pair`].
    fn add_focused_erfc(
        self,
        acc: &mut ScaledSum,
        beta: f64,
        n: u32,
    ) -> Result<(), UniformRefusal> {
        let z = beta / self.beta_c;
        if z == n as f64 {
            return acc.add_linear(self.collapsed_half(n)?);
        }
        let theta = beta / n as f64;
        let point = self.orbit_at(theta)?;
        let delta_n = n as f64 * point.delta_s;
        if delta_n == 0.0 {
            return acc.add_linear(self.collapsed_half(n)?);
        }
        if !gt(delta_n, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let phi = delta_n.sqrt();
        let bare = finite(
            beta * (2.0 * PI / point.w2).sqrt() / (n as f64).sqrt(),
            "orbit bare prefactor",
        )?;
        let sign = orbit_sign(n);
        if lt(beta, n as f64 * self.beta_c) {
            // `exp(φ²) erfc(φ)` is at most 1 also where `exp(φ²)` overflows.
            let tail = rgsafemath_core::erfcx_certified(phi);
            return acc.add_linear(sign * bare * tail / 2.0);
        }
        let log_kappa = rgsafemath_core::ln_certified(bare) + delta_n;
        if lt(log_kappa, rgsafemath_core::ln_certified(f64::MAX)) {
            let kappa_n = bare * rgsafemath_core::exp_certified(delta_n);
            let tail = rgsafemath_core::erfc_certified(-phi);
            acc.add_linear(sign * kappa_n * tail / 2.0)
        } else {
            acc.add_signed_log(sign, log_kappa)
        }
    }

    fn orbit_log(self, beta: f64, n: u32) -> Result<(f64, f64), UniformRefusal> {
        let theta = beta / n as f64;
        if !theta.is_finite() || !gt(theta, 0.0) {
            return Err(UniformRefusal::NonFinite {
                what: "orbit period",
            });
        }
        let pole = n as f64 * self.beta_c;
        if theta == self.beta_c {
            let value = self.collapsed_connection(n)?;
            return signed_log(value);
        }
        let point = self.orbit_at(theta)?;
        let delta_n = n as f64 * point.delta_s;
        if delta_n == 0.0 {
            let value = self.collapsed_connection(n)?;
            return signed_log(value);
        }
        if !gt(delta_n, 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let bare = finite(
            beta * (2.0 * PI / point.w2).sqrt() / (n as f64).sqrt(),
            "orbit bare prefactor",
        )?;
        let below = beta > pole;
        if below
            && rgsafemath_core::ln_certified(bare) + delta_n
                >= rgsafemath_core::ln_certified(f64::MAX)
        {
            return Ok((orbit_sign(n), rgsafemath_core::ln_certified(bare) + delta_n));
        }
        let value = self.orbit_term(beta, n, false)?;
        signed_log(value)
    }
}

fn positive_ratio(ratio: f64) -> Result<f64, UniformRefusal> {
    if !ratio.is_finite() {
        return Err(UniformRefusal::NonFinite { what: "T/Tc" });
    }
    if ratio <= 0.0 {
        return Err(UniformRefusal::Ratio { value: ratio });
    }
    Ok(ratio)
}

/// `s_2` from the static jet `J_2, J_3, J_4`.
///
/// The soft amplitude is `q0 + √2 ρ cos(ωτ) + √2 σ cos(2ωτ)`. At collapse
/// the second-harmonic spring is `λ_2 = -3 J_2`. Eliminating `q0` and `σ`
/// leaves
/// `A_4 = J_4/16 - 5 J_3²/(48 J_2)`.
/// A positive finite `A_4` is a smooth second-order collapse, and
/// `s_2 = ω⁴ / (2 A_4 β_c)` with `ω² = -J_2`. A curvature that contains zero
/// is the pole [`crate::resurgence::Series::from_jet`] already refuses.
/// An overflowing cubic product is a typed non-finite refusal: it is not a
/// zero opening.
pub fn opening_from_jet(jet: &FluctuationJet, beta_c: f64) -> Result<f64, UniformRefusal> {
    if !beta_c.is_finite() || !gt(beta_c, 0.0) {
        return Err(UniformRefusal::NonFinite {
            what: "crossover period",
        });
    }
    let curvature = jet_point(jet, 2, "saddle curvature")?;
    let cubic = jet_point(jet, 3, "saddle cubic")?;
    let quartic = jet_point(jet, 4, "saddle quartic")?;
    if !lt(curvature, 0.0) {
        return Err(UniformRefusal::FirstOrder {
            effective_quartic: quartic,
        });
    }
    let quartic_piece = finite(quartic / 16.0, "quartic piece")?;
    let harmonic = second_harmonic(cubic, curvature)?;
    let effective = finite(quartic_piece - harmonic, "effective quartic")?;
    if !gt(effective, 0.0) {
        return Err(UniformRefusal::FirstOrder {
            effective_quartic: effective,
        });
    }
    let omega = (-curvature).sqrt();
    let opening = omega.powi(4) / (2.0 * effective * beta_c);
    if !opening.is_finite() || !gt(opening, 0.0) {
        return Err(UniformRefusal::NonFinite {
            what: "jet opening",
        });
    }
    Ok(opening)
}

/// `5 J_3² / (48 J_2)`, scaled so a square that overflows `f64` is a refusal.
fn second_harmonic(cubic: f64, curvature: f64) -> Result<f64, UniformRefusal> {
    let scaled = finite(cubic / curvature, "cubic over curvature")?;
    let product = finite(cubic * scaled, "cubic square over curvature")?;
    finite(product * (5.0 / 48.0), "second-harmonic quartic")
}

fn jet_point(
    jet: &FluctuationJet,
    order: usize,
    what: &'static str,
) -> Result<f64, UniformRefusal> {
    let value = jet
        .derivatives
        .get(order)
        .ok_or(UniformRefusal::JetOrder { order })?;
    let lo = value.inf();
    let hi = value.sup();
    if !lo.is_finite() || !hi.is_finite() {
        return Err(UniformRefusal::NonFinite { what });
    }
    if lo != hi {
        return Err(UniformRefusal::Enclosure { what });
    }
    if order == 2 && lo == 0.0 {
        return Err(UniformRefusal::Curvature);
    }
    Ok(lo)
}

fn action_derivatives(
    coefficient: f64,
    asymptote: f64,
    energy: f64,
) -> Result<(f64, f64), UniformRefusal> {
    let left = energy.sqrt();
    let right = (energy - asymptote).sqrt();
    if !left.is_finite() || !right.is_finite() || left == 0.0 || right == 0.0 {
        return Err(UniformRefusal::ActionRoot);
    }
    let w2 = (coefficient / 4.0) * (left.powi(-3) + right.powi(-3));
    let w3 = -(3.0 * coefficient / 8.0) * (left.powi(-5) + right.powi(-5));
    finite(w2, "W''")?;
    finite(w3, "W'''")?;
    Ok((w2, w3))
}

fn action_derivatives_fourth(
    coefficient: f64,
    asymptote: f64,
    energy: f64,
) -> Result<(f64, f64, f64), UniformRefusal> {
    let (w2, w3) = action_derivatives(coefficient, asymptote, energy)?;
    let left = energy.sqrt();
    let right = (energy - asymptote).sqrt();
    let w4 = (15.0 * coefficient / 16.0) * (left.powi(-7) + right.powi(-7));
    finite(w4, "W''''")?;
    Ok((w2, w3, w4))
}

fn period_of(coefficient: f64, asymptote: f64, energy: f64) -> Result<f64, UniformRefusal> {
    Ok(period_and_curvature(coefficient, asymptote, energy)?.0)
}

fn period_and_curvature(
    coefficient: f64,
    asymptote: f64,
    energy: f64,
) -> Result<(f64, f64), UniformRefusal> {
    let left = energy.sqrt();
    let right = (energy - asymptote).sqrt();
    if !left.is_finite() || !right.is_finite() || left == 0.0 || right == 0.0 {
        return Err(UniformRefusal::ActionRoot);
    }
    let period = (coefficient / 2.0) * (1.0 / left + 1.0 / right);
    let (w2, _) = action_derivatives(coefficient, asymptote, energy)?;
    finite(period, "orbit period")?;
    Ok((period, w2))
}

/// Boundary plus erfc above one orbit's crossover, with the shared tail removed.
fn above_connection(sign: f64, bare: f64, phi: f64) -> Result<f64, UniformRefusal> {
    let gap = erfcx_gap(phi)?;
    finite(sign * bare * gap / 2.0, "above-crossover connection")
}

/// `erfcx(φ) - 1/(φ √π)`.
///
/// Up to `φ² = ln(f64::MAX)` the gap is the difference of the two terms. For
/// large `φ` it is `1/(2φ²)` of either of them, so their roundings reach
/// `4 φ² ε` of the gap, at most 7e-13. Past that `φ` the continued fraction
///
/// `erfcx(φ) = lead / D`, `D = 1 + (1/2)/(φ² + 1/(1 + (3/2)/(φ² + 2/(1+⋯))))`
///
/// is evaluated from the tail, with every power scaled by `1/φ²` so a finite
/// `φ` cannot overflow an intermediate square. The correction is
/// `-lead * tail / (1+tail)`. The algebraically identical
/// `lead * (1-(1+tail))/(1+tail)` rounds a representable tail to zero, and
/// that result is a typed non-finite refusal whenever the first asymptotic
/// term `-lead/(2φ²)` is a nonzero finite value. The depth grows until two
/// successive even convergents agree to rounding.
pub(crate) fn erfcx_gap(phi: f64) -> Result<f64, UniformRefusal> {
    if !phi.is_finite() || !gt(phi, 0.0) {
        return Err(UniformRefusal::NonFinite {
            what: "erfcx argument",
        });
    }
    if phi * phi > rgsafemath_core::ln_certified(f64::MAX) {
        return continued_erfcx_gap(phi);
    }
    finite(
        rgsafemath_core::erfcx_certified(phi) - 1.0 / (phi * PI.sqrt()),
        "erfcx gap",
    )
}

fn continued_erfcx_gap(phi: f64) -> Result<f64, UniformRefusal> {
    let mut previous: Option<f64> = None;
    let mut depth = 2u32;
    loop {
        let gap = continued_fraction_gap(phi, depth)?;
        if let Some(before) = previous {
            let step = (gap - before).abs();
            if step <= f64::EPSILON * (1.0 + gap.abs()) {
                return Ok(gap);
            }
        }
        previous = Some(gap);
        depth = depth
            .checked_add(2)
            .ok_or(UniformRefusal::NonFinite { what: "erfcx gap" })?;
        if (depth as f64) >= 1.0 / f64::EPSILON {
            return Err(UniformRefusal::NonFinite { what: "erfcx gap" });
        }
    }
}

fn continued_fraction_gap(phi: f64, depth: u32) -> Result<f64, UniformRefusal> {
    // `1/φ²`, never `φ*φ`: the square overflows while `φ` itself is finite.
    let inv = 1.0 / phi;
    let inv2 = inv / phi;
    let mut tail = 0.0;
    let mut m = depth;
    while m >= 1 {
        let coef = m as f64 / 2.0;
        tail = if m.is_multiple_of(2) {
            coef / (1.0 + tail)
        } else if !gt(inv2, 0.0) {
            0.0
        } else {
            let scaled = tail * inv2;
            if !scaled.is_finite() {
                return Err(UniformRefusal::NonFinite { what: "erfcx gap" });
            }
            coef * inv2 / (1.0 + scaled)
        };
        if !tail.is_finite() {
            return Err(UniformRefusal::NonFinite { what: "erfcx gap" });
        }
        m -= 1;
    }
    let denominator = 1.0 + tail;
    if !denominator.is_finite() || denominator == 0.0 {
        return Err(UniformRefusal::NonFinite { what: "erfcx gap" });
    }
    let lead = inv / PI.sqrt();
    // `lead * (1 - (1+tail)) / (1+tail)` is identically zero once `tail`
    // drops below half an ulp. The correction is this product.
    let gap = -lead * tail / denominator;
    if !gap.is_finite() || !lead.is_finite() {
        return Err(UniformRefusal::NonFinite { what: "erfcx gap" });
    }
    let first = -0.5 * lead * inv2;
    if gap == 0.0 && first.is_finite() && first != 0.0 {
        return Err(UniformRefusal::NonFinite { what: "erfcx gap" });
    }
    Ok(gap)
}

pub(crate) struct Estimate {
    pub value: f64,
    pub remainder: f64,
}

struct Poly(Vec<f64>);

impl Poly {
    fn constant(value: f64) -> Self {
        Self(vec![value])
    }

    fn monomial(degree: usize) -> Self {
        let mut coeff = vec![0.0; degree];
        if degree > 1 {
            coeff[1] = 1.0;
        }
        Self(coeff)
    }

    fn coeff(&self, index: usize) -> f64 {
        self.0.get(index).copied().unwrap_or(0.0)
    }

    fn trim(mut self, degree: usize) -> Self {
        self.0.truncate(degree);
        self
    }

    fn add(&self, other: &Self, degree: usize) -> Self {
        let mut coeff = vec![0.0; degree];
        for (i, slot) in coeff.iter_mut().enumerate() {
            *slot = self.coeff(i) + other.coeff(i);
        }
        Self(coeff)
    }

    fn sub(&self, other: &Self, degree: usize) -> Self {
        let mut coeff = vec![0.0; degree];
        for (i, slot) in coeff.iter_mut().enumerate() {
            *slot = self.coeff(i) - other.coeff(i);
        }
        Self(coeff)
    }

    fn mul(&self, other: &Self, degree: usize) -> Self {
        let mut coeff = vec![0.0; degree];
        for (i, slot) in coeff.iter_mut().enumerate() {
            let mut sum = 0.0;
            for j in 0..=i {
                sum += self.coeff(j) * other.coeff(i - j);
            }
            *slot = sum;
        }
        Self(coeff)
    }

    fn div_series(&self, other: &Self, degree: usize) -> Result<Self, UniformRefusal> {
        if other.coeff(0) == 0.0 || !other.coeff(0).is_finite() {
            return Err(UniformRefusal::ActionRoot);
        }
        let mut coeff = vec![0.0; degree];
        for i in 0..degree {
            let mut sum = self.coeff(i);
            for j in 1..=i {
                sum -= coeff[i - j] * other.coeff(j);
            }
            coeff[i] = finite(sum / other.coeff(0), "series quotient")?;
        }
        Ok(Self(coeff))
    }

    fn sqrt_series(&self, degree: usize) -> Result<Self, UniformRefusal> {
        if !gt(self.coeff(0), 0.0) {
            return Err(UniformRefusal::ActionRoot);
        }
        let mut coeff = vec![0.0; degree];
        coeff[0] = self.coeff(0).sqrt();
        for i in 1..degree {
            let mut sum = self.coeff(i);
            for j in 1..i {
                sum -= coeff[j] * coeff[i - j];
            }
            coeff[i] = finite(sum / (2.0 * coeff[0]), "series square root")?;
        }
        Ok(Self(coeff))
    }

    fn compose(&self, inner: &Self, degree: usize) -> Self {
        let mut acc = Self::constant(self.coeff(0)).trim(degree);
        let mut power = Self::constant(1.0).trim(degree);
        for k in 1..degree {
            power = power.mul(inner, degree);
            acc = acc.add(&power.mul(&Self::constant(self.coeff(k)), degree), degree);
        }
        acc
    }
}

fn revert_series(eta_of_u: &Poly, degree: usize) -> Result<Poly, UniformRefusal> {
    if eta_of_u.coeff(1) == 0.0 || !eta_of_u.coeff(1).is_finite() {
        return Err(UniformRefusal::ActionRoot);
    }
    let mut coeff = vec![0.0; degree];
    coeff[1] = finite(1.0 / eta_of_u.coeff(1), "series reversion")?;
    for m in 2..degree {
        let partial = Poly(coeff.iter().take(m).copied().collect());
        let mut power = Poly::constant(1.0);
        let mut acc = 0.0;
        for k in 1..=m {
            power = power.mul(&partial, m + 1);
            if k >= 2 {
                acc += eta_of_u.coeff(k) * power.coeff(m);
            }
        }
        coeff[m] = finite(-acc / eta_of_u.coeff(1), "series reversion")?;
    }
    Ok(Poly(coeff))
}

fn falling_power(base: f64, power: f64, order: usize) -> Result<f64, UniformRefusal> {
    let mut coef = 1.0;
    for j in 0..order {
        coef *= power - j as f64;
        if !coef.is_finite() {
            return Err(UniformRefusal::NonFinite {
                what: "action derivative",
            });
        }
    }
    let root = 1.0 - base;
    finite(
        coef * rgsafemath_core::pow_certified(root, power - order as f64),
        "action derivative",
    )
}

fn orbit_sign(n: u32) -> f64 {
    if n % 2 == 1 {
        1.0
    } else {
        -1.0
    }
}

/// `z < 1/2`: no positive integer lies within half a unit, so `κ_pb` has no pole.
fn regular_parabolic(z: f64) -> bool {
    z.is_finite() && gt(z, 0.0) && nearest_real(z) < 1.0
}

fn nearest_real(z: f64) -> f64 {
    let floor = z.floor();
    if z - floor >= 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

fn nearest_orbit(z: f64) -> u32 {
    let n = nearest_real(z);
    if n < 1.0 {
        1
    } else if n > u32::MAX as f64 {
        u32::MAX
    } else {
        n as u32
    }
}

/// `π/sin(πδ) - 1/δ`, regular at `δ = 0`.
pub(crate) fn regular_csc(delta: f64) -> Result<Estimate, UniformRefusal> {
    if delta == 0.0 {
        return Ok(Estimate {
            value: 0.0,
            remainder: 0.0,
        });
    }
    let series = csc_series(delta)?;
    let x = PI * delta;
    let sinx = rgsafemath_core::sin_certified(x);
    if sinx != 0.0 && x != 0.0 {
        let num = x - sinx;
        let den = x * sinx;
        let direct = PI * num / den;
        let direct_err = f64::EPSILON * (x.abs() + sinx.abs()) * PI / den.abs();
        if direct.is_finite() && direct_err <= series.remainder {
            return Ok(Estimate {
                value: direct,
                remainder: direct_err,
            });
        }
    }
    Ok(series)
}

fn csc_series(delta: f64) -> Result<Estimate, UniformRefusal> {
    let x = PI * delta;
    let mut bernoulli = vec![1.0];
    let mut acc = 0.0;
    let mut previous = f64::INFINITY;
    let mut remainder = f64::INFINITY;
    let mut k = 1u32;
    loop {
        let two_k = (2 * k) as usize;
        while bernoulli.len() <= two_k {
            let m = bernoulli.len();
            let mut binom = 1.0;
            let mut sum = 0.0;
            for (j, bernoulli_j) in bernoulli.iter().enumerate() {
                sum += binom * bernoulli_j;
                binom *= (m + 1 - j) as f64 / (j + 1) as f64;
                if !binom.is_finite() || !sum.is_finite() {
                    return Err(UniformRefusal::NonFinite {
                        what: "bernoulli number",
                    });
                }
            }
            let next = finite(-sum / (m as f64 + 1.0), "bernoulli number")?;
            bernoulli.push(next);
        }
        let mut fact = 1.0;
        let mut fact_ok = true;
        for j in 1..=two_k {
            fact *= j as f64;
            if !fact.is_finite() {
                fact_ok = false;
                break;
            }
        }
        if !fact_ok {
            break;
        }
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        let power = 2.0_f64.powi(two_k as i32 - 1);
        let coef = sign * 2.0 * (power - 1.0) * bernoulli[two_k] / fact;
        let term = PI * coef * x.powi(two_k as i32 - 1);
        if !term.is_finite() {
            break;
        }
        let abs_term = term.abs();
        if abs_term > previous {
            remainder = abs_term;
            break;
        }
        acc += term;
        previous = abs_term;
        remainder = abs_term;
        if abs_term <= f64::EPSILON * (1.0 + acc.abs()) {
            break;
        }
        k = k
            .checked_add(1)
            .ok_or(UniformRefusal::NonFinite { what: "csc series" })?;
    }
    finite(acc, "csc regular part")?;
    Ok(Estimate {
        value: acc,
        remainder,
    })
}

struct ScaledSum {
    log_scale: f64,
    acc: f64,
    started: bool,
}

impl ScaledSum {
    fn new() -> Self {
        Self {
            log_scale: 0.0,
            acc: 0.0,
            started: false,
        }
    }

    fn add_linear(&mut self, value: f64) -> Result<(), UniformRefusal> {
        if value == 0.0 {
            return Ok(());
        }
        signed_log(value).and_then(|(sign, log_abs)| self.add_signed_log(sign, log_abs))
    }

    fn add_signed_log(&mut self, sign: f64, log_abs: f64) -> Result<(), UniformRefusal> {
        if !log_abs.is_finite() || !sign.is_finite() || sign == 0.0 {
            return Err(UniformRefusal::NonFinite { what: "rate term" });
        }
        // An exact cancellation leaves `acc == 0` at the scale of the cancelled
        // terms. A later residual is then multiplied by `exp(log_abs - log_scale)`,
        // which underflows, and the residual disappears. The partial sum is zero,
        // so the next nonzero term is the whole sum and sets the scale.
        if !self.started || self.acc == 0.0 {
            self.log_scale = log_abs;
            self.acc = sign;
            self.started = true;
            return Ok(());
        }
        let shift = log_abs - self.log_scale;
        if gt(shift, 0.0) {
            let factor = finite(rgsafemath_core::exp_certified(-shift), "rate rescale")?;
            self.acc = self.acc * factor + sign;
            self.log_scale = log_abs;
        } else {
            let factor = rgsafemath_core::exp_certified(shift);
            if !factor.is_finite() {
                return Err(UniformRefusal::NonFinite {
                    what: "rate rescale",
                });
            }
            self.acc += sign * factor;
        }
        if !self.acc.is_finite() {
            return Err(UniformRefusal::NonFinite {
                what: "rate accumulator",
            });
        }
        Ok(())
    }

    fn ln_kappa(&self) -> Result<f64, UniformRefusal> {
        if !self.started || !gt(self.acc, 0.0) {
            return Err(UniformRefusal::NonFinite {
                what: "uniform kappa",
            });
        }
        finite(
            self.log_scale + rgsafemath_core::ln_certified(self.acc),
            "uniform ln kappa",
        )
    }
}

fn signed_log(value: f64) -> Result<(f64, f64), UniformRefusal> {
    if !value.is_finite() || value == 0.0 {
        return Err(UniformRefusal::NonFinite {
            what: "orbit connection",
        });
    }
    Ok((value.signum(), rgsafemath_core::ln_certified(value.abs())))
}

fn log_is_negligible(log_abs: f64, acc: &ScaledSum) -> bool {
    if !acc.started || !gt(acc.acc.abs(), 0.0) {
        return false;
    }
    let scale = acc.log_scale + rgsafemath_core::ln_certified(acc.acc.abs());
    log_abs <= scale + rgsafemath_core::ln_certified(f64::EPSILON)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum_rate::{semiclassical_eckart_rate, Eckart};
    use maryada::IntervalOps;

    #[test]
    fn symmetric_jet_opening_matches_the_reduced_action() {
        let family = EckartFamily::new(0.0, 12.0).expect("symmetric");
        let jet = family.jet_opening().expect("jet");
        let action = family.action_opening().expect("action");
        assert!(
            (jet - action).abs() <= 1e-12 * action,
            "jet {jet} action {action}"
        );
        assert!((action - 2.0 / family.beta_c()).abs() <= 1e-12);
    }

    #[test]
    fn symmetric_instanton_matches_semiclassical_eckart_rate() {
        let family = EckartFamily::new(0.0, 12.0).expect("symmetric");
        let barrier = Eckart::from_opacity(12.0, 300.0).expect("eckart");
        let got = family.instanton_ln_kappa(0.7).expect("instanton");
        let expect = semiclassical_eckart_rate(&barrier, 210.0).expect("semiclassical");
        assert!((got - expect).abs() <= 1e-9, "{got} vs {expect}");
    }

    #[test]
    fn instanton_and_rpi_refuse_at_and_above_crossover() {
        let family = EckartFamily::new(0.0, 12.0).expect("symmetric");
        assert!(matches!(
            family.instanton_ln_kappa(1.0),
            Err(UniformRefusal::AboveCrossover { .. })
        ));
        assert!(matches!(
            family.rpi_pc_ln_kappa(1.3),
            Err(UniformRefusal::AboveCrossover { .. })
        ));
        let uniform = family.uniform_ln_kappa(1.0).expect("finite at Tc");
        assert!(uniform.is_finite() && uniform > 0.0);
    }

    #[test]
    fn a_non_positive_quartic_is_a_first_order_refusal() {
        let jet = point_jet(-1.0, 0.0, -1.0);
        assert!(matches!(
            opening_from_jet(&jet, 1.0),
            Err(UniformRefusal::FirstOrder { .. })
        ));
        // The constant-shift formula `J4/16 - J3²/(8 J2)` is positive here
        // (`0.0125`), while the second harmonic makes `A4 = -1/120`.
        let disguised = point_jet(-1.0, 1.0, -1.8);
        assert!(matches!(
            opening_from_jet(&disguised, 1.0),
            Err(UniformRefusal::FirstOrder { .. })
        ));
        let collapsed = point_jet(0.0, 0.0, 1.0);
        assert!(matches!(
            opening_from_jet(&collapsed, 1.0),
            Err(UniformRefusal::Curvature)
        ));
        let family = EckartFamily::new(0.0, 12.0).expect("symmetric");
        assert!(matches!(
            family.uniform_ln_kappa(f64::NAN),
            Err(UniformRefusal::NonFinite { .. })
        ));
        let huge = point_jet(-1.0, f64::MAX, 0.0);
        assert!(matches!(
            opening_from_jet(&huge, 1.0),
            Err(UniformRefusal::NonFinite { .. })
        ));
    }

    fn point_jet(curvature: f64, cubic: f64, quartic: f64) -> FluctuationJet {
        FluctuationJet {
            derivatives: vec![
                Interval::ONE,
                Interval::ZERO,
                Interval::new(curvature, curvature),
                Interval::new(cubic, cubic),
                Interval::new(quartic, quartic),
            ],
            epsilon: 1.0,
        }
    }

    #[test]
    fn asymmetric_curvature_is_the_barrier_frequency() {
        let family = EckartFamily::new(0.25, 12.0).expect("asymmetric");
        let jet = family.saddle_jet().expect("jet");
        let omega = 2.0 * PI / family.beta_c();
        let curvature = jet.derivatives[2].inf();
        assert!((curvature + omega * omega).abs() <= 1e-12 * omega * omega);
        let colder = family.instanton_ln_kappa(0.7).expect("cold");
        let warmer = family.instanton_ln_kappa(0.9).expect("warm");
        assert!(colder > warmer);
        let action = family.action_opening().expect("action");
        let local = family.jet_opening().expect("local");
        let gap = (local - action).abs();
        let ulp = f64::EPSILON * action.abs();
        assert!(gap <= 4.0 * ulp, "jet {local} action {action} gap {gap}");
    }

    #[test]
    fn uniform_tracks_the_instanton_below_crossover_and_stays_finite() {
        let family = EckartFamily::new(0.0, 12.0).expect("symmetric");
        let deep = family.row(0.5).expect("row");
        let instanton = deep.instanton_ln_kappa.expect("below");
        assert!((deep.uniform_ln_kappa - instanton).abs() < 1e-2);
        let hot = family.row(1.3).expect("above");
        assert!(hot.instanton_ln_kappa.is_none());
        assert!(hot.rpi_pc_ln_kappa.is_none());
        assert!(hot.uniform_ln_kappa.is_finite());
    }

    #[test]
    fn scaled_sum_keeps_a_residual_after_exact_cancellation() {
        let mut sum = ScaledSum::new();
        sum.add_signed_log(1.0, 1000.0).expect("lead");
        sum.add_signed_log(-1.0, 1000.0).expect("cancel");
        sum.add_signed_log(1.0, 0.0).expect("residual");
        assert_eq!(sum.ln_kappa(), Ok(0.0));
    }

    #[test]
    fn the_logarithm_above_twice_the_crossover_is_uncontrolled() {
        for asymptote in [0.0, 0.25] {
            let family = EckartFamily::new(asymptote, 12.0).expect("family");
            let at_two = family
                .uniform_ln_kappa(2.0)
                .expect("z = 1/2 still certified");
            assert!(at_two.is_finite(), "{at_two}");
            for ratio in [2.1, 10.0, 100.0, 1.0e4] {
                let error = family
                    .uniform_ln_kappa(ratio)
                    .expect_err("above the certificate");
                assert!(
                    matches!(error, UniformRefusal::Uncontrolled { ratio: got } if got == ratio),
                    "A={asymptote} T/Tc={ratio}: {error}"
                );
            }
        }
        // Symmetric T/Tc = 100. Quadrature of the exact transmission gives a
        // positive logarithm. The leading sum is negative and smaller, so
        // publishing it would report the wrong sign.
        let symmetric = EckartFamily::new(0.0, 12.0).expect("symmetric");
        let raw = symmetric
            .uniform_kappa(symmetric.beta_c / 100.0)
            .expect("direct sum");
        let uniform_ln = raw.ln();
        let exact = 0.001_532_854_975_329_052_3_f64;
        assert!(
            uniform_ln < 0.0 && exact > 0.0 && (uniform_ln - exact).abs() > exact,
            "uniform {uniform_ln} exact {exact}"
        );
    }

    #[test]
    fn asymmetric_uniform_rate_is_finite_at_a_tenth_and_beside_that_pole() {
        let family = EckartFamily::new(0.25, 12.0).expect("asymmetric");
        for pole in [10.0_f64, 100.0] {
            let at_pole = family
                .uniform_ln_kappa(1.0 / pole)
                .unwrap_or_else(|error| panic!("pole {pole}: {error}"));
            assert!(at_pole.is_finite(), "{at_pole}");
            for z in [pole.next_down(), pole.next_up()] {
                let side = family
                    .uniform_ln_kappa(1.0 / z)
                    .unwrap_or_else(|error| panic!("z={z}: {error}"));
                let gap = (side - at_pole).abs();
                assert!(
                    gap <= 1.0e-4 * (1.0 + at_pole.abs()),
                    "pole {pole} z={z} side={side} at={at_pole} gap={gap}"
                );
            }
        }
    }

    #[test]
    fn the_public_rate_stays_smooth_through_each_crossover_pole() {
        for asymptote in [0.0, 0.25] {
            let family = EckartFamily::new(asymptote, 12.0).expect("family");
            for pole in [1.0_f64, 2.0] {
                let at_pole = family
                    .uniform_ln_kappa(1.0 / pole)
                    .unwrap_or_else(|error| panic!("pole {pole}: {error}"));
                // 1e-4 through 1e-12, both sides, as the neighbourhood probe.
                for step in 4..=12 {
                    let delta = 10_f64.powi(-step);
                    for side in [-1.0, 1.0] {
                        let z = pole + side * delta;
                        let value = family
                            .uniform_ln_kappa(1.0 / z)
                            .unwrap_or_else(|error| panic!("z={z}: {error}"));
                        assert!(value.is_finite(), "{value}");
                        let slope = (value - at_pole).abs() / delta;
                        assert!(
                            slope < 10.0,
                            "A={asymptote} z={z} value={value} pole={at_pole} slope={slope}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cold_asymmetric_orbits_and_the_deep_symmetric_log_rate_stay_finite() {
        let asymmetric = EckartFamily::new(0.25, 12.0).expect("asymmetric");
        let half = asymmetric
            .uniform_ln_kappa(0.5)
            .expect("below the product threshold");
        let tenth = asymmetric.instanton_ln_kappa(0.1).expect("cold instanton");
        let uniform_tenth = asymmetric.uniform_ln_kappa(0.1).expect("cold uniform");
        let warmer = asymmetric.instanton_ln_kappa(0.5).expect("warmer");
        assert!(
            half.is_finite() && tenth.is_finite() && uniform_tenth.is_finite() && tenth > warmer
        );

        let symmetric = EckartFamily::new(0.0, 12.0).expect("symmetric");
        let deep = symmetric.uniform_ln_kappa(0.01).expect("deep uniform");
        let instanton = symmetric.instanton_ln_kappa(0.01).expect("deep instanton");
        assert!(deep.is_finite() && instanton.is_finite());
        assert!(
            (deep - instanton).abs() < 1.0e-6,
            "uniform {deep} instanton {instanton}"
        );
    }

    #[test]
    fn erfcx_gap_matches_libm_on_the_finite_side_of_overflow() {
        let phi = 4.0;
        let gap = erfcx_gap(phi).expect("gap");
        let direct = (phi * phi).exp() * libm::erfc(phi) - 1.0 / (phi * PI.sqrt());
        let tol = 8.0 * f64::EPSILON * (1.0 + direct.abs());
        assert!(
            (gap - direct).abs() <= tol,
            "gap {gap} direct {direct} diff {}",
            (gap - direct).abs()
        );

        let ln_max = f64::MAX.ln();
        let below = (ln_max - 1.0).sqrt();
        let above = (ln_max + 1.0).sqrt();
        for phi in [below, above] {
            let lead = 1.0 / (phi * PI.sqrt());
            let first = -0.5 / (phi * phi);
            let second = first * (-3.0 / (2.0 * phi * phi));
            let third = second * (-5.0 / (2.0 * phi * phi));
            let asymptotic = lead * (first + second);
            let got = erfcx_gap(phi).unwrap_or_else(|error| panic!("{phi}: {error}"));
            assert!(
                (got - asymptotic).abs() <= (lead * third).abs(),
                "phi {phi} got {got} asymptotic {asymptotic}"
            );
        }

        // `lead * (1-(1+tail))/(1+tail)` is 0 here. The correction is representable.
        let phi = 1.0e8;
        let got = erfcx_gap(phi).unwrap_or_else(|error| panic!("{phi}: {error}"));
        let inv = 1.0 / phi;
        let inv2 = inv / phi;
        let lead = inv / PI.sqrt();
        let first = -0.5 * lead * inv2;
        let second = first * (-1.5 * inv2);
        assert!(got != 0.0 && first != 0.0, "gap {got} first {first}");
        assert!(
            (got - first).abs() <= second.abs(),
            "phi {phi} got {got} first {first} second {second}"
        );
    }

    #[test]
    fn the_focused_sum_is_the_direct_sum_where_the_orbit_weight_overflows() {
        // At `T = 1.5 T_c` the first orbit is above its crossover and the pole
        // of the parabolic rate is far away, so both sums keep their digits.
        // `ΔS` of that orbit is a sixth of the opacity.
        let ratio = 1.5;
        for opacity in [3000.0, 6000.0] {
            let family = EckartFamily::new(0.0, opacity).expect("symmetric");
            let beta = family.beta_c / ratio;
            let delta_s = family.orbit_at(beta).expect("orbit").delta_s;
            assert!((delta_s - opacity / 6.0).abs() < 1.0e-12 * opacity);
            let direct = family.uniform_kappa(beta).expect("direct sum").ln();
            let focused = family.uniform_ln_stable(beta).expect("focused sum");
            assert!(
                (focused - direct).abs() < 1.0e-12,
                "opacity {opacity}: focused {focused} direct {direct}"
            );
        }
    }

    #[test]
    fn above_crossover_overflow_uses_the_erfc_tail() {
        let family = EckartFamily::new(0.0, 12.0).expect("symmetric");
        let ratio = 100.0;
        let beta = family.beta_c / ratio;
        let point = family.orbit_at(beta).expect("orbit");
        let bare = beta * (2.0 * PI / point.w2).sqrt();
        let log_kappa = bare.ln() + point.delta_s;
        assert!(
            log_kappa >= f64::MAX.ln() && lt(beta, family.beta_c),
            "the overflow branch is not taken: log={log_kappa} beta={beta}"
        );
        let mut acc = ScaledSum::new();
        family
            .add_focused_erfc(&mut acc, beta, 1)
            .expect("above tail");
        assert!(
            acc.started && (acc.log_scale - log_kappa).abs() > 1.0,
            "branch log {} followed the instanton log {log_kappa}",
            acc.log_scale
        );
        let phi = point.delta_s.sqrt();
        let tail = (bare * rgsafemath_core::erfcx_certified(phi) / 2.0).ln();
        let got = acc.ln_kappa().expect("one positive term");
        assert!((got - tail).abs() < 1.0e-13, "tail {got} expected {tail}");
        assert!(matches!(
            family.uniform_ln_kappa(ratio),
            Err(UniformRefusal::Uncontrolled { .. })
        ));
    }
}
