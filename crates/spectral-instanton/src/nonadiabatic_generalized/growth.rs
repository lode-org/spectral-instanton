//! Growth of the rate beyond the golden rule, from the orbit on the lower adiabatic surface.
//!
//! At one energy `E` below the crossing, a particle tunnels with the action `W(E)` of the closed
//! orbit on the lower adiabatic surface and passes the crossing with the imaginary speed
//! `v = sqrt(2 (V_x - E) / m)`. The rate is
//! ```text
//! k Z_R = integral of B(d) exp(-W(E) / hbar - beta E) dE / (2 pi hbar),
//! d = Delta^2 / (hbar v |F_0 - F_1|),
//! B(d) = 2 pi d^(2 d - 1) exp(-2 d) / Gamma(d)^2.
//! ```
//! `B` is the factor of Landau, Zener and Stueckelberg for a crossing of two slopes with opposite
//! signs above the energy (Zhu and Nakamura, J. Chem. Phys. 101, 10630 (1994),
//! doi:10.1063/1.467877). It goes to `2 pi d` at weak coupling, which gives the golden rule, and to
//! 1 at strong coupling, which gives the rate on the lower surface.
//!
//! [`growth`] is this rate over its own limit at weak coupling. Both come from the stationary
//! energy of the whole integrand, so an error of the reactant or of the integral over the energy
//! is in both and cancels. Nothing here is fitted.
//!
//! The formula has tunnelling only. It is no good where a part of the reaction goes over the top
//! of the lower surface, or so close below it that the orbit is short, and
//! [`Growth::uncertain`] is the size of this part.
//!
//! [`any_coupling_na_rate`] multiplies the golden rule of the solver by the growth.

use super::model::{GeneralizedNaModel, Reduced};
use super::surface::WEAKER;
use super::{
    lobatto_generalized_na_rate, GeneralizedLobattoOptions, GeneralizedNaRate,
    GeneralizedNaRefusal, LEAST_ENERGY_RATIO, PI,
};
use crate::complex_special::digamma_real;
use crate::error::SiError;
use crate::quad::gauss_legendre_rule;

/// Gauss nodes on each part of a half of an orbit.
const NODES: usize = 16;

/// Halvings of the parts towards the turning point and towards the crossing. The surface bends
/// at the crossing over a distance that is proportional to the coupling.
const HALVINGS: i32 = 12;

/// Steps for the search of a turning point or a minimum, as a part of the span of the wells.
const STEP: f64 = 0.025;

/// Farthest place of that search from the crossing, in spans of the wells.
const FARTHEST: f64 = 2.5;

/// Depths of the energy below the top, as a part of the barrier, at which the search for the
/// stationary one starts. It lies close to the top for a short orbit.
const DEPTHS: [f64; 20] = [
    0.98, 0.9, 0.8, 0.7, 0.6, 0.5, 0.42, 0.35, 0.29, 0.24, 0.2, 0.16, 0.13, 0.1, 0.07, 0.05, 0.03,
    0.02, 0.01, 0.003,
];

/// Smallest energy above the wells in that search, as a part of the barrier.
const LEAST_ENERGY: f64 = 1e-12;

/// Step of the logarithm of the energy above the wells for the second derivative.
const LOG_STEP: f64 = 0.01;

/// Largest [`Growth::uncertain`] for which the growth is used.
pub const LARGEST_UNCERTAIN_GROWTH: f64 = 0.35;

/// Smallest logarithm of the growth that matters. With less both rates are the golden rule, and
/// the rate stays that of the surface at the coupling itself.
const LEAST_GROWTH: f64 = 1e-3;

/// Logarithm of the growth, [`Growth::uncertain`] and energy ratio between which both rates are
/// computed, so that the step from one to the other is in the error on both sides of it.
const CLOSE_GROWTH: [f64; 2] = [3e-4, 3e-3];
const CLOSE_UNCERTAIN: [f64; 2] = [0.2, 0.5];
const CLOSE_ENERGY_RATIO: [f64; 2] = [1.8, 2.6];

/// Part of the error for [`Growth::uncertain`].
///
/// This one and [`GROWTH_ERROR`] are from 1779 rates of wells and bonds with an exact rate. None
/// of these is outside the error with both.
const UNCERTAIN_ERROR: f64 = 0.5;

/// Part of the error for the logarithm of the growth.
const GROWTH_ERROR: f64 = 0.02;

/// The growth and what is not certain about it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Growth {
    /// Rate over that of second order in the coupling.
    pub(super) factor: f64,
    /// Part of the reaction above the top of the lower surface plus `exp(-W)` of the orbit.
    pub(super) uncertain: f64,
}

/// `ln B(d)` and its derivative by `ln d`.
fn hop(d: f64) -> (f64, f64) {
    let value = (2.0 * PI).ln() + (2.0 * d + 1.0) * d.ln() - 2.0 * d - 2.0 * libm::lgamma(1.0 + d);
    (value, 1.0 + 2.0 * d * (d.ln() - digamma_real(1.0 + d)))
}

/// The stationary orbit of the integral over the energy.
struct Orbit {
    ln_rate: f64,
    action: f64,
    /// Energy below the top of the surface.
    depth: f64,
    /// Second derivative of minus the exponent by the energy.
    width: f64,
}

/// The lower adiabatic surface with a barrier between two wells, in reduced units.
struct Barrier<'a> {
    system: Reduced<'a>,
    /// Coupling, zero for the crossing of the diabatic states.
    coupling: f64,
    /// Whether the factor of the hop is the one at weak coupling.
    weak: bool,
    /// Coupling for the factor of the hop.
    hop: f64,
    crossing: f64,
    slopes: f64,
    top: f64,
    height: f64,
    /// Higher one of the two wells.
    floor: f64,
    /// Points of a half of an orbit from the turning point at 0 to the top at 1.
    rule: &'a [(f64, f64)],
}

/// Nodes and weights on `[0, 1]`, graded towards both ends.
fn graded() -> Result<Vec<(f64, f64)>, SiError> {
    let gauss = gauss_legendre_rule(NODES)?;
    let mut ends: Vec<f64> = vec![0.0];
    ends.extend((1..=HALVINGS).rev().map(|k| 0.5_f64.powi(k)));
    ends.extend((2..=HALVINGS).map(|k| 1.0 - 0.5_f64.powi(k)));
    ends.push(1.0);
    let part = |w: &[f64]| {
        let (from, half) = (w[0], 0.5 * (w[1] - w[0]));
        let place = move |(x, w): (&f64, &f64)| (from + half * (x + 1.0), half * w);
        gauss
            .nodes
            .iter()
            .zip(&gauss.weights)
            .map(place)
            .collect::<Vec<_>>()
    };
    Ok(ends.windows(2).flat_map(part).collect())
}

impl<'a> Barrier<'a> {
    /// `None` when the surface has no barrier.
    fn new(system: Reduced<'a>, weak: bool, rule: &'a [(f64, f64)]) -> Option<Self> {
        let [[crossing, ds0, _], [_, ds1, _]] = system.states(0.0);
        let mut out = Self {
            system,
            coupling: if weak { 0.0 } else { system.coupling },
            weak,
            hop: system.coupling,
            crossing,
            slopes: (ds0 - ds1).abs(),
            top: 0.0,
            height: crossing,
            floor: f64::NEG_INFINITY,
            rule,
        };
        if !weak {
            out.top = out.summit()?;
            out.height = out.surface(out.top)[0];
        }
        out.floor = out.lowest(-1.0).max(out.lowest(1.0));
        (out.height > out.floor).then_some(out)
    }

    /// Value and slope of the lower surface.
    fn surface(&self, x: f64) -> [f64; 2] {
        let [[v0, dv0, _], [v1, dv1, _]] = self.system.states(x);
        if self.coupling == 0.0 {
            return if v0 < v1 { [v0, dv0] } else { [v1, dv1] };
        }
        let (gap, slope) = (0.5 * (v0 - v1), 0.5 * (dv0 - dv1));
        let root = gap.hypot(self.coupling);
        [
            v0.min(v1) - self.coupling * (self.coupling / (gap.abs() + root)),
            0.5 * (dv0 + dv1) - gap * slope / root,
        ]
    }

    fn step(&self) -> f64 {
        STEP * self.system.span()
    }

    /// Top of the barrier. It moves from the crossing towards the higher well.
    fn summit(&self) -> Option<f64> {
        let side = self.surface(0.0)[1].signum();
        let uphill = |x: f64| self.surface(x)[1] * side > 0.0;
        let step = side * self.step();
        let steps = (0.5 * FARTHEST / STEP) as usize;
        let end = (1..=steps).map(|i| i as f64 * step).find(|&x| !uphill(x))?;
        Some(halve(end - step, end, uphill))
    }

    /// Lowest value on one side of the top.
    ///
    /// A repulsive potential has no minimum and goes to its limit, for which its value at the end
    /// of the search stands.
    fn lowest(&self, side: f64) -> f64 {
        let step = side * self.step();
        let downhill = |x: f64| self.surface(x)[1] * side < 0.0;
        let mut x = self.top;
        for _ in 0..(FARTHEST / STEP) as usize {
            let next = x + step;
            if !downhill(next) {
                return self.surface(halve(x, next, downhill))[0];
            }
            x = next;
        }
        self.surface(x)[0]
    }

    /// Turning point of an orbit on one side of the top, and `None` when it is too far away.
    fn turn(&self, energy: f64, side: f64) -> Option<f64> {
        let step = side * self.step();
        let above = |x: f64| self.surface(x)[0] > energy;
        let steps = (FARTHEST / STEP) as usize;
        let mut x = self.top;
        for _ in 0..steps {
            let next = x + step;
            if !above(next) {
                return Some(halve(x, next, above));
            }
            // The minimum can lie between two steps.
            if self.surface(next)[1] * side > 0.0 {
                let downhill = |x: f64| self.surface(x)[1] * side < 0.0;
                let bottom = halve(x, next, downhill);
                return (!above(bottom)).then(|| halve(x, bottom, above));
            }
            x = next;
        }
        None
    }

    /// Action of the closed orbit with this energy and its period.
    fn orbit(&self, energy: f64) -> Option<[f64; 2]> {
        let mut sums = [0.0; 2];
        for side in [-1.0, 1.0] {
            let turn = self.turn(energy, side)?;
            let length = self.top - turn;
            for &(u, w) in self.rule {
                // The momentum is linear in `u` at the turning point.
                let height = self.surface(turn + length * u * u)[0] - energy;
                let momentum = (2.0 * height.max(f64::MIN_POSITIVE)).sqrt();
                let part = 2.0 * u * w * length.abs();
                sums[0] += part * momentum;
                sums[1] += part / momentum;
            }
        }
        Some(sums.map(|sum| 2.0 * sum))
    }

    /// `ln` of the factor of the hop and its derivative by the energy.
    fn factor(&self, energy: f64) -> (f64, f64) {
        let below = self.crossing - energy;
        let d = self.hop * self.hop / ((2.0 * below).sqrt() * self.slopes);
        let (value, slope) = if self.weak {
            ((2.0 * PI * d).ln(), 1.0)
        } else {
            hop(d)
        };
        (value, slope * 0.5 / below)
    }

    /// Orbit at the largest value of the integrand, with a Gaussian around it.
    fn stationary(&self) -> Option<Orbit> {
        let barrier = self.height - self.floor;
        let slope = |y: f64| {
            let energy = self.floor + y.exp();
            Some(self.factor(energy).1 + self.orbit(energy)?[1] - 1.0)
        };
        let mut low = (LEAST_ENERGY * barrier).ln();
        if slope(low)? < 0.0 {
            return None;
        }
        let mut high = None;
        for depth in DEPTHS {
            let y = ((1.0 - depth) * barrier).ln();
            if slope(y)? < 0.0 {
                high = Some(y);
                break;
            }
            low = y;
        }
        let mut high = high?;
        while high - low > 1e-10 {
            let middle = 0.5 * (low + high);
            if slope(middle)? > 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        let y = 0.5 * (low + high);
        let energy = self.floor + y.exp();
        let width = (slope(y - LOG_STEP)? - slope(y + LOG_STEP)?) / (2.0 * LOG_STEP * y.exp());
        let action = self.orbit(energy)?[0];
        (width > 0.0).then(|| Orbit {
            ln_rate: self.factor(energy).0 - action - energy - 0.5 * width.ln(),
            action,
            depth: self.height - energy,
            width,
        })
    }
}

/// Place between `inside`, where `holds`, and `outside`, where it does not, at which this ends.
fn halve(mut inside: f64, mut outside: f64, holds: impl Fn(f64) -> bool) -> f64 {
    loop {
        let middle = 0.5 * (inside + outside);
        if middle == inside || middle == outside {
            return outside;
        }
        if holds(middle) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
}

/// Growth of the rate beyond the golden rule by the coupling of `system`. `None` when the
/// lower surface has no barrier, and when the rate has no stationary energy below its top.
pub(super) fn growth(system: &Reduced) -> Result<Option<Growth>, SiError> {
    let rule = graded()?;
    let orbit = |weak| Barrier::new(*system, weak, &rule)?.stationary();
    Ok(orbit(true).zip(orbit(false)).map(|(weak, strong)| {
        let above = 0.5 * libm::erfc(strong.depth * (0.5 * strong.width).sqrt());
        Growth {
            factor: (strong.ln_rate - weak.ln_rate).exp(),
            uncertain: above + (-strong.action).exp(),
        }
    }))
}

/// Rate of a two-state model for any diabatic coupling `delta`: the golden rule times its growth
/// with the coupling, and [`lobatto_generalized_na_rate`] where this does not hold.
///
/// The golden rule is that of the solver at a thousandth of the coupling, with all of its limits.
/// The growth is a ratio of two rates of one orbit each, on the lower adiabatic surface and on
/// the diabatic states, and has no fitted number. It holds where:
///
/// - both orbits exist, and the reaction above the top of the lower surface and close below it is
///   at most [`LARGEST_UNCERTAIN_GROWTH`],
/// - the growth changes the rate by more than 0.1 %,
/// - the golden rule holds, and its path has an energy of at least [`LEAST_ENERGY_RATIO`] above
///   the reactant or the product. With less energy the golden rule is up to 30 % too small,
/// - no position of the dividing surface is given.
///
/// Close to these limits both rates are computed, and their difference is
/// [`GeneralizedNaRate::other_change`].
///
/// # Errors
///
/// As for [`lobatto_generalized_na_rate`], when the growth does not hold either.
pub fn any_coupling_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    let of_surface = || lobatto_generalized_na_rate(model, beta, delta, opts);
    let Some(grown) = grown_rate(model, beta, delta, opts)? else {
        return of_surface();
    };
    let Grown { holds, close, .. } = grown;
    let mut grown = grown.rate;
    if holds && !close {
        return Ok(grown);
    }
    let compare = |rate: &mut GeneralizedNaRate, other: &GeneralizedNaRate| {
        rate.other_change = close.then(|| other.rate_zr / rate.rate_zr - 1.0);
        rate.pot_evals += other.pot_evals;
        rate.hess_evals += other.hess_evals;
    };
    match of_surface() {
        Ok(other) if holds => {
            compare(&mut grown, &other);
            Ok(grown)
        }
        Ok(mut rate) => {
            compare(&mut rate, &grown);
            Ok(rate)
        }
        Err(_) if holds => Ok(grown),
        Err(refusal) => Err(refusal),
    }
}

/// The golden rule times its growth.
struct Grown {
    rate: GeneralizedNaRate,
    /// Whether it is inside all of the limits.
    holds: bool,
    /// Whether it is close to one of them, on either side.
    close: bool,
}

/// `None` far beyond the limits of the growth and without a golden rule.
fn grown_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> Result<Option<Grown>, SiError> {
    if !opts.xa_grid.is_empty() {
        return Ok(None);
    }
    let growth = growth(&Reduced::new(model, beta, delta)?)?;
    let Some(Growth { factor, uncertain }) = growth else {
        return Ok(None);
    };
    let size = factor.ln().abs();
    if size < CLOSE_GROWTH[0] || uncertain > CLOSE_UNCERTAIN[1] {
        return Ok(None);
    }
    let Ok(mut rate) = lobatto_generalized_na_rate(model, beta, WEAKER * delta, opts) else {
        return Ok(None);
    };
    let Some((reactant, product)) = rate.energy_ratio.zip(rate.product_energy_ratio) else {
        return Ok(None);
    };
    let energy = reactant.max(product);
    let whole = factor / (WEAKER * WEAKER);
    for part in [
        &mut rate.rate_zr,
        &mut rate.rate_nn,
        &mut rate.rate_ne_en,
        &mut rate.rate_ee,
    ] {
        *part *= whole;
    }
    let error = UNCERTAIN_ERROR * uncertain + GROWTH_ERROR * size;
    rate.growth = Some(factor);
    rate.growth_error = Some(error);
    rate.theory_error += error;
    Ok(rate.rate_zr.is_normal().then_some(Grown {
        rate,
        holds: size >= LEAST_GROWTH
            && uncertain <= LARGEST_UNCERTAIN_GROWTH
            && energy >= LEAST_ENERGY_RATIO,
        close: energy >= CLOSE_ENERGY_RATIO[0]
            && (size < CLOSE_GROWTH[1]
                || uncertain > CLOSE_UNCERTAIN[0]
                || energy < CLOSE_ENERGY_RATIO[1]),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nonadiabatic_generalized::BiasedDoubleHarmonic;

    fn found(coupling: f64, beta: f64) -> Option<Growth> {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 4.0,
            bias: 6.0,
        };
        growth(&Reduced::new(&model, beta, coupling).unwrap()).unwrap()
    }

    /// `B(d)` is `2 pi d` for small `d`, with its first correction, and 1 for large `d`.
    #[test]
    fn the_factor_of_the_hop_has_both_limits() {
        let d: f64 = 1e-6;
        let (value, slope) = hop(d);
        let gamma = 0.577_215_664_901_532_9;
        let expected = (2.0 * PI * d).ln() + 2.0 * d * (d.ln() - 1.0 + gamma);
        assert!((value - expected).abs() < 1e-10, "{value} {expected}");
        assert!((slope - 1.0).abs() < 1e-4);
        let (value, slope) = hop(200.0);
        assert!((value + 1.0 / (6.0 * 200.0)).abs() < 1e-6, "{value}");
        assert!((slope - 1.0 / (6.0 * 200.0)).abs() < 1e-6, "{slope}");
    }

    #[test]
    fn the_growth_starts_at_one_and_ends_with_the_barrier() {
        let growths = [1e-5, 0.1, 0.5, 1.0].map(|coupling| found(coupling, 6.0).unwrap().factor);
        assert!((growths[0] - 1.0).abs() < 1e-6, "{growths:?}");
        assert!(
            growths.windows(2).all(|pair| pair[0] < pair[1]),
            "{growths:?}"
        );
        assert!(found(12.0, 6.0).is_none());
    }

    /// More of the reaction goes over the top at a higher temperature.
    #[test]
    fn the_uncertain_part_falls_with_beta() {
        let parts = [2.2, 3.0, 6.0].map(|beta| found(0.5, beta).map_or(1.0, |g| g.uncertain));
        assert!(parts.windows(2).all(|pair| pair[0] > pair[1]), "{parts:?}");
        assert!(parts[2] < 0.01, "{parts:?}");
    }
}
