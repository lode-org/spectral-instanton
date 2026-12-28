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
//! The orbit has tunnelling only. It is no good where a part of the reaction goes over the top of
//! the lower surface, or so close below it that the orbit is short, and [`Growth::uncertain`] is
//! the size of this part. The passage of one level holds there too, see [`level_growth`], so that [`super::levels`] takes over from a fifth on.
//!
//! [`path_rate`] multiplies the golden rule of the solver by the growth.

use super::model::{GeneralizedNaModel, Reduced};
use super::surface::WEAKER;
use super::{
    lobatto_generalized_na_rate, GeneralizedLobattoOptions, GeneralizedNaRate,
    GeneralizedNaRefusal, LEAST_ENERGY_RATIO, PI,
};
use crate::complex_special::digamma_real;
use crate::crossed_lines::{ln_hop, LinearCrossing};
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

/// Depth below the top, as a part of the barrier, of the orbit that gives the period there.
const TOP: f64 = 1e-3;

/// Energy of a level above the crossing between which its passage goes over from that of two lines
/// to the mean over their phase, in the unit of the lines. The first is the largest value of the
/// Airy function of the golden rule, and it is zero at 2.34.
const NEAR_CROSSING: [f64; 2] = [1.0, 1.7];

/// Largest [`Growth::uncertain`] for which the growth is used.
pub const LARGEST_UNCERTAIN_GROWTH: f64 = 0.35;

/// Smallest logarithm of the growth that matters. With less both rates are the golden rule, and
/// the rate stays that of the surface at the coupling itself.
const LEAST_GROWTH: f64 = 1e-3;

/// Logarithm of the growth, [`Growth::uncertain`] and energy ratio between which both rates are
/// computed, so that the step from one to the other is in the error on both sides of it.
const CLOSE_GROWTH: [f64; 2] = [3e-4, 3e-3];
const CLOSE_UNCERTAIN: [f64; 2] = [0.2, 0.5];
pub(super) const CLOSE_ENERGY_RATIO: [f64; 2] = [1.8, 2.6];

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
    (ln_hop(d), 1.0 + 2.0 * d * (d.ln() - digamma_real(1.0 + d)))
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
pub(super) struct Barrier<'a> {
    system: Reduced<'a>,
    /// Coupling, zero for the crossing of the diabatic states.
    coupling: f64,
    /// Whether the factor of the hop is the one at weak coupling.
    weak: bool,
    /// Half of the gap at the two wells, when the diabatic states are [`lowered`].
    lowered: Option<[f64; 2]>,
    /// Coupling for the factor of the hop.
    hop: f64,
    crossing: f64,
    slopes: f64,
    /// The straight lines through the crossing.
    lines: LinearCrossing,
    top: f64,
    pub(super) height: f64,
    /// Minus the derivative of the action by the energy at the top.
    period_at_the_top: f64,
    /// Higher one of the two wells.
    floor: f64,
    /// Points of a half of an orbit from the turning point at 0 to the top at 1.
    rule: &'a [(f64, f64)],
}

/// Value and slope of a diabatic potential whose well is lowered as on the lower adiabatic surface
/// by the `other` state above it, with half of their gap at the well.
///
/// The lowering ends between the well and the crossing, where the coupling belongs to the hop. How
/// it does so is in the action of the diabatic states and in their wave functions, and cancels.
pub(super) fn lowered(own: [f64; 3], other: [f64; 3], at_well: f64, coupling: f64) -> [f64; 2] {
    let half_gap = 0.5 * (other[0] - own[0]);
    if half_gap <= 0.0 {
        return [own[0], own[1]];
    }
    let root = half_gap.hypot(coupling);
    let depth = coupling * (coupling / (half_gap + root));
    let place = (half_gap / at_well).min(1.0);
    let rest = 1.0 - place * place;
    let share = 1.0 - rest.powi(4);
    let slope = 8.0 * rest.powi(3) * place / at_well * depth - share * depth / root;
    [
        own[0] - share * depth,
        own[1] - 0.5 * (other[1] - own[1]) * slope,
    ]
}

/// Half of the gap between the diabatic states at the well of each.
pub(super) fn half_gaps(system: &Reduced) -> [f64; 2] {
    system.wells.map(|x| {
        let [reactant, product] = system.states(x);
        0.5 * (reactant[0] - product[0]).abs()
    })
}

/// Nodes and weights on `[0, 1]`, graded towards both ends.
pub(super) fn graded() -> Result<Vec<(f64, f64)>, SiError> {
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
    pub(super) fn new(system: Reduced<'a>, weak: bool, rule: &'a [(f64, f64)]) -> Option<Self> {
        let [[crossing, ds0, _], [_, ds1, _]] = system.states(0.0);
        let slopes = (ds0 - ds1).abs();
        // Without a barrier of the diabatic states the crossing is not one of opposite slopes.
        let mean = if ds0 * ds1 < 0.0 {
            (-ds0 * ds1).sqrt()
        } else {
            0.5 * slopes
        };
        let mut out = Self {
            system,
            coupling: if weak { 0.0 } else { system.coupling },
            weak,
            lowered: None,
            hop: system.coupling,
            crossing,
            slopes,
            lines: LinearCrossing::new(1.0, mean, slopes).ok()?,
            top: 0.0,
            height: crossing,
            period_at_the_top: 0.0,
            floor: f64::NEG_INFINITY,
            rule,
        };
        if !weak {
            out.top = out.summit()?;
            out.height = out.surface(out.top)[0];
        }
        out.floor = out.lowest(-1.0).max(out.lowest(1.0));
        if !(out.height > out.floor) {
            return None;
        }
        let depth = TOP * (out.height - out.floor);
        let [near, far] = [depth, 2.0 * depth].map(|depth| out.action(out.height - depth) / depth);
        out.period_at_the_top = 2.0 * near - far;
        Some(out)
    }

    /// The diabatic states with wells that are [`lowered`].
    pub(super) fn with_lowered_wells(self) -> Self {
        Self {
            lowered: Some(half_gaps(&self.system)),
            ..self
        }
    }

    /// Value and slope of the lower surface.
    fn surface(&self, x: f64) -> [f64; 2] {
        let states = self.system.states(x);
        let [[v0, dv0, _], [v1, dv1, _]] = states;
        if let Some(gaps) = self.lowered {
            let (lower, upper) = if v0 < v1 { (0, 1) } else { (1, 0) };
            return lowered(states[lower], states[upper], gaps[lower], self.hop);
        }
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

    /// Minimum on one side of the top. A repulsive potential has none.
    pub(super) fn minimum(&self, side: f64) -> Option<f64> {
        let step = side * self.step();
        let downhill = |x: f64| self.surface(x)[1] * side < 0.0;
        let mut x = self.top;
        for _ in 0..(FARTHEST / STEP) as usize {
            let next = x + step;
            if !downhill(next) {
                return Some(halve(x, next, downhill));
            }
            x = next;
        }
        None
    }

    /// Lowest place on one side of the top.
    ///
    /// A repulsive potential goes to its limit, for which its value at the end of the search
    /// stands.
    fn lowest_place(&self, side: f64) -> f64 {
        let end = || (0..(FARTHEST / STEP) as usize).fold(self.top, |x, _| x + side * self.step());
        self.minimum(side).unwrap_or_else(end)
    }

    pub(super) fn lowest(&self, side: f64) -> f64 {
        self.surface(self.lowest_place(side))[0]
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
        let [left, right] = [-1.0, 1.0].map(|side| self.turn(energy, side));
        Some(self.integrals(energy, [left?, right?]))
    }

    /// Action of the closed orbit with this energy. Where the surface stays above the energy, the
    /// orbit ends at its lowest place.
    pub(super) fn action(&self, energy: f64) -> f64 {
        let turn = |side| {
            self.turn(energy, side)
                .unwrap_or_else(|| self.lowest_place(side))
        };
        self.integrals(energy, [-1.0, 1.0].map(turn))[0]
    }

    fn integrals(&self, energy: f64, turns: [f64; 2]) -> [f64; 2] {
        let mut sums = [0.0; 2];
        for turn in turns {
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
        sums.map(|sum| 2.0 * sum)
    }

    /// `ln` of the factor of the hop and its derivative by the energy.
    pub(super) fn factor(&self, energy: f64) -> (f64, f64) {
        let below = self.crossing - energy;
        let d = self.hop * self.hop / ((2.0 * below).sqrt() * self.slopes);
        let (value, slope) = if self.weak {
            ((2.0 * PI * d).ln(), 1.0)
        } else {
            hop(d)
        };
        (value, slope * 0.5 / below)
    }

    /// How far a passage of the crossing at this energy is from the golden rule, at most 1. The
    /// probability of a hop differs from its first order `2 pi d` by about this part.
    pub(super) fn strength(&self, energy: f64) -> f64 {
        let speed = (2.0 * (self.crossing - energy).abs()).sqrt();
        (2.0 * PI * self.hop * self.hop / (speed * self.slopes)).min(1.0)
    }

    /// `ln x` at any energy, where `T = x / (1 + x)` is the probability to pass. For a barrier at
    /// weak coupling it is the first order in the square of the coupling.
    ///
    /// The two states are straight lines through the crossing, for which this is exact, see
    /// [`LinearCrossing::passage`]. Below the top their action gives way to that of the orbit.
    fn near(&self, energy: f64) -> Option<f64> {
        let above = energy - self.crossing;
        let action = if energy < self.height {
            self.action(energy)
        } else {
            0.0
        };
        let passage = if self.weak {
            let depth = (-above / self.lines.energy_unit()).max(0.0);
            let probability = self.lines.ln_weak_coupling_probability(above, self.hop);
            probability.ok()? + 4.0 / 3.0 * depth * depth.sqrt()
        } else {
            self.lines.passage(above, self.hop).ok()?[0]
        };
        Some(passage - action)
    }

    /// The same above the crossing without the phase between its two passages, with the hop of
    /// Landau and Zener in each.
    fn far(&self, energy: f64) -> f64 {
        let above = (energy - self.crossing).max(0.5 * self.lines.energy_unit());
        let d = self.hop * self.hop / ((2.0 * above).sqrt() * self.slopes);
        let change = 2.0 * PI * d;
        (2.0 * if self.weak { change } else { change.exp_m1() }).ln()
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

/// `ln` of the decays of a level in one period with `ln x` of [`Barrier::near`].
///
/// A level that loses the part `T` in each period decays with `-ln(1 - T) = ln(1 + x)`. It decays
/// at most once in a period, which is the limit without a barrier. In front of an `open` reactant
/// every particle comes once, and `T` of them pass.
fn ln_decays(ln_x: f64, open: bool) -> f64 {
    if open {
        return -(-ln_x).exp().ln_1p();
    }
    if ln_x < -30.0 {
        return ln_x;
    }
    ln_x.exp().ln_1p().min(1.0).ln()
}

/// Growth of the width of one level beyond the golden rule. The level has the energy `own`, and
/// `energy` with the coupling. The barriers are those at weak coupling and at that of the system.
pub(super) fn level_growth(
    [weak, strong]: [&Barrier; 2],
    own: f64,
    energy: f64,
    open: bool,
) -> Option<f64> {
    let above = (own - weak.crossing) / weak.lines.energy_unit();
    let [near, far] = NEAR_CROSSING;
    let share = ((above - near) / (far - near)).clamp(0.0, 1.0);
    let mut sum = 0.0;
    if share < 1.0 {
        let growth = ln_decays(strong.near(energy)?, open) - weak.near(own)?;
        sum += (1.0 - share) * growth.exp();
    }
    if share > 0.0 {
        let growth = ln_decays(strong.far(energy), open) - weak.far(own);
        sum += share * growth.exp();
    }
    Some(sum)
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

/// The golden rule times its growth with the coupling, and [`lobatto_generalized_na_rate`] where
/// this does not hold.
///
/// The golden rule is that of the solver at a thousandth of the coupling, with all of its limits.
/// The growth is a ratio of two rates of one orbit each, on the lower adiabatic surface and on
/// the diabatic states, and has no fitted number. It holds where:
///
/// - both orbits exist, and the reaction above the top of the lower surface and close below it is
///   at most [`LARGEST_UNCERTAIN_GROWTH`],
/// - the growth changes the rate by more than 0.1 %,
/// - the golden rule holds, and its path has an energy of at least [`LEAST_ENERGY_RATIO`] above
///   the reactant or the product,
/// - no position of the dividing surface is given.
///
/// Close to these limits both rates are computed, and their difference is
/// [`GeneralizedNaRate::other_change`].
pub(super) fn path_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> PathRate {
    let of_surface = || lobatto_generalized_na_rate(model, beta, delta, opts);
    let grown = match grown_rate(model, beta, delta, opts) {
        Ok(Some(grown)) => grown,
        Ok(None) => return of_surface().into(),
        Err(error) => return Err(error.into()).into(),
    };
    let Grown {
        holds,
        close,
        uncertain,
        ..
    } = grown;
    let mut grown = grown.rate;
    if holds && !close {
        return PathRate {
            rate: Ok(grown),
            uncertain,
        };
    }
    let compare = |rate: &mut GeneralizedNaRate, other: &GeneralizedNaRate| {
        if close {
            rate.compare(other);
        }
        rate.pot_evals += other.pot_evals;
        rate.hess_evals += other.hess_evals;
    };
    match of_surface() {
        Ok(mut rate) if !holds => {
            compare(&mut rate, &grown);
            Ok(rate).into()
        }
        Err(refusal) if !holds => Err(refusal).into(),
        other => {
            if let Ok(other) = other {
                compare(&mut grown, &other);
            }
            PathRate {
                rate: Ok(grown),
                uncertain,
            }
        }
    }
}

/// What [`path_rate`] found.
pub(super) struct PathRate {
    pub(super) rate: Result<GeneralizedNaRate, GeneralizedNaRefusal>,
    /// [`Growth::uncertain`] of a rate with a growth, and zero for any other one.
    pub(super) uncertain: f64,
}

impl From<Result<GeneralizedNaRate, GeneralizedNaRefusal>> for PathRate {
    fn from(rate: Result<GeneralizedNaRate, GeneralizedNaRefusal>) -> Self {
        Self {
            rate,
            uncertain: 0.0,
        }
    }
}

/// The golden rule times its growth.
struct Grown {
    rate: GeneralizedNaRate,
    /// Whether it is inside all of the limits.
    holds: bool,
    /// Whether it is close to one of them, on either side.
    close: bool,
    /// See [`Growth::uncertain`].
    uncertain: f64,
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
        uncertain,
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
    fn a_weak_hop_is_the_golden_rule_at_every_energy() {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 4.0,
            bias: 6.0,
        };
        let rule = graded().unwrap();
        let strength = |coupling: f64, above: f64| {
            let system = Reduced::new(&model, 6.0, coupling).unwrap();
            let barrier = Barrier::new(system, false, &rule).unwrap();
            barrier.strength(barrier.crossing + above)
        };
        for above in [-1.0, 1.0] {
            assert!(strength(1e-4, above) < 1e-7);
            assert!((strength(0.2, above) / strength(0.1, above) - 4.0).abs() < 1e-9);
        }
        assert_eq!(strength(1e-4, 0.0), 1.0);
        assert_eq!(strength(3.0, 1.0), 1.0);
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

    /// At its own well it is the lower adiabatic surface, and at the crossing the diabatic state.
    #[test]
    fn a_lowered_well_ends_at_the_crossing() {
        let states = |x: f64| {
            let state = |from: f64| [0.5 * (x - from).powi(2), x - from, 1.0];
            [state(-3.0), state(3.0)]
        };
        let coupling = 0.7;
        let at = |x: f64| {
            let [own, other] = states(x);
            lowered(own, other, 9.0, coupling)
        };
        let depth = 9.0_f64.hypot(coupling) - 9.0;
        assert!((at(-3.0)[0] + depth).abs() < 1e-14);
        assert!((at(-1e-9)[0] - 4.5).abs() < 1e-8 && at(0.5)[0] == states(0.5)[0][0]);
        for x in [-4.0, -2.5, -1.0, -0.1] {
            let h = 1e-5;
            let slope = (at(x + h)[0] - at(x - h)[0]) / (2.0 * h);
            assert!((slope - at(x)[1]).abs() < 1e-8, "{x}: {slope} {}", at(x)[1]);
        }
    }

    /// More of the reaction goes over the top at a higher temperature.
    #[test]
    fn the_uncertain_part_falls_with_beta() {
        let parts = [2.2, 3.0, 6.0].map(|beta| found(0.5, beta).map_or(1.0, |g| g.uncertain));
        assert!(parts.windows(2).all(|pair| pair[0] > pair[1]), "{parts:?}");
        assert!(parts[2] < 0.01, "{parts:?}");
    }
}
