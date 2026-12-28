//! Rate over a low barrier, from the exact transmission between its two sides.
//!
//! With less than about `2 k_B T` of barrier no path is clear of its top, and the sums over
//! paths or levels have no rate. Nearly all of the reaction goes over the top there, and the
//! probability `N(E)` that a particle passes gives it:
//! ```text
//! k Z_R = integral of N(E) exp(-beta E) dE / (2 pi hbar).
//! ```
//! Both sides are open. The lower adiabatic surface is constant beyond its minima, or beyond the
//! place where a repulsive product is constant, so a particle that has passed does not come back.
//! The upper surface goes on as it is and stays closed. `N(E)` has every order of the coupling,
//! the tunnelling and the reflection above the top. Nothing is fitted.
//!
//! What this leaves out is that the reactant is a well. Its levels take the place of the integral
//! over the energy, and the rate would be `omega / (2 pi) sum_n N(E_n) exp(-beta E_n)` with levels
//! at a distance `hbar omega`. Where the lowest one lies is not certain so close to the top. The
//! error has half of the logarithm between the sums with levels from the minimum on and from half
//! a quantum above it.

use rgsafemath_core::{exact_sum_f64, exp_certified, ln_certified};

use super::model::{GeneralizedNaModel, Reduced};
use super::scattering::{Channels, OpenEnds};
use super::PI;
use crate::error::SiError;
use crate::quad::gauss_legendre_rule;

/// Barrier on the lower adiabatic surface in units of `k_B T` below which this rate is sought.
pub const LOW_BARRIER: f64 = 2.0;

/// Places between the wells at which the search for the barrier looks at the slope.
const PLACES: usize = 4000;

/// Largest sector in units of `sqrt(hbar / (m omega))`. The error is from twice this size.
const SECTOR: f64 = 0.03;

/// Panels and Gauss nodes for the integral over `u = sqrt(E)`.
const PANELS: usize = 6;
const NODES: usize = 24;

/// Exponent `beta E` above the top at which the integral and the sums end.
const TAIL: f64 = 34.0;

/// Distance by which an end moves for its part of the error, in units of
/// `sqrt(hbar / (m omega))` and of its distance to the top.
const MOVED_END: [f64; 2] = [0.3, 0.5];

/// Part of the error that is always there.
const LEAST_ERROR: f64 = 0.03;

/// The curves end where their first two derivatives are below this, in units of the quantum and
/// the length of the reactant, and the search for this place in these units.
const FLAT: f64 = 1e-4;
const SEARCH_STEP: f64 = 0.1;
const MOST_POSITIONS: usize = 1000;

/// Rate over a low barrier.
#[derive(Debug, Clone, Copy)]
pub struct LowBarrierRate {
    /// `k Z_R`.
    pub rate_zr: f64,
    /// Estimated error of `ln(rate_zr)` by the levels of the reactant.
    pub level_error: f64,
    /// The same by the places of the two ends.
    pub end_error: f64,
    /// The same by the size of the sectors.
    pub numerical_error: f64,
}

impl LowBarrierRate {
    /// Estimated relative error of the rate.
    pub fn error(&self) -> f64 {
        self.level_error + self.end_error + self.numerical_error
    }
}

/// What [`low_barrier_rate`] finds on the lower adiabatic surface.
#[derive(Debug, Clone, Copy)]
pub enum LowBarrier {
    /// A barrier below [`LOW_BARRIER`] with its rate.
    Rate(LowBarrierRate),
    /// A barrier of this height in units of `k_B T`, to which this rate does not belong.
    High(f64),
    /// No barrier, so the reactant is no state of its own.
    Absent,
}

/// The barrier on the lower adiabatic surface, in units of `k_B T` above the reactant.
#[derive(Debug, Clone, Copy)]
pub(super) struct Top {
    /// Minima of the reactant and of the product, without one for a repulsive product.
    reactant: f64,
    product: Option<f64>,
    place: f64,
    pub(super) height: f64,
}

/// Value and slope of the lower adiabatic surface.
fn lower(system: &Reduced, x: f64) -> [f64; 2] {
    let [[v0, dv0, _], [v1, dv1, _]] = system.states(x);
    let (gap, slope) = (0.5 * (v0 - v1), 0.5 * (dv0 - dv1));
    let root = gap.hypot(system.coupling);
    [
        v0.min(v1) - system.coupling * (system.coupling / (gap.abs() + root)),
        0.5 * (dv0 + dv1) - gap * slope / root,
    ]
}

/// The first barrier from the reactant on. `None` when the surface has none between the wells.
pub(super) fn top(system: &Reduced) -> Option<Top> {
    let [left, right] = system.wells;
    let place = |i: usize| left + (right - left) * i as f64 / PLACES as f64;
    let slope = |x: f64| lower(system, x)[1];
    // The place between two neighbours at which the sign of the slope changes.
    let turn = |i: usize, sign: f64| {
        let (mut low, mut high) = (place(i - 1), place(i));
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if sign * slope(middle) > 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    };
    let first = |from: usize, holds: &dyn Fn(f64) -> bool| {
        (from..=PLACES).find(|&i| holds(slope(place(i))))
    };
    let rises = first(0, &|slope| slope > 0.0)?;
    let falls = first(rises, &|slope| slope < 0.0)?;
    let reactant = if rises == 0 { left } else { turn(rises, -1.0) };
    let summit = turn(falls, 1.0);
    let product = first(falls, &|slope| slope > 0.0).map(|i| turn(i, -1.0));
    Some(Top {
        reactant,
        product,
        place: summit,
        height: lower(system, summit)[0] - lower(system, reactant)[0],
    })
}

/// The reaction in units of the quantum and the length of the reactant.
struct Passage<'a> {
    channels: Channels<'a>,
    /// Inverse temperature.
    beta: f64,
    /// Energies of the minimum of the reactant and of the top.
    bottom: f64,
    top: f64,
    /// Quantum of the lower surface at the reactant.
    quantum: f64,
}

impl Passage<'_> {
    /// `ln` of the integral of `N(E) exp(-beta E) / (2 pi)`.
    fn integral(&self, ends: [f64; 2], sector: f64) -> Result<f64, SiError> {
        let open = OpenEnds::new(&self.channels, ends, sector);
        let rule = gauss_legendre_rule(NODES)?;
        let lowest = open.lowest();
        let highest = ((self.top - lowest).max(0.0) + TAIL / self.beta).sqrt();
        let half = 0.5 * highest / PANELS as f64;
        let mut terms = Vec::with_capacity(PANELS * NODES);
        for panel in 0..PANELS {
            let centre = (2 * panel + 1) as f64 * half;
            for (x, w) in rule.nodes.iter().zip(&rule.weights) {
                let u = centre + half * x;
                let weight = 2.0 * half * w * u * exp_certified(-self.beta * u * u);
                terms.push(weight * open.probability(lowest + u * u)?);
            }
        }
        Ok(ln_certified(exact_sum_f64(&terms) / (2.0 * PI)) - self.beta * lowest)
    }

    /// `ln` of the same with levels from `lowest` quanta above the minimum on.
    fn levels(&self, ends: [f64; 2], sector: f64, lowest: f64) -> Result<f64, SiError> {
        let open = OpenEnds::new(&self.channels, ends, sector);
        let scale = open.lowest();
        let end = (self.top - scale).max(0.0) + TAIL / self.beta;
        let mut terms = Vec::new();
        for n in 0.. {
            let above = self.bottom - scale + (n as f64 + lowest) * self.quantum;
            if above > end {
                break;
            }
            if above > 0.0 {
                let weight = self.quantum * exp_certified(-self.beta * above);
                terms.push(weight * open.probability(scale + above)?);
            }
        }
        Ok(ln_certified(exact_sum_f64(&terms) / (2.0 * PI)) - self.beta * scale)
    }
}

/// Rate `k Z_R` over a barrier below [`LOW_BARRIER`].
///
/// # Errors
///
/// An inverse temperature or a coupling outside its range, a reactant without a minimum, a repulsive product that does not
/// become constant, and a rate outside the range of `f64`.
pub fn low_barrier_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
) -> Result<LowBarrier, SiError> {
    let system = Reduced::new(model, beta, delta)?;
    let Some(top) = top(&system) else {
        return Ok(LowBarrier::Absent);
    };
    if !(top.height < LOW_BARRIER) {
        return Ok(LowBarrier::High(top.height));
    }
    let well = (system.reactant_well())
        .ok_or_else(|| SiError::value("the potential of the reactant has no minimum"))?;
    let omega = well.frequency / system.time;
    let channels = Channels::in_units_of(model, omega, delta);
    let unit = channels.length;
    let place = |x: f64| (system.length * x + system.centre()) / unit;
    let scaled = beta * channels.energy;
    let energy = |x: f64| lower(&system, x)[0] / scaled;

    let end = match top.product {
        Some(x) => place(x),
        None => {
            let (length, energy) = (channels.length, channels.energy);
            let flat = |x: &f64| {
                [model.v0_jet(x * length), model.v1_jet(x * length)]
                    .iter()
                    .all(|jet| {
                        jet.1.abs() * length < FLAT * energy
                            && jet.2.abs() * length * length < FLAT * energy
                    })
            };
            let from = place(top.place);
            let mut places = (1..=MOST_POSITIONS).map(|i| from + SEARCH_STEP * i as f64);
            places.find(flat).ok_or_else(|| {
                SiError::value("the curves do not become constant at a large distance")
            })?
        }
    };
    let ends = [place(top.reactant), end];
    let step = 1e-3 / well.frequency.sqrt();
    let slopes = [step, -step].map(|shift| lower(&system, top.reactant + shift)[1]);
    let stiffness = ((slopes[0] - slopes[1]) / (2.0 * step)).max(0.0);
    let passage = Passage {
        channels,
        beta: scaled,
        bottom: energy(top.reactant),
        top: energy(top.place),
        quantum: stiffness.sqrt() / well.frequency,
    };

    let ln_rate = passage.integral(ends, SECTOR)?;
    let coarse = passage.integral(ends, 2.0 * SECTOR)?;
    let mut end_error: f64 = 0.0;
    for side in [0, 1] {
        if side == 1 && top.product.is_none() {
            continue;
        }
        let distance = MOVED_END[0].min(MOVED_END[1] * (ends[side] - place(top.place)).abs());
        for shift in [-distance, distance] {
            let mut moved = ends;
            moved[side] += shift;
            let change = passage.integral(moved, 2.0 * SECTOR)? - coarse;
            end_error = end_error.max(change.abs());
        }
    }
    // A minimum without a curvature has no quantum, and its levels are as close as those of the
    // integral.
    let level_error = if passage.quantum * scaled > 1e-3 {
        let [from_minimum, from_half] =
            [0.0, 0.5].map(|lowest| passage.levels(ends, 2.0 * SECTOR, lowest));
        0.5 * (from_minimum? - from_half?).abs()
    } else {
        0.0
    };
    let rate_zr = ln_rate.exp() * omega;
    let found = LowBarrierRate {
        rate_zr,
        level_error: level_error + LEAST_ERROR,
        end_error,
        numerical_error: (coarse - ln_rate).abs(),
    };
    if rate_zr.is_normal() && found.error().is_finite() {
        Ok(LowBarrier::Rate(found))
    } else {
        Err(SiError::value(
            "the rate over the low barrier is outside the range of f64",
        ))
    }
}
