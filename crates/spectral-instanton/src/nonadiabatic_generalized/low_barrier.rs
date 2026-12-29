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
//! the tunnelling and the reflection above the top.
//!
//! Between two equal wells this integral is the rate. Each level has a partner on the other side
//! and none is emptied, so the reactant stays as it is at equilibrium. Another product keeps what
//! it gets. The levels
//! `E_n = U + (n + 1/2) hbar omega` of the reactant, with `omega` that of the lower
//! surface, are then emptied within a few vibrations, and the rate is
//! ```text
//! k Z_R = omega / (2 pi) sum_n f(N(E_n)) exp(-beta E_n).
//! ```
//! `f(N) = N` is the rate at which a thermal reactant passes for the first time. The inverse time
//! at which `1/e` of a level is left, when the part `N` of it leaves in each vibration, has
//! `f(N) = -ln(1 - N)` for a small `N` and `f(1) = 1 / (1 - 1/e)`. Wave packets show that a
//! reactant leaves faster than this when most of it is above the barrier from the start, because
//! it is no level then: up to 1.6 times for the mean `N` of one. This factor is the only number
//! in the rate that comes from a comparison. The two rates differ by at most a factor of 2.5. Both are a
//! rate of such a reactant, so the result is their geometric mean and its error holds both.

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

/// Place of the lowest level above the minimum in quanta, and the one that gives its error. The
/// levels of a well that opens above them are lower than those of a parabola.
const LOWEST: [f64; 2] = [0.5, 0.4];

/// Parts of the error by the place of the levels: of the change between the two places, with the
/// product another one than the reactant and with two equal wells.
const PLACE_ERROR: [f64; 2] = [1.5, 0.5];

/// Part by which the reactant leaves faster than its levels when all of it is above the barrier. It
/// goes with the square of the mean probability to pass.
const ABOVE: f64 = 0.6;

/// Least distance of two levels in units of `k_B T`. A sum with a smaller one is the integral.
const LEAST_QUANTUM: f64 = 0.05;

/// The wells are equal when their minima on the lower surface differ by less than this part of the
/// quantum of the reactant.
const EQUAL: f64 = 1e-6;

/// Exponent `beta E` above the top at which the integral and the sums end.
const TAIL: f64 = 34.0;

/// Distance by which an end moves for its part of the error, in units of
/// `sqrt(hbar / (m omega))` and of its distance to the top.
const MOVED_END: [f64; 2] = [0.3, 0.5];

/// Part of the error that is always there, with another product and with two equal wells.
const LEAST_ERROR: [f64; 2] = [0.1, 0.05];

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
    /// Estimated error of `ln(rate_zr)` by the levels of the reactant: by their places and by how
    /// fast each one is emptied.
    pub level_error: f64,
    /// The same by the places of the two ends.
    pub end_error: f64,
    /// The same by the size of the sectors.
    pub numerical_error: f64,
    /// Whether the two wells on the lower surface are equal, so that no level is emptied.
    pub equal_wells: bool,
}

impl LowBarrierRate {
    /// Estimated error of `ln(rate_zr)`.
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
    equal: bool,
}

/// `ln` of the rate in units of the frequency of the reactant, by two ways to count.
#[derive(Clone, Copy)]
struct Sums {
    /// Every particle that passes for the first time.
    passed: f64,
    /// The inverse time after which `1/e` of a level is left, with [`ABOVE`].
    emptied: f64,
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

    /// The same with levels from `lowest` quanta above the minimum on.
    fn levels(&self, ends: [f64; 2], sector: f64, lowest: f64) -> Result<Sums, SiError> {
        let open = OpenEnds::new(&self.channels, ends, sector);
        let quantum = self.quantum.max(LEAST_QUANTUM / self.beta);
        let end = self.top - self.bottom + TAIL / self.beta;
        let (mut all, mut passed, mut emptied) = (Vec::new(), Vec::new(), Vec::new());
        for n in 0.. {
            let above = (n as f64 + lowest) * quantum;
            if above > end {
                break;
            }
            let weight = quantum * exp_certified(-self.beta * above);
            let probability = open.probability(self.bottom + above)?;
            all.push(weight);
            passed.push(weight * probability);
            emptied.push(weight * inverse_time(probability));
        }
        let ln_sum = |terms: &[f64]| {
            ln_certified(exact_sum_f64(terms) / (2.0 * PI)) - self.beta * self.bottom
        };
        let mean = exact_sum_f64(&passed) / exact_sum_f64(&all);
        Ok(Sums {
            passed: ln_sum(&passed),
            emptied: ln_sum(&emptied) + ln_certified(1.0 + ABOVE * mean * mean),
        })
    }

    /// `ln` of the rate.
    fn ln_rate(&self, ends: [f64; 2], sector: f64) -> Result<f64, SiError> {
        if self.equal {
            return self.integral(ends, sector);
        }
        let sums = self.levels(ends, sector, LOWEST[0])?;
        Ok(0.5 * (sums.passed + sums.emptied))
    }

    /// Error of [`Self::ln_rate`] by the levels.
    fn level_error(&self, ends: [f64; 2], sector: f64) -> Result<f64, SiError> {
        let [middle, lower] = LOWEST.map(|lowest| self.levels(ends, sector, lowest));
        let (middle, lower) = (middle?, lower?);
        Ok(if self.equal {
            (self.integral(ends, sector)? - middle.passed).abs()
                + PLACE_ERROR[1] * (middle.passed - lower.passed).abs()
                + LEAST_ERROR[1]
        } else {
            0.5 * (middle.emptied - middle.passed)
                + PLACE_ERROR[0] * (middle.emptied - lower.emptied).abs()
                + LEAST_ERROR[0]
        })
    }
}

/// The inverse time in vibrations after which `1/e` of a level is left. The part `probability` of
/// what is there leaves evenly in each vibration.
fn inverse_time(probability: f64) -> f64 {
    let p = probability.clamp(0.0, 1.0);
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0 / (1.0 - (-1.0_f64).exp());
    }
    let rate = -(-p).ln_1p();
    let whole = (1.0 / rate).floor();
    // `ln` of what is left after the whole vibrations, as a part of `1/e`.
    let rest = 1.0 - whole * rate;
    1.0 / (whole - (-rest).exp_m1() / p)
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
    let bottom = energy(top.reactant);
    let quantum = stiffness.sqrt() / well.frequency;
    let passage = Passage {
        channels,
        beta: scaled,
        bottom,
        top: energy(top.place),
        quantum,
        equal: (top.product).is_some_and(|x| (energy(x) - bottom).abs() < EQUAL * quantum),
    };

    let ln_rate = passage.ln_rate(ends, SECTOR)?;
    let coarse = passage.ln_rate(ends, 2.0 * SECTOR)?;
    let mut end_error: f64 = 0.0;
    for side in [0, 1] {
        if side == 1 && top.product.is_none() {
            continue;
        }
        let distance = MOVED_END[0].min(MOVED_END[1] * (ends[side] - place(top.place)).abs());
        for shift in [-distance, distance] {
            let mut moved = ends;
            moved[side] += shift;
            let change = passage.ln_rate(moved, 2.0 * SECTOR)? - coarse;
            end_error = end_error.max(change.abs());
        }
    }
    let rate_zr = ln_rate.exp() * omega;
    let found = LowBarrierRate {
        rate_zr,
        level_error: passage.level_error(ends, 2.0 * SECTOR)?,
        end_error,
        numerical_error: (coarse - ln_rate).abs(),
        equal_wells: passage.equal,
    };
    if rate_zr.is_normal() && found.error().is_finite() {
        Ok(LowBarrier::Rate(found))
    } else {
        Err(SiError::value(
            "the rate over the low barrier is outside the range of f64",
        ))
    }
}
