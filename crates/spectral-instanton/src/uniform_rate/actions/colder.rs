//! The rate of a row with its own orbit where a mode across the path softens.
//!
//! A mode that is softer away from the saddle lowers the barrier there. The orbit of
//! the bare barrier does not know that, and its plain rate can be too low by several
//! units of `ln κ`. The integral over the energies of [`super::lowered`] has it. The
//! lowered barrier puts a row at a depth that the orbits only reach when they are
//! colder than the row, so orbits are added until little of the integral lies below
//! them.

use super::{Actions, Lowered, NEXT_ORDER_MARGIN, NODES};
use crate::error::SiError;
use crate::quad::gauss_legendre_rule;
use crate::uniform_rate::{solved_orbit, CrossoverFamily, OwnOrbit};
use crate::{ColdOptions, ColdSystem, Pes};

/// Each orbit that is added below the coldest one is this much colder.
const COLDER: f64 = 1.25;
/// Largest part of the integral below the coldest orbit.
const BELOW: f64 = 0.05;
/// Change of `ln κ` without an orbit from which on it gets one on either side.
const COARSE: f64 = 0.1;
/// Most orbits that are added.
const MOST_ADDED: usize = 8;
/// `β/β_c` until which the rate goes over from that of the four usual orbits.
const ALONE_FROM: f64 = 1.36;

/// `ln κ` and the parts of its bar.
#[derive(Clone, Debug)]
pub(crate) struct ColderRate {
    pub ln_kappa: f64,
    pub bar: ColderBar,
    /// `β/β_c` of the orbits behind it.
    pub orbits_at: Vec<f64>,
    /// Part of the rate from below the coldest of them.
    pub below: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ColderBar {
    /// Size of what the modes do across the path and by themselves.
    pub across: f64,
    /// Largest change when one orbit is left out.
    pub orbits: f64,
    /// The first correction along the path at the top of the barrier, which the
    /// integral leaves out.
    pub next_order: f64,
    /// What is left out of the difference to the rate of the four usual orbits.
    pub join: f64,
    /// What the numerical errors of the orbits make of the rate.
    pub numerical: f64,
}

impl ColderBar {
    pub(crate) fn total(&self) -> f64 {
        self.across + self.orbits + self.next_order + self.join + self.numerical
    }
}

/// Why there is no such rate.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NoColderRate {
    pub reason: String,
    /// Whether an orbit is missing. The integral never goes over such a gap.
    pub missing: bool,
}

impl From<SiError> for NoColderRate {
    fn from(error: SiError) -> Self {
        Self {
            reason: error.to_string(),
            missing: false,
        }
    }
}

/// The integral over the orbits that a row needs.
struct Integral {
    ln_kappa: f64,
    below: f64,
    /// Largest change without one orbit.
    dropped: f64,
    numerical: f64,
    orbits_at: Vec<f64>,
}

impl CrossoverFamily {
    /// Coldest `β/β_c` for which [`CrossoverFamily::over_colder_energies`] was tested.
    pub(crate) const COLDEST_LOWERED: f64 = 3.0;

    /// Whether the modes across the path lower the barrier at one of the orbits.
    pub(crate) fn softens(&self) -> Result<bool, SiError> {
        Actions::through(&self.orbits).map(|(actions, _)| actions.softens)
    }

    /// The orbit at `ratio`, which is not one of the family.
    pub(crate) fn colder_orbit<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        ratio: f64,
        options: &impl Fn() -> ColdOptions<'static>,
    ) -> Result<OwnOrbit, SiError> {
        let betas = [ratio * self.beta_c, self.beta_c];
        solved_orbit(pes, system, betas, options(), options).map(|(orbit, _)| orbit)
    }

    /// The rate over the energies of the lowered barrier at `β/β_c = ratio`, from the
    /// orbits of this family and those that `orbit_at` finds. `across` is what the
    /// modes do across the path and by themselves, to first order.
    pub(crate) fn over_colder_energies(
        &self,
        ratio: f64,
        across: f64,
        orbit_at: impl FnMut(f64) -> Result<OwnOrbit, SiError>,
    ) -> Result<ColderRate, NoColderRate> {
        if let Some((at, reason)) = self.refused.first() {
            return Err(missing(*at, reason));
        }
        let rule = gauss_legendre_rule(NODES)?;
        let usual = Actions::through(&self.orbits)?.0.ln_kappa(ratio, &rule)?;
        let found = self.integral(ratio, orbit_at)?;
        let own = found.ln_kappa + across;
        let from = Self::OWN_ORBIT_FROM;
        let share = ((ratio - from) / (ALONE_FROM - from)).clamp(0.0, 1.0);
        let next_order = (self.orbits.iter().take(2))
            .map(|orbit| orbit.next_order.abs())
            .fold(0.0, f64::max);
        Ok(ColderRate {
            ln_kappa: usual + share * (own - usual),
            bar: ColderBar {
                across: share * across.abs(),
                orbits: found.dropped,
                next_order: NEXT_ORDER_MARGIN * next_order,
                join: (1.0 - share) * (own - usual).abs(),
                numerical: found.numerical,
            },
            orbits_at: found.orbits_at,
            below: found.below,
        })
    }

    fn integral(
        &self,
        ratio: f64,
        mut orbit_at: impl FnMut(f64) -> Result<OwnOrbit, SiError>,
    ) -> Result<Integral, NoColderRate> {
        let rule = gauss_legendre_rule(NODES)?;
        let mut orbits = self.orbits.clone();
        let most = orbits.len() + MOST_ADDED;
        let mut add = |orbits: &mut Vec<OwnOrbit>, at: f64| {
            let orbit = orbit_at(at).map_err(|error| missing(at, &error.to_string()))?;
            let place = orbits.partition_point(|other| other.ratio < orbit.ratio);
            orbits.insert(place, orbit);
            Ok::<_, NoColderRate>(())
        };
        loop {
            let actions = Actions::through(&orbits)?.0;
            let coldest = orbits[orbits.len() - 1].ratio;
            let (_, below) = actions.with_the_rest(ratio, &rule)?;
            if below <= BELOW {
                break;
            }
            if orbits.len() == most {
                return Err(NoColderRate {
                    reason: format!(
                        "{:.0} % of the rate lies below the orbit at β/β_c = {coldest:.2}, the \
                         last of the {MOST_ADDED} colder ones",
                        100.0 * below
                    ),
                    missing: false,
                });
            }
            add(&mut orbits, COLDER * coldest)?;
        }
        loop {
            let actions = Actions::through(&orbits)?.0;
            let (ln_kappa, below) = actions.with_the_rest(ratio, &rule)?;
            let change = |other: Actions| -> Result<f64, SiError> {
                Ok((other.ln_kappa(ratio, &rule)? - ln_kappa).abs())
            };
            // The first orbit holds the top of the barrier, as in the usual four.
            let mut widest = (0, 0.0);
            for i in 1..orbits.len() {
                let moved = change(actions.without(i))?;
                if moved > widest.1 {
                    widest = (i, moved);
                }
            }
            let (at, dropped) = widest;
            if dropped <= COARSE || orbits.len() == most {
                let mut squares = 0.0;
                for (i, orbit) in orbits.iter().enumerate() {
                    squares += change(actions.moved(i, orbit.bar - orbit.tolerance))?.powi(2);
                }
                let tolerance = orbits.iter().map(|o| o.tolerance).fold(0.0, f64::max);
                let largest = orbits.iter().map(|o| o.bar).fold(0.0, f64::max);
                return Ok(Integral {
                    ln_kappa,
                    below,
                    dropped,
                    numerical: largest.max(tolerance + squares.sqrt()),
                    orbits_at: orbits.iter().map(|orbit| orbit.ratio).collect(),
                });
            }
            let ratios = orbits[at - 1..orbits.len().min(at + 2)].iter();
            let ratios: Vec<f64> = ratios.map(|orbit| orbit.ratio).collect();
            for pair in ratios.windows(2) {
                if orbits.len() < most {
                    add(&mut orbits, (pair[0] * pair[1]).sqrt())?;
                }
            }
        }
    }
}

fn missing(at: f64, reason: &str) -> NoColderRate {
    NoColderRate {
        reason: format!("the orbit at β/β_c = {at:.3} was not found: {reason}"),
        missing: true,
    }
}

impl Actions {
    /// `ln κ`, and how much of the rate comes from below the coldest orbit.
    fn with_the_rest(
        &self,
        ratio: f64,
        rule: &crate::quad::QuadratureRule,
    ) -> Result<(f64, f64), SiError> {
        let last = self.knots[self.knots.len() - 1].depth;
        self.ln_kappa_and_rest(ratio, Lowered::new(self).moved(last), rule)
    }
}
