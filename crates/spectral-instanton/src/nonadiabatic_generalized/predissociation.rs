//! A bound state that decays through its crossing with a repulsive state.

use super::flux_side::{plain_correlation, settled, ExactFluxSideOptions, ExactFluxSideRate};
use super::flux_states::Rounded;
use super::model::{GeneralizedNaModel, Reduced};
use super::scattering::Channels;
use crate::error::SiError;

/// Distance of the wall behind the bound state, in steps of its length unit, at which the
/// search for it ends.
const FARTHEST_WALL: usize = 200;

/// Rounding error of a matrix element between two eigenvectors.
const ROUNDING: f64 = 1e-14;

/// The bound curve `D - D (1 + a y + b y^2) exp(-a y)` with `y = r - r_e`, whose minimum
/// is zero.
#[derive(Debug, Clone, Copy)]
pub struct BoundCurve {
    /// Energy of dissociation `D`.
    pub depth: f64,
    /// Distance `r_e` of the minimum.
    pub position: f64,
    /// `a`.
    pub steepness: f64,
    /// `b`, zero for the Rydberg function.
    pub quadratic: f64,
}

/// The repulsive curve `E + A exp(-a y + b y^2)` with `y = r - r_0`.
#[derive(Debug, Clone, Copy)]
pub struct RepulsiveCurve {
    /// Energy `E` of the fragments above the minimum of the bound curve.
    pub asymptote: f64,
    /// Energy `A` at `r_0` above the fragments.
    pub height: f64,
    /// `r_0`.
    pub position: f64,
    /// `a`.
    pub steepness: f64,
    /// `b`.
    pub quadratic: f64,
}

/// Two-state model of predissociation along a bond of length `r = crossing + x`.
#[derive(Debug, Clone, Copy)]
pub struct Predissociation {
    hbar: f64,
    mass: f64,
    bound: BoundCurve,
    repulsive: RepulsiveCurve,
    crossing: f64,
}

impl Predissociation {
    /// # Errors
    ///
    /// Parameters outside their range, and curves that do not cross outside the minimum of
    /// the bound one while the other still falls.
    pub fn new(
        mass: f64,
        hbar: f64,
        bound: BoundCurve,
        repulsive: RepulsiveCurve,
    ) -> Result<Self, SiError> {
        let positive = [
            mass,
            hbar,
            bound.depth,
            bound.steepness,
            repulsive.height,
            repulsive.steepness,
        ];
        let finite = [
            bound.position,
            bound.quadratic,
            repulsive.asymptote,
            repulsive.position,
            repulsive.quadratic,
        ];
        if !positive.iter().all(|v| v.is_finite() && *v > 0.0)
            || !finite.iter().all(|v| v.is_finite())
        {
            return Err(SiError::value(
                "the mass, hbar, the depth, the height and both steepnesses must be positive, \
                 and the other parameters finite",
            ));
        }
        if !(2.0 * bound.quadratic < bound.steepness * bound.steepness) {
            return Err(SiError::value(
                "the bound curve has no minimum at its position unless 2 b < a^2",
            ));
        }
        let mut own = Self {
            hbar,
            mass,
            bound,
            repulsive,
            crossing: 0.0,
        };
        let gap = |r: f64| own.v0_jet(r).0 - own.v1_jet(r).0;
        let step = 0.02 / bound.steepness;
        let last = (0..1000)
            .map(|i| bound.position + step * f64::from(i))
            .take_while(|&r| gap(r) < 0.0)
            .last();
        let Some(mut low) = last else {
            return Err(SiError::value(
                "the repulsive curve lies below the bound one at its minimum",
            ));
        };
        let mut high = low + step;
        loop {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                break;
            }
            if gap(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        if !(gap(high) >= 0.0 && own.v1_jet(high).1 < 0.0) {
            return Err(SiError::value(
                "the repulsive curve does not cross the bound one while it falls",
            ));
        }
        own.crossing = high;
        Ok(own)
    }

    /// Bond length at the crossing, where `x = 0`.
    pub fn crossing(&self) -> f64 {
        self.crossing
    }

    /// Energy of the dissociation of the bound curve above its minimum.
    pub(super) fn dissociation(&self) -> f64 {
        self.bound.depth
    }
}

impl GeneralizedNaModel for Predissociation {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        let (a, b) = (self.bound.steepness, self.bound.quadratic);
        let y = x + self.crossing - self.bound.position;
        let p = 1.0 + a * y + b * y * y;
        let dp = a + 2.0 * b * y;
        let e = self.bound.depth * rgsafemath_core::exp_certified(-a * y);
        (
            self.bound.depth - p * e,
            -(dp - a * p) * e,
            -(2.0 * b - 2.0 * a * dp + a * a * p) * e,
        )
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let (a, b) = (self.repulsive.steepness, self.repulsive.quadratic);
        let y = x + self.crossing - self.repulsive.position;
        let e = self.repulsive.height * rgsafemath_core::exp_certified(-a * y + b * y * y);
        let g = -a + 2.0 * b * y;
        (self.repulsive.asymptote + e, e * g, e * (g * g + 2.0 * b))
    }

    fn mass(&self) -> f64 {
        self.mass
    }

    fn hbar(&self) -> f64 {
        self.hbar
    }

    fn x_reactant_guess(&self) -> f64 {
        self.bound.position - self.crossing
    }

    /// The repulsive state has no well. The mirror image of the other one is behind the
    /// barrier.
    fn x_product_guess(&self) -> f64 {
        self.crossing - self.bound.position
    }
}

/// Rate `k Z_R` of the decay, from the plateau of the flux-side correlation function.
///
/// It is exact only for narrow levels. The value is read at [`ExactFluxSideOptions::time`],
/// and a level of the width `Gamma` has fallen by `exp(-Gamma t / hbar)` then, which the
/// plateau does not show. [`predissociation_width_rate`](super::predissociation_width_rate)
/// has no such time.
///
/// The bound state has no particles that come in, so there is no scattering rate. The
/// plateau lasts from the time at which the fragments have left the crossing until they
/// come back from the wall. The options are in units of the harmonic frequency of the bound
/// state, and `surface` is a fraction of the distance between its minimum and the crossing,
/// see [`ExactFluxSideOptions::for_a_bound_state`].
///
/// # Errors
///
/// As for [`exact_two_channel_flux_side_rate`](super::exact_two_channel_flux_side_rate),
/// and a rate that is not clear of the rounding errors of the fragments, whose energies are
/// far below those of the bound state when the reaction is strongly exothermic.
pub fn exact_predissociation_rate(
    model: &Predissociation,
    beta: f64,
    delta: f64,
    opts: &ExactFluxSideOptions,
) -> Result<ExactFluxSideRate, SiError> {
    let system = Reduced::new(model, beta, delta)?;
    let well = system
        .reactant_well()
        .ok_or_else(|| SiError::value("the bound curve has no minimum"))?;
    let omega = well.frequency / system.time;
    let channels = Channels::in_units_of(model, omega, delta);
    let closed = |x: f64| channels.potentials(x).iter().all(|&v| v > 2.0 * opts.e_max);
    let minimum = model.x_reactant_guess() / channels.length;
    let wall = (1..=FARTHEST_WALL)
        .map(|i| minimum - 0.1 * i as f64)
        .find(|&x| closed(x))
        .ok_or_else(|| SiError::value("the bound curve does not rise behind its minimum"))?;
    let beta = beta * channels.energy;
    let corners = [wall, -minimum + opts.wall];
    let x_alpha = opts.surface * -minimum;
    let (correlation, lowest) = plain_correlation(&channels, beta, x_alpha, &corners, opts)?;
    let states = (opts.wall * opts.e_max).max(1.0);
    let floor =
        states * opts.e_max * ROUNDING * ROUNDING * rgsafemath_core::exp_certified(-beta * lowest);
    // The floor is only an estimate.
    let error = 10.0 * floor;
    settled(
        |time| Rounded {
            rate: correlation(time),
            error,
        },
        beta,
        omega,
        opts,
    )
}
