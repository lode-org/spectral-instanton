//! Instanton rate integrated over a soft, doubly degenerate bend.
//!
//! The orbit of a reaction with a threefold axis is straight at high
//! temperature. Its softest fluctuation can be a degenerate pair, the bend.
//! On some surfaces the eigenvalue `λ` of that pair falls through zero on
//! cooling, at the split temperature. There the straight orbit goes from
//! Morse index 1 to 3, and three equivalent bent orbits of index 1 take over.
//! The Gaussian factor `1/|λ|` of the pair diverges at the split, and near it
//! the action changes by less than `ħ` between the straight and the bent
//! orbits, so neither orbit has a Gaussian neighbourhood.
//!
//! The Corchado 2009 (CBE) surface of H + CH4 splits at 57.52 K. That is a
//! property of the surface and not of the reaction: CCSD(T) energies keep the
//! straight orbit stable at 55 K.
//!
//! The pair is integrated instead. With `z` the amplitude of the pair and
//! every other mode relaxed at fixed `z`,
//!
//! ```text
//! ln κ = ln κ_G + ln ∫ d²z exp(−ΔS(z)) P(z) − ln ∫_G,
//! ```
//!
//! where `κ_G` is the Gaussian rate of the orbit of Morse index 1, which is
//! the straight orbit above the split and one bent orbit below, `∫_G` is the
//! Gaussian approximation of the same integral about that orbit, and `P(z)`
//! holds the determinant of the other modes and the Jacobians of the rigid
//! motions and of the imaginary-time phase. The other modes stay Gaussian.
//! The plane contains the straight orbit and every bent one, so nothing is
//! multiplied by three. At the split `κ_G` and `∫_G` diverge together and the
//! integrated rate stays finite.
//!
//! `κ_G` comes from the cold solver and the two integrals from one ring
//! polymer, on which most of the discretization error cancels between them.
//! Both use the surface through products along single directions, so a product
//! that is a difference of forces serves as well as an exact one.
//!
//! The gauge is one fixed slice: `y = g·(y₀ + C z + w)` with `w` orthogonal
//! to `C`, to the rigid generators at `y₀` and to its velocity. The Jacobian
//! of the slice is `|det U₀ᵀ G(y)| · |v₀ · ẏ|`.
//!
//! The integral is done in polar coordinates with rules of
//! [`crate::quad`]: Gauss–Jacobi with the weight `r` along a ray, and
//! Gauss–Chebyshev in `cos 3φ`, which is the only angle a threefold axis with
//! a mirror plane leaves. The relaxed rings are followed outwards with
//! [`rgmin::continuation`].

use std::f64::consts::PI;

pub(crate) mod single;

use rgmin::continuation::{
    continue_natural, Advance, ContinuationError, Leg, NaturalBranch, NaturalOptions,
};

use serde::Serialize;

use crate::cbe;
use crate::carried::invariant_hessian;
use crate::cbe_ring::{Factor, Sector};
use crate::cold::{
    cold_ln_kappa_from_uniform, cold_ln_kappa_with_orbit, system_motion, ColdOptions, ColdRate,
};
use crate::error::SiError;
use crate::held_action::{self, Place, Slopes};
use crate::node_hessians::{rigid_motions_are_free, NodeHessians};
use crate::pes::{
    BernsteinOrbit, DirectionalProduct, EnclosedProduct, Pes, PesDeriv, Phase, TaylorRefusal,
};
use crate::quad::gauss_jacobi_rule;
use crate::rigid::RigidSymmetry;
use crate::step_error::Orbit;
use crate::uniform_rate::{crossover_beta_of, known_saddle, OwnOrbit};
use crate::{linalg, spectral, ColdSystem, KB_DEFAULT};

/// Start of every refusal of an integral over a soft mode next to the
/// temperature where the orbit splits. The Gaussian rate diverges there.
pub(crate) const NEAR_SPLIT: &str = "the temperature is too close to";

/// Start of every refusal of an integral over the bend that was begun and could
/// not be finished. The bend can then move the rate by any amount.
pub(crate) const UNFINISHED: &str = "the bend integral was not finished";
/// Where a ray stops in units of the bend at which its ring ends. Close to that
/// end the prefactor diverges, as the fourth root of the distance.
const SHORT_OF_END: f64 = 0.95;
/// Largest share of the integral over the bend that may lie beyond its end.
const LARGEST_REST: f64 = 0.02;
/// How often the rays may be shortened. Once is enough where every ray and both
/// rings end at about the same bend.
const ATTEMPTS: usize = 10;

/// Rigid motions of a free nonlinear molecule.
pub(crate) const RIGID: usize = 6;
/// Vectors of the block inverse iteration for the modes nearest zero, in
/// turn until the bend is among them.
const SOFT_BLOCKS: [usize; 3] = [6, 12, 24];
const SOFT_SWEEPS: usize = 12;
/// Least block for all pairs that can be the bend.
const PAIR_BLOCK: usize = 24;
/// Two eigenvalues closer than this, relative to the gap to the next one, are
/// a degenerate pair.
const DEGENERACY: f64 = 1e-3;
/// Two pairs closer than this, relative to their curvature, are one level of four
/// modes. Any two vectors of it look like a pair.
const ONE_LEVEL: f64 = 1e-6;
/// Pairs up to this many times as stiff as the softest one can be the bend.
const STIFFEST_PAIR: f64 = 3.0;
/// `cm⁻¹` in a hartree.
const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_2;
/// The integral takes every pair whose estimate is at least this share of the
/// largest one.
const CLOSE: f64 = 0.5;
/// `1/3` of the change under a doubling is left of an error in `1/n²`.
const RICHARDSON: f64 = 1.0 / 3.0;
/// Largest `β_N ω` on the ring of [`estimated_shifts`], for the stiffest mode at
/// the saddle or at either end of the orbit. The bond that is formed can be the
/// stiffest one: on CD3 + H2 at 100 K a ring that only resolves the saddle has
/// 25 beads, and its integral is off by 0.08.
const ESTIMATE_STEP: f64 = 0.8;
/// Beads of the second ring over those of the first. The change from one to the
/// other gives the error of the first.
const ESTIMATE_COARSE: f64 = 0.75;
/// Where [`estimated_shifts`] looks first, as `u = curvature r²/2`. A harmonic
/// integrand has fallen by `u` there.
const ESTIMATE_FIRST: f64 = 0.5;
/// How far the integrand has fallen at the second point, and the largest `u` of
/// that point.
const ESTIMATE_FALL: f64 = 2.5;
const ESTIMATE_LAST: f64 = 3.0;
/// Fall at the first point beyond which a bend is too close to the split for two
/// points. On H + CH4 it is 0.62 at 100 K and 0.95 at 90 K, where the estimate is
/// off by 0.04.
const ESTIMATE_SPLITS: f64 = 1.0;
/// Hessians of the whole ring after which one ring of [`estimated_shifts`] gives
/// up. The two rings together took at most 70 on H + CH4, CH3 + H2 and CD3 + H2
/// from 300 to 90 K.
const ESTIMATE_HESSIANS: usize = 150;
/// Largest Cartesian distance, in bohr, of a ring whose Hessians
/// [`estimated_shifts`] takes over. They move the shift by less than 1e-5.
const SAME_RING: f64 = 1e-6;
/// The Hessians of the ring before are used again while they make every step
/// this much shorter than the last.
const SHRINKS: f64 = 0.4;
/// Points on each ray of [`shift_at_rest`], and by how much its integrand has
/// fallen at the end of the ray, in natural logarithms. The shift uses the second
/// order and its error the change from the first.
const REST_ORDERS: [usize; 2] = [8, 12];
const REST_FALL: f64 = 10.0;
/// Rays of [`shift_at_rest`]. Four of them leave no error from the third and the
/// sixth harmonic of the direction, whatever the first one is.
const REST_RAYS: [[f64; 2]; 4] = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];

/// Steps of [`first_order_at_rest`] along a ray, over the radius where a harmonic
/// bend has fallen by one natural logarithm. The second is twice the first.
const FIRST_ORDER_STEPS: [f64; 2] = [0.25, 0.5];

/// Largest `β_N ω` of the stiffest saddle mode on the ring of [`SaddleBend::along`],
/// which is doubled once.
const CENTROID_STEP: f64 = 0.9;
/// Largest difference between the two directions of a bend, over their mean, on an
/// orbit that counts as straight.
const EVEN_BEND: f64 = 1e-2;
/// Bends of [`SaddleBend::held`] on each ray.
pub(crate) const HELD_BENDS: usize = 5;
/// Two opposite rays of [`SaddleBend::held`]. The third harmonic of the direction
/// drops out of their mean.
const HELD_RAYS: [[f64; 2]; 2] = [[1.0, 0.0], [-1.0, 0.0]];

/// Discretization of the bend integral.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct BendSettings {
    /// Largest `β_N ω` of the stiffest saddle mode on the coarse ring. The
    /// ring has the smallest power of two that satisfies it.
    pub stiffest_step: f64,
    /// Smallest number of distinct beads.
    pub minimum_beads: usize,
    /// Orders of the radial rule. The rate uses the second and the bar the
    /// change from the first.
    pub radial: [usize; 2],
    /// Order of the angular rule. The bar uses the change from order one.
    pub angular: usize,
    /// The radius ends where the integrand has fallen by this factor in
    /// natural logarithm.
    pub fall: f64,
}

impl Default for BendSettings {
    fn default() -> Self {
        Self {
            stiffest_step: 0.45,
            minimum_beads: 64,
            radial: [8, 12],
            angular: 2,
            fall: 10.0,
        }
    }
}

/// Which orbit a Gaussian rate stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianOrbit {
    /// The straight orbit, which has Morse index 1 above the split.
    Straight,
    /// One of the three equivalent bent orbits below the split.
    Bent,
}

/// Parts of the error bar of [`BendRate::log_kappa`].
///
/// `gaussian` is the stopping bar of [`BendRate::gaussian`], without a jump of the energy
/// between the saddle and a bent orbit, which `energies` has. Every
/// other part is an estimate from a change of one numerical setting, not a
/// bound.
#[derive(Clone, Copy, Debug)]
pub struct BendBar {
    pub gaussian: f64,
    /// Change under a doubling of the beads. Where noise in the forces ended the
    /// search for a ring, also what its last step changed.
    pub beads: f64,
    /// Change between the two orders of the radial rule.
    pub radial: f64,
    /// Change between one direction and [`BendSettings::angular`] directions.
    pub angular: f64,
    /// Integral beyond the last radius, over the whole integral, in the
    /// direction where the integrand falls most slowly.
    pub cut: f64,
    /// Larger change under two other choices of the two bend coordinates. The
    /// exact integral does not depend on that choice. This one does, because it
    /// keeps the other modes Gaussian.
    pub coordinate: f64,
    /// Change when the action along the bend comes from the forces and not from
    /// the energies. A surface whose energy jumps at some bend has a large one.
    pub energies: f64,
}

impl BendBar {
    /// Sum of the parts.
    pub fn total(&self) -> f64 {
        self.gaussian
            + self.beads
            + self.radial
            + self.angular
            + self.cut
            + self.coordinate
            + self.energies
    }
}

/// A rate integrated over the bend, and the Gaussian rate beside it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BendRate {
    /// `ln κ` integrated over the bend.
    pub log_kappa: f64,
    pub bar: BendBar,
    /// Gaussian `ln κ` of the orbit of Morse index 1 at this temperature.
    /// Below the split this is one bent orbit, counted once.
    pub gaussian: ColdRate,
    pub gaussian_orbit: GaussianOrbit,
    /// The bent orbit when `gaussian` belongs to one.
    pub(crate) bent_orbit: Option<Orbit>,
    /// Morse index of the straight orbit: 1 above the split and 3 below.
    pub straight_index: usize,
    /// Eigenvalue `λ` of the pair on the straight orbit, in atomic units of a
    /// squared frequency.
    pub soft_eigenvalue: f64,
    /// Beads of the coarse and the fine full ring.
    pub beads: [usize; 2],
    pub forces: u64,
    pub hvps: u64,
    /// The pair of modes that the integral runs over.
    pub(crate) pair: Pair,
    /// The pairs that it leaves out.
    pub(crate) others: Option<OtherPairs>,
    /// The straight orbit with the integrated rate on it, as
    /// [`straight_orbit_over_bend`] gives it at other temperatures.
    pub(crate) own: Result<OwnOrbit, SiError>,
}

/// A surface with a count of its calls, which a refused rate does not return.
struct Counted<'p> {
    pes: &'p mut dyn Pes,
    forces: u64,
    hvps: u64,
}

impl Counted<'_> {
    fn batch(&mut self, n_geom: usize, n_dof: usize, deriv: u8) {
        self.forces += if deriv > 0 { n_geom as u64 } else { 0 };
        self.hvps += if deriv > 1 {
            (n_geom * n_dof) as u64
        } else {
            0
        };
    }
}

#[deny(clippy::missing_trait_methods)]
impl Pes for Counted<'_> {
    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.batch(1, x.len(), 1);
        self.pes.settled(x)
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.pes.whole_hessian(x)
    }

    fn products(
        &mut self,
        points: &[f64],
        directions: &[f64],
        n_points: usize,
        n_dof: usize,
        n_directions: usize,
    ) -> Result<Vec<f64>, SiError> {
        self.hvps += (n_points * n_directions) as u64;
        self.pes
            .products(points, directions, n_points, n_dof, n_directions)
    }

    fn energies_of_product(&mut self) -> Vec<[f64; 3]> {
        self.pes.energies_of_product()
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        self.pes.redraw_noise(draw)
    }

    fn measure_again(&mut self) {
        self.pes.measure_again();
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        self.pes.expect_hessians(points, half)
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        self.pes.expect_jumps(jumps);
    }

    fn noise_is_open(&self) -> bool {
        self.pes.noise_is_open()
    }

    fn products_are_smooth(&self) -> bool {
        self.pes.products_are_smooth()
    }

    fn product_noise(&self) -> Option<f64> {
        self.pes.product_noise()
    }

    fn charge_noise(&mut self, noise: f64) {
        self.pes.charge_noise(noise);
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.pes.curvature_without_surface_calls()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.pes.values_without_surface_calls()
    }

    fn enclosed_product(
        &mut self,
        x: &[maryada::Interval],
        v: &[maryada::Interval],
    ) -> Result<EnclosedProduct, SiError> {
        self.hvps += 1;
        self.pes.enclosed_product(x, v)
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
        self.pes.taylor_jet(x, v, order)
    }

    fn rigid_symmetry(&self, x: &[f64], masses: &[f64]) -> Result<RigidSymmetry, SiError> {
        self.pes.rigid_symmetry(x, masses)
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        self.pes.certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(&mut self, orbit: &BernsteinOrbit<'_>) -> Result<f64, SiError> {
        self.pes.certified_real_hessian_bound(orbit)
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        self.pes.coupled_well_mpfr_v0()
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.batch(n_geom, n_dof, deriv);
        self.pes.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.pes.check_orbit(at)
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        self.pes.lengthen_steps(x, v)
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.pes.shorten_a_mixed_step()
    }

    fn product_step(&self) -> Option<f64> {
        self.pes.product_step()
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.batch(n_geom, n_dof, deriv);
        self.pes.try_evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.hvps += 1;
        self.pes.product(x, v)
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let product = self.pes.independent_product(x, v);
        if !matches!(product, Ok(None)) {
            self.hvps += 1;
        }
        product
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        self.pes.expect_products(pairs)
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        self.pes.expect_independent_products(pairs)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.hvps += 1;
        self.pes.directional(x, v)
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.pes.has_directional_second_derivative()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.pes.curvature_depends_on_phase()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.pes.set_phase(phase);
    }

    fn generation(&self) -> u64 {
        self.pes.generation()
    }

    fn linear_product(&self) -> bool {
        self.pes.linear_product()
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.pes.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.pes.periodic()
    }
}

/// The orbit that keeps the symmetry of the saddle.
struct Straight {
    orbit: Orbit,
    /// Its Gaussian rate, or its Morse index when that is not one.
    rate: Result<ColdRate, usize>,
    /// Largest vibrational frequency of the saddle.
    stiffest: f64,
    /// `β` of the crossover.
    beta_c: f64,
    forces: u64,
    hvps: u64,
}

impl Straight {
    fn solve<P: Pes>(pes: &mut P, system: &ColdSystem<'_>, beta: f64) -> Result<Self, SiError> {
        let mut pes = Counted {
            pes,
            forces: 0,
            hvps: 0,
        };
        let saddle =
            cbe::saddle_modes(&mut pes, system.x_ts, system.masses, system_motion(system)?)?;
        let stiffest = saddle.values.iter().fold(0.0_f64, |a, v| a.max(*v)).sqrt();
        let lowest = saddle.values.iter().fold(0.0_f64, |a, v| a.min(*v));
        let mut orbit = None;
        let rate = cold_ln_kappa_with_orbit(
            &mut pes,
            system,
            beta,
            ColdOptions::default(),
            |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        );
        let rate = match rate {
            Ok(rate) => Ok(rate),
            Err(SiError::Index { found, .. }) if orbit.is_some() => Err(found),
            Err(error) => return Err(error),
        };
        let orbit = orbit.ok_or_else(|| SiError::runtime("the cold solver returned no orbit"))?;
        Ok(Self {
            orbit,
            rate,
            stiffest,
            beta_c: 2.0 * PI / (-lowest).sqrt(),
            forces: pes.forces,
            hvps: pes.hvps,
        })
    }

    /// Distinct beads of the coarse ring.
    fn beads(&self, beta: f64, settings: &BendSettings) -> usize {
        let mut n = settings.minimum_beads.max(8).next_power_of_two();
        while beta * self.stiffest > settings.stiffest_step * (2 * n) as f64 {
            n *= 2;
        }
        n
    }

    fn index(&self) -> usize {
        self.rate.as_ref().map_or_else(|index| *index, |_| 1)
    }
}

/// Largest Newton step in bohr of a ring that is stationary.
pub(crate) const STATIONARY: f64 = 1e-9;
/// Largest step in bohr at which noise can end the search for a ring. Noise moves a
/// ring along its softest mode by the force over a curvature, which is far more than
/// it moves the others. The weight there hardly changes, and what it does is measured.
const NOISE: f64 = 1e-2;
/// Steps that have to get nowhere for that.
const NOISE_STEPS: usize = 3;

/// The last steps that a search for a stationary ring has taken.
///
/// Noise in the forces of a surface stops the descent above rounding. A step
/// then corrects the noise of the one before it, so that several of them add up
/// to no more than one, and they do not shrink. The steps of a ring that still
/// moves add up, also where they shrink slowly or not at all for a while. Steps
/// of an old factor can have changing signs, but shrink fast.
///
/// The first step of a new factor takes back what steps of an old one left. It
/// corrects them, and nothing is noisy. Only the step after it, also of a new
/// factor, tells whether the ring still moves.
#[derive(Default)]
pub(crate) struct Steps {
    taken: Vec<Vec<f64>>,
    /// How many of the last steps came from a factor of their own.
    fresh: usize,
}

impl Steps {
    /// Whether noise ends the search with `step`, of which `largest` is the
    /// largest component in bohr. `fresh` says that its factor is the one of the
    /// ring that it starts from.
    pub(crate) fn end_in_noise(&mut self, step: Vec<f64>, largest: f64, fresh: bool) -> bool {
        self.fresh = if fresh { self.fresh + 1 } else { 0 };
        if !(largest < NOISE) {
            self.taken.clear();
            return false;
        }
        if self.taken.len() == NOISE_STEPS {
            self.taken.remove(0);
        }
        let length = dot(&step, &step);
        self.taken.push(step);
        let mut sum = vec![0.0; self.taken[0].len()];
        let mut longest = 0.0_f64;
        for step in &self.taken {
            longest = longest.max(dot(step, step));
            sum.iter_mut().zip(step).for_each(|(s, v)| *s += v);
        }
        self.fresh >= 2
            && self.taken.len() == NOISE_STEPS
            && dot(&sum, &sum) <= longest
            && 4.0 * length > longest
    }

    /// `ring`, where the search ended, as it was before its last step. That step
    /// also moved the multiplier of a constraint by `multiplier`.
    pub(crate) fn unsettled(mut self, ring: &[f64], multiplier: f64) -> Unsettled {
        let step = self.taken.pop().unwrap_or_else(|| vec![0.0; ring.len()]);
        Unsettled {
            ring: ring.to_vec(),
            before: ring.iter().zip(&step).map(|(y, s)| y - s).collect(),
            multiplier,
        }
    }
}

/// A ring at which noise ended the search, and how its last step changed it.
pub(crate) struct Unsettled {
    ring: Vec<f64>,
    pub(crate) before: Vec<f64>,
    pub(crate) multiplier: f64,
}

/// Largest change of the velocities along a ring in one step of a bend, as a share
/// of them.
const LARGEST_CHANGE: f64 = 0.5;

/// A ring that is even in imaginary time, stored as its `n` distinct beads at
/// `τ = (j + ½) β_N`. Coordinates are mass weighted.
pub(crate) struct Ring<'p, P: Pes> {
    pes: &'p mut P,
    pub(crate) n: usize,
    pub(crate) d: usize,
    /// Rigid motions of the system: [`RIGID`], or none where a frame holds it.
    pub(crate) rigid: usize,
    pub(crate) step: f64,
    pub(crate) spring: f64,
    pub(crate) root: Vec<f64>,
    e_ts: f64,
    /// Factored even sector of the last ring that [`Ring::weight`] saw. It
    /// starts the relaxation of the next one, which is close.
    kept: Option<(Sector, Factor)>,
    pub(crate) forces: u64,
    pub(crate) hvps: u64,
    /// Half the asymmetry of each of the last Hessians, which only errors of the products
    /// have. The error of the symmetric part has the same size.
    pub(crate) asymmetry: Vec<Vec<f64>>,
    /// No Hessian is taken once `hvps` has reached this.
    most_hvps: u64,
    /// Set for a ring that saves calls where its result needs no more digits.
    thrift: Option<Thrift>,
    /// Stationary rings at which noise ended the search. Each is weighed more
    /// than once, with other searches in between.
    pub(crate) at_rest: Vec<Unsettled>,
    /// The last ring held at a bend or an angle at which noise ended the search.
    /// It is weighed before the next search.
    pub(crate) unsettled: Option<Unsettled>,
    /// Largest change of the logarithm of a weight by a last step.
    pub(crate) noise: f64,
    /// By how much each integral over a ray moves when the action comes from its
    /// slope.
    misfits: Vec<f64>,
}

/// What a ring keeps to save calls of the surface.
#[derive(Clone)]
struct Thrift {
    /// Whether the rigid motions of each bead take what the gradient says.
    free: bool,
    /// Cartesian ring of the last gradient, and that gradient.
    slope: (Vec<f64>, Vec<f64>),
    /// Cartesian ring of the last Hessians, and these.
    bend: (Vec<f64>, Vec<Vec<f64>>),
}

/// Whether no component of two rings differs by more than [`SAME_RING`].
fn same_ring(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= SAME_RING)
}

/// The straight ring, the fixed gauge slice through it and the bend plane.
struct Frame {
    y: Vec<f64>,
    rigid: Vec<f64>,
    velocity: Vec<f64>,
    plane: Vec<f64>,
    /// Columns of the plane: two for a bend, one for a single direction.
    width: usize,
    /// Rigid generators, then the plane.
    border: Vec<f64>,
    centre: Weight,
}

/// Action, logarithm of the prefactor and inertia at one ring.
#[derive(Clone, Copy)]
struct Weight {
    action: f64,
    log_prefactor: f64,
    /// Negative modes among those outside the border, even and odd.
    index: (usize, usize),
    /// Curvature along the barrier of a molecule at rest, in atomic units of a
    /// squared frequency. Not a number for a ring.
    barrier: f64,
}

impl Weight {
    fn require_index_one(&self) -> Result<(), SiError> {
        match self.index {
            (1, 0) => Ok(()),
            (even, odd) => Err(SiError::index(1, even + odd)),
        }
    }

    /// Logarithm of the integrand here over the one at `centre`.
    fn over(&self, centre: &Self) -> f64 {
        centre.action - self.action + self.log_prefactor - centre.log_prefactor
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `aᵀ b` for row-major `a` with `p` columns and `b` with `q` columns.
pub(crate) fn gram(a: &[f64], p: usize, b: &[f64], q: usize) -> Vec<f64> {
    let mut out = vec![0.0; p * q];
    if out.is_empty() {
        return out;
    }
    for (ra, rb) in a.chunks_exact(p).zip(b.chunks_exact(q)) {
        for (i, x) in ra.iter().enumerate() {
            for (j, y) in rb.iter().enumerate() {
                out[i * q + j] += x * y;
            }
        }
    }
    out
}

/// `a c` for row-major `a` with `p` columns and `c` of `p × q`.
pub(crate) fn combine(a: &[f64], p: usize, c: &[f64], q: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(a.len() / p * q);
    for row in a.chunks_exact(p) {
        for j in 0..q {
            out.push((0..p).map(|i| row[i] * c[i * q + j]).sum());
        }
    }
    out
}

pub(crate) fn beside(a: &[f64], p: usize, b: &[f64], q: usize) -> Vec<f64> {
    if p == 0 {
        return b.to_vec();
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    for (ra, rb) in a.chunks_exact(p).zip(b.chunks_exact(q)) {
        out.extend_from_slice(ra);
        out.extend_from_slice(rb);
    }
    out
}

pub(crate) fn orthonormal(a: &[f64], columns: usize) -> Result<Vec<f64>, SiError> {
    if columns == 0 {
        return Ok(Vec::new());
    }
    let (q, rank) = linalg::orthonormal_span(a, a.len() / columns, columns)?;
    if rank != columns {
        return Err(SiError::runtime(
            "the bend frame does not have full column rank",
        ));
    }
    Ok(q)
}

impl<'p, P: Pes> Ring<'p, P> {
    pub(crate) fn new(pes: &'p mut P, system: &ColdSystem<'_>, beta: f64, n: usize) -> Self {
        let step = beta / (2 * n) as f64;
        Self {
            pes,
            n,
            d: system.masses.len(),
            rigid: RIGID,
            step,
            spring: 1.0 / (step * step),
            root: system.masses.iter().map(|m| m.sqrt()).collect(),
            e_ts: system.e_ts,
            kept: None,
            forces: 0,
            hvps: 0,
            most_hvps: u64::MAX,
            asymmetry: Vec::new(),
            thrift: None,
            at_rest: Vec::new(),
            unsettled: None,
            noise: 0.0,
            misfits: Vec::new(),
        }
    }

    /// Gives the ring the length `beta` of imaginary time.
    fn last(&mut self, beta: f64) {
        self.step = beta / (2 * self.n) as f64;
        self.spring = 1.0 / (self.step * self.step);
        self.kept = None;
    }

    pub(crate) fn cartesian(&self, y: &[f64]) -> Vec<f64> {
        y.chunks_exact(self.d)
            .flat_map(|bead| bead.iter().zip(&self.root).map(|(v, r)| v / r))
            .collect()
    }

    /// Largest Cartesian component of a mass-weighted displacement.
    pub(crate) fn largest(&self, v: &[f64]) -> f64 {
        self.cartesian(v)
            .iter()
            .fold(0.0_f64, |acc, x| acc.max(x.abs()))
    }

    /// Beads before and after `j`. The ring is even, so the end beads have
    /// themselves as neighbours.
    fn neighbours(&self, j: usize) -> (usize, usize) {
        (j.saturating_sub(1), (j + 1).min(self.n - 1))
    }

    pub(crate) fn velocity(&self, y: &[f64]) -> Vec<f64> {
        let d = self.d;
        let mut out = Vec::with_capacity(y.len());
        for j in 0..self.n {
            let (before, after) = self.neighbours(j);
            out.extend((0..d).map(|a| y[after * d + a] - y[before * d + a]));
        }
        out
    }

    /// The part of the gradient in [`Ring::gradient`] that comes from the springs.
    pub(crate) fn tension(&self, y: &[f64]) -> Vec<f64> {
        let d = self.d;
        let mut out = Vec::with_capacity(y.len());
        for j in 0..self.n {
            let (before, after) = self.neighbours(j);
            let bead = |j: usize| &y[j * d..(j + 1) * d];
            out.extend(
                (bead(j).iter().zip(bead(before)).zip(bead(after)))
                    .map(|((v, before), after)| self.spring * ((v - before) + (v - after))),
            );
        }
        out
    }

    /// Whether `y` is another path than `from`, and not the same one a short way
    /// along a bend.
    ///
    /// The Newton steps at a held amplitude can end on a path at rest in a well, on
    /// a smaller orbit or on the orbit run backwards. All of these are stationary.
    /// The velocities along the ring tell them apart.
    fn has_jumped(&self, from: &[f64], y: &[f64]) -> bool {
        let before = self.velocity(from);
        let change: Vec<f64> = (self.velocity(y).iter().zip(&before))
            .map(|(a, b)| a - b)
            .collect();
        dot(&change, &change) > LARGEST_CHANGE.powi(2) * dot(&before, &before)
    }

    /// Action of the full ring, and the gradient of half of it over `β_N`.
    pub(crate) fn gradient(&mut self, y: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let (n, d) = (self.n, self.d);
        let x = self.cartesian(y);
        let out = self.pes.try_evaluate(&x, n, d, 1)?;
        self.forces += n as u64;
        let mut g = out
            .gradient
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        if let Some(thrift) = &mut self.thrift {
            thrift.slope = (x, g.clone());
        }
        let mut springs = 0.0;
        for j in 0..n {
            let (before, after) = self.neighbours(j);
            for a in 0..d {
                let (v, p, q) = (y[j * d + a], y[before * d + a], y[after * d + a]);
                springs += (q - v) * (q - v);
                g[j * d + a] = g[j * d + a] / self.root[a] + self.spring * (2.0 * v - p - q);
            }
        }
        let potential: f64 = out.energy.iter().map(|e| e - self.e_ts).sum();
        let action = 2.0 * self.step * potential + springs / self.step;
        if !action.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("action of a bent ring"),
            });
        }
        Ok((action, g))
    }

    /// Mass-weighted Hessian of every bead with `2/β_N²` on its diagonal.
    pub(crate) fn blocks(&mut self, y: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
        let (n, d) = (self.n, self.d);
        let mut blocks = self.hessians(&self.cartesian(y), n)?;
        for block in &mut blocks {
            for a in 0..d {
                block[a * d + a] += 2.0 * self.spring;
            }
        }
        Ok(blocks)
    }

    /// Mass-weighted Hessians at `n` Cartesian points.
    pub(crate) fn hessians(&mut self, x: &[f64], n: usize) -> Result<Vec<Vec<f64>>, SiError> {
        self.asymmetry = vec![Vec::new(); n];
        if let Some(thrift) = &self.thrift {
            if same_ring(&thrift.bend.0, x) {
                return Ok(thrift.bend.1.clone());
            }
        }
        if self.hvps >= self.most_hvps {
            // Not a runtime error, after which a branch would try shorter steps.
            return Err(SiError::value(
                "the bend is so soft that its estimate takes too many calls",
            ));
        }
        let d = self.d;
        if let Some(thrift) = &mut self.thrift {
            if thrift.free && same_ring(&thrift.slope.0, x) {
                let mut products = 0;
                let hessians = (x.chunks_exact(d).zip(thrift.slope.1.chunks_exact(d)))
                    .map(|(x, g)| {
                        let mut block = invariant_hessian(self.pes, x, g, &mut products)?;
                        for (ab, value) in block.iter_mut().enumerate() {
                            *value /= self.root[ab / d] * self.root[ab % d];
                        }
                        Ok(block)
                    })
                    .collect::<Result<Vec<_>, SiError>>()?;
                self.hvps += products;
                thrift.bend = (x.to_vec(), hessians.clone());
                return Ok(hessians);
            }
        }
        let mut directions = vec![0.0; d * n * d];
        for a in 0..d {
            for j in 0..n {
                directions[(a * n + j) * d + a] = 1.0;
            }
        }
        let columns = self.pes.products(x, &directions, n, d, d)?;
        self.hvps += (n * d) as u64;
        for (j, half) in self.asymmetry.iter_mut().enumerate() {
            let column = |a: usize, b: usize| columns[(a * n + j) * d + b];
            for a in 0..d {
                half.extend((0..a).map(|b| 0.5 * (column(a, b) - column(b, a))));
            }
        }
        let hessians: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let mut block = vec![0.0; d * d];
                for a in 0..d {
                    for b in 0..d {
                        let symmetric =
                            0.5 * (columns[(a * n + j) * d + b] + columns[(b * n + j) * d + a]);
                        block[a * d + b] = symmetric / (self.root[a] * self.root[b]);
                    }
                }
                block
            })
            .collect();
        if let Some(thrift) = &mut self.thrift {
            thrift.bend = (x.to_vec(), hessians.clone());
        }
        Ok(hessians)
    }

    pub(crate) fn surface(&mut self) -> &mut P {
        self.pes
    }

    /// Even sector (`end = -1`) or odd sector (`end = 1`) with a border.
    pub(crate) fn sector(&self, blocks: &[Vec<f64>], end: f64, border: &[f64], k: usize) -> Sector {
        let (n, d) = (self.n, self.d);
        let mut diag = blocks.to_vec();
        for j in [0, n - 1] {
            for a in 0..d {
                diag[j][a * d + a] += end * self.spring;
            }
        }
        Sector {
            m: n,
            d,
            diag,
            off: vec![-self.spring; n - 1],
            border: border.to_vec(),
            k,
        }
    }

    /// Mass-weighted generators of the rigid motions, about the ring's centre.
    pub(crate) fn generators(&self, y: &[f64]) -> Vec<f64> {
        if self.rigid == 0 {
            return Vec::new();
        }
        let (n, d) = (self.n, self.d);
        let x = self.cartesian(y);
        let mut centre = [0.0; 3];
        let mut total = 0.0;
        for (i, v) in x.iter().enumerate() {
            let mass = self.root[i % d].powi(2);
            centre[i % 3] += mass * v;
            total += mass;
        }
        for c in &mut centre {
            *c *= 3.0 / total;
        }
        let mut out = vec![0.0; n * d * RIGID];
        for (row, columns) in out.chunks_exact_mut(RIGID).enumerate() {
            let axis = row % 3;
            let first = row - axis;
            let root = self.root[row % d];
            columns[axis] = root;
            // Component `axis` of `e_k × r`.
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            columns[3 + next] = root * (x[first + last] - centre[last]);
            columns[3 + last] = -root * (x[first + next] - centre[next]);
        }
        out
    }

    /// Stationary ring near `y`.
    pub(crate) fn relax(&mut self, mut y: Vec<f64>) -> Result<Vec<f64>, SiError> {
        self.unsettled = None;
        let settled = if self.thrift.is_some() {
            1e-7
        } else {
            STATIONARY
        };
        let mut factored: Option<(Sector, Factor)> = None;
        let mut before = f64::INFINITY;
        let mut steps = Steps::default();
        for _ in 0..40 {
            let (_, g) = self.gradient(&y)?;
            let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
            let again = factored.take().and_then(|(sector, factor)| {
                let (step, _) = sector.solve(&factor, &rhs, &vec![0.0; self.rigid]);
                (self.largest(&step) < SHRINKS * before).then_some((sector, factor, step))
            });
            let fresh = again.is_none();
            let (sector, factor, step) = match again {
                Some(again) => again,
                None => {
                    let rigid = orthonormal(&self.generators(&y), self.rigid)?;
                    let blocks = self.blocks(&y)?;
                    let sector = self.sector(&blocks, -1.0, &rigid, self.rigid);
                    let factor = sector.factor()?;
                    let (step, _) = sector.solve(&factor, &rhs, &vec![0.0; self.rigid]);
                    (sector, factor, step)
                }
            };
            let largest = self.largest(&step);
            let scale = (0.1 / largest).min(1.0);
            for (v, s) in y.iter_mut().zip(&step) {
                *v += scale * s;
            }
            if largest < settled {
                return Ok(y);
            }
            if steps.end_in_noise(step, largest, fresh) {
                self.at_rest.push(steps.unsettled(&y, 0.0));
                return Ok(y);
            }
            if self.thrift.is_some() && scale == 1.0 {
                factored = Some((sector, factor));
            }
            before = largest;
        }
        Err(SiError::runtime(
            "the ring polymer did not become stationary",
        ))
    }

    /// The bend of the straight ring `y`: its eigenvalue and vectors. `rigid` are
    /// the columns of the rigid motions.
    /// With `pair` it is the one that this pair is on another ring.
    pub(crate) fn soft_pair(
        &mut self,
        y: &[f64],
        rigid: &[f64],
        pair: Option<&Pair>,
    ) -> Result<(f64, Vec<f64>), SiError> {
        let blocks = self.blocks(y)?;
        let sector = self.sector(&blocks, -1.0, rigid, rigid.len() / y.len());
        match pair {
            None => bend_of(&sector, &self.root),
            Some(pair) => pair.on(&sector, &self.root),
        }
    }

    /// The ring `y` before the last step of its search, where noise ended it, and
    /// what that step changed in its multiplier.
    pub(crate) fn before_last_step(&self, y: &[f64]) -> Option<(Vec<f64>, f64)> {
        self.unsettled
            .iter()
            .chain(self.at_rest.iter().rev())
            .find(|found| found.ring == y)
            .map(|found| (found.before.clone(), found.multiplier))
    }

    /// The bend is held at its value when `held`, and is one of the Gaussian
    /// modes otherwise.
    ///
    /// Where noise ended the search for `y`, `noise` takes in what its last step
    /// changed. A ring that is no first-order saddle only shows where the integral
    /// ends. Its weight is in no rate, so its noise is not either.
    fn weight(&mut self, y: &[f64], frame: &Frame, held: bool) -> Result<Weight, SiError> {
        let weight = self.weight_of(y, frame, held)?;
        let counts = weight.require_index_one().is_ok();
        let unsettled = self.before_last_step(y).filter(|_| counts);
        if let Some((before, _)) = unsettled {
            let kept = self.kept.take();
            let change = self.weight_of(&before, frame, held)?.over(&weight).abs();
            self.noise = self.noise.max(change);
            self.kept = kept;
        }
        Ok(weight)
    }

    /// Largest change of a rate when the actions along the rays come from their
    /// slopes, see [`held_action::largest`].
    fn largest_misfit(&self, reference: f64) -> f64 {
        held_action::largest(&self.misfits, reference)
    }

    fn weight_of(&mut self, y: &[f64], frame: &Frame, held: bool) -> Result<Weight, SiError> {
        if self.n == 1 {
            return self.weight_at_rest(y, frame);
        }
        let (action, _) = self.gradient(y)?;
        let blocks = self.blocks(y)?;
        let (border, borders) = if held {
            (&frame.border, self.rigid + frame.width)
        } else {
            (&frame.rigid, self.rigid)
        };
        let sector = self.sector(&blocks, -1.0, border, borders);
        let even = sector.factor()?;
        let odd = self.sector(&blocks, 1.0, &frame.velocity, 1).factor()?;
        let index = even
            .negative
            .checked_sub(borders)
            .zip(odd.negative.checked_sub(1))
            .ok_or_else(|| SiError::runtime("a bordered sector lost its border"))?;
        let slice = gram(&frame.rigid, self.rigid, &self.generators(y), self.rigid);
        let phase = dot(&frame.velocity, &self.velocity(y));
        if !(phase > 0.0) {
            return Err(SiError::runtime("a bent ring left the phase slice"));
        }
        let log_prefactor = linalg::lu_logabs(&slice, self.rigid)?
            + rgsafemath_core::ln_certified(phase)
            - 0.5 * (even.logabs + odd.logabs);
        self.kept = held.then_some((sector, even));
        Ok(Weight {
            action,
            log_prefactor,
            index,
            barrier: f64::NAN,
        })
    }

    /// The weight of a ring of one bead, a molecule at rest with its bend held.
    /// The mode along the barrier is left out: its share is in the rate that the
    /// bend is compared with. Every other mode has its quantum fluctuation.
    fn weight_at_rest(&mut self, y: &[f64], frame: &Frame) -> Result<Weight, SiError> {
        let (mut weight, curvatures) = self.classical_at_rest(y, frame)?;
        weight.log_prefactor += ln_quantum(&curvatures, self.step, None)?;
        Ok(weight)
    }

    /// [`Self::weight_at_rest`] without the quantum fluctuations, and the curvatures of
    /// the modes that have them.
    fn classical_at_rest(
        &mut self,
        y: &[f64],
        frame: &Frame,
    ) -> Result<(Weight, Vec<f64>), SiError> {
        let (d, borders) = (self.d, RIGID + 2);
        let (action, _) = self.gradient(y)?;
        let blocks = self.blocks(y)?;
        let sector = self.sector(&blocks, -1.0, &frame.border, borders);
        let factor = sector.factor()?;
        let negative = factor
            .negative
            .checked_sub(borders)
            .ok_or_else(|| SiError::runtime("a bordered sector lost its border"))?;
        let generators = self.generators(y);
        let rigid = orthonormal(&generators, RIGID)?;
        let inside = combine(&rigid, RIGID, &gram(&rigid, RIGID, &sector.diag[0], d), d);
        let twice = combine(&inside, d, &rigid, RIGID);
        // The rigid motions go above every vibration.
        let above = 2.0 * sector.diag[0].iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut vibrations = sector.diag[0].clone();
        for a in 0..d {
            for b in 0..d {
                let rows = (0..RIGID).map(|k| {
                    let (left, right) = (rigid[a * RIGID + k], rigid[b * RIGID + k]);
                    (above * left + twice[a * RIGID + k]) * right
                });
                vibrations[a * d + b] += rows.sum::<f64>() - inside[a * d + b] - inside[b * d + a];
            }
        }
        let (values, _) = linalg::eigh(&vibrations, d)?;
        let log_prefactor =
            linalg::lu_logabs(&gram(&frame.rigid, RIGID, &generators, RIGID), RIGID)?
                - 0.5 * factor.logabs
                + 0.5 * rgsafemath_core::ln_certified(values[0].abs());
        self.kept = Some((sector, factor));
        let weight = Weight {
            action,
            log_prefactor,
            index: (negative, 0),
            barrier: values[0],
        };
        Ok((weight, values[1..d - RIGID].to_vec()))
    }

    /// Frame through the straight ring `y` with the bend plane `plane`, or the single
    /// direction in it.
    fn frame(&mut self, y: Vec<f64>, plane: Vec<f64>) -> Result<Frame, SiError> {
        let k = self.rigid;
        let rigid = orthonormal(&self.generators(&y), k)?;
        let width = plane.len() / y.len();
        // The plane is orthogonal to the rigid motions up to rounding only
        // when it holds eigenvectors.
        let outside: Vec<f64> = if k == 0 {
            plane.clone()
        } else {
            let inside = combine(&rigid, k, &gram(&rigid, k, &plane, width), width);
            plane.iter().zip(&inside).map(|(a, b)| a - b).collect()
        };
        let clean = orthonormal(&outside, width)?;
        let plane = if width == 2 {
            combine(&clean, 2, &polar(&gram(&clean, 2, &plane, 2)), 2)
        } else {
            let sign = dot(&clean, &plane).signum();
            clean.iter().map(|v| sign * v).collect()
        };
        let mut velocity = self.velocity(&y);
        let norm = dot(&velocity, &velocity).sqrt();
        if self.n > 1 {
            velocity.iter_mut().for_each(|v| *v /= norm);
        }
        let border = beside(&rigid, k, &plane, width);
        let mut frame = Frame {
            y,
            rigid,
            velocity,
            plane,
            width,
            border,
            centre: Weight {
                action: 0.0,
                log_prefactor: 0.0,
                index: (1, 0),
                barrier: f64::NAN,
            },
        };
        frame.centre = self.weight(&frame.y, &frame, true)?;
        frame.centre.require_index_one()?;
        Ok(frame)
    }

    /// Stationary ring near `y` in the slice of `frame`, with a free bend.
    fn release(&mut self, frame: &Frame, mut y: Vec<f64>) -> Result<Vec<f64>, SiError> {
        let mut steps = Steps::default();
        for _ in 0..40 {
            let (_, g) = self.gradient(&y)?;
            let shift: Vec<f64> = y.iter().zip(&frame.y).map(|(a, b)| b - a).collect();
            let blocks = self.blocks(&y)?;
            let sector = self.sector(&blocks, -1.0, &frame.rigid, self.rigid);
            let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
            let (step, _) = sector.solve(
                &sector.factor()?,
                &rhs,
                &gram(&frame.rigid, self.rigid, &shift, 1),
            );
            let largest = self.largest(&step);
            let scale = (0.1 / largest).min(1.0);
            for (v, s) in y.iter_mut().zip(&step) {
                *v += scale * s;
            }
            if largest < STATIONARY {
                return Ok(y);
            }
            if steps.end_in_noise(step, largest, true) {
                self.at_rest.push(steps.unsettled(&y, 0.0));
                return Ok(y);
            }
        }
        Err(SiError::runtime("the bent ring did not become stationary"))
    }

    /// `ln ∫_G/2π` about the stationary ring `y`, over the integrand at the
    /// straight ring.
    fn gaussian_integral(&mut self, frame: &Frame, y: &[f64]) -> Result<f64, SiError> {
        let weight = self.weight(y, frame, false)?;
        weight.require_index_one()?;
        Ok(weight.over(&frame.centre) - rgsafemath_core::ln_certified(2.0 * self.step))
    }

    /// Ring with bend `z` and every other mode stationary, and the derivative
    /// of its action along the two bends. A single direction takes the first one.
    fn hold(
        &mut self,
        frame: &Frame,
        z: [f64; 2],
        mut y: Vec<f64>,
    ) -> Result<(Vec<f64>, [f64; 2]), SiError> {
        let borders = self.rigid + frame.width;
        let mut factored = self.kept.take();
        let mut fresh = false;
        let mut before = f64::INFINITY;
        let mut steps = Steps::default();
        for _ in 0..40 {
            let (_, g) = self.gradient(&y)?;
            let shift: Vec<f64> = y.iter().zip(&frame.y).map(|(a, b)| a - b).collect();
            let mut miss = gram(&frame.border, borders, &shift, 1);
            for (miss, z) in miss[self.rigid..].iter_mut().zip(z) {
                *miss -= z;
            }
            let (rhs, target): (Vec<f64>, Vec<f64>) = (
                g.iter().map(|v| -v).collect(),
                miss.iter().map(|v| -v).collect(),
            );
            let (sector, factor) = match factored.take() {
                Some(kept) => kept,
                None => {
                    let blocks = self.blocks(&y)?;
                    let sector = self.sector(&blocks, -1.0, &frame.border, borders);
                    let factor = sector.factor()?;
                    fresh = true;
                    (sector, factor)
                }
            };
            let (step, multiplier) = sector.solve(&factor, &rhs, &target);
            let largest = self.largest(&step);
            // A step of a factor from another ring is only taken when it is
            // short and shrinks.
            if !fresh && !(largest < 0.2 && largest < 0.5 * before) {
                before = f64::INFINITY;
                continue;
            }
            if !(largest < 0.4) {
                break;
            }
            for (v, s) in y.iter_mut().zip(&step) {
                *v += s;
            }
            let noisy = !(largest < 1e-7) && steps.end_in_noise(step, largest, fresh);
            if largest < 1e-7 || noisy {
                if noisy {
                    self.unsettled = Some(steps.unsettled(&y, 0.0));
                }
                let slope = -2.0 * self.step;
                self.kept = Some((sector, factor));
                let mut slopes = [0.0; 2];
                for (slopes, along) in slopes.iter_mut().zip(&multiplier[self.rigid..]) {
                    *slopes = slope * along;
                }
                return Ok((y, slopes));
            }
            if largest < 0.2 {
                factored = Some((sector, factor));
            }
            fresh = false;
            before = largest;
        }
        Err(SiError::runtime(
            "the ring did not relax at a fixed bend amplitude",
        ))
    }
}

/// Lowest pair of equal eigenvalues of `sector` outside its border, and its
/// vectors.
///
/// The lowest pair is the bend on both sides of the split. Pairs of one
/// symmetry repel each other on cooling, so the pair that falls through zero
/// stays the lowest one. The pair nearest zero can be another once the bend is
/// well below zero. `root` has the square roots of the masses.
pub(crate) fn bend_of(sector: &Sector, root: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
    let factor = sector.factor()?;
    // One negative mode is the unstable motion of the orbit. More of them hold
    // a pair, which a narrow block can miss.
    let split = factor.negative > sector.k + 1;
    for width in SOFT_BLOCKS {
        if width + sector.k > sector.m * sector.d {
            break;
        }
        let (values, block) = nearest_zero(sector, &factor, width)?;
        let plane = |pair: usize| -> Vec<f64> {
            block
                .chunks_exact(width)
                .flat_map(|row| [row[pair], row[pair + 1]])
                .collect()
        };
        let pair = (0..width).find(|&i| is_pair(&values, i) && !is_translation(&plane(i), root));
        if let Some(pair) = pair.filter(|&i| !split || values[i] < 0.0) {
            return Ok((0.5 * (values[pair] + values[pair + 1]), plane(pair)));
        }
    }
    Err(SiError::runtime(
        "the straight orbit has no doubly degenerate soft bend",
    ))
}

/// Two modes across a path, by which they are found again on another ring.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pair {
    beads: usize,
    /// Their vectors as columns.
    plane: Vec<f64>,
}

impl Pair {
    /// The vectors on `beads` beads, by linear interpolation.
    fn spread(&self, beads: usize) -> Result<Vec<f64>, SiError> {
        let width = self.plane.len() / self.beads;
        let mut out = Vec::with_capacity(beads * width);
        for j in 0..beads {
            let last = (self.beads - 1) as f64;
            let at = (j as f64 + 0.5) * self.beads as f64 / beads as f64 - 0.5;
            let at = at.clamp(0.0, last);
            let (low, part) = (at.floor() as usize, at.fract());
            let high = (low + 1).min(self.beads - 1);
            out.extend((0..width).map(|a| {
                (1.0 - part) * self.plane[low * width + a] + part * self.plane[high * width + a]
            }));
        }
        orthonormal(&out, 2)
    }

    /// The share of `plane` in this pair, from 0 to 1.
    fn share(&self, plane: &[f64], width: usize) -> Result<f64, SiError> {
        let own = self.spread(plane.len() / width)?;
        Ok(0.5 * gram(&own, 2, plane, 2).iter().map(|v| v * v).sum::<f64>())
    }

    /// Whether both are the same modes. No two other pairs have more than half of
    /// this one.
    pub(crate) fn is(&self, other: &Self) -> bool {
        let width = other.plane.len() / other.beads.max(1);
        !self.plane.is_empty()
            && width > 0
            && (self.share(&other.plane, width)).is_ok_and(|share| share > 0.5)
    }

    /// The pair that moves all of three beads along two of the `width` coordinates.
    #[cfg(test)]
    pub(crate) fn along(width: usize, axes: [usize; 2]) -> Self {
        let beads = 3;
        let mut plane = vec![0.0; beads * width * 2];
        for bead in plane.chunks_exact_mut(width * 2) {
            for (column, axis) in axes.into_iter().enumerate() {
                bead[2 * axis + column] = (beads as f64).sqrt().recip();
            }
        }
        Self { beads, plane }
    }

    /// The share of the mass-weighted `mode` of one geometry that lies in this pair at
    /// every bead, from 0 to 1.
    pub(crate) fn holds(&self, mode: &[f64]) -> f64 {
        let length = mode.iter().map(|v| v * v).sum::<f64>();
        let beads = self.plane.chunks_exact(2 * mode.len().max(1));
        let shares = beads.flat_map(|bead| {
            [0, 1].map(|column| {
                let along = bead.iter().skip(column).step_by(2);
                along.zip(mode).map(|(a, b)| a * b).sum::<f64>().powi(2)
            })
        });
        shares.sum::<f64>() / length
    }

    /// The eigenvalue and the vectors of this pair on the ring of `sector`. `root` has
    /// the square roots of the masses.
    pub(crate) fn on(&self, sector: &Sector, root: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let width = 2 * sector.d;
        let lowest = bend_of(sector, root)?;
        if self.share(&lowest.1, width)? > 0.5 {
            return Ok(lowest);
        }
        let factor = sector.factor()?;
        let all = sector.m * sector.d - sector.k;
        let narrow = (2 * PAIR_BLOCK).min(all);
        for wide in [false, true] {
            let modes = if wide {
                // On its own ring the pair is within `STIFFEST_PAIR` of the lowest one.
                block_up_to(sector, 2.0 * STIFFEST_PAIR * lowest.0.abs())?
            } else {
                narrow
            };
            if wide && modes <= narrow {
                break;
            }
            let mut best = (0.5, None);
            for (value, plane) in pairs_among(sector, &factor, modes, root)? {
                let share = self.share(&plane, width)?;
                if share > best.0 {
                    best = (share, Some((value, plane)));
                }
            }
            if let Some(found) = best.1 {
                return Ok(found);
            }
        }
        Err(SiError::runtime(
            "the pair of modes of the bend was not found on another ring",
        ))
    }
}

/// Every pair of equal eigenvalues of `sector` that can be the bend: the one of
/// [`bend_of`] and those up to [`STIFFEST_PAIR`] times as stiff. The softest comes
/// first.
fn bends_of(sector: &Sector, root: &[f64]) -> Result<Vec<(f64, Vec<f64>)>, SiError> {
    let lowest = bend_of(sector, root)?;
    if !(lowest.0 > 0.0) {
        return Ok(vec![lowest]);
    }
    let factor = sector.factor()?;
    let mut softest = lowest.0;
    let mut pairs = loop {
        let modes = block_up_to(sector, STIFFEST_PAIR * softest)?;
        let mut pairs = pairs_among(sector, &factor, modes, root)?;
        let first = pairs.first().map_or(softest, |(low, _)| *low);
        pairs.retain(|(value, _)| *value <= STIFFEST_PAIR * first);
        // The lowest pair can be part of a level that is none.
        if first <= (1.0 + ONE_LEVEL) * softest {
            break pairs;
        }
        softest = first;
    };
    match pairs.first_mut() {
        // The vectors of the narrow block.
        Some(first) if (first.0 / lowest.0 - 1.0).abs() < ONE_LEVEL => *first = lowest,
        Some(_) => {}
        None => pairs.push(lowest),
    }
    Ok(pairs)
}

/// The pairs of equal positive eigenvalues of `sector` among the `width` modes
/// nearest zero, in ascending order, without levels of more than two modes and without
/// two of the three translations.
fn pairs_among(
    sector: &Sector,
    factor: &Factor,
    width: usize,
    root: &[f64],
) -> Result<Vec<(f64, Vec<f64>)>, SiError> {
    let (values, block) = nearest_zero(sector, factor, width)?;
    Ok((0..width)
        .filter(|&i| values[i] > 0.0 && is_pair(&values, i) && !is_of_many(&values, i))
        .map(|i| {
            let plane = (block.chunks_exact(width))
                .flat_map(|row| [row[i], row[i + 1]])
                .collect();
            (0.5 * (values[i] + values[i + 1]), plane)
        })
        .filter(|(_, plane): &(f64, Vec<f64>)| !is_translation(plane, root))
        .collect())
}

/// The width of a block in which every mode of `sector` up to `limit` converges. It
/// holds all modes up to twice the limit. Their number is counted, because the
/// highest value of a block is only an upper bound.
fn block_up_to(sector: &Sector, limit: f64) -> Result<usize, SiError> {
    let modes_below = |end: f64| -> Result<usize, SiError> {
        let mut shifted = sector.clone();
        for bead in &mut shifted.diag {
            for value in bead.iter_mut().step_by(sector.d + 1) {
                *value -= end;
            }
        }
        Ok(shifted.factor()?.negative.saturating_sub(sector.k))
    };
    // A mode exactly at the end has a pivot of zero, which has no sign.
    let below = modes_below(2.0 * limit).or_else(|_| modes_below(2.0 * limit * (1.0 + 1e-6)))?;
    let all = sector.m * sector.d - sector.k;
    Ok(below.max(PAIR_BLOCK).min(all))
}

/// The `width` modes of `sector` nearest zero, by inverse iteration outside its
/// border: eigenvalues in ascending order and vectors in columns. The modes
/// furthest from zero may not have converged.
fn nearest_zero(
    sector: &Sector,
    factor: &Factor,
    width: usize,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let rows = sector.m * sector.d;
    // A fixed start without a symmetry of the molecule.
    let start: Vec<f64> = (0..rows * width)
        .map(|i| rgsafemath_core::sin_certified(1.0 + 7.3 * i as f64 + 0.37 * (i as f64).powi(2)))
        .collect();
    let mut block = orthonormal(&start, width)?;
    let mut values = Vec::new();
    for _ in 0..SOFT_SWEEPS {
        let mut next = vec![0.0; rows * width];
        for c in 0..width {
            let column: Vec<f64> = (0..rows).map(|r| block[r * width + c]).collect();
            let (solved, _) = sector.solve(factor, &column, &vec![0.0; sector.k]);
            for (r, v) in solved.into_iter().enumerate() {
                next[r * width + c] = v;
            }
        }
        block = orthonormal(&next, width)?;
        let mut applied = vec![0.0; rows * width];
        for c in 0..width {
            let column: Vec<f64> = (0..rows).map(|r| block[r * width + c]).collect();
            for (r, v) in sector.product(&column).into_iter().enumerate() {
                applied[r * width + c] = v;
            }
        }
        let (ritz, vectors) = linalg::eigh(&gram(&block, width, &applied, width), width)?;
        block = combine(&block, width, &vectors, width);
        values = ritz;
    }
    Ok((values, block))
}

/// The modes of `sector` nearest zero as [`nearest_zero`] gives them, in the
/// narrowest block.
pub(crate) fn softest(sector: &Sector, factor: &Factor) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let width = SOFT_BLOCKS[0].min(sector.m * sector.d - sector.k);
    nearest_zero(sector, factor, width)
}

/// Whether the beads of a molecule only move as a whole in the two columns of `plane`.
///
/// The three directions of that motion have equal eigenvalues. Where the third one has
/// not converged, as it may at the edge of a block, the other two look like a pair. A
/// translation is coupled to no other motion, so the share of it is zero or one.
fn is_translation(plane: &[f64], root: &[f64]) -> bool {
    let mass: f64 = root.iter().step_by(3).map(|r| r * r).sum();
    let mut share = 0.0;
    for bead in plane.chunks_exact(2 * root.len()) {
        for (axis, column) in (0..3).flat_map(|axis| [(axis, 0), (axis, 1)]) {
            let along: f64 = (axis..root.len())
                .step_by(3)
                .map(|a| root[a] * bead[2 * a + column])
                .sum();
            share += along * along / mass;
        }
    }
    share > 1.0
}

/// Whether the ascending `values` at `i` and `i + 1` are a degenerate pair.
pub(crate) fn is_pair(values: &[f64], i: usize) -> bool {
    let gap = |j: usize| (values[j] - values[i]).abs();
    let outside = [i.checked_sub(1), Some(i + 2).filter(|&j| j < values.len())]
        .into_iter()
        .flatten()
        .map(gap)
        .fold(f64::INFINITY, f64::min);
    i + 1 < values.len() && gap(i + 1) < DEGENERACY * outside
}

/// Whether more than two of the `values` are the one at `i`.
fn is_of_many(values: &[f64], i: usize) -> bool {
    let same = |v: &&f64| (**v - values[i]).abs() < ONE_LEVEL * values[i].abs();
    values.iter().filter(same).count() > 2
}

/// Orthogonal factor of a 2 × 2 matrix.
fn polar(m: &[f64]) -> [f64; 4] {
    if m[0] * m[3] - m[1] * m[2] >= 0.0 {
        let (s, c) = rgsafemath_core::sincos_certified(rgsafemath_core::atan2_certified(
            m[2] - m[1],
            m[0] + m[3],
        ));
        [c, -s, s, c]
    } else {
        let (s, c) = rgsafemath_core::sincos_certified(rgsafemath_core::atan2_certified(
            m[2] + m[1],
            m[0] - m[3],
        ));
        [c, s, s, -c]
    }
}

/// A relaxed ring on a ray, with the ones before it for the predictor.
#[derive(Clone)]
struct Held {
    /// Radius and ring, newest last. At most three.
    trail: Vec<(f64, Vec<f64>)>,
    /// Derivative of the action along the ray.
    slope: f64,
}

impl Held {
    fn start(frame: &Frame) -> Self {
        Self {
            trail: vec![(0.0, frame.y.clone())],
            slope: 0.0,
        }
    }

    fn ring(&self) -> &[f64] {
        &self.trail[self.trail.len() - 1].1
    }

    fn radius(&self) -> f64 {
        self.trail[self.trail.len() - 1].0
    }

    /// Lagrange extrapolation of the trail.
    fn predict(&self, r: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.ring().len()];
        for (i, (ri, y)) in self.trail.iter().enumerate() {
            let weight: f64 = self
                .trail
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, (rj, _))| (r - rj) / (ri - rj))
                .product();
            for (o, v) in out.iter_mut().zip(y) {
                *o += weight * v;
            }
        }
        out
    }
}

/// Why the rings could not be followed along a ray.
#[derive(Debug)]
enum Stop {
    /// The relaxed ring ends at a finite bend: its unstable mode goes to zero
    /// there, and it merges with a minimum. Beyond it a search finds no ring or
    /// that minimum, whose index is 0. `at` is where this was seen.
    Lost {
        at: f64,
        error: SiError,
    },
    Error(SiError),
}

impl From<SiError> for Stop {
    fn from(error: SiError) -> Self {
        Self::Error(error)
    }
}

impl From<Stop> for SiError {
    fn from(stop: Stop) -> Self {
        match stop {
            Stop::Lost { error, .. } | Stop::Error(error) => error,
        }
    }
}

impl Stop {
    /// The same stop with its amplitude on a ring of another number of beads.
    fn scaled(self, scale: f64) -> Self {
        match self {
            Self::Lost { at, error } => Self::Lost {
                at: at * scale,
                error,
            },
            stop => stop,
        }
    }

    /// The same stop, as that of an integral that was begun.
    fn begun(self) -> Self {
        match self {
            Self::Error(error) => Self::Error(SiError::runtime(format!("{UNFINISHED}: {error}"))),
            lost => lost,
        }
    }

    /// The last stop of all attempts.
    fn unfinished(self) -> Self {
        match self {
            Self::Lost { error, .. } => Self::Error(error).begun(),
            error => error,
        }
    }
}

/// `attempt` with the largest bend that its rays may reach. Where a ring ends
/// before that, the next attempt stops short of its end.
fn within_reach<T>(mut attempt: impl FnMut(f64) -> Result<T, Stop>) -> Result<T, SiError> {
    let mut reach = f64::INFINITY;
    for _ in 0..ATTEMPTS {
        match attempt(reach) {
            Err(Stop::Lost { at, .. }) if at > 0.0 && at <= reach => reach = SHORT_OF_END * at,
            other => return other.map_err(|stop| stop.unfinished().into()),
        }
    }
    Err(SiError::runtime(format!(
        "{UNFINISHED}: the relaxed ring ends again at every smaller amplitude, down to {reach:.1}"
    )))
}

/// Logarithm of the quantum over the classical partition function of modes with these
/// `curvatures`, where `half` is half of the imaginary time. With `beads` it is the one of
/// a ring of that many beads in place of the limit of many.
fn ln_quantum(curvatures: &[f64], half: f64, beads: Option<usize>) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for curvature in curvatures {
        let angle = half * curvature.abs().sqrt();
        if angle < 1e-6 {
            continue;
        }
        let of_beads = |invert: fn(f64) -> f64| {
            beads.map_or(angle, |beads| beads as f64 * invert(angle / beads as f64))
        };
        if *curvature > 0.0 {
            let turned = of_beads(rgsafemath_core::asinh_certified);
            // `ln(sinh(x)/x)` without overflow.
            sum -= turned
                + rgsafemath_core::ln1p_certified(-rgsafemath_core::exp_certified(-2.0 * turned))
                - rgsafemath_core::ln_certified(2.0 * angle);
        } else {
            let turned = of_beads(rgsafemath_core::asin_certified);
            if !(turned < PI) {
                return Err(SiError::runtime(
                    "a second mode at the saddle is unstable at a fixed bend",
                ));
            }
            sum += rgsafemath_core::ln_certified(angle / rgsafemath_core::sin_certified(turned));
        }
    }
    Ok(sum)
}

struct Ray<'r, 'p, P: Pes> {
    ring: &'r mut Ring<'p, P>,
    frame: &'r Frame,
    direction: [f64; 2],
    /// Length of the imaginary time at each bend, where it changes with the bend.
    pace: Option<Pace<'r>>,
}

/// An imaginary time that keeps its ratio to the crossover of the bent molecule, whose
/// barrier can be thinner than that of the straight one.
#[derive(Clone, Copy)]
struct Pace<'r> {
    /// Imaginary time of the straight molecule.
    beta: f64,
    /// Logarithm of the frequency over the barrier over the one at the saddle, at the
    /// bends of [`HeldBends::radii`].
    ln_faster: &'r [f64],
    /// Largest of these bends, as an amplitude of the ring.
    radius: f64,
}

impl Pace<'_> {
    fn beta_at(&self, r: f64) -> f64 {
        let u = (r / self.radius).min(1.0).powi(2);
        self.beta
            * rgsafemath_core::exp_certified(-from_zero(
                &HeldBends::squares(),
                |k| self.ln_faster[k],
                u,
            ))
    }
}

/// The polynomial in `u` that is zero at zero and has the value `at(k)` at `nodes[k]`.
fn from_zero(nodes: &[f64], at: impl Fn(usize) -> f64, u: f64) -> f64 {
    let share = |k: usize| {
        let others = nodes.iter().enumerate().filter(|(j, _)| *j != k);
        others.fold(u / nodes[k], |share, (_, other)| {
            share * (u - other) / (nodes[k] - other)
        })
    };
    (0..nodes.len()).map(|k| share(k) * at(k)).sum()
}

impl<P: Pes> NaturalBranch for Ray<'_, '_, P> {
    type Point = Held;
    type Error = SiError;

    fn advance(&mut self, from: &Held, leg: &Leg) -> Result<Advance<Held, SiError>, SiError> {
        let z = self.direction.map(|u| u * leg.to);
        if let Some(pace) = &self.pace {
            self.ring.last(pace.beta_at(leg.to));
        }
        match self.ring.hold(self.frame, z, from.predict(leg.to)) {
            Ok((y, _)) if self.ring.has_jumped(from.ring(), &y) => Ok(Advance::Shorten {
                cause: SiError::runtime("the ring jumped to another path"),
                contraction: None,
            }),
            Ok((y, slope)) => {
                let mut trail = from.trail.clone();
                if trail.len() == 3 {
                    trail.remove(0);
                }
                trail.push((leg.to, y));
                Ok(Advance::Reached {
                    point: Held {
                        trail,
                        slope: dot(&slope, &self.direction),
                    },
                    contraction: None,
                })
            }
            Err(cause @ SiError::Runtime(_)) => Ok(Advance::Shorten {
                cause,
                contraction: None,
            }),
            Err(error) => Err(error),
        }
    }
}

impl<P: Pes> Ray<'_, '_, P> {
    fn follow(&mut self, from: Held, r: f64) -> Result<Held, Stop> {
        let at = from.trail[from.trail.len() - 1].0;
        let options = NaturalOptions::default().with_min_step(1e-3);
        match continue_natural(self, from, at, &[r], &options) {
            Ok(path) => Ok(path.point),
            Err(ContinuationError::Branch(error)) => Err(error.into()),
            Err(error) => {
                let last = match &error {
                    ContinuationError::Stalled { at, .. } => *at,
                    _ => at,
                };
                Err(Stop::Lost {
                    at: last,
                    error: SiError::runtime(format!(
                        "the bend was lost at amplitude {at:.3}: {error}"
                    )),
                })
            }
        }
    }

    /// The ring at `r` from the one `guess`, or `None` where that is too far away.
    fn jump(&mut self, from: &Held, r: f64, guess: Vec<f64>) -> Result<Option<Held>, SiError> {
        match self
            .ring
            .hold(self.frame, self.direction.map(|u| u * r), guess)
        {
            Ok((y, slope)) => {
                let mut trail = from.trail.clone();
                trail.truncate(2);
                trail.push((r, y));
                let slope = dot(&slope, &self.direction);
                Ok(Some(Held { trail, slope }))
            }
            Err(SiError::Runtime(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Logarithm of the integrand over its value at the straight ring,
    /// without the factor `r`.
    fn log_weight(&mut self, held: &Held) -> Result<f64, Stop> {
        Ok(self.weight(held)?.over(&self.frame.centre))
    }

    fn weight(&mut self, held: &Held) -> Result<Weight, Stop> {
        let weight = self.ring.weight(held.ring(), self.frame, true)?;
        match weight.require_index_one() {
            Ok(()) => Ok(weight),
            Err(error) if weight.index == (0, 0) => Err(Stop::Lost {
                at: held.trail[held.trail.len() - 1].0,
                error,
            }),
            Err(error) => Err(error.into()),
        }
    }

    /// `ln ∫₀^R r exp(W) dr`, which is `ln ∫/2π` when averaged over the
    /// directions, for each order of the radial rule.
    fn integrate<const N: usize>(
        &mut self,
        radius: f64,
        orders: [usize; N],
    ) -> Result<[f64; N], Stop> {
        let (sums, stop) = self.sums_at_nodes(radius, orders)?;
        match stop {
            Some(stop) => Err(stop),
            None => Ok(sums.map(|sums| sums[sums.len() - 1])),
        }
    }

    /// What [`integrate`](Ray::integrate) gives, up to each node of each rule in
    /// turn, and why the ray ended before its last node if it did.
    fn sums_at_nodes<const N: usize>(
        &mut self,
        radius: f64,
        orders: [usize; N],
    ) -> Result<([Vec<f64>; N], Option<Stop>), Stop> {
        let nodes = Self::nodes_of(radius, orders)?;
        // The factor from the far end of the ray before can lead the first step to
        // another ring.
        self.ring.kept = None;
        let mut held = Held::start(self.frame);
        let mut sums = [0.0; N];
        let mut at_nodes = [(); N].map(|()| Vec::new());
        let mut slopes = vec![Place::default()];
        // Radius, logarithm of the term and action of the nodes of the last rule.
        let mut terms = Vec::new();
        let mut last = f64::NEG_INFINITY;
        let mut stop = None;
        for (r, w, which) in nodes {
            let next = self.follow(held, r).and_then(|next| {
                let weight = self.weight(&next)?;
                Ok((next, weight))
            });
            match next {
                Ok((next, weight)) => {
                    let action = weight.action - self.frame.centre.action;
                    slopes.push(Place {
                        at: r,
                        action,
                        slope: next.slope,
                    });
                    held = next;
                    let log = weight.over(&self.frame.centre);
                    sums[which] += w * rgsafemath_core::exp_certified(log);
                    at_nodes[which].push(rgsafemath_core::ln_certified(sums[which]));
                    if which + 1 == N {
                        terms.push((r, rgsafemath_core::ln_certified(w) + log, action));
                        last = log;
                    }
                }
                Err(error) => {
                    stop = Some(error.begun());
                    break;
                }
            }
        }
        if !terms.is_empty() {
            let change = change_by_energies(slopes, terms, last)?;
            self.ring.misfits.push(change);
        }
        Ok((at_nodes, stop))
    }

    /// The nodes of each radial rule in the order of their radius: the radius, the
    /// weight with the factor `r`, and the place of the rule in `orders`.
    fn nodes_of<const N: usize>(
        radius: f64,
        orders: [usize; N],
    ) -> Result<Vec<(f64, f64, usize)>, SiError> {
        let mut nodes = Vec::new();
        for (which, &order) in orders.iter().enumerate() {
            let rule = gauss_jacobi_rule(order, 0.0, 1.0)?;
            for (x, w) in rule.nodes.iter().zip(&rule.weights) {
                nodes.push((0.5 * radius * (1.0 + x), w * (0.5 * radius).powi(2), which));
            }
        }
        nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(nodes)
    }

    /// Calls `take` with the ring at every node of [`Self::integrate`], the
    /// weight of the node and the place of its rule in `orders`.
    fn at_nodes<const N: usize>(
        &mut self,
        radius: f64,
        orders: [usize; N],
        mut take: impl FnMut(&mut Self, &Held, f64, usize) -> Result<(), Stop>,
    ) -> Result<(), Stop> {
        let nodes = Self::nodes_of(radius, orders)?;
        // The factor from the far end of the ray before can lead the first step to
        // another ring.
        self.ring.kept = None;
        let mut held = Held::start(self.frame);
        for (r, w, which) in nodes {
            held = self.follow(held, r).map_err(Stop::begun)?;
            take(self, &held, w, which)?;
        }
        Ok(())
    }

    /// [`Self::log_weight`] of a molecule at rest, the frequency over the barrier
    /// over that at the saddle, and the action over that of the straight molecule.
    fn log_weight_at_rest(&mut self, held: &Held) -> Result<(f64, f64, f64), SiError> {
        let weight = self.ring.weight(held.ring(), self.frame, true)?;
        Ok((
            weight.over(&self.frame.centre),
            self.faster(&weight)?,
            weight.action - self.frame.centre.action,
        ))
    }

    /// Frequency over the barrier of a molecule at rest over that at the saddle.
    fn faster(&self, weight: &Weight) -> Result<f64, SiError> {
        weight.require_index_one()?;
        let softer = weight.barrier / self.frame.centre.barrier;
        if !(softer > 0.0) {
            return Err(SiError::runtime(
                "the barrier vanishes where the bend is large",
            ));
        }
        Ok(softer.sqrt())
    }

    /// [`end_of`] the integrand on this ray.
    fn end(&mut self, fall: f64, reach: f64) -> Result<End, Stop> {
        self.end_with(fall, reach, Self::log_weight)
    }

    /// [`Self::end`] for another logarithm of the integrand.
    fn end_with(
        &mut self,
        fall: f64,
        reach: f64,
        mut log_weight: impl FnMut(&mut Self, &Held) -> Result<f64, Stop>,
    ) -> Result<End, Stop> {
        let across: Vec<f64> = self
            .frame
            .plane
            .chunks_exact(2)
            .map(|c| dot(c, &self.direction))
            .collect();
        let unit = 0.1 / self.ring.largest(&across);
        // The factor from the far end of the ray before can lead the first step to
        // another ring.
        self.ring.kept = None;
        end_of(Held::start(self.frame), unit, fall, reach, |from, r| {
            let held = self.follow(from.clone(), r)?;
            let here = rgsafemath_core::ln_certified(r) + log_weight(self, &held)?;
            Ok((held, here))
        })
        .map_err(Stop::begun)
    }
}

/// What the integral on a ray changes by when the action comes from its slope. `slopes`
/// are at every node, `terms` the radius, the logarithm of the term and the action at
/// those of one rule, and `last` is the logarithm of the last integrand without the
/// factor `r`.
fn change_by_energies(
    slopes: Vec<Place>,
    mut terms: Vec<(f64, f64, f64)>,
    last: f64,
) -> Result<f64, SiError> {
    if let Some(&(r, _, action)) = terms.last() {
        // Where a rise of the energy ends the ray, the part beyond the end belongs
        // to the integral that the slopes give. The integrand falls at least as
        // fast there as the exponential of its slope.
        let decay = slopes[slopes.len() - 1].slope.max(1.0 / r);
        terms.push((
            r,
            rgsafemath_core::ln_certified(r) + last - rgsafemath_core::ln_certified(decay),
            action,
        ));
    }
    let slopes = Slopes::new(slopes, &[])?;
    let (logs, misfits): (Vec<f64>, Vec<f64>) = terms
        .into_iter()
        .map(|(r, log, rise)| (log, rise - slopes.work(r)))
        .unzip();
    Ok(held_action::change(&logs, &misfits))
}

/// Where the integral ends on one ray, or on the slowest of several.
#[derive(Clone, Copy, Debug)]
struct End {
    radius: f64,
    /// Logarithm of the integral beyond the radius.
    beyond: f64,
}

impl End {
    /// Refuses an `integral`, as a logarithm, that leaves too much beyond the end.
    fn require_small(&self, integral: f64) -> Result<(), SiError> {
        let share = rgsafemath_core::exp_certified(self.beyond - integral);
        if share <= LARGEST_REST {
            return Ok(());
        }
        Err(SiError::runtime(format!(
            "{UNFINISHED}: the relaxed ring ends at amplitude {:.1}, and up to {share:.2} of the integral \
             lies beyond",
            self.radius
        )))
    }

    /// The larger of the two radii, with a tail that covers both rays. The
    /// tail of the shorter ray is even smaller at the larger radius.
    fn slower(self, other: Self) -> Self {
        Self {
            radius: self.radius.max(other.radius),
            beyond: self.beyond.max(other.beyond),
        }
    }
}

/// Where an integrand has fallen by `fall` from its largest value, to within
/// one, in natural logarithms.
///
/// `value` gives the logarithm of the integrand at a radius, starting from the
/// state at a smaller one. The first steps are `unit` long.
///
/// The integral stops at `reach` where the integrand has not fallen so far.
/// Shortly beyond, the ring merges with a minimum. The highest pass between
/// reactants and products can't vanish in this way, so another ring is that pass
/// from there on, with an action that is not below. What is left out is then
/// below the integrand at `reach` over its decay there. That is the mean decay
/// from the top or the one of the last step, whichever is slower: where the
/// orbit has shrunk to a small one, the logarithm falls more slowly than before.
/// It counts twice: the prefactor rises once more where the unstable mode goes to
/// zero, as the fourth root of the distance.
fn end_of<S>(
    start: S,
    unit: f64,
    fall: f64,
    reach: f64,
    mut value: impl FnMut(&S, f64) -> Result<(S, f64), Stop>,
) -> Result<End, Stop> {
    let mut step = unit;
    let mut top = f64::NEG_INFINITY;
    let mut top_at = 0.0;
    // The last radius inside, and the first one found outside.
    let mut inside = (0.0, f64::NEG_INFINITY, start);
    let mut outside = None;
    for _ in 0..200 {
        let next = outside.map_or((inside.0 + step).min(reach), |outside: f64| {
            0.5 * (inside.0 + outside)
        });
        let (state, here) = value(&inside.2, next)?;
        if here > top {
            (top, top_at) = (here, next);
        }
        let beyond = top - fall - here;
        if beyond > 0.0 {
            outside = Some(next);
        }
        if outside.is_some() && inside.0 > 0.0 && beyond.abs() < 1.0 {
            // The integrand falls ever faster, so this slope is too small and
            // the tail too large.
            let decay = (inside.1 - here) / (next - inside.0);
            if !(decay > 0.0) {
                return Err(SiError::runtime(
                    "the integrand rises again where it should have fallen",
                )
                .into());
            }
            return Ok(End {
                radius: next,
                beyond: here - rgsafemath_core::ln_certified(decay),
            });
        }
        if beyond <= 0.0 && next == reach {
            let mean = (top - here) / (reach - top_at);
            let last = (inside.1 - here) / (reach - inside.0);
            let decay = mean.min(last);
            if !(decay > 0.0) {
                return Err(SiError::runtime(format!(
                    "the relaxed ring ends at amplitude {reach:.1}, \
                     where the integrand does not fall"
                ))
                .into());
            }
            return Ok(End {
                radius: reach,
                beyond: here + rgsafemath_core::ln_certified(2.0 / decay),
            });
        }
        if beyond <= 0.0 {
            inside = (next, here, state);
            step = (1.3 * step).min(2.0 * unit);
        }
    }
    Err(SiError::runtime("the action does not confine the bend").into())
}

/// Bend directions with respect to the threefold axis: `3φ = angle + offset`.
fn direction(angle: f64, offset: f64) -> [f64; 2] {
    let (s, c) = rgsafemath_core::sincos_certified((angle + offset) / 3.0);
    [c, s]
}

/// Straight ring of `n` beads from the cosines of the orbit.
fn straight_beads<P: Pes>(ring: &mut Ring<'_, P>, orbit: &Orbit) -> Result<Vec<f64>, SiError> {
    let start = beads_on(ring, orbit)?;
    ring.relax(start)
}

/// The beads of a ring on `orbit`.
fn beads_on<P: Pes>(ring: &Ring<'_, P>, orbit: &Orbit) -> Result<Vec<f64>, SiError> {
    let mut start = Vec::with_capacity(ring.n * ring.d);
    for j in 0..ring.n {
        let x = orbit.at(PI * (j as f64 + 0.5) / ring.n as f64)?;
        start.extend(x.iter().zip(&ring.root).map(|(x, r)| x * r));
    }
    Ok(start)
}

/// By how much the orbit of a ring of `n` beads swings wider than the true one at
/// `ratio = β/β_c`, close to the crossover. Such a ring crosses over at a higher
/// temperature, where `β_c` is smaller by `sin(x)/x` with `x = π/2n`, and the swing of
/// an orbit grows as `√(β/β_c - 1)`. Newton's steps from a start that is far too narrow
/// end in the saddle, or on the same orbit half a period later, where rings of two
/// sizes no longer match.
fn widening(n: usize, ratio: f64) -> f64 {
    if !(ratio > 1.0) {
        return 1.0;
    }
    let x = PI / (2 * n) as f64;
    ((ratio * x / rgsafemath_core::sin_certified(x) - 1.0) / (ratio - 1.0)).sqrt()
}

/// Moves the beads of `y` away from their mean by the factor `scale`.
fn widen(y: &mut [f64], d: usize, scale: f64) {
    let n = (y.len() / d) as f64;
    for a in 0..d {
        let mean = y.iter().skip(a).step_by(d).sum::<f64>() / n;
        for v in y.iter_mut().skip(a).step_by(d) {
            *v = mean + scale * (*v - mean);
        }
    }
}

/// [`straight_beads`] with the eigenvalue and the vectors of `pair`, or of the
/// lowest one.
fn straight_ring<P: Pes>(
    ring: &mut Ring<'_, P>,
    orbit: &Orbit,
    pair: Option<&Pair>,
) -> Result<(Vec<f64>, f64, Vec<f64>), SiError> {
    let y = straight_beads(ring, orbit)?;
    let rigid = orthonormal(&ring.generators(&y), RIGID)?;
    let (eigenvalue, plane) = ring.soft_pair(&y, &rigid, pair)?;
    Ok((y, eigenvalue, plane))
}

/// Cosines of a ring, for a seed of the orbit solver.
pub(crate) fn cosines_of<P: Pes>(ring: &Ring<'_, P>, y: &[f64]) -> (Vec<f64>, usize) {
    let (n, d) = (ring.n, ring.d);
    let modes = (n / 2).min(64);
    let x = ring.cartesian(y);
    let mut out = vec![0.0; modes * d];
    for k in 0..modes {
        let scale = if k == 0 { 1.0 } else { 2.0 } / n as f64;
        for j in 0..n {
            let c =
                scale * rgsafemath_core::cos_certified(PI * k as f64 * (j as f64 + 0.5) / n as f64);
            for a in 0..d {
                out[k * d + a] += c * x[j * d + a];
            }
        }
    }
    (out, modes)
}

/// Bent orbit on the ray `along`, where the straight orbit has the eigenvalue
/// `soft < 0`. In the slice of `frame`. The second value is its action less the one
/// that the slope along the ray gives.
fn bent_ring<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    along: [f64; 2],
    radius: f64,
    soft: f64,
) -> Result<(Vec<f64>, f64), Stop> {
    let mut ray = Ray {
        ring,
        frame,
        direction: along,
        pace: None,
    };
    let mut held = Held::start(frame);
    let curvature = 2.0 * ray.ring.step * soft;
    let steps = 24;
    let mut slopes = vec![Place::default()];
    for i in 1..=steps {
        let before = held.clone();
        let r = radius * f64::from(i) / f64::from(steps);
        held = ray.follow(held, r)?;
        slopes.push(Place {
            at: r,
            action: f64::NAN,
            slope: held.slope,
        });
        if held.slope > 0.0 {
            let (a, b) = (
                before.trail[before.trail.len() - 1].0,
                held.trail[held.trail.len() - 1].0,
            );
            // Close to the split the bent orbit is inside the first step,
            // where the action is `k r²/2 + κ r⁴`.
            let root = if i == 1 {
                b * (-curvature * b / (held.slope - curvature * b)).sqrt()
            } else {
                a - before.slope * (b - a) / (held.slope - before.slope)
            };
            let start = held.predict(root);
            let bent = ring.release(frame, start)?;
            let rise = ring.gradient(&bent)?.0 - frame.centre.action;
            if !(rise < 0.0) {
                return Err(
                    SiError::runtime("the bent orbit does not lie below the straight one").into(),
                );
            }
            let misfit = rise - Slopes::new(slopes, &[])?.work(root);
            return Ok((bent, misfit));
        }
    }
    Err(SiError::runtime("the straight orbit has index 3 but no bent orbit was found").into())
}

fn require_molecule(system: &ColdSystem<'_>) -> Result<(), SiError> {
    match system_motion(system)? {
        spectral::ExternalMotion::Molecule { linear: false } => Ok(()),
        _ => Err(SiError::value(
            "the bend integral is defined for a free nonlinear molecule",
        )),
    }
}

/// Whether the Hessians of `system` give every rigid motion what the gradient
/// says. It takes one product at the saddle.
fn turns_freely<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    saddle: &cbe::SaddleModes,
) -> Result<bool, SiError> {
    if !NodeHessians::turns_freely(pes, system.molecule) {
        return Ok(false);
    }
    let stiffest = (saddle.values.iter()).fold(0.0_f64, |most, value| most.max(value.abs()));
    let at_rest = vec![0.0; system.masses.len()];
    rigid_motions_are_free(pes, system.masses, system.x_ts, &at_rest, stiffest)
}

/// A pair of modes that can be the bend, with the estimated change of `ln κ` by the
/// integral over it.
#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub pair: Pair,
    /// Eigenvalue of the pair on the ring of the estimate.
    pub eigenvalue: f64,
    /// The change and its error.
    pub shift: Result<(f64, f64), SiError>,
}

/// The pairs of modes that can be the bend and that a rate has harmonic, because the
/// integral over another one moves it more.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OtherPairs {
    /// How far the integrals over them would move `ln κ`, each with its error, added
    /// up in size.
    pub shift: f64,
    /// The pairs that are not in `shift`, by their wavenumbers on the orbit, and why.
    /// Nothing measures what they do.
    pub refusal: Option<String>,
}

impl OtherPairs {
    fn add(&mut self, other: &Candidate) {
        match &other.shift {
            Ok((shift, error)) => self.shift += shift.abs() + error,
            Err(error) => {
                let wavenumber = other.eigenvalue.max(0.0).sqrt() * HARTREE_TO_WAVENUMBER;
                let refusal = format!("the pair at {wavenumber:.0} cm-1: {error}");
                self.refusal = Some(match self.refusal.take() {
                    Some(before) => format!("{before}; {refusal}"),
                    None => refusal,
                });
            }
        }
    }

    /// All `candidates` but the one at `chosen`, and `None` where that is the only
    /// one.
    pub(crate) fn beside(candidates: &[Candidate], chosen: usize) -> Option<Self> {
        let left = || candidates.iter().enumerate().filter(|(i, _)| *i != chosen);
        left().next()?;
        let mut others = Self::default();
        left().for_each(|(_, other)| others.add(other));
        Some(others)
    }
}

/// The candidate that the integral moves the rate by most. A lowest pair without an
/// estimate can move it by any amount.
pub(crate) fn softest_candidate(candidates: &[Candidate]) -> usize {
    let size = |i: usize| candidates[i].shift.as_ref().map_or(0.0, |v| v.0.abs());
    if candidates.first().is_some_and(|first| first.shift.is_err()) {
        return 0;
    }
    (0..candidates.len()).fold(0, |best, i| if size(i) > size(best) { i } else { best })
}

/// Ring of `n` beads that saves calls, for [`estimated_shifts`].
fn thrifty_ring<'p, P: Pes>(
    pes: &'p mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    n: usize,
    free: bool,
) -> Ring<'p, P> {
    let mut ring = Ring::new(pes, system, beta, n);
    ring.most_hvps = (ESTIMATE_HESSIANS * n * (ring.d - if free { RIGID } else { 0 })) as u64;
    ring.thrift = Some(Thrift {
        free,
        slope: Default::default(),
        bend: Default::default(),
    });
    ring
}

/// Beads that a small ring on `orbit` needs for its stiffest vibration.
fn beads_for<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    saddle: &cbe::SaddleModes,
    free: bool,
) -> Result<usize, SiError> {
    let mut stiffest = saddle.values.iter().fold(0.0_f64, |a, v| a.max(*v));
    for end in [0.0, PI] {
        let mut point = thrifty_ring(pes, system, beta, 1, free);
        let x = orbit.at(end)?;
        let y: Vec<f64> = x.iter().zip(&point.root).map(|(x, r)| x * r).collect();
        point.gradient(&y)?;
        let hessian = point.hessians(&point.cartesian(&y), 1)?;
        let (values, _) = linalg::eigh(&hessian[0], point.d)?;
        stiffest = values.iter().fold(stiffest, |a, v| a.max(*v));
    }
    Ok((0.5 * beta * stiffest.sqrt() / ESTIMATE_STEP)
        .ceil()
        .max(8.0) as usize)
}

/// What one ray, or the mean of several, gives at the bend `u = curvature r²/2`.
#[derive(Clone, Copy, Debug)]
struct Look {
    u: f64,
    /// Rise of the action, and its derivative with respect to `u`.
    rise: f64,
    slope: f64,
    /// Rise of the logarithm of the prefactor.
    prefactor: f64,
}

impl Look {
    /// The mean integrand on two opposite rays. The change of the action with the
    /// direction has threefold symmetry, so its sign is not the same on the two.
    fn mean([one, other]: [Self; 2]) -> Self {
        let half = 0.5 * (one.fall() - other.fall());
        Self {
            u: one.u,
            rise: 0.5 * (one.rise + other.rise),
            slope: 0.5 * (one.slope + other.slope),
            prefactor: 0.5 * (one.prefactor + other.prefactor)
                + rgsafemath_core::ln_certified(rgsafemath_core::cosh_certified(half)),
        }
    }

    /// By how much the logarithm of the integrand has fallen.
    fn fall(&self) -> f64 {
        self.rise - self.prefactor
    }

    /// The action less `u`, over `u²`. The action is `u` where the bend is small.
    fn excess(&self) -> f64 {
        (self.rise - self.u) / self.u.powi(2)
    }

    /// Where the integrand has fallen by [`ESTIMATE_FALL`], from the value and the
    /// slope here.
    fn next(&self) -> f64 {
        let change = (self.slope - 1.0) / self.u.powi(2) - 2.0 * self.excess() / self.u;
        let fall = |u: f64| {
            u * (1.0 - self.prefactor / self.u) + u * u * (self.excess() + change * (u - self.u))
        };
        let mut u = self.u;
        while u < ESTIMATE_LAST {
            let step = 0.01 * u;
            let (here, there) = (fall(u), fall(u + step));
            if there >= ESTIMATE_FALL {
                u += step * (ESTIMATE_FALL - here) / (there - here);
                break;
            }
            u += step;
        }
        u.min(ESTIMATE_LAST)
    }
}

/// `v₁ u + v₂ u² + v₃ u³`, by which the logarithm of the integrand has fallen.
#[derive(Clone, Copy, Debug)]
struct Fall {
    v: [f64; 3],
    /// The last point that it goes through.
    last: f64,
}

impl Fall {
    fn through([near, far]: [Look; 2]) -> Self {
        let wide = far.u - near.u;
        let third = (far.excess() - near.excess()) / wide;
        let second = (far.prefactor / far.u - near.prefactor / near.u) / wide;
        Self {
            v: [
                1.0 - near.prefactor / near.u + second * near.u,
                near.excess() - third * near.u - second,
                third,
            ],
            last: far.u,
        }
    }

    fn at(&self, u: f64) -> f64 {
        u * (self.v[0] + u * (self.v[1] + u * self.v[2]))
    }

    /// `ln ∫₀^∞ exp(-fall) du`, which is 0 for a harmonic bend. The polynomial
    /// holds up to `reach`, or to where its slope is half the mean one up to the
    /// last point, and goes on as a straight line.
    fn log_integral(&self, reach: f64) -> f64 {
        let slope = |u: f64| self.v[0] + u * (2.0 * self.v[1] + 3.0 * u * self.v[2]);
        let least = 0.5 * self.at(self.last) / self.last;
        let integrand = |u: f64| rgsafemath_core::exp_certified(-self.at(u));
        let step = self.last / 200.0;
        let (mut u, mut sum) = (0.0, 0.0);
        while u < self.last - 0.5 * step || (u < reach - 0.5 * step && slope(u) >= least) {
            let simpson = integrand(u) + 4.0 * integrand(u + 0.5 * step) + integrand(u + step);
            sum += step / 6.0 * simpson;
            u += step;
        }
        rgsafemath_core::ln_certified(sum + integrand(u) / slope(u).max(least))
    }

    fn shift(&self) -> f64 {
        self.log_integral(2.0 * self.last)
    }
}

/// One ray of [`estimated_shifts`] with the factored ring where it stands.
#[derive(Clone)]
struct Side {
    direction: [f64; 2],
    held: Held,
    kept: Option<(Sector, Factor)>,
}

/// A small straight ring that is bent along a few rays.
struct Bent<'r, 'p, P: Pes> {
    ring: &'r mut Ring<'p, P>,
    frame: Frame,
    /// The action rises as `curvature r²/2`.
    curvature: f64,
}

impl<'r, 'p, P: Pes> Bent<'r, 'p, P> {
    fn new(
        ring: &'r mut Ring<'p, P>,
        y: Vec<f64>,
        eigenvalue: f64,
        plane: Vec<f64>,
    ) -> Result<Self, SiError> {
        let curvature = 2.0 * ring.step * eigenvalue;
        if !(curvature > 0.0) {
            return Err(SiError::runtime(
                "the straight ring is unstable against the bend",
            ));
        }
        let frame = ring.frame(y, plane)?;
        Ok(Self {
            ring,
            frame,
            curvature,
        })
    }

    /// A ray from the straight ring, before any other one has moved.
    fn side(&self, direction: [f64; 2]) -> Side {
        Side {
            direction,
            held: Held::start(&self.frame),
            kept: self.ring.kept.clone(),
        }
    }

    fn radius(&self, u: f64) -> f64 {
        (2.0 * u / self.curvature).sqrt()
    }

    /// Takes `side` to the bend `u`, straight from the ring `guess` where there is
    /// one that is close enough.
    fn look(&mut self, side: &mut Side, u: f64, guess: Option<Vec<f64>>) -> Result<Look, SiError> {
        let r = self.radius(u);
        let weight = self.reach(side, r, guess)?;
        let centre = &self.frame.centre;
        Ok(Look {
            u,
            rise: weight.action - centre.action,
            slope: side.held.slope * r / (2.0 * u),
            prefactor: weight.log_prefactor - centre.log_prefactor,
        })
    }

    /// The weight of the ring of `side` once it is taken to the amplitude `r`.
    fn reach(&mut self, side: &mut Side, r: f64, guess: Option<Vec<f64>>) -> Result<Weight, Stop> {
        let mut ray = Ray {
            ring: &mut *self.ring,
            frame: &self.frame,
            direction: side.direction,
            pace: None,
        };
        ray.ring.kept = None;
        side.held = match guess.map(|y| ray.jump(&side.held, r, y)).transpose()? {
            Some(Some(held)) => held,
            _ => {
                ray.ring.kept = side.kept.take();
                ray.follow(side.held.clone(), r)?
            }
        };
        let weight = self.ring.weight(side.held.ring(), &self.frame, true)?;
        weight
            .require_index_one()
            .map_err(|error| Stop::Lost { at: r, error })?;
        side.kept = self.ring.kept.take();
        Ok(weight)
    }

    /// What the ring of `side` would be on the opposite ray if only the bend itself
    /// changed its sign.
    fn opposite(&self, side: &Side, u: f64) -> Vec<f64> {
        let width = self.frame.width;
        let twice = side.direction.map(|c| -2.0 * self.radius(u) * c);
        let across = combine(&self.frame.plane, width, &twice[..width], 1);
        (side.held.ring().iter().zip(&across))
            .map(|(y, a)| y + a)
            .collect()
    }

    /// How far the bend has moved the ring of `side`.
    fn moved(&self, side: &Side) -> Vec<f64> {
        (side.held.ring().iter().zip(&self.frame.y))
            .map(|(y, straight)| y - straight)
            .collect()
    }

    /// This ring after a bend has moved another one by `moved`.
    fn copied(&self, moved: &[f64]) -> Vec<f64> {
        let d = self.ring.d;
        let n = moved.len() / d;
        let mut out = self.frame.y.clone();
        for (j, bead) in out.chunks_exact_mut(d).enumerate() {
            let at = (j as f64 + 0.5) * n as f64 / self.ring.n as f64 - 0.5;
            let before = (at.max(0.0) as usize).min(n - 2);
            let share = at - before as f64;
            for (a, v) in bead.iter_mut().enumerate() {
                let (b, c) = (moved[before * d + a], moved[(before + 1) * d + a]);
                *v += (1.0 - share) * b + share * c;
            }
        }
        out
    }

    /// The bend plane at the first bead, which rings of any size share.
    fn first_bead(&self) -> &[f64] {
        &self.frame.plane[..2 * self.ring.d]
    }
}

/// A small straight ring as it is before one of its pairs is bent.
struct Unbent<'p, P: Pes> {
    ring: Ring<'p, P>,
    y: Vec<f64>,
    sector: Sector,
    thrift: Option<Thrift>,
    /// Hessian products that are left for each pair.
    left: u64,
}

impl<'p, P: Pes> Unbent<'p, P> {
    /// `ratio` is `β/β_c` of `orbit`.
    fn new(mut ring: Ring<'p, P>, orbit: &Orbit, ratio: f64) -> Result<Self, SiError> {
        let mut start = beads_on(&ring, orbit)?;
        widen(&mut start, ring.d, widening(ring.n, ratio));
        let y = ring.relax(start)?;
        let rigid = orthonormal(&ring.generators(&y), RIGID)?;
        let blocks = ring.blocks(&y)?;
        Ok(Self {
            sector: ring.sector(&blocks, -1.0, &rigid, RIGID),
            thrift: ring.thrift.clone(),
            left: ring.most_hvps.saturating_sub(ring.hvps),
            y,
            ring,
        })
    }

    /// The ring with the frame of the pair that has the vectors `plane`.
    fn bent(&mut self, eigenvalue: f64, plane: Vec<f64>) -> Result<Bent<'_, 'p, P>, SiError> {
        self.ring.thrift.clone_from(&self.thrift);
        self.ring.most_hvps = self.ring.hvps + self.left;
        Bent::new(&mut self.ring, self.y.clone(), eigenvalue, plane)
    }
}

/// The bend of one pair of modes on the finer ring of [`estimated_shifts`].
struct Swing {
    shift: f64,
    /// What the second point says of the prefactor beyond the first, and what lies
    /// beyond the second.
    open: f64,
    /// The two points on the first ray.
    looks: [Look; 2],
    /// How far the ring has moved at each of them.
    moves: [Vec<f64>; 2],
    /// The first ray at the first bead, which rings of any size share.
    along: Vec<f64>,
}

impl Swing {
    fn new<P: Pes>(mut fine: Bent<'_, '_, P>) -> Result<Self, SiError> {
        let mut sides = [[1.0, 0.0], [-1.0, 0.0]].map(|direction| fine.side(direction));
        let mut both = |u: f64| -> Result<([Look; 2], Vec<f64>), SiError> {
            let [one, other] = &mut sides;
            let here = fine.look(one, u, None)?;
            let guess = fine.opposite(one, u);
            let there = fine.look(other, u, Some(guess))?;
            Ok(([here, there], fine.moved(one)))
        };
        let (near, near_move) = both(ESTIMATE_FIRST)?;
        let first = Look::mean(near);
        if !(first.fall() < ESTIMATE_SPLITS) {
            return Err(SiError::runtime(format!(
                "the bend is about to split: where a harmonic one has fallen by {ESTIMATE_FIRST}, \
                 the logarithm of the integrand has fallen by {:.2}, and the estimate holds up to \
                 {ESTIMATE_SPLITS}",
                first.fall()
            )));
        }
        let (far, far_move) = both(first.next())?;
        let last = Look::mean(far);
        if !(last.fall() > 0.0) {
            return Err(SiError::runtime(
                "the integrand of the bend does not fall, so its estimate has no end",
            ));
        }
        let fall = Fall::through([first, last]);
        let shift = fall.shift();
        let beyond = (shift - fall.log_integral(fall.last)).abs();
        let prefactor = first.prefactor * last.u / first.u;
        let steady = Fall::through([first, Look { prefactor, ..last }]);
        let fluctuations = (shift - steady.shift()).abs();
        Ok(Self {
            shift,
            open: fluctuations + beyond,
            looks: [near[0], far[0]],
            moves: [near_move, far_move],
            along: fine.first_bead().iter().step_by(2).copied().collect(),
        })
    }

    /// The shift with its error, once the same ray is followed on a smaller ring.
    fn with_error<P: Pes>(&self, mut coarse: Bent<'_, '_, P>) -> Result<(f64, f64), SiError> {
        // The axes of the two bend planes differ, and the ray has to be the same.
        let along = gram(coarse.first_bead(), 2, &self.along, 1);
        let length = dot(&along, &along).sqrt();
        let mut side = coarse.side([along[0] / length, along[1] / length]);
        let [near, far] = self.looks;
        let again = [
            coarse.look(&mut side, near.u, Some(coarse.copied(&self.moves[0])))?,
            coarse.look(&mut side, far.u, Some(coarse.copied(&self.moves[1])))?,
        ];
        let change = Fall::through(self.looks).shift() - Fall::through(again).shift();
        // The error of a ring falls as the square of its beads.
        let finer = self.moves[0].len() as f64 / coarse.frame.y.len() as f64;
        let error = change.abs() / (finer.powi(2) - 1.0) + self.open;
        if !(self.shift + error).is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("estimate of the bend integral"),
            });
        }
        Ok((self.shift, error))
    }
}

/// Estimate of the `ln κ` integrated over the bend less the Gaussian one, for a
/// straight `orbit` of Morse index 1, and its error, for each pair of modes that can
/// be the bend.
///
/// The bend goes both ways along one direction of a small ring, to two points
/// each. The axes of the bend plane are arbitrary, and the action has a part
/// `A cos 3φ` in it, which the mean over the two ways does not have. What is left
/// depends on the direction by less than `A²/4`, under 1e-3 on H + CH4 at 100 K.
///
/// The error has three parts: the change from a smaller ring, what the second
/// point says of the prefactor beyond the first, and what lies beyond the second.
/// This takes about a hundredth of the calls of the integral. `saddle` keeps the
/// mass-weighted Hessian of the saddle. A pair that has no other beside it is left
/// without an estimate where `lone` is false, and then the list is empty.
pub(crate) fn estimated_shifts<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    saddle: &mut Option<Vec<f64>>,
    lone: bool,
) -> Result<Vec<Candidate>, SiError> {
    require_molecule(system)?;
    let saddle = known_saddle(pes, system, saddle)?;
    let ratio = beta / crossover_beta_of(&saddle)?;
    let free = turns_freely(pes, system, &saddle)?;
    let n = beads_for(pes, system, beta, orbit, &saddle, free)?;
    let mut fine = Unbent::new(thrifty_ring(pes, system, beta, n, free), orbit, ratio)?;
    let pairs = bends_of(&fine.sector, &fine.ring.root)?;
    if pairs.len() == 1 && !lone {
        return Ok(Vec::new());
    }
    let mut found = Vec::with_capacity(pairs.len());
    for (eigenvalue, plane) in pairs {
        let pair = Pair {
            beads: n,
            plane: plane.clone(),
        };
        let swing = fine.bent(eigenvalue, plane).and_then(Swing::new);
        found.push((pair, eigenvalue, swing));
    }

    let mut coarse = found.iter().any(|(.., swing)| swing.is_ok()).then(|| {
        let m = (ESTIMATE_COARSE * n as f64).ceil() as usize;
        Unbent::new(thrifty_ring(pes, system, beta, m, free), orbit, ratio)
    });
    let mut candidates = Vec::with_capacity(found.len());
    for (pair, eigenvalue, swing) in found {
        let shift = match (swing, &mut coarse) {
            (Err(error), _) => Err(error),
            (Ok(_), Some(Err(error))) => Err(error.clone()),
            (Ok(swing), Some(Ok(coarse))) => (pair.on(&coarse.sector, &coarse.ring.root))
                .and_then(|(eigenvalue, plane)| coarse.bent(eigenvalue, plane))
                .and_then(|coarse| swing.with_error(coarse)),
            (Ok(_), None) => unreachable!("a pair with an estimate has the smaller ring"),
        };
        candidates.push(Candidate {
            pair,
            eigenvalue,
            shift,
        });
    }
    Ok(candidates)
}

/// The ring of one bead at the saddle, and the eigenvalue and the vectors of each
/// pair of modes that can be the bend.
fn at_saddle<P: Pes>(
    ring: &mut Ring<'_, P>,
    system: &ColdSystem<'_>,
) -> Result<(Vec<f64>, Vec<(f64, Vec<f64>)>), SiError> {
    let start: Vec<f64> = (system.x_ts.iter().zip(&ring.root))
        .map(|(x, r)| x * r)
        .collect();
    let y = ring.relax(start)?;
    let rigid = orthonormal(&ring.generators(&y), RIGID)?;
    let blocks = ring.blocks(&y)?;
    let pairs = bends_of(&ring.sector(&blocks, -1.0, &rigid, RIGID), &ring.root)?;
    Ok((y, pairs))
}

/// The ring `y` with the curvature of the action along a pair of modes, which rises
/// as `curvature r²/2`.
fn rest_frame<P: Pes>(
    ring: &mut Ring<'_, P>,
    y: Vec<f64>,
    (eigenvalue, plane): (f64, Vec<f64>),
) -> Result<(Frame, f64), SiError> {
    let curvature = 2.0 * ring.step * eigenvalue;
    if !(curvature > 0.0) {
        return Err(SiError::runtime(
            "the saddle is unstable against the bend, so it is no saddle of index 1",
        ));
    }
    Ok((ring.frame(y, plane)?, curvature))
}

/// [`shift_at_rest`] over the pair that moves the rate most.
pub(crate) struct ShiftAtRest {
    pub shift: f64,
    pub error: f64,
    pub pair: Pair,
    pub others: Option<OtherPairs>,
}

/// `ln κ` with the bend's own potential at the saddle less the one with a
/// harmonic bend, at and above the crossover, where the path rests there.
///
/// The bend is integrated classically over that potential with every other mode
/// relaxed, and with the quantum fluctuations about each point. The second number
/// estimates the error of this integral. Of several pairs that can be the bend it
/// takes the one that moves the rate most.
pub(crate) fn shift_at_rest<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
) -> Result<ShiftAtRest, SiError> {
    require_molecule(system)?;
    let mut ring = Ring::new(pes, system, beta, 1);
    let (y, pairs) = at_saddle(&mut ring, system)?;
    let mut candidates = Vec::with_capacity(pairs.len());
    for (i, bend) in pairs.into_iter().enumerate() {
        let pair = Pair {
            beads: 1,
            plane: bend.1.clone(),
        };
        let eigenvalue = bend.0;
        let shift = pair_at_rest(&mut ring, y.clone(), bend, beta);
        if i == 0 {
            shift.clone()?;
        }
        candidates.push(Candidate {
            pair,
            eigenvalue,
            shift,
        });
    }
    let chosen = softest_candidate(&candidates);
    let others = OtherPairs::beside(&candidates, chosen);
    let Candidate { pair, shift, .. } = candidates.swap_remove(chosen);
    let (shift, error) = shift?;
    Ok(ShiftAtRest {
        shift,
        error,
        pair,
        others,
    })
}

/// What the integrals over the pairs beside the lowest one would do at the saddle.
pub(crate) fn others_at_rest<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
) -> Result<Option<OtherPairs>, SiError> {
    let mut ring = Ring::new(pes, system, beta, 1);
    let (y, pairs) = at_saddle(&mut ring, system)?;
    let mut others: Option<OtherPairs> = None;
    for bend in pairs.into_iter().skip(1) {
        let eigenvalue = bend.0;
        let shift = pair_at_rest(&mut ring, y.clone(), bend, beta);
        others.get_or_insert_with(Default::default).add(&Candidate {
            pair: Pair::default(),
            eigenvalue,
            shift,
        });
    }
    Ok(others)
}

/// The integral over one pair at the saddle and its error, see [`shift_at_rest`].
fn pair_at_rest<P: Pes>(
    ring: &mut Ring<'_, P>,
    y: Vec<f64>,
    bend: (f64, Vec<f64>),
    beta: f64,
) -> Result<(f64, f64), SiError> {
    ring.noise = 0.0;
    ring.misfits.clear();
    let (frame, curvature) = rest_frame(ring, y, bend)?;
    let [mut coarse, mut sum, mut beyond] = [0.0; 3];
    for direction in REST_RAYS {
        let mut ray = Ray {
            ring,
            frame: &frame,
            direction,
            pace: None,
        };
        let end = ray.end(REST_FALL, f64::INFINITY)?;
        let [first, second] = ray.integrate(end.radius, REST_ORDERS)?;
        coarse += rgsafemath_core::exp_certified(first);
        sum += rgsafemath_core::exp_certified(second);
        beyond += rgsafemath_core::exp_certified(end.beyond);
    }
    // A harmonic bend gives `1/curvature` on every ray.
    let shift = rgsafemath_core::ln_certified(curvature * sum / REST_RAYS.len() as f64);
    let energies = held_action::within_limit(ring.largest_misfit(0.0), beta)?;
    let error = rgsafemath_core::ln_certified(coarse / sum).abs()
        + beyond / sum
        + 2.0 * ring.noise
        + energies;
    if !(shift + error).is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("bend integral at the saddle"),
        });
    }
    Ok((shift, error))
}

/// What [`shift_at_rest`] is to first order in the anharmonicity, its error, and
/// the Hessian products and forces that it took.
///
/// With `u = curvature r²/2`, whose mean over a harmonic bend is 1, the action
/// is `u + a u² + c u^(3/2)` and the logarithm of the prefactor `b u`. This is
/// then the mean of `b - 2a + 3c²` over the rays. `pair` is the one that
/// [`shift_at_rest`] took, or `None` for the lowest one.
pub(crate) fn first_order_at_rest<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    pair: Option<&Pair>,
) -> Result<(f64, f64, [u64; 2]), SiError> {
    require_molecule(system)?;
    let mut ring = Ring::new(pes, system, beta, 1);
    let (y, mut pairs) = at_saddle(&mut ring, system)?;
    let mut chosen = 0;
    for (i, (_, plane)) in pairs.iter().enumerate() {
        if pair.map_or(Ok(false), |pair| {
            pair.share(plane, 2 * ring.d).map(|v| v > 0.5)
        })? {
            chosen = i;
        }
    }
    let (frame, curvature) = rest_frame(&mut ring, y, pairs.swap_remove(chosen))?;
    // The action and the logarithm of the prefactor at both steps of a ray.
    let mut rises = Vec::with_capacity(REST_RAYS.len());
    for direction in REST_RAYS {
        let mut ray = Ray {
            ring: &mut ring,
            frame: &frame,
            direction,
            pace: None,
        };
        let mut held = Held::start(&frame);
        let mut rise = [[0.0; 2]; 2];
        for (rise, step) in rise.iter_mut().zip(FIRST_ORDER_STEPS) {
            held = ray.follow(held, step * (2.0 / curvature).sqrt())?;
            let weight = ray.ring.weight(held.ring(), &frame, true)?;
            weight.require_index_one()?;
            *rise = [
                weight.action - frame.centre.action,
                weight.log_prefactor - frame.centre.log_prefactor,
            ];
        }
        rises.push(rise);
    }
    let half = REST_RAYS.len() / 2;
    let [near, far] = [0, 1].map(|which: usize| {
        let u = FIRST_ORDER_STEPS[which].powi(2);
        // The ray `half` places on points the other way.
        let axes = (0..half).map(|i| {
            let ([ahead, up], [behind, down]) = (rises[i][which], rises[i + half][which]);
            let quartic = (0.5 * (ahead + behind) / u - 1.0) / u;
            let cubic = 0.5 * (ahead - behind) / rgsafemath_core::pow_certified(u, 1.5);
            0.5 * (up + down) / u - 2.0 * quartic + 3.0 * cubic * cubic
        });
        axes.sum::<f64>() / half as f64
    });
    let change = (near - far) * RICHARDSON;
    // The logarithm of a prefactor counts as `1/u` here.
    let noise = 2.0 * (1.0 + RICHARDSON) * ring.noise / FIRST_ORDER_STEPS[0].powi(2);
    if !(change + noise).is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("first order of the bend at the saddle"),
        });
    }
    Ok((
        near + change,
        change.abs() + noise,
        [ring.hvps, ring.forces],
    ))
}

/// The bend at the saddle, for a rate that holds it straight and integrates over it.
#[derive(Clone, Debug)]
pub(crate) struct SaddleBend {
    /// The two directions in mass-weighted coordinates, in columns.
    plane: Vec<f64>,
    /// Curvature of the bend, in atomic units of a squared frequency.
    pub curvature: f64,
}

impl SaddleBend {
    /// The bend does not depend on `beta`, which only sets the scale of the steps.
    pub(crate) fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> Result<Self, SiError> {
        require_molecule(system)?;
        let mut ring = Ring::new(pes, system, beta, 1);
        let (y, mut pairs) = at_saddle(&mut ring, system)?;
        let (frame, curvature) = rest_frame(&mut ring, y, pairs.swap_remove(0))?;
        Ok(Self {
            plane: frame.plane,
            curvature: curvature / beta,
        })
    }

    /// Curvature of the action of the straight `orbit` along the mean of the bend
    /// over the imaginary time, with every other mode relaxed, over the one at the
    /// saddle. It is negative where the orbit is unstable against the bend. The second
    /// number is its error.
    pub(crate) fn along<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        stiffest: f64,
        orbit: &Orbit,
    ) -> Result<(f64, f64), SiError> {
        let mut n = 16;
        while beta * stiffest > CENTROID_STEP * (2 * n) as f64 {
            n *= 2;
        }
        let mut at = |n: usize| -> Result<f64, SiError> {
            let mut ring = Ring::new(pes, system, beta, n);
            let mut start = Vec::with_capacity(n * ring.d);
            for j in 0..n {
                let x = orbit.at(PI * (j as f64 + 0.5) / n as f64)?;
                start.extend(x.iter().zip(&ring.root).map(|(x, r)| x * r));
            }
            let y = ring.relax(start)?;
            let rigid = orthonormal(&ring.generators(&y), RIGID)?;
            let blocks = ring.blocks(&y)?;
            let sector = ring.sector(&blocks, -1.0, &rigid, RIGID);
            let factor = sector.factor()?;
            // The mean of the bend is all that may be unstable. Lower down the bend also
            // loses its first vibration in imaginary time, which nothing here holds.
            let velocity = orthonormal(&ring.velocity(&y), 1)?;
            let odd = ring.sector(&blocks, 1.0, &velocity, 1).factor()?;
            if factor.negative > RIGID + 3 || odd.negative != 1 {
                return Err(SiError::runtime(
                    "more than the mean of the bend is unstable on the orbit",
                ));
            }
            let mut answers = [0.0; 3];
            for which in 0..2 {
                let push: Vec<f64> = (self.plane.repeat(n).chunks_exact(2))
                    .map(|row| row[which] / (n as f64).sqrt())
                    .collect();
                let (moved, _) = sector.solve(&factor, &push, &[0.0; RIGID]);
                for moved in moved.chunks_exact(ring.d) {
                    for (row, m) in self.plane.chunks_exact(2).zip(moved) {
                        let share = m / (n as f64).sqrt();
                        answers[which] += share * row[which];
                        if which == 0 {
                            answers[2] += share * row[1];
                        }
                    }
                }
            }
            let [first, second, mixed] = answers;
            let mean = 0.5 * (first + second);
            if !((first - second).abs().max(mixed.abs()) < EVEN_BEND * mean.abs()) {
                return Err(SiError::runtime(
                    "the orbit is not straight: its bend is not the same in both directions",
                ));
            }
            Ok(1.0 / (mean * self.curvature))
        };
        let (coarse, fine) = (at(n)?, at(2 * n)?);
        let change = (fine - coarse) * RICHARDSON;
        Ok((fine + change, change.abs()))
    }

    /// How `ln A` and `h` of the straight `orbit` at `β/β_c = ratio` change where the mean
    /// of the bend is held away from zero.
    ///
    /// The orbit of each bend is as far below the crossover of that bent molecule as the
    /// straight one is below its own. Its imaginary time is shorter where the bend makes
    /// the barrier thinner.
    pub(crate) fn held<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        (beta, ratio): (f64, f64),
        stiffest: f64,
        orbit: &Orbit,
    ) -> Result<HeldBends, SiError> {
        let mut rest = Ring::new(pes, system, beta, 1);
        let start = (system.x_ts.iter().zip(&rest.root)).map(|(x, r)| x * r);
        let y = rest.relax(start.collect())?;
        let frame = rest.frame(y, self.plane.clone())?;
        let mut radius = f64::INFINITY;
        for direction in HELD_RAYS {
            let mut ray = Ray {
                ring: &mut rest,
                frame: &frame,
                direction,
                pace: None,
            };
            let end = ray.end_with(REST_FALL, f64::INFINITY, |ray, held| {
                Ok(ray.log_weight_at_rest(held)?.0)
            })?;
            radius = radius.min(end.radius);
        }
        let mut n = 16;
        while beta * stiffest > CENTROID_STEP * (2 * n) as f64 {
            n *= 2;
        }
        let rings = [n, 2 * n];
        // The bent molecules at rest have the quantum fluctuations of a ring of as many
        // beads, so that its error drops out of the change.
        let on_beads = |curvatures: &[f64], half: f64| -> Result<[f64; 2], SiError> {
            let [coarse, fine] = rings.map(|n| ln_quantum(curvatures, half, Some(2 * n)));
            Ok([coarse?, fine?])
        };
        let half = 0.5 * beta;
        let (straight, curvatures) = rest.classical_at_rest(&frame.y, &frame)?;
        let fluctuations = on_beads(&curvatures, half)?;
        let mut at_rest: Vec<Vec<BentAtRest>> = vec![];
        for direction in HELD_RAYS {
            rest.kept = None;
            let mut held = Held::start(&frame);
            let mut bends = vec![];
            for r in HeldBends::radii(radius) {
                let mut ray = Ray {
                    ring: &mut rest,
                    frame: &frame,
                    direction,
                    pace: None,
                };
                held = ray.follow(held, r)?;
                let (weight, curvatures) = ray.ring.classical_at_rest(held.ring(), &frame)?;
                let faster = ray.faster(&weight)?;
                let own = on_beads(&curvatures, half / faster)?;
                let classical = weight.log_prefactor - straight.log_prefactor;
                bends.push(BentAtRest {
                    action: (weight.action - straight.action) / faster,
                    log_prefactor: [0, 1].map(|k| classical + own[k] - fluctuations[k]),
                    ln_faster: rgsafemath_core::ln_certified(faster),
                });
            }
            at_rest.push(bends);
        }

        let mut on_rings = |which: usize| -> Result<Vec<[f64; 2]>, SiError> {
            let n = rings[which];
            let mut ring = Ring::new(pes, system, beta, n);
            let mut start = Vec::with_capacity(n * ring.d);
            for j in 0..n {
                let x = orbit.at(PI * (j as f64 + 0.5) / n as f64)?;
                start.extend(x.iter().zip(&ring.root).map(|(x, r)| x * r));
            }
            let y = ring.relax(start)?;
            let unit = 1.0 / (n as f64).sqrt();
            let plane = self.plane.repeat(n).iter().map(|v| v * unit).collect();
            let frame = ring.frame(y, plane)?;
            // The determinants of the ring have `2n` steps for each mode and the
            // fluctuations at rest have one. The motion along the path adds a half.
            let steps = ((2 * n - 1) * ring.d) as f64 + 0.5;
            let mut out = vec![[0.0; 2]; HELD_BENDS];
            for (direction, bends) in HELD_RAYS.into_iter().zip(&at_rest) {
                let ln_faster: Vec<f64> = bends.iter().map(|bent| bent.ln_faster).collect();
                ring.last(beta);
                let mut held = Held::start(&frame);
                let bends = HeldBends::radii(radius).into_iter().zip(bends);
                for ((r, bent), out) in bends.zip(&mut out) {
                    let mut ray = Ray {
                        ring: &mut ring,
                        frame: &frame,
                        direction,
                        pace: Some(Pace {
                            beta,
                            ln_faster: &ln_faster,
                            radius: radius / unit,
                        }),
                    };
                    held = ray.follow(held, r / unit)?;
                    let weight = ring.weight(held.ring(), &frame, true)?;
                    weight.require_index_one()?;
                    let ln_a = rgsafemath_core::ln_certified(
                        (bent.action - weight.action) / -frame.centre.action,
                    );
                    let prefactor = weight.log_prefactor - frame.centre.log_prefactor
                        + steps * bent.ln_faster
                        - bent.log_prefactor[which];
                    out[0] += ln_a / HELD_RAYS.len() as f64;
                    out[1] += (prefactor - 0.5 * ln_a) / (ratio - 1.0) / HELD_RAYS.len() as f64;
                }
            }
            Ok(out)
        };
        let (coarse, mut changes) = (on_rings(0)?, on_rings(1)?);
        let mut beads = coarse;
        for (fine, beads) in changes.iter_mut().zip(&mut beads) {
            for (fine, beads) in fine.iter_mut().zip(beads) {
                *beads = (*fine - *beads) * RICHARDSON;
                *fine += *beads;
            }
        }
        if changes.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SiError::runtime(
                "a ring with a held bend lies above the barrier",
            ));
        }
        Ok(HeldBends {
            radius,
            squares: HeldBends::squares().to_vec(),
            changes,
            beads,
        })
    }
}

/// A bent molecule at rest for the imaginary time that is as far from its own crossover as
/// that of the straight one, less the straight molecule.
struct BentAtRest {
    action: f64,
    /// With the quantum fluctuations of the coarse and of the fine ring.
    log_prefactor: [f64; 2],
    /// Logarithm of the frequency over the barrier over the one at the saddle.
    ln_faster: f64,
}

/// How `ln A` and `h` of an orbit change with its bend.
#[derive(Clone, Debug)]
pub(crate) struct HeldBends {
    /// The largest bend, in mass-weighted coordinates.
    radius: f64,
    /// Squares of the other bends over the largest one.
    squares: Vec<f64>,
    changes: Vec<[f64; 2]>,
    /// What the step to an infinite number of beads added to the changes.
    beads: Vec<[f64; 2]>,
}

impl HeldBends {
    /// Chebyshev points, for a polynomial in the square of the bend.
    fn radii(radius: f64) -> [f64; HELD_BENDS] {
        std::array::from_fn(|k| {
            radius * rgsafemath_core::sin_certified(0.5 * PI * (k + 1) as f64 / HELD_BENDS as f64)
        })
    }

    /// Squares of these points over that of the largest one.
    fn squares() -> [f64; HELD_BENDS] {
        Self::radii(1.0).map(|x| x * x)
    }

    /// The changes at the bend `r`, zero for the straight molecule. Past the largest
    /// bend they stay as they are there.
    pub(crate) fn at(&self, r: f64) -> [f64; 2] {
        let u = (r / self.radius).min(1.0).powi(2);
        [0, 1].map(|i| from_zero(&self.squares, |k| self.changes[k][i], u))
    }

    /// The changes of the finer ring alone.
    pub(crate) fn on_beads(&self) -> Self {
        let mut own = self.clone();
        for (change, beads) in own.changes.iter_mut().zip(&self.beads) {
            for (change, beads) in change.iter_mut().zip(beads) {
                *change -= beads;
            }
        }
        own
    }

    /// The changes without one of the bends, which differ by as much as that bend is
    /// off a smooth line through the others. The largest one stays.
    pub(crate) fn without(&self, bend: usize) -> Self {
        let mut own = self.clone();
        own.squares.remove(bend);
        own.changes.remove(bend);
        own.beads.remove(bend);
        own
    }
}

/// A point of the integral over the bend of a molecule at rest.
#[derive(Clone, Copy, Debug)]
struct RestNode {
    weight: f64,
    /// Which order of the radial rule it belongs to.
    rule: usize,
    /// Logarithm of the density over that of the straight molecule.
    ln_density: f64,
    /// The bend, in mass-weighted coordinates.
    bend: f64,
    /// Frequency over the barrier over that at the saddle.
    faster: f64,
}

/// The integral over the bend of a molecule at rest, whose barrier changes with it.
#[derive(Clone, Debug)]
pub(crate) struct RestIntegral {
    nodes: Vec<RestNode>,
    /// The integral of a harmonic bend.
    harmonic: f64,
    /// The integral past the ends of the rays.
    beyond: f64,
    /// Largest noise of the action where a molecule stopped in it.
    noise: f64,
    /// Largest change of the integral when the action comes from its slope.
    energies: f64,
}

impl RestIntegral {
    /// `ln_factor` is the logarithm of the part of the rate that depends on the
    /// barrier, by the bend and the frequency over the barrier over that at the saddle.
    /// It decides where the integral ends. Refuses energies that do not belong to the
    /// forces.
    pub(crate) fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        ln_factor: impl Fn(f64, f64) -> Result<f64, SiError>,
    ) -> Result<Self, SiError> {
        require_molecule(system)?;
        let straight = ln_factor(0.0, 1.0)?;
        let mut ring = Ring::new(pes, system, beta, 1);
        let (y, mut pairs) = at_saddle(&mut ring, system)?;
        let (frame, curvature) = rest_frame(&mut ring, y, pairs.swap_remove(0))?;
        let mut nodes = Vec::new();
        let mut beyond = 0.0;
        let mut changes = Vec::with_capacity(REST_RAYS.len());
        for direction in REST_RAYS {
            let mut ray = Ray {
                ring: &mut ring,
                frame: &frame,
                direction,
                pace: None,
            };
            let end = ray.end_with(REST_FALL, f64::INFINITY, |ray, held| {
                let (ln_density, faster, _) = ray.log_weight_at_rest(held)?;
                Ok(ln_density + ln_factor(held.radius(), faster)? - straight)
            })?;
            beyond += rgsafemath_core::exp_certified(end.beyond);
            let mut slopes = vec![Place::default()];
            let mut terms = Vec::new();
            let mut last = f64::NEG_INFINITY;
            ray.at_nodes(end.radius, REST_ORDERS, |ray, held, weight, rule| {
                let (ln_density, faster, action) = ray.log_weight_at_rest(held)?;
                let bend = held.radius();
                slopes.push(Place {
                    at: bend,
                    action,
                    slope: held.slope,
                });
                if rule + 1 == REST_ORDERS.len() {
                    last = ln_density + ln_factor(bend, faster)? - straight;
                    terms.push((bend, rgsafemath_core::ln_certified(weight) + last, action));
                }
                nodes.push(RestNode {
                    weight,
                    rule,
                    ln_density,
                    bend,
                    faster,
                });
                Ok(())
            })?;
            changes.push(change_by_energies(slopes, terms, last)?);
        }
        let energies = held_action::within_limit(held_action::largest(&changes, 0.0), beta)?;
        Ok(Self {
            nodes,
            harmonic: REST_RAYS.len() as f64 / curvature,
            beyond,
            noise: ring.noise,
            energies,
        })
    }

    /// Logarithm of the mean of the factor over the bend, over a harmonic bend. The
    /// second number is the error of the quadrature, of the noise and of the energies.
    pub(crate) fn ln_mean(
        &self,
        ln_factor: impl Fn(f64, f64) -> Result<f64, SiError>,
    ) -> Result<(f64, f64), SiError> {
        let largest = ln_factor(0.0, 1.0)?;
        let mut sums = [0.0; 2];
        for node in &self.nodes {
            let ln = node.ln_density + ln_factor(node.bend, node.faster)? - largest;
            sums[node.rule] += node.weight * rgsafemath_core::exp_certified(ln);
        }
        let [coarse, fine] = sums;
        let mean = largest + rgsafemath_core::ln_certified(fine / self.harmonic);
        let error = rgsafemath_core::ln_certified(coarse / fine).abs()
            + self.beyond / fine
            + 2.0 * self.noise
            + self.energies;
        if !(mean + error).is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("bend integral at the saddle"),
            });
        }
        Ok((mean, error))
    }
}

/// Rate at `temperature` integrated over the soft bend of the straight orbit,
/// with the Gaussian rate of the orbit of Morse index 1 beside it.
///
/// Refuses a system that is not a free molecule, an orbit whose softest mode
/// is not a degenerate pair, and an integral that the relaxed rings cannot be
/// followed through with one negative mode among the others.
pub fn bend_integrated_rate<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    temperature: f64,
    settings: &BendSettings,
) -> Result<BendRate, SiError> {
    integrated_rate_watched(pes, system, temperature, settings, None, |_| {})
}

/// [`bend_integrated_rate`] that calls `before_bent` once the integral is done
/// and only the Gaussian rate of a bent orbit remains. Every later call of the
/// surface belongs to that rate. `candidates` are those of [`estimated_shifts`],
/// where they are known.
///
/// Of several pairs of modes it takes the one whose integral moves the rate most:
/// the others are closer to harmonic. An integral over the lowest pair that has no
/// result can be that one, so it is an error.
pub(crate) fn integrated_rate_watched<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    temperature: f64,
    settings: &BendSettings,
    candidates: Option<Vec<Candidate>>,
    before_bent: impl FnOnce(&mut P),
) -> Result<BendRate, SiError> {
    require_molecule(system)?;
    if settings.radial.contains(&0) || settings.angular < 2 {
        return Err(SiError::value(
            "the bend integral needs a radial and an angular rule",
        ));
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let straight = Straight::solve(pes, system, beta)?;
    let n = straight.beads(beta, settings);

    let mut spent = [straight.forces, straight.hvps];
    let mut missing = None;
    let candidates = match candidates {
        Some(candidates) => candidates,
        None if straight.index() == 1 => {
            let mut counted = Counted {
                pes,
                forces: 0,
                hvps: 0,
            };
            let found = estimated_shifts(
                &mut counted,
                system,
                beta,
                &straight.orbit,
                &mut None,
                false,
            );
            spent = [spent[0] + counted.forces, spent[1] + counted.hvps];
            found.unwrap_or_else(|error| {
                missing = Some(OtherPairs {
                    shift: 0.0,
                    refusal: Some(format!("the pairs beside the softest one: {error}")),
                });
                Vec::new()
            })
        }
        None => Vec::new(),
    };
    let mut integrate = |pair: Option<&Pair>| {
        within_reach(|reach| {
            let mut ring = Ring::new(pes, system, beta, n);
            let sums = coarse_sums(&mut ring, &straight, settings, reach, pair);
            spent = [spent[0] + ring.forces, spent[1] + ring.hvps];
            let noise = ring.noise;
            let sums = sums?;
            let mut ring = Ring::new(pes, system, beta, 2 * n);
            let fine = fine_sums(&mut ring, &straight, settings, &sums);
            spent = [spent[0] + ring.forces, spent[1] + ring.hvps];
            let noise = noise + ring.noise;
            Ok((sums, FineSums { noise, ..fine? }))
        })
        .and_then(|(sums, fine)| {
            let bar = numerical_bar(&sums, &fine, beta)?;
            Ok((sums, fine, bar))
        })
    };
    let ((sums, fine, bar), others) = if candidates.is_empty() {
        (integrate(None)?, missing)
    } else {
        softest_of(candidates, |pair| {
            let (sums, fine, bar) = integrate(Some(pair))?;
            let shift = sums.coarse - sums.gaussian + (1.0 + RICHARDSON) * doubling(&sums, &fine);
            Ok(((shift, bar.total()), (sums, fine, bar)))
        })?
    };
    let doubling = doubling(&sums, &fine);
    let CoarseSums {
        coarse,
        low,
        gaussian: coarse_gaussian,
        seed,
        frame,
        misfits,
        reference,
        ..
    } = sums;
    let soft_eigenvalue = fine.soft_eigenvalue;
    let [mut forces, mut hvps] = spent;

    let straight_index = straight.index();
    let (path, beta_c) = (straight.orbit, straight.beta_c);
    let mut bent_orbit = None;
    let (gaussian, gaussian_orbit) = match (straight.rate, seed) {
        (Ok(rate), None) => (rate, GaussianOrbit::Straight),
        (Err(_), Some((coeff, k))) => {
            before_bent(pes);
            let rate = cold_ln_kappa_from_uniform(
                pes,
                system,
                beta,
                ColdOptions::default(),
                &coeff,
                k,
                |coeff, k_count, map| {
                    bent_orbit = Some(Orbit::new(coeff, k_count, map));
                    Ok(())
                },
            )?;
            forces += rate.forces;
            hvps += rate.hvps;
            (rate, GaussianOrbit::Bent)
        }
        _ => return Err(SiError::runtime("no orbit of index 1 was found")),
    };
    let log_kappa = gaussian.log_kappa + coarse - coarse_gaussian + (1.0 + RICHARDSON) * doubling;
    let bar = match gaussian_orbit {
        GaussianOrbit::Straight => BendBar {
            gaussian: gaussian.bar,
            ..bar
        },
        GaussianOrbit::Bent => {
            let [own, energies] = held_action::beside_orbit(
                gaussian.bar,
                gaussian.from_saddle,
                &misfits,
                reference,
                beta,
            )?;
            BendBar {
                gaussian: own,
                energies,
                ..bar
            }
        }
    };
    if !(log_kappa.is_finite() && bar.total().is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("rate integrated over the bend"),
        });
    }
    let own = OwnOrbit::with_rate(
        pes,
        system,
        [beta, beta_c],
        &path,
        [gaussian.log_kappa + low - coarse_gaussian, bar.total()],
    );
    // The energy where the orbit turns, then a product and an energy at each node.
    forces += 1;
    if own.is_ok() {
        forces += OwnOrbit::PRODUCTS;
        hvps += OwnOrbit::PRODUCTS;
    }
    Ok(BendRate {
        log_kappa,
        bar,
        gaussian,
        gaussian_orbit,
        bent_orbit,
        straight_index,
        soft_eigenvalue,
        beads: [2 * n, 4 * n],
        forces,
        hvps,
        pair: Pair {
            beads: n,
            plane: frame.plane,
        },
        others,
        own,
    })
}

/// Of the integrals over the `candidates` the one that moves the rate most, and
/// the pairs beside it. Every pair is integrated whose estimate can be within
/// [`CLOSE`] of the largest one that has an integral, given the errors of both, and
/// every pair without an estimate, unless further modes are unstable along it already
/// where the estimate looks. The integral goes farther out. The lowest pair is
/// integrated then too, to say so.
///
/// A pair whose integral was refused has no size. The few points of the estimate can
/// step over the place where the ring becomes unstable.
fn softest_of<S>(
    mut candidates: Vec<Candidate>,
    mut integrate: impl FnMut(&Pair) -> Result<((f64, f64), S), SiError>,
) -> Result<(S, Option<OtherPairs>), SiError> {
    let mut sizes: Vec<_> = (candidates.iter())
        .map(|candidate| {
            let (shift, error) = candidate.shift.as_ref().ok()?;
            Some((shift.abs(), *error))
        })
        .collect();
    let mut best: Option<(usize, f64, S)> = None;
    let mut done = vec![false; sizes.len()];
    loop {
        let largest =
            (sizes.iter().flatten()).fold(0.0, |most, (size, error)| f64::max(most, size - error));
        let close = |i: usize| match (&candidates[i].shift, sizes[i]) {
            (_, Some((size, error))) => size + error >= CLOSE * largest,
            (
                Err(SiError::Index {
                    expected, found, ..
                }),
                None,
            ) => i == 0 || found <= expected,
            _ => true,
        };
        let Some(i) = (0..sizes.len()).find(|&i| !done[i] && close(i)) else {
            break;
        };
        done[i] = true;
        match integrate(&candidates[i].pair) {
            Ok((shift, sums)) => {
                let size = shift.0.abs();
                sizes[i] = Some((size, shift.1));
                candidates[i].shift = Ok(shift);
                if (best.as_ref()).is_none_or(|(_, most, _)| size > *most) {
                    best = Some((i, size, sums));
                }
            }
            Err(error) if i == 0 => return Err(error),
            Err(error) => {
                sizes[i] = None;
                candidates[i].shift = Err(error);
            }
        }
    }
    let (chosen, _, sums) = best.ok_or_else(|| SiError::runtime("no pair has an integral"))?;
    Ok((sums, OtherPairs::beside(&candidates, chosen)))
}

/// The bar of an integral without that of the Gaussian rate, and an error where the
/// energies do not belong to the forces.
fn numerical_bar(sums: &CoarseSums, fine: &FineSums, beta: f64) -> Result<BendBar, SiError> {
    Ok(BendBar {
        gaussian: 0.0,
        // Two weights of each ring count, each at most `1 + RICHARDSON` times.
        beads: doubling(sums, fine).abs() + 2.0 * (1.0 + RICHARDSON) * fine.noise,
        radial: (sums.high - sums.low).abs(),
        angular: (sums.coarse - sums.high).abs(),
        cut: rgsafemath_core::exp_certified(sums.end.beyond - sums.coarse),
        coordinate: sums.coordinate,
        energies: held_action::within_limit(held_action::largest(&sums.misfits, 0.0), beta)?,
    })
}

/// Change of the integral over its Gaussian under a doubling of the beads.
fn doubling(sums: &CoarseSums, fine: &FineSums) -> f64 {
    (fine.low - fine.gaussian) - (sums.low - sums.gaussian)
}

/// Integrals over the bend on the coarse ring of [`bend_integrated_rate`], as
/// logarithms over the integrand at the straight ring.
struct CoarseSums {
    frame: Frame,
    end: End,
    /// Direction between two bent orbits.
    middle: [f64; 2],
    /// Over all directions, with the larger radial rule.
    coarse: f64,
    /// Along `middle`, with both radial rules.
    low: f64,
    high: f64,
    /// Largest change under other bend coordinates.
    coordinate: f64,
    /// The bent orbit, where the straight one has index 3, and its cosines.
    bent: Option<Vec<f64>>,
    seed: Option<(Vec<f64>, usize)>,
    gaussian: f64,
    /// Changes of the integral when the action comes from its slope, and what the bent
    /// orbit misses.
    misfits: Vec<f64>,
    reference: f64,
}

/// The rays end at the bend `reach` at most.
fn coarse_sums<P: Pes>(
    ring: &mut Ring<'_, P>,
    straight: &Straight,
    settings: &BendSettings,
    reach: f64,
    pair: Option<&Pair>,
) -> Result<CoarseSums, Stop> {
    let (y, eigenvalue, plane) = straight_ring(ring, &straight.orbit, pair)?;
    let frame = ring.frame(y, plane)?;
    let mut end = Ray {
        ring,
        frame: &frame,
        direction: [1.0, 0.0],
        pace: None,
    }
    .end(settings.fall, reach)?;

    let offset = threefold_offset(ring, &frame, end.radius).map_err(Stop::begun)?;
    // The integrand falls fastest and slowest where `cos 3φ` is 1 and -1.
    for angle in [0.0, PI] {
        end = end.slower(
            Ray {
                ring,
                frame: &frame,
                direction: direction(angle, offset),
                pace: None,
            }
            .end(settings.fall, reach)?,
        );
    }
    let radius = end.radius;

    let angles = gauss_jacobi_rule(settings.angular, -0.5, -0.5).map_err(SiError::from)?;
    let mut sum = 0.0;
    for (x, w) in angles.nodes.iter().zip(&angles.weights) {
        let [value] = Ray {
            ring,
            frame: &frame,
            direction: direction(rgsafemath_core::acos_certified(*x), offset),
            pace: None,
        }
        .integrate(radius, [settings.radial[1]])?;
        sum += w * rgsafemath_core::exp_certified(value) / PI;
    }
    let coarse = rgsafemath_core::ln_certified(sum);
    end.require_small(coarse)?;
    // The rule of order one has its node at a right angle.
    let middle = direction(0.5 * PI, offset);
    let ([low_at, high_at], stop) = Ray {
        ring,
        frame: &frame,
        direction: middle,
        pace: None,
    }
    .sums_at_nodes(radius, settings.radial)?;
    if let Some(stop) = stop {
        return Err(stop);
    }
    let (low, high) = (low_at[low_at.len() - 1], high_at[high_at.len() - 1]);
    let rays = ring.misfits.len();
    let coordinate = other_coordinates(ring, &frame, middle, radius, &low_at)?;
    // Those rays have too few rings for the slope between them.
    ring.misfits.truncate(rays);

    // The orbit of index 1 on the coarse ring.
    let (bent, reference) = if straight.index() == 1 {
        (None, 0.0)
    } else {
        let along = direction(PI, offset);
        let (bent, misfit) =
            bent_ring(ring, &frame, along, radius, eigenvalue).map_err(Stop::begun)?;
        (Some(bent), misfit)
    };
    let misfits = ring.misfits.clone();
    let gaussian = ring.gaussian_integral(&frame, bent.as_deref().unwrap_or(&frame.y))?;
    let seed = bent.as_ref().map(|y| cosines_of(ring, y));
    Ok(CoarseSums {
        frame,
        end,
        middle,
        coarse,
        low,
        high,
        coordinate,
        bent,
        seed,
        gaussian,
        misfits,
        reference,
    })
}

/// Largest change of the integral along `direction` under two other bend
/// coordinates. `sums` are the logarithms of the integral up to each node.
///
/// Each of the two counts the bend more at one end of the orbit and less at the
/// other. Which end comes first is arbitrary, so both are taken. The ring can end
/// on them where it goes on along the bend itself. They are then compared up to
/// their last node, and one of them has to hold nearly the whole integral.
fn other_coordinates<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    direction: [f64; 2],
    radius: f64,
    sums: &[f64],
) -> Result<f64, Stop> {
    let mut largest = 0.0_f64;
    let mut ended = None;
    let enough = sums[sums.len() - 1] + rgsafemath_core::ln_certified(1.0 - LARGEST_REST);
    let mut compared = false;
    for tilt in [0.5, -0.5] {
        let plane: Vec<f64> = frame
            .plane
            .chunks_exact(2 * ring.d)
            .enumerate()
            .flat_map(|(j, bead)| {
                let scale = 1.0
                    + tilt * rgsafemath_core::cos_certified(PI * (j as f64 + 0.5) / ring.n as f64);
                bead.iter().map(move |v| scale * v)
            })
            .collect();
        let other = ring.frame(frame.y.clone(), plane)?;
        let ([tilted], stop) = Ray {
            ring,
            frame: &other,
            direction,
            pace: None,
        }
        .sums_at_nodes(radius, [sums.len()])?;
        if let Some((tilted, sum)) = tilted.iter().zip(sums).next_back() {
            largest = largest.max((tilted + other.centre.over(&frame.centre) - sum).abs());
            compared |= *sum >= enough;
        }
        match stop {
            Some(Stop::Error(error)) => return Err(error.into()),
            stop => ended = ended.or(stop),
        }
    }
    match ended {
        Some(stop) if !compared => Err(stop),
        _ => Ok(largest),
    }
}

/// What [`bend_integrated_rate`] takes from the ring with twice the beads.
struct FineSums {
    /// As in [`CoarseSums`].
    low: f64,
    gaussian: f64,
    soft_eigenvalue: f64,
    noise: f64,
}

fn fine_sums<P: Pes>(
    fine: &mut Ring<'_, P>,
    straight: &Straight,
    settings: &BendSettings,
    sums: &CoarseSums,
) -> Result<FineSums, Stop> {
    let (n, frame) = (fine.n / 2, &sums.frame);
    let pair = Pair {
        beads: n,
        plane: frame.plane.clone(),
    };
    let (y, soft_eigenvalue, plane) = straight_ring(fine, &straight.orbit, Some(&pair))?;
    if (soft_eigenvalue > 0.0) != (straight.index() == 1) {
        return Err(SiError::runtime(format!(
            "{NEAR_SPLIT} the split to tell the index of the straight orbit"
        ))
        .into());
    }
    // Turn the pair of the fine ring onto that of the coarse one.
    let onto = refine(&frame.plane, n, 2 * fine.d);
    let plane = combine(&plane, 2, &polar(&gram(&plane, 2, &onto, 2)), 2);
    let fine_frame = fine.frame(y, plane)?;
    // The same bend has a norm that is larger by this on twice the beads.
    let longer = 2.0_f64.sqrt();
    let [low] = Ray {
        ring: fine,
        frame: &fine_frame,
        direction: sums.middle,
        pace: None,
    }
    .integrate(sums.end.radius * longer, [settings.radial[0]])
    .map_err(|stop| stop.scaled(1.0 / longer))?;
    let stationary = match &sums.bent {
        None => fine_frame.y.clone(),
        Some(y) => {
            let shift: Vec<f64> = y.iter().zip(&frame.y).map(|(a, b)| a - b).collect();
            let start = fine_frame
                .y
                .iter()
                .zip(refine(&shift, n, fine.d))
                .map(|(a, b)| a + b)
                .collect();
            fine.release(&fine_frame, start)
                .map_err(|error| Stop::from(error).begun())?
        }
    };
    Ok(FineSums {
        low,
        gaussian: fine.gaussian_integral(&fine_frame, &stationary)?,
        soft_eigenvalue,
        noise: 0.0,
    })
}

/// The straight orbit at `beta` with the rate integrated over the bend on it.
///
/// The rate is that of the coarse ring along the direction between the bent
/// orbits, with the smaller radial rule, which takes about a tenth of the calls
/// of [`bend_integrated_rate`]. What this leaves out changes slowly with the
/// temperature, so orbits from here belong together with [`BendRate::own`] and
/// not with [`BendRate::log_kappa`]. `pair` is the one of that rate.
pub(crate) fn straight_orbit_over_bend<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    settings: &BendSettings,
    pair: Option<&Pair>,
) -> Result<OwnOrbit, SiError> {
    require_molecule(system)?;
    let straight = Straight::solve(pes, system, beta)?;
    let mut ring = Ring::new(pes, system, beta, straight.beads(beta, settings));
    let (y, eigenvalue, plane) = straight_ring(&mut ring, &straight.orbit, pair)?;
    let frame = ring.frame(y, plane)?;
    let (offset, radius, integral, left) = within_reach(|reach| {
        let end = Ray {
            ring: &mut ring,
            frame: &frame,
            direction: [1.0, 0.0],
            pace: None,
        }
        .end(settings.fall, reach)?;
        let offset = threefold_offset(&mut ring, &frame, end.radius).map_err(Stop::begun)?;
        let mut middle = Ray {
            ring: &mut ring,
            frame: &frame,
            direction: direction(0.5 * PI, offset),
            pace: None,
        };
        let end = end.slower(middle.end(settings.fall, reach)?);
        let [integral] = middle.integrate(end.radius, [settings.radial[0]])?;
        end.require_small(integral)?;
        // An integral that ends as it should has no bar here for what it leaves.
        let left = if end.radius == reach {
            rgsafemath_core::exp_certified(end.beyond - integral)
        } else {
            0.0
        };
        Ok((offset, end.radius, integral, left))
    })?;
    let (gaussian, bar, energies) = match straight.rate {
        Ok(rate) => {
            let about = ring.gaussian_integral(&frame, &frame.y)?;
            (rate.log_kappa - about, rate.bar, ring.largest_misfit(0.0))
        }
        Err(_) => {
            let along = direction(PI, offset);
            let (bent, misfit) = bent_ring(&mut ring, &frame, along, radius, eigenvalue)?;
            let misfits = ring.misfits.clone();
            let about = ring.gaussian_integral(&frame, &bent)?;
            let (coeff, k) = cosines_of(&ring, &bent);
            let options = ColdOptions::default();
            let rate = cold_ln_kappa_from_uniform(
                pes,
                system,
                beta,
                options,
                &coeff,
                k,
                |_, _, _| Ok(()),
            )?;
            let [bar, energies] =
                held_action::beside_orbit(rate.bar, rate.from_saddle, &misfits, misfit, beta)?;
            (rate.log_kappa - about, bar, energies)
        }
    };
    OwnOrbit::with_rate(
        pes,
        system,
        [beta, straight.beta_c],
        &straight.orbit,
        [
            gaussian + integral,
            bar + left + held_action::within_limit(energies, beta)?,
        ],
    )
}

/// Phase `offset` of `A cos(3φ − offset)`, the change of the action with the
/// direction of the bend, on a circle inside `radius`.
fn threefold_offset<P: Pes>(
    ring: &mut Ring<'_, P>,
    frame: &Frame,
    radius: f64,
) -> Result<f64, Stop> {
    let mut harmonic = [0.0; 2];
    for third in 0..3 {
        let angle = 2.0 * PI * f64::from(third) / 3.0;
        let mut ray = Ray {
            ring,
            frame,
            direction: direction(angle, 0.0),
            pace: None,
        };
        let mut held = Held::start(frame);
        for i in 1..=4 {
            held = ray.follow(held, 0.15 * radius * f64::from(i))?;
        }
        let (action, _) = ring.gradient(held.ring())?;
        harmonic[0] += (action - frame.centre.action) * rgsafemath_core::cos_certified(angle);
        harmonic[1] += (action - frame.centre.action) * rgsafemath_core::sin_certified(angle);
    }
    Ok(rgsafemath_core::atan2_certified(harmonic[1], harmonic[0]))
}

/// Values of an even ring of `n` beads on the ring of `2 n`, by linear
/// interpolation. `width` values belong to a bead.
pub(crate) fn refine(values: &[f64], n: usize, width: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(2 * values.len());
    for j in 0..n {
        for other in [j.saturating_sub(1), (j + 1).min(n - 1)] {
            out.extend(
                (0..width).map(|a| 0.75 * values[j * width + a] + 0.25 * values[other * width + a]),
            );
        }
    }
    out
}

/// Changes with the bend that are those of `shape`, up to the bend `radius`.
#[cfg(test)]
pub(crate) fn held_bends(radius: f64, shape: impl Fn(f64) -> [f64; 2]) -> HeldBends {
    HeldBends {
        radius,
        squares: HeldBends::radii(1.0).map(|x| x * x).to_vec(),
        changes: HeldBends::radii(radius).map(shape).to_vec(),
        beads: vec![[0.0; 2]; HELD_BENDS],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::{masses, CbePes, CBE_TEST_LOCK};
    use crate::pes::PesDeriv;

    /// Three atoms with a spring between every two. The first is the one of
    /// `slope`, the derivative of its energy and the next one, by its stretch.
    struct Triangle {
        slope: fn(f64) -> [f64; 2],
        /// Largest error of a force.
        noise: f64,
        calls: u64,
    }

    const STIFFNESS: f64 = 0.3;
    const SIDE: f64 = 2.0;

    impl Triangle {
        /// Both atoms, their unit vector, the length and `slope` of each spring.
        fn springs(&self, x: &[f64]) -> [(usize, usize, [f64; 3], f64, [f64; 2]); 3] {
            [(0, 1), (0, 2), (1, 2)].map(|(i, j)| {
                let gap = [0, 1, 2].map(|k| x[3 * i + k] - x[3 * j + k]);
                let length = dot(&gap, &gap).sqrt();
                let u = length - SIDE;
                let slope = if j == 1 {
                    (self.slope)(u)
                } else {
                    [STIFFNESS * u, STIFFNESS]
                };
                (i, j, gap.map(|v| v / length), length, slope)
            })
        }
    }

    impl Pes for Triangle {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, _: u8) -> PesDeriv {
            let mut gradient = Vec::with_capacity(xs.len());
            for x in xs.chunks_exact(d) {
                let mut g = vec![0.0; d];
                for (i, j, unit, _, [first, _]) in self.springs(x) {
                    for k in 0..3 {
                        g[3 * i + k] += first * unit[k];
                        g[3 * j + k] -= first * unit[k];
                    }
                }
                for v in &mut g {
                    self.calls += 1;
                    *v += self.noise * (2.3 * (self.calls as f64).powi(2)).sin();
                }
                gradient.extend(g);
            }
            PesDeriv {
                energy: vec![0.0; n],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut out = vec![0.0; x.len()];
            for (i, j, unit, length, [first, second]) in self.springs(x) {
                let w = [0, 1, 2].map(|k| v[3 * i + k] - v[3 * j + k]);
                let along = dot(&unit, &w);
                for k in 0..3 {
                    let pull = second * along * unit[k] + first / length * (w[k] - along * unit[k]);
                    out[3 * i + k] += pull;
                    out[3 * j + k] -= pull;
                }
            }
            Ok(out)
        }
    }

    /// Stretch of the first spring at the end of a search that starts at `u`,
    /// and whether noise ended it.
    fn stretch_at_rest(surface: &mut Triangle, u: f64) -> Result<(f64, bool), SiError> {
        let side = SIDE + u;
        let x = [
            [0.0; 3],
            [side, 0.0, 0.0],
            [0.5 * side, (SIDE * SIDE - 0.25 * side * side).sqrt(), 0.0],
        ]
        .concat();
        let masses = [1837.0; 9];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let mut ring = Ring::new(surface, &system, 1000.0, 4);
        let start = x.repeat(4).iter().map(|v| v * ring.root[0]).collect();
        let y = ring.relax(start)?;
        let x = ring.cartesian(&y);
        let gap = [0, 1, 2].map(|k| x[k] - x[3 + k]);
        Ok((
            dot(&gap, &gap).sqrt() - SIDE,
            ring.before_last_step(&y).is_some(),
        ))
    }

    /// Six atoms, three on a line and a ring of three around it. Each part of the
    /// energy is `k u² / 2 + c u⁴` of the change `u` of a bond or of two.
    struct Umbrella {
        barrier: [f64; 2],
        along: f64,
        to_ring: f64,
        in_ring: f64,
        from_middle: f64,
        from_end: f64,
    }

    /// Two atoms and the sign of their distance in `u`.
    type Bond = (usize, usize, f64);

    impl Umbrella {
        fn parts(&self) -> [(f64, f64, &'static [Bond]); 14] {
            let [top, quartic] = self.barrier;
            [
                (top, quartic, &[(0, 1, 1.0), (1, 2, -1.0)]),
                (self.along, 0.0, &[(0, 1, 1.0), (1, 2, 1.0)]),
                (self.to_ring, 0.0, &[(2, 3, 1.0)]),
                (self.to_ring, 0.0, &[(2, 4, 1.0)]),
                (self.to_ring, 0.0, &[(2, 5, 1.0)]),
                (self.in_ring, 0.0, &[(3, 4, 1.0)]),
                (self.in_ring, 0.0, &[(4, 5, 1.0)]),
                (self.in_ring, 0.0, &[(3, 5, 1.0)]),
                (self.from_middle, 0.0, &[(1, 3, 1.0)]),
                (self.from_middle, 0.0, &[(1, 4, 1.0)]),
                (self.from_middle, 0.0, &[(1, 5, 1.0)]),
                (self.from_end, 0.0, &[(0, 3, 1.0)]),
                (self.from_end, 0.0, &[(0, 4, 1.0)]),
                (self.from_end, 0.0, &[(0, 5, 1.0)]),
            ]
        }

        /// One whose ring ends on another bend coordinate.
        fn ending() -> Self {
            Self {
                barrier: [-0.005_609_673_170_511_094, 0.000_619_523_686_452_418_5],
                along: 0.2 / 3.0,
                to_ring: 0.071_705_760_758_552_44,
                in_ring: 0.014_671_754_440_961_178,
                from_middle: 0.004_311_239_256_160_928,
                from_end: 0.000_133_431_850_206_083_6,
            }
        }

        /// One a little below its crossover, with its energies divided by `by`.
        fn below_crossover(by: f64) -> Self {
            Self {
                barrier: [-0.015_576_351_024_998_443, 0.000_835_973_160_778_984_6].map(|v| v / by),
                along: 0.2 / by,
                to_ring: 0.297_565_217_293_163_43 / by,
                in_ring: 0.058_737_366_921_863_89 / by,
                from_middle: 0.013_809_317_061_910_392 / by,
                from_end: 0.000_291_389_422_755_007_2 / by,
            }
        }

        /// The saddle, where every `u` is zero.
        fn saddle() -> Vec<f64> {
            let (s, c) = (2.0 * PI / 3.0).sin_cos();
            [
                [0.0, 0.0, -4.9],
                [0.0, 0.0, -2.5],
                [0.0, 0.0, 0.0],
                [1.95, 0.0, 0.5],
                [1.95 * c, 1.95 * s, 0.5],
                [1.95 * c, -1.95 * s, 0.5],
            ]
            .concat()
        }

        fn gap(x: &[f64], (i, j, _): Bond) -> [f64; 3] {
            [0, 1, 2].map(|a| x[3 * i + a] - x[3 * j + a])
        }

        /// The gradient of each part's `u`, and the product of its Hessian with
        /// `v`, for a part with the first two derivatives `slope`.
        fn along(&self, x: &[f64], v: &[f64], mut add: impl FnMut(f64, [f64; 2], &[f64], &[f64])) {
            let saddle = Self::saddle();
            for (k, c, bonds) in self.parts() {
                let (mut u, mut du, mut turned) = (0.0, vec![0.0; 18], vec![0.0; 18]);
                for &bond in bonds {
                    let (i, j, sign) = bond;
                    let (gap, rest) = (Self::gap(x, bond), Self::gap(&saddle, bond));
                    let w = Self::gap(v, bond);
                    let length = dot(&gap, &gap).sqrt();
                    let unit = gap.map(|g| g / length);
                    let along = dot(&unit, &w);
                    u += sign * (length - dot(&rest, &rest).sqrt());
                    for a in 0..3 {
                        let across = sign * (w[a] - along * unit[a]) / length;
                        du[3 * i + a] += sign * unit[a];
                        du[3 * j + a] -= sign * unit[a];
                        turned[3 * i + a] += across;
                        turned[3 * j + a] -= across;
                    }
                }
                let slope = [k * u + 4.0 * c * u.powi(3), k + 12.0 * c * u * u];
                add(0.5 * k * u * u + c * u.powi(4), slope, &du, &turned);
            }
        }
    }

    impl Pes for Umbrella {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let (mut energy, mut gradient) = (Vec::new(), Vec::new());
            for x in xs.chunks_exact(d) {
                let (mut e, mut g) = (0.0, vec![0.0; d]);
                self.along(x, &vec![0.0; d], |part, [first, _], du, _| {
                    e += part;
                    g.iter_mut().zip(du).for_each(|(g, du)| *g += first * du);
                });
                energy.push(e);
                gradient.extend(g);
            }
            PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut out = vec![0.0; x.len()];
            self.along(x, v, |_, [first, second], du, turned| {
                let along = second * dot(du, v);
                for (out, (du, turned)) in out.iter_mut().zip(du.iter().zip(turned)) {
                    *out += along * du + first * turned;
                }
            });
            Ok(out)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The ring goes on along the bend itself, and ends on one of the two other
    /// coordinates, or on both at the smallest mass. Rounding decides which of them
    /// comes first. The integral changes smoothly with the masses.
    #[test]
    fn a_ring_that_ends_on_another_bend_coordinate_keeps_the_integral() {
        for (by, expected) in [(0.85, 0.1664), (0.9, 0.1559), (1.0, 0.1368), (1.1, 0.1314)] {
            let masses: Vec<f64> = [
                24.899_474, 3.682_443, 6.244_021, 4.846_192, 4.846_192, 4.846_192,
            ]
            .iter()
            .flat_map(|mass| [by * mass * 1_822.888_486; 3])
            .collect();
            let x_ts = Umbrella::saddle();
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts: 0.0,
                molecule: true,
                periodic: false,
            };
            let settings = BendSettings::default();
            let rate =
                bend_integrated_rate(&mut Umbrella::ending(), &system, 65.178_273, &settings);
            let rate = rate.unwrap_or_else(|error| panic!("{by}: {error}"));
            let place = format!("{by}: {} {:?}", rate.log_kappa, rate.bar);
            assert!((rate.log_kappa - expected).abs() < 1e-3, "{place}");
            assert!(rate.bar.total() < 0.012, "{place}");
            assert!(rate.bar.cut < 1e-3, "{place}");
        }
    }

    /// [`Umbrella`] with `jump` added to the energy where one of the three atoms has
    /// come closer to the far end than at the saddle by more than 0.4 bohr.
    struct SteppedUmbrella {
        jump: f64,
    }

    impl Pes for SteppedUmbrella {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let saddle = Umbrella::saddle();
            let length = |x: &[f64], k: usize| {
                let gap = Umbrella::gap(x, (0, k, 1.0));
                dot(&gap, &gap).sqrt()
            };
            let mut out = Umbrella::ending().evaluate(xs, n, d, deriv);
            for (energy, x) in out.energy.iter_mut().zip(xs.chunks_exact(d)) {
                if (3..6).any(|k| length(x, k) < length(&saddle, k) - 0.4) {
                    *energy += self.jump;
                }
            }
            out
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Umbrella::ending().product(x, v)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_jump_of_the_energy_at_some_bend_is_in_the_bar() {
        let masses: Vec<f64> = [
            24.899_474, 3.682_443, 6.244_021, 4.846_192, 4.846_192, 4.846_192,
        ]
        .iter()
        .flat_map(|mass| [mass * 1_822.888_486; 3])
        .collect();
        let x_ts = Umbrella::saddle();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let rate = |jump: f64| {
            let settings = BendSettings::default();
            bend_integrated_rate(
                &mut SteppedUmbrella { jump },
                &system,
                65.178_273,
                &settings,
            )
        };
        let smooth = rate(0.0).expect("smooth rate");
        assert!(
            smooth.bar.energies < 0.2 * smooth.bar.total(),
            "{:?}",
            smooth.bar
        );
        for jump in [4e-5, -4e-5] {
            let jumped = rate(jump).expect("rate");
            assert_eq!(jumped.gaussian.log_kappa, smooth.gaussian.log_kappa);
            let miss = (jumped.log_kappa - smooth.log_kappa).abs();
            let rest = jumped.bar.total() - jumped.bar.energies;
            assert!(
                miss > 1.5 * rest && miss < jumped.bar.total(),
                "{miss} {:?}",
                jumped.bar
            );
        }
        let reason = rate(-1e-3).expect_err("a rate over a jump").to_string();
        assert!(reason.contains("do not fit its gradients"), "{reason}");
    }

    /// With heavier masses and energies as much lower, the straight orbit is the
    /// same and its residual smaller. The first step below the crossover still has
    /// to end on the branch.
    #[test]
    fn heavier_masses_leave_the_straight_orbit_as_it_is() {
        let found = [1.0, 10.0].map(|by| {
            let masses: Vec<f64> = [
                3.092_513, 1.137_749, 3.021_390, 2.155_711, 2.155_711, 2.155_711,
            ]
            .iter()
            .flat_map(|mass| [by * mass * 1_822.888_486; 3])
            .collect();
            let x_ts = Umbrella::saddle();
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts: 0.0,
                molecule: true,
                periodic: false,
            };
            let beta = by / (crate::units::KB_HARTREE * 232.410_741_582_928_58);
            let straight = Straight::solve(&mut Umbrella::below_crossover(by), &system, beta);
            let straight = straight.unwrap_or_else(|error| panic!("{by}: {error}"));
            straight.rate.map(|rate| rate.log_kappa)
        });
        match found {
            [Ok(light), Ok(heavy)] => assert!((light - heavy).abs() < 1e-5, "{light} {heavy}"),
            [Err(light), Err(heavy)] => assert_eq!(light, heavy),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_path_at_rest_or_run_backwards_is_another_one() {
        let slope = |u: f64| [STIFFNESS * u, STIFFNESS];
        let mut surface = Triangle {
            slope,
            noise: 0.0,
            calls: 0,
        };
        let masses = [1837.0; 9];
        let x_ts = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.7, 0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let ring = Ring::new(&mut surface, &system, 1000.0, 4);
        // Four beads along the first bond, and an offset that all of them share.
        let path = |size: f64, aside: f64| -> Vec<f64> {
            let beads = [1.0, 0.4, -0.4, -1.0].map(|at| {
                let mut x = x_ts;
                x[0] += size * at;
                x[7] += aside;
                x.map(|x| x * ring.root[0])
            });
            beads.concat()
        };
        let from = path(0.5, 0.0);
        for (size, aside, jumped) in [
            (0.5, 0.3, false),
            (0.4, 0.0, false),
            (0.2, 0.0, true),
            (0.0, 0.0, true),
            (-0.5, 0.0, true),
        ] {
            assert_eq!(ring.has_jumped(&from, &path(size, aside)), jumped, "{size}");
        }
    }

    #[test]
    fn a_ring_that_still_moves_slowly_is_not_at_rest() {
        // Every Newton step takes a third of what is left of `u`. The force is
        // above rounding down to 1e-9 bohr.
        let flat = |u: f64| [1e11 * u.powi(3), 3e11 * u * u];
        // The steps have one length, 2e-6 bohr, until `u` is that small.
        let stalled = |u: f64| {
            let rise = (u / 2e-6).exp();
            [STIFFNESS * 2e-6 * (rise - 1.0), STIFFNESS * rise]
        };
        for (slope, start) in [(flat as fn(f64) -> [f64; 2], 1e-4), (stalled, 2.4e-5)] {
            let mut surface = Triangle {
                slope,
                noise: 0.0,
                calls: 0,
            };
            let (left, noisy) = stretch_at_rest(&mut surface, start).expect("a ring at rest");
            assert!(left.abs() < 5e-9 && !noisy, "{start} {left:e} {noisy}");
        }
    }

    #[test]
    fn steps_that_shrink_do_not_end_in_noise() {
        for ratio in [-0.45_f64, -0.3, 0.3, 0.9, 1.0] {
            let mut steps = Steps::default();
            for k in 0..12 {
                let step = 5e-6 * ratio.powi(k);
                assert!(
                    !steps.end_in_noise(vec![step], step.abs(), true),
                    "{ratio} {k}"
                );
            }
        }
    }

    #[test]
    fn a_new_factor_that_corrects_an_old_one_is_no_noise() {
        let mut steps = Steps::default();
        for (step, fresh) in [(4e-3, false), (1.5e-3, false), (-5e-3, true)] {
            assert!(!steps.end_in_noise(vec![step], step.abs(), fresh), "{step}");
        }
        // The next step of a new factor is as long again: that is noise.
        assert!(steps.end_in_noise(vec![4e-3], 4e-3, true));
    }

    #[test]
    fn noise_in_the_forces_ends_the_search_for_a_ring() {
        let slope = |u: f64| [STIFFNESS * u, STIFFNESS];
        for noise in [1e-9, 1e-7, 1e-4] {
            let mut surface = Triangle {
                slope,
                noise,
                calls: 0,
            };
            let (left, noisy) = stretch_at_rest(&mut surface, 0.01).expect("a ring at rest");
            assert!(left.abs() < 20.0 * noise && noisy, "{noise:e} {left:e}");
        }
        // The ring is not known to 0.01 bohr.
        let mut surface = Triangle {
            slope,
            noise: 0.1,
            calls: 0,
        };
        assert!(stretch_at_rest(&mut surface, 0.01).is_err());
    }

    /// Force and curvature of a first spring that makes the triangle a saddle.
    const UNSTABLE: fn(f64) -> [f64; 2] = |u| [-0.1 * u, -0.1];

    /// The noise that each of two weights counts, of the ring of a noisy search
    /// or of one that was found before it without noise. The noisy search has the
    /// first spring of `last`.
    fn noise_of_two_weights(of_the_noisy_ring: bool, last: fn(f64) -> [f64; 2]) -> [f64; 2] {
        let x = [
            [0.0; 3],
            [SIDE, 0.0, 0.0],
            [0.5 * SIDE, 0.75_f64.sqrt() * SIDE, 0.0],
        ]
        .concat();
        let masses = [1837.0; 9];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let mut surface = Triangle {
            slope: UNSTABLE,
            noise: 0.0,
            calls: 0,
        };
        let mut ring = Ring::new(&mut surface, &system, 1000.0, 1);
        let start: Vec<f64> = x.iter().zip(&ring.root).map(|(x, r)| x * r).collect();
        let quiet = ring.relax(start.clone()).expect("a saddle");
        let block = ring.blocks(&quiet).expect("block").remove(0);
        let (_, vectors) = linalg::eigh(&block, 9).expect("modes");
        // The two vibrations above the rigid motions.
        let plane: Vec<f64> = vectors
            .chunks_exact(9)
            .flat_map(|row| row[7..].iter().copied())
            .collect();
        let frame = ring.frame(quiet.clone(), plane).expect("frame");

        ring.surface().noise = 1e-7;
        ring.surface().slope = last;
        let noisy = ring.relax(start).expect("a ring at rest");
        let y = if of_the_noisy_ring { noisy } else { quiet };
        [true, false].map(|held| {
            ring.noise = 0.0;
            ring.weight(&y, &frame, held).expect("weight");
            ring.noise
        })
    }

    #[test]
    fn the_last_step_of_a_noisy_search_counts_in_every_weight_of_its_ring() {
        let noise = noise_of_two_weights(true, UNSTABLE);
        assert!(noise.iter().all(|noise| *noise > 1e-12), "{noise:?}");
    }

    #[test]
    fn the_last_step_of_a_noisy_search_does_not_count_for_another_ring() {
        assert_eq!(noise_of_two_weights(false, UNSTABLE), [0.0; 2]);
    }

    #[test]
    fn a_minimum_that_ends_the_integral_adds_no_noise() {
        assert_eq!(noise_of_two_weights(true, |u| [0.1 * u, 0.1]), [0.0; 2]);
    }

    #[test]
    fn refining_a_straight_line_keeps_it() {
        let coarse: Vec<f64> = (0..8).map(|j| j as f64 + 0.5).collect();
        let fine = refine(&coarse, 8, 1);
        assert_eq!(fine.len(), 16);
        for (j, value) in fine.iter().enumerate().take(15).skip(1) {
            assert!((value - (j as f64 + 0.5) / 2.0).abs() < 1e-14, "{j}");
        }
    }

    /// Logarithm of `∫_from^∞ exp(f)`, for an `f` that is negligible 2 further.
    fn log_integral(f: impl Fn(f64) -> f64, from: f64) -> f64 {
        let h = 1e-4;
        let sum: f64 = (0..20_000)
            .map(|i| f(from + h * (f64::from(i) + 0.5)).exp())
            .sum();
        (h * sum).ln()
    }

    /// `r exp(-r⁸)`, flat and then steep like the integrand at low temperature.
    #[test]
    fn the_integral_ends_where_a_steep_integrand_has_fallen() {
        let log = |r: f64| r.ln() - r.powi(8);
        let top = log(0.125_f64.powf(0.125));
        for unit in [0.01, 0.3, 0.45, 0.8] {
            let end = end_of((), unit, 10.0, f64::INFINITY, |(), r| Ok(((), log(r))))
                .expect("the integrand ends");
            let fall = top - log(end.radius);
            assert!((8.9..=11.1).contains(&fall), "{unit}: {fall}");
            let excess = end.beyond - log_integral(log, end.radius);
            assert!((0.0..10.0_f64.ln()).contains(&excess), "{unit}: {excess}");
        }
        assert!(end_of((), 0.3, 10.0, f64::INFINITY, |(), r| Ok(((), r.ln()))).is_err());
    }

    /// A ring that ends before the integrand has fallen: the bar holds what is left,
    /// also with a last rise where the ring ends.
    #[test]
    fn the_rest_beyond_the_end_of_a_ring_is_bounded() {
        for (last, wall) in [(1.45, 0.3), (1.2, 0.3), (1.0, 3.0)] {
            let log = |r: f64| r.ln() - wall * r.powi(8);
            let edge = |r: f64| log(r) - 0.25 * (1.0 - r / last).ln();
            let end = within_reach(|reach| {
                end_of((), 0.2, 30.0, reach, |(), r| {
                    if r < last {
                        return Ok(((), log(r)));
                    }
                    Err(Stop::Lost {
                        at: r,
                        error: SiError::runtime("no ring"),
                    })
                })
            })
            .expect("an end");
            assert!(end.radius < last && end.radius > 0.8 * last, "{end:?}");
            let steps = 100_000;
            let step = (last - end.radius) / f64::from(steps);
            let rest: f64 = (0..steps)
                .map(|i| step * edge(end.radius + step * (f64::from(i) + 0.5)).exp())
                .sum();
            assert!(end.beyond > rest.ln(), "{last} {wall}: {end:?} {rest}");
        }
    }

    /// The integrand can fall more slowly once the orbit has shrunk to a small one.
    #[test]
    fn the_slower_fall_at_the_end_of_a_ring_bounds_the_rest() {
        let end = |fall: f64| {
            let log = move |r: f64| -20.0 * r.min(0.5) - fall * (r - 0.5).max(0.0);
            end_of((), 0.1, 30.0, 2.0, |(), r| Ok(((), log(r)))).map(|end| (end, log(2.0)))
        };
        let (found, here) = end(5.0).expect("an end");
        assert_eq!(found.radius, 2.0);
        assert!(
            (found.beyond - here - (2.0_f64 / 5.0).ln()).abs() < 1e-9,
            "{found:?}"
        );
        let error = SiError::from(end(0.0).expect_err("no fall")).to_string();
        assert!(error.contains("does not fall"), "{error}");
    }

    /// The bar can't hold a large rest, and a flat integrand gives no bound.
    #[test]
    fn a_ring_that_ends_too_early_leaves_the_integral_refused() {
        let lost = |at: f64| Stop::Lost {
            at,
            error: SiError::runtime("no ring"),
        };
        let found = |last: f64, log: fn(f64) -> f64| {
            within_reach(|reach| {
                let end = end_of((), 0.05, 10.0, reach, |(), r| {
                    if r < last {
                        Ok(((), log(r)))
                    } else {
                        Err(lost(r))
                    }
                })
                .map_err(Stop::begun)?;
                Ok(end.require_small(0.0)?)
            })
        };
        for (last, log) in [
            (0.9, (|r| r.ln() - r * r) as fn(f64) -> f64),
            (2.0, |r| r.ln()),
        ] {
            let error = found(last, log).expect_err("too much is left").to_string();
            assert!(error.starts_with(UNFINISHED), "{error}");
        }
        let error = within_reach(|_| Err::<(), _>(lost(0.0))).expect_err("no ring at all");
        assert!(error.to_string().contains("no ring"), "{error}");
    }

    /// Without a fall there is no tail estimate, and the other ray must not hide that.
    #[test]
    fn an_integrand_that_rises_again_at_its_end_is_refused() {
        let log = |r: f64| match r {
            r if r < 2.0 => 0.0,
            r if r < 3.0 => -9.8,
            r if r < 3.5 => -9.2,
            _ => -50.0,
        };
        let error =
            end_of((), 1.0, 10.0, f64::INFINITY, |(), r| Ok(((), log(r)))).expect_err("no tail");
        let error = SiError::from(error);
        assert!(error.to_string().contains("rises again"), "{error}");
    }

    /// `ln F` of the orbit at `β/β_c` times `faster`, for a barrier with `A = 9`.
    fn ln_factor(ratio: f64, faster: f64) -> f64 {
        let own = ratio * faster;
        9.0 * (own - 1.0).powi(2) / own + 0.5 * (4.0 * PI * 9.0 / own).ln()
    }

    /// The bend has a mean only while its energy grows faster than the rate does by the
    /// barrier that the bend makes thinner. The curvature of the integrand at the straight
    /// path does not decide that.
    #[test]
    fn the_bend_has_no_mean_once_the_barrier_thins_too_fast() {
        let end = |ln_faster: &dyn Fn(f64) -> f64| {
            let ln = |r: f64| {
                let energy = 0.5 * r * r;
                r.ln() - energy + ln_factor(1.36, ln_faster(energy).exp()) - ln_factor(1.36, 1.0)
            };
            end_of((), 0.1, REST_FALL, f64::INFINITY, |(), r| Ok(((), ln(r)))).map(|end| end.radius)
        };
        // `ω²` or `ln ω` in proportion to the energy, by `s = d ln ω / d(βV)` at the saddle.
        let square = |s: f64| move |energy: f64| 0.5 * (2.0 * s * energy).ln_1p();
        let exponential = |s: f64| move |energy: f64| s * energy;
        let harmonic = end(&square(0.0)).expect("a harmonic bend");
        let soft = end(&square(0.2)).expect("a bend that the barrier makes softer");
        assert!(soft > 1.5 * harmonic, "{soft} {harmonic}");
        end(&exponential(0.03)).expect("a barrier that thins slowly");
        let error = SiError::from(end(&exponential(0.15)).expect_err("no mean"));
        assert!(error.to_string().contains("does not confine"), "{error}");
        // Here the curvature at the straight path is negative and the mean exists.
        let bounded = |energy: f64| 0.5 * (0.6 * energy / (1.0 + energy)).ln_1p();
        let slope = 9.0 * (1.36_f64.powi(2) - 1.0) / 1.36 * 0.3;
        assert!(slope > 1.0, "{slope}");
        end(&bounded).expect("a barrier that stops to thin");
    }

    #[test]
    fn the_shape_of_a_bent_orbit_is_a_polynomial_up_to_the_largest_bend() {
        let shape = |r: f64| {
            let u = r * r;
            [0.3 * u - 0.05 * u.powi(3), -u + 0.2 * u.powi(5)]
        };
        let held = held_bends(1.3, shape);
        let close = |found: [f64; 2], wanted: [f64; 2]| {
            let far = (found.iter().zip(wanted)).any(|(a, b)| (a - b).abs() > 1.0e-12);
            assert!(!far, "{found:?} {wanted:?}");
        };
        close(held.at(0.0), [0.0; 2]);
        for r in [0.1, 0.77, 1.25] {
            close(held.at(r), shape(r));
        }
        close(held.at(4.0), shape(1.3));
    }

    /// The determinant of a ring of `2N` beads, mode by mode, for a stable and an
    /// unstable mode. Many beads give the quantum fluctuations themselves.
    #[test]
    fn a_molecule_at_rest_has_the_fluctuations_of_its_ring() {
        let half = 0.9;
        for curvature in [2.3, -1.7_f64] {
            let square = curvature * half * half;
            for beads in [16_usize, 32] {
                let sum: f64 = (1..beads)
                    .map(|k| beads as f64 * (PI * k as f64 / beads as f64).sin())
                    .map(|step| (square / (step * step)).ln_1p())
                    .sum();
                let found = ln_quantum(&[curvature], half, Some(beads)).expect("stable");
                let ends = 0.5 * (square / (beads * beads) as f64).ln_1p();
                assert!(
                    (found + 0.5 * sum).abs() < 2.0 * ends.abs() + 1.0e-12,
                    "{found} {sum}"
                );
            }
            let at = |beads| ln_quantum(&[curvature], half, beads).expect("stable");
            let [coarse, fine] = [16, 32].map(|beads| at(Some(beads)) - at(None));
            assert!((coarse / fine - 4.0).abs() < 0.05, "{coarse} {fine}");
        }
        let turned = ln_quantum(&[-30.0], half, None).map(|_| ());
        assert!(turned.is_err(), "a mode that turns by more than π");
    }

    /// Each bent molecule has the imaginary time that is as far from its own crossover.
    #[test]
    fn the_pace_shortens_the_time_with_the_barrier() {
        let shape = |r: f64| 0.4 * r * r - 0.1 * r.powi(4);
        let ln_faster = HeldBends::radii(1.3).map(shape);
        let pace = Pace {
            beta: 50.0,
            ln_faster: &ln_faster,
            radius: 2.6,
        };
        assert_eq!(pace.beta_at(0.0), 50.0);
        for r in [0.3, 1.1, 2.6] {
            let expected = 50.0 * (-shape(0.5 * r)).exp();
            assert!((pace.beta_at(r) - expected).abs() < 1.0e-10, "{r}");
        }
        assert_eq!(pace.beta_at(3.0), pace.beta_at(2.6));
    }

    /// The shape without one bend and the one of the finer ring give the error of the
    /// integral over the bend. A smooth shape has none.
    #[test]
    fn a_rough_bend_and_a_coarse_ring_move_the_shape() {
        let smooth = held_bends(1.3, |r| [0.3 * r * r - 0.05 * r.powi(6), -r * r]);
        let mut rough = smooth.clone();
        rough.changes[1][0] += 0.1;
        let bend = HeldBends::radii(1.3)[1];
        for left_out in 0..HELD_BENDS - 1 {
            let change = |held: &HeldBends, r: f64| held.without(left_out).at(r)[0] - held.at(r)[0];
            for r in [0.4, bend, 1.2, 1.5] {
                assert!(change(&smooth, r).abs() < 1.0e-12);
            }
            if left_out == 1 {
                assert!((change(&rough, bend) + 0.1).abs() < 1.0e-12);
            }
        }
        let mut coarse = smooth.clone();
        coarse.beads = vec![[0.02, -0.03]; HELD_BENDS];
        let (own, limit) = (coarse.on_beads().at(1.3), coarse.at(1.3));
        assert!((limit[0] - own[0] - 0.02).abs() < 1.0e-12, "{own:?}");
        assert!((limit[1] - own[1] + 0.03).abs() < 1.0e-12, "{own:?}");
    }

    /// Few points on a rough integrand give two orders that differ.
    #[test]
    fn a_rough_integrand_over_the_bend_has_an_error() {
        let node = |rule: usize, bend: f64, weight: f64| RestNode {
            weight,
            rule,
            ln_density: 0.0,
            bend,
            faster: 1.0,
        };
        let rest = RestIntegral {
            nodes: vec![node(0, 0.5, 1.0), node(1, 0.3, 0.5), node(1, 0.7, 0.5)],
            harmonic: 1.0,
            beyond: 0.01,
            noise: 0.0,
            energies: 0.0,
        };
        let error = |factor: &dyn Fn(f64) -> f64| {
            let mean = rest.ln_mean(|bend, _| Ok(factor(bend)));
            mean.expect("a mean").1
        };
        assert!((error(&|_| 0.0) - 0.01).abs() < 1.0e-12);
        assert!(error(&|bend| 0.4 * (20.0 * bend).sin()) > 0.2);
        let noisy = RestIntegral {
            noise: 0.1,
            energies: 0.02,
            ..rest
        };
        let (_, error) = noisy.ln_mean(|_, _| Ok(0.0)).expect("a mean");
        assert!((error - 0.23).abs() < 1.0e-12, "{error}");
    }

    /// In the harmonic limit the mean over the bend of what the barrier frequency
    /// changes is the softer curvature of the bend on the orbit.
    #[test]
    fn the_mean_over_a_harmonic_bend_is_that_of_its_softer_curvature() {
        let rest = |rule: usize| {
            let n = 4000;
            let width = 40.0 / n as f64;
            (0..n).map(move |i| {
                let energy = width * (i as f64 + 0.5);
                RestNode {
                    weight: width,
                    rule,
                    ln_density: -energy,
                    bend: energy.sqrt(),
                    faster: (0.02 * energy).exp(),
                }
            })
        };
        let rest = RestIntegral {
            nodes: rest(0).chain(rest(1)).collect(),
            harmonic: 1.0,
            beyond: 0.0,
            noise: 0.0,
            energies: 0.0,
        };
        for slope in [-8.0, 0.0, 8.0_f64] {
            let (mean, error) = rest
                .ln_mean(|_, faster| Ok(1.7 + slope * faster.ln()))
                .expect("a mean");
            let left = 1.0 - 0.02 * slope;
            assert!((mean - 1.7 + left.ln()).abs() < 1.0e-4, "{mean} {left}");
            assert!(error < 1.0e-12, "{error}");
        }
    }

    /// Neither ray may be cut off early, in either order.
    #[test]
    fn the_slower_ray_sets_the_end() {
        let ray = |wall: f64| move |r: f64| r.ln() - wall * r.powi(8);
        let ends = [3.0, 0.3].map(|wall| {
            let log = ray(wall);
            end_of((), 0.2, 10.0, f64::INFINITY, |(), r| Ok(((), log(r))))
                .expect("the integrand ends")
        });
        assert!(ends[0].radius < 0.8 * ends[1].radius);
        for end in [ends[0].slower(ends[1]), ends[1].slower(ends[0])] {
            assert_eq!(end.radius, ends[1].radius);
            for wall in [3.0, 0.3] {
                assert!(end.beyond >= log_integral(ray(wall), end.radius), "{wall}");
            }
        }
    }

    #[test]
    fn the_orthogonal_factor_undoes_a_rotation_or_a_reflection() {
        for reflect in [1.0, -1.0] {
            let (s, c) = 0.7_f64.sin_cos();
            let turned = [2.0 * c, -2.0 * s * reflect, 2.0 * s, 2.0 * c * reflect];
            let q = polar(&turned);
            for (got, want) in q.iter().zip(turned) {
                assert!((got - want / 2.0).abs() < 1e-14);
            }
        }
    }

    /// A surface of which only the forces are used. A product is a central difference of four of
    /// them, as with an rgpot engine.
    struct Differenced(CbePes);

    impl Pes for Differenced {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.0.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let step = 5.0e-3 / dot(v, v).sqrt();
            let mut out = vec![0.0; x.len()];
            for (at, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + at * step * v).collect();
                let gradient = self
                    .evaluate(&moved, 1, x.len(), 1)
                    .gradient
                    .expect("gradient");
                for (out, g) in out.iter_mut().zip(gradient) {
                    *out += weight * g / (12.0 * step);
                }
            }
            Ok(out)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Modes without a border or a coupling, one for each value.
    fn uncoupled(values: &[f64]) -> Sector {
        Sector {
            m: values.len(),
            d: 1,
            diag: values.iter().map(|v| vec![*v]).collect(),
            off: vec![0.0; values.len() - 1],
            border: Vec::new(),
            k: 0,
        }
    }

    /// Row numbers that hold the plane, and its eigenvalue.
    fn bend_rows(values: &[f64]) -> Result<(f64, Vec<usize>), SiError> {
        // Without masses there is no translation.
        let (value, plane) = bend_of(&uncoupled(values), &[0.0])?;
        let rows = plane
            .chunks_exact(2)
            .enumerate()
            .filter(|(_, row)| dot(row, row) > 0.5)
            .map(|(i, _)| i)
            .collect();
        Ok((value, rows))
    }

    #[test]
    fn two_translations_beside_a_third_that_has_not_converged_are_no_bend() {
        let d = 15;
        let root: Vec<f64> = (0..d).map(|a| 1.0 + (a / 3) as f64).collect();
        let mut columns = vec![0.0; d * d];
        for a in 0..d {
            columns[a * d + a % 3] = root[a];
            if a >= 3 {
                columns[a * d + a] = 1.0;
            }
        }
        let modes = orthonormal(&columns, d).expect("modes");
        let bend = |bend: [f64; 2]| {
            let mut values: Vec<f64> = (0..d).map(|i| 12.0 + i as f64).collect();
            values[..6].copy_from_slice(&[3.0, 3.0, 3.3, bend[0], bend[1], -1.0]);
            let scaled: Vec<f64> = (modes.iter().enumerate())
                .map(|(at, v)| v * values[at % d])
                .collect();
            let block: Vec<f64> = (0..d * d)
                .map(|at| dot(&scaled[at / d * d..][..d], &modes[at % d * d..][..d]))
                .collect();
            let sector = Sector {
                m: 1,
                d,
                diag: vec![block],
                off: Vec::new(),
                border: Vec::new(),
                k: 0,
            };
            bend_of(&sector, &root)
        };
        let (value, _) = bend([5.0, 5.0]).expect("the bend above them");
        assert!((value - 5.0).abs() < 1.0e-6, "{value}");
        let refusal = bend([5.0, 5.4]).expect_err("no pair").to_string();
        assert!(refusal.contains("no doubly degenerate"), "{refusal}");
    }

    #[test]
    fn the_bend_is_the_lowest_pair_and_not_the_one_nearest_zero() {
        // Unstable motion, bend, another pair, and the rest.
        let split = [-7.0, -2.2, -2.2, 1.7, 1.7, 5.0, 9.0, 11.0, 14.0];
        let (value, rows) = bend_rows(&split).expect("bend");
        assert!((value + 2.2).abs() < 1e-9, "{value}");
        assert_eq!(rows, [1, 2]);

        let warm = [-7.0, 1.2, 1.2, 1.7, 1.7, 5.0, 9.0, 11.0, 14.0];
        let (value, rows) = bend_rows(&warm).expect("bend");
        assert!((value - 1.2).abs() < 1e-9, "{value}");
        assert_eq!(rows, [1, 2]);
    }

    /// The curvatures of a rotor with an atom at 150 K: a level of four equal modes,
    /// two vibrations of the rotor below the bend, and one pair above it.
    #[test]
    fn every_pair_up_to_three_times_the_lowest_can_be_the_bend() {
        let level = [8.9; 4];
        let values: Vec<f64> = [-12.3]
            .into_iter()
            .chain(level)
            .chain([
                9.2, 9.2, 9.6, 14.0, 14.0, 14.6, 14.6, 22.9, 22.9, 34.8, 34.8,
            ])
            .chain((0..20).map(|i| 40.0 + f64::from(i * i)))
            .collect();
        let found = |sector: &Sector| -> Vec<f64> {
            let pairs = bends_of(sector, &[0.0]).expect("pairs");
            pairs
                .iter()
                .map(|(value, _)| (10.0 * value).round() / 10.0)
                .collect()
        };
        assert_eq!(found(&uncoupled(&values)), [9.2, 14.0, 14.6, 22.9]);
        // More than 48 modes lie below the last pair.
        let crowded: Vec<f64> = [-12.3, 9.2, 9.2]
            .into_iter()
            .chain((0..60).map(|i| 10.0 + 0.2 * f64::from(i)))
            .chain([23.1, 23.1])
            .chain((0..20).map(|i| 40.0 + f64::from(i * i)))
            .collect();
        assert_eq!(found(&uncoupled(&crowded)), [9.2, 23.1]);
        assert_eq!(
            block_up_to(&uncoupled(&crowded), 27.6).expect("a block"),
            69
        );
        assert_eq!(block_up_to(&uncoupled(&values), 1.0).expect("a block"), 24);
        // One mode lies exactly at twice the limit.
        assert_eq!(block_up_to(&uncoupled(&crowded), 9.0).expect("a block"), 44);
        // A pair past its split is the bend.
        let split = [-7.0, -2.2, -2.2, 1.7, 1.7, 5.0, 9.0, 11.0, 14.0];
        assert_eq!(found(&uncoupled(&split)), [-2.2]);
    }

    #[test]
    fn a_pair_is_found_again_on_a_ring_of_other_beads() {
        let pair = |beads: usize, atom: usize| {
            let mut plane = vec![0.0; beads * 6 * 2];
            for j in 0..beads {
                let along = 1.0 + (PI * (j as f64 + 0.5) / beads as f64).cos();
                for column in 0..2 {
                    plane[(j * 6 + 3 * atom + column) * 2 + column] = along;
                }
            }
            Pair {
                beads,
                plane: orthonormal(&plane, 2).expect("plane"),
            }
        };
        assert!(pair(16, 0).is(&pair(64, 0)));
        assert!(pair(64, 0).is(&pair(16, 0)));
        assert!(!pair(16, 0).is(&pair(64, 1)));
        assert!(!Pair::default().is(&pair(16, 0)));
    }

    /// The largest integral counts, a refused one has no size, and the pairs beside it
    /// are added up.
    #[test]
    fn the_integral_runs_over_the_pair_that_moves_the_rate_most() {
        let unstable = || SiError::index(1, 3);
        let run = |estimates: &[Option<f64>], integrals: &[Option<f64>]| {
            let candidates: Vec<Candidate> = (estimates.iter().enumerate())
                .map(|(i, shift)| Candidate {
                    pair: Pair {
                        beads: i,
                        plane: Vec::new(),
                    },
                    eigenvalue: 1.0e-5,
                    shift: shift.map(|shift| (shift, 0.0)).ok_or_else(unstable),
                })
                .collect();
            let mut made = Vec::new();
            let found = softest_of(candidates, |pair| {
                made.push(pair.beads);
                let shift = integrals[pair.beads].ok_or_else(|| SiError::runtime("no end"))?;
                Ok(((shift, 0.001), shift))
            });
            (
                made,
                found.map(|(shift, others)| (shift, others.expect("others"))),
            )
        };
        // Only one is close to the largest estimate.
        let (made, found) = run(
            &[Some(0.01), Some(1.0), Some(-0.4)],
            &[None, Some(1.2), None],
        );
        let (shift, others) = found.expect("an integral");
        assert_eq!((made, shift), (vec![1], 1.2));
        assert!((others.shift - 0.41).abs() < 1.0e-12, "{others:?}");
        assert_eq!(others.refusal, None);
        // Of two close ones the larger integral counts, whatever the estimates say.
        let (made, found) = run(&[Some(0.9), Some(-0.8)], &[Some(0.6), Some(-1.0)]);
        let (shift, others) = found.expect("an integral");
        assert_eq!((made, shift), (vec![0, 1], -1.0));
        assert!((others.shift - 0.601).abs() < 1.0e-12, "{others:?}");
        // The error of an estimate can hide which one is the largest.
        for (error, second, expected) in [(0.0, 1.8, vec![1]), (3.0, 0.6, vec![0, 1])] {
            let candidates = [(0.5, 0.3), (1.8, error)].into_iter().enumerate();
            let candidates = candidates.map(|(beads, shift)| Candidate {
                pair: Pair {
                    beads,
                    plane: Vec::new(),
                },
                eigenvalue: 1.0e-5,
                shift: Ok(shift),
            });
            let mut made = Vec::new();
            let found = softest_of(candidates.collect(), |pair| {
                made.push(pair.beads);
                Ok((([0.9, second][pair.beads], 0.01), pair.beads))
            });
            assert_eq!(found.expect("an integral").0, expected[0]);
            assert_eq!(made, expected);
        }
        // Without the integral of the largest the others decide what is close.
        let (made, found) = run(&[Some(0.1), Some(3.0), None], &[Some(0.2), None, None]);
        let (shift, others) = found.expect("an integral");
        assert_eq!((made, shift, others.shift), (vec![1, 0], 0.2, 0.0));
        let refusal = others.refusal.expect("two refusals");
        assert!(refusal.contains("694 cm-1: no end"), "{refusal}");
        assert!(refusal.contains("694 cm-1: Morse index 3"), "{refusal}");
        // An estimate that stopped for another reason says nothing about the integral.
        for (lost, expected) in [
            (SiError::runtime("lost"), vec![0, 1]),
            (SiError::index(1, 0), vec![0, 1]),
            (unstable(), vec![0]),
        ] {
            let candidates = [Ok((0.1, 0.0)), Err(lost)].into_iter().enumerate();
            let candidates = candidates.map(|(beads, shift)| Candidate {
                pair: Pair {
                    beads,
                    plane: Vec::new(),
                },
                eigenvalue: 1.0e-5,
                shift,
            });
            let mut made = Vec::new();
            let found = softest_of(candidates.collect(), |pair| {
                made.push(pair.beads);
                Ok((([0.1, 1.6][pair.beads], 0.0), ()))
            });
            assert!(found.is_ok());
            assert_eq!(made, expected);
        }
        // A pair without another beside it is the one that is integrated.
        let alone = Candidate {
            pair: Pair {
                beads: 7,
                plane: Vec::new(),
            },
            eigenvalue: 1.0e-5,
            shift: Ok((0.3, 0.1)),
        };
        let (beads, others) =
            softest_of(vec![alone], |pair| Ok(((0.4, 0.0), pair.beads))).expect("an integral");
        assert_eq!(beads, 7);
        assert!(others.is_none());
        // Nothing says what the lowest pair does without its integral.
        let (made, found) = run(&[None, Some(1.0)], &[None, Some(1.0)]);
        assert_eq!(made, [0]);
        assert!(found.is_err());
    }

    /// Eight modes lie nearer zero than the bend, more than the first block holds.
    #[test]
    fn a_bend_far_below_zero_is_found_in_a_wider_block() {
        let values = [
            -7.0, -3.0, -3.0, 0.5, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 9.0, 11.0, 13.0, 15.0, 17.0,
            19.0, 21.0, 23.0,
        ];
        let (value, rows) = bend_rows(&values).expect("bend");
        assert!((value + 3.0).abs() < 1e-9, "{value}");
        assert_eq!(rows, [1, 2]);
    }

    #[test]
    fn negative_modes_without_a_pair_are_refused() {
        let values = [-7.0, -3.0, -2.0, 1.7, 1.7, 5.0, 9.0, 11.0, 14.0];
        let error = bend_rows(&values).expect_err("no bend");
        assert!(error.to_string().contains("doubly degenerate"), "{error}");
    }

    fn saddle_of_cbe() -> Vec<f64> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        std::fs::read(root.join("testdata/cbe_saddle_x.f64"))
            .expect("saddle")
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes")))
            .collect()
    }

    /// The swings are those of the rings of H + CH4 at 0.3 % below the crossover, by that
    /// of the true orbit.
    #[test]
    fn a_small_ring_swings_wider_than_the_true_orbit() {
        for (n, swing) in [(9, 1.664), (7, 1.996)] {
            let wider = widening(n, 1.0 / 0.997);
            assert!((wider / swing - 1.0).abs() < 0.03, "{n}: {wider}");
        }
        assert!((widening(128, 1.2) - 1.0).abs() < 1e-3);
        let mut beads = [1.0, 5.0, 3.0, 5.0];
        widen(&mut beads, 2, 1.5);
        assert_eq!(beads, [0.5, 5.0, 3.5, 5.0]);
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_bend_is_estimated_right_up_to_the_crossover() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = CbePes::open_located().expect("libcbe");
        let x_ts = saddle_of_cbe();
        let masses = masses();
        let e_ts = pes.evaluate(&x_ts, 1, 18, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let mut saddle = None;
        let modes = known_saddle(&mut pes, &system, &mut saddle).expect("saddle");
        let beta_c = crossover_beta_of(&modes).expect("crossover");
        for below in [3e-3, 1e-3, 1e-4] {
            let beta = beta_c / (1.0 - below);
            let straight = Straight::solve(&mut pes, &system, beta).expect("straight orbit");
            let found =
                estimated_shifts(&mut pes, &system, beta, &straight.orbit, &mut saddle, true)
                    .expect("the pairs");
            let [only] = &found[..] else {
                panic!("{below}: {} pairs", found.len());
            };
            let (shift, error) = only.shift.clone().expect("an estimate");
            // The whole integral gives -0.0926 at 0.3 %.
            assert!((shift + 0.083).abs() < 0.001, "{below}: {shift}");
            assert!((shift + 0.0926).abs() < error, "{below}: {error}");
        }
    }

    /// At 45 K the bend of T + CH4 has `λ = -3.4e-7` and another pair 3.2e-7.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_plane_holds_the_bend_of_cold_tritium_and_methane() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = CbePes::open_located().expect("libcbe");
        let x_ts = saddle_of_cbe();
        let mut masses = masses();
        for mass in &mut masses[15..] {
            *mass *= 3.016_049_28 / 1.007_94;
        }
        let e_ts = pes.evaluate(&x_ts, 1, 18, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 45.0);
        let straight = Straight::solve(&mut pes, &system, beta).expect("straight orbit");
        assert_eq!(straight.index(), 3);
        let mut ring = Ring::new(&mut pes, &system, beta, 128);
        let (y, bend, plane) = straight_ring(&mut ring, &straight.orbit, None).expect("ring");
        assert!((bend + 3.45e-7).abs() < 0.05e-7, "{bend}");
        // Refused when a negative mode is left outside the plane and the orbit.
        ring.frame(y, plane).expect("frame");
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_ray_does_not_depend_on_the_one_before_it() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = CbePes::open_located().expect("libcbe");
        let x_ts = saddle_of_cbe();
        let masses = masses();
        let e_ts = pes.evaluate(&x_ts, 1, 18, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 300.0);
        let straight = Straight::solve(&mut pes, &system, beta).expect("straight orbit");
        let mut ring = Ring::new(&mut pes, &system, beta, 64);
        let (y, _, plane) = straight_ring(&mut ring, &straight.orbit, None).expect("ring");
        let frame = ring.frame(y, plane).expect("frame");
        let mut ray = Ray {
            ring: &mut ring,
            frame: &frame,
            direction: [1.0, 0.0],
            pace: None,
        };
        let mut pass = || {
            let before = ray.ring.forces;
            let end = ray.end(10.0, f64::INFINITY).expect("end");
            let between = ray.ring.forces;
            let [value] = ray.integrate(end.radius, [8]).expect("integral");
            let calls = [between - before, ray.ring.forces - between];
            (end.radius, end.beyond, value, calls)
        };
        let first = pass();
        let second = pass();
        assert_eq!(first.3, second.3);
        for (a, b) in [
            (first.0, second.0),
            (first.1, second.1),
            (first.2, second.2),
        ] {
            assert!((a - b).abs() < 1e-11 * a.abs(), "{a} {b}");
        }
    }

    fn rate_at_150_kelvin<P: Pes>(pes: &mut P) -> BendRate {
        let x_ts = saddle_of_cbe();
        let masses = masses();
        let e_ts = pes.evaluate(&x_ts, 1, 18, 0).energy[0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        bend_integrated_rate(pes, &system, 150.0, &BendSettings::default())
            .expect("integrated rate")
    }

    /// The change of `ln κ` at 150 K, from a second program with its own
    /// Newton solver, determinants and quadrature, on 256 beads. A Gaussian
    /// pair would give zero.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_bend_lowers_the_150_kelvin_rate_as_a_second_program_finds() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = CbePes::open_located().expect("libcbe");
        let rate = rate_at_150_kelvin(&mut pes);
        assert_eq!(rate.straight_index, 1);
        assert_eq!(rate.gaussian_orbit, GaussianOrbit::Straight);
        assert!(rate.soft_eigenvalue > 0.0);
        let shift = rate.log_kappa - rate.gaussian.log_kappa;
        assert!((shift + 0.1463).abs() < 3e-3, "{shift}");
        assert!(rate.bar.total() < 0.02, "{:?}", rate.bar);
    }

    /// The light integral differs by what it leaves out, and its orbit not at all.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_light_integral_lies_on_the_same_orbit() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = CbePes::open_located().expect("libcbe");
        let rate = rate_at_150_kelvin(&mut pes);
        let own = rate.own.expect("orbit");
        let (x_ts, masses) = (saddle_of_cbe(), masses());
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: pes.evaluate(&x_ts, 1, 18, 0).energy[0],
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 150.0);
        let light =
            straight_orbit_over_bend(&mut pes, &system, beta, &BendSettings::default(), None)
                .expect("light integral");
        assert_eq!(light.ratio, own.ratio);
        assert!((light.action_gap / own.action_gap - 1.0).abs() < 1.0e-9);
        let miss = light.ln_kappa - own.ln_kappa;
        assert!(miss.abs() < 0.02, "{miss}");
        let miss = own.ln_kappa - rate.log_kappa;
        assert!(miss.abs() < 0.05, "{miss}");
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn products_made_of_force_differences_give_the_same_rate() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = CbePes::open_located().expect("libcbe");
        let exact = rate_at_150_kelvin(&mut pes);
        let mut pes = Differenced(pes);
        let differenced = rate_at_150_kelvin(&mut pes);
        let miss = (differenced.gaussian.log_kappa - exact.gaussian.log_kappa).abs();
        assert!(miss < exact.gaussian.bar, "{miss}");
        let miss = (differenced.log_kappa - exact.log_kappa).abs();
        assert!(miss < exact.bar.total(), "{miss}");
    }
}
