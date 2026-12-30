//! Cosine instanton from the saddle: bracket, Newton, beta continuation.

use rgmin::continuation::{
    continue_natural, square_root_increment, Advance, ContinuationError, Leg, NaturalBranch,
    NaturalOptions,
};

use crate::counter::CallCounter;
use crate::error::SiError;
use crate::galerkin::{self, dealias_m, ChordControls, HALVING};
use crate::linalg;
use crate::newton::NewtonIterate;
use crate::pes::{Pes, Phase};
use crate::spectral::{self, PI};
use rgsafemath_core::{exp_certified, expm1_certified, ln_certified, log1mexp};

/// Largest cosine count `converge_cosines` will build.
pub const COSINE_LIMIT: usize = 4096;

#[non_exhaustive]
pub struct Instanton {
    pub coeff: Vec<f64>,
    pub tangent: Vec<f64>,
    /// First-order distance from `coeff` to the solution of the orbit
    /// equation: minus the residual divided by the orbit Jacobian, without a
    /// rigid motion. The action responds to it at second order and the
    /// fluctuation determinant at first order.
    pub correction: Vec<f64>,
    /// Second-order change of the action along `correction`: half the product
    /// of the residual with it. `None` when no residual was measured for
    /// `coeff`.
    pub action_change: Option<f64>,
    pub k_count: usize,
    pub n_dof: usize,
    /// Negative eigenvalues of the projected Jacobian, after the border count.
    pub index: i32,
    /// True when the orbit at the requested beta came straight from the saddle.
    pub from_saddle: bool,
    /// Newton iterations that produced the coefficients, in the order taken.
    ///
    /// Diagnostics only. The coefficients do not depend on this record.
    /// A cosine doubling starts a new Newton solve, so [`NewtonIterate::iteration`]
    /// restarts at zero there.
    pub newton: Vec<NewtonIterate>,
    /// Cartesian Hessians of the Jacobian that produced `index`. The Hill
    /// determinant reuses a node that sits on this grid.
    pub hessians: Option<galerkin::MeasuredHessians>,
}

impl Instanton {
    /// The orbit an earlier run converged. `coeff` holds `k_count` cosines of
    /// `n_dof` coordinates, and `index` is the count that run found.
    ///
    /// Nothing is solved here. The distance to the solution is taken as zero,
    /// so the error bar of a rate on this orbit leaves out the residual the
    /// earlier run stopped at, and `action_change` is `None`.
    pub fn from_converged(
        coeff: Vec<f64>,
        k_count: usize,
        n_dof: usize,
        index: i32,
    ) -> Result<Self, SiError> {
        if coeff.is_empty() || k_count.checked_mul(n_dof) != Some(coeff.len()) {
            return Err(SiError::value(format!(
                "{} coefficients are not {k_count} cosines of {n_dof} coordinates",
                coeff.len()
            )));
        }
        if !coeff.iter().all(|c| c.is_finite()) {
            return Err(SiError::value("a cosine coefficient is not finite"));
        }
        Ok(Self {
            tangent: vec![0.0; coeff.len()],
            correction: vec![0.0; coeff.len()],
            action_change: None,
            coeff,
            k_count,
            n_dof,
            index,
            from_saddle: false,
            newton: Vec::new(),
            hessians: None,
        })
    }

    /// The per-iteration Newton record, in the order the steps were taken.
    pub fn newton_history(&self) -> &[NewtonIterate] {
        &self.newton
    }
}

/// Default multiple of the action tolerance before the last period of a rate
/// calculation. See [`OrbitOptions::rung_factor`].
pub const INTERMEDIATE_RUNG_FACTOR: f64 = 10.0;

/// How [`solve_orbit_with`] spends its work. The orbit it returns meets the
/// same tolerance under every setting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitOptions {
    /// Rungs from the seed period to the requested one when the orbit starts
    /// at the saddle. Zero counts as one. The default is 2.
    pub rungs: usize,
    /// Space those rungs equally in `sqrt(beta - beta_c)` instead of in beta.
    /// The bounce amplitude grows as that root, so equal steps in it are steps
    /// of equal orbit change. Off by default.
    pub sqrt_spacing: bool,
    /// Multiple of the action tolerance to which the orbits before the last
    /// period are converged. They only carry the next predictor. The default
    /// is [`INTERMEDIATE_RUNG_FACTOR`]; 1 converges all of them to the final
    /// tolerance, and a smaller value is refused.
    pub rung_factor: f64,
    /// Step the odd cosines of a continuation from the saddle along their
    /// tangent in `sqrt(beta - beta_c)` instead of in beta. Off by default.
    pub root_predictor: bool,
    /// Update the factored orbit Jacobian after every accepted Newton step
    /// with Bofill's symmetric secant update ([`rgmin::secant`]) from the step
    /// and its residual change, instead of reusing it unchanged until a step
    /// fails.
    ///
    /// The factor of one Cartesian sweep is reused over a cosine level. When
    /// the curvature behind that sweep is only approximate, Newton then
    /// contracts linearly at the size of the error. The update costs no
    /// surface calls and restores superlinear contraction. Bofill keeps no
    /// definiteness, which the index-one orbit Jacobian does not have. Off by
    /// default.
    pub secant_jacobian: bool,
    /// Let a chord Newton assemble its first factor from the Hessians the
    /// previous solve measured on the same nodes at the same period, instead
    /// of measuring them again.
    ///
    /// A chord iteration needs a Jacobian that contracts, not the Jacobian of
    /// the current orbit, and the stop is still the true residual: a stale
    /// factor costs gradient passes and never accuracy. The step that refines
    /// an accepted orbit before its determinant is read starts within the
    /// action tolerance of the orbit whose Hessians the last Newton solve
    /// measured, on the same nodes, so it does not need a sweep of its own. A
    /// carried factor whose step is rejected, or contracts by less than a
    /// half, is replaced by a measured one. Off by default.
    pub carry_hessians: bool,
    /// Root finder for the two-cosine amplitude. Bisection is the default.
    pub amplitude_root: AmplitudeRoot,
    /// A bracket already measured on this surface, `(lo, slope_lo, hi, slope_hi)`,
    /// with a falling slope at `lo` and a rising one at `hi`. The solve that
    /// receives it starts there. The caller passes it on each such solve.
    pub amplitude_bracket: Option<(f64, f64, f64, f64)>,
    /// Upper bound on the mass-weighted curvature along the orbit, in the
    /// solver's atomic units. `None` solves every doubled cosine count.
    pub two_grid_curvature: Option<f64>,
    /// Fraction of the previous surrogate pass's true residual above which
    /// the pass counts as stalled. The default is 0.8, and a value outside
    /// `(0, 1]` is refused.
    pub stall_ratio: f64,
    /// Border translations and rotations out of the Newton system and the
    /// index. On by default. A mobile block anchored to a fixed environment
    /// sets this off: those directions then keep their own residuals.
    pub rigid_generators: bool,
}

impl Default for OrbitOptions {
    fn default() -> Self {
        Self {
            rungs: 2,
            sqrt_spacing: false,
            rung_factor: INTERMEDIATE_RUNG_FACTOR,
            root_predictor: false,
            secant_jacobian: false,
            carry_hessians: false,
            amplitude_root: AmplitudeRoot::Bisection,
            amplitude_bracket: None,
            two_grid_curvature: None,
            stall_ratio: 0.8,
            rigid_generators: true,
        }
    }
}

impl OrbitOptions {
    fn check(&self) -> Result<(), SiError> {
        if !(self.rung_factor.is_finite() && self.rung_factor >= 1.0) {
            return Err(SiError::value(format!(
                "the rung factor {} must be finite and at least one",
                self.rung_factor
            )));
        }
        if !(self.stall_ratio.is_finite() && self.stall_ratio > 0.0 && self.stall_ratio <= 1.0) {
            return Err(SiError::value(format!(
                "the stall ratio {} must lie in (0, 1]",
                self.stall_ratio
            )));
        }
        Ok(())
    }

    fn chord(&self) -> ChordControls {
        ChordControls {
            secant: self.secant_jacobian,
            carry: self.carry_hessians,
            rigid: self.rigid_generators,
            ..ChordControls::default()
        }
    }
}

/// Refusal of an orbit whose index is not one.
fn index_refusal(index: i32) -> SiError {
    match usize::try_from(index) {
        Ok(found) => SiError::index(1, found),
        Err(_) => SiError::runtime("the orbit index is negative"),
    }
}

fn mass_dot(mode: &[f64], masses: &[f64]) -> f64 {
    let mut mdot = 0.0;
    for (component, mass) in mode.iter().zip(masses) {
        mdot += component * mass * component;
    }
    mdot
}

fn unstable_curvature(mode: &[f64], masses: &[f64], beta: f64, rayleigh: f64) -> f64 {
    let nu1 = 2.0 * PI / beta;
    0.5 * beta * (nu1 * nu1 * mass_dot(mode, masses) + rayleigh)
}

/// Period at which the first Matsubara spring cancels `rayleigh`.
///
/// `rayleigh` is `mode · H mode`. It is negative on the unstable mode.
/// A larger period is further below this crossover.
fn crossover_beta(mode: &[f64], masses: &[f64], rayleigh: f64) -> Result<f64, SiError> {
    if !(rayleigh < 0.0) {
        return Err(SiError::value(
            "beta is not below the crossover; the saddle is the only orbit",
        ));
    }
    let mdot = mass_dot(mode, masses);
    if !(mdot > 0.0) {
        return Err(SiError::runtime("the unstable mode has no mass"));
    }
    Ok(2.0 * PI * (mdot / -rayleigh).sqrt())
}

/// How the amplitude of the two-cosine seed is located between a falling and
/// a rising slope. Bisection reproduces the reference implementation call for
/// call; the secant (Illinois regula falsi) spends fewer slopes, each of which
/// is one oracle batch on a CPMD surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmplitudeRoot {
    Bisection,
    Secant,
}

fn slope_amp<P: Pes>(
    amp: f64,
    x_ts: &[f64],
    mode: &[f64],
    masses: &[f64],
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<f64, SiError> {
    let coeff = spectral::initial_coefficients(x_ts, mode, amp, 2);
    let m = dealias_m(2);
    let g = galerkin::galerkin_cc(&coeff, 2, beta, masses, pes, counter, false, m)?;
    let d = mode.len();
    let mut s = 0.0;
    for a in 0..d {
        s += g.residual[d + a] * mode[a];
    }
    Ok(s)
}

pub fn bracket_amplitude<P: Pes>(
    x_ts: &[f64],
    mode: &[f64],
    masses: &[f64],
    beta: f64,
    rayleigh: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    options: &OrbitOptions,
) -> Result<f64, SiError> {
    bracket_amplitude_with(
        options.amplitude_root,
        options.amplitude_bracket,
        x_ts,
        mode,
        masses,
        beta,
        rayleigh,
        pes,
        counter,
        tol,
    )
}

/// [`bracket_amplitude`] with the root finder and the measured bracket given
/// by the caller.
#[allow(clippy::too_many_arguments)]
fn bracket_amplitude_with<P: Pes>(
    root: AmplitudeRoot,
    bracket: Option<(f64, f64, f64, f64)>,
    x_ts: &[f64],
    mode: &[f64],
    masses: &[f64],
    beta: f64,
    rayleigh: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
) -> Result<f64, SiError> {
    let curv = unstable_curvature(mode, masses, beta, rayleigh);
    if curv >= 0.0 {
        return Err(SiError::value(
            "beta is not below the crossover; the saddle is the only orbit",
        ));
    }
    let (mut lo, mut f_lo, mut hi, mut f_hi) = match bracket {
        Some((lo, f_lo, hi, f_hi)) if lo > 0.0 && hi > lo && f_lo < 0.0 && f_hi > 0.0 => {
            eprintln!("amplitude bracket given: [{lo:.4e}, {hi:.4e}] slopes [{f_lo:.3e}, {f_hi:.3e}]");
            (lo, f_lo, hi, f_hi)
        }
        Some(b) => return Err(SiError::value(format!("amplitude bracket {b:?} must have lo < hi with a falling slope at lo and a rising one at hi"))),
        None => {
            let mut lo = (2.0 * tol / curv.abs()).sqrt();
            let mut f_lo = slope_amp(lo, x_ts, mode, masses, beta, pes, counter)?;
            eprintln!("amplitude bracket: slope at {lo:.4e} is {f_lo:.3e}");
            if f_lo >= 0.0 {
                return Err(SiError::runtime(
                    "the action does not fall along the unstable cosine",
                ));
            }
            let mut hi = 2.0 * lo;
            let mut f_hi = slope_amp(hi, x_ts, mode, masses, beta, pes, counter)?;
            eprintln!("amplitude bracket: slope at {hi:.4e} is {f_hi:.3e}");
            let mut guard = 0;
            while f_hi < 0.0 {
                guard += 1;
                if guard > 80 {
                    return Err(SiError::runtime("amplitude bracket did not change sign"));
                }
                lo = hi;
                f_lo = f_hi;
                hi = 2.0 * lo;
                f_hi = slope_amp(hi, x_ts, mode, masses, beta, pes, counter)?;
                eprintln!("amplitude bracket: slope at {hi:.4e} is {f_hi:.3e}");
            }
            (lo, f_lo, hi, f_hi)
        }
    };
    let mut guard = 0;
    // Bisection by default. With `AmplitudeRoot::Secant`, Illinois regula
    // falsi: the secant root of the slope, with the retained end's weight
    // halved whenever the same end is kept twice so the bracket closes from
    // both sides. The stop test keeps the measured end values; the halving
    // touches only the secant weights.
    let (mut w_lo, mut w_hi) = (f_lo, f_hi);
    let mut side = 0i8;
    // The two latest trials, for a secant through them when both fall on the
    // same side of the root: on a strongly convex slope that line reaches the
    // root in one step where regula falsi against the far end only creeps.
    let mut recent: [Option<(f64, f64)>; 2] = [None, None];
    // The amplitude only seeds the two-cosine Newton, which converges from
    // percent-level errors, so the secant mode also stops at a two per cent
    // bracket; bisection keeps the width-times-slope test of the reference.
    let seed_width_ok = |lo: f64, hi: f64| root == AmplitudeRoot::Secant && hi - lo <= 0.02 * hi;
    while (hi - lo) * (-f_lo).max(f_hi) > tol
        && hi - lo > linalg::EPS * hi
        && !seed_width_ok(lo, hi)
    {
        guard += 1;
        if guard > 200 {
            let residual = (hi - lo) * (-f_lo).max(f_hi);
            return Err(SiError::orbit_search(residual, guard));
        }
        let mid = match root {
            AmplitudeRoot::Bisection => 0.5 * (lo + hi),
            AmplitudeRoot::Secant => {
                let same_side = match recent {
                    [Some((a, fa)), Some((b, fb))] if fa * fb > 0.0 && fa != fb => {
                        Some(b - fb * (b - a) / (fb - fa))
                    }
                    _ => None,
                };
                let secant = (lo * w_hi - hi * w_lo) / (w_hi - w_lo);
                let resolution = tol / (-f_lo).max(f_hi);
                bracket_trial(lo, hi, resolution, [same_side, Some(secant)])
            }
        };
        let f_mid = slope_amp(mid, x_ts, mode, masses, beta, pes, counter)?;
        eprintln!(
            "amplitude bracket [{lo:.4e}, {hi:.4e}] slopes [{f_lo:.3e}, {f_hi:.3e}]: tried {mid:.4e} -> {f_mid:.3e}"
        );
        recent = [recent[1], Some((mid, f_mid))];
        if f_mid < 0.0 {
            lo = mid;
            f_lo = f_mid;
            w_lo = f_mid;
            if side == -1 {
                w_hi *= 0.5;
            }
            side = -1;
        } else {
            hi = mid;
            f_hi = f_mid;
            w_hi = f_mid;
            if side == 1 {
                w_lo *= 0.5;
            }
            side = 1;
        }
    }
    let residual = (hi - lo) * (-f_lo).max(f_hi);
    // A secant seed may stop on a two-percent bracket. Every other stop
    // still above the tolerance is an unfinished search.
    if residual > tol && !seed_width_ok(lo, hi) {
        return Err(SiError::orbit_search(residual, guard));
    }
    eprintln!(
        "amplitude {:.4e} after {guard} {:?} steps",
        0.5 * (lo + hi),
        root
    );
    Ok(0.5 * (lo + hi))
}

/// The next amplitude inside the bracket `(lo, hi)`: the first proposal that is
/// finite and lies more than `resolution` from both ends, otherwise the
/// midpoint. `resolution` is the amplitude step over which the action changes
/// by less than the root tolerance at the steeper end slope, so a trial closer
/// than that to an end cannot be told apart from the end it hugs.
fn bracket_trial(lo: f64, hi: f64, resolution: f64, proposals: [Option<f64>; 2]) -> f64 {
    proposals
        .into_iter()
        .flatten()
        .find(|&p| p.is_finite() && p - lo > resolution && hi - p > resolution)
        .unwrap_or(0.5 * (lo + hi))
}

fn lift(coeff: &[f64], k_count: usize, d: usize, k_new: usize) -> Vec<f64> {
    let mut out = vec![0.0; k_new * d];
    let n = k_count.min(k_new);
    out[..n * d].copy_from_slice(&coeff[..n * d]);
    out
}

/// An orbit of `k` cosines on `wide` of them, the added ones zero, and its
/// residual there.
///
/// The first `k` cosines keep the residual of their own solve. The residual of
/// the others is what the shorter series leaves out.
pub(crate) fn widen<P: Pes>(
    coeff: &[f64],
    k: usize,
    wide: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let lifted = lift(coeff, k, masses.len(), wide);
    let at = galerkin::galerkin_cc(
        &lifted,
        wide,
        beta,
        masses,
        pes,
        counter,
        false,
        dealias_m(wide),
    )?;
    Ok((lifted, at.residual))
}

/// Step the cosines from `from` on against their kinetic term,
/// `δc_j = -r_j / (m (β/2)(ω j)²)`.
///
/// The surface adds at most its curvature to that term, so this is a Newton
/// step for every cosine far above the frequencies of the surface.
pub(crate) fn step_stiff_cosines(
    coeff: &mut [f64],
    residual: &[f64],
    from: usize,
    beta: f64,
    masses: &[f64],
) {
    let d = masses.len();
    let omega = 2.0 * PI / beta;
    for j in from..coeff.len() / d {
        let kinetic = 0.5 * beta * (omega * j as f64).powi(2);
        for a in 0..d {
            coeff[j * d + a] -= residual[j * d + a] / (masses[a] * kinetic);
        }
    }
}

struct TwoGridEstimate {
    change: f64,
    corrected: Vec<f64>,
    lifted_residual: Vec<f64>,
}

/// Second-order change of the action when a `k`-cosine orbit is extended to
/// `2k` cosines, without solving at `2k`.
///
/// The `k`-cosine solution has a zero residual in its own modes. Lifted to
/// `2k` cosines, its residual `r` in the new modes is the action gradient
/// there, and the action changes by `-½ rᵀ J⁻¹ r` to second order, where `J`
/// is the Galerkin Hessian of those modes. For a cosine `j`, `J` is at least
/// `(β/2)((ω j)² - w)` in mass-weighted coordinates when `w` bounds the
/// surface curvature. The estimate uses that lower bound, so it overstates the
/// change, and drops the coupling to the solved modes, which is of the same
/// order as the bound's slack when `(ω k)² ≥ 4 w`. Below that ratio it returns
/// `None` and the caller doubles as before.
///
/// With the estimate it returns the `2k`-cosine orbit after
/// [`step_stiff_cosines`] of the new cosines from the same residual. The action
/// is stationary in the orbit but the fluctuation factor is not, so the
/// uncorrected `k`-cosine orbit would carry its truncation into the rate at
/// first order.
fn two_grid_action_change<P: Pes>(
    coeff: &[f64],
    k: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
    curvature: f64,
    motion: crate::spectral::ExternalMotion,
    tol: f64,
    rigid: bool,
) -> Result<Option<TwoGridEstimate>, SiError> {
    let d = masses.len();
    let wide = match k.checked_mul(2) {
        Some(wide) if wide <= COSINE_LIMIT => wide,
        _ => return Ok(None),
    };
    let omega = 2.0 * PI / beta;
    if (omega * k as f64).powi(2) < 4.0 * curvature {
        return Ok(None);
    }
    let (mut lifted, residual) = widen(coeff, k, wide, beta, masses, pes, counter)?;
    // A lift within tolerance is already a fixed point of the wide-grid
    // Newton test. A kinetic correction here can introduce a tail larger
    // than the trimming threshold and double the next predictor for no gain.
    let (q, rank) =
        galerkin::rigid_generators(&lifted, wide, beta, masses, dealias_m(wide), motion, rigid)?;
    let (_, norm) = galerkin::projected_residual(&residual, wide, d, &q, rank, masses)?;
    let mut change = 0.0;
    for j in k..wide {
        let stiffness = 0.5 * beta * ((omega * j as f64).powi(2) - curvature);
        for a in 0..d {
            let r = residual[j * d + a];
            change += r * r / (masses[a] * stiffness);
        }
    }
    if norm >= tol {
        step_stiff_cosines(&mut lifted, &residual, k, beta, masses);
    }
    let change = 0.5 * change;
    if !change.is_finite() || lifted.iter().any(|c| !c.is_finite()) {
        return Err(SiError::runtime(
            "the two-grid action estimate was not finite",
        ));
    }
    Ok(Some(TwoGridEstimate {
        change,
        corrected: lifted,
        lifted_residual: residual,
    }))
}

/// Fraction of the action's residual target that the cosines an orbit leaves
/// out may hold.
pub(crate) const TAIL_RESIDUAL_FRACTION: f64 = 0.5;

/// Fraction of the action's residual target an accepted orbit is taken to
/// before its fluctuation determinant is read.
///
/// The residual stop bounds the action at second order, but the determinant
/// is read on the same orbit and moves at first order in the orbit error. A
/// chord Newton that reuses one factor per cosine level contracts linearly
/// and can stop just inside the target. On the pre-CODATA 50 K proton a carried
/// orbit at residual 8e-7, inside the action target, put `ln det` 1.6e-4 from
/// the strict orbit.
pub(crate) const DETERMINANT_RESIDUAL_FRACTION: f64 = 1e-2;

/// Refine on the retained grid before computing the index and tangent.
/// The action is stationary, but the determinant depends on the orbit at
/// first order, including the low modes of a two-grid correction.
#[allow(clippy::too_many_arguments)]
fn determinant_step<P: Pes>(
    coeff: &[f64],
    k: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    pes: &mut P,
    counter: &mut CallCounter,
    criteria: ConvergenceCriteria,
    initial_residual: Option<Vec<f64>>,
    carried: Option<galerkin::MeasuredHessians>,
) -> Result<galerkin::NewtonOut, SiError> {
    let ConvergenceCriteria {
        tol,
        target,
        options,
        ..
    } = criteria;
    // Use the full Jacobian for a direct solve. A continued orbit is
    // already close enough to try a coarser chord step first.
    let chord_m = match target {
        OrbitTarget::Continued => Some(k.max(2)),
        _ => None,
    };
    let converged = galerkin::newton_cc(
        coeff,
        k,
        beta,
        masses,
        motion,
        pes,
        counter,
        DETERMINANT_RESIDUAL_FRACTION * tol,
        dealias_m(k),
        ChordControls {
            floor: Some(tol),
            chord_m,
            residual: initial_residual,
            carried,
            ..options.chord()
        },
    )?;
    eprintln!(
        "determinant convergence at {k} cosines: {} steps [calls g={} h={}]",
        converged.iterates.len(),
        counter.gradient,
        counter.hessian
    );
    Ok(converged)
}

/// Lower the projected residual of a returned orbit to `share` of its value,
/// or to the floor that the gradients of the surface allow.
///
/// The orbit solve stops at a residual that settles the action. A mode that is
/// almost free, as between two kinks far apart, turns the same residual into a
/// large change of the determinant. The Hessians of `inst` give the first
/// factor.
pub(crate) fn tighten_orbit<P: Pes>(
    inst: Instanton,
    frame: &OrbitFrame<'_>,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    share: f64,
    options: &OrbitOptions,
) -> Result<Instanton, SiError> {
    let OrbitFrame { masses, motion } = *frame;
    let (k, d) = (inst.k_count, masses.len());
    let m = dealias_m(k);
    let raw = galerkin::galerkin_cc(&inst.coeff, k, beta, masses, pes, counter, false, m)?.residual;
    let (q, rank) = galerkin::rigid_generators(
        &inst.coeff,
        k,
        beta,
        masses,
        m,
        motion,
        options.rigid_generators,
    )?;
    let (_, start) = galerkin::projected_residual(&raw, k, d, &q, rank, masses)?;
    let target = share * start;
    if target == 0.0 {
        return Ok(inst);
    }
    let solved = galerkin::newton_cc(
        &inst.coeff,
        k,
        beta,
        masses,
        motion,
        pes,
        counter,
        target,
        m,
        ChordControls {
            floor: Some(2.0 * start),
            residual: Some(raw),
            carry: inst.hessians.is_some(),
            carried: inst.hessians,
            ..options.chord()
        },
    )?;
    eprintln!(
        "tighter orbit at {k} cosines: residual {start:.3e} to {:.3e} after {} steps [calls g={} h={}]",
        solved.residual,
        solved.iterates.len(),
        counter.gradient,
        counter.hessian
    );
    let Linearization {
        index,
        tangent,
        correction,
        action_change,
        hessians,
    } = linearize_orbit(
        &solved.coeff,
        k,
        beta,
        masses,
        motion,
        pes,
        counter,
        options.rigid_generators,
    )?;
    let mut newton = inst.newton;
    newton.extend(solved.iterates);
    Ok(Instanton {
        coeff: solved.coeff,
        tangent,
        correction,
        action_change: Some(action_change),
        index,
        newton,
        hessians: Some(hessians),
        ..inst
    })
}

struct AcceptedCosines {
    coeff: Vec<f64>,
    k_count: usize,
    newton: Vec<NewtonIterate>,
    /// Residual at the uncorrected lift, with its added modes all zero.
    lifted_residual: Option<Vec<f64>>,
    hessians: Option<galerkin::MeasuredHessians>,
}

fn converge_cosines<P: Pes>(
    coeff_in: &[f64],
    k_in: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    pes: &mut P,
    counter: &mut CallCounter,
    criteria: ConvergenceCriteria,
) -> Result<AcceptedCosines, SiError> {
    let ConvergenceCriteria {
        e_ts, tol, options, ..
    } = criteria;
    let d = masses.len();
    let mut prev: Option<f64> = None;
    let mut lifted_residual = None;
    let mut k = k_in;
    let mut coeff = coeff_in.to_vec();
    let mut newton = Vec::new();
    let mut carried = None;
    loop {
        let m = dealias_m(k);
        let lifted = lift(&coeff, coeff.len() / d, d, k);
        let controls = ChordControls {
            residual: lifted_residual.take(),
            carried,
            ..options.chord()
        };
        let solved = galerkin::newton_cc(
            &lifted, k, beta, masses, motion, pes, counter, tol, m, controls,
        )?;
        newton.extend(solved.iterates);
        carried = solved.hessians;
        coeff = solved.coeff;
        let (kinetic, _) = spectral::kinetic_integrals(&coeff, k, d, beta, masses);
        let action =
            galerkin::potential_integral(&coeff, k, beta, pes, counter, e_ts, m)? + kinetic;
        eprintln!(
            "cosines {k}: action/hbar {action:.8e}{} [calls g={} h={} steps={}]",
            prev.map(|p| format!(", change {:.2e} against {tol:.1e}", (action - p).abs()))
                .unwrap_or_default(),
            counter.gradient,
            counter.hessian,
            newton.len()
        );
        if let Some(p) = prev {
            if (action - p).abs() <= tol {
                return Ok(AcceptedCosines {
                    coeff,
                    k_count: k,
                    newton,
                    lifted_residual: None,
                    hessians: carried,
                });
            }
        }
        if let Some(curvature) = options.two_grid_curvature {
            if let Some(estimate) = two_grid_action_change(
                &coeff,
                k,
                beta,
                masses,
                pes,
                counter,
                curvature,
                motion,
                tol,
                options.rigid_generators,
            )? {
                let change = estimate.change;
                eprintln!("cosines {k}: two-grid action change {change:.2e} against {tol:.1e}");
                lifted_residual = Some(estimate.lifted_residual);
                if change <= tol {
                    return Ok(AcceptedCosines {
                        coeff: estimate.corrected,
                        k_count: 2 * k,
                        newton,
                        lifted_residual,
                        hessians: carried,
                    });
                }
            }
        }
        prev = Some(action);
        k *= 2;
        if k > COSINE_LIMIT {
            return Err(SiError::runtime("cosine count exceeded the orbit limit"));
        }
    }
}

pub(crate) fn cosine_morse_index<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    pes: &mut P,
    rigid: bool,
) -> Result<usize, SiError> {
    let mut counter = CallCounter::default();
    let m = dealias_m(k_count);
    let residual =
        galerkin::galerkin_cc(coeff, k_count, beta, masses, pes, &mut counter, false, m)?;
    counted_index(
        coeff,
        k_count,
        beta,
        masses,
        motion,
        rigid,
        &residual.residual,
        pes,
        &mut counter,
    )
    .map(|counted| counted.index)
}

struct CountedOrbit {
    factor: linalg::SymFactor,
    index: usize,
    q: Vec<f64>,
    rank: usize,
    /// Hessians of the orbit that was counted, not of the stepped point.
    hessians: galerkin::MeasuredHessians,
}

/// Index of the projected Jacobian.
///
/// The count is returned only when the backward error of the factorization
/// leaves every sign decided. When the smallest eigenvalue also lies inside
/// the estimate of the change the residual causes, one chord step is taken.
/// The estimate is `||J||_∞ ||δ|| / ||c||`, which treats the Jacobian as
/// varying by its own norm over one orbit. It is an estimate: a steeper
/// third derivative moves the Jacobian further, and a flatter one moves it
/// less. A resolved factorization at the stepped point is accepted when its
/// smallest eigenvalue moved by less than its own magnitude. A factorization
/// that already placed every eigenvalue outside its backward error keeps
/// that count, because the estimate is not a bound. Any other result is
/// [`SiError::UnresolvedMorse`].
fn counted_index<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    rigid: bool,
    residual: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<CountedOrbit, SiError> {
    let m = dealias_m(k_count);
    let (q, rank) = galerkin::rigid_generators(coeff, k_count, beta, masses, m, motion, rigid)?;
    let (bordered, hessians) =
        galerkin::factor_bordered(coeff, m, k_count, beta, masses, &q, rank, pes, counter)?;
    if let Some(index) = clear_index(&bordered, residual, coeff, &q, rank)? {
        return Ok(CountedOrbit {
            factor: bordered.factor,
            index,
            q,
            rank,
            hessians,
        });
    }
    let correction = first_order_correction(&bordered.factor, residual, &q, rank)?;
    let mut moved = coeff.to_vec();
    for (value, step) in moved.iter_mut().zip(&correction) {
        *value += *step;
    }
    let (q2, rank2) = galerkin::rigid_generators(&moved, k_count, beta, masses, m, motion, rigid)?;
    let (next, _) =
        galerkin::factor_bordered(&moved, m, k_count, beta, masses, &q2, rank2, pes, counter)?;
    // The estimate that asked for this step is not a bound. The movement it
    // produced is the change of the smallest eigenvalue, and a resolved
    // factorization has every sign outside its backward error.
    let shift = (next.smallest_abs - bordered.smallest_abs).abs();
    if next.resolved && (!next.converged || next.smallest_abs > shift) {
        let index = unconstrained_index(next.negative, rank2)?;
        return Ok(CountedOrbit {
            factor: bordered.factor,
            index,
            q,
            rank,
            hessians,
        });
    }
    // The estimate that asked for the step is not a bound. A factorization
    // that already placed every eigenvalue outside its backward error keeps
    // that count.
    if bordered.resolved {
        let index = unconstrained_index(bordered.negative, rank)?;
        return Ok(CountedOrbit {
            factor: bordered.factor,
            index,
            q,
            rank,
            hessians,
        });
    }
    Err(SiError::unresolved_morse(
        next.certified_negative.saturating_sub(rank2),
        next.unresolved.max(1),
        next.backward.max(shift),
        next.smallest_abs,
    ))
}

fn clear_index(
    bordered: &galerkin::BorderedInertia,
    residual: &[f64],
    coeff: &[f64],
    q: &[f64],
    rank: usize,
) -> Result<Option<usize>, SiError> {
    if !bordered.resolved || !bordered.converged {
        return Ok(None);
    }
    let caused = jacobian_change_estimate(bordered, residual, coeff, q, rank)?;
    if bordered.smallest_abs <= caused {
        return Ok(None);
    }
    Ok(Some(unconstrained_index(bordered.negative, rank)?))
}

/// `||J||_∞ ||δ|| / ||c||`, with `δ` the correction of `residual`.
fn jacobian_change_estimate(
    bordered: &galerkin::BorderedInertia,
    residual: &[f64],
    coeff: &[f64],
    q: &[f64],
    rank: usize,
) -> Result<f64, SiError> {
    let correction = first_order_correction(&bordered.factor, residual, q, rank)?;
    let step = correction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let extent = coeff.iter().map(|value| value * value).sum::<f64>().sqrt();
    let caused = if extent > 0.0 && step.is_finite() && extent.is_finite() {
        bordered.norm_inf * step / extent
    } else {
        bordered.norm_inf
    };
    Ok(if caused.is_finite() {
        caused
    } else {
        f64::INFINITY
    })
}

/// The orbit index behind the negative count of the bordered Jacobian: each
/// of the `rank` constraints adds one negative eigenvalue.
fn unconstrained_index(negative: usize, rank: usize) -> Result<usize, SiError> {
    negative
        .checked_sub(rank)
        .ok_or_else(|| SiError::runtime("the bordered inertia is smaller than the constraint rank"))
}

/// What the factored Jacobian says about an orbit.
pub(crate) struct Linearization {
    /// Negative eigenvalues, after the border count.
    pub index: i32,
    /// Derivative of the coefficients along the period.
    pub tangent: Vec<f64>,
    /// See [`Instanton::correction`].
    pub correction: Vec<f64>,
    /// See [`Instanton::action_change`].
    pub action_change: f64,
    /// Hessians measured for this index.
    pub hessians: galerkin::MeasuredHessians,
}

/// Solve `J x = rhs` with a bordered factor, where neither side has a part
/// along the constraints `q`.
fn solve_constrained(
    factor: &linalg::SymFactor,
    mut rhs: Vec<f64>,
    q: &[f64],
    rank: usize,
) -> Result<Vec<f64>, SiError> {
    let n = rhs.len();
    linalg::project_out(q, n, rank, &mut rhs);
    rhs.resize(n + rank, 0.0);
    let mut solved = linalg::solve_symmetric(factor, &rhs)?;
    solved.truncate(n);
    linalg::project_out(q, n, rank, &mut solved);
    Ok(solved)
}

/// The step without a rigid motion that removes `residual` to first order.
fn first_order_correction(
    factor: &linalg::SymFactor,
    residual: &[f64],
    q: &[f64],
    rank: usize,
) -> Result<Vec<f64>, SiError> {
    let rhs = residual.iter().map(|entry| -entry).collect();
    solve_constrained(factor, rhs, q, rank)
}

/// Change of the action along the first-order `correction` of `residual`.
///
/// The action has the gradient `R` and the Hessian `J`. On the step
/// `d = -J^-1 R` it changes by `R d + d J d / 2 = R d / 2`.
fn action_along(residual: &[f64], correction: &[f64]) -> f64 {
    let product: f64 = residual.iter().zip(correction).map(|(r, d)| r * d).sum();
    0.5 * product
}

/// Index, period derivative and first-order correction of an orbit, from one
/// residual and one factored Jacobian.
pub(crate) fn linearize_orbit<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    pes: &mut P,
    counter: &mut CallCounter,
    rigid: bool,
) -> Result<Linearization, SiError> {
    let d = masses.len();
    let m = dealias_m(k_count);
    let g = galerkin::galerkin_cc(coeff, k_count, beta, masses, pes, counter, false, m)?;
    let n = k_count * d;
    let omega = 2.0 * PI / beta;
    let mut spring = vec![0.0; n];
    for k in 1..k_count {
        let fac = (omega * k as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            spring[k * d + a] = masses[a] * fac * coeff[k * d + a];
        }
    }
    let counted = counted_index(
        coeff,
        k_count,
        beta,
        masses,
        motion,
        rigid,
        &g.residual,
        pes,
        counter,
    )?;
    let index = counted.index;
    let (factor, q, rank, hessians) = (counted.factor, counted.q, counted.rank, counted.hessians);
    // The period derivative answers minus the partial derivative of the
    // residual along the period.
    let along_period = g
        .residual
        .iter()
        .zip(&spring)
        .map(|(residual, spring)| -((residual - 2.0 * spring) / beta))
        .collect();
    let correction = first_order_correction(&factor, &g.residual, &q, rank)?;
    Ok(Linearization {
        index: signed_index(index)?,
        tangent: solve_constrained(&factor, along_period, &q, rank)?,
        action_change: action_along(&g.residual, &correction),
        correction,
        hessians,
    })
}

fn signed_index(index: usize) -> Result<i32, SiError> {
    i32::try_from(index)
        .map_err(|_| SiError::runtime("the orbit index does not fit in a signed count"))
}

/// Cosine coefficients, their linearization and the Newton records.
struct CosineSolve {
    coeff: Vec<f64>,
    k_count: usize,
    index: i32,
    tangent: Vec<f64>,
    correction: Vec<f64>,
    action_change: f64,
    newton: Vec<NewtonIterate>,
    hessians: galerkin::MeasuredHessians,
}

impl CosineSolve {
    fn into_instanton(self, n_dof: usize, from_saddle: bool) -> Instanton {
        Instanton {
            coeff: self.coeff,
            tangent: self.tangent,
            correction: self.correction,
            action_change: Some(self.action_change),
            k_count: self.k_count,
            n_dof,
            index: self.index,
            from_saddle,
            newton: self.newton,
            hessians: Some(self.hessians),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn from_saddle<P: Pes>(
    x_ts: &[f64],
    rayleigh: f64,
    mode: &[f64],
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    criteria: ConvergenceCriteria,
) -> Result<CosineSolve, SiError> {
    eprintln!("from saddle at beta {beta:.5e}");
    let amp = bracket_amplitude(
        x_ts,
        mode,
        masses,
        beta,
        rayleigh,
        pes,
        counter,
        criteria.tol,
        &criteria.options,
    )?;
    let coeff = spectral::initial_coefficients(x_ts, mode, amp, 2);
    converge_then_index(&coeff, 2, beta, masses, motion, pes, counter, criteria)
}

/// Cosine orbits over the period, as [`continue_natural`] sees them.
struct BetaBranch<'a, P> {
    masses: &'a [f64],
    motion: crate::spectral::ExternalMotion,
    pes: &'a mut P,
    counter: &'a mut CallCounter,
    /// Accuracy of the orbit at the last period.
    criteria: ConvergenceCriteria,
    /// Refuse an orbit whose index is not one.
    require_index: bool,
    /// Crossover period of a continuation from the saddle, for the predictor.
    crossover: Option<f64>,
    /// Newton records of the accepted steps.
    newton: Vec<NewtonIterate>,
}

impl<P: Pes> BetaBranch<'_, P> {
    /// Coefficients at `leg.to` on the tangent `dc/dbeta` at `leg.from`.
    fn predict(&self, from: &CosineSolve, leg: &Leg) -> Vec<f64> {
        let d = self.masses.len();
        let step = leg.to - leg.from;
        // Past the crossover the bounce amplitude grows as sqrt(beta -
        // beta_c). The odd cosines are odd in it and the even ones even.
        let odd_step = match self.crossover {
            Some(beta_c) if self.criteria.options.root_predictor && leg.from > beta_c => {
                square_root_increment(leg.from, leg.to, beta_c)
            }
            _ => step,
        };
        let mut predicted = from.coeff.clone();
        let modes = predicted
            .chunks_exact_mut(d)
            .zip(from.tangent.chunks_exact(d));
        for (mode, (coeff, tangent)) in modes.enumerate() {
            let step = if mode % 2 == 1 { odd_step } else { step };
            for (c, slope) in coeff.iter_mut().zip(tangent) {
                *c += step * slope;
            }
        }
        predicted
    }
}

impl<P: Pes> NaturalBranch for BetaBranch<'_, P> {
    type Point = CosineSolve;
    type Error = SiError;

    fn advance(
        &mut self,
        from: &CosineSolve,
        leg: &Leg,
    ) -> Result<Advance<CosineSolve, SiError>, SiError> {
        eprintln!(
            "continuation: beta {:.5e} -> {:.5e} with {} cosines [calls g={} h={}]",
            leg.from, leg.to, from.k_count, self.counter.gradient, self.counter.hessian
        );
        let corrected = converge_then_index(
            &self.predict(from, leg),
            from.k_count,
            leg.to,
            self.masses,
            self.motion,
            self.pes,
            self.counter,
            ConvergenceCriteria {
                tol: self.criteria.tol * leg.tolerance_scale,
                target: if leg.last {
                    self.criteria.target
                } else {
                    OrbitTarget::Predictor
                },
                ..self.criteria
            },
        );
        match corrected {
            Ok(orbit) if orbit.index != 1 && at_rest(&orbit.coeff, &from.coeff, self.masses) => {
                let cause = SiError::runtime("the search ended on a path at rest");
                eprintln!("continuation step failed ({cause}); halving");
                Ok(Advance::Shorten {
                    cause,
                    contraction: None,
                })
            }
            Ok(orbit) if orbit.index != 1 && self.require_index => Err(index_refusal(orbit.index)),
            Ok(mut orbit) => {
                if orbit.index != 1 {
                    eprintln!(
                        "continuation step accepted with index {} (not enforced on this surface)",
                        orbit.index
                    );
                }
                self.newton.append(&mut orbit.newton);
                Ok(Advance::Reached {
                    point: orbit,
                    contraction: None,
                })
            }
            Err(e @ (SiError::Runtime(_) | SiError::OrbitSearch { .. })) => {
                // A runtime failure and an orbit search that stops above its
                // residual both shorten this step. The halved period is the
                // next attempt.
                eprintln!("continuation step failed ({e}); halving");
                Ok(Advance::Shorten {
                    cause: e,
                    contraction: None,
                })
            }
            Err(e) => Err(e),
        }
    }
}

/// Whether `coeff` moves less than `REST` times as far as `from`.
///
/// A step that is too long can end at a stationary point of the surface. A
/// path that stays there solves the orbit equation at every period.
fn at_rest(coeff: &[f64], from: &[f64], masses: &[f64]) -> bool {
    let extent = |coeff: &[f64]| {
        coeff
            .chunks_exact(masses.len())
            .skip(1)
            .flat_map(|mode| mode.iter().zip(masses))
            .map(|(c, mass)| mass * c * c)
            .sum::<f64>()
            .sqrt()
    };
    extent(coeff) < REST * extent(from)
}

/// Extent of a path at rest, as a share of the orbit that a step started from.
const REST: f64 = 1e-2;

/// The orbit at the last of `periods`, continued from `start`, the orbit at
/// the period `at`.
///
/// Each step goes the whole way to the next period and is halved when its
/// Newton solve fails. The orbits before the last period are converged to
/// `loosen` times the tolerance.
fn continue_in_beta<P: Pes>(
    mut branch: BetaBranch<'_, P>,
    mut start: CosineSolve,
    at: f64,
    periods: &[f64],
    loosen: f64,
) -> Result<CosineSolve, SiError> {
    branch.newton = std::mem::take(&mut start.newton);
    let options = NaturalOptions::default()
        .with_cut(HALVING)
        .with_loosen(loosen)
        .with_min_step(linalg::EPS)
        .with_max_steps(usize::MAX);
    match continue_natural(&mut branch, start, at, periods, &options) {
        Ok(path) => Ok(CosineSolve {
            newton: branch.newton,
            ..path.point
        }),
        Err(ContinuationError::Branch(e)) => Err(e),
        Err(ContinuationError::Stalled { at, .. }) => Err(SiError::runtime(format!(
            "continuation stalled at beta {at:.6e}"
        ))),
        Err(e) => Err(SiError::value(e.to_string())),
    }
}

#[derive(Clone, Copy)]
enum OrbitTarget {
    /// Carry a compact basis to the next period.
    Predictor,
    /// A variational orbit at the caller's action tolerance.
    Action,
    /// Retain the compact basis and refine for the final determinant.
    Continued,
    /// A saddle or stored orbit at this period keeps the full accepted grid.
    Direct,
}

#[derive(Clone, Copy)]
struct ConvergenceCriteria {
    e_ts: f64,
    tol: f64,
    target: OrbitTarget,
    options: OrbitOptions,
}

fn converge_then_index<P: Pes>(
    predicted: &[f64],
    k: usize,
    target: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    pes: &mut P,
    counter: &mut CallCounter,
    criteria: ConvergenceCriteria,
) -> Result<CosineSolve, SiError> {
    let ConvergenceCriteria {
        tol, target: goal, ..
    } = criteria;
    let AcceptedCosines {
        coeff: corrected,
        k_count: kc,
        mut newton,
        lifted_residual,
        hessians: carried,
    } = converge_cosines(predicted, k, target, masses, motion, pes, counter, criteria)?;
    // The two-grid action change is quadratic in the missing modes. A
    // determinant responds at first order, including in the retained modes.
    // Refine on the retained grid so the index, tangent and cached Hessians
    // all refer to the orbit that supplies the fluctuations.
    let (mut kept, kk) = match goal {
        OrbitTarget::Direct => (corrected, kc),
        OrbitTarget::Predictor | OrbitTarget::Action | OrbitTarget::Continued => {
            let eta = TAIL_RESIDUAL_FRACTION * tol;
            let (keep, _) = resolved_cosines(&corrected, kc, masses, target, eta);
            (corrected[..keep * masses.len()].to_vec(), keep)
        }
    };
    if kk < kc {
        eprintln!("continuation: carrying {kk} cosines instead of {kc}");
    }
    // An action solve on two explicitly converged grids has already met
    // the requested tolerance. An estimated extension still needs a solve
    // on its retained grid even when the caller only requests the orbit.
    let refine = match goal {
        OrbitTarget::Predictor => false,
        OrbitTarget::Action => lifted_residual.is_some(),
        OrbitTarget::Continued | OrbitTarget::Direct => true,
    };
    if refine {
        // The diagonal correction estimates which modes to retain. If the
        // full lift survives, solve the coupled equations from its measured
        // residual. Trimming changes the projection and invalidates it.
        let initial_residual = lifted_residual.filter(|_| kk == kc);
        if initial_residual.is_some() {
            kept[kk / 2 * masses.len()..].fill(0.0);
        }
        let refined = determinant_step(
            &kept,
            kk,
            target,
            masses,
            motion,
            pes,
            counter,
            criteria,
            initial_residual,
            carried,
        )?;
        kept = refined.coeff;
        newton.extend(refined.iterates);
    }
    let Linearization {
        index,
        tangent,
        correction,
        action_change,
        hessians,
    } = linearize_orbit(
        &kept,
        kk,
        target,
        masses,
        motion,
        pes,
        counter,
        criteria.options.rigid_generators,
    )?;
    Ok(CosineSolve {
        coeff: kept,
        k_count: kk,
        index,
        tangent,
        correction,
        action_change,
        newton,
        hessians,
    })
}

/// Coefficient of `s⁴` in the saddle jet, `D⁴V(mode⁴) / 4!`.
///
/// `directional` reports `D⁴V(mode, mode, mode)`. Contracting with `mode`
/// gives `D⁴V(mode⁴)`. Dividing by `4!` is the Taylor coefficient. A constant
/// added to the energy does not change this derivative. `Ok(None)` is a
/// quartic that is not positive, a surface without
/// [`Pes::directional`] ([`SiError::NoDirectional`]), or a jet whose `quartic`
/// is empty, which is how a force differentiated once on dual numbers reports
/// that it carries no fourth derivative. Any other directional error is
/// returned as it is. An empty mode, a non-empty quartic of the wrong length,
/// or a non-finite jet is [`SiError::Value`].
fn quartic_coefficient<P: Pes>(
    x_ts: &[f64],
    mode: &[f64],
    pes: &mut P,
    counter: &mut CallCounter,
) -> Result<Option<f64>, SiError> {
    if mode.is_empty() {
        return Err(SiError::value("the saddle quartic needs a non-empty mode"));
    }
    let jet = match pes.directional(x_ts, mode) {
        Ok(jet) => {
            counter.add_products(1);
            jet
        }
        Err(SiError::NoDirectional) => return Ok(None),
        Err(err) => return Err(err),
    };
    if jet.quartic.is_empty() {
        return Ok(None);
    }
    if jet.quartic.len() != mode.len() {
        return Err(SiError::value(format!(
            "the saddle quartic jet has {} components for a mode of {}",
            jet.quartic.len(),
            mode.len()
        )));
    }
    let mut fourth = 0.0;
    for (component, direction) in jet.quartic.iter().zip(mode.iter()) {
        if !component.is_finite() || !direction.is_finite() {
            return Err(SiError::value("the saddle quartic jet must be finite"));
        }
        fourth += component * direction;
    }
    if !fourth.is_finite() {
        return Err(SiError::value("the saddle quartic jet must be finite"));
    }
    // 4!, the denominator of the fourth Taylor term.
    let c4 = fourth / (1.0 * 2.0 * 3.0 * 4.0);
    if !c4.is_finite() {
        return Err(SiError::value("the saddle quartic jet must be finite"));
    }
    if c4 > 0.0 {
        Ok(Some(c4))
    } else {
        Ok(None)
    }
}

/// Smallest period at which the saddle quartic falls at the tolerance opening.
///
/// `c4` is [`quartic_coefficient`]. The matching even quartic has its reactant
/// where the slope vanishes, and the barrier above that reactant is
/// `Δ = rayleigh² / (16 C4) = V(x_ts) − V(well)`. Along `s = a cos θ` the
/// residual is `r(a) = curv·a + (3/2) β C4 a³`, with
/// `|curv| = |rayleigh| (β² − β_c²) / (2 β)`. The bracket opens at
/// `a² = 2 tol / |curv|` and the opening slope is negative only when
/// `|curv|² > 3 β C4 tol`. Substituting `C4 = rayleigh² / (16 Δ)` cancels
/// `rayleigh²`, leaving `(β² − β_c²)² > (3/4) β³ tol / Δ`. The raw saddle
/// energy is not that barrier: shifting the energy zero moves `V(x_ts)` and
/// leaves `Δ` where it is.
///
/// With `x = β / β_c = e^t` the condition is `(x² − 1)² / x³ > K`, where
/// `K = 12 tol C4 / (rayleigh² β_c)`. The left side is
/// `g(t) = t + 2 ln(1 − e^{−2t})` in logarithms, which rises from `−∞` at
/// `t = 0` without bound, so every positive quartic has exactly one floor.
/// `(x² − 1)² / x³ ≥ x − 2/x` puts that floor below `t = max(ln K, 0) + ln 3`,
/// and bisecting `t` between `0` and that bound runs out of representable
/// midpoints instead of out of steps. `ln K` and `g` are sums of logarithms,
/// so no power of `β`, `β_c` or `rayleigh` is formed. A non-finite or
/// out-of-domain argument is [`SiError::Value`]. A floor past the largest
/// finite period is [`SiError::Runtime`]: no representable seed sits above it.
fn quartic_period_floor(beta_c: f64, c4: f64, rayleigh: f64, tol: f64) -> Result<f64, SiError> {
    if !c4.is_finite() || !beta_c.is_finite() || !rayleigh.is_finite() || !tol.is_finite() {
        return Err(SiError::value(
            "the quartic window is only defined for finite arguments",
        ));
    }
    if !(c4 > 0.0 && beta_c > 0.0 && rayleigh < 0.0 && tol > 0.0) {
        return Err(SiError::value(
            "the quartic window needs a positive quartic, crossover and tolerance \
             and a negative curvature",
        ));
    }
    let log_k = ln_certified(12.0) + ln_certified(tol) + ln_certified(c4)
        - 2.0 * ln_certified(-rayleigh)
        - ln_certified(beta_c);
    let rises_past = |t: f64| t + 2.0 * log1mexp(2.0 * t) > log_k;
    let mut lo = 0.0_f64;
    let mut hi = if log_k > 0.0 {
        log_k + ln_certified(3.0)
    } else {
        ln_certified(3.0)
    };
    loop {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if rises_past(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let excess = exp_certified(hi + ln_certified(beta_c)) * -expm1_certified(-hi);
    let floor = beta_c + excess;
    if !floor.is_finite() {
        return Err(SiError::runtime(format!(
            "the quartic floor lies at ln(beta/beta_c) = {hi:.6e}, past the largest finite period"
        )));
    }
    Ok(floor)
}

/// Period at which the saddle cosine is built.
///
/// `HALVING` is the continuation contraction ratio. Reusing it keeps the
/// crossover seed on that geometric schedule. The opening slope is zero on
/// the quartic floor and the bracket rejects a non-negative slope, so a
/// halving that lands on the floor or below it is undone by one continuation
/// step. The seed is then pulled toward the crossover only while the pulled
/// period stays strictly above the floor. A ratio that rounds onto one
/// halving above the crossover is the last pull. A failed, malformed or
/// non-finite jet and a floor past the largest finite period are refused.
/// A surface with no positive quartic keeps this geometric schedule.
#[allow(clippy::too_many_arguments)]
fn instanton_seed_beta<P: Pes>(
    x_ts: &[f64],
    rayleigh: f64,
    mode: &[f64],
    masses: &[f64],
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
) -> Result<f64, SiError> {
    let beta_c = crossover_beta(mode, masses, rayleigh)?;
    let mut seed_beta = beta;
    let mut halvings = 0usize;
    while HALVING * seed_beta > beta_c {
        seed_beta *= HALVING;
        halvings += 1;
        if halvings > COSINE_LIMIT {
            return Err(SiError::runtime(
                "the period halving did not reach the crossover",
            ));
        }
    }
    let window = match quartic_coefficient(x_ts, mode, pes, counter)? {
        Some(c4) => Some(quartic_period_floor(beta_c, c4, rayleigh, tol)?),
        None => None,
    };
    if let Some(window) = window {
        let mut undos = 0usize;
        while seed_beta < beta && seed_beta <= window {
            let undone = seed_beta / HALVING;
            if !undone.is_finite() || undone >= beta {
                seed_beta = beta;
                break;
            }
            seed_beta = undone;
            undos += 1;
            if undos > COSINE_LIMIT {
                seed_beta = beta;
                break;
            }
        }
    }
    let half = HALVING * beta_c;
    while seed_beta - beta_c > half {
        let pulled = HALVING * (seed_beta + beta_c);
        if !pulled.is_finite() {
            break;
        }
        if let Some(window) = window {
            if pulled <= window {
                break;
            }
        }
        seed_beta = pulled;
        let ratio = seed_beta / beta_c;
        let boundary = 1.0 + HALVING;
        if !ratio.is_finite()
            || ratio <= boundary
            || ratio - boundary <= boundary * 8.0 * f64::EPSILON
        {
            break;
        }
    }
    Ok(seed_beta)
}

#[derive(Clone, Copy)]
enum SaddleGoal {
    /// Resolve every orbit with the specified variational tolerance.
    Orbit,
    /// Use intermediate orbits as predictors and refine the final determinant.
    Rate,
}

/// Saddle data, target period, and tolerance shared by the index-one search
/// and the search that reports whatever index it reaches.
struct SaddleContinuation<'a> {
    goal: SaddleGoal,
    x_ts: &'a [f64],
    e_ts: f64,
    rayleigh: f64,
    mode: &'a [f64],
    masses: &'a [f64],
    motion: crate::spectral::ExternalMotion,
    beta: f64,
    tol: f64,
    options: OrbitOptions,
}

/// Periods of the rungs from the orbit at `seed` to the last one, `beta`.
fn rung_periods(seed: f64, beta: f64, beta_c: f64, options: &OrbitOptions) -> Vec<f64> {
    let rungs = options.rungs.max(1);
    let root = |period: f64| (period - beta_c).max(0.0).sqrt();
    let (u0, u1) = (root(seed), root(beta));
    (1..=rungs)
        .map(|rung| {
            if rung == rungs {
                return beta;
            }
            let share = rung as f64 / rungs as f64;
            let period = if options.sqrt_spacing {
                let u = u0 + share * (u1 - u0);
                beta_c + u * u
            } else {
                seed + share * (beta - seed)
            };
            // Rounding can carry a rung past the end of a short interval.
            period.clamp(seed, beta)
        })
        .collect()
}

/// Crossover-seeded cosine orbit, reporting the index the continuation reaches.
///
/// `require_index` refuses a converged step that leaves index one. With it
/// false, the returned index is the one recomputed on the orbit. Numerical
/// convergence failures still halve the step. The seed period is the
/// quartic-window schedule of `find_instanton`.
fn find_instanton_any_index<P: Pes>(
    continuation: SaddleContinuation<'_>,
    pes: &mut P,
    counter: &mut CallCounter,
    require_index: bool,
) -> Result<Instanton, SiError> {
    let SaddleContinuation {
        goal,
        x_ts,
        e_ts,
        rayleigh,
        mode,
        masses,
        motion,
        beta,
        tol,
        options,
    } = continuation;
    if !beta.is_finite() || !tol.is_finite() || tol <= 0.0 {
        return Err(SiError::value(
            "the period and the tolerance must be finite and the tolerance positive",
        ));
    }
    if !rayleigh.is_finite() || !e_ts.is_finite() {
        return Err(SiError::value(
            "the saddle curvature and the saddle energy must be finite",
        ));
    }
    let beta_c = crossover_beta(mode, masses, rayleigh)?;
    if !(beta > beta_c) {
        return Err(SiError::value(
            "beta is not below the crossover; the saddle is the only orbit",
        ));
    }
    let seed_beta = instanton_seed_beta(x_ts, rayleigh, mode, masses, beta, pes, counter, tol)?;
    eprintln!("crossover beta {beta_c:.5e}; seed beta {seed_beta:.5e}; target beta {beta:.5e}");
    // A seed below the requested period only starts the continuation: its
    // determinant is never read, so a rate calculation carries it as a
    // predictor and leaves the determinant refinement to the last rung.
    let seed_target = match goal {
        SaddleGoal::Rate if seed_beta < beta => OrbitTarget::Predictor,
        _ => OrbitTarget::Direct,
    };
    let criteria = ConvergenceCriteria {
        e_ts,
        tol,
        target: seed_target,
        options,
    };
    let start = from_saddle(
        x_ts, rayleigh, mode, masses, motion, seed_beta, pes, counter, criteria,
    )?;
    if start.index != 1 {
        return Err(index_refusal(start.index));
    }
    if seed_beta == beta {
        return Ok(start.into_instanton(masses.len(), true));
    }
    let (loosen, target) = match goal {
        SaddleGoal::Orbit => (1.0, OrbitTarget::Action),
        SaddleGoal::Rate => (options.rung_factor, OrbitTarget::Continued),
    };
    let orbit = continue_in_beta(
        BetaBranch {
            masses,
            motion,
            pes,
            counter,
            criteria: ConvergenceCriteria { target, ..criteria },
            require_index,
            crossover: Some(beta_c),
            newton: Vec::new(),
        },
        start,
        seed_beta,
        &rung_periods(seed_beta, beta, beta_c, &options),
        loosen,
    )?;
    Ok(orbit.into_instanton(masses.len(), false))
}

/// Index-one cosine orbit at `beta`, and `dc/dbeta`.
///
/// This variational solve uses the specified action tolerance at every
/// period. Use [`solve_orbit`] to prepare a fluctuation determinant with
/// its tighter final residual and less expensive intermediate predictors.
///
/// Below the crossover the orbit is not started at the requested period.
/// The seed period is halved until it is below the crossover. A halving that
/// does not land strictly above the quartic window is undone, and the seed is
/// then moved halfway toward the crossover until it sits within one
/// continuation-halving interval of the crossover and still above that
/// window. Each converged orbit seeds the next period. A converged step that
/// leaves index one is refused immediately: changing the continuation step
/// cannot make that orbit an index-one saddle. Numerical convergence failures
/// and a step that ends on a path at rest halve the step.
/// The linear solve factors the Galerkin Jacobian from one cartesian sweep
/// and reuses that factor for the step.
pub fn find_instanton<P: Pes>(
    x_ts: &[f64],
    e_ts: f64,
    rayleigh: f64,
    mode: &[f64],
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
) -> Result<Instanton, SiError> {
    find_instanton_with(
        x_ts,
        e_ts,
        rayleigh,
        mode,
        masses,
        motion,
        beta,
        pes,
        counter,
        tol,
        &OrbitOptions::default(),
    )
}

/// [`find_instanton`] with the orbit settings of `options`.
#[allow(clippy::too_many_arguments)]
pub fn find_instanton_with<P: Pes>(
    x_ts: &[f64],
    e_ts: f64,
    rayleigh: f64,
    mode: &[f64],
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    options: &OrbitOptions,
) -> Result<Instanton, SiError> {
    find_instanton_any_index(
        SaddleContinuation {
            goal: SaddleGoal::Orbit,
            x_ts,
            e_ts,
            rayleigh,
            mode,
            masses,
            motion,
            beta,
            tol,
            options: *options,
        },
        pes,
        counter,
        true,
    )
}

/// Index and correction of an orbit on the surface `pes` now stands for, where
/// its orbit equation leaves `residual`.
fn certify_returned_orbit<P: Pes>(
    mut orbit: Instanton,
    residual: &[f64],
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    pes: &mut P,
    counter: &mut CallCounter,
    rigid: bool,
) -> Result<Instanton, SiError> {
    let k = orbit.k_count;
    let counted = counted_index(
        &orbit.coeff,
        k,
        beta,
        masses,
        motion,
        rigid,
        residual,
        pes,
        counter,
    )?;
    let (factor, q, rank, hessians) = (counted.factor, counted.q, counted.rank, counted.hessians);
    let index = counted.index;
    if index != 1 {
        return Err(SiError::index(1, index));
    }
    orbit.index = signed_index(index)?;
    orbit.correction = first_order_correction(&factor, residual, &q, rank)?;
    orbit.action_change = Some(action_along(residual, &orbit.correction));
    orbit.hessians = Some(hessians);
    Ok(orbit)
}

/// Where an orbit solve starts: the saddle, a stored orbit at the same beta,
/// or a stored orbit at another beta to be continued.
pub enum OrbitSeed<'a> {
    Saddle {
        x_ts: &'a [f64],
        rayleigh: f64,
        mode: &'a [f64],
    },
    Orbit {
        coeff: &'a [f64],
        k: usize,
    },
    OrbitAt {
        coeff: &'a [f64],
        k: usize,
        beta_from: f64,
    },
}

/// Masses and the rigid frame of those coordinates.
pub struct OrbitFrame<'a> {
    pub masses: &'a [f64],
    pub motion: crate::spectral::ExternalMotion,
}

/// Orbit for a rate calculation on the surface selected by the potential's
/// phase. The final index and tangent use the determinant-refined geometry.
/// The defaults of [`OrbitOptions`] apply; [`solve_orbit_with`] takes others.
pub fn solve_orbit<P: Pes>(
    seed: &OrbitSeed,
    frame: &OrbitFrame,
    e_ts: f64,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
) -> Result<Instanton, SiError> {
    solve_orbit_with(
        seed,
        frame,
        e_ts,
        beta,
        pes,
        counter,
        tol,
        &OrbitOptions::default(),
    )
}

/// [`solve_orbit`] with a choice of how the work is spent.
#[allow(clippy::too_many_arguments)]
pub fn solve_orbit_with<P: Pes>(
    seed: &OrbitSeed,
    frame: &OrbitFrame,
    e_ts: f64,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    options: &OrbitOptions,
) -> Result<Instanton, SiError> {
    options.check()?;
    orbit_from_seed(seed, frame, e_ts, beta, pes, counter, tol, options, true)
}

/// The orbit from any seed. With `require_index` an index other than one is an
/// error, otherwise it is reported.
#[allow(clippy::too_many_arguments)]
fn orbit_from_seed<P: Pes>(
    seed: &OrbitSeed,
    frame: &OrbitFrame,
    e_ts: f64,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    options: &OrbitOptions,
    require_index: bool,
) -> Result<Instanton, SiError> {
    let OrbitFrame { masses, motion } = *frame;
    let d = masses.len();
    let sized = |coeff: &[f64], k: usize| {
        if coeff.len() == k * d {
            Ok(())
        } else {
            Err(SiError::value("seed coefficients: length is not k * n_dof"))
        }
    };
    let admitted = |orbit: CosineSolve| {
        if orbit.index != 1 && require_index {
            Err(index_refusal(orbit.index))
        } else {
            Ok(orbit)
        }
    };
    let criteria = ConvergenceCriteria {
        e_ts,
        tol,
        target: OrbitTarget::Direct,
        options: *options,
    };
    match *seed {
        OrbitSeed::Saddle {
            x_ts,
            rayleigh,
            mode,
        } => find_instanton_any_index(
            SaddleContinuation {
                goal: SaddleGoal::Rate,
                x_ts,
                e_ts,
                rayleigh,
                mode,
                masses,
                motion,
                beta,
                tol,
                options: *options,
            },
            pes,
            counter,
            require_index,
        ),
        OrbitSeed::Orbit { coeff, k } => {
            sized(coeff, k)?;
            let orbit =
                converge_then_index(coeff, k, beta, masses, motion, pes, counter, criteria)?;
            Ok(admitted(orbit)?.into_instanton(d, false))
        }
        OrbitSeed::OrbitAt {
            coeff,
            k,
            beta_from,
        } => {
            sized(coeff, k)?;
            if beta <= beta_from {
                return Err(SiError::value(
                    "continuation runs toward lower temperature: beta_to must exceed beta_from",
                ));
            }
            eprintln!(
                "continuation seed: {k} cosines at beta {beta_from:.5e}, target beta {beta:.5e}"
            );
            let AcceptedCosines {
                coeff,
                k_count,
                newton,
                ..
            } = converge_cosines(coeff, k, beta_from, masses, motion, pes, counter, criteria)?;
            let Linearization {
                index,
                tangent,
                correction,
                action_change,
                hessians,
            } = linearize_orbit(
                &coeff,
                k_count,
                beta_from,
                masses,
                motion,
                pes,
                counter,
                criteria.options.rigid_generators,
            )?;
            let start = admitted(CosineSolve {
                coeff,
                k_count,
                index,
                tangent,
                correction,
                action_change,
                newton,
                hessians,
            })?;
            let orbit = continue_in_beta(
                BetaBranch {
                    masses,
                    motion,
                    pes,
                    counter,
                    criteria: ConvergenceCriteria {
                        target: OrbitTarget::Continued,
                        ..criteria
                    },
                    require_index,
                    crossover: None,
                    newton: Vec::new(),
                },
                start,
                beta_from,
                &[beta],
                options.rung_factor,
            )?;
            Ok(orbit.into_instanton(d, false))
        }
    }
}

/// True-surface gradients on the two-cosine orbits of the amplitude ladder,
/// rungs `from..to` of `lo * 2^j` with the bracket's own `lo`, in one batch,
/// then the true action slope of every rung from those gradients (a caching
/// surface answers the second pass without new calls). Returns the slopes;
/// a learning potential has folded the gradients into its fit.
fn mode_scan<P: Pes>(
    x_ts: &[f64],
    mode: &[f64],
    masses: &[f64],
    beta: f64,
    rayleigh: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    from: usize,
    to: usize,
) -> Result<Vec<(f64, f64)>, SiError> {
    let curv = unstable_curvature(mode, masses, beta, rayleigh);
    if curv >= 0.0 {
        return Err(SiError::value(
            "beta is not below the crossover; the saddle is the only orbit",
        ));
    }
    let lo = (2.0 * tol / curv.abs()).sqrt();
    let d = masses.len();
    let m = dealias_m(2);
    let (theta, _, _) = galerkin::cc_grid(m, beta)?;
    let amps: Vec<f64> = (from..to).map(|j| lo * (1u64 << j) as f64).collect();
    let mut xs = Vec::with_capacity(amps.len() * theta.len() * d);
    for &amp in &amps {
        let coeff = spectral::initial_coefficients(x_ts, mode, amp, 2);
        xs.extend_from_slice(&spectral::cosine_at(&coeff, 2, d, &theta));
    }
    let n = xs.len() / d;
    pes.set_phase(Phase::Orbit);
    eprintln!("mode scan: rungs {from}..{to} of the amplitude ladder from {lo:.3e}, {n} true gradients in one batch");
    pes.try_evaluate(&xs, n, d, 1)?;
    counter.add(n, 1);
    let mut slopes = Vec::with_capacity(amps.len());
    for &amp in &amps {
        let f = slope_amp(amp, x_ts, mode, masses, beta, pes, counter)?;
        eprintln!("mode scan: true slope at {amp:.4e} is {f:.3e}");
        slopes.push((amp, f));
    }
    Ok(slopes)
}

/// Scan rung by rung in batches of six until the true slope rises;
/// rungs beyond the sign change would only add far-off geometries.
/// Six rungs in the first batch, then two per batch: a sign change
/// in the last two rungs lands at most a factor four past the root.
/// Returns the number of rungs scanned.
pub(crate) fn scan_until_slope_rises<P: Pes>(
    seed: &OrbitSeed,
    masses: &[f64],
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol_true: f64,
) -> Result<usize, SiError> {
    let OrbitSeed::Saddle {
        x_ts,
        rayleigh,
        mode,
    } = *seed
    else {
        return Err(SiError::value(
            "mode scan: only a saddle seed has a mode to scan",
        ));
    };
    let mut scanned = 0usize;
    let mut step = 6usize;
    loop {
        let slopes = mode_scan(
            x_ts,
            mode,
            masses,
            beta,
            rayleigh,
            pes,
            counter,
            tol_true,
            scanned,
            scanned + step,
        )?;
        scanned += step;
        if slopes.iter().any(|&(_, f)| f >= 0.0) {
            return Ok(scanned);
        }
        step = 2;
        if scanned >= 30 {
            return Err(SiError::runtime(
                "mode scan: the action slope did not rise within 30 rungs",
            ));
        }
    }
}

/// One solve that reports the orbit's index instead of refusing it: on a
/// surrogate still learning the surface the index settles with the fit.
pub(crate) fn solve_orbit_any_index<P: Pes>(
    seed: &OrbitSeed,
    frame: &OrbitFrame,
    e_ts: f64,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    options: &OrbitOptions,
) -> Result<Instanton, SiError> {
    let options = *options;
    if let OrbitSeed::Saddle {
        x_ts,
        rayleigh,
        mode,
    } = *seed
    {
        // The direct solve first, whatever its index; when it fails, the
        // continuation from half beta, which on a surrogate costs nothing.
        let criteria = ConvergenceCriteria {
            e_ts,
            tol,
            target: OrbitTarget::Direct,
            options,
        };
        match from_saddle(
            x_ts,
            rayleigh,
            mode,
            frame.masses,
            frame.motion,
            beta,
            pes,
            counter,
            criteria,
        ) {
            Ok(orbit) => return Ok(orbit.into_instanton(frame.masses.len(), true)),
            Err(e @ (SiError::Runtime(_) | SiError::OrbitSearch { .. })) => {
                // A direct solve that stops above its residual continues from
                // half beta, as a runtime failure of that solve does.
                eprintln!("direct solve failed ({e}); continuing in beta from half beta");
            }
            Err(e) => return Err(e),
        }
    }
    orbit_from_seed(seed, frame, e_ts, beta, pes, counter, tol, &options, false)
}

/// Change of the mass-scaled Galerkin residual when cosine `k` is dropped. An
/// amplitude c on mass m contributes 2 sqrt(m) (2 pi k / beta)^2 (beta / 2) |c|
/// through the kinetic term.
fn cosine_residual(coeff: &[f64], k: usize, masses: &[f64], beta: f64) -> f64 {
    let d = masses.len();
    let fac = (2.0 * PI / beta * k as f64).powi(2) * (beta / 2.0);
    let mut worst: f64 = 0.0;
    for (mass, c) in masses.iter().zip(&coeff[k * d..]) {
        worst = worst.max(2.0 * mass.sqrt() * fac * c.abs());
    }
    worst
}

/// The fewest cosines whose dropped coefficients each change the mass-scaled
/// Galerkin residual by less than `eta`.
pub(crate) fn fewest_cosines(coeff: &[f64], masses: &[f64], beta: f64, eta: f64) -> usize {
    let mut keep = coeff.len() / masses.len();
    while keep > 1 && cosine_residual(coeff, keep - 1, masses, beta) < eta {
        keep -= 1;
    }
    keep
}

/// `k` halved while [`fewest_cosines`] allows and at least four remain, and the
/// change of the residual that the dropped cosines cause.
fn resolved_cosines(coeff: &[f64], k: usize, masses: &[f64], beta: f64, eta: f64) -> (usize, f64) {
    let fewest = fewest_cosines(&coeff[..k * masses.len()], masses, beta, eta);
    let mut keep = k;
    while keep >= 8 && keep % 2 == 0 && keep / 2 >= fewest {
        keep /= 2;
    }
    let dropped = (keep..k)
        .map(|mode| cosine_residual(coeff, mode, masses, beta))
        .fold(0.0, f64::max);
    (keep, dropped)
}

/// The orbit cut to its [`resolved_cosines`]. The residual of the shorter
/// series is another one, so its change of the action is left open.
fn truncate_to_tail(inst: Instanton, masses: &[f64], beta: f64, eta: f64) -> Instanton {
    let d = masses.len();
    let k = inst.k_count;
    let (keep, dropped) = resolved_cosines(&inst.coeff, k, masses, beta, eta);
    if keep == k {
        return inst;
    }
    eprintln!(
        "true batch at {keep} cosines instead of {k}: dropped tail {dropped:.2e} against {eta:.2e}"
    );
    let cut = |mut series: Vec<f64>| {
        series.truncate(keep * d);
        series
    };
    Instanton {
        coeff: cut(inst.coeff),
        k_count: keep,
        tangent: cut(inst.tangent),
        correction: cut(inst.correction),
        action_change: None,
        ..inst
    }
}

/// The orbit through a learning surrogate. Each pass solves the orbit on the
/// surrogate (`Phase::Surrogate`, where a step costs nothing), then asks the
/// true surface once at the orbit nodes (`Phase::Orbit`, which a learning
/// potential folds into its fit) and measures the true projected residual.
/// Passes stop when that residual is at or below `tol_true`; the orbit of
/// the last pass is returned either way, with the residual it reached.
/// Above `tol_true` its index, its correction and its change of the action are
/// those of the surrogate.
pub fn surrogate_orbit<P: Pes>(
    seed: &OrbitSeed,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    e_ts: f64,
    beta: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol_true: f64,
    passes: usize,
    options: &OrbitOptions,
    mut on_pass: impl FnMut(usize, &Instanton, f64),
) -> Result<(Instanton, f64), SiError> {
    options.check()?;
    let d = masses.len();
    let mut current: Option<(Vec<f64>, usize)> = None;
    // The orbit of the last pass with its true residual and the norm of it.
    let mut result: Option<(Instanton, Vec<f64>, f64)> = None;
    let mut scanned = 0usize;
    // A fit of the saddle alone is the saddle quadratic, on which no slope
    // changes sign. From the saddle, the doubling ladder of the amplitude
    // bracket is evaluated on the true surface first, every rung in one
    // batch, so the surrogate knows the anharmonic profile along the mode.
    if let OrbitSeed::Saddle { .. } = *seed {
        scanned = scan_until_slope_rises(seed, masses, beta, pes, counter, tol_true)?;
    }
    let mut extra_scans = 0usize;
    // A seed orbit from another temperature brings its own nodes: true
    // gradients there put the fit on that orbit before the continuation.
    if let OrbitSeed::OrbitAt {
        coeff,
        k,
        beta_from,
    } = *seed
    {
        let m = dealias_m(k);
        let (theta, _, _) = galerkin::cc_grid(m, beta_from)?;
        let xs = spectral::cosine_at(coeff, k, d, &theta);
        pes.set_phase(Phase::Orbit);
        eprintln!(
            "seed orbit nodes: {} true gradients at beta {beta_from:.5e} in one batch",
            theta.len()
        );
        pes.try_evaluate(&xs, theta.len(), d, 1)?;
        counter.add(theta.len(), 1);
    }
    // The Newton stop and the cosine-count test on the surrogate use the
    // tolerance the true surface can verify; the analytic tolerance would
    // double the cosines on a surrogate that is smooth to machine precision.
    for pass in 1..=passes {
        pes.set_phase(Phase::Surrogate);
        let from_orbit = match &current {
            // Re-seed from half the count: the doubling test then lands back
            // on the previous count unless the refit surface needs more.
            Some((c, k)) if *k >= 4 => {
                let half = *k / 2;
                Some(solve_orbit_any_index(
                    &OrbitSeed::Orbit {
                        coeff: &c[..half * d],
                        k: half,
                    },
                    &OrbitFrame { masses, motion },
                    e_ts,
                    beta,
                    pes,
                    counter,
                    tol_true,
                    options,
                ))
            }
            Some((c, k)) => Some(solve_orbit_any_index(
                &OrbitSeed::Orbit { coeff: c, k: *k },
                &OrbitFrame { masses, motion },
                e_ts,
                beta,
                pes,
                counter,
                tol_true,
                options,
            )),
            None => None,
        };
        let inst = match from_orbit {
            Some(Ok(i)) => i,
            other => {
                if let Some(Err(e)) = other {
                    // The refit moved the surface under the previous orbit: start again from the seed.
                    eprintln!("surrogate pass {pass}: previous orbit no longer solves ({e}); re-solving from the seed");
                }
                match solve_orbit_any_index(
                    seed,
                    &OrbitFrame { masses, motion },
                    e_ts,
                    beta,
                    pes,
                    counter,
                    tol_true,
                    options,
                ) {
                    Ok(i) => i,
                    Err(e) => {
                        // The fit does not yet carry an orbit: two more rungs of the
                        // ladder on the true surface, then another pass.
                        if let (
                            OrbitSeed::Saddle {
                                x_ts,
                                rayleigh,
                                mode,
                            },
                            true,
                        ) = (seed, extra_scans < 3)
                        {
                            eprintln!("surrogate pass {pass}: no orbit on the surrogate ({e}); scanning two more rungs");
                            mode_scan(
                                x_ts,
                                mode,
                                masses,
                                beta,
                                *rayleigh,
                                pes,
                                counter,
                                tol_true,
                                scanned,
                                scanned + 2,
                            )?;
                            scanned += 2;
                            extra_scans += 1;
                            current = None;
                            continue;
                        }
                        return Err(e);
                    }
                }
            }
        };
        // The true surface is asked at the nodes of the coarsest cosine count
        // whose dropped tail moves the residual by less than half the
        // tolerance; the surrogate's doubling test can stop one or more
        // levels above that, and each level doubles the CPMD batch.
        let inst = truncate_to_tail(inst, masses, beta, TAIL_RESIDUAL_FRACTION * tol_true);
        pes.set_phase(Phase::Orbit);
        let m = dealias_m(inst.k_count);
        let g = galerkin::galerkin_cc(
            &inst.coeff,
            inst.k_count,
            beta,
            masses,
            pes,
            counter,
            false,
            m,
        )?;
        let (q, rank) = galerkin::rigid_generators(
            &inst.coeff,
            inst.k_count,
            beta,
            masses,
            m,
            motion,
            options.rigid_generators,
        )?;
        let (_, gmax) =
            galerkin::projected_residual(&g.residual, inst.k_count, d, &q, rank, masses)?;
        eprintln!(
            "surrogate pass {pass}: {} cosines, index {}, true residual {gmax:.3e} against {tol_true:.1e}",
            inst.k_count, inst.index
        );
        on_pass(pass, &inst, gmax);
        current = Some((inst.coeff.clone(), inst.k_count));
        // Accepted when the true residual is at tolerance; the index of the
        // surrogate Jacobian is reported, not enforced, since its spectrum is
        // the least reliable part of the fit.
        let done = gmax <= tol_true;
        let index = inst.index;
        // A pass that does not cut the true residual below the stall ratio
        // (a fifth by default) means the fit
        // already reproduces the surface near the orbit and the remaining
        // error is the fit's own; the direct route (true residual, surrogate
        // Jacobian) finishes from here.
        let ratio = options.stall_ratio;
        let stalled = matches!(&result, Some((_, _, prev)) if gmax > ratio * *prev);
        result = Some((inst, g.residual, gmax));
        if done {
            break;
        }
        if stalled {
            eprintln!("surrogate loop: residual {gmax:.3e} stalled after {pass} passes; finishing on the direct route");
            break;
        }
        if pass == passes {
            eprintln!("surrogate loop: true residual {gmax:.3e} against {tol_true:.1e}, index {index}, after {pass} passes");
        }
    }
    match result {
        // At tolerance the caller keeps this orbit, so the index has to be one.
        // Above tolerance the caller falls back to `solve_orbit`, which certifies
        // the direct solve. Refusing here would skip that fallback.
        Some((inst, residual, gmax)) if gmax <= tol_true => {
            pes.set_phase(Phase::Orbit);
            let inst = certify_returned_orbit(
                inst,
                &residual,
                beta,
                masses,
                motion,
                pes,
                counter,
                options.rigid_generators,
            )?;
            Ok((inst, gmax))
        }
        Some((inst, _, gmax)) => Ok((inst, gmax)),
        None => Err(SiError::value(
            "surrogate_orbit: passes must be at least one",
        )),
    }
}

/// Cosine orbit at `beta_to`, continued in beta from a converged orbit of `k`
/// cosines at `beta_from`. The seed is corrected at its own beta first, for
/// the tangent `dc/dbeta`; the continuation then takes the whole step with the
/// tangent predictor and halves it on a numerical failure, as `find_instanton`
/// does below the crossover. With `require_index`, an index change is a typed
/// refusal rather than a smaller continuation step, and both the seed and
/// returned orbit must have index one. Otherwise the target index is recomputed
/// and reported without enforcing it, for a learning surrogate.
pub fn find_instanton_continue<P: Pes>(
    coeff: &[f64],
    k: usize,
    beta_from: f64,
    beta_to: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    e_ts: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
    require_index: bool,
) -> Result<Instanton, SiError> {
    orbit_from_seed(
        &OrbitSeed::OrbitAt {
            coeff,
            k,
            beta_from,
        },
        &OrbitFrame { masses, motion },
        e_ts,
        beta_to,
        pes,
        counter,
        tol,
        &OrbitOptions::default(),
        require_index,
    )
}

/// Index-one cosine orbit at `beta` started from a stored coefficient vector
/// of `k` cosines, such as the orbit of a neighbouring temperature or of a
/// cheaper surface. The Newton runs at `beta` directly, with the cosine
/// doubling and the index test of `find_instanton`; an orbit that is not of
/// index one is an error rather than a fall back to the saddle.
pub fn find_instanton_from<P: Pes>(
    coeff: &[f64],
    k: usize,
    beta: f64,
    masses: &[f64],
    motion: crate::spectral::ExternalMotion,
    e_ts: f64,
    pes: &mut P,
    counter: &mut CallCounter,
    tol: f64,
) -> Result<Instanton, SiError> {
    solve_orbit(
        &OrbitSeed::Orbit { coeff, k },
        &OrbitFrame { masses, motion },
        e_ts,
        beta,
        pes,
        counter,
        tol,
    )
}

/// Smallest power of two not below `4 * dealias_M(k)`.
pub fn fluctuation_nq(k_count: usize) -> usize {
    let need = 4 * dealias_m(k_count);
    let mut nq = 2usize;
    while nq < need {
        nq *= 2;
    }
    nq
}

#[cfg(test)]
mod stall_ratio_tests {
    #[test]
    fn default_stall_ratio_is_four_fifths() {
        assert_eq!(super::OrbitOptions::default().stall_ratio, 0.8);
        assert_eq!(
            super::OrbitOptions::default().stall_ratio.to_bits(),
            0x3FE999999999999A
        );
    }
}

#[cfg(test)]
mod orbit_options_tests {
    use super::*;
    use crate::doublewell::{coupled_masses, CoupledWell};
    use crate::hill::action_tolerance;

    fn rungs(count: usize, sqrt_spacing: bool, seed: f64, beta: f64) -> Vec<f64> {
        let options = OrbitOptions {
            rungs: count,
            sqrt_spacing,
            ..Default::default()
        };
        rung_periods(seed, beta, 1_000.0, &options)
    }

    #[test]
    fn the_rungs_divide_the_period_or_its_root() {
        assert_eq!(rungs(2, false, 1_100.0, 2_600.0), [1_850.0, 2_600.0]);
        // The roots of the distance to the crossover are 10, 20, 30 and 40.
        let equal_roots = rungs(3, true, 1_100.0, 2_600.0);
        for (got, want) in equal_roots.iter().zip([1_400.0, 1_900.0, 2_600.0]) {
            assert!((got - want).abs() <= 4.0 * f64::EPSILON * want, "{got}");
        }
        for sqrt_spacing in [false, true] {
            for count in [0, 1] {
                assert_eq!(rungs(count, sqrt_spacing, 1_100.0, 2_600.0), [2_600.0]);
            }
        }
    }

    #[test]
    fn the_rungs_of_a_short_interval_stay_inside_it() {
        for seed in [1_001.0_f64, 1_234.567, 1_999.999] {
            for beta in [
                f64::from_bits(seed.to_bits() + 1),
                f64::from_bits(seed.to_bits() + 3),
                seed + 1e-9,
            ] {
                for sqrt_spacing in [false, true] {
                    let periods = rungs(5, sqrt_spacing, seed, beta);
                    assert_eq!(periods.len(), 5);
                    assert_eq!(periods[4], beta);
                    let mut previous = seed;
                    for period in periods {
                        assert!(previous <= period && period <= beta, "{previous} {period}");
                        previous = period;
                    }
                }
            }
        }
    }

    /// The coupled double well at two and a half times its crossover period.
    struct Well {
        masses: Vec<f64>,
        e_ts: f64,
        rayleigh: f64,
        beta: f64,
    }

    const SADDLE: [f64; 2] = [0.0, 0.0];
    const MODE: [f64; 2] = [1.0, 0.0];

    impl Well {
        fn new() -> Self {
            let masses = coupled_masses();
            let mut pes = CoupledWell::new(1.0);
            let e_ts = pes.evaluate(&SADDLE, 1, 2, 0).energy[0];
            let curvature = pes.product(&SADDLE, &MODE).expect("saddle curvature");
            assert_eq!(curvature[1], 0.0, "the first coordinate is a normal mode");
            let rayleigh = curvature[0];
            let beta = 2.5 * crossover_beta(&MODE, &masses, rayleigh).expect("crossover");
            Self {
                masses,
                e_ts,
                rayleigh,
                beta,
            }
        }

        fn solve(&self, options: &OrbitOptions) -> (Result<Instanton, SiError>, CallCounter) {
            let mut counter = CallCounter::default();
            let orbit = solve_orbit_with(
                &OrbitSeed::Saddle {
                    x_ts: &SADDLE,
                    rayleigh: self.rayleigh,
                    mode: &MODE,
                },
                &OrbitFrame {
                    masses: &self.masses,
                    motion: spectral::ExternalMotion::None,
                },
                self.e_ts,
                self.beta,
                &mut CoupledWell::new(1.0),
                &mut counter,
                action_tolerance(),
                options,
            );
            (orbit, counter)
        }

        /// The action and the projected residual of an orbit.
        fn measure(&self, orbit: &Instanton) -> (f64, f64) {
            let (k, beta, masses) = (orbit.k_count, self.beta, &self.masses);
            let m = dealias_m(k);
            let mut pes = CoupledWell::new(1.0);
            let mut counter = CallCounter::default();
            let potential = galerkin::potential_integral(
                &orbit.coeff,
                k,
                beta,
                &mut pes,
                &mut counter,
                self.e_ts,
                m,
            )
            .expect("potential");
            let (kinetic, _) = spectral::kinetic_integrals(&orbit.coeff, k, 2, beta, masses);
            let g = galerkin::galerkin_cc(
                &orbit.coeff,
                k,
                beta,
                masses,
                &mut pes,
                &mut counter,
                false,
                m,
            )
            .expect("residual");
            let (_, norm) = galerkin::projected_residual(&g.residual, k, 2, &[], 0, masses)
                .expect("residual norm");
            (potential + kinetic, norm)
        }
    }

    #[test]
    fn every_choice_returns_an_orbit_at_the_requested_tolerance() {
        let well = Well::new();
        let tol = action_tolerance();
        let default = OrbitOptions::default();
        let (orbit, _) = well.solve(&default);
        let (action, _) = well.measure(&orbit.expect("default orbit"));
        for options in [
            default,
            OrbitOptions {
                rungs: 5,
                ..default
            },
            OrbitOptions {
                sqrt_spacing: true,
                ..default
            },
            OrbitOptions {
                rung_factor: 1.0,
                ..default
            },
            OrbitOptions {
                root_predictor: true,
                ..default
            },
            OrbitOptions {
                secant_jacobian: true,
                ..default
            },
            OrbitOptions {
                carry_hessians: true,
                ..default
            },
        ] {
            let (orbit, counter) = well.solve(&options);
            let orbit = orbit.expect("orbit");
            let (value, residual) = well.measure(&orbit);
            eprintln!(
                "{options:?}: {} cosines, action {value:.12e} ({:+.1e}), residual {residual:.1e}, gradients {} products {}",
                orbit.k_count,
                value - action,
                counter.gradient,
                counter.hessian
            );
            assert_eq!(orbit.index, 1);
            assert!(residual <= tol, "{options:?}: residual {residual:e}");
            // Either action is within the tolerance of the converged one.
            assert!(
                (value - action).abs() <= 2.0 * tol,
                "{options:?}: action {value} {action}"
            );
        }
    }

    /// The action of the solution less the action of a moved orbit, against
    /// half the product of residual and correction. The remainder is of third
    /// order in the step, so a tenth of the step leaves a tenth of the share.
    #[test]
    fn the_action_changes_by_half_the_residual_along_the_correction() {
        let well = Well::new();
        let (orbit, _) = well.solve(&OrbitOptions::default());
        let mut orbit = orbit.expect("coupled well orbit");
        let (settled, _) = well.measure(&orbit);
        let left = orbit.action_change.expect("a solved orbit has a residual");
        assert!(left.abs() < 1e-12 * settled.abs(), "{left:e}");

        let solution = orbit.coeff.clone();
        let mut share = |size: f64| {
            for (i, (c, at)) in orbit.coeff.iter_mut().zip(&solution).enumerate() {
                *c = at + size * (0.7 * i as f64).cos() / (1.0 + i as f64);
            }
            let change = settled - well.measure(&orbit).0;
            let at = linearize_orbit(
                &orbit.coeff,
                orbit.k_count,
                well.beta,
                &well.masses,
                spectral::ExternalMotion::None,
                &mut CoupledWell::new(1.0),
                &mut CallCounter::default(),
                true,
            )
            .expect("linearization of the moved orbit");
            (at.action_change / change - 1.0).abs()
        };
        let (coarse, fine) = (share(1e-2), share(1e-3));
        assert!(coarse < 0.1, "{coarse:e}");
        assert!(fine < 0.3 * coarse, "{fine:e} against {coarse:e}");
    }

    #[test]
    fn a_rung_factor_below_one_is_refused_before_the_surface_is_asked() {
        let well = Well::new();
        for rung_factor in [0.5, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            let (orbit, counter) = well.solve(&OrbitOptions {
                rung_factor,
                ..Default::default()
            });
            assert!(matches!(orbit, Err(SiError::Value(_))), "{rung_factor}");
            assert_eq!((counter.gradient, counter.hessian), (0, 0));
        }
    }
}

#[cfg(test)]
mod bracket_trial_tests {
    use super::bracket_trial;

    const LO: f64 = 1.0;
    const HI: f64 = 2.0;
    const RESOLUTION: f64 = 1.0e-2;
    const MIDPOINT: f64 = 1.5;

    #[test]
    fn an_interior_secant_is_taken_as_is() {
        assert_eq!(bracket_trial(LO, HI, RESOLUTION, [None, Some(1.3)]), 1.3);
        assert_eq!(
            bracket_trial(LO, HI, RESOLUTION, [Some(1.7), Some(1.3)]),
            1.7
        );
    }

    #[test]
    fn a_rejected_same_side_secant_defers_to_regula_falsi() {
        assert_eq!(
            bracket_trial(LO, HI, RESOLUTION, [Some(2.5), Some(1.3)]),
            1.3
        );
    }

    #[test]
    fn equal_secant_weights_fall_back_to_the_midpoint() {
        let w = -0.25;
        let secant = (LO * w - HI * w) / (w - w);
        assert!(!secant.is_finite());
        assert_eq!(
            bracket_trial(LO, HI, RESOLUTION, [None, Some(secant)]),
            MIDPOINT
        );
        assert_eq!(
            bracket_trial(LO, HI, RESOLUTION, [Some(f64::NAN), Some(secant)]),
            MIDPOINT
        );
    }

    #[test]
    fn proposals_on_or_outside_the_bracket_fall_back_to_the_midpoint() {
        for p in [LO, HI, LO - 0.5, HI + 0.5] {
            assert_eq!(bracket_trial(LO, HI, RESOLUTION, [None, Some(p)]), MIDPOINT);
        }
    }

    #[test]
    fn proposals_within_the_resolution_of_an_end_fall_back_to_the_midpoint() {
        let hugging_lo = LO + 0.5 * RESOLUTION;
        let hugging_hi = HI - 0.5 * RESOLUTION;
        assert_eq!(
            bracket_trial(LO, HI, RESOLUTION, [Some(hugging_lo), Some(hugging_hi)]),
            MIDPOINT
        );
        let interior = LO + 2.0 * RESOLUTION;
        assert_eq!(
            bracket_trial(LO, HI, RESOLUTION, [None, Some(interior)]),
            interior
        );
    }

    #[test]
    fn a_bracket_narrower_than_twice_the_resolution_admits_only_the_midpoint() {
        let resolution = 0.5 * (HI - LO);
        assert_eq!(
            bracket_trial(LO, HI, resolution, [None, Some(1.25)]),
            MIDPOINT
        );
    }

    #[test]
    fn exact_binary_resolution_boundaries_fall_back_to_the_midpoint() {
        let lo = 1.0;
        let hi = 2.0;
        let resolution = 0.125;
        let midpoint = 1.5;
        assert_eq!(
            bracket_trial(lo, hi, resolution, [None, Some(1.125)]),
            midpoint
        );
        assert_eq!(
            bracket_trial(lo, hi, resolution, [None, Some(1.875)]),
            midpoint
        );
        assert_eq!(
            bracket_trial(lo, hi, resolution, [Some(1.125), Some(1.25)]),
            1.25
        );
        assert_eq!(
            bracket_trial(lo, hi, resolution, [Some(1.875), Some(1.25)]),
            1.25
        );
    }
}

#[cfg(test)]
mod secant_amplitude_tests {
    use crate::counter::CallCounter;
    use crate::pes::{Pes, PesDeriv};

    /// Binary64 value of 14/5, the triple root of the cubic slope.
    const ROOT: f64 = 2.8;
    /// `cc_project` scales bin 1 by `beta / (2 m)`. Here `beta` is 1 and
    /// `dealias_m(2)` is 4, so the scale is 1/8. The unnormalized length-8 FFT
    /// of an impulse in the first sample copies that sample into every bin.
    const PROJECT_SCALE: f64 = 8.0;

    /// Massless mode. The mode-1 residual is then the projected force alone:
    /// adding `mass * omega^2 * (beta/2) * amplitude` cannot recover a cubic
    /// in binary64, because that kinetic term is many orders larger than the
    /// cubic near the root. The gradient is the impulse above, so the measured
    /// slope is `(x_0 - 14/5)^3`, and synthesis of coefficient `(0, A)` places
    /// `A` in `x_0`.
    struct Cubic;

    impl Pes for Cubic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, deriv: u8) -> PesDeriv {
            let amplitude = xs[0];
            let desired = (amplitude - ROOT).powi(3);
            let gradient = if deriv >= 1 {
                let mut samples = vec![0.0; xs.len()];
                samples[0] = desired * PROJECT_SCALE;
                Some(samples)
            } else {
                None
            };
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient,
                hessian: None,
            }
        }
    }

    #[test]
    fn secant_root_of_the_cubic_is_the_illinois_midpoint() {
        // The root finder and bracket are passed in, not set process-wide:
        // a parallel test solving an orbit must not see them.
        let beta = 1.0;
        let masses = [0.0];
        let mode = [1.0];
        let x_ts = [0.0];
        let rayleigh = -100.0;
        let tol = 1.0e-2;
        let lo0 = 1.0;
        let hi0 = 3.0;
        let slope = |amp: f64| (amp - ROOT).powi(3);
        let mut pes = Cubic;
        let mut counter = CallCounter::default();
        let got = super::bracket_amplitude_with(
            super::AmplitudeRoot::Secant,
            Some((lo0, slope(lo0), hi0, slope(hi0))),
            &x_ts,
            &mode,
            &masses,
            beta,
            rayleigh,
            &mut pes,
            &mut counter,
            tol,
        )
        .expect("secant bracket");
        // Binary64 Illinois regula falsi on f(a) = (a - 14/5)^3 from [1, 3]
        // at tolerance 1e-2, computed apart from this crate. A proposal is
        // kept only when it is finite and farther than
        // tol / max(-f(lo), f(hi)) from both ends; otherwise the step is the
        // midpoint. The same-side secant is tried before the endpoint secant.
        // Seventeen steps stop on the width-times-slope test, while the
        // bracket is still wider than two percent of the upper end. The seed
        // is the midpoint of [2.5803442563892496, 2.8061077215877135].
        assert_eq!(got, 2.6932259889884813);
    }
}

#[cfg(test)]
mod surrogate_fallback_tests {
    use super::{surrogate_orbit, OrbitSeed};
    use crate::counter::CallCounter;
    use crate::error::SiError;
    use crate::pes::{DirectionalProduct, Pes, PesDeriv, Phase};

    /// Positive well on the surrogate, same well plus a constant force on the
    /// true surface. The surrogate orbit is the minimum (index 0) and the true
    /// residual stays large, which is the stall the direct solver is meant to finish.
    struct BiasedWell {
        phase: Phase,
    }

    impl Pes for BiasedWell {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let curvature = 1.0;
            let bias = if self.phase == Phase::Orbit { 1.0 } else { 0.0 };
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for (geometry, point) in xs.chunks_exact(n_dof).take(n_geom).enumerate() {
                for (coordinate, &value) in point.iter().enumerate() {
                    let slot = geometry * n_dof + coordinate;
                    energy[geometry] += 0.5 * curvature * value * value + bias * value;
                    gradient[slot] = curvature * value + bias;
                    hessian[slot * n_dof + coordinate] = curvature;
                }
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: (deriv >= 2).then_some(hessian),
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let curvature = 1.0;
            Ok(DirectionalProduct {
                value: v.iter().map(|value| curvature * value).collect(),
                cubic: vec![0.0; x.len()],
                quartic: vec![0.0; x.len()],
                ops: x.len() as u64,
                scale: curvature,
            })
        }

        fn set_phase(&mut self, phase: Phase) {
            self.phase = phase;
        }
    }

    #[test]
    fn an_unconverged_surrogate_with_the_wrong_index_still_returns_ok() {
        let coeff = [0.0, 0.0];
        let masses = [1.0];
        let mut pes = BiasedWell {
            phase: Phase::Saddle,
        };
        let mut counter = CallCounter::default();
        let tol = 1.0e-6;
        let (instanton, gmax) = surrogate_orbit(
            &OrbitSeed::Orbit {
                coeff: &coeff,
                k: 2,
            },
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            1.0,
            &mut pes,
            &mut counter,
            tol,
            2,
            &super::OrbitOptions::default(),
            |_, _, _| {},
        )
        .expect("an unconverged surrogate must stay Ok so the direct fallback can run");
        assert!(
            gmax > tol,
            "the true residual {gmax} must stay above the tolerance {tol}"
        );
        assert_ne!(
            instanton.index, 1,
            "the surrogate index must stay off one so certification would have refused it"
        );
    }
}

#[cfg(test)]
mod crossover_tests {
    use super::{
        certify_returned_orbit, cosine_morse_index, crossover_beta, find_instanton,
        find_instanton_continue, find_instanton_from, quartic_period_floor, unstable_curvature,
        HALVING, Instanton,
    };
    use crate::counter::CallCounter;
    use crate::error::SiError;
    use crate::hill::action_tolerance;
    use crate::pes::{DirectionalProduct, Pes, PesDeriv};
    use crate::spectral::PI;

    fn quartic_coefficient<P: Pes>(
        x_ts: &[f64],
        mode: &[f64],
        pes: &mut P,
    ) -> Result<Option<f64>, SiError> {
        super::quartic_coefficient(x_ts, mode, pes, &mut CallCounter::default())
    }

    fn instanton_seed_beta<P: Pes>(
        x_ts: &[f64],
        rayleigh: f64,
        mode: &[f64],
        masses: &[f64],
        beta: f64,
        pes: &mut P,
        tol: f64,
    ) -> Result<f64, SiError> {
        let counter = &mut CallCounter::default();
        super::instanton_seed_beta(x_ts, rayleigh, mode, masses, beta, pes, counter, tol)
    }

    struct CountingWell {
        inner: crate::doublewell::DoubleWell,
        hessian_points: u64,
    }

    struct Quadratic {
        curvature: f64,
    }

    impl Pes for Quadratic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for (geometry, point) in xs.chunks_exact(n_dof).take(n_geom).enumerate() {
                for (coordinate, &value) in point.iter().enumerate() {
                    let slot = geometry * n_dof + coordinate;
                    energy[geometry] += 0.5 * self.curvature * value * value;
                    gradient[slot] = self.curvature * value;
                    hessian[slot * n_dof + coordinate] = self.curvature;
                }
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: (deriv >= 2).then_some(hessian),
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: v.iter().map(|value| self.curvature * value).collect(),
                cubic: vec![0.0; x.len()],
                quartic: vec![0.0; x.len()],
                ops: x.len() as u64,
                scale: self.curvature.abs(),
            })
        }
    }

    impl Pes for CountingWell {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            if deriv >= 2 {
                self.hessian_points += n_geom as u64;
            }
            self.inner.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let product = self.inner.directional(x, v)?;
            self.hessian_points += 1;
            Ok(product)
        }
    }

    #[test]
    fn a_colder_period_is_further_below_the_crossover() {
        let mode = [1.0];
        let masses = [1.0];
        let rayleigh = -0.16;
        let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
        let warm = beta_c + beta_c;
        let cold = warm + warm;
        let curv_warm = unstable_curvature(&mode, &masses, warm, rayleigh);
        let curv_cold = unstable_curvature(&mode, &masses, cold, rayleigh);
        let above = unstable_curvature(&mode, &masses, beta_c * 0.5, rayleigh);
        assert!(
            above > 0.0,
            "half the crossover period is above it: {above}"
        );
        assert!(
            curv_warm < 0.0,
            "twice the crossover period is below it: {curv_warm}"
        );
        assert!(
            curv_cold < curv_warm,
            "colder curvature {curv_cold} is not below the warmer one {curv_warm}"
        );
    }

    #[test]
    fn a_cold_double_well_is_not_reported_as_above_the_crossover() {
        let mut pes = CountingWell {
            inner: crate::doublewell::DoubleWell::new(1.0),
            hessian_points: 0,
        };
        let x = [0.0];
        let mode = [1.0];
        let masses = [1.0];
        let product = pes.directional(&x, &mode).expect("product");
        let rayleigh = product.value[0];
        pes.hessian_points = 0;
        let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
        let cold = beta_c + beta_c + beta_c + beta_c;
        let mut counter = crate::counter::CallCounter::default();
        match find_instanton(
            &x,
            1.0,
            rayleigh,
            &mode,
            &masses,
            crate::spectral::ExternalMotion::None,
            cold,
            &mut pes,
            &mut counter,
            action_tolerance(),
        ) {
            Ok(instanton) => {
                assert_eq!(instanton.index, 1);
                assert!(!instanton.newton.is_empty());
                assert!(std::ptr::eq(
                    instanton.newton_history(),
                    instanton.newton.as_slice()
                ));
                let last = instanton
                    .newton
                    .last()
                    .expect("the orbit took a Newton step");
                assert!(last.accepted);
                assert!(last.residual_norm.is_finite());
                assert!(last.residual_norm <= last.tolerance);
                assert_eq!(
                    last.linear_residual,
                    crate::newton::LinearResidual::Factored
                );
                assert_eq!(last.krylov_iterations, 0);
            }
            Err(err) => {
                let text = err.to_string();
                assert!(
                    !text.contains("not below the crossover"),
                    "a period four times the crossover was reported as above it: {text}"
                );
            }
        }
        assert_eq!(
            pes.hessian_points, counter.hessian,
            "every product of the search is counted, the saddle quartic jet too"
        );
    }

    /// A period just above `2^n β_c` still has an index-one orbit. One extra
    /// halving leaves the saddle seed on the crossover, and the bracket then
    /// has no falling cosine.
    #[test]
    fn a_period_just_above_a_doubled_crossover_still_has_an_orbit() {
        let mut pes = crate::doublewell::DoubleWell::new(1.0);
        let x = [0.0];
        let mode = [1.0];
        let masses = [1.0];
        let product = pes.directional(&x, &mode).expect("product");
        let rayleigh = product.value[0];
        let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
        let tol = action_tolerance();
        let beta = (beta_c + beta_c) * (1.0 + 1.0e-8);
        let mut counter = crate::counter::CallCounter::default();
        let instanton = find_instanton(
            &x,
            1.0,
            rayleigh,
            &mode,
            &masses,
            crate::spectral::ExternalMotion::None,
            beta,
            &mut pes,
            &mut counter,
            tol,
        )
        .expect("orbit just above twice the crossover");
        assert_eq!(instanton.index, 1);
        assert!(instanton.newton.iter().any(|step| step.accepted));
        assert!(instanton.coeff.iter().all(|value| value.is_finite()));
        assert!(instanton.coeff.iter().any(|value| *value != 0.0));
    }

    /// The bottom of a well solves the orbit equation at every period. A
    /// prediction that lands there has left the branch.
    #[test]
    fn a_step_that_ends_at_rest_is_shortened() {
        use super::{
            at_rest, continue_in_beta, BetaBranch, ConvergenceCriteria, CosineSolve, OrbitOptions,
            OrbitTarget,
        };

        let mut pes = crate::doublewell::DoubleWell::new(1.0);
        let masses = [1.0];
        let motion = crate::spectral::ExternalMotion::None;
        let product = pes.directional(&[0.0], &[1.0]).expect("product");
        let rayleigh = product.value[0];
        let from = 1.5 * crossover_beta(&[1.0], &masses, rayleigh).expect("crossover");
        let to = 2.0 * from;
        let tol = action_tolerance();
        let mut counter = crate::counter::CallCounter::default();
        let mut solve = |beta| {
            find_instanton(
                &[0.0],
                1.0,
                rayleigh,
                &[1.0],
                &masses,
                motion,
                beta,
                &mut pes,
                &mut counter,
                tol,
            )
            .expect("orbit")
        };
        let (orbit, direct) = (solve(from), solve(to));
        let well = |mode: usize| if mode == 0 { 5.1 } else { 0.0 };
        let start = CosineSolve {
            tangent: (0..orbit.k_count)
                .map(|mode| (well(mode) - orbit.coeff[mode]) / (to - from))
                .collect(),
            coeff: orbit.coeff,
            k_count: orbit.k_count,
            index: orbit.index,
            correction: orbit.correction,
            action_change: 0.0,
            newton: Vec::new(),
            hessians: orbit.hessians.expect("hessians"),
        };
        let branch = BetaBranch {
            masses: &masses,
            motion,
            pes: &mut pes,
            counter: &mut counter,
            criteria: ConvergenceCriteria {
                e_ts: 1.0,
                tol,
                target: OrbitTarget::Action,
                options: OrbitOptions::default(),
            },
            require_index: true,
            crossover: None,
            newton: Vec::new(),
        };
        let reached = continue_in_beta(branch, start, from, &[to], 1.0).expect("orbit at `to`");
        assert_eq!(reached.index, 1);
        assert!(!at_rest(&reached.coeff, &direct.coeff, &masses));
        let spread = |coeff: &[f64]| coeff[1].abs();
        assert!((spread(&reached.coeff) - spread(&direct.coeff)).abs() < 1e-3);
    }

    #[test]
    fn eckart_just_above_a_doubled_crossover_still_has_an_orbit() {
        let barrier = crate::quantum_rate::Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let x = [0.0];
        let mode = [1.0];
        let masses = [barrier.mass];
        let rayleigh = -2.0 * barrier.barrier / (barrier.width * barrier.width);
        let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
        let tol = action_tolerance();
        let beta = (beta_c + beta_c) * (1.0 + 1.0e-8);
        let mut pes = barrier;
        let mut counter = crate::counter::CallCounter::default();
        let instanton = find_instanton(
            &x,
            pes.barrier,
            rayleigh,
            &mode,
            &masses,
            crate::spectral::ExternalMotion::None,
            beta,
            &mut pes,
            &mut counter,
            tol,
        )
        .expect("Eckart orbit just above twice the crossover");
        assert_eq!(instanton.index, 1);
        assert!(instanton.newton.iter().any(|step| step.accepted));
        assert!(instanton.coeff.iter().all(|value| value.is_finite()));
        assert!(instanton.coeff.iter().any(|value| *value != 0.0));
    }

    /// `DoubleWell::new(v0)` keeps `rayleigh = -4/25` and lowers the barrier
    /// with `v0`. At `v0 = 1e-8` the tolerance opening is still rising at
    /// `1.25 β_c` and the index-one orbit sits at one continuation halving,
    /// `1.5 β_c`. A cutoff of `sqrt(tol)` pulls into the rising side.
    #[test]
    fn a_shallower_quartic_keeps_the_seed_above_its_window() {
        for v0 in [1.0e-6, 1.0e-8] {
            let mut pes = crate::doublewell::DoubleWell::new(v0);
            let x = [0.0];
            let mode = [1.0];
            let masses = [1.0];
            let product = pes.directional(&x, &mode).expect("product");
            let rayleigh = product.value[0];
            let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
            let beta = (beta_c + beta_c) * (1.0 + 1.0e-8);
            let mut counter = crate::counter::CallCounter::default();
            let instanton = find_instanton(
                &x,
                v0,
                rayleigh,
                &mode,
                &masses,
                crate::spectral::ExternalMotion::None,
                beta,
                &mut pes,
                &mut counter,
                action_tolerance(),
            )
            .expect("shallow quartic orbit");
            assert_eq!(instanton.index, 1);
            assert!(instanton.newton.iter().any(|step| step.accepted));
            assert!(instanton.coeff.iter().all(|value| value.is_finite()));
            assert!(instanton.coeff.iter().any(|value| *value != 0.0));
        }
    }

    /// At `v0 = 1e-9` and `v0 = 1e-12` the same doubled period is below the
    /// quartic window: the barrier action is too small for the tolerance
    /// opening to fall anywhere in `(β_c, 2 β_c]`.
    #[test]
    fn a_shallow_quartic_at_twice_the_crossover_is_refused() {
        for v0 in [1.0e-9, 1.0e-12] {
            let mut pes = crate::doublewell::DoubleWell::new(v0);
            let x = [0.0];
            let mode = [1.0];
            let masses = [1.0];
            let product = pes.directional(&x, &mode).expect("product");
            let rayleigh = product.value[0];
            let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
            let beta = (beta_c + beta_c) * (1.0 + 1.0e-8);
            let mut counter = crate::counter::CallCounter::default();
            assert!(matches!(
                find_instanton(
                    &x,
                    v0,
                    rayleigh,
                    &mode,
                    &masses,
                    crate::spectral::ExternalMotion::None,
                    beta,
                    &mut pes,
                    &mut counter,
                    action_tolerance(),
                ),
                Err(crate::error::SiError::Runtime(_))
            ));
        }
    }

    #[test]
    fn a_non_finite_period_or_tolerance_is_refused() {
        let mut pes = crate::doublewell::DoubleWell::new(1.0);
        let x = [0.0];
        let mode = [1.0];
        let masses = [1.0];
        let product = pes.directional(&x, &mode).expect("product");
        let rayleigh = product.value[0];
        let tol = action_tolerance();
        let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
        for (beta, trial) in [(f64::INFINITY, tol), (beta_c + beta_c, f64::NAN)] {
            let mut counter = crate::counter::CallCounter::default();
            assert!(matches!(
                find_instanton(
                    &x,
                    1.0,
                    rayleigh,
                    &mode,
                    &masses,
                    crate::spectral::ExternalMotion::None,
                    beta,
                    &mut pes,
                    &mut counter,
                    trial
                ),
                Err(crate::error::SiError::Value(_))
            ));
        }
        let beta = beta_c + beta_c;
        for (energy, curvature) in [
            (f64::NAN, rayleigh),
            (f64::INFINITY, rayleigh),
            (f64::NEG_INFINITY, rayleigh),
            (1.0, f64::NAN),
            (1.0, f64::INFINITY),
            (1.0, f64::NEG_INFINITY),
        ] {
            let mut counter = crate::counter::CallCounter::default();
            assert!(matches!(
                find_instanton(
                    &x,
                    energy,
                    curvature,
                    &mode,
                    &masses,
                    crate::spectral::ExternalMotion::None,
                    beta,
                    &mut pes,
                    &mut counter,
                    tol,
                ),
                Err(crate::error::SiError::Value(_))
            ));
        }
    }

    /// At `beta = 2 * window` one halving lands on the floor, where the opening
    /// slope is zero and the bracket refuses. The seed has to come back up by
    /// one continuation step.
    #[test]
    fn twice_the_quartic_window_stays_strictly_above_it() {
        for v0 in [1.0e-3, 1.0e-6] {
            let mut pes = crate::doublewell::DoubleWell::new(v0);
            let x = [0.0];
            let mode = [1.0];
            let masses = [1.0];
            let rayleigh = pes.directional(&x, &mode).expect("product").value[0];
            let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
            let tol = action_tolerance();
            let c4 = quartic_coefficient(&x, &mode, &mut pes)
                .expect("jet")
                .expect("quartic");
            let window = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("window");
            let beta = window + window;
            let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut pes, tol)
                .expect("seed");
            assert!(
                seed > window,
                "v0 {v0:e} seed {seed:.8e} is not above window {window:.8e}"
            );
            let mut counter = crate::counter::CallCounter::default();
            let instanton = find_instanton(
                &x,
                v0,
                rayleigh,
                &mode,
                &masses,
                crate::spectral::ExternalMotion::None,
                beta,
                &mut pes,
                &mut counter,
                tol,
            )
            .expect("orbit above its window");
            assert_eq!(instanton.index, 1);
            assert!(instanton.newton.iter().any(|step| step.accepted));
        }
    }

    /// Eckart's quartic is steeper than the pure quartic of the same barrier
    /// height, so the falling period sits higher. `3e-5` and `4.5e-5` above
    /// the crossover are past the barrier-height floor and short of the
    /// surface floor.
    #[test]
    fn eckart_window_follows_its_own_quartic() {
        let mut pes = crate::quantum_rate::Eckart::from_opacity(12.0, 300.0).expect("eckart");
        let x = [0.0];
        let mode = [1.0];
        let masses = [1.0];
        let rayleigh = pes.directional(&x, &mode).expect("product").value[0];
        let e_ts = pes.evaluate(&x, 1, 1, 0).energy[0];
        let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
        let tol = action_tolerance();
        let c4 = quartic_coefficient(&x, &mode, &mut pes)
            .expect("jet")
            .expect("quartic");
        let window = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("window");
        let nominal_c4 = rayleigh * rayleigh / (16.0 * e_ts);
        let nominal = quartic_period_floor(beta_c, nominal_c4, rayleigh, tol).expect("nominal");
        assert!(
            nominal < beta_c * (1.0 + 3.0e-5),
            "barrier-height floor {nominal:.8e} is not below 3e-5"
        );
        assert!(
            window > beta_c * (1.0 + 4.5e-5),
            "surface floor {window:.8e} does not cover 4.5e-5"
        );
        for delta in [3.0e-5, 4.5e-5] {
            let beta = beta_c * (1.0 + delta);
            let mut counter = crate::counter::CallCounter::default();
            assert!(matches!(
                find_instanton(
                    &x,
                    e_ts,
                    rayleigh,
                    &mode,
                    &masses,
                    crate::spectral::ExternalMotion::None,
                    beta,
                    &mut pes,
                    &mut counter,
                    tol,
                ),
                Err(crate::error::SiError::Runtime(_))
            ));
        }
        // Twice the barrier-height floor. A scheduler that treats that floor
        // as the window lands on it and the opening slope does not fall.
        let beta = nominal + nominal;
        let seed =
            instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut pes, tol).expect("seed");
        assert!(seed > window);
        let mut counter = crate::counter::CallCounter::default();
        let instanton = find_instanton(
            &x,
            e_ts,
            rayleigh,
            &mode,
            &masses,
            crate::spectral::ExternalMotion::None,
            beta,
            &mut pes,
            &mut counter,
            tol,
        )
        .expect("Eckart orbit above its window");
        assert_eq!(instanton.index, 1);
    }

    /// A constant added to every energy. Derivatives are the inner surface's.
    struct Shifted<P> {
        inner: P,
        shift: f64,
    }

    impl<P: Pes> Pes for Shifted<P> {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            let mut got = self.inner.evaluate(xs, n_geom, n_dof, deriv);
            for value in &mut got.energy {
                *value += self.shift;
            }
            got
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, crate::error::SiError> {
            self.inner.directional(x, v)
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.inner.spatial_dimension()
        }

        fn periodic(&self) -> bool {
            self.inner.periodic()
        }

        fn rigid_symmetry(
            &self,
            x: &[f64],
            masses: &[f64],
        ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
            self.inner.rigid_symmetry(x, masses)
        }
    }

    fn orbit_action<P: Pes>(
        instanton: &super::Instanton,
        beta: f64,
        masses: &[f64],
        e_ts: f64,
        pes: &mut P,
        counter: &mut crate::counter::CallCounter,
    ) -> f64 {
        let d = masses.len();
        let m = crate::galerkin::dealias_m(instanton.k_count);
        let (kinetic, _) = crate::spectral::kinetic_integrals(
            &instanton.coeff,
            instanton.k_count,
            d,
            beta,
            masses,
        );
        let potential = crate::galerkin::potential_integral(
            &instanton.coeff,
            instanton.k_count,
            beta,
            pes,
            counter,
            e_ts,
            m,
        )
        .expect("orbit action");
        potential + kinetic
    }

    /// Shifting the energy zero leaves the seed, the orbit and its action alone.
    ///
    /// The offsets run from `10^6` down through zero and back up. On the
    /// shallow well that is `10^14` times the barrier, and the negative
    /// offsets put the saddle energy below zero. The saddle energy passed
    /// in is the shifted surface's own value. The action is the instanton
    /// weight on the unshifted surface: the exponent of the rate.
    #[test]
    fn a_constant_energy_shift_leaves_the_orbit_and_the_rate() {
        let shifts = [-1.0e6, -1.0e3, -10.0, -1.0, 1.0, 1.0e3, 1.0e6];
        for v0 in [1.0, 1.0e-8] {
            let x = [0.0];
            let mode = [1.0];
            let masses = [1.0];
            let mut reference = crate::doublewell::DoubleWell::new(v0);
            let product = reference.directional(&x, &mode).expect("product");
            let rayleigh = product.value[0];
            let e_ts = reference.evaluate(&x, 1, 1, 0).energy[0];
            let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
            let beta = (beta_c + beta_c) * (1.0 + 1.0e-8);
            let tol = action_tolerance();
            let mut counter = crate::counter::CallCounter::default();
            let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut reference, tol)
                .expect("reference seed");
            let instanton = find_instanton(
                &x,
                e_ts,
                rayleigh,
                &mode,
                &masses,
                crate::spectral::ExternalMotion::None,
                beta,
                &mut reference,
                &mut counter,
                tol,
            )
            .expect("reference orbit");
            let mut rate_surface = crate::doublewell::DoubleWell::new(v0);
            let mut rate_counter = crate::counter::CallCounter::default();
            let action = orbit_action(
                &instanton,
                beta,
                &masses,
                e_ts,
                &mut rate_surface,
                &mut rate_counter,
            );
            for shift in shifts {
                let mut shifted = Shifted {
                    inner: crate::doublewell::DoubleWell::new(v0),
                    shift,
                };
                let shifted_energy = shifted.evaluate(&x, 1, 1, 0).energy[0];
                let shifted_seed =
                    instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut shifted, tol)
                        .expect("shifted seed");
                assert_eq!(
                    shifted_seed.to_bits(),
                    seed.to_bits(),
                    "v0 {v0:e} shift {shift:e} moved the seed"
                );
                let mut shifted_counter = crate::counter::CallCounter::default();
                let shifted_orbit = find_instanton(
                    &x,
                    shifted_energy,
                    rayleigh,
                    &mode,
                    &masses,
                    crate::spectral::ExternalMotion::None,
                    beta,
                    &mut shifted,
                    &mut shifted_counter,
                    tol,
                )
                .expect("shifted orbit");
                assert_eq!(shifted_orbit.index, instanton.index);
                assert_eq!(shifted_orbit.k_count, instanton.k_count);
                assert_eq!(shifted_orbit.coeff.len(), instanton.coeff.len());
                for (got, want) in shifted_orbit.coeff.iter().zip(instanton.coeff.iter()) {
                    let gap = (*got - *want).abs();
                    assert!(
                        gap <= tol,
                        "v0 {v0:e} shift {shift:e} moved a coefficient by {gap:e}"
                    );
                }
                let mut shifted_rate = crate::doublewell::DoubleWell::new(v0);
                let mut shifted_rate_counter = crate::counter::CallCounter::default();
                let shifted_action = orbit_action(
                    &shifted_orbit,
                    beta,
                    &masses,
                    e_ts,
                    &mut shifted_rate,
                    &mut shifted_rate_counter,
                );
                let action_gap = (shifted_action - action).abs();
                assert!(
                    action_gap <= tol,
                    "v0 {v0:e} shift {shift:e} moved the action by {action_gap:e}"
                );
            }
        }
    }

    /// Replaces the saddle quartic and forwards every other call.
    struct QuarticJet<P> {
        inner: P,
        quartic0: f64,
    }

    impl<P: Pes> Pes for QuarticJet<P> {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            self.inner.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, crate::error::SiError> {
            let mut jet = self.inner.directional(x, v)?;
            if !jet.quartic.is_empty() {
                jet.quartic[0] = self.quartic0;
            }
            Ok(jet)
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.inner.spatial_dimension()
        }

        fn periodic(&self) -> bool {
            self.inner.periodic()
        }

        fn rigid_symmetry(
            &self,
            x: &[f64],
            masses: &[f64],
        ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
            self.inner.rigid_symmetry(x, masses)
        }
    }

    fn flat_energy(n_geom: usize) -> crate::pes::PesDeriv {
        crate::pes::PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    /// Implements a jet whose evaluation fails.
    struct FailingJet;

    impl Pes for FailingJet {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            flat_energy(n_geom)
        }

        fn directional(
            &mut self,
            _x: &[f64],
            _v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, crate::error::SiError> {
            Err(crate::error::SiError::runtime("the jet evaluation failed"))
        }
    }

    /// Keeps the default `directional`.
    struct NoJet;

    impl Pes for NoJet {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            flat_energy(n_geom)
        }
    }

    /// Reports `H v` with an empty quartic, as `directional_force` does.
    struct EmptyQuartic;

    impl Pes for EmptyQuartic {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            flat_energy(n_geom)
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, crate::error::SiError> {
            let mut jet = crate::doublewell::DoubleWell::new(1.0).directional(x, v)?;
            jet.quartic.clear();
            Ok(jet)
        }
    }

    fn well() -> (f64, f64) {
        let mut pes = crate::doublewell::DoubleWell::new(1.0);
        let rayleigh = pes.directional(&[0.0], &[1.0]).expect("product").value[0];
        let beta_c = crossover_beta(&[1.0], &[1.0], rayleigh).expect("crossover");
        (rayleigh, beta_c)
    }

    fn jet(quartic0: f64) -> QuarticJet<crate::doublewell::DoubleWell> {
        QuarticJet {
            inner: crate::doublewell::DoubleWell::new(1.0),
            quartic0,
        }
    }

    fn ratio_is(seed: f64, beta_c: f64, want: f64) {
        let ratio = seed / beta_c;
        let gap = (ratio - want).abs();
        assert!(
            gap <= 1.0e-9,
            "seed/beta_c {ratio:.16e} is not {want:.16e} (gap {gap:.3e})"
        );
    }

    /// A NaN or infinite quartic is a typed refusal. A zero or negative
    /// quartic is an absent floor, and the seed is still built.
    #[test]
    fn a_non_finite_quartic_jet_is_refused() {
        let (rayleigh, beta_c) = well();
        let beta = beta_c + beta_c;
        let tol = action_tolerance();
        let mode = [1.0];
        let masses = [1.0];
        let x = [0.0];
        for quartic0 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut pes = jet(quartic0);
            assert!(matches!(
                quartic_coefficient(&x, &mode, &mut pes),
                Err(crate::error::SiError::Value(_))
            ));
            assert!(matches!(
                instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut pes, tol),
                Err(crate::error::SiError::Value(_))
            ));
            let mut counter = crate::counter::CallCounter::default();
            assert!(matches!(
                find_instanton(
                    &x,
                    1.0,
                    rayleigh,
                    &mode,
                    &masses,
                    crate::spectral::ExternalMotion::None,
                    beta,
                    &mut pes,
                    &mut counter,
                    tol,
                ),
                Err(crate::error::SiError::Value(_))
            ));
        }
        let mut flat = jet(0.0);
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut flat),
            Ok(None)
        ));
        let flat_seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut flat, tol)
            .expect("absent floor still seeds");
        ratio_is(flat_seed, beta_c, 1.5);
        let mut negative = jet(-1.0);
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut negative),
            Ok(None)
        ));
        let mut positive = jet(1.0);
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut positive),
            Ok(Some(_))
        ));
        let mut unit = jet(24.0);
        let c4 = quartic_coefficient(&x, &mode, &mut unit)
            .expect("jet")
            .expect("unit quartic");
        assert!(
            (c4 - 1.0).abs() <= 1.0e-15,
            "c4 {c4:.16e} is not the Taylor coefficient 1"
        );
        let window = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("window");
        let ratio = window / beta_c;
        let opening = (ratio * ratio - 1.0) * (ratio * ratio - 1.0) / (ratio * ratio * ratio);
        let want = 12.0 * tol * c4 / (rayleigh * rayleigh * beta_c);
        let gap = (opening - want).abs() / want;
        assert!(
            gap <= 1.0e-9,
            "window {window:.16e} opens at {opening:.16e}, not {want:.16e} (gap {gap:.3e})"
        );
        assert!(matches!(
            quartic_period_floor(beta_c, f64::NAN, rayleigh, tol),
            Err(crate::error::SiError::Value(_))
        ));
        assert!(matches!(
            quartic_period_floor(f64::INFINITY, 1.0, rayleigh, tol),
            Err(crate::error::SiError::Value(_))
        ));
        for (crossover, c4, curvature, tolerance) in [
            (beta_c, 0.0, rayleigh, tol),
            (beta_c, -1.0, rayleigh, tol),
            (beta_c, 1.0, 0.0, tol),
            (beta_c, 1.0, 1.0, tol),
            (0.0, 1.0, rayleigh, tol),
            (-beta_c, 1.0, rayleigh, tol),
            (beta_c, 1.0, rayleigh, 0.0),
            (beta_c, 1.0, rayleigh, -tol),
        ] {
            assert!(matches!(
                quartic_period_floor(crossover, c4, curvature, tolerance),
                Err(crate::error::SiError::Value(_))
            ));
        }
    }

    /// Replaces the saddle jet with one of the wrong length.
    struct ShortJet;

    impl Pes for ShortJet {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            flat_energy(n_geom)
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, crate::error::SiError> {
            let mut jet = crate::doublewell::DoubleWell::new(1.0).directional(x, v)?;
            jet.quartic.push(1.0);
            Ok(jet)
        }
    }

    /// A jet that fails, a jet of the wrong length and an empty mode are
    /// refused with their own error, so none of them is seeded on the schedule
    /// that ignores the floor. A surface without a jet and a jet that reports
    /// no fourth derivative carry no quartic and keep that schedule.
    #[test]
    fn an_unmeasured_quartic_is_refused_not_absent() {
        let (rayleigh, beta_c) = well();
        let beta = beta_c + beta_c;
        let tol = action_tolerance();
        let mode = [1.0];
        let masses = [1.0];
        let x = [0.0];
        let mut missing = FailingJet;
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut missing),
            Err(crate::error::SiError::Runtime(_))
        ));
        assert!(matches!(
            instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut missing, tol),
            Err(crate::error::SiError::Runtime(_))
        ));
        let mut counter = crate::counter::CallCounter::default();
        assert!(matches!(
            find_instanton(
                &x,
                1.0,
                rayleigh,
                &mode,
                &masses,
                crate::spectral::ExternalMotion::None,
                beta,
                &mut missing,
                &mut counter,
                tol,
            ),
            Err(crate::error::SiError::Runtime(_))
        ));
        let mut short = ShortJet;
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut short),
            Err(crate::error::SiError::Value(_))
        ));
        assert!(matches!(
            instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut short, tol),
            Err(crate::error::SiError::Value(_))
        ));
        let mut whole = crate::doublewell::DoubleWell::new(1.0);
        assert!(matches!(
            quartic_coefficient(&x, &[], &mut whole),
            Err(crate::error::SiError::Value(_))
        ));
        let mut none = NoJet;
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut none),
            Ok(None)
        ));
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut none, tol)
            .expect("no jet");
        ratio_is(seed, beta_c, 1.5);
        let mut empty = EmptyQuartic;
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut empty),
            Ok(None)
        ));
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut empty, tol)
            .expect("empty quartic");
        ratio_is(seed, beta_c, 1.5);
    }

    /// Halving stops on `2 β_c` and the pull stops on `1.5 β_c`. The zero
    /// quartic keeps the schedule free of the window.
    #[test]
    fn halving_and_pull_stop_on_their_boundaries() {
        let (rayleigh, beta_c) = well();
        let tol = action_tolerance();
        let mode = [1.0];
        let masses = [1.0];
        let x = [0.0];
        let mut pes = jet(0.0);
        let twice = beta_c + beta_c;
        let seed =
            instanton_seed_beta(&x, rayleigh, &mode, &masses, twice, &mut pes, tol).expect("twice");
        ratio_is(seed, beta_c, 1.5);
        let four = twice + twice;
        let seed =
            instanton_seed_beta(&x, rayleigh, &mode, &masses, four, &mut pes, tol).expect("four");
        ratio_is(seed, beta_c, 1.5);
        let three = twice + beta_c;
        let seed =
            instanton_seed_beta(&x, rayleigh, &mode, &masses, three, &mut pes, tol).expect("three");
        ratio_is(seed, beta_c, 1.5);
        let low = beta_c * 1.6;
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, low, &mut pes, tol)
            .expect("one pull");
        ratio_is(seed, beta_c, 1.3);
    }

    /// A pull whose ratio sits in the rounding band above `1.5` is the last
    /// pull. The high barrier restores a halving that landed under the window,
    /// so the band is visible.
    #[test]
    fn a_ratio_inside_the_halving_band_is_the_last_pull() {
        let (rayleigh, beta_c) = well();
        let tol = action_tolerance();
        let beta = (beta_c + beta_c) * (1.0 + 4.0 * f64::EPSILON);
        let mut pes = crate::doublewell::DoubleWell::new(1.0);
        let seed = instanton_seed_beta(&[0.0], rayleigh, &[1.0], &[1.0], beta, &mut pes, tol)
            .expect("band");
        let ratio = seed / beta_c;
        assert!(
            ratio > 1.4 && ratio < 1.6,
            "band ratio {ratio:.16e} left the one-halving neighbourhood"
        );
    }

    /// `beta = 2 * window − β_c` pulls exactly onto the floor. That pull is
    /// refused, so the seed stays at the requested period.
    #[test]
    fn a_pull_onto_the_window_stays_strictly_above_it() {
        let (rayleigh, beta_c) = well();
        let tol = action_tolerance();
        let x = [0.0];
        let mode = [1.0];
        let masses = [1.0];
        let mut lo_q = 1.0e4;
        let mut hi_q = 1.0e10;
        let mut picked: Option<(f64, f64)> = None;
        for _ in 0..60 {
            let mid = 0.5 * (lo_q + hi_q);
            let mut pes = jet(mid);
            let c4 = match quartic_coefficient(&x, &mode, &mut pes).expect("jet") {
                Some(c4) => c4,
                None => {
                    lo_q = mid;
                    continue;
                }
            };
            let found = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("window");
            let rel = found / beta_c;
            if rel > 1.30 && rel < 1.45 {
                picked = Some((mid, found));
                break;
            }
            // A larger quartic is a lower barrier and a wider window.
            if rel >= 1.45 {
                hi_q = mid;
            } else {
                lo_q = mid;
            }
        }
        let (quartic0, window) = picked.expect("a window inside (1.30, 1.45) beta_c");
        let beta = window + window - beta_c;
        assert!(beta > window && beta <= beta_c + beta_c);
        let mut pes = jet(quartic0);
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut pes, tol)
            .expect("seed above the window");
        assert!(
            seed > window,
            "seed {seed:.8e} landed on the window {window:.8e}"
        );
        assert_eq!(seed.to_bits(), beta.to_bits());
    }

    /// `(x² − 1)² / x³` at `x = β / β_c`, as `(x − 1/x)(1 − 1/x²)`.
    fn opening(ratio: f64) -> f64 {
        (ratio - 1.0 / ratio) * (1.0 - 1.0 / (ratio * ratio))
    }

    /// The quartic whose floor is `ratio · β_c`, from
    /// `opening(ratio) = 12 tol C4 / (rayleigh² β_c)`. The factors are grouped
    /// so neither `rayleigh²` nor a power of `β_c` is formed.
    fn c4_for_ratio(ratio: f64, beta_c: f64, rayleigh: f64, tol: f64) -> f64 {
        opening(ratio) * (-rayleigh / (12.0 * tol)) * (-rayleigh * beta_c)
    }

    fn floor_ratio_is(beta_c: f64, rayleigh: f64, tol: f64, ratio: f64) {
        let c4 = c4_for_ratio(ratio, beta_c, rayleigh, tol);
        assert!(c4.is_finite() && c4 > 0.0, "c4 {c4:e} for ratio {ratio:e}");
        let floor = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("floor");
        let gap = (floor / beta_c - ratio).abs() / ratio;
        assert!(
            gap <= 1.0e-12,
            "beta_c {beta_c:e} rayleigh {rayleigh:e} tol {tol:e}: floor/beta_c {:.16e} \
             is not {ratio:.16e} (gap {gap:.3e})",
            floor / beta_c
        );
    }

    /// The window is the closed-form root, including the exact roots
    /// `opening(2) = 9/8` and `opening(3) = 64/27`, a root next to the
    /// crossover, and roots far past any fixed number of period doublings.
    #[test]
    fn the_quartic_window_is_the_falling_root() {
        let (rayleigh, beta_c) = well();
        let tol = action_tolerance();
        let x = [0.0];
        let mut scaled = jet(24.0);
        let c4 = quartic_coefficient(&x, &[2.0], &mut scaled)
            .expect("jet")
            .expect("scaled quartic");
        let gap = (c4 - 2.0).abs();
        assert!(
            gap <= 1.0e-12,
            "contracting a quartic of 24 with mode 2 gave {c4:.16e}"
        );
        assert!(matches!(
            quartic_period_floor(beta_c, 1.0, rayleigh, f64::NAN),
            Err(crate::error::SiError::Value(_))
        ));
        assert_eq!(opening(2.0).to_bits(), (9.0f64 / 8.0).to_bits());
        let nine_eighths = 9.0 / 8.0 * rayleigh * rayleigh * beta_c / (12.0 * tol);
        let two = quartic_period_floor(beta_c, nine_eighths, rayleigh, tol).expect("two");
        let gap = (two / beta_c - 2.0).abs();
        assert!(gap <= 1.0e-13, "9/8 opens at {:.16e}, not 2", two / beta_c);
        let sixty_four = 64.0 / 27.0 * rayleigh * rayleigh * beta_c / (12.0 * tol);
        let three = quartic_period_floor(beta_c, sixty_four, rayleigh, tol).expect("three");
        let gap = (three / beta_c - 3.0).abs();
        assert!(
            gap <= 1.0e-13,
            "64/27 opens at {:.16e}, not 3",
            three / beta_c
        );
        for ratio in [
            1.0 + 1.0e-6,
            1.5,
            3.0,
            1.0e6,
            1.0e12,
            1.0e18,
            2.0f64.powi(83),
            1.0e200,
        ] {
            floor_ratio_is(beta_c, rayleigh, tol, ratio);
        }
    }

    /// Strict falling is `g(t) > ln K`. A midpoint of the log bisection can land
    /// where `g(t) = ln K`, and that midpoint is not yet falling. These
    /// arguments put that equal midpoint at `0x3fe193ea7aad0344`. The floor is
    /// the next period up, and the period one ULP below does not open strictly
    /// above `K`.
    #[test]
    fn the_strict_falling_boundary_is_the_returned_floor() {
        let beta_c = 1.0;
        let rayleigh = -1.0;
        let tol = 1.0;
        let c4: f64 = 0.06415002990995966;
        assert_eq!(c4.to_bits(), 0x3fb06c22e8802dc8);
        let floor = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("floor");
        assert_eq!(floor.to_bits(), 0x3ffbb67ae8584cdd);
        let k = 12.0 * tol * c4 / (rayleigh * rayleigh * beta_c);
        assert!(
            opening(floor / beta_c) > k,
            "returned floor does not strictly fall"
        );
        let adjacent = f64::from_bits(0x3ffbb67ae8584cdc);
        assert!(
            opening(adjacent / beta_c) <= k,
            "the next-lower period is strictly falling"
        );
    }

    /// `β²`, `β³` and `rayleigh²` overflow or underflow for these arguments
    /// while the floor and its quartic stay finite.
    #[test]
    fn the_quartic_window_is_scale_free() {
        for (beta_c, rayleigh, tol) in [
            (1.0e200, -1.0e-100, 1.0e-8),
            (1.0e-200, -1.0e160, 1.0e-8),
            (1.0e-300, -1.0e5, 1.0e-10),
            (1.0e150, -1.0e-150, 1.0e-300),
        ] {
            for ratio in [1.0 + 1.0e-9, 2.0, 1.0e3] {
                floor_ratio_is(beta_c, rayleigh, tol, ratio);
            }
        }
    }

    /// A floor past the largest finite period is refused, by the floor and by
    /// the seed, before any orbit is built. A floor past eighty doublings that
    /// is still finite is a floor, so a period below it is not pulled under it.
    #[test]
    fn a_floor_past_the_finite_periods_is_refused() {
        assert!(matches!(
            quartic_period_floor(1.0, f64::MAX, -1.0, f64::MAX),
            Err(crate::error::SiError::Runtime(_))
        ));
        let largest = c4_for_ratio(1.0e8, 1.0e300, -1.0, 1.0e10);
        let largest = quartic_period_floor(1.0e300, largest, -1.0, 1.0e10).expect("finite floor");
        assert!(largest > 9.9e307 && largest.is_finite());

        let (rayleigh, beta_c) = well();
        let x = [0.0];
        let mode = [1.0];
        let masses = [1.0];
        let beta = beta_c + beta_c;
        let tol = 1.0e300;
        let mut pes = jet(f64::MAX / 2.0);
        assert!(matches!(
            instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut pes, tol),
            Err(crate::error::SiError::Runtime(_))
        ));
        let mut counter = crate::counter::CallCounter::default();
        assert!(matches!(
            find_instanton(
                &x,
                1.0,
                rayleigh,
                &mode,
                &masses,
                crate::spectral::ExternalMotion::None,
                beta,
                &mut pes,
                &mut counter,
                tol,
            ),
            Err(crate::error::SiError::Runtime(_))
        ));

        let tol = action_tolerance();
        let far = 2.0f64.powi(83);
        let mut pes = jet(24.0 * c4_for_ratio(far, beta_c, rayleigh, tol));
        let window = quartic_period_floor(
            beta_c,
            quartic_coefficient(&x, &mode, &mut pes)
                .expect("jet")
                .expect("c4"),
            rayleigh,
            tol,
        )
        .expect("far floor");
        assert!(window > beta_c * 2.0f64.powi(82));
        let seed =
            instanton_seed_beta(&x, rayleigh, &mode, &masses, beta, &mut pes, tol).expect("seed");
        assert_eq!(seed.to_bits(), beta.to_bits());
    }

    /// Halving, the one-step undo, and the pull each stop on their predicate.
    #[test]
    fn halving_undo_and_pull_stop_on_the_predicate() {
        let (rayleigh, beta_c) = well();
        let tol = action_tolerance();
        let mode = [1.0];
        let masses = [1.0];
        let x = [0.0];
        let mut flat = jet(0.0);
        // A power-of-two crossover makes `β − β_c` land on `β_c / 2` exactly,
        // which is the only place `>` and `>=` disagree.
        let dyadic = -(2.0 * PI / 16.0) * (2.0 * PI / 16.0);
        let dyadic_c = crossover_beta(&mode, &masses, dyadic).expect("dyadic crossover");
        let on_half = dyadic_c + HALVING * dyadic_c;
        assert_eq!(
            (on_half - dyadic_c).to_bits(),
            (HALVING * dyadic_c).to_bits()
        );
        let seed = instanton_seed_beta(&x, dyadic, &mode, &masses, on_half, &mut flat, tol)
            .expect("exact half");
        ratio_is(seed, dyadic_c, 1.5);
        assert!(matches!(
            instanton_seed_beta(&x, rayleigh, &mode, &masses, f64::INFINITY, &mut flat, tol,),
            Err(crate::error::SiError::Runtime(_))
        ));
        let mut well = crate::doublewell::DoubleWell::new(1.0);
        let c4 = quartic_coefficient(&x, &mode, &mut well)
            .expect("jet")
            .expect("well quartic");
        let window = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("well window");
        assert!(
            window / beta_c < 1.2,
            "well window/beta_c {:.6e} is not a short floor",
            window / beta_c
        );
        let four = (beta_c + beta_c) + (beta_c + beta_c);
        let seed =
            instanton_seed_beta(&x, rayleigh, &mode, &masses, four, &mut well, tol).expect("four");
        ratio_is(seed, beta_c, 1.5);
        let mut lo_q = 1.0e4;
        let mut hi_q = 1.0e12;
        let mut picked: Option<(f64, f64)> = None;
        for _ in 0..60 {
            let mid = 0.5 * (lo_q + hi_q);
            let mut pes = jet(mid);
            let c4 = match quartic_coefficient(&x, &mode, &mut pes).expect("jet") {
                Some(c4) => c4,
                None => {
                    lo_q = mid;
                    continue;
                }
            };
            let found = quartic_period_floor(beta_c, c4, rayleigh, tol).expect("window");
            let rel = found / beta_c;
            if rel > 1.55 && rel < 1.90 {
                picked = Some((mid, found));
                break;
            }
            if rel >= 1.90 {
                hi_q = mid;
            } else {
                lo_q = mid;
            }
        }
        let (quartic0, window) = picked.expect("a window inside (1.55, 1.90) beta_c");
        let six = four + beta_c + beta_c;
        let mut pes = jet(quartic0);
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, six, &mut pes, tol)
            .expect("partial undo");
        assert!(window / beta_c > 1.55 && window / beta_c < 1.90);
        ratio_is(seed, beta_c, 2.0);
        assert!(seed > window);
    }

    /// `+∞`, `-∞`, and NaN on each floor argument are a typed refusal.
    /// A non-finite coefficient or curvature must not come back as an absent floor.
    #[test]
    fn a_non_finite_floor_argument_is_refused() {
        let (rayleigh, beta_c) = well();
        let tol = action_tolerance();
        let c4 = 1.0;
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                quartic_period_floor(bad, c4, rayleigh, tol),
                Err(crate::error::SiError::Value(_))
            ));
            assert!(matches!(
                quartic_period_floor(beta_c, bad, rayleigh, tol),
                Err(crate::error::SiError::Value(_))
            ));
            assert!(matches!(
                quartic_period_floor(beta_c, c4, bad, tol),
                Err(crate::error::SiError::Value(_))
            ));
            assert!(matches!(
                quartic_period_floor(beta_c, c4, rayleigh, bad),
                Err(crate::error::SiError::Value(_))
            ));
        }
    }

    /// The pull stops on one halving above the crossover, including the rounding
    /// band of that boundary, and keeps pulling past it.
    ///
    /// `β_c = 1`, window `1.1000000000000003`, requested period `4.4` halves
    /// onto `1.1`, undoes that step because it sits on the window, and pulls
    /// `2.2 → 1.6 → 1.3`. Stopping at `1.6` leaves the ratio outside the band.
    #[test]
    fn the_pull_band_predicate_stops_on_one_halving() {
        let mode = [1.0];
        let masses = [1.0];
        let x = [0.0];
        let rayleigh = -4.0 * PI * PI;
        let beta_c = crossover_beta(&mode, &masses, rayleigh).expect("crossover");
        assert_eq!(beta_c.to_bits(), 1.0f64.to_bits());
        let mut flat = jet(0.0);
        let open = instanton_seed_beta(
            &x,
            rayleigh,
            &mode,
            &masses,
            2.0,
            &mut flat,
            action_tolerance(),
        )
        .expect("open schedule");
        assert_eq!(open.to_bits(), 1.5f64.to_bits());

        let target = f64::from_bits(1.1f64.to_bits() + 1);
        let base = action_tolerance();
        let mut found: Option<(f64, f64)> = None;
        let mut k = 0i32;
        while found.is_none() && k < 4000 {
            let tol = base * (1.0 - (k as f64) * 1.0e-9);
            let span = target * target - beta_c * beta_c;
            let left = span * span;
            let barrier = (3.0 / 4.0) * target * target * target * tol / left;
            let guess = rayleigh * rayleigh / (16.0 * barrier);
            let mut j = -96i64;
            while j <= 96 && found.is_none() {
                let trial = f64::from_bits((guess.to_bits() as i64 + j) as u64);
                let mut pes = jet(trial * 24.0);
                let Ok(Some(c4)) = quartic_coefficient(&x, &mode, &mut pes) else {
                    j += 1;
                    continue;
                };
                let Ok(window) = quartic_period_floor(beta_c, c4, rayleigh, tol) else {
                    j += 1;
                    continue;
                };
                if window.to_bits() == target.to_bits() {
                    found = Some((trial * 24.0, tol));
                }
                j += 1;
            }
            k += 1;
        }
        let (quartic0, tol) = found.expect("a floor on 1.1000000000000003");
        let mut pes = jet(quartic0);
        let window = quartic_period_floor(
            beta_c,
            quartic_coefficient(&x, &mode, &mut pes)
                .expect("jet")
                .expect("c4"),
            rayleigh,
            tol,
        )
        .expect("window");
        assert_eq!(window.to_bits(), target.to_bits());
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, 4.4, &mut pes, tol)
            .expect("named pull");
        assert_eq!(seed.to_bits(), 1.3f64.to_bits());

        let inside = 2.0 + 24.0 * f64::EPSILON;
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, inside, &mut pes, tol)
            .expect("inside the band");
        assert_eq!(seed.to_bits(), (1.5 + 12.0 * f64::EPSILON).to_bits());
        let outside = 2.0 + 26.0 * f64::EPSILON;
        let seed = instanton_seed_beta(&x, rayleigh, &mode, &masses, outside, &mut pes, tol)
            .expect("outside the band");
        assert_eq!(seed.to_bits(), (1.25 + 6.5 * f64::EPSILON).to_bits());
    }

    /// Counts every surface call and has no positive quartic.
    #[derive(Default)]
    struct CountingNoQuartic {
        evaluations: usize,
        directionals: usize,
    }

    impl Pes for CountingNoQuartic {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            self.evaluations += 1;
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, crate::error::SiError> {
            self.directionals += 1;
            Ok(crate::pes::DirectionalProduct::quadratic(
                vec![0.0; v.len()],
                0,
                0.0,
            ))
        }
    }

    /// A NaN, infinite, or non-positive tolerance is refused before the surface
    /// is touched, even when the surface has no positive quartic floor.
    #[test]
    fn a_bad_tolerance_on_a_flat_quartic_is_refused_before_any_pes_call() {
        let (rayleigh, beta_c) = well();
        let beta = beta_c + beta_c;
        let x = [0.0];
        let mode = [1.0];
        let masses = [1.0];
        let mut probe = CountingNoQuartic::default();
        assert!(matches!(
            quartic_coefficient(&x, &mode, &mut probe),
            Ok(None)
        ));
        assert_eq!(probe.directionals, 1);

        for trial in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
            let mut pes = CountingNoQuartic::default();
            let mut counter = crate::counter::CallCounter::default();
            assert!(matches!(
                find_instanton(
                    &x,
                    1.0,
                    rayleigh,
                    &mode,
                    &masses,
                    crate::spectral::ExternalMotion::None,
                    beta,
                    &mut pes,
                    &mut counter,
                    trial,
                ),
                Err(crate::error::SiError::Value(_))
            ));
            assert_eq!(
                pes.evaluations, 0,
                "tolerance {trial} evaluated the surface"
            );
            assert_eq!(
                pes.directionals, 0,
                "tolerance {trial} queried a directional product"
            );
        }
    }
    #[test]
    fn stored_orbit_paths_refuse_a_zero_index_seed() {
        let coeff = [0.0, 0.0];
        let masses = [1.0];
        let mut pes = Quadratic { curvature: 1.0 };
        let mut counter = crate::counter::CallCounter::default();
        assert!(matches!(
            find_instanton_continue(
                &coeff,
                2,
                1.0,
                1.25,
                &masses,
                crate::spectral::ExternalMotion::None,
                0.0,
                &mut pes,
                &mut counter,
                action_tolerance(),
                true,
            ),
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            })
        ));

        let mut counter = crate::counter::CallCounter::default();
        assert!(matches!(
            find_instanton_from(
                &coeff,
                2,
                1.0,
                &masses,
                crate::spectral::ExternalMotion::None,
                0.0,
                &mut pes,
                &mut counter,
                action_tolerance(),
            ),
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            })
        ));
    }

    #[test]
    fn terminal_continuation_satisfies_the_dealiased_determinant_residual() {
        let (rayleigh, beta_c) = well();
        let beta = 2.7 * beta_c;
        let tol = action_tolerance();
        let motion = crate::spectral::ExternalMotion::None;
        let mut pes = crate::doublewell::DoubleWell::new(1.0);
        let mut counter = crate::counter::CallCounter::default();
        let top = pes.evaluate(&[0.0], 1, 1, 0).energy[0];
        let options = super::OrbitOptions {
            two_grid_curvature: Some(2.0 * rayleigh.abs()),
            ..super::OrbitOptions::default()
        };
        let result = super::find_instanton_with(
            &[0.0],
            top,
            rayleigh,
            &[1.0],
            &[1.0],
            motion,
            beta,
            &mut pes,
            &mut counter,
            tol,
            &options,
        );
        let orbit = result.expect("continued quartic orbit");
        assert!(!orbit.from_saddle);
        let k = orbit.k_count;
        let evaluated = crate::galerkin::galerkin_cc(
            &orbit.coeff,
            k,
            beta,
            &[1.0],
            &mut pes,
            &mut counter,
            false,
            2 * k,
        )
        .expect("full quadrature");
        let residual = evaluated
            .residual
            .iter()
            .map(|r| r.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            residual < super::DETERMINANT_RESIDUAL_FRACTION * tol,
            "residual {residual:e}"
        );
        let at = |coeff: &[f64], pes: &mut _, counter: &mut _| {
            super::linearize_orbit(coeff, k, beta, &[1.0], motion, pes, counter, true)
                .expect("recompute at the returned orbit")
        };
        let again = at(&orbit.coeff, &mut pes, &mut counter);
        assert_eq!(orbit.index, again.index);
        assert_eq!(orbit.tangent.len(), again.tangent.len());
        assert_eq!(orbit.correction.len(), k);
        for (a, b) in orbit.tangent.iter().zip(&again.tangent) {
            assert!((a - b).abs() <= 64.0 * f64::EPSILON * (1.0 + b.abs()));
        }
        // Away from the solution the correction points back at it, up to the
        // square of the distance.
        let solution: Vec<f64> = orbit
            .coeff
            .iter()
            .zip(&again.correction)
            .map(|(c, step)| c + step)
            .collect();
        let shift: Vec<f64> = (0..k).map(|mode| 1e-5 / (1.0 + mode as f64)).collect();
        let moved: Vec<f64> = solution.iter().zip(&shift).map(|(c, s)| c + s).collect();
        for (got, shift) in at(&moved, &mut pes, &mut counter)
            .correction
            .iter()
            .zip(&shift)
        {
            assert!((got + shift).abs() < 1e-8, "{got:e} against {shift:e}");
        }
    }

    #[test]
    fn stored_orbit_paths_accept_an_index_one_seed() {
        let coeff = [0.0, 0.0];
        let masses = [1.0];
        let mut pes = Quadratic { curvature: -1.0 };
        let mut counter = crate::counter::CallCounter::default();
        let direct = find_instanton_from(
            &coeff,
            2,
            1.0,
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            &mut pes,
            &mut counter,
            action_tolerance(),
        )
        .expect("index-one stored orbit");
        assert_eq!(direct.index, 1);

        let mut counter = crate::counter::CallCounter::default();
        let continued = find_instanton_continue(
            &coeff,
            2,
            1.0,
            1.25,
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            &mut pes,
            &mut counter,
            action_tolerance(),
            true,
        )
        .expect("index-one continued orbit");
        assert_eq!(continued.index, 1);
    }

    #[test]
    fn cosine_index_uses_every_coordinate_of_a_multidimensional_orbit() {
        let coeff = [0.0; 4];
        let masses = [1.0, 1.0];
        let mut pes = Quadratic { curvature: -1.0 };
        let index = cosine_morse_index(
            &coeff,
            2,
            1.0,
            &masses,
            crate::spectral::ExternalMotion::None,
            &mut pes,
            true,
        )
        .expect("two-dimensional cosine index");
        assert_eq!(index, 2);
    }

    #[test]
    fn a_converged_orbit_has_one_coefficient_for_each_cosine_and_coordinate() {
        let orbit = Instanton::from_converged(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3, 1)
            .expect("two cosines of three coordinates");
        assert_eq!((orbit.k_count, orbit.n_dof, orbit.index), (2, 3, 1));
        assert_eq!(orbit.correction, vec![0.0; 6]);
        assert_eq!(orbit.action_change, None);
        for (coeff, k_count, n_dof) in [
            (vec![1.0; 5], 2, 3),
            (vec![1.0; 6], usize::MAX, 3),
            (Vec::new(), 0, 3),
            (vec![1.0, f64::NAN], 2, 1),
        ] {
            assert!(matches!(
                Instanton::from_converged(coeff, k_count, n_dof, 1),
                Err(SiError::Value(_))
            ));
        }
    }

    #[test]
    fn returned_orbit_replaces_a_stale_index_with_a_typed_refusal() {
        let masses = [1.0];
        let mut pes = Quadratic { curvature: 1.0 };
        let stale = Instanton::from_converged(vec![0.0, 0.0], 2, 1, 1).expect("two cosines");
        let mut counter = crate::counter::CallCounter::default();
        assert!(matches!(
            certify_returned_orbit(
                stale,
                &[0.0, 0.0],
                1.0,
                &masses,
                crate::spectral::ExternalMotion::None,
                &mut pes,
                &mut counter,
                true,
            ),
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            })
        ));
    }

    /// `found > 1` kills a mutation of `index != 1` to `<` or `<=`.
    /// A zero-index seed does not.
    #[test]
    fn stored_orbit_paths_refuse_an_index_above_one() {
        let coeff = [0.0; 6];
        let masses = [1.0; 3];
        let mut pes = Quadratic { curvature: -1.0 };
        let mut counter = crate::counter::CallCounter::default();
        let refused = find_instanton_from(
            &coeff,
            2,
            1.0,
            &masses,
            crate::spectral::ExternalMotion::None,
            0.0,
            &mut pes,
            &mut counter,
            action_tolerance(),
        );
        match refused {
            Err(SiError::Index {
                expected: 1,
                found: 3,
                ..
            }) => {}
            Err(error) => panic!("find_instanton_from returned {error}"),
            Ok(_) => panic!("find_instanton_from accepted an index above one"),
        }

        let mut counter = crate::counter::CallCounter::default();
        let direct = {
            super::solve_orbit(
                &super::OrbitSeed::Orbit {
                    coeff: &coeff,
                    k: 2,
                },
                &super::OrbitFrame {
                    masses: &masses,
                    motion: crate::spectral::ExternalMotion::None,
                },
                0.0,
                1.0,
                &mut pes,
                &mut counter,
                action_tolerance(),
            )
        };
        match direct {
            Err(SiError::Index {
                expected: 1,
                found: 3,
                ..
            }) => {}
            Err(error) => panic!("solve_orbit returned {error}"),
            Ok(_) => panic!("solve_orbit accepted an index above one"),
        }
    }
}

#[cfg(test)]
mod amplitude_stop {
    use super::bracket_amplitude_with;
    use crate::counter::CallCounter;
    use crate::pes::{Pes, PesDeriv};

    struct Untouched;

    impl Pes for Untouched {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }
    }

    /// The bracket is one ulp wide and the slope leaves the residual above the
    /// tolerance, so no amplitude solves the orbit.
    #[test]
    fn an_amplitude_above_the_tolerance_is_refused() {
        let lo = 1.0;
        let hi = 1.0 + f64::EPSILON;
        let slope = 1.0e10;
        let tol = 1.0e-6;
        let residual = (hi - lo) * slope;
        assert!(residual > tol, "residual {residual:.3e}");
        assert!(hi - lo <= f64::EPSILON * hi);
        let err = bracket_amplitude_with(
            super::AmplitudeRoot::Bisection,
            Some((lo, -slope, hi, slope)),
            &[0.0],
            &[1.0],
            &[1.0],
            1.0,
            -100.0,
            &mut Untouched,
            &mut CallCounter::default(),
            tol,
        )
        .expect_err("residual above the tolerance");
        match err {
            crate::error::SiError::OrbitSearch {
                residual: got,
                steps,
            } => {
                assert_eq!(steps, 0);
                assert_eq!(got.to_bits(), residual.to_bits(), "{got:.16e}");
            }
            other => panic!("the error dropped the residual: {other}"),
        }
    }
}
