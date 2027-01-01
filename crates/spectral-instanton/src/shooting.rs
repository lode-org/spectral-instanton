//! Primed determinant of `-d²/dτ² + W(τ)`.
//!
//! `W(τ)` is the mass-weighted curvature `M^{-1/2} H(τ) M^{-1/2}`. The kink
//! value is the monodromy of `y'' = W(τ) y` on the circle of length `beta`,
//! not the Matsubara product of the path-averaged curvature. Rigid modes and
//! the time-shift mode are Jordan blocks of that monodromy; they are bordered
//! by removing their geometric kernel and the factor `β` each block leaves
//! behind. A negative curvature stays in the product through `sin`, so the
//! unstable mode is signed.
//!
//! Each node applies `W` to the vibrational frame and discards the map after
//! the transfer step. The stored state is the monodromy.

use crate::chirp::ChirpMap;
use crate::error::SiError;
use crate::linalg::{self, eigh};
use crate::pes::Pes;
use crate::spectral::PI;

pub struct FluctuationDet {
    pub log_det: f64,
    /// Rounding of the monodromy product, plus the left-endpoint freezing
    /// remainder `(h/2) ‖ΔW‖` summed over the steps.
    pub bar: f64,
    pub products: u64,
    pub nodes: usize,
}

/// One Jacobi step on the shooting ladder.
#[derive(Clone, Debug)]
pub struct JacobiSample {
    pub duration: f64,
    /// Imaginary time at the centre of the step that produced `curvature`.
    pub tau: f64,
    pub curvature: Vec<f64>,
}

/// Morse index of the full-period Jacobi field.
#[derive(Clone, Debug)]
pub struct JacobiMonodromy {
    /// Morse index of the periodic orbit: negative eigenvalues of the second variation.
    pub unstable: usize,
}

/// A conjugate crossing whose side of the axis could not be certified.
#[derive(Clone, Debug, PartialEq)]
pub struct AmbiguousCrossing {
    pub tau: f64,
    pub gap: f64,
    pub slope: f64,
    pub tolerance: f64,
}

/// Failure of a conjugate-point count.
#[derive(Clone, Debug)]
pub enum ConjugateError {
    Failed(SiError),
    Ambiguous(AmbiguousCrossing),
}

impl ConjugateError {
    pub fn into_si(self) -> SiError {
        match self {
            ConjugateError::Failed(error) => error,
            ConjugateError::Ambiguous(hit) => SiError::AmbiguousCrossing {
                tau: hit.tau,
                gap: hit.gap,
                slope: hit.slope,
                tolerance: hit.tolerance,
            },
        }
    }

    /// The times of a refusal that was made in another `unit` of time.
    fn in_unit_of_time(self, unit: f64) -> Self {
        match self {
            ConjugateError::Ambiguous(hit) => ConjugateError::Ambiguous(AmbiguousCrossing {
                tau: hit.tau * unit,
                slope: hit.slope / unit,
                ..hit
            }),
            failed => failed,
        }
    }
}

impl From<SiError> for ConjugateError {
    fn from(error: SiError) -> Self {
        ConjugateError::Failed(error)
    }
}

/// Sturm oscillation data along the shoot.
#[derive(Clone, Debug)]
pub struct SturmReport {
    pub conjugate: Vec<f64>,
    pub total: usize,
    pub maslov: usize,
}

/// `−½ ln|det'(M − I)|` on the samples `(times, geom)`.
///
/// For a constant positive curvature this is `−ln(2 sinh(βω/2))`. The saddle
/// ring of the same curvature is `+ln(2 sinh(βω/2))`, so the ratio of the two
/// monodromy determinants is the fluctuation pair.
pub fn primed_log_det<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    times: &[f64],
    geom: &[f64],
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
) -> Result<FluctuationDet, SiError> {
    Ok(build_fluctuation_samples(
        coeff, k_count, beta, times, geom, masses, pes, n_remove, None,
    )?
    .2)
}

/// Samples, dimension, and determinant from the same shoot as [`primed_log_det`].
pub fn fluctuation_samples_and_det<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    times: &[f64],
    geom: &[f64],
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    map: Option<ChirpMap>,
) -> Result<(Vec<JacobiSample>, usize, FluctuationDet), SiError> {
    let (raw, n, det) = build_fluctuation_samples(
        coeff, k_count, beta, times, geom, masses, pes, n_remove, map,
    )?;
    let samples = raw
        .into_iter()
        .map(|(duration, tau, curvature)| JacobiSample {
            duration,
            tau,
            curvature,
        })
        .collect();
    Ok((samples, n, det))
}

struct SampledCurvature {
    samples: Vec<(f64, f64, Vec<f64>)>,
    n: usize,
    products: u64,
    rho: f64,
    trunc: f64,
    first_time: f64,
    nodes: usize,
}

fn sample_curvatures<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    times: &[f64],
    geom: &[f64],
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    map: Option<ChirpMap>,
) -> Result<SampledCurvature, SiError> {
    let d = masses.len();
    if times.is_empty() || geom.len() != times.len() * d || coeff.len() != k_count * d {
        return Err(SiError::value("monodromy samples"));
    }
    if !(beta > 0.0) {
        return Err(SiError::value("the period is not positive"));
    }
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&i, &j| times[i].total_cmp(&times[j]));
    let frame: Vec<Vec<f64>> = (0..d)
        .map(|axis| {
            let mut direction = vec![0.0; d];
            direction[axis] = 1.0;
            direction
        })
        .collect();
    let n = frame.len();
    if n_remove > n {
        return Err(SiError::value(
            "removing more monodromy modes than the curvature has",
        ));
    }
    let sqrt_m: Vec<f64> = masses.iter().map(|mass| mass.sqrt()).collect();
    let mut samples: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    let mut products = 0u64;
    let mut rho = 0.0_f64;
    let mut trunc = 0.0_f64;
    let mut previous: Option<Vec<f64>> = None;
    let windows: Vec<(usize, usize, bool)> = order
        .windows(2)
        .map(|pair| (pair[0], pair[1], false))
        .chain(
            order
                .last()
                .zip(order.first())
                .map(|(&last, &first)| (last, first, true)),
        )
        .collect();
    for (here, next, wraps) in windows {
        let mut h = times[next] - times[here];
        if wraps {
            h += beta;
        }
        if !(h > 0.0) {
            return Err(SiError::runtime(
                "monodromy samples are not strictly increasing in time",
            ));
        }
        let center = times[here] + 0.5 * h;
        let mut curvatures = Vec::with_capacity(2);
        for (shifted, _) in gauss_jacobi_quad::gauss_legendre_two_point(center, h)? {
            let tau = if shifted >= beta {
                shifted - beta
            } else {
                shifted
            };
            let point = orbit_point(coeff, k_count, d, beta, tau, map)?;
            let (w, roundoff, count) = reduced_curvature(&point, &frame, &sqrt_m, pes)?;
            products += count;
            rho = rho.max(roundoff);
            curvatures.push(w);
        }
        let root = 3.0_f64.sqrt();
        let low = (3.0 - 2.0 * root) / 6.0;
        let high = (3.0 + 2.0 * root) / 6.0;
        let half = 0.5 * h;
        let piece_tau = [times[here] + 0.25 * h, times[here] + 0.75 * h];
        for (slot, weights) in [[high, low], [low, high]].into_iter().enumerate() {
            let mut effective = vec![0.0; n * n];
            for entry in 0..n * n {
                effective[entry] =
                    weights[0] * curvatures[0][entry] + weights[1] * curvatures[1][entry];
            }
            if let Some(prev) = &previous {
                let mut fro = 0.0;
                for (left, right) in prev.iter().zip(&effective) {
                    let gap = left - right;
                    fro += gap * gap;
                }
                trunc += 0.25 * h * fro.sqrt();
            }
            previous = Some(effective.clone());
            samples.push((half, piece_tau[slot], effective));
        }
    }
    Ok(SampledCurvature {
        samples,
        n,
        products,
        rho,
        trunc,
        first_time: times[order[0]],
        nodes: order.len(),
    })
}

/// Curvature samples of the orbit, without the bordered monodromy determinant.
///
/// The third value is the number of directional products spent on the curvature.
pub fn jacobi_curvature_samples<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    times: &[f64],
    geom: &[f64],
    masses: &[f64],
    pes: &mut P,
    map: Option<ChirpMap>,
) -> Result<(Vec<JacobiSample>, usize, u64), SiError> {
    let sampled = sample_curvatures(coeff, k_count, beta, times, geom, masses, pes, 0, map)?;
    let n = sampled.n;
    let products = sampled.products;
    let samples = sampled
        .samples
        .into_iter()
        .map(|(duration, tau, curvature)| JacobiSample {
            duration,
            tau,
            curvature,
        })
        .collect();
    Ok((samples, n, products))
}

fn build_fluctuation_samples<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    times: &[f64],
    geom: &[f64],
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    map: Option<ChirpMap>,
) -> Result<(Vec<(f64, f64, Vec<f64>)>, usize, FluctuationDet), SiError> {
    let sampled = sample_curvatures(
        coeff, k_count, beta, times, geom, masses, pes, n_remove, map,
    )?;
    let SampledCurvature {
        samples,
        n,
        products,
        rho,
        trunc,
        first_time,
        nodes,
    } = sampled;
    let shooting_samples: Vec<(f64, Vec<f64>)> = samples
        .iter()
        .map(|(duration, _tau, curvature)| (*duration, curvature.clone()))
        .collect();
    let border = border_modes(coeff, k_count, beta, masses, n_remove, first_time)?;
    let (log_abs, shooting_blocks) = multiple_shooting_log_abs(
        &shooting_samples,
        n,
        &border,
        coeff,
        k_count,
        beta,
        masses,
        n_remove,
        first_time,
    )?;
    let log_det = -0.5 * log_abs;
    let steps = samples.len() as f64;
    if !log_det.is_finite() {
        return Err(SiError::runtime("the monodromy determinant was not finite"));
    }
    let rounding = (steps * (2 * n * 2 * n) as f64 + shooting_blocks as f64 * (2 * n) as f64)
        * f64::EPSILON
        * (1.0 + log_det.abs());
    let noise = beta * rho * n as f64;
    let bar = rounding + trunc + noise;
    if !bar.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("prefactor bar"),
        });
    }
    let det = FluctuationDet {
        log_det,
        bar,
        products,
        nodes,
    };
    Ok((samples, n, det))
}

/// Cyclic monodromy used by the Morse-index lane.
#[cfg(test)]
pub(crate) fn jacobi_monodromy(
    samples: &[JacobiSample],
    n: usize,
) -> Result<JacobiMonodromy, SiError> {
    jacobi_monodromy_of_orbit(samples, n, &NullEnds::default())
}

/// [`jacobi_monodromy`] of an orbit whose exact null solutions are known.
pub(crate) fn jacobi_monodromy_of_orbit(
    samples: &[JacobiSample],
    n: usize,
    nulls: &NullEnds,
) -> Result<JacobiMonodromy, SiError> {
    validate_reflection(samples, n).map_err(ConjugateError::into_si)?;
    let unstable = periodic_morse_index(samples, n, nulls).map_err(ConjugateError::into_si)?;
    Ok(JacobiMonodromy { unstable })
}

/// Where the exact null solutions of an orbit end at its second turning point.
///
/// A rigid motion solves the Jacobi equation and rests at both turning points,
/// so it is in the kernel of the Neumann sector. The velocity of the orbit
/// solves it and vanishes there, so it is in the kernel of the Dirichlet
/// sector. The error of the orbit and of the grid moves their Cayley angles to
/// either side of the cut. The direction in which they end does not depend on
/// that side.
#[derive(Default)]
pub(crate) struct NullEnds {
    /// Orthonormal mass-weighted displacements of the rigid motions.
    rigid: Vec<Vec<f64>>,
    /// Unit vector along the mass-weighted acceleration, the slope of the
    /// velocity.
    acceleration: Vec<Vec<f64>>,
}

impl NullEnds {
    /// `n_remove` counts the velocity and the rigid motions, as for the
    /// fluctuation determinant. The orbit starts at a turning point.
    pub(crate) fn of_orbit(
        coeff: &[f64],
        k_count: usize,
        beta: f64,
        masses: &[f64],
        n_remove: usize,
        map: Option<ChirpMap>,
    ) -> Result<Self, SiError> {
        if n_remove == 0 {
            return Ok(Self::default());
        }
        let d = masses.len();
        let rigid = if n_remove > 1 {
            let motion = crate::hill::hill_border_motion(d, n_remove)?;
            let modes = crate::spectral::rigid_modes(motion, d / 3);
            let geometry = orbit_point(coeff, k_count, d, beta, 0.5 * beta, map)?;
            // The shape at the turning point sets the number of rotations. It
            // can be bent when the saddle is linear, or linear when it is not.
            let axes: Vec<[f64; 3]> = if modes.rotations == 0 {
                Vec::new()
            } else {
                let inertia = crate::spectral::principal_inertia(&geometry, masses)?;
                (inertia.moments.iter().zip(&inertia.axes))
                    .filter(|(moment, _)| **moment > inertia.floor)
                    .map(|(_, axis)| *axis)
                    .collect()
            };
            let rest = vec![0.0; d];
            let states = rigid_states_about(&geometry, &rest, masses, modes.translations, &axes)?;
            orthonormalize_present(
                states
                    .into_iter()
                    .map(|mut state| {
                        state.truncate(d);
                        state
                    })
                    .collect(),
            )?
        } else {
            Vec::new()
        };
        let slope = match map {
            None => phase_mode(coeff, k_count, beta, masses, 0.5 * beta).split_off(d),
            // The orbit rests here, so the second derivative on the map is
            // along the acceleration.
            Some(map) => cosine_series_on_map(coeff, k_count, d, map, PI, 2)
                .iter()
                .zip(masses)
                .map(|(value, mass)| value * mass.sqrt())
                .collect(),
        };
        let acceleration = if slope.iter().all(|value| *value == 0.0) {
            Vec::new()
        } else {
            orthonormalize_present(vec![slope])?
        };
        Ok(Self {
            rigid,
            acceleration,
        })
    }

    fn of_sector(&self, sector: Sector) -> &[Vec<f64>] {
        match sector {
            Sector::Neumann => &self.rigid,
            Sector::Dirichlet => &self.acceleration,
        }
    }
}

/// Morse index of a reflection-symmetric periodic orbit.
///
/// On the half-period the periodic spectrum splits into a Neumann–Neumann
/// sector and a Dirichlet–Dirichlet sector. Each sector's negative count is
/// the signed spectral flow of the Cayley angle of its Jacobi frame through
/// odd multiples of π, plus the negative inertia of the curvature at the
/// Neumann endpoint. An endpoint that lands on the cut with a vanishing
/// singular value is a kernel, not a negative mode. So is a mode near the cut
/// that ends along one of `nulls`, whichever side of the cut it is on.
pub(crate) fn periodic_morse_index(
    samples: &[JacobiSample],
    n: usize,
    nulls: &NullEnds,
) -> Result<usize, ConjugateError> {
    let mut half = half_period_pieces(samples)?;
    let unit = period_unit(samples);
    in_unit_of_time(&mut half, unit);
    let count = |sector| {
        sector_flow(&half, n, sector, nulls).map_err(|refusal| refusal.in_unit_of_time(unit))
    };
    let neumann = count(Sector::Neumann)?;
    let dirichlet = count(Sector::Dirichlet)?;
    // Interlacing of the Neumann and Dirichlet sectors on a reflection-symmetric
    // orbit: their difference is the negative inertia at the symmetry point and
    // therefore lies in `0..=n`.
    if neumann < dirichlet || neumann - dirichlet > n {
        return Err(SiError::runtime(
            "the Neumann and Dirichlet counts are outside the interlacing bound",
        )
        .into());
    }
    Ok(neumann + dirichlet)
}

/// Conjugate points of the Dirichlet Jacobi field on the whole orbit.
///
/// `total` and `conjugate` count focal points with multiplicity. `maslov` is
/// the absolute spectral flow, so an even cluster does not flip `(-1)^maslov`
/// and a simple crossing increments it by one.
pub fn sturm_oscillations(
    samples: &[JacobiSample],
    n: usize,
    _beta: f64,
) -> Result<SturmReport, ConjugateError> {
    validate_reflection(samples, n)?;
    let pieces = full_pieces(samples)?;
    let crossings = dirichlet_crossings(&pieces, n)?;
    let mut conjugate: Vec<f64> = crossings.iter().map(|hit| hit.time).collect();
    for tau in &conjugate {
        if !tau.is_finite() {
            return Err(SiError::runtime("a conjugate point was not finite").into());
        }
    }
    conjugate.sort_by(|left, right| left.total_cmp(right));
    let oscillations = conjugate.len();
    let mut signed = 0i32;
    for hit in &crossings {
        signed += hit.direction;
    }
    if signed < 0 {
        return Err(SiError::runtime("the Dirichlet spectral flow was negative").into());
    }
    let maslov = signed as usize;
    Ok(SturmReport {
        total: oscillations,
        maslov,
        conjugate,
    })
}

#[derive(Clone, Copy)]
enum Sector {
    Neumann,
    Dirichlet,
}

struct Crossing {
    time: f64,
    direction: i32,
    mode: usize,
    level: f64,
}

struct PendingCross {
    time: f64,
    direction: i32,
    level: f64,
}

/// Relative bar on a reflection-symmetry mirror gap.
///
/// A mirror pair of samples is the same profile when every entry and duration
/// gap stays inside this fraction of the profile scale.
const CURVATURE_BAR: f64 = 1.0e-8;
/// Largest phase advance accepted inside one frozen-curvature microstep.
const PHASE_STEP: f64 = 0.05;
/// Phase distance at or below this, together with a vanishing singular value, is a kernel.
const KERNEL_PHASE: f64 = 3.6e-2;
/// A mode that crossed a cut and ended strictly inside this window, but outside
/// the kernel window, is refused.
const GRAY_PHASE: f64 = 5.0e-2;
/// Phase distance in which a null solution is recognized by its direction. The
/// noise of a force-only Hessian moves one by a few hundredths.
const NULL_PHASE: f64 = 0.3;
/// Phase distance from the cut on which a Neumann mode starts, within which it
/// is a zero mode. The grid moves the rotations of a molecule by about 1e-10,
/// and a mode of a wavenumber at 50 K by about 1e-4.
const ZERO_PHASE: f64 = 1.0e-6;
/// A parked mode (angular speed at or below this) must clear the cut by
/// `CROSS_HYSTERESIS` before the crossing counts. A moving mode counts at once.
const PARKED_SPEED: f64 = 1.0e-3;
const CROSS_HYSTERESIS: f64 = 1.0e-4;

/// The time in which one period is 2π.
///
/// A Cayley angle compares a displacement with a momentum, so the unit of time
/// decides how far a given mode is from a cut. In this one the limits above mean
/// the same for every temperature and every system of units.
fn period_unit(samples: &[JacobiSample]) -> f64 {
    samples.iter().map(|step| step.duration).sum::<f64>() / (2.0 * PI)
}

fn in_unit_of_time(pieces: &mut [(f64, Vec<f64>)], unit: f64) {
    for (duration, curvature) in pieces {
        *duration /= unit;
        for value in curvature {
            *value *= unit * unit;
        }
    }
}

fn full_pieces(samples: &[JacobiSample]) -> Result<Vec<(f64, Vec<f64>)>, ConjugateError> {
    if samples.is_empty() {
        return Err(SiError::value("the Jacobi shoot has no samples").into());
    }
    let mut pieces = Vec::with_capacity(samples.len());
    for step in samples {
        if !(step.duration > 0.0) || !step.duration.is_finite() {
            return Err(SiError::runtime("a Jacobi sample has no positive duration").into());
        }
        for value in &step.curvature {
            if !value.is_finite() {
                return Err(SiError::NonFiniteCurvature.into());
            }
        }
        pieces.push((step.duration, step.curvature.clone()));
    }
    Ok(pieces)
}

/// The half-period split is the Morse theorem for a profile that is even
/// about τ = 0. Anything else is a refusal, not a count.
fn validate_reflection(samples: &[JacobiSample], n: usize) -> Result<(), ConjugateError> {
    if n == 0 {
        return Err(SiError::value("the Jacobi frame is empty").into());
    }
    let width = n
        .checked_mul(n)
        .ok_or_else(|| SiError::value("the Jacobi frame is too wide"))?;
    let pieces = full_pieces(samples)?;
    let mut period = 0.0;
    let mut scale = 0.0;
    for (duration, curvature) in &pieces {
        if curvature.len() != width {
            return Err(SiError::value("a Jacobi curvature has the wrong length").into());
        }
        period += *duration;
        for value in curvature {
            let magnitude = value.abs();
            if magnitude > scale {
                scale = magnitude;
            }
        }
    }
    if !(period > 0.0) || !period.is_finite() {
        return Err(SiError::runtime("the Jacobi period is not positive").into());
    }
    for step in samples {
        if !step.tau.is_finite() {
            return Err(SiError::runtime("a Jacobi sample has no finite time").into());
        }
    }
    let start = samples[0].tau - 0.5 * samples[0].duration;
    if !start.is_finite() {
        return Err(SiError::UnanchoredGrid.into());
    }
    let mut folded = start % period;
    if folded < 0.0 {
        folded += period;
    }
    let anchor_gap = if folded <= period - folded {
        folded
    } else {
        period - folded
    };
    if !(anchor_gap <= CURVATURE_BAR * period) {
        return Err(SiError::UnanchoredGrid.into());
    }
    let count = samples.len();
    let allowance = CURVATURE_BAR * scale;
    for index in 0..count / 2 {
        let left = &samples[index];
        let right = &samples[count - 1 - index];
        let duration_gap = (left.duration - right.duration).abs();
        if !(duration_gap <= CURVATURE_BAR * period) {
            return Err(SiError::AsymmetricGrid.into());
        }
        if left.curvature.len() != right.curvature.len() {
            return Err(SiError::AsymmetricGrid.into());
        }
        for (left_value, right_value) in left.curvature.iter().zip(&right.curvature) {
            if (*left_value - *right_value).abs() > allowance {
                return Err(SiError::AsymmetricGrid.into());
            }
        }
    }
    Ok(())
}

fn half_period_pieces(samples: &[JacobiSample]) -> Result<Vec<(f64, Vec<f64>)>, ConjugateError> {
    let full = full_pieces(samples)?;
    let mut period = 0.0;
    for (duration, _) in &full {
        period += *duration;
    }
    let half = 0.5 * period;
    if !(half > 0.0) {
        return Err(SiError::runtime("the Jacobi period is not positive").into());
    }
    let mut pieces = Vec::new();
    let mut covered = 0.0;
    let roundoff = (full.len() as f64) * f64::EPSILON * half;
    for (duration, curvature) in full {
        if covered + roundoff >= half {
            break;
        }
        let room = half - covered;
        if duration <= room + roundoff {
            covered += duration;
            pieces.push((duration, curvature));
        } else {
            pieces.push((room, curvature));
            covered = half;
        }
    }
    Ok(pieces)
}

fn sector_flow(
    pieces: &[(f64, Vec<f64>)],
    n: usize,
    sector: Sector,
    nulls: &NullEnds,
) -> Result<usize, ConjugateError> {
    let flow = cayley_flow(pieces, n, sector)?;
    let end: f64 = pieces.iter().map(|(duration, _)| duration).sum();
    let phase_roundoff = (flow.substeps as f64) * (n as f64) * PI * f64::EPSILON;
    let null_modes = null_modes(&flow, n, sector, nulls.of_sector(sector), phase_roundoff)?;
    let mut index = 0i32;
    for mode in 0..n {
        let theta = flow.args[mode];
        let m = ((theta - PI) / (2.0 * PI)).round() as i32;
        let k = ((theta - PI) / (2.0 * PI)).floor() as i32;
        let cut = f64::from(2 * m + 1) * PI;
        let rounded_turns = match sector {
            Sector::Neumann => -m,
            Sector::Dirichlet => {
                if m > 0 {
                    m - 1
                } else {
                    m
                }
            }
        };
        let floored_turns = match sector {
            Sector::Neumann => -k,
            Sector::Dirichlet => k,
        };
        // A mode that crossed this cut inside the half period and ended
        // farther than the accumulated microstep roundoff from the cut has
        // resolved past it, even inside the kernel phase window.
        let crossed_inside = flow
            .crossings
            .iter()
            .rev()
            .find(|hit| hit.mode == mode)
            .is_some_and(|hit| (hit.level - cut).abs() < PI);
        // Every mode starts on this cut, so a Neumann mode that never comes back
        // to it has no crossing. The side on which it ends is its sign.
        let at_the_start = matches!(sector, Sector::Neumann) && m == 0;
        let past_roundoff = (theta - cut).abs()
            > if at_the_start {
                phase_roundoff.max(ZERO_PHASE)
            } else {
                phase_roundoff
            };
        let left_at_the_start = at_the_start && !flow.excluded_modes.contains(&mode);
        let resolved = (crossed_inside || left_at_the_start) && past_roundoff;
        let gap = gap_to_odd_multiple(theta);
        if gap < GRAY_PHASE
            && crossed_inside
            && !at_the_start
            && !flow.kernel_modes.contains(&mode)
            && !null_modes.contains(&mode)
        {
            return Err(flow.near_the_cut(mode, end));
        }
        if null_modes.contains(&mode) {
            index += rounded_turns;
        } else if flow.kernel_modes.contains(&mode) && !resolved {
            if flow.excluded_modes.contains(&mode)
                && rounded_turns != floored_turns
                && theta != cut
                && (m != 0 || past_roundoff)
            {
                return Err(SiError::spectral_exclusion(format!(
                    "endpoint kernel mode {mode} crossed cut {cut:.6e} inside the endpoint exclusion window and sits {:.3e} rad past it (roundoff {:.3e})",
                    (theta - cut).abs(),
                    phase_roundoff
                ))
                .into());
            }
            index += rounded_turns;
        } else {
            index += floored_turns;
        }
    }
    if index < 0 {
        return Err(SiError::runtime("a sector Morse count was negative").into());
    }
    Ok(index as usize)
}

fn dirichlet_crossings(
    pieces: &[(f64, Vec<f64>)],
    n: usize,
) -> Result<Vec<Crossing>, ConjugateError> {
    let flow = cayley_flow(pieces, n, Sector::Dirichlet)?;
    for mode in 0..n {
        if gap_to_odd_multiple(flow.args[mode]) < GRAY_PHASE && !flow.kernel_modes.contains(&mode) {
            let end = pieces.iter().map(|(duration, _)| duration).sum();
            return Err(flow.near_the_cut(mode, end));
        }
    }
    Ok(flow.crossings)
}

struct CayleyFlow {
    crossings: Vec<Crossing>,
    args: Vec<f64>,
    speeds: Vec<f64>,
    kernel_modes: Vec<usize>,
    excluded_modes: Vec<usize>,
    substeps: usize,
    /// Frame at the end.
    y: Vec<f64>,
    p: Vec<f64>,
}

impl CayleyFlow {
    /// The refusal of a mode that ends too near a cut for its count.
    fn near_the_cut(&self, mode: usize, end: f64) -> ConjugateError {
        ConjugateError::Ambiguous(AmbiguousCrossing {
            tau: end,
            gap: gap_to_odd_multiple(self.args[mode]),
            slope: self.speeds[mode],
            tolerance: GRAY_PHASE,
        })
    }
}

/// Modes near a cut that end along `ends`.
///
/// The eigenvector of the Cayley matrix holds the coefficients of a mode in the
/// frame. On the cut the slope of a Neumann mode vanishes and so does the
/// displacement of a Dirichlet mode, and the other half is its direction.
///
/// Modes that end at the same angle, up to `tolerance`, have no direction of
/// their own: any mixture of them is an eigenvector. The share of `ends` in such
/// a group does not depend on the mixture. The shares of all groups together
/// give the number of null modes, and each group gets its own part of it. In a
/// group, a mode that has its own direction along `ends` is taken first, then
/// the modes that did not cross the cut. A crossing that may belong to another
/// mode is then still counted or refused.
fn null_modes(
    flow: &CayleyFlow,
    n: usize,
    sector: Sector,
    ends: &[Vec<f64>],
    tolerance: f64,
) -> Result<Vec<usize>, ConjugateError> {
    let near = |mode: usize| {
        flow.kernel_modes.contains(&mode) || gap_to_odd_multiple(flow.args[mode]) < NULL_PHASE
    };
    if ends.is_empty() || !(0..n).any(near) {
        return Ok(Vec::new());
    }
    let (principal, vectors) = cayley_spectrum(&flow.y, &flow.p, n, sector, true)?;
    let vectors = orthonormal_columns(vectors, n)?;
    let half = match sector {
        Sector::Neumann => &flow.y,
        Sector::Dirichlet => &flow.p,
    };
    let mut used = vec![false; n];
    let mut shares = Vec::new();
    for mode in 0..n {
        let mut nearest = f64::MAX;
        let mut pick = 0usize;
        for candidate in 0..n {
            let gap = wrap_delta(principal[candidate] - wrap_pi(flow.args[mode])).abs();
            if !used[candidate] && gap < nearest {
                nearest = gap;
                pick = candidate;
            }
        }
        used[pick] = true;
        if !near(mode) {
            continue;
        }
        let mut real = vec![0.0; n];
        let mut imaginary = vec![0.0; n];
        for row in 0..n {
            for column in 0..n {
                let weight = vectors[pick * n + column];
                real[row] += half[row * n + column] * weight.re;
                imaginary[row] += half[row * n + column] * weight.im;
            }
        }
        let size = dot(&real, &real) + dot(&imaginary, &imaginary);
        let inside: f64 = ends
            .iter()
            .map(|end| dot(end, &real).powi(2) + dot(end, &imaginary).powi(2))
            .sum();
        let share = inside / size;
        if !share.is_finite() {
            return Err(SiError::runtime("the direction of a kernel mode was not finite").into());
        }
        let crossed = flow.excluded_modes.contains(&mode)
            || flow
                .crossings
                .iter()
                .rev()
                .find(|hit| hit.mode == mode)
                .is_some_and(|hit| (hit.level - flow.args[mode]).abs() < PI);
        shares.push(EndShare {
            mode,
            offset: wrap_delta(flow.args[mode] - PI),
            share,
            crossed,
        });
    }
    Ok(pick_null_modes(shares, tolerance))
}

/// Share of the known null directions from which a mode is one of them and not
/// a mixture.
const OWN_DIRECTION: f64 = 0.9;

/// How much of the known null directions one kernel mode has.
struct EndShare {
    mode: usize,
    /// Angle from the cut.
    offset: f64,
    share: f64,
    crossed: bool,
}

fn pick_null_modes(mut shares: Vec<EndShare>, tolerance: f64) -> Vec<usize> {
    shares.sort_by(|left, right| left.offset.total_cmp(&right.offset));
    let mut groups: Vec<Vec<EndShare>> = Vec::new();
    let mut total = 0.0;
    for entry in shares {
        total += entry.share;
        match groups.last_mut() {
            Some(group)
                if group
                    .last()
                    .is_some_and(|last| entry.offset - last.offset <= tolerance) =>
            {
                group.push(entry)
            }
            _ => groups.push(vec![entry]),
        }
    }
    // Each group gets the whole part of its share, and the largest remainders
    // get what is left of the total.
    let sums: Vec<f64> = groups
        .iter()
        .map(|group| group.iter().map(|entry| entry.share).sum())
        .collect();
    let mut counts: Vec<usize> = sums.iter().map(|sum| sum.floor() as usize).collect();
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by(|left, right| sums[*right].fract().total_cmp(&sums[*left].fract()));
    let left = (total.round() as usize).saturating_sub(counts.iter().sum());
    for group in order.into_iter().take(left) {
        counts[group] += 1;
    }
    let mut found = Vec::new();
    for (mut group, count) in groups.into_iter().zip(counts) {
        group.sort_by_key(|entry| (entry.share < OWN_DIRECTION, entry.crossed));
        found.extend(group.iter().take(count).map(|entry| entry.mode));
    }
    found
}

/// Gram-Schmidt on the columns of an `n` by `n` matrix. The eigenvectors of a
/// unitary matrix are orthogonal already, except those of equal eigenvalues.
fn orthonormal_columns(
    mut columns: Vec<lapack::c64>,
    n: usize,
) -> Result<Vec<lapack::c64>, ConjugateError> {
    for column in 0..n {
        let (kept, rest) = columns.split_at_mut(column * n);
        let current = &mut rest[..n];
        for _ in 0..2 {
            for previous in kept.chunks_exact(n) {
                let overlap: lapack::c64 = previous
                    .iter()
                    .zip(current.iter())
                    .map(|(left, right)| left.conj() * right)
                    .sum();
                for (slot, value) in current.iter_mut().zip(previous) {
                    *slot -= overlap * value;
                }
            }
        }
        let norm = current
            .iter()
            .map(|value| value.norm_sqr())
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || norm <= n as f64 * f64::EPSILON {
            return Err(SiError::runtime("the Cayley eigenvectors are linearly dependent").into());
        }
        for slot in current {
            *slot /= norm;
        }
    }
    Ok(columns)
}

fn cayley_flow(
    pieces: &[(f64, Vec<f64>)],
    n: usize,
    sector: Sector,
) -> Result<CayleyFlow, ConjugateError> {
    if n == 0 {
        return Err(SiError::value("the Jacobi frame is empty").into());
    }
    let mut y = vec![0.0; n * n];
    let mut p = vec![0.0; n * n];
    let mut args = vec![0.0; n];
    // Both frames have Cayley value -I at τ = 0, so every argument starts at π.
    // That initial cut is the boundary condition and is not an interior crossing.
    for i in 0..n {
        args[i] = PI;
    }
    match sector {
        Sector::Neumann => {
            for i in 0..n {
                y[i * n + i] = 1.0;
            }
        }
        Sector::Dirichlet => {
            for i in 0..n {
                p[i * n + i] = 1.0;
            }
        }
    }
    let mut crossings = Vec::new();
    let mut pending: Vec<Option<PendingCross>> = (0..n).map(|_| None).collect();
    let mut time = 0.0;
    let mut speeds = vec![0.0; n];
    let mut substeps = 0usize;
    for (duration, curvature) in pieces {
        let (values, vectors) = eigh(curvature, n)?;
        let mut rate = 0.0;
        for value in &values {
            if !value.is_finite() {
                return Err(SiError::NonFiniteCurvature.into());
            }
            let speed = value.abs().sqrt();
            if !speed.is_finite() {
                return Err(SiError::runtime("a Jacobi curvature rate was not finite").into());
            }
            if speed > rate {
                rate = speed;
            }
        }
        let mut steps = 1usize;
        let longest = *duration * rate / PHASE_STEP;
        while (steps as f64) < longest {
            steps = steps.saturating_mul(2);
            if steps > 1_048_576 {
                return Err(SiError::runtime("a Jacobi step needed too many substeps").into());
            }
        }
        let mut done = 0.0;
        while done < *duration {
            let mut width = *duration / steps as f64;
            if done + width > *duration {
                width = *duration - done;
            }
            let mut guard = 0u32;
            loop {
                let Some((next_y, next_p)) = advance_frame(&y, &p, &values, &vectors, n, width)?
                else {
                    if width > *duration * 1.0e-9 && guard < 20 {
                        width *= 0.5;
                        guard += 1;
                        continue;
                    }
                    return Err(ConjugateError::Ambiguous(AmbiguousCrossing {
                        tau: time + done,
                        gap: 0.0,
                        slope: 0.0,
                        tolerance: 0.35,
                    }));
                };
                let principal = cayley_arguments(&next_y, &next_p, n, sector)?;
                let assignment = assign_principal(&args, &principal, &speeds, width);
                let mut jump = 0.0;
                let mut next_args = vec![0.0; n];
                let mut failed = false;
                for mode in 0..n {
                    let previous = wrap_pi(args[mode]);
                    let delta = wrap_delta(principal[assignment[mode]] - previous);
                    let size = delta.abs();
                    if !size.is_finite() {
                        return Err(SiError::runtime("a Jacobi phase jump was not finite").into());
                    }
                    if size > 0.35 {
                        failed = true;
                        jump = size;
                        break;
                    }
                    if size > jump {
                        jump = size;
                    }
                    next_args[mode] = args[mode] + delta;
                }
                if failed && width > *duration * 1.0e-9 && guard < 20 {
                    width *= 0.5;
                    guard += 1;
                    continue;
                }
                if failed {
                    return Err(ConjugateError::Ambiguous(AmbiguousCrossing {
                        tau: time + done,
                        gap: jump,
                        slope: jump / width,
                        tolerance: 0.35,
                    }));
                }
                for mode in 0..n {
                    let fresh = odd_crossings(args[mode], next_args[mode]);
                    if let Some(hit) = pending[mode].take() {
                        if cut_cleared(next_args[mode], hit.level, hit.direction) {
                            crossings.push(Crossing {
                                time: hit.time,
                                direction: hit.direction,
                                mode,
                                level: hit.level,
                            });
                        } else if !cut_returned(next_args[mode], hit.level, hit.direction) {
                            pending[mode] = Some(hit);
                        }
                    }
                    let parked = speeds[mode].abs() <= PARKED_SPEED;
                    for (level, direction) in fresh {
                        let span = next_args[mode] - args[mode];
                        let fraction = if span == 0.0 {
                            1.0
                        } else {
                            (level - args[mode]) / span
                        };
                        let when = time + done + fraction * width;
                        if parked && !cut_cleared(next_args[mode], level, direction) {
                            pending[mode] = Some(PendingCross {
                                time: when,
                                direction,
                                level,
                            });
                        } else {
                            crossings.push(Crossing {
                                time: when,
                                direction,
                                mode,
                                level,
                            });
                        }
                    }
                }
                for mode in 0..n {
                    let delta = next_args[mode] - args[mode];
                    if width > 0.0 && delta.abs() > 1.0e-14 {
                        speeds[mode] = delta / width;
                    }
                }
                y = next_y;
                p = next_p;
                args = next_args;
                done += width;
                substeps += 1;
                break;
            }
        }
        time += *duration;
    }
    let (kernel_modes, excluded_modes) = classify_endpoint(
        EndpointState {
            y: &y,
            p: &p,
            args: &args,
            speeds: &speeds,
            n,
            sector,
            end: time,
            pending: &pending,
        },
        &mut crossings,
    )?;
    Ok(CayleyFlow {
        crossings,
        args,
        speeds,
        kernel_modes,
        excluded_modes,
        substeps,
        y,
        p,
    })
}

struct EndpointState<'a> {
    y: &'a [f64],
    p: &'a [f64],
    args: &'a [f64],
    speeds: &'a [f64],
    n: usize,
    sector: Sector,
    end: f64,
    pending: &'a [Option<PendingCross>],
}

fn classify_endpoint(
    state: EndpointState<'_>,
    crossings: &mut Vec<Crossing>,
) -> Result<(Vec<usize>, Vec<usize>), ConjugateError> {
    let EndpointState {
        y,
        p,
        args,
        speeds,
        n,
        sector,
        end,
        pending,
    } = state;
    let matrix = match sector {
        Sector::Neumann => p,
        Sector::Dirichlet => y,
    };
    let sigma = smallest_singular(matrix, n)?;
    if !sigma.is_finite() {
        return Err(SiError::runtime("a Jacobi singular value was not finite").into());
    }
    let mut kernel_modes = Vec::new();
    for mode in 0..n {
        if !args[mode].is_finite() || !speeds[mode].is_finite() {
            return Err(SiError::runtime("a Jacobi phase was not finite").into());
        }
        let gap = gap_to_odd_multiple(args[mode]);
        if !gap.is_finite() {
            return Err(SiError::runtime("a Jacobi phase gap was not finite").into());
        }
        if gap < GRAY_PHASE {
            let parked = speeds[mode].abs() <= PARKED_SPEED;
            if parked && sigma <= gap {
                kernel_modes.push(mode);
            } else if gap <= KERNEL_PHASE && sigma <= KERNEL_PHASE {
                kernel_modes.push(mode);
            }
        }
    }
    let mut excluded_modes = Vec::new();
    if !kernel_modes.is_empty() {
        let keep_after = end - 1.0e-7 * (1.0 + end.abs());
        for hit in crossings.iter() {
            if hit.time >= keep_after
                && kernel_modes.contains(&hit.mode)
                && !excluded_modes.contains(&hit.mode)
            {
                excluded_modes.push(hit.mode);
            }
        }
        for (mode, pending_hit) in pending.iter().enumerate() {
            if let Some(hit) = pending_hit {
                if hit.time >= keep_after
                    && kernel_modes.contains(&mode)
                    && !excluded_modes.contains(&mode)
                {
                    excluded_modes.push(mode);
                }
            }
        }
        crossings.retain(|hit| !(hit.time >= keep_after && kernel_modes.contains(&hit.mode)));
    }
    Ok((kernel_modes, excluded_modes))
}

fn odd_crossings(start: f64, end: f64) -> Vec<(f64, i32)> {
    let mut found = Vec::new();
    if start == end {
        return found;
    }
    let direction = if end > start { 1 } else { -1 };
    let low = if start < end { start } else { end };
    let high = if start < end { end } else { start };
    let mut multiple = (low / PI).floor() as i64 + 1;
    let last = (high / PI).floor() as i64;
    while multiple <= last {
        let level = multiple as f64 * PI;
        let crossed = (start < level && level <= end) || (end <= level && level < start);
        if multiple % 2 != 0 && crossed {
            found.push((level, direction));
        }
        multiple += 1;
    }
    found
}

fn cut_cleared(theta: f64, level: f64, direction: i32) -> bool {
    if direction > 0 {
        theta >= level + CROSS_HYSTERESIS
    } else {
        theta <= level - CROSS_HYSTERESIS
    }
}

fn cut_returned(theta: f64, level: f64, direction: i32) -> bool {
    if direction > 0 {
        theta < level
    } else {
        theta > level
    }
}

/// Greedy match of tracked angles to new principal values.
///
/// A kernel parked on the cut has the same position cost as the mode that
/// crosses it. That tie is broken by the previous angular velocity. Any larger
/// position gap keeps the nearest principal value, in mode order.
fn assign_principal(args: &[f64], principal: &[f64], speeds: &[f64], width: f64) -> Vec<usize> {
    let n = args.len();
    let mut used = vec![false; n];
    let mut assignment = vec![0usize; n];
    for mode in 0..n {
        let previous = wrap_pi(args[mode]);
        let predicted = speeds[mode] * width;
        let mut best_pos = 1.0e300;
        let mut best_velocity = 1.0e300;
        let mut pick = 0usize;
        for candidate in 0..n {
            if used[candidate] {
                continue;
            }
            let delta = wrap_delta(principal[candidate] - previous);
            let position = delta.abs();
            let velocity = (delta - predicted).abs();
            let pos_key = (position * 1.0e12).round();
            let better = pos_key < best_pos || (pos_key == best_pos && velocity < best_velocity);
            if better {
                best_pos = pos_key;
                best_velocity = velocity;
                pick = candidate;
            }
        }
        used[pick] = true;
        assignment[mode] = pick;
    }
    assignment
}

/// Square Hungarian assignment. `cost[row][column]`, returns the column of each row.
pub(crate) fn hungarian(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![1.0e300; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = 1.0e300;
            let mut j1 = 0usize;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut assignment = vec![0usize; n];
    for column in 1..=n {
        if p[column] != 0 {
            assignment[p[column] - 1] = column - 1;
        }
    }
    assignment
}

fn gap_to_odd_multiple(theta: f64) -> f64 {
    let units = theta / PI;
    let nearest = units.round();
    let odd = if (nearest as i64) % 2 != 0 {
        nearest
    } else if units >= nearest {
        nearest + 1.0
    } else {
        nearest - 1.0
    };
    (units - odd).abs() * PI
}

fn wrap_pi(theta: f64) -> f64 {
    let tau = 2.0 * PI;
    let shifted = (theta + PI) % tau;
    let positive = if shifted < 0.0 {
        shifted + tau
    } else {
        shifted
    };
    positive - PI
}

fn wrap_delta(delta: f64) -> f64 {
    wrap_pi(delta)
}

fn smallest_singular(matrix: &[f64], n: usize) -> Result<f64, ConjugateError> {
    let mut gram = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            let mut sum = 0.0;
            for inner in 0..n {
                sum += matrix[inner * n + row] * matrix[inner * n + column];
            }
            gram[row * n + column] = sum;
        }
    }
    let values = linalg::eigvalsh(&gram, n)?;
    let mut norm = 0.0;
    for value in &values {
        if !value.is_finite() {
            return Err(SiError::runtime("a Jacobi Gram eigenvalue was not finite").into());
        }
        if *value > norm {
            norm = *value;
        }
    }
    let smallest = values[0];
    // `AᵀA` is positive semidefinite. A negative eigenvalue is the rounding of
    // a zero singular value when it stays inside a Weyl ulp of the spectral
    // norm, and a failure of the product otherwise.
    let roundoff = (n as f64) * f64::EPSILON * norm;
    if smallest < 0.0 {
        if smallest < -roundoff {
            return Err(SiError::runtime("a Jacobi Gram eigenvalue was negative").into());
        }
        return Ok(0.0);
    }
    Ok(smallest.sqrt())
}

fn advance_frame(
    y: &[f64],
    p: &[f64],
    values: &[f64],
    vectors: &[f64],
    n: usize,
    h: f64,
) -> Result<Option<(Vec<f64>, Vec<f64>)>, ConjugateError> {
    let mut coeff_y = vec![0.0; n * n];
    let mut coeff_p = vec![0.0; n * n];
    for mode in 0..n {
        for column in 0..n {
            let mut y_sum = 0.0;
            let mut p_sum = 0.0;
            for row in 0..n {
                let weight = vectors[row * n + mode];
                y_sum += weight * y[row * n + column];
                p_sum += weight * p[row * n + column];
            }
            coeff_y[mode * n + column] = y_sum;
            coeff_p[mode * n + column] = p_sum;
        }
    }
    for mode in 0..n {
        let lambda = values[mode];
        let (diagonal, upper, lower) = if lambda > 0.0 {
            let rate = lambda.sqrt();
            let argument = h * rate;
            (
                rgsafemath_core::cosh_certified(argument),
                rgsafemath_core::sinh_certified(argument) / rate,
                rate * rgsafemath_core::sinh_certified(argument),
            )
        } else if lambda < 0.0 {
            let rate = (-lambda).sqrt();
            let argument = h * rate;
            (
                rgsafemath_core::cos_certified(argument),
                rgsafemath_core::sin_certified(argument) / rate,
                -rate * rgsafemath_core::sin_certified(argument),
            )
        } else {
            (1.0, h, 0.0)
        };
        for column in 0..n {
            let y_coeff = coeff_y[mode * n + column];
            let p_coeff = coeff_p[mode * n + column];
            coeff_y[mode * n + column] = diagonal * y_coeff + upper * p_coeff;
            coeff_p[mode * n + column] = lower * y_coeff + diagonal * p_coeff;
        }
    }
    let mut next_y = vec![0.0; n * n];
    let mut next_p = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            let mut y_sum = 0.0;
            let mut p_sum = 0.0;
            for mode in 0..n {
                let weight = vectors[row * n + mode];
                y_sum += weight * coeff_y[mode * n + column];
                p_sum += weight * coeff_p[mode * n + column];
            }
            next_y[row * n + column] = y_sum;
            next_p[row * n + column] = p_sum;
        }
    }
    rescale_frame(&mut next_y, &mut next_p);
    if next_y.iter().any(|entry| !entry.is_finite())
        || next_p.iter().any(|entry| !entry.is_finite())
    {
        return Err(SiError::runtime("a Jacobi frame overflowed").into());
    }
    if !recondition_frame(&mut next_y, &mut next_p, n)? {
        return Ok(None);
    }
    Ok(Some((next_y, next_p)))
}

/// Right-action that makes the columns of `(Y, P)` orthonormal.
///
/// The Cayley eigenvalues are invariant under that action. Returns false when
/// the plane has already lost rank, so the caller can shorten the step.
fn recondition_frame(y: &mut [f64], p: &mut [f64], n: usize) -> Result<bool, ConjugateError> {
    let mut gram = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            let mut dot = 0.0;
            for index in 0..n {
                dot += y[index * n + col] * y[index * n + row]
                    + p[index * n + col] * p[index * n + row];
            }
            gram[col * n + row] = dot;
        }
    }
    let (values, vectors) = eigh(&gram, n)?;
    let largest = values[n - 1];
    if !(largest > 0.0) || values[0] <= largest * 1.0e-12 {
        return Ok(false);
    }
    let mut inv_sqrt = vec![0.0; n];
    for mode in 0..n {
        inv_sqrt[mode] = 1.0 / values[mode].sqrt();
    }
    let mut factor = vec![0.0; n * n];
    for row in 0..n {
        for col in 0..n {
            let mut sum = 0.0;
            for mode in 0..n {
                sum += vectors[row * n + mode] * inv_sqrt[mode] * vectors[col * n + mode];
            }
            factor[row * n + col] = sum;
        }
    }
    let old_y = y.to_vec();
    let old_p = p.to_vec();
    for row in 0..n {
        for col in 0..n {
            let mut y_sum = 0.0;
            let mut p_sum = 0.0;
            for inner in 0..n {
                y_sum += old_y[row * n + inner] * factor[inner * n + col];
                p_sum += old_p[row * n + inner] * factor[inner * n + col];
            }
            y[row * n + col] = y_sum;
            p[row * n + col] = p_sum;
        }
    }
    Ok(true)
}

fn rescale_frame(y: &mut [f64], p: &mut [f64]) {
    let mut scale = 0.0;
    for entry in y.iter().chain(p.iter()) {
        let size = entry.abs();
        if size > scale {
            scale = size;
        }
    }
    if scale > 1.0e6 {
        for entry in y.iter_mut().chain(p.iter_mut()) {
            *entry /= scale;
        }
    }
}

fn cayley_arguments(
    y: &[f64],
    p: &[f64],
    n: usize,
    sector: Sector,
) -> Result<Vec<f64>, ConjugateError> {
    Ok(cayley_spectrum(y, p, n, sector, false)?.0)
}

/// Arguments of the Cayley eigenvalues, and with `with_vectors` the
/// eigenvectors, one column after the other.
fn cayley_spectrum(
    y: &[f64],
    p: &[f64],
    n: usize,
    sector: Sector,
    with_vectors: bool,
) -> Result<(Vec<f64>, Vec<lapack::c64>), ConjugateError> {
    let (job, mut vectors) = if with_vectors {
        (b'V', vec![lapack::c64::new(0.0, 0.0); n * n])
    } else {
        (b'N', Vec::new())
    };
    let mut b = vec![lapack::c64::new(0.0, 0.0); n * n];
    let mut a = vec![lapack::c64::new(0.0, 0.0); n * n];
    for column in 0..n {
        for row in 0..n {
            let y_ij = y[row * n + column];
            let p_ij = p[row * n + column];
            let (real_b, imag_b, real_a, imag_a) = match sector {
                Sector::Neumann => (p_ij, y_ij, p_ij, -y_ij),
                Sector::Dirichlet => (y_ij, p_ij, y_ij, -p_ij),
            };
            b[column * n + row] = lapack::c64::new(real_b, imag_b);
            a[column * n + row] = lapack::c64::new(real_a, imag_a);
        }
    }
    let mut ipiv = vec![0i32; n];
    let mut info = 0i32;
    unsafe {
        lapack::zgesv(
            n as i32, n as i32, &mut b, n as i32, &mut ipiv, &mut a, n as i32, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("zgesv info {info}")).into());
    }
    let mut eigenvalues = vec![lapack::c64::new(0.0, 0.0); n];
    let mut work = [lapack::c64::new(0.0, 0.0); 1];
    let mut rwork = vec![0.0; 2 * n];
    info = 0;
    unsafe {
        lapack::zgeev(
            b'N',
            job,
            n as i32,
            &mut a,
            n as i32,
            &mut eigenvalues,
            &mut [],
            1,
            &mut vectors,
            n as i32,
            &mut work,
            -1,
            &mut rwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("zgeev workspace info {info}")).into());
    }
    let lwork = work[0].re as i32;
    if lwork < 1 {
        return Err(SiError::runtime("zgeev returned an empty workspace").into());
    }
    // zgesv overwrote `a` with the Cayley matrix; zgeev's query also overwrote it.
    // Rebuild and solve once more so the eigenvalues see the Cayley matrix.
    let mut b = vec![lapack::c64::new(0.0, 0.0); n * n];
    let mut a = vec![lapack::c64::new(0.0, 0.0); n * n];
    for column in 0..n {
        for row in 0..n {
            let y_ij = y[row * n + column];
            let p_ij = p[row * n + column];
            let (real_b, imag_b, real_a, imag_a) = match sector {
                Sector::Neumann => (p_ij, y_ij, p_ij, -y_ij),
                Sector::Dirichlet => (y_ij, p_ij, y_ij, -p_ij),
            };
            b[column * n + row] = lapack::c64::new(real_b, imag_b);
            a[column * n + row] = lapack::c64::new(real_a, imag_a);
        }
    }
    info = 0;
    unsafe {
        lapack::zgesv(
            n as i32, n as i32, &mut b, n as i32, &mut ipiv, &mut a, n as i32, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("zgesv info {info}")).into());
    }
    let mut work = vec![lapack::c64::new(0.0, 0.0); lwork as usize];
    info = 0;
    unsafe {
        lapack::zgeev(
            b'N',
            job,
            n as i32,
            &mut a,
            n as i32,
            &mut eigenvalues,
            &mut [],
            1,
            &mut vectors,
            n as i32,
            &mut work,
            lwork,
            &mut rwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("zgeev info {info}")).into());
    }
    let mut arguments = Vec::with_capacity(n);
    for value in &eigenvalues {
        arguments.push(rgsafemath_core::atan2_certified(value.im, value.re));
    }
    Ok((arguments, vectors))
}

/// `ln|det'(M − I)|` from a cyclic multiple-shooting system.
///
/// Each local transfer is split before its condition number reaches the
/// orthogonality resolution. The periodic determinant is then taken without
/// ever multiplying the local transfers into a collapsed monodromy matrix.
fn multiple_shooting_log_abs(
    samples: &[(f64, Vec<f64>)],
    n: usize,
    border: &[Vec<f64>],
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    n_remove: usize,
    section_tau: f64,
) -> Result<(f64, usize), SiError> {
    let m = 2 * n;
    let period = samples_period(samples)?;
    let retained = retained_growth(m);
    let mut max_rate = 0.0_f64;
    for (_, curvature) in samples {
        let (values, _) = eigh(curvature, n)?;
        let rate = values
            .iter()
            .fold(0.0_f64, |current, value| current.max(value.abs().sqrt()));
        max_rate = max_rate.max(rate);
    }
    let required = (2.0 * period * max_rate / retained).ceil() as usize;
    let mut block_count = 1usize;
    while block_count < required {
        block_count = block_count
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("shooting block count overflowed"))?;
    }
    if block_count > samples.len() || samples.len() % block_count != 0 {
        return Err(SiError::coarse(
            "the fluctuation grid does not resolve the fixed shooting sections",
        ));
    }
    let steps_per_block = samples.len() / block_count;
    let mut transfers = Vec::with_capacity(block_count);
    let mut durations = Vec::with_capacity(block_count);
    let mut accumulated = identity(m);
    let mut accumulated_duration = 0.0;
    for (step, (h, curvature)) in samples.iter().enumerate() {
        let (values, vectors) = eigh(curvature, n)?;
        let local = local_transfer(&values, &vectors, n, *h)?;
        accumulated = multiply(&local, &accumulated, m);
        accumulated_duration += *h;
        if (step + 1) % steps_per_block == 0 {
            transfers.push(accumulated);
            durations.push(accumulated_duration);
            accumulated = identity(m);
            accumulated_duration = 0.0;
        }
    }
    let blocks = transfers.len();
    if blocks == 0 {
        return Err(SiError::runtime("the monodromy has no shooting blocks"));
    }
    let phase_bases = if n_remove == 1 {
        Some(phase_aligned_transfers(
            &mut transfers,
            &durations,
            coeff,
            k_count,
            beta,
            masses,
            section_tau,
        )?)
    } else {
        None
    };
    let state_width = blocks
        .checked_mul(m)
        .ok_or_else(|| SiError::runtime("multiple-shooting width overflowed"))?;
    let width = state_width
        .checked_add(border.len())
        .ok_or_else(|| SiError::runtime("bordered shooting width overflowed"))?;
    let entries = width
        .checked_mul(width)
        .ok_or_else(|| SiError::runtime("multiple-shooting storage overflowed"))?;
    let mut matrix = vec![0.0; entries];
    for block in 0..blocks {
        let row0 = block * m;
        let col0 = block * m;
        let next0 = ((block + 1) % blocks) * m;
        for row in 0..m {
            matrix[(row0 + row) * width + next0 + row] = 1.0;
            for column in 0..m {
                matrix[(row0 + row) * width + col0 + column] -= transfers[block][row * m + column];
            }
        }
    }
    let border_row = (blocks - 1) * m;
    for (slot, right) in border.iter().enumerate() {
        let mut left = vec![0.0; m];
        for coordinate in 0..n {
            left[coordinate] = -right[n + coordinate];
            left[n + coordinate] = right[coordinate];
        }
        let (left, right) = if let Some(bases) = &phase_bases {
            (
                transpose_apply(&bases[0], &left, m),
                transpose_apply(&bases[0], right, m),
            )
        } else {
            (left, right.clone())
        };
        for coordinate in 0..m {
            matrix[(border_row + coordinate) * width + state_width + slot] = left[coordinate];
            matrix[(state_width + slot) * width + coordinate] = right[coordinate];
        }
    }
    let mut log_abs = linalg::lu_logabs(&matrix, width)?;
    if n_remove == 1 {
        log_abs += phase_log_factor(coeff, k_count, beta, masses, section_tau)?;
    } else if n_remove > 1 {
        log_abs += border_log_factor(coeff, k_count, beta, masses, n_remove, section_tau)?;
    }
    if !log_abs.is_finite() {
        return Err(SiError::runtime(
            "the multiple-shooting log-determinant overflowed",
        ));
    }
    Ok((log_abs, blocks))
}

fn phase_aligned_transfers(
    transfers: &mut [Vec<f64>],
    durations: &[f64],
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    section_tau: f64,
) -> Result<Vec<Vec<f64>>, SiError> {
    // In the section basis Q_i e_0 = psi_i / |psi_i|, linearity gives
    // Q_(i+1)^T T_i Q_i e_0 = (|psi_(i+1)| / |psi_i|) e_0.  Setting this
    // column to e_0 normalizes both endpoints independently and loses the
    // section-coordinate Jacobian.
    let state_width = 2 * masses.len();
    let mut bases = Vec::with_capacity(transfers.len());
    let mut norms = Vec::with_capacity(transfers.len() + 1);
    let mut tau = section_tau;
    for duration in durations {
        let state = phase_mode(coeff, k_count, beta, masses, tau);
        let norm = dot(&state, &state).sqrt();
        if !matches!(norm.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater)) {
            return Err(SiError::runtime("the shooting phase mode vanished"));
        }
        let unit: Vec<f64> = state.iter().map(|value| value / norm).collect();
        bases.push(orthogonal_phase_basis(&unit));
        norms.push(norm);
        tau += duration;
        if tau >= beta {
            tau -= beta;
        }
    }
    norms.push(norms[0]);
    for block in 0..transfers.len() {
        let next = (block + 1) % transfers.len();
        let right = multiply(&transfers[block], &bases[block], state_width);
        let mut aligned = transpose_multiply(&bases[next], &right, state_width);
        for row in 0..state_width {
            aligned[row * state_width] = 0.0;
        }
        aligned[0] = norms[block + 1] / norms[block];
        transfers[block] = aligned;
    }
    Ok(bases)
}

fn orthogonal_phase_basis(phase: &[f64]) -> Vec<f64> {
    let n = phase.len();
    let sign = if phase[0] >= 0.0 { 1.0 } else { -1.0 };
    let mut vector = phase.to_vec();
    vector[0] += sign;
    let norm2 = dot(&vector, &vector);
    let mut basis = identity(n);
    for row in 0..n {
        for column in 0..n {
            basis[row * n + column] -= 2.0 * vector[row] * vector[column] / norm2;
        }
        basis[row * n] *= -sign;
    }
    basis
}

fn transpose_multiply(left: &[f64], right: &[f64], n: usize) -> Vec<f64> {
    let mut product = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            for inner in 0..n {
                product[row * n + column] += left[inner * n + row] * right[inner * n + column];
            }
        }
    }
    product
}

fn transpose_apply(matrix: &[f64], vector: &[f64], n: usize) -> Vec<f64> {
    let mut product = vec![0.0; n];
    for row in 0..n {
        for column in 0..n {
            product[row] += matrix[column * n + row] * vector[column];
        }
    }
    product
}

fn phase_log_factor(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    section_tau: f64,
) -> Result<f64, SiError> {
    let section = phase_mode(coeff, k_count, beta, masses, section_tau);
    let section_norm2 = dot(&section, &section);
    let (_, kinetic_norm2) =
        crate::spectral::kinetic_integrals(coeff, k_count, masses.len(), beta, masses);
    if !(section_norm2 > 0.0 && kinetic_norm2 > 0.0) {
        return Err(SiError::runtime(
            "the shooting phase normalization vanished",
        ));
    }
    Ok(rgsafemath_core::ln_certified(kinetic_norm2)
        - rgsafemath_core::ln_certified(section_norm2)
        - 2.0 * rgsafemath_core::ln_certified(beta))
}

/// Scale of a determinant bordered with the rigid motions and the phase mode.
///
/// The border is orthonormal at the section. The primed determinant leaves out modes that
/// are orthonormal over the period. The two differ by the Gram determinant of the modes over
/// the period, divided by that of their states at the section. Only a translation has the
/// same length everywhere: a rotation and the phase mode change theirs along the orbit.
fn border_log_factor(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    n_remove: usize,
    section_tau: f64,
) -> Result<f64, SiError> {
    let d = masses.len();
    let atoms = crate::spectral::cartesian_atoms(d)
        .ok_or_else(|| SiError::value("rigid monodromy modes require Cartesian atoms"))?;
    let motion = crate::hill::hill_border_motion(d, n_remove)?;
    let modes = crate::spectral::rigid_modes(motion, atoms);
    // The axes stay those of the section: a null mode is one rotation along the whole orbit.
    let start = orbit_point(coeff, k_count, d, beta, section_tau, None)?;
    let axes = crate::spectral::rotation_axes(&start, masses, modes.rotations)?;
    let states = |tau: f64| -> Result<Vec<Vec<f64>>, SiError> {
        let geometry = orbit_point(coeff, k_count, d, beta, tau, None)?;
        let velocity = orbit_velocity(coeff, k_count, d, beta, tau, None)?;
        let mut states =
            rigid_states_about(&geometry, &velocity, masses, modes.translations, &axes)?;
        states.truncate(n_remove - 1);
        states.push(phase_mode(coeff, k_count, beta, masses, tau));
        Ok(states)
    };
    let gram = |states: &[Vec<f64>], width: usize| -> Vec<f64> {
        states
            .iter()
            .flat_map(|left| {
                states
                    .iter()
                    .map(move |right| dot(&left[..width], &right[..width]))
            })
            .collect()
    };
    let section = gram(&states(section_tau)?, 2 * d);
    // The products hold cosines up to 2 (k_count - 1), which this many nodes integrate exactly.
    let nodes = 2 * k_count;
    let weight = beta / nodes as f64;
    let mut period = vec![0.0; n_remove * n_remove];
    for node in 0..nodes {
        saxpy(
            &mut period,
            weight,
            &gram(&states(node as f64 * weight)?, d),
        );
    }
    // A cold orbit hardly accelerates at its ends, so its phase mode is short there: each mode
    // is brought to unit length before the elimination.
    let log_det = |gram: &[f64]| -> Result<f64, SiError> {
        let lengths: Vec<f64> = (0..n_remove)
            .map(|mode| gram[mode * n_remove + mode].sqrt())
            .collect();
        if lengths.iter().any(|length| !(*length > 0.0)) {
            return Err(SiError::runtime("the border normalization vanished"));
        }
        let unit: Vec<f64> = gram
            .iter()
            .enumerate()
            .map(|(at, value)| value / lengths[at / n_remove] / lengths[at % n_remove])
            .collect();
        let scale: f64 = lengths
            .iter()
            .map(|length| 2.0 * rgsafemath_core::ln_certified(*length))
            .sum();
        Ok(scale + linalg::lu_logabs(&unit, n_remove)?)
    };
    let factor = log_det(&period)?
        - log_det(&section)?
        - 2.0 * n_remove as f64 * rgsafemath_core::ln_certified(beta);
    if !factor.is_finite() {
        return Err(SiError::runtime("the border normalization vanished"));
    }
    Ok(factor)
}

fn retained_growth(m: usize) -> f64 {
    -rgsafemath_core::ln_certified(((m * m) as f64 * f64::EPSILON).sqrt())
}

fn identity(n: usize) -> Vec<f64> {
    let mut matrix = vec![0.0; n * n];
    for index in 0..n {
        matrix[index * n + index] = 1.0;
    }
    matrix
}

fn multiply(left: &[f64], right: &[f64], n: usize) -> Vec<f64> {
    let mut product = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            let mut value = 0.0;
            for inner in 0..n {
                value += left[row * n + inner] * right[inner * n + column];
            }
            product[row * n + column] = value;
        }
    }
    product
}

fn local_transfer(values: &[f64], vectors: &[f64], n: usize, h: f64) -> Result<Vec<f64>, SiError> {
    let m = 2 * n;
    let mut transfer = vec![0.0; m * m];
    for mode in 0..n {
        let lambda = values[mode];
        let (diagonal, upper, lower) = if lambda > 0.0 {
            let rate = lambda.sqrt();
            let argument = h * rate;
            (
                rgsafemath_core::cosh_certified(argument),
                rgsafemath_core::sinh_certified(argument) / rate,
                rate * rgsafemath_core::sinh_certified(argument),
            )
        } else if lambda < 0.0 {
            let rate = (-lambda).sqrt();
            let argument = h * rate;
            (
                rgsafemath_core::cos_certified(argument),
                rgsafemath_core::sin_certified(argument) / rate,
                -rate * rgsafemath_core::sin_certified(argument),
            )
        } else {
            (1.0, h, 0.0)
        };
        for row in 0..n {
            for column in 0..n {
                let outer = vectors[row * n + mode] * vectors[column * n + mode];
                transfer[row * m + column] += diagonal * outer;
                transfer[row * m + n + column] += upper * outer;
                transfer[(n + row) * m + column] += lower * outer;
                transfer[(n + row) * m + n + column] += diagonal * outer;
            }
        }
    }
    if transfer.iter().any(|entry| !entry.is_finite()) {
        return Err(SiError::runtime("a local shooting transfer overflowed"));
    }
    Ok(transfer)
}

fn border_modes(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    n_remove: usize,
    tau: f64,
) -> Result<Vec<Vec<f64>>, SiError> {
    let modes = raw_border_modes(coeff, k_count, beta, masses, n_remove, tau)?;
    orthonormalize_present(modes)
}

fn raw_border_modes(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    n_remove: usize,
    tau: f64,
) -> Result<Vec<Vec<f64>>, SiError> {
    if n_remove == 0 {
        return Ok(Vec::new());
    }
    let mut modes = Vec::with_capacity(n_remove);
    if n_remove > 1 {
        let need = n_remove - 1;
        let rigid = rigid_states(coeff, k_count, beta, masses, tau, None, n_remove)?;
        if rigid.len() < need {
            return Err(SiError::runtime(
                "the path has too few rigid shooting modes",
            ));
        }
        modes.extend(rigid.into_iter().take(need));
    }
    modes.push(phase_mode(coeff, k_count, beta, masses, tau));
    Ok(modes)
}

fn rigid_states(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    tau: f64,
    map: Option<ChirpMap>,
    n_remove: usize,
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = masses.len();
    let atoms = crate::spectral::cartesian_atoms(d)
        .ok_or_else(|| SiError::value("rigid monodromy modes require Cartesian atoms"))?;
    // The border count selects the frame, the same way the Hill kernel does.
    // Two rotations then use the principal axes, not the laboratory x and y.
    // A pure translation outside the Cartesian frames comes only from the
    // count the cold secant schedule declares. This call passes `None`, so a
    // rejected border stays a refusal.
    let motion = crate::hill::hill_border_motion(d, n_remove)?;
    let modes = crate::spectral::rigid_modes(motion, atoms);
    if modes.count() == 0 {
        return Err(SiError::value(
            "rigid monodromy modes require Cartesian atoms",
        ));
    }
    let geometry = orbit_point(coeff, k_count, d, beta, tau, map)?;
    let velocity = orbit_velocity(coeff, k_count, d, beta, tau, map)?;
    let axes = crate::spectral::rotation_axes(&geometry, masses, modes.rotations)?;
    rigid_states_about(&geometry, &velocity, masses, modes.translations, &axes)
}

/// Displacement and slope of the translations and of the rotations about `axes`.
fn rigid_states_about(
    geometry: &[f64],
    velocity: &[f64],
    masses: &[f64],
    translations: usize,
    axes: &[[f64; 3]],
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = masses.len();
    let atoms = d / 3;
    let mut total_mass = 0.0;
    let mut center = [0.0; 3];
    let mut center_velocity = [0.0; 3];
    for atom in 0..atoms {
        let mass = masses[3 * atom];
        total_mass += mass;
        for axis in 0..3 {
            center[axis] += mass * geometry[3 * atom + axis];
            center_velocity[axis] += mass * velocity[3 * atom + axis];
        }
    }
    if !(total_mass > 0.0) {
        return Err(SiError::value(
            "rigid monodromy modes require positive masses",
        ));
    }
    for axis in 0..3 {
        center[axis] /= total_mass;
        center_velocity[axis] /= total_mass;
    }
    let mut candidates = Vec::with_capacity(translations + axes.len());
    for axis in 0..translations {
        let mut state = vec![0.0; 2 * d];
        for atom in 0..atoms {
            state[3 * atom + axis] = masses[3 * atom + axis].sqrt();
        }
        candidates.push(state);
    }
    for e in axes {
        let mut state = vec![0.0; 2 * d];
        for atom in 0..atoms {
            let position = [
                geometry[3 * atom] - center[0],
                geometry[3 * atom + 1] - center[1],
                geometry[3 * atom + 2] - center[2],
            ];
            let motion_v = [
                velocity[3 * atom] - center_velocity[0],
                velocity[3 * atom + 1] - center_velocity[1],
                velocity[3 * atom + 2] - center_velocity[2],
            ];
            let rotated = axis_cross_vec(*e, position);
            let rotated_velocity = axis_cross_vec(*e, motion_v);
            for component in 0..3 {
                let root = masses[3 * atom + component].sqrt();
                state[3 * atom + component] = root * rotated[component];
                state[d + 3 * atom + component] = root * rotated_velocity[component];
            }
        }
        candidates.push(state);
    }
    Ok(candidates)
}

fn axis_cross_vec(axis: [f64; 3], vector: [f64; 3]) -> [f64; 3] {
    [
        axis[1] * vector[2] - axis[2] * vector[1],
        axis[2] * vector[0] - axis[0] * vector[2],
        axis[0] * vector[1] - axis[1] * vector[0],
    ]
}

fn phase_mode(coeff: &[f64], k_count: usize, beta: f64, masses: &[f64], tau: f64) -> Vec<f64> {
    let d = masses.len();
    let frequency = 2.0 * PI / beta;
    let mut phase = vec![0.0; 2 * d];
    for coordinate in 0..d {
        let root = masses[coordinate].sqrt();
        for mode in 1..k_count {
            let rate = frequency * mode as f64;
            let angle = rate * tau;
            let amplitude = coeff[mode * d + coordinate];
            phase[coordinate] -= root * rate * rgsafemath_core::sin_certified(angle) * amplitude;
            phase[d + coordinate] -=
                root * rate * rate * rgsafemath_core::cos_certified(angle) * amplitude;
        }
    }
    phase
}

/// The checked chirp map takes `θ ∈ [0, π]`. `cos θ` is even about `π`, so
/// the second half of the period reuses the first.
pub(crate) fn fold_half_period(theta: f64) -> f64 {
    if theta > PI {
        2.0 * PI - theta
    } else {
        theta
    }
}

fn cosine_series_on_map(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    map: ChirpMap,
    phi: f64,
    order: u32,
) -> Vec<f64> {
    let mut out = vec![0.0; d];
    for k in 0..k_count {
        let sample = map.basis(k, phi, order);
        for coordinate in 0..d {
            out[coordinate] += coeff[k * d + coordinate] * sample;
        }
    }
    out
}

fn orbit_point(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    beta: f64,
    tau: f64,
    map: Option<ChirpMap>,
) -> Result<Vec<f64>, SiError> {
    match map {
        None => Ok(cosine_point(coeff, k_count, d, beta, tau)),
        Some(map) => {
            let phi = map.forward(fold_half_period(2.0 * PI * tau / beta))?;
            Ok(cosine_series_on_map(coeff, k_count, d, map, phi, 0))
        }
    }
}

fn orbit_velocity(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    beta: f64,
    tau: f64,
    map: Option<ChirpMap>,
) -> Result<Vec<f64>, SiError> {
    let Some(map) = map else {
        return Ok(cosine_velocity(coeff, k_count, d, beta, tau));
    };
    let theta = 2.0 * PI * tau / beta;
    let phi = map.forward(fold_half_period(theta))?;
    let stretch = map.inverse(phi)?.g;
    if !stretch.is_finite() || stretch <= 0.0 {
        return Err(SiError::runtime("the chirp stretch is not positive"));
    }
    let direction = if theta > PI { -1.0 } else { 1.0 };
    let dphi_dtau = direction * (2.0 * PI / beta) / stretch;
    let mut velocity = vec![0.0; d];
    for k in 1..k_count {
        let weight = map.basis(k, phi, 1) * dphi_dtau;
        for coordinate in 0..d {
            velocity[coordinate] += weight * coeff[k * d + coordinate];
        }
    }
    Ok(velocity)
}

fn cosine_velocity(coeff: &[f64], k_count: usize, d: usize, beta: f64, tau: f64) -> Vec<f64> {
    let frequency = 2.0 * PI / beta;
    let mut velocity = vec![0.0; d];
    for mode in 1..k_count {
        let rate = frequency * mode as f64;
        let weight = -rate * rgsafemath_core::sin_certified(rate * tau);
        for coordinate in 0..d {
            velocity[coordinate] += weight * coeff[mode * d + coordinate];
        }
    }
    velocity
}

fn samples_period(samples: &[(f64, Vec<f64>)]) -> Result<f64, SiError> {
    let mut period = 0.0;
    for (h, _) in samples {
        period += *h;
    }
    if !(period > 0.0) {
        return Err(SiError::runtime("the shooting period vanished"));
    }
    Ok(period)
}

fn cosine_point(coeff: &[f64], k_count: usize, d: usize, beta: f64, tau: f64) -> Vec<f64> {
    let omega = 2.0 * PI / beta;
    let mut x = vec![0.0; d];
    for k in 0..k_count {
        let weight = rgsafemath_core::cos_certified(omega * k as f64 * tau);
        for a in 0..d {
            x[a] += weight * coeff[k * d + a];
        }
    }
    x
}

fn reduced_curvature<P: Pes>(
    x: &[f64],
    frame: &[Vec<f64>],
    sqrt_m: &[f64],
    pes: &mut P,
) -> Result<(Vec<f64>, f64, u64), SiError> {
    let n = frame.len();
    let d = x.len();
    let mut w = vec![0.0; n * n];
    let mut rho = 0.0_f64;
    let mut products = 0u64;
    for (column, direction) in frame.iter().enumerate() {
        let mut cart = vec![0.0; d];
        for a in 0..d {
            cart[a] = direction[a] / sqrt_m[a];
        }
        let jet = pes.directional(x, &cart)?;
        products += 1;
        if jet.value.len() != d {
            return Err(SiError::value("directional product length"));
        }
        let roundoff = jet.roundoff();
        if !roundoff.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("directional roundoff"),
            });
        }
        let mut image = vec![0.0; d];
        for a in 0..d {
            let entry = jet.value[a] / sqrt_m[a];
            if !entry.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("directional curvature"),
                });
            }
            image[a] = entry;
            let sample = roundoff / sqrt_m[a];
            if !sample.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("directional roundoff"),
                });
            }
            rho = rho.max(sample);
        }
        for (row, axis) in frame.iter().enumerate() {
            w[row * n + column] = dot(axis, &image);
        }
    }
    for row in 0..n {
        for column in (row + 1)..n {
            let mean = 0.5 * (w[row * n + column] + w[column * n + row]);
            w[row * n + column] = mean;
            w[column * n + row] = mean;
        }
    }
    Ok((w, rho, products))
}

/// Orthonormalize generators. A vanished or linearly dependent generator is an error.
fn orthonormalize_present(modes: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>, SiError> {
    let mut kept: Vec<Vec<f64>> = Vec::new();
    for mut mode in modes {
        let scale = dot(&mode, &mode).sqrt();
        if !scale.is_finite() || scale == 0.0 {
            return Err(SiError::runtime("a border generator vanished"));
        }
        for _ in 0..2 {
            for previous in &kept {
                let projection = dot(previous, &mode);
                saxpy(&mut mode, -projection, previous);
            }
        }
        let norm = dot(&mode, &mode).sqrt();
        let width = mode.len() as f64;
        if !norm.is_finite() || norm <= width * f64::EPSILON * scale {
            return Err(SiError::runtime("a border generator is linearly dependent"));
        }
        for value in &mut mode {
            *value /= norm;
        }
        kept.push(mode);
    }
    Ok(kept)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn saxpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (slot, value) in y.iter_mut().zip(x) {
        *slot += a * value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, Pes, PesDeriv};
    use crate::spectral::log_two_sinh;

    struct Curvature(f64);

    impl Pes for Curvature {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let value: Vec<f64> = v.iter().map(|component| self.0 * component).collect();
            let scale = value
                .iter()
                .fold(0.0_f64, |acc, entry| acc.max(entry.abs()));
            Ok(DirectionalProduct::quadratic(
                value,
                v.len() as u64,
                scale.max(self.0.abs()),
            ))
        }
    }

    fn constant_samples(beta: f64, count: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut coeff = vec![0.0; 2];
        coeff[0] = 0.2;
        let times: Vec<f64> = (0..count).map(|j| j as f64 * beta / count as f64).collect();
        let geom = vec![coeff[0]; count];
        (coeff, times, geom)
    }

    #[test]
    fn angle_assignment_is_the_minimum_cost_bijection() {
        let cost = vec![vec![0.2, 0.0], vec![0.0, 0.2]];
        assert_eq!(hungarian(&cost), vec![1, 0]);
        let identity = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        assert_eq!(hungarian(&identity), vec![0, 1]);
    }

    #[test]
    fn a_constant_norm_phase_mode_has_the_forman_identity() {
        let beta = 2.0 * PI;
        let count = 4usize;
        let duration = beta / count as f64;
        let mut transfers = Vec::with_capacity(count);
        for _ in 0..count {
            transfers
                .push(local_transfer(&[-1.0], &[1.0], 1, duration).expect("harmonic transfer"));
        }
        let durations = vec![duration; count];
        let coeff = [0.0, 1.0];
        phase_aligned_transfers(&mut transfers, &durations, &coeff, 2, beta, &[1.0], 0.0)
            .expect("phase alignment");
        let operations = 4.0 * count as f64;
        let bar = operations * f64::EPSILON;
        for transfer in transfers {
            assert!(
                (transfer[0] - 1.0).abs() <= bar && transfer[2].abs() <= bar,
                "phase column [{}, {}], bar {bar}",
                transfer[0],
                transfer[2]
            );
        }
        let got = phase_log_factor(&coeff, 2, beta, &[1.0], 0.0).expect("phase factor");
        let expected = -(4.0 * PI).ln();
        assert!(
            (got - expected).abs() <= bar,
            "phase factor {got}, expected {expected}, bar {bar}"
        );
    }

    #[test]
    fn a_translation_is_scaled_by_the_period_beside_a_phase_mode_that_hardly_accelerates() {
        // Two atoms move against each other, so no mode overlaps with another one. The two
        // cosines almost cancel in the acceleration at the turning point, as on a cold orbit.
        let masses = [1.0, 1.0, 1.0, 4.0, 4.0, 4.0];
        let beta = 700.0;
        let second = -0.25 * (1.0 - 1.0e-9);
        let mut coeff = vec![0.0; 3 * masses.len()];
        for (k, amplitude) in [(1, 0.8), (2, 0.8 * second)] {
            coeff[k * masses.len()] = amplitude;
            coeff[k * masses.len() + 3] = -0.25 * amplitude;
        }
        let phase = phase_log_factor(&coeff, 3, beta, &masses, 0.0).expect("phase factor");
        let all = border_log_factor(&coeff, 3, beta, &masses, 4, 0.0).expect("border factor");
        let translations = 3.0 * (beta.ln() - 2.0 * beta.ln());
        assert!(
            (all - phase - translations).abs() < 1.0e-12 * (all.abs() + phase.abs()),
            "{all} against {phase} and {translations}"
        );
    }

    #[test]
    fn a_non_finite_directional_roundoff_is_refused() {
        let beta = 4.0;
        let (coeff, times, geom) = constant_samples(beta, 8);
        for scale in [f64::NAN, f64::INFINITY] {
            let mut pes = NanRoundoff(scale);
            match primed_log_det(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0) {
                Err(SiError::NonFinite { quantity }) => {
                    assert_eq!(quantity, "directional roundoff");
                }
                Err(other) => panic!("expected NonFinite roundoff, got {other}"),
                Ok(_) => panic!("a non-finite roundoff returned Ok"),
            }
        }
    }

    /// Finite curvature with a non-finite operation scale. `f64::max` would drop
    /// the NaN and return an unmeasured bar as `Ok`.
    struct NanRoundoff(f64);

    impl Pes for NanRoundoff {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let value: Vec<f64> = v.iter().map(|component| 0.25 * component).collect();
            Ok(DirectionalProduct::quadratic(value, v.len() as u64, self.0))
        }
    }

    #[test]
    fn a_constant_curvature_matches_the_saddle_ring() {
        let beta = 4.0;
        let omega = 0.5;
        let omega2 = omega * omega;
        let (coeff, times, geom) = constant_samples(beta, 8);
        let mut pes = Curvature(omega2);
        let got =
            primed_log_det(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0).expect("monodromy");
        let saddle = log_two_sinh(0.5 * beta * omega).expect("sinh");
        let pair = got.log_det + saddle;
        let scale = saddle.abs().max(got.log_det.abs());
        let bar = got.bar + 16.0 * f64::EPSILON * scale;
        assert!(
            pair.abs() <= bar,
            "pair {pair} det {} saddle {saddle} bar {bar}",
            got.log_det
        );
    }

    #[test]
    fn a_negative_curvature_stays_signed() {
        let beta = 4.0;
        let gamma = 0.5;
        let (coeff, times, geom) = constant_samples(beta, 8);
        let mut pes = Curvature(-gamma * gamma);
        let got =
            primed_log_det(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0).expect("barrier");
        let argument = 0.5 * beta * gamma;
        let saddle = -(2.0 * argument.sin()).abs().ln();
        let pair = got.log_det - saddle;
        let bar = got.bar + 16.0 * f64::EPSILON * saddle.abs();
        assert!(
            pair.abs() <= bar,
            "barrier det {} signed {saddle} gap {pair} bar {bar}",
            got.log_det
        );
    }

    /// Diagonal mass-weighted curvature. Each entry is one coordinate.
    struct DiagCurvature(Vec<f64>);

    impl Pes for DiagCurvature {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            if v.len() != self.0.len() {
                return Err(SiError::value("diagonal curvature width"));
            }
            let value: Vec<f64> = v
                .iter()
                .zip(&self.0)
                .map(|(component, curvature)| curvature * component)
                .collect();
            let scale = value
                .iter()
                .fold(0.0_f64, |acc, entry| acc.max(entry.abs()));
            Ok(DirectionalProduct::quadratic(value, v.len() as u64, scale))
        }
    }

    fn uniform_path(beta: f64, count: usize, d: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut coeff = vec![0.0; 2 * d];
        for a in 0..d {
            coeff[a] = 0.2;
        }
        let times: Vec<f64> = (0..count).map(|j| j as f64 * beta / count as f64).collect();
        let mut geom = vec![0.0; count * d];
        for frame in &mut geom {
            // Filled below from the constant cosine.
            let _ = frame;
        }
        for j in 0..count {
            for a in 0..d {
                geom[j * d + a] = coeff[a];
            }
        }
        (coeff, times, geom)
    }

    fn pair_gap(log_det: f64, saddle: f64, bar: f64) -> f64 {
        let gap = (log_det + saddle).abs();
        assert!(
            gap <= bar,
            "pair gap {gap} det {log_det} saddle {saddle} bar {bar}"
        );
        gap
    }

    fn explicit_bordered(
        beta: f64,
        samples: Vec<(f64, Vec<f64>)>,
        n: usize,
        zero_coordinates: &[usize],
    ) -> FluctuationDet {
        let mut border = Vec::with_capacity(zero_coordinates.len());
        for coordinate in zero_coordinates {
            let mut mode = vec![0.0; 2 * n];
            mode[*coordinate] = 1.0;
            border.push(mode);
        }
        let (log_abs, blocks) =
            multiple_shooting_log_abs(&samples, n, &border, &[], 0, beta, &[], 0, 0.0)
                .expect("explicitly bordered shooting determinant");
        // A constant unit mode is as long over the period as at the section.
        let log_abs = log_abs - border.len() as f64 * beta.ln();
        let log_det = -0.5 * log_abs;
        let rounding = (samples.len() * 4 * n * n + blocks * 2 * n) as f64
            * f64::EPSILON
            * (1.0 + log_det.abs());
        FluctuationDet {
            log_det,
            bar: rounding,
            products: 0,
            nodes: samples.len(),
        }
    }

    fn diagonal_samples(beta: f64, count: usize, diagonal: &[f64]) -> Vec<(f64, Vec<f64>)> {
        let n = diagonal.len();
        let h = beta / count as f64;
        let mut curvature = vec![0.0; n * n];
        for coordinate in 0..n {
            curvature[coordinate * n + coordinate] = diagonal[coordinate];
        }
        (0..count).map(|_| (h, curvature.clone())).collect()
    }

    #[test]
    fn a_large_period_keeps_the_one_mode_sinh() {
        let beta = 80.0;
        let omega = 0.5;
        let (coeff, times, geom) = constant_samples(beta, 16);
        let mut pes = Curvature(omega * omega);
        let got = primed_log_det(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0)
            .expect("large monodromy");
        let saddle = log_two_sinh(0.5 * beta * omega).expect("sinh");
        let scale = saddle.abs().max(got.log_det.abs());
        pair_gap(got.log_det, saddle, got.bar + 32.0 * f64::EPSILON * scale);
    }

    #[test]
    fn two_constant_modes_add_their_sinh_factors() {
        let beta = 80.0;
        let widths = [0.5_f64, 0.3];
        let curvature: Vec<f64> = widths.iter().map(|width| width * width).collect();
        let (coeff, times, geom) = uniform_path(beta, 16, 2);
        let mut pes = DiagCurvature(curvature);
        let got = primed_log_det(&coeff, 2, beta, &times, &geom, &[1.0, 1.0], &mut pes, 0)
            .expect("two modes");
        let mut saddle = 0.0;
        for width in widths {
            saddle += log_two_sinh(0.5 * beta * width).expect("sinh");
        }
        let scale = saddle.abs().max(got.log_det.abs());
        // The exponentially small decaying multiplier lies below one ulp of
        // the local shooting determinant at this period.
        let remainder: f64 = widths.iter().map(|width| (-beta * width).exp()).sum();
        pair_gap(
            got.log_det,
            saddle,
            got.bar + 32.0 * f64::EPSILON * scale + remainder,
        );
    }

    #[test]
    fn several_hyperbolic_modes_and_one_zero_match_the_sinh_sum() {
        let beta = 80.0;
        let widths = [0.5_f64, 0.3, 0.2];
        let mut curvature: Vec<f64> = widths.iter().map(|width| width * width).collect();
        curvature.push(0.0);
        let d = curvature.len();
        let got = explicit_bordered(beta, diagonal_samples(beta, 32, &curvature), d, &[d - 1]);
        let mut saddle = 0.0;
        for width in widths {
            saddle += log_two_sinh(0.5 * beta * width).expect("sinh");
        }
        let scale = saddle.abs().max(got.log_det.abs());
        let remainder: f64 = widths.iter().map(|width| (-beta * width).exp()).sum();
        pair_gap(
            got.log_det,
            saddle,
            got.bar + 32.0 * f64::EPSILON * scale + remainder,
        );
    }

    #[test]
    fn two_cartesian_zeros_leave_the_one_positive_sinh() {
        let beta = 40.0;
        let omega = 0.5;
        let diagonal = [omega * omega, 0.0, 0.0];
        let got = explicit_bordered(beta, diagonal_samples(beta, 32, &diagonal), 3, &[1, 2]);
        let saddle = log_two_sinh(0.5 * beta * omega).expect("sinh");
        let scale = saddle.abs().max(got.log_det.abs());
        let remainder = (-beta * omega).exp();
        pair_gap(
            got.log_det,
            saddle,
            got.bar + 32.0 * f64::EPSILON * scale + remainder,
        );
    }

    #[test]
    fn a_bordered_zero_mode_leaves_the_positive_sinh() {
        let beta = 40.0;
        let omega = 0.5;
        let diagonal = [omega * omega, 0.0];
        let got = explicit_bordered(beta, diagonal_samples(beta, 32, &diagonal), 2, &[1]);
        let saddle = log_two_sinh(0.5 * beta * omega).expect("sinh");
        let scale = saddle.abs().max(got.log_det.abs());
        let remainder = (-beta * omega).exp();
        pair_gap(
            got.log_det,
            saddle,
            got.bar + 32.0 * f64::EPSILON * scale + remainder,
        );
    }

    /// Curvature `base + amp * x` along a cosine, so `W(τ)` is not its mean.
    struct Shaped {
        base: f64,
        amp: f64,
    }

    impl Pes for Shaped {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let curvature = self.base + self.amp * x[0];
            let value: Vec<f64> = v.iter().map(|component| curvature * component).collect();
            let scale = value
                .iter()
                .fold(0.0_f64, |acc, entry| acc.max(entry.abs()))
                .max(curvature.abs());
            Ok(DirectionalProduct::quadratic(value, v.len() as u64, scale))
        }
    }

    #[test]
    fn a_varying_curvature_matches_the_hill_determinant() {
        let beta = 4.0;
        let base = 0.25;
        let amp = 0.2;
        let count = 32usize;
        let mut coeff = vec![0.0; 2];
        coeff[1] = 1.0;
        let times: Vec<f64> = (0..count).map(|j| j as f64 * beta / count as f64).collect();
        let geom: Vec<f64> = times
            .iter()
            .map(|tau| (2.0 * PI * tau / beta).cos())
            .collect();
        let mut pes = Shaped { base, amp };
        let got = primed_log_det(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0)
            .expect("varying monodromy");
        let nq = 64usize;
        let mut samples = vec![0.0; nq];
        for (t, sample) in samples.iter_mut().enumerate() {
            let tau = t as f64 * beta / nq as f64;
            *sample = base + amp * (2.0 * PI * tau / beta).cos();
        }
        let hill =
            crate::hill::hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, None, true)
                .expect("hill");
        let mean = crate::detprime::matsubara_raw(&[base], beta, 0)
            .expect("mean")
            .0;
        let gap = (got.log_det - hill.raw).abs();
        let mean_gap = (mean - hill.raw).abs();
        let bar = got.bar + hill.third_order.abs() + 64.0 * f64::EPSILON * hill.raw.abs();
        assert!(
            gap < mean_gap && gap <= bar,
            "monodromy {} hill {} gap {gap} mean gap {mean_gap} bar {bar}",
            got.log_det,
            hill.raw
        );
    }

    #[test]
    fn a_bordered_varying_mode_matches_the_hill_raw() {
        let beta = 4.0;
        let base = 0.25;
        let amp = 0.1;
        let count = 32usize;
        let d = 2usize;
        let sampled = |nodes: usize| {
            let h = beta / nodes as f64;
            (0..nodes)
                .map(|index| {
                    let tau = (index as f64 + 0.5) * h;
                    let mut curvature = vec![0.0; d * d];
                    curvature[0] = base + amp * (2.0 * PI * tau / beta).cos();
                    (h, curvature)
                })
                .collect()
        };
        let coarse = explicit_bordered(beta, sampled(count), d, &[1]);
        let got = explicit_bordered(beta, sampled(2 * count), d, &[1]);
        let discretization = (got.log_det - coarse.log_det).abs();
        let nq = 64usize;
        let mut samples = vec![0.0; nq * d * d];
        for t in 0..nq {
            let tau = t as f64 * beta / nq as f64;
            samples[(t * d) * d] = base + amp * (2.0 * PI * tau / beta).cos();
        }
        let hill =
            crate::hill::hill_log_ratio_with_index::<0>(&samples, nq, d, beta, 1, None, true)
                .expect("hill");
        let mean = crate::detprime::matsubara_raw(&[base, 0.0], beta, 1)
            .expect("mean")
            .0;
        let gap = (got.log_det - hill.raw).abs();
        let mean_gap = (mean - hill.raw).abs();
        let bar = got.bar
            + discretization
            + hill.third_order.abs()
            + 64.0 * f64::EPSILON * hill.raw.abs();
        assert!(
            gap < mean_gap && gap <= bar,
            "bordered monodromy {} hill {} gap {gap} mean {mean} mean gap {mean_gap} bar {bar}",
            got.log_det,
            hill.raw
        );
    }

    fn cosine_pieces(beta: f64, pieces: usize, shift: f64, odd: f64) -> Vec<JacobiSample> {
        let h = beta / pieces as f64;
        (0..pieces)
            .map(|k| {
                let tau = shift + (k as f64 + 0.5) * h;
                let theta = 2.0 * PI * tau / beta;
                let curvature = -1.0 - 0.4 * theta.cos() + odd * theta.sin();
                JacobiSample {
                    duration: h,
                    tau,
                    curvature: vec![curvature],
                }
            })
            .collect()
    }

    #[test]
    fn non_finite_curvature_is_refused() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let samples = vec![
                JacobiSample {
                    duration: 1.0,
                    tau: 0.5,
                    curvature: vec![bad],
                },
                JacobiSample {
                    duration: 1.0,
                    tau: 1.5,
                    curvature: vec![-1.0],
                },
            ];
            assert!(
                matches!(
                    jacobi_monodromy(&samples, 1),
                    Err(SiError::NonFiniteCurvature)
                ),
                "{bad}"
            );
            assert!(
                matches!(
                    sturm_oscillations(&samples, 1, 2.0),
                    Err(ConjugateError::Failed(SiError::NonFiniteCurvature))
                ),
                "{bad}"
            );
        }
        let wide = vec![
            JacobiSample {
                duration: 1.0,
                tau: 0.5,
                curvature: vec![1.0, 0.0, 0.0, f64::NAN],
            },
            JacobiSample {
                duration: 1.0,
                tau: 1.5,
                curvature: vec![-1.0, 0.0, 0.0, -1.0],
            },
        ];
        assert!(matches!(
            jacobi_monodromy(&wide, 2),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            sturm_oscillations(&wide, 2, 2.0),
            Err(ConjugateError::Failed(SiError::NonFiniteCurvature))
        ));
    }

    #[test]
    fn shifted_grid_is_unanchored() {
        let beta = 6.0;
        let samples = cosine_pieces(beta, 32, 0.137 * beta, 0.0);
        assert!(matches!(
            jacobi_monodromy(&samples, 1),
            Err(SiError::UnanchoredGrid)
        ));
        assert!(matches!(
            sturm_oscillations(&samples, 1, beta),
            Err(ConjugateError::Failed(SiError::UnanchoredGrid))
        ));
    }

    #[test]
    fn odd_curvature_is_asymmetric() {
        let beta = 6.0;
        let samples = cosine_pieces(beta, 32, 0.0, 0.7);
        assert!(matches!(
            jacobi_monodromy(&samples, 1),
            Err(SiError::AsymmetricGrid)
        ));
        assert!(matches!(
            sturm_oscillations(&samples, 1, beta),
            Err(ConjugateError::Failed(SiError::AsymmetricGrid))
        ));
    }

    #[test]
    fn anchored_even_grid_still_counts() {
        let beta = 4.0;
        let samples = cosine_pieces(beta, 32, 0.0, 0.0);
        let mono = jacobi_monodromy(&samples, 1).expect("even monodromy");
        let sturm = sturm_oscillations(&samples, 1, beta).expect("even sturm");
        assert!(mono.unstable > 0);
        assert_eq!(sturm.maslov, sturm.total);
    }

    #[test]
    fn curvature_samples_start_at_the_reflection_point() {
        let beta = 5.0;
        let count = 8usize;
        let coeff = vec![0.2, 0.1];
        let times: Vec<f64> = (0..count)
            .map(|index| beta * index as f64 / count as f64)
            .collect();
        let geom = vec![coeff[0]; count];
        let mut pes = Curvature(-1.0);
        let (samples, n, _) =
            jacobi_curvature_samples(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, None)
                .expect("samples");
        let start = samples[0].tau - 0.5 * samples[0].duration;
        assert!(start.abs() <= super::CURVATURE_BAR * beta);
        assert!(jacobi_monodromy(&samples, n).is_ok());
    }

    #[test]
    fn chirped_velocity_is_the_derivative_of_the_chirped_point_on_both_half_periods(
    ) -> Result<(), SiError> {
        let beta = 7.0;
        let d = 2usize;
        let k_count = 4usize;
        let coeff = vec![0.3, -0.2, 0.9, 0.4, -0.15, 0.25, 0.05, -0.1];
        let map = ChirpMap::new(0.8, 0.05)?;
        let step = 1e-6 * beta;
        let mut second_half = 0usize;
        for fraction in [0.07, 0.21, 0.38, 0.62, 0.79, 0.93] {
            let tau = fraction * beta;
            let ahead = orbit_point(&coeff, k_count, d, beta, tau + step, Some(map))?;
            let behind = orbit_point(&coeff, k_count, d, beta, tau - step, Some(map))?;
            let velocity = orbit_velocity(&coeff, k_count, d, beta, tau, Some(map))?;
            if 2.0 * PI * tau / beta > PI {
                second_half += 1;
            }
            for coordinate in 0..d {
                let numeric = (ahead[coordinate] - behind[coordinate]) / (2.0 * step);
                assert!(
                    (velocity[coordinate] - numeric).abs() <= 1e-5 * (1.0 + numeric.abs()),
                    "tau/beta {fraction} coordinate {coordinate}: velocity {} differs from the finite difference {numeric}",
                    velocity[coordinate]
                );
            }
        }
        assert_eq!(second_half, 3);
        Ok(())
    }

    #[test]
    fn turning_point_orientation_and_frame_rotation_leave_morse_index_invariant() {
        let beta = 2.0;
        let slices = 32usize;
        let dt = beta / slices as f64;
        for orientation in crate::linalg::EigenvectorOrientation::ALL {
            crate::linalg::with_eigenvector_orientation(orientation, || {
                for sign in [1.0_f64, -1.0_f64] {
                    for angle in [0.0_f64, 0.37, 1.13, 2.41] {
                        let (s, c) = angle.sin_cos();
                        let samples: Vec<JacobiSample> = (0..slices)
                            .map(|idx| {
                                let tau = (idx as f64 + 0.5) * dt;
                                let k_barrier = -4.0;
                                let k_rot = sign * 7.0e-7 * (2.0 * PI * tau / beta).cos();
                                let k00 = c * c * k_barrier + s * s * k_rot;
                                let k01 = c * s * (k_barrier - k_rot);
                                let k11 = s * s * k_barrier + c * c * k_rot;
                                JacobiSample {
                                    tau,
                                    duration: dt,
                                    curvature: vec![k00, k01, k01, k11],
                                }
                            })
                            .collect();
                        let mono = jacobi_monodromy(&samples, 2).expect(
                            "rotational turning-point flip must not trigger an ambiguous count",
                        );
                        let sturm = sturm_oscillations(&samples, 2, beta)
                            .expect("Dirichlet Sturm count must succeed");
                        assert_eq!(
                            (mono.unstable, sturm.maslov, sturm.total),
                            (1, 1, 1),
                            "orientation {orientation:?} sign {sign} angle {angle}: got ({}, {}, {})",
                            mono.unstable,
                            sturm.maslov,
                            sturm.total
                        );
                    }
                }
            });
        }
    }

    /// A constant barrier curvature `-ω²` on period β has periodic index
    /// `1 + 2 #{j ≥ 1 : 2πj/β < ω}`. Just past the first conjugate point the
    /// endpoint phase sits inside the kernel window, but the crossing happened
    /// inside the half period and is counted, with or without a parked zero mode,
    /// across all four eigenvector column orientations.
    #[test]
    fn a_crossing_just_inside_the_half_period_is_counted_next_to_a_kernel() {
        let beta = 2.0;
        let slices = 64usize;
        let dt = beta / slices as f64;
        for orientation in crate::linalg::EigenvectorOrientation::ALL {
            crate::linalg::with_eigenvector_orientation(orientation, || {
                for zero_mode in [false, true] {
                    for angle in [0.0_f64, 0.37] {
                        let (s, c) = angle.sin_cos();
                        for (eps, expected) in [
                            (-1.0e-3, 1usize),
                            (-1.0e-5, 1),
                            (1.0e-6, 3),
                            (1.0e-5, 3),
                            (1.0e-4, 3),
                            (1.0e-3, 3),
                            (3.0e-3, 3),
                            (1.0e-2, 3),
                        ] {
                            let omega = PI * (1.0 + eps);
                            let k_neg = -omega * omega;
                            let n = if zero_mode { 2 } else { 1 };
                            let curvature = if zero_mode {
                                vec![c * c * k_neg, c * s * k_neg, c * s * k_neg, s * s * k_neg]
                            } else {
                                vec![k_neg]
                            };
                            let samples: Vec<JacobiSample> = (0..slices)
                                .map(|idx| JacobiSample {
                                    tau: (idx as f64 + 0.5) * dt,
                                    duration: dt,
                                    curvature: curvature.clone(),
                                })
                                .collect();
                            let mono = jacobi_monodromy(&samples, n).expect("periodic index");
                            assert_eq!(
                                mono.unstable, expected,
                                "orientation {orientation:?} zero mode {zero_mode} angle {angle} eps {eps}"
                            );
                        }
                    }
                }
            });
        }
    }

    /// Next to the cut the side of a mode is only its error. A mode that ends
    /// along a known null solution is a kernel on both sides. Any other mode is
    /// still counted, or refused in the exclusion window.
    #[test]
    fn a_known_null_solution_is_a_kernel_on_either_side_of_the_cut() {
        let beta = 2.0;
        let slices = 256usize;
        let dt = beta / slices as f64;
        for angle in [0.0_f64, 0.37, 1.13] {
            let (s, c) = angle.sin_cos();
            let along = vec![vec![c, s]];
            let across = vec![vec![-s, c]];
            for size in [1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4] {
                for eps in [-size, size] {
                    let omega = PI * (1.0 + eps);
                    let barrier = -omega * omega;
                    let well = 4.0;
                    let curvature = vec![
                        c * c * barrier + s * s * well,
                        c * s * (barrier - well),
                        c * s * (barrier - well),
                        s * s * barrier + c * c * well,
                    ];
                    let samples: Vec<JacobiSample> = (0..slices)
                        .map(|idx| JacobiSample {
                            tau: (idx as f64 + 0.5) * dt,
                            duration: dt,
                            curvature: curvature.clone(),
                        })
                        .collect();
                    let known = NullEnds {
                        rigid: along.clone(),
                        acceleration: along.clone(),
                    };
                    let count = periodic_morse_index(&samples, 2, &known).expect("a known kernel");
                    assert_eq!(count, 1, "angle {angle} eps {eps:e}");
                    let other = NullEnds {
                        rigid: across.clone(),
                        acceleration: across.clone(),
                    };
                    match periodic_morse_index(&samples, 2, &other) {
                        Ok(count) => {
                            assert!(!(0.0..=1.0e-7).contains(&eps), "angle {angle} eps {eps:e}");
                            assert_eq!(count, if eps > 0.0 { 3 } else { 1 });
                        }
                        Err(ConjugateError::Failed(SiError::SpectralExclusion(_))) => {
                            assert!((0.0..=1.0e-7).contains(&eps), "angle {angle} eps {eps:e}");
                        }
                        Err(error) => panic!("angle {angle} eps {eps:e}: {error:?}"),
                    }
                }
            }
        }
    }

    /// Three equal barriers end at one angle, so no eigenvector is along the
    /// known direction. The number of null modes must not depend on that.
    #[test]
    fn a_null_solution_is_found_among_modes_that_end_at_the_same_angle() {
        let beta = 2.0;
        let slices = 256usize;
        let dt = beta / slices as f64;
        let third = 1.0 / 3.0_f64.sqrt();
        let half = 0.5_f64.sqrt();
        let one = vec![vec![third; 3]];
        let two = vec![
            vec![half, -half, 0.0],
            vec![third * half, third * half, -2.0 * third * half],
        ];
        for eps in [-1.0e-4, -1.0e-6, 1.0e-10, 1.0e-6, 1.0e-4] {
            let omega = PI * (1.0 + eps);
            let mut curvature = vec![0.0; 9];
            for axis in 0..3 {
                curvature[4 * axis] = -omega * omega;
            }
            let samples: Vec<JacobiSample> = (0..slices)
                .map(|idx| JacobiSample {
                    tau: (idx as f64 + 0.5) * dt,
                    duration: dt,
                    curvature: curvature.clone(),
                })
                .collect();
            for known in [&one, &two] {
                let nulls = NullEnds {
                    rigid: known.clone(),
                    acceleration: known.clone(),
                };
                match periodic_morse_index(&samples, 3, &nulls) {
                    Ok(count) => {
                        assert!(!(0.0..=1.0e-7).contains(&eps), "eps {eps:e}");
                        let past = if eps > 0.0 { 3 - known.len() } else { 0 };
                        assert_eq!(count, 3 + 2 * past, "known {} eps {eps:e}", known.len());
                    }
                    Err(ConjugateError::Failed(SiError::SpectralExclusion(_))) => {
                        assert!((0.0..=1.0e-7).contains(&eps), "eps {eps:e}");
                    }
                    Err(error) => panic!("eps {eps:e}: {error:?}"),
                }
            }
        }
    }

    /// A weak barrier leaves the first Neumann cut and stays close to it. How
    /// close depends on the unit of time, and the mode is unstable in all of them.
    #[test]
    fn a_weakly_unstable_mode_is_counted_in_any_unit_of_time() {
        let slices = 512usize;
        for beta in [4.0, 4.0e3, 4.0e5] {
            let dt = beta / slices as f64;
            let count = |curvature: &[f64], known: bool| {
                let n = curvature.len();
                let mut matrix = vec![0.0; n * n];
                for (axis, value) in curvature.iter().enumerate() {
                    matrix[(n + 1) * axis] = *value;
                }
                let samples: Vec<JacobiSample> = (0..slices)
                    .map(|idx| JacobiSample {
                        tau: (idx as f64 + 0.5) * dt,
                        duration: dt,
                        curvature: matrix.clone(),
                    })
                    .collect();
                let mut flat = vec![0.0; n];
                flat[n - 1] = 1.0;
                let nulls = NullEnds {
                    rigid: if known { vec![flat] } else { Vec::new() },
                    acceleration: Vec::new(),
                };
                periodic_morse_index(&samples, n, &nulls).expect("a resolved count")
            };
            let barrier = |turns: f64| -(2.0 * PI * turns / beta).powi(2);
            for turns in [1.0e-3, 1.0e-2, 0.03, 0.1, 0.3, 0.45] {
                let weak = barrier(turns);
                assert_eq!(count(&[weak], false), 1, "beta {beta} turns {turns}");
                assert_eq!(count(&[-weak], false), 0, "beta {beta} turns {turns}");
                assert_eq!(
                    count(&[weak, barrier(0.7), 0.0], true),
                    2,
                    "beta {beta} turns {turns}"
                );
                assert_eq!(
                    count(&[-weak, barrier(0.7), 0.0], true),
                    1,
                    "beta {beta} turns {turns}"
                );
            }
        }
    }

    /// The velocity of an orbit vanishes at the second turning point. An error
    /// of the orbit or noise in its curvature moves it past that point or short
    /// of it, and it is not an unstable mode on either side.
    #[test]
    fn a_velocity_that_misses_the_turning_point_is_known_in_any_unit_of_time() {
        let slices = 512usize;
        let velocity = NullEnds {
            rigid: Vec::new(),
            acceleration: vec![vec![1.0]],
        };
        for beta in [4.0, 4.0e3, 4.0e5] {
            let dt = beta / slices as f64;
            for miss in [1.0e-3, 1.0e-2, -1.0e-3, -1.0e-2] {
                let samples: Vec<JacobiSample> = (0..slices)
                    .map(|idx| JacobiSample {
                        tau: (idx as f64 + 0.5) * dt,
                        duration: dt,
                        curvature: vec![-(2.0 * PI * (1.0 + miss) / beta).powi(2)],
                    })
                    .collect();
                let mut half = half_period_pieces(&samples).expect("half a period");
                in_unit_of_time(&mut half, period_unit(&samples));
                let count = |nulls| {
                    sector_flow(&half, 1, Sector::Dirichlet, nulls).expect("a resolved count")
                };
                assert_eq!(count(&velocity), 0, "beta {beta} miss {miss}");
                let past = usize::from(miss > 0.0);
                assert_eq!(count(&NullEnds::default()), past, "beta {beta} miss {miss}");
            }
        }
    }

    /// A mode that ends within rounding of a null mode has its own direction. It
    /// must not be taken for the null mode, also when only the null mode crossed.
    #[test]
    fn a_null_mode_with_its_own_direction_comes_before_its_neighbours() {
        let tolerance = 1.0e-11;
        let entry = |mode, offset: f64, share, crossed| EndShare {
            mode,
            offset: offset * tolerance,
            share,
            crossed,
        };
        let pair = vec![entry(0, -0.3, 0.0, false), entry(1, 0.6, 1.0, true)];
        assert_eq!(pick_null_modes(pair, tolerance), [1]);
        let chain = vec![
            entry(0, -0.8, 0.0, false),
            entry(1, 0.1, 0.0, false),
            entry(2, 1.0, 0.0, true),
            entry(3, 1.9, 1.0, true),
        ];
        assert_eq!(pick_null_modes(chain, tolerance), [3]);
        let mixed = vec![entry(0, 0.2, 0.6, true), entry(1, -0.2, 0.4, false)];
        assert_eq!(pick_null_modes(mixed, tolerance), [1]);
    }

    /// The null direction spread over eleven equal modes is a small part of each
    /// of them. A mode at another angle must not be taken in its place.
    #[test]
    fn a_null_solution_stays_with_the_modes_of_its_own_angle() {
        let beta = 2.0;
        let slices = 128usize;
        let dt = beta / slices as f64;
        let equal = 11usize;
        let n = equal + 1;
        let mut along = vec![1.0 / (equal as f64).sqrt(); n];
        along[equal] = 0.0;
        for (group, other, expected) in [
            (1.0e-4_f64, -1.0e-4_f64, n + 2 * (equal - 1)),
            (-1.0e-4, 1.0e-4, n + 2),
        ] {
            let mut curvature = vec![0.0; n * n];
            for axis in 0..n {
                let eps = if axis < equal { group } else { other };
                curvature[(n + 1) * axis] = -(PI * (1.0 + eps)).powi(2);
            }
            let samples: Vec<JacobiSample> = (0..slices)
                .map(|idx| JacobiSample {
                    tau: (idx as f64 + 0.5) * dt,
                    duration: dt,
                    curvature: curvature.clone(),
                })
                .collect();
            let nulls = NullEnds {
                rigid: vec![along.clone()],
                acceleration: vec![along.clone()],
            };
            let count = periodic_morse_index(&samples, n, &nulls).expect("a known kernel");
            assert_eq!(count, expected, "group {group:e} other {other:e}");
        }
    }

    #[test]
    fn null_ends_are_the_rigid_motions_and_the_acceleration_of_the_turning_point(
    ) -> Result<(), SiError> {
        let beta = 7.0;
        let k_count = 3usize;
        let masses: Vec<f64> = [1.0, 2.0, 5.0].iter().flat_map(|m| [*m; 3]).collect();
        let d = masses.len();
        let mut coeff = vec![0.0; k_count * d];
        coeff[..d].copy_from_slice(&[0.0, 0.1, 0.0, 1.4, 0.0, 0.3, -0.2, 1.1, 0.5]);
        coeff[d..2 * d].copy_from_slice(&[0.3, 0.0, 0.1, -0.2, 0.1, 0.0, 0.0, -0.1, 0.0]);
        coeff[2 * d..].copy_from_slice(&[0.0, 0.05, 0.0, 0.02, 0.0, -0.03, 0.0, 0.0, 0.01]);
        let n_remove = crate::spectral::rigid_modes(
            crate::spectral::ExternalMotion::Molecule { linear: false },
            3,
        )
        .with_phase();
        let turning = orbit_point(&coeff, k_count, d, beta, 0.5 * beta, None)?;
        let step = 1.0e-3 * beta;
        let before = orbit_point(&coeff, k_count, d, beta, 0.5 * beta - step, None)?;
        let expected: Vec<f64> = (0..d)
            .map(|i| masses[i].sqrt() * (before[i] - turning[i]))
            .collect();
        let expected = orthonormalize_present(vec![expected])?;
        for map in [None, Some(ChirpMap::new(0.8, 0.05)?)] {
            let ends = NullEnds::of_orbit(&coeff, k_count, beta, &masses, n_remove, map)?;
            assert_eq!((ends.rigid.len(), ends.acceleration.len()), (6, 1));
            // A rotation about the laboratory z axis and a shift along x.
            let turned: Vec<f64> = (0..d)
                .map(|i| {
                    masses[i].sqrt()
                        * match i % 3 {
                            0 => 0.4 - turning[i + 1],
                            1 => turning[i - 1],
                            _ => 0.0,
                        }
                })
                .collect();
            let inside: f64 = ends.rigid.iter().map(|end| dot(end, &turned).powi(2)).sum();
            assert!((inside / dot(&turned, &turned) - 1.0).abs() < 1.0e-12);
            if map.is_none() {
                let overlap = dot(&expected[0], &ends.acceleration[0]).abs();
                assert!((overlap - 1.0).abs() < 1.0e-6, "{overlap}");
            }
        }
        // The shape at the turning point counts, not that of the saddle.
        let linear_saddle = crate::spectral::rigid_modes(
            crate::spectral::ExternalMotion::Molecule { linear: true },
            3,
        )
        .with_phase();
        let bent = NullEnds::of_orbit(&coeff, k_count, beta, &masses, linear_saddle, None)?;
        assert_eq!(bent.rigid.len(), 6);
        let mut line = vec![0.0; k_count * d];
        for (atom, place) in [0.0, 1.1, 2.7].into_iter().enumerate() {
            for (axis, part) in [0.6, 0.0, 0.8].into_iter().enumerate() {
                line[3 * atom + axis] = place * part;
                line[d + 3 * atom + axis] = 0.1 * (atom as f64 - 1.0) * part;
            }
        }
        for count in [n_remove, linear_saddle] {
            let ends = NullEnds::of_orbit(&line, k_count, beta, &masses, count, None)?;
            assert_eq!(ends.rigid.len(), 5);
        }
        let phase = NullEnds::of_orbit(&coeff, k_count, beta, &masses, 1, None)?;
        assert_eq!((phase.rigid.len(), phase.acceleration.len()), (0, 1));
        let none = NullEnds::of_orbit(&coeff, k_count, beta, &masses, 0, None)?;
        assert_eq!((none.rigid.len(), none.acceleration.len()), (0, 0));
        Ok(())
    }

    #[test]
    fn constant_barrier_sweep_counts_or_refuses_with_spectral_exclusion() {
        let beta = 2.0;
        let cases: [(f64, usize); 24] = [
            (-1.0e-3, 1),
            (-1.0e-7, 1),
            (-1.0e-9, 1),
            (-1.0e-12, 1),
            (-1.0e-14, 1),
            (1.0e-15, 3),
            (1.0e-14, 3),
            (1.0e-13, 3),
            (1.0e-12, 3),
            (1.0e-11, 3),
            (1.0e-10, 3),
            (1.0e-9, 3),
            (1.0e-8, 3),
            (1.0e-7, 3),
            (3.0e-7, 3),
            (1.0e-6, 3),
            (1.0e-5, 3),
            (1.0e-4, 3),
            (1.0e-3, 3),
            (1.0e-2, 3),
            (2.0e-2, 3),
            (5.0e-2, 3),
            (5.0e-1, 3),
            (1.02, 5),
        ];
        for slices in [16usize, 64, 256, 1024] {
            let dt = beta / slices as f64;
            for orientation in crate::linalg::EigenvectorOrientation::ALL {
                crate::linalg::with_eigenvector_orientation(orientation, || {
                    for zero_mode in [false, true] {
                        for angle in [0.0_f64, 0.37, 1.13] {
                            let (s, c) = angle.sin_cos();
                            for (eps, exact) in cases {
                                let omega = PI * (1.0 + eps);
                                let k_neg = -omega * omega;
                                let dim = if zero_mode { 2 } else { 1 };
                                let curvature = if zero_mode {
                                    vec![c * c * k_neg, c * s * k_neg, c * s * k_neg, s * s * k_neg]
                                } else {
                                    vec![k_neg]
                                };
                                let samples: Vec<JacobiSample> = (0..slices)
                                    .map(|idx| JacobiSample {
                                        tau: (idx as f64 + 0.5) * dt,
                                        duration: dt,
                                        curvature: curvature.clone(),
                                    })
                                    .collect();
                                match jacobi_monodromy(&samples, dim) {
                                    Ok(mono) => {
                                        assert!(
                                            !(eps > 0.0 && eps <= 1.0e-7),
                                            "slices={slices} orient={orientation:?} zero={zero_mode} angle={angle} eps={eps:e}: crossing inside endpoint exclusion window must refuse with SpectralExclusion, got {}",
                                            mono.unstable
                                        );
                                        assert_eq!(
                                            mono.unstable, exact,
                                            "slices={slices} orient={orientation:?} zero={zero_mode} angle={angle} eps={eps:e}: expected {exact}, got {}",
                                            mono.unstable
                                        );
                                    }
                                    Err(SiError::SpectralExclusion(_))
                                    | Err(SiError::AmbiguousCrossing { .. }) => {
                                        assert!(
                                            (eps > 0.0 && eps <= 1.0e-7) || (eps - 2.0e-2).abs() < 1.0e-12,
                                            "slices={slices} orient={orientation:?} zero={zero_mode} angle={angle} eps={eps:e}: unexpected spectral refusal"
                                        );
                                    }
                                    Err(other) => panic!(
                                        "slices={slices} orient={orientation:?} zero={zero_mode} angle={angle} eps={eps:e}: expected exact={exact}, SpectralExclusion, or AmbiguousCrossing, got {other:?}"
                                    ),
                                }
                            }
                        }
                    }
                });
            }
        }
    }

    /// A linear border used to keep laboratory x and y, so a bond along x or
    /// in the xy-plane lost a generator. The two rotations are the principal
    /// axes, in every orientation.
    #[test]
    fn a_linear_border_follows_the_principal_axes() {
        fn direction(state: &mut u64) -> [f64; 3] {
            loop {
                *state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let first = (*state >> 11) as f64 / ((1u64 << 53) as f64) * 2.0 - 1.0;
                *state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let second = (*state >> 11) as f64 / ((1u64 << 53) as f64) * 2.0 - 1.0;
                *state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let third = (*state >> 11) as f64 / ((1u64 << 53) as f64) * 2.0 - 1.0;
                let norm = (first * first + second * second + third * third).sqrt();
                if norm > 0.1 {
                    return [first / norm, second / norm, third / norm];
                }
            }
        }
        let mut state = 0x0a11_u64;
        let mut bonds = vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
        for _ in 0..8 {
            bonds.push(direction(&mut state));
        }
        let beta = 1.0;
        let tau = 0.2;
        let k_count = 2usize;
        let shift = [30.0, -8.0, 5.0];
        for atoms in [2usize, 3] {
            let n_remove = crate::spectral::rigid_modes(
                crate::spectral::ExternalMotion::Molecule { linear: true },
                atoms,
            )
            .with_phase();
            let d = atoms * 3;
            for bond in &bonds {
                let norm = (bond[0] * bond[0] + bond[1] * bond[1] + bond[2] * bond[2]).sqrt();
                let mut coeff = vec![0.0; k_count * d];
                let mut masses = vec![0.0; d];
                for atom in 0..atoms {
                    let mass = 1.0 + atom as f64;
                    for component in 0..3 {
                        masses[atom * 3 + component] = mass;
                        let along = bond[component] / norm;
                        coeff[atom * 3 + component] = shift[component] + (atom as f64) * along;
                        // A bond-aligned cosine keeps the frame linear and gives
                        // the phase mode a nonzero velocity.
                        coeff[d + atom * 3 + component] = 0.05 * along;
                    }
                }
                let modes = border_modes(&coeff, k_count, beta, &masses, n_remove, tau)
                    .unwrap_or_else(|err| panic!("atoms {atoms} bond {bond:?}: {err}"));
                assert_eq!(modes.len(), n_remove, "atoms {atoms} bond {bond:?}");
            }
        }
        let bent = crate::spectral::rigid_modes(
            crate::spectral::ExternalMotion::Molecule { linear: false },
            3,
        )
        .with_phase();
        let d = 9;
        let mut coeff = vec![0.0; k_count * d];
        coeff[3] = 1.0;
        coeff[7] = 1.0;
        coeff[d] = 0.05;
        let masses = vec![1.0; d];
        let modes = border_modes(&coeff, k_count, beta, &masses, bent, tau).expect("bent");
        assert_eq!(modes.len(), bent);
        assert_eq!(
            super::axis_cross_vec([2.0, -3.0, 5.0], [7.0, 11.0, -13.0]),
            [-16.0, 61.0, 43.0]
        );
    }
}
