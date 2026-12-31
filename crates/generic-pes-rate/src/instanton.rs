//! One instanton rate for a caller-supplied potential.
//!
//! Below the crossover temperature the periodic orbit is a cosine series in
//! imaginary time. Newton's method on the action finds it, and the
//! fluctuation determinant is taken in the same Fourier basis. The number of
//! cosines and the window of the determinant double together until the
//! logarithm of the rate settles; the last change is its error bar. Above the
//! crossover the rate is the integral over a parabolic transmission.

use std::f64::consts::PI;

use gauss_jacobi_quad::{cc_project, cc_synthesize, half_period_grid, log_stable_trapezoid};
use rgsaddle::eigensolve::relative_zero_tolerance;

use crate::bead_rate::{beta_from_kelvin, crossover_temperature};
use crate::hill::{cosine_norm, parity_block, primed_log_product, Parity};
use crate::logdet::jacobi_sym;
use crate::pes::{Pes, PesOut};
use crate::relative::Relative;
use crate::ring::{
    frame_atoms, global_translations, rigid_mode_count, rigid_translations, solve_linear,
    RigidFrame, Ring,
};
use crate::GenericPesError;

/// Change of `ln κ` between two levels at which the refinement stops.
const RESOLVED: f64 = 1.0e-7;
/// Largest error bar of a published rate. A wider one is a refusal.
const UNRESOLVED: f64 = 1.0e-2;
/// Largest error bar of `ln κ` that is called certified.
pub const CERTIFIED_BAR: f64 = 1.0e-6;
/// Largest component of the gradient at a saddle or a minimum.
const STATIONARY: f64 = 1.0e-6;
/// Relative distance below the crossover within which a temperature counts as
/// above it. The orbit there has an eigenvalue of about four times this, which
/// has to stay clear of the zero of the linear solver.
const CROSSOVER_MARGIN: f64 = 1.0e-9;
/// Largest of the last cosines relative to the largest of all with which an
/// orbit goes into the determinant.
const ORBIT_TAIL: f64 = 1.0e-7;
/// Relative length of the last Newton step. It is taken as well, so that its
/// square remains.
const STEP_TOL: f64 = 1.0e-7;
const NEWTON_STEPS: usize = 25;
/// Largest and smallest ratio of one period to the next on the way down in
/// temperature.
const STRIDE: f64 = 1.15;
const SMALLEST_STRIDE: f64 = 1.005;
/// Largest order of a dense matrix.
const DENSE_ORDER: usize = 2048;

/// Failure while constructing or scoring a cosine instanton.
pub type RateError = GenericPesError;

pub(crate) fn require_morse_index(expected: usize, found: usize) -> Result<(), RateError> {
    if found != expected {
        return Err(RateError::Index { expected, found });
    }
    Ok(())
}

/// A stationary point and the mass of each coordinate, in atomic units.
#[derive(Clone, Debug)]
pub struct Station {
    pub x: Vec<f64>,
    pub masses: Vec<f64>,
}

/// The rate at one temperature, or the reason why there is none.
#[derive(Clone, Debug)]
pub struct RatePoint {
    pub temperature_k: f64,
    pub beta: f64,
    /// `"above"` or `"below"` the crossover temperature.
    pub regime: &'static str,
    /// `ln κ` as defined at [`rate`].
    pub log_kappa: Option<f64>,
    /// Numerical error of `log_kappa`. The error of the semiclassical
    /// approximation and that of the surface are not in it.
    pub uncertainty: Option<f64>,
    /// Cosines of the orbit on the finest level, zero above the crossover.
    pub cosines: usize,
    /// `uncertainty` is at most [`CERTIFIED_BAR`].
    pub certified: bool,
    pub error: Option<RateError>,
}

/// The barrier of a surface and its rates.
#[derive(Clone, Debug)]
pub struct RateSweep {
    /// Frequency of the unstable mode of the saddle.
    pub omega: f64,
    /// Frequencies of the other modes of the saddle, without rigid motions.
    pub stable: Vec<f64>,
    /// Energy of the saddle above the lowest minimum.
    pub barrier: f64,
    /// Temperature in kelvin at which the orbit shrinks to the saddle.
    pub crossover_k: f64,
    /// From the warmest to the coldest temperature.
    pub points: Vec<RatePoint>,
}

/// `ln κ` of a barrier at each temperature, from the warmest to the coldest.
///
/// `κ` is the factor over the rate of transition-state theory with quantum
/// harmonic vibrations: at `ħ = 1`
///
/// `k = κ/(2πβ) · (Q‡/Q_r) · e^(−βV)`, `Q‡ = Π 1/(2 sinh(βω_i/2))`
///
/// over the stable modes `ω_i` of the saddle, with the reactant partition
/// function `Q_r` and the energy `V` of the saddle above the lowest minimum.
///
/// Temperatures are kelvin, the rest is in atomic units. The saddle must be a
/// stationary point of index one and each minimum one of index zero, both
/// without the rigid motions of `frame`. A periodic cell is scored relative
/// to its centre of mass. The orbit of a free molecule has a rotational factor
/// that this route does not have, so below the crossover it is refused.
///
/// An orbit of another index than one ends the call. [`rate_sweep`] refuses
/// that temperature only.
pub fn rate<P: Pes>(
    pes: &mut P,
    saddle: &Station,
    minima: &[Station],
    temperatures: &[f64],
    frame: RigidFrame,
) -> Result<Vec<RatePoint>, RateError> {
    let points = rate_sweep(pes, saddle, minima, temperatures, frame)?.points;
    let other_index = points.iter().find_map(|point| match &point.error {
        Some(error @ RateError::Index { .. }) => Some(error.clone()),
        _ => None,
    });
    other_index.map_or(Ok(points), Err)
}

/// [`rate`] with the data of the barrier. A temperature without a rate is a
/// row with an `error`; the others keep theirs.
pub fn rate_sweep<P: Pes>(
    pes: &mut P,
    saddle: &Station,
    minima: &[Station],
    temperatures: &[f64],
    frame: RigidFrame,
) -> Result<RateSweep, RateError> {
    if minima.is_empty() {
        return Err(GenericPesError::InvalidInput(
            "at least one reactant minimum is required".into(),
        ));
    }
    if saddle.masses.len() != saddle.x.len() {
        return Err(GenericPesError::InvalidInput(
            "saddle masses do not match the coordinates".into(),
        ));
    }
    checked_min_positive_mass(&saddle.masses)?;
    // A zero, negative, infinite or NaN temperature has no period.
    if let Some(bad) = temperatures.iter().find(|t| !(t.is_finite() && **t > 0.0)) {
        return Err(GenericPesError::InvalidInput(format!(
            "temperature {bad} K is not finite and positive"
        )));
    }
    let barrier = certify(pes, saddle, minima, frame)?;
    let crossover_k = crossover_temperature(barrier.omega);
    let mut falling = temperatures.to_vec();
    falling.sort_by(|a, b| b.total_cmp(a));
    let split = falling.partition_point(|t| *t >= crossover_k * (1.0 - CROSSOVER_MARGIN));
    let (above, below) = falling.split_at(split);
    let mut points: Vec<RatePoint> = above
        .iter()
        .map(|&t| {
            let kappa = uniform_kappa(barrier.omega, barrier.height, beta_from_kelvin(t));
            publish(t, "above", kappa)
        })
        .collect();
    if !below.is_empty() {
        match below_crossover(pes, saddle, &barrier, below, frame) {
            Ok(rows) => points.extend(rows),
            Err(error) => points.extend(
                below
                    .iter()
                    .map(|&t| publish(t, "below", Err(error.clone()))),
            ),
        }
    }
    Ok(RateSweep {
        omega: barrier.omega,
        stable: barrier.stable,
        barrier: barrier.height,
        crossover_k,
        points,
    })
}

fn finite_value(value: f64, what: &str) -> Result<f64, RateError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(GenericPesError::Numerical(format!("{what} is not finite")))
    }
}

#[derive(Clone, Copy, Debug)]
struct LogRate {
    log_kappa: f64,
    uncertainty: f64,
    cosines: usize,
}

impl LogRate {
    /// Refuses an error bar with which the rate says nothing. `level` names
    /// the finest level tried.
    fn resolved(self, level: &str) -> Result<Self, RateError> {
        if self.uncertainty <= UNRESOLVED {
            Ok(self)
        } else {
            Err(GenericPesError::Solver(format!(
                "ln κ is only resolved to {:.1e} with {level}",
                self.uncertainty
            )))
        }
    }
}

fn publish(
    temperature_k: f64,
    regime: &'static str,
    scored: Result<LogRate, RateError>,
) -> RatePoint {
    let scored = scored.and_then(|rate| {
        finite_value(rate.log_kappa, "the instanton log rate")?;
        finite_value(rate.uncertainty, "the instanton log-rate uncertainty")?;
        Ok(rate)
    });
    let (rate, error) = match scored {
        Ok(rate) => (Some(rate), None),
        Err(error) => (None, Some(error)),
    };
    RatePoint {
        temperature_k,
        beta: beta_from_kelvin(temperature_k),
        regime,
        log_kappa: rate.map(|r| r.log_kappa),
        uncertainty: rate.map(|r| r.uncertainty),
        cosines: rate.map_or(0, |r| r.cosines),
        certified: rate.is_some_and(|r| r.uncertainty <= CERTIFIED_BAR),
        error,
    }
}

/// One call of the potential, with everything that `deriv` asks for.
fn evaluate<P: Pes>(pes: &mut P, x: &[f64], d: usize, deriv: u8) -> Result<PesOut, RateError> {
    let n = x.len() / d;
    let out = pes.evaluate(x, n, d, deriv);
    for (order, found, expected, part) in [
        (0, out.energy.len(), n, "an energy"),
        (1, out.gradient.len(), n * d, "a gradient"),
        (2, out.hessian.len(), n * d * d, "a Hessian"),
    ] {
        if order <= deriv && found != expected {
            return Err(GenericPesError::Surface(format!(
                "the potential did not return {part}: {found} values instead of {expected}"
            )));
        }
    }
    Ok(out)
}

/// The barrier that the rates refer to.
struct Barrier {
    /// Of the potential at the saddle.
    hessian: Vec<f64>,
    omega: f64,
    stable: Vec<f64>,
    height: f64,
    saddle_energy: f64,
}

fn certify<P: Pes>(
    pes: &mut P,
    saddle: &Station,
    minima: &[Station],
    frame: RigidFrame,
) -> Result<Barrier, RateError> {
    let (saddle_energy, hessian) = stationary_point(pes, &saddle.x, "the saddle")?;
    let (negative, _) = inertia(&hessian, &saddle.masses, &saddle.x, frame)?;
    require_morse_index(1, negative)?;
    let mut reactant_energy = f64::INFINITY;
    for (index, minimum) in minima.iter().enumerate() {
        if minimum.x.len() != saddle.x.len() {
            return Err(GenericPesError::InvalidInput(
                "a minimum does not match the saddle dimension".into(),
            ));
        }
        let (energy, hessian) =
            stationary_point(pes, &minimum.x, &format!("minimum {}", index + 1))?;
        let masses = if minimum.masses.len() == minimum.x.len() {
            &minimum.masses
        } else {
            &saddle.masses
        };
        let (negative, _) = inertia(&hessian, masses, &minimum.x, frame)?;
        require_morse_index(0, negative)?;
        reactant_energy = reactant_energy.min(energy);
    }
    let height = saddle_energy - reactant_energy;
    if !(height > 0.0 && height.is_finite()) {
        return Err(GenericPesError::InvalidInput(format!(
            "the barrier must be finite and positive, got {height:.6e}"
        )));
    }
    let (omega, _) = unstable_mode(&hessian, &saddle.masses)?;
    let stable = stable_saddle_frequencies(&hessian, &saddle.masses, &saddle.x, frame)?;
    Ok(Barrier {
        hessian,
        omega,
        stable,
        height,
        saddle_energy,
    })
}

/// Energy and Hessian of a point that the caller declares stationary.
fn stationary_point<P: Pes>(
    pes: &mut P,
    x: &[f64],
    what: &str,
) -> Result<(f64, Vec<f64>), RateError> {
    let out = evaluate(pes, x, x.len(), 2)?;
    let energy = finite_value(out.energy[0], "the potential energy")?;
    let slope = checked_max_abs(&out.gradient, "the gradient of a stationary point")?;
    if slope > STATIONARY {
        return Err(GenericPesError::InvalidInput(format!(
            "{what} is not a stationary point: the largest component of its gradient is {slope:.3e}, more than {STATIONARY:.0e} hartree/bohr"
        )));
    }
    Ok((energy, out.hessian))
}

/// `scale · M^(-1/2) ½(H + Hᵀ) M^(-1/2)` of one or more geometries.
fn mass_weighted(hessian: &[f64], masses: &[f64], scale: f64) -> Vec<f64> {
    let d = masses.len();
    let mut out = Vec::with_capacity(hessian.len());
    for h in hessian.chunks_exact(d * d) {
        for a in 0..d {
            for b in 0..d {
                let mean = 0.5 * (h[a * d + b] + h[b * d + a]);
                out.push(scale * mean / (masses[a] * masses[b]).sqrt());
            }
        }
    }
    out
}

/// Orthonormal mass-weighted translation basis for a many-atom Cartesian frame.
///
/// Single-particle or non-3D model coordinates return an empty basis; frames
/// with at least two 3D atoms (`d >= 6 && d % 3 == 0`) return the orthonormal
/// translation generators constructed by [`global_translations`].
fn rigid_translation_basis(
    masses: &[f64],
    x: &[f64],
    frame: RigidFrame,
) -> Result<Vec<Vec<f64>>, RateError> {
    let d = x.len();
    global_translations(
        &Ring {
            beads: 1,
            dof: d,
            beta: 1.0,
            masses: masses.to_vec(),
            x: x.to_vec(),
        },
        frame,
    )
}

/// Project an orthonormal basis `V` out of a symmetric matrix `hw` via `(I - V V^T) hw (I - V V^T)`.
fn project_out_basis(hw: &mut [f64], d: usize, basis: &[Vec<f64>]) {
    for v in basis {
        let mut next = hw.to_vec();
        for a in 0..d {
            for b in 0..d {
                let row: f64 = (0..d).map(|k| v[k] * hw[k * d + b]).sum();
                let col: f64 = (0..d).map(|k| hw[a * d + k] * v[k]).sum();
                let both: f64 = (0..d)
                    .map(|k| v[k] * (0..d).map(|j| hw[k * d + j] * v[j]).sum::<f64>())
                    .sum();
                next[a * d + b] = hw[a * d + b] - v[a] * row - col * v[b] + v[a] * v[b] * both;
            }
        }
        hw.copy_from_slice(&next);
    }
}

fn ensure_finite_eigenvalues(eigenvalues: &[f64], context: &str) -> Result<(), RateError> {
    if !eigenvalues.iter().all(|v| v.is_finite()) {
        return Err(GenericPesError::InvalidInput(format!(
            "non-finite eigenvalue in {context}"
        )));
    }
    Ok(())
}

fn checked_max_abs(values: &[f64], context: &str) -> Result<f64, RateError> {
    let mut max_abs = 0.0_f64;
    for &v in values {
        if !v.is_finite() {
            return Err(GenericPesError::InvalidInput(format!(
                "non-finite value in {context}"
            )));
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    Ok(max_abs)
}

fn checked_min_positive_mass(masses: &[f64]) -> Result<f64, RateError> {
    if masses.is_empty() {
        return Err(GenericPesError::InvalidInput("empty mass slice".into()));
    }
    let mut min_mass = f64::INFINITY;
    for &m in masses {
        if !(m.is_finite() && m > 0.0) {
            return Err(GenericPesError::InvalidInput(
                "masses must be finite and strictly positive".into(),
            ));
        }
        if m < min_mass {
            min_mass = m;
        }
    }
    Ok(min_mass)
}

/// Orthonormal mass-weighted infinitesimal rotation basis in the complement of
/// `trans_basis` for a 3D multi-atom Cartesian frame (`d >= 6 && d % 3 == 0`).
///
/// Linear configurations return 2 vectors; non-linear configurations return 3.
/// A degenerate or mismatched geometry whose rotational rank does not match
/// `rigid_mode_count(frame, atoms) - rigid_translations(frame, atoms)` is
/// refused with [`GenericPesError::DegenerateRotationBasis`].
fn rigid_rotation_basis(
    masses: &[f64],
    x: &[f64],
    trans_basis: &[Vec<f64>],
    frame: RigidFrame,
) -> Result<Vec<Vec<f64>>, RateError> {
    let d = x.len();
    if masses.len() != d {
        return Err(GenericPesError::InvalidInput(
            "mass/coordinate length mismatch in rigid_rotation_basis".into(),
        ));
    }
    for &m in masses {
        if !(m.is_finite() && m > 0.0) {
            return Err(GenericPesError::InvalidInput(
                "non-finite or non-positive mass in rigid_rotation_basis".into(),
            ));
        }
    }
    for &coord in x {
        if !coord.is_finite() {
            return Err(GenericPesError::InvalidInput(
                "non-finite coordinate in rigid_rotation_basis".into(),
            ));
        }
    }
    let atoms = frame_atoms(frame, d)?;
    let expected_rot =
        rigid_mode_count(frame, atoms).saturating_sub(rigid_translations(frame, atoms));
    if expected_rot == 0 {
        return Ok(Vec::new());
    }
    let n_atoms = atoms;
    let total_mass: f64 = (0..n_atoms).map(|a| masses[3 * a]).sum();
    if !(total_mass > 0.0 && total_mass.is_finite()) {
        return Err(GenericPesError::InvalidInput(
            "non-finite total mass in rigid_rotation_basis".into(),
        ));
    }
    let mut com = [0.0_f64; 3];
    for a in 0..n_atoms {
        let m = masses[3 * a];
        for c in 0..3 {
            com[c] += m * x[3 * a + c];
        }
    }
    for c in &mut com {
        *c /= total_mass;
    }
    let mut raw = vec![vec![0.0_f64; d]; 3];
    for a in 0..n_atoms {
        let w = masses[3 * a].sqrt();
        let dx = x[3 * a] - com[0];
        let dy = x[3 * a + 1] - com[1];
        let dz = x[3 * a + 2] - com[2];
        raw[0][3 * a + 1] = -w * dz;
        raw[0][3 * a + 2] = w * dy;
        raw[1][3 * a] = w * dz;
        raw[1][3 * a + 2] = -w * dx;
        raw[2][3 * a] = -w * dy;
        raw[2][3 * a + 1] = w * dx;
    }
    let mut max_raw_norm = 0.0_f64;
    for v in &raw {
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err(GenericPesError::InvalidInput(
                "non-finite rotation generator norm".into(),
            ));
        }
        if norm > max_raw_norm {
            max_raw_norm = norm;
        }
    }
    if max_raw_norm == 0.0 {
        return Err(GenericPesError::DegenerateRotationBasis(format!(
            "rotation generators vanish: retained 0 rotational modes, expected {expected_rot} for {frame:?}"
        )));
    }
    let mut rot_basis: Vec<Vec<f64>> = Vec::with_capacity(3);
    for mut cand in raw {
        for _pass in 0..2 {
            for u in trans_basis.iter().chain(rot_basis.iter()) {
                let dot: f64 = cand.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
                for (c, &u_val) in cand.iter_mut().zip(u.iter()) {
                    *c -= dot * u_val;
                }
            }
        }
        let norm = cand.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err(GenericPesError::InvalidInput(
                "non-finite orthogonalized rotation generator norm".into(),
            ));
        }
        if norm > relative_zero_tolerance(max_raw_norm, d) {
            for c in &mut cand {
                *c /= norm;
            }
            rot_basis.push(cand);
        }
    }
    if rot_basis.len() != expected_rot {
        return Err(GenericPesError::DegenerateRotationBasis(format!(
            "rotational basis rank {} does not match expected {expected_rot} for {frame:?} ({atoms} atoms)",
            rot_basis.len()
        )));
    }
    Ok(rot_basis)
}

/// Choose a derived zero-mode cutoff separating exact or quadratically coupled
/// rotational zero modes from internal vibrational modes, or refuse with
/// [`GenericPesError::SpectralExclusion`] when a soft mode in the rotational
/// subspace exceeds the derived perturbation bound.
///
/// For a `d x d` mass-weighted Hessian of spectral scale `scale`, eigensolve
/// roundoff is bounded by `roundoff = relative_zero_tolerance(scale, d)`.
/// When the rigid-rotation basis `U_rot` has vanishing first-order Rayleigh
/// curvature (`|u^T H_mw u| <= roundoff`) and off-diagonal residual
/// `rot_residual = max_u ||H_mw u||_2 < internal_ev`, the Schur-complement /
/// Temple-Kato bound limits the induced rotational eigenvalue shift to
/// `eigen_error = k_rot * rot_residual^2 / (internal_ev - rot_residual)`.
/// Any rotational-subspace mode with `rot_ev > floor` while below `internal_ev`
/// is refused with [`GenericPesError::SpectralExclusion`] rather than silently
/// projected out as a zero mode.
fn certified_zero_floor(
    hw: &[f64],
    eigenvalues: &[f64],
    order: &[usize],
    external: usize,
    rot_basis: &[Vec<f64>],
) -> Result<f64, RateError> {
    let d = eigenvalues.len();
    let scale = checked_max_abs(eigenvalues, "Hessian eigenvalues")?;
    let roundoff = relative_zero_tolerance(scale, d);
    let k_rot = rot_basis.len();
    if k_rot > 0 {
        if external + k_rot >= d {
            return Err(GenericPesError::SpectralExclusion(format!(
                "rotational subspace leaves no internal vibrational mode: external {external} + rotational {k_rot} >= dimension {d}"
            )));
        }
        let mut rot_residual = 0.0_f64;
        let mut rot_rayleigh = 0.0_f64;
        for u in rot_basis {
            let mut col_norm_sq = 0.0_f64;
            let mut rq = 0.0_f64;
            for a in 0..d {
                let mut sum = 0.0_f64;
                for b in 0..d {
                    sum += hw[a * d + b] * u[b];
                }
                col_norm_sq += sum * sum;
                rq += u[a] * sum;
            }
            let col_norm = col_norm_sq.sqrt();
            if col_norm > rot_residual {
                rot_residual = col_norm;
            }
            if rq.abs() > rot_rayleigh {
                rot_rayleigh = rq.abs();
            }
        }
        let rot_ev = eigenvalues[order[external + k_rot - 1]].abs();
        let internal_ev = eigenvalues[order[external + k_rot]].abs();
        if !(rot_residual < internal_ev && rot_ev < internal_ev) {
            return Err(GenericPesError::SpectralExclusion(format!(
                "rotational Schur separation precondition failed: rotational eigenvalue {rot_ev:.3e} or residual {rot_residual:.3e} is not strictly below internal curvature {internal_ev:.3e}"
            )));
        }
        let eigen_error = if rot_rayleigh <= roundoff {
            (k_rot as f64) * rot_residual * rot_residual / (internal_ev - rot_residual)
        } else {
            0.0
        };
        let floor = roundoff + eigen_error;
        if rot_ev > floor || floor >= internal_ev {
            return Err(GenericPesError::SpectralExclusion(format!(
                "rotational zero-mode gap is unresolved: rotational eigenvalue {rot_ev:.3e} (residual {rot_residual:.3e}, Rayleigh {rot_rayleigh:.3e}) exceeds derived zero-mode bound {floor:.3e} below internal curvature {internal_ev:.3e}"
            )));
        }
        return Ok(floor);
    }
    Ok(roundoff)
}

fn inertia(
    hess: &[f64],
    masses: &[f64],
    x: &[f64],
    frame: RigidFrame,
) -> Result<(usize, usize), RateError> {
    let d = x.len();
    let mut hw = mass_weighted(hess, masses, 1.0);
    let rigid_basis = rigid_translation_basis(masses, x, frame)?;
    project_out_basis(&mut hw, d, &rigid_basis);
    let external = rigid_basis.len();
    let rot_basis = rigid_rotation_basis(masses, x, &rigid_basis, frame)?;
    let spec = jacobi_sym(&hw, d)?;
    ensure_finite_eigenvalues(&spec.eigenvalues, "Hessian inertia")?;
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        spec.eigenvalues[i]
            .abs()
            .total_cmp(&spec.eigenvalues[j].abs())
    });
    let floor = certified_zero_floor(&hw, &spec.eigenvalues, &order, external, &rot_basis)?;
    let mut n_neg = 0usize;
    let mut n_zero = 0usize;
    for (rank, &i) in order.iter().enumerate() {
        if rank < external {
            continue;
        }
        let ev = spec.eigenvalues[i];
        if ev.abs() <= floor {
            n_zero += 1;
        } else if ev < 0.0 {
            n_neg += 1;
        }
    }
    Ok((n_neg, n_zero))
}

/// Positive mass-weighted saddle frequencies, rigid zeros removed.
///
/// The most negative curvature is the unstable mode and is left in the
/// instanton fluctuation. A numerical zero of a translation or free rotation is
/// not a vibration.
fn stable_saddle_frequencies(
    hess: &[f64],
    masses: &[f64],
    x: &[f64],
    frame: RigidFrame,
) -> Result<Vec<f64>, RateError> {
    let d = x.len();
    let mut hw = mass_weighted(hess, masses, 1.0);
    let rigid_basis = rigid_translation_basis(masses, x, frame)?;
    project_out_basis(&mut hw, d, &rigid_basis);
    let external = rigid_basis.len();
    let rot_basis = rigid_rotation_basis(masses, x, &rigid_basis, frame)?;
    let spec = jacobi_sym(&hw, d)?;
    ensure_finite_eigenvalues(&spec.eigenvalues, "saddle frequencies")?;
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        spec.eigenvalues[i]
            .abs()
            .total_cmp(&spec.eigenvalues[j].abs())
    });
    let floor = certified_zero_floor(&hw, &spec.eigenvalues, &order, external, &rot_basis)?;
    let mut omega = Vec::new();
    for &ev in &spec.eigenvalues {
        if ev > floor {
            omega.push(ev.sqrt());
        }
    }
    Ok(omega)
}

/// `ln(2 sinh x) = x + ln(1 − e^{−2x})`, finite for every positive finite `x`.
///
/// `(2 sinh x).ln()` overflows to infinity past `x ≈ 710`, which a stiff
/// mode reaches at low temperature.
pub(crate) fn log_two_sinh(x: f64) -> f64 {
    rgsafemath_core::log_sinh_positive(x) + std::f64::consts::LN_2
}

fn transverse_log_sinh(omega: &[f64], beta: f64) -> f64 {
    let mut sum = 0.0;
    for &w in omega {
        sum += log_two_sinh(0.5 * beta * w);
    }
    sum
}

/// Frequency of the unstable mode of a saddle and its mass-weighted unit
/// vector.
fn unstable_mode(hessian: &[f64], masses: &[f64]) -> Result<(f64, Vec<f64>), RateError> {
    let d = masses.len();
    let spectrum = jacobi_sym(&mass_weighted(hessian, masses, 1.0), d)?;
    let scale = checked_max_abs(&spectrum.eigenvalues, "unstable mode")?;
    let lowest = (0..d)
        .min_by(|&i, &j| spectrum.eigenvalues[i].total_cmp(&spectrum.eigenvalues[j]))
        .filter(|&i| spectrum.eigenvalues[i] < -relative_zero_tolerance(scale, d))
        .ok_or_else(|| GenericPesError::InvalidInput("the saddle has no unstable mode".into()))?;
    let mode = (0..d).map(|a| spectrum.vectors[a * d + lowest]).collect();
    Ok(((-spectrum.eigenvalues[lowest]).sqrt(), mode))
}

/// `ln κ` for the transmission `P = 1/(1 + e^(2π(V − E)/ω))` of a parabolic
/// barrier, `κ = β e^(βV) ∫₀^∞ P(E) e^(−βE) dE`.
///
/// The stable modes of the saddle are in the definition of `κ` and do not
/// enter. The number of panels doubles until the result settles.
fn uniform_kappa(omega: f64, height: f64, beta: f64) -> Result<LogRate, RateError> {
    /// Logarithm of an integrand beside a result of order one.
    const NEGLIGIBLE: f64 = -40.0;
    // In x = β(E − V).
    let log_integrand = |x: f64| {
        let opacity = -2.0 * PI * x / (beta * omega);
        let log_transmission = if opacity > 0.0 {
            -opacity - rgsafemath_core::ln1p_certified(rgsafemath_core::exp_certified(-opacity))
        } else {
            -rgsafemath_core::ln1p_certified(rgsafemath_core::exp_certified(opacity))
        };
        log_transmission - x
    };
    let mut lower = -beta * height;
    if log_integrand(lower) < NEGLIGIBLE {
        let mut inside = 0.0;
        for _ in 0..50 {
            let middle = 0.5 * (lower + inside);
            if log_integrand(middle) < NEGLIGIBLE {
                lower = middle;
            } else {
                inside = middle;
            }
        }
    }
    let log_integral = |panels: usize| -> Result<f64, RateError> {
        let value = log_stable_trapezoid(lower, -NEGLIGIBLE, panels, log_integrand)?;
        checked_log_positive(value, "the uniform integral")
    };
    let mut panels = 80;
    let mut log_kappa = log_integral(panels)?;
    let mut change = f64::INFINITY;
    while change > RESOLVED && panels < 80 << 14 {
        panels *= 2;
        let finer = log_integral(panels)?;
        change = (finer - log_kappa).abs();
        log_kappa = finer;
    }
    LogRate {
        log_kappa,
        uncertainty: change + panels as f64 * f64::EPSILON,
        cosines: 0,
    }
    .resolved(&format!("{panels} panels"))
}

/// The rows below the crossover, from warm to cold.
fn below_crossover<P: Pes>(
    pes: &mut P,
    saddle: &Station,
    barrier: &Barrier,
    temperatures: &[f64],
    frame: RigidFrame,
) -> Result<Vec<RatePoint>, RateError> {
    let (x, masses) = (&saddle.x, &saddle.masses);
    match frame {
        RigidFrame::Internal => {
            follow_orbit(pes, x, masses, &barrier.hessian, barrier, temperatures)
        }
        RigidFrame::Periodic => {
            let translations = rigid_translation_basis(masses, x, frame)?;
            let mut relative = Relative::new(pes, x, masses, &translations)?;
            let d = relative.dimension();
            let hessian = relative.restrict_hessian(&barrier.hessian);
            let (x, masses) = (vec![0.0; d], vec![1.0; d]);
            follow_orbit(&mut relative, &x, &masses, &hessian, barrier, temperatures)
        }
        RigidFrame::Molecule { .. } => Err(GenericPesError::InvalidInput(
            "below the crossover the orbit of a free molecule has a rotational factor that this route does not have; the `spectral-instanton` command has it (`molecule = true`)".into(),
        )),
    }
}

/// Follows the orbit from the crossover to each period in turn.
fn follow_orbit<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    hessian: &[f64],
    barrier: &Barrier,
    temperatures: &[f64],
) -> Result<Vec<RatePoint>, RateError> {
    let d = x.len();
    let bound = barrier.stable.len() + 1;
    if bound != d {
        return Err(GenericPesError::InvalidInput(format!(
            "{} of {d} coordinates are free at the saddle; below the crossover each needs a force",
            d - bound
        )));
    }
    let largest = DENSE_ORDER / (2 * FIRST_WINDOW);
    if d > largest {
        return Err(GenericPesError::InvalidInput(format!(
            "{d} coordinates are more than the {largest} of the dense orbit matrices; the ring of beads has no such limit"
        )));
    }
    let mut near = Branch::new(x, masses, hessian, barrier.height)?;
    let mut far = None;
    let rows = temperatures.iter().map(|&temperature| {
        let beta = beta_from_kelvin(temperature);
        let scored = near
            .orbit(pes, beta)
            .and_then(|orbit| match orbit {
                Some(orbit) => Ok(orbit),
                None => far
                    .get_or_insert_with(|| near.last().clone())
                    .follow(pes, masses, beta),
            })
            .and_then(|orbit| score(pes, &orbit, masses, barrier.saddle_energy, &barrier.stable));
        publish(temperature, "below", scored)
    });
    Ok(rows.collect())
}

/// Cosines of the smallest orbits.
const FIRST_COSINES: usize = 4;
/// Size of the first orbit and of the seed that stands for the saddle, in
/// units of the half-width of the barrier.
const FIRST_SIZE: f64 = 0.3;
const SEED: f64 = 1.0e-6;
/// Period up to which orbits are looked up on the [`Branch`], in units of the
/// one at the crossover.
const NEAR_SADDLE: f64 = 1.5;
/// Fourier indices of the smallest determinant.
const FIRST_WINDOW: usize = 16;

/// The orbits that leave a saddle at the crossover, from small to large.
///
/// Next to the saddle the period hardly tells one orbit from the next, and
/// where a barrier is steeper than its parabola it falls before it rises. So
/// the size is prescribed here, which is the part of the first cosine along
/// the unstable mode, and the period comes out.
struct Branch<'a> {
    masses: &'a [f64],
    /// Mass-weighted unit vector.
    mode: Vec<f64>,
    /// The first one is the seed, with the period of the crossover.
    orbits: Vec<Orbit>,
}

impl<'a> Branch<'a> {
    fn new(x: &[f64], masses: &'a [f64], hessian: &[f64], height: f64) -> Result<Self, RateError> {
        let d = x.len();
        let (omega, mode) = unstable_mode(hessian, masses)?;
        // Where the parabola at the saddle has come down by the barrier.
        let width = (2.0 * height).sqrt() / omega;
        let mut coeff = vec![0.0; FIRST_COSINES * d];
        coeff[..d].copy_from_slice(x);
        for a in 0..d {
            coeff[d + a] = SEED * width * mode[a] / masses[a].sqrt();
        }
        let seed = Orbit {
            coeff,
            k: FIRST_COSINES,
            beta: 2.0 * PI / omega,
        };
        Ok(Self {
            masses,
            mode,
            orbits: vec![seed],
        })
    }

    fn last(&self) -> &Orbit {
        &self.orbits[self.orbits.len() - 1]
    }

    /// The orbit that is `growth` times as large as one of the branch.
    fn grown<P: Pes>(&self, pes: &mut P, orbit: &Orbit, growth: f64) -> Result<Orbit, RateError> {
        let held = Held::Size(&self.mode);
        let start = orbit.scaled(&self.orbits[0], growth);
        newton(pes, start, self.masses, held)?.resolved(pes, self.masses, held)
    }

    /// Adds orbits until the period is `beta` or [`NEAR_SADDLE`] times that
    /// of the crossover, whichever is less, or somewhat longer.
    fn extend<P: Pes>(&mut self, pes: &mut P, beta: f64) -> Result<(), RateError> {
        let goal = beta.min(NEAR_SADDLE * self.orbits[0].beta);
        let mut growth = if self.orbits.len() == 1 {
            FIRST_SIZE / SEED
        } else {
            1.6
        };
        for _ in 0..40 {
            if self.last().beta >= goal {
                return Ok(());
            }
            match self.grown(pes, self.last(), growth) {
                Ok(next) => {
                    self.orbits.push(next);
                    growth = 1.6;
                }
                Err(RateError::Solver(_) | RateError::Saddle(_)) if growth > 1.01 => {
                    growth = growth.sqrt();
                }
                Err(error) => return Err(error),
            }
        }
        Err(GenericPesError::Solver(format!(
            "the orbits that leave the saddle end at the period {:.6e}, before {beta:.6e}",
            self.last().beta
        )))
    }

    /// The orbit of period `beta`, or nothing if that is beyond the branch.
    fn orbit<P: Pes>(&mut self, pes: &mut P, beta: f64) -> Result<Option<Orbit>, RateError> {
        self.extend(pes, beta)?;
        if self.last().beta < beta {
            return Ok(None);
        }
        for _ in 0..10 {
            // The largest orbits with the period between them.
            let shorter = self.orbits.iter().rposition(|orbit| orbit.beta < beta);
            let small = shorter.unwrap_or(0);
            let [small, large] = [small, small + 1].map(|i| &self.orbits[i]);
            // ln β is nearly linear in the square of the size.
            let share = rgsafemath_core::ln_certified(beta / small.beta)
                / rgsafemath_core::ln_certified(large.beta / small.beta);
            let [least, most] = [small, large].map(|orbit| orbit.size(self.masses, &self.mode));
            let ratio = least / most;
            let growth = (ratio.powi(2) + share * (1.0 - ratio.powi(2))).sqrt();
            let mut start = large.scaled(&self.orbits[0], growth);
            start.beta = beta;
            let found = newton(pes, start, self.masses, Held::Period)
                .and_then(|orbit| orbit.resolved(pes, self.masses, Held::Period));
            match found {
                Err(RateError::Solver(_) | RateError::Saddle(_)) => {
                    let middle = self.grown(pes, large, ratio.sqrt())?;
                    self.orbits.insert(shorter.unwrap_or(0) + 1, middle);
                }
                found => return found.map(Some),
            }
        }
        Err(GenericPesError::Solver(format!(
            "no orbit of the period {beta:.6e} between its neighbours next to the saddle"
        )))
    }
}

/// `x(τ) = Σ_(n<k) c_n cos(2πnτ/β)`, a path from one turning point to the
/// other and back. `coeff` has one row of coordinates for each cosine.
#[derive(Clone, Debug)]
struct Orbit {
    coeff: Vec<f64>,
    k: usize,
    beta: f64,
}

/// What a Newton step leaves unchanged.
#[derive(Clone, Copy)]
enum Held<'a> {
    Period,
    /// The [`Orbit::size`] along a mass-weighted unit vector.
    Size(&'a [f64]),
}

/// Panels of the half period on which products of three series of `k` cosines
/// have no aliased part in the first `k`.
fn dealias_m(k: usize) -> usize {
    if k <= 1 {
        return 2;
    }
    ((3 * k - 1) / 2).max(2)
}

fn norm(vector: &[f64]) -> f64 {
    vector.iter().map(|v| v * v).sum::<f64>().sqrt()
}

impl Orbit {
    /// The part of the first cosine along a mass-weighted unit vector.
    fn size(&self, masses: &[f64], mode: &[f64]) -> f64 {
        let first = self.coeff[masses.len()..].iter().zip(masses).zip(mode);
        first.map(|((c, m), u)| m.sqrt() * c * u).sum()
    }

    /// Mass-weighted length of each cosine.
    fn lengths(&self, masses: &[f64]) -> Vec<f64> {
        self.coeff
            .chunks_exact(masses.len())
            .map(|row| {
                let square: f64 = row.iter().zip(masses).map(|(c, m)| m * c * c).sum();
                square.sqrt()
            })
            .collect()
    }

    /// The largest of the last quarter of the cosines, and of the last two at
    /// least because an orbit may have only odd ones, relative to the largest.
    fn tail(&self, masses: &[f64]) -> f64 {
        let lengths = self.lengths(masses);
        let largest = |part: &[f64]| part.iter().fold(0.0_f64, |m, v| m.max(*v));
        largest(&lengths[self.k - (self.k / 4).max(2)..]) / largest(&lengths[1..])
    }

    /// `length` times a step in the coordinates of [`Linearised`] and in
    /// `ln β²`.
    fn moved(&self, masses: &[f64], step: &[f64], stretch: f64, length: f64) -> Self {
        let d = masses.len();
        let coeff = self.coeff.iter().zip(step).enumerate();
        Self {
            coeff: coeff
                .map(|(i, (c, z))| c + length * cosine_norm(i / d) * z / masses[i % d].sqrt())
                .collect(),
            k: self.k,
            beta: self.beta * rgsafemath_core::exp_certified(0.5 * length * stretch),
        }
    }

    /// An orbit about the same saddle with a first cosine `growth` times as
    /// large. For a small orbit the `n`-th cosine goes with the `n`-th power of
    /// the size; the short ones are held back.
    fn scaled(&self, seed: &Self, growth: f64) -> Self {
        let d = self.coeff.len() / self.k;
        let coeff = self.coeff.iter().enumerate().map(|(i, c)| match i / d {
            0 => seed.coeff[i] + (c - seed.coeff[i]) * growth.powi(2),
            n => c * growth.powi(n.min(FIRST_COSINES) as i32),
        });
        Self {
            coeff: coeff.collect(),
            k: self.k,
            beta: seed.beta * rgsafemath_core::pow_certified(self.beta / seed.beta, growth.powi(2)),
        }
    }

    /// The orbit with twice the cosines.
    fn doubled<P: Pes>(
        &self,
        pes: &mut P,
        masses: &[f64],
        held: Held<'_>,
    ) -> Result<Self, RateError> {
        let mut start = self.clone();
        start.coeff.resize(2 * self.coeff.len(), 0.0);
        start.k = 2 * self.k;
        newton(pes, start, masses, held)
    }

    /// Doubles the cosines until the last ones are small, as long as
    /// [`score`] can double them once more.
    fn resolved<P: Pes>(
        self,
        pes: &mut P,
        masses: &[f64],
        held: Held<'_>,
    ) -> Result<Self, RateError> {
        let mut orbit = self;
        while orbit.tail(masses) > ORBIT_TAIL && 4 * orbit.coeff.len() <= DENSE_ORDER {
            orbit = orbit.doubled(pes, masses, held)?;
        }
        Ok(orbit)
    }

    /// Moves to the period `beta`, in shorter steps where Newton's method
    /// fails. After an error the orbit is that of the last period reached.
    fn follow<P: Pes>(
        &mut self,
        pes: &mut P,
        masses: &[f64],
        beta: f64,
    ) -> Result<Self, RateError> {
        let mut stride = STRIDE;
        while self.beta != beta {
            let mut start = self.clone();
            start.beta = beta.clamp(self.beta / stride, self.beta * stride);
            let next = newton(pes, start, masses, Held::Period)
                .and_then(|orbit| orbit.resolved(pes, masses, Held::Period));
            match next {
                Ok(orbit) => {
                    *self = orbit;
                    stride = stride.powi(2).min(STRIDE);
                }
                Err(RateError::Solver(_) | RateError::Saddle(_)) if stride > SMALLEST_STRIDE => {
                    stride = stride.sqrt();
                }
                Err(error) => return Err(error),
            }
        }
        Ok(self.clone())
    }
}

/// An orbit with the gradient and the Hessian of its action `S`.
///
/// In the coordinates `z` with `√m_a c_(n,a) = C_n z_(n,a)`, `C_n` being
/// [`cosine_norm`], and in units of `β/2s²`, `s = β/2π`, the gradient is
/// `C_n 2s² ⟨∂V/∂x_a cos nθ⟩/√m_a + n² z_(n,a)`, and the Hessian is the even
/// block of `n² + W̃`.
struct Linearised {
    orbit: Orbit,
    gradient: Vec<f64>,
    /// The part of the potential in `gradient`, which is its derivative with
    /// respect to `ln β²`.
    pull: Vec<f64>,
    hessian: Vec<f64>,
}

impl Linearised {
    fn new<P: Pes>(pes: &mut P, orbit: Orbit, masses: &[f64]) -> Result<Self, RateError> {
        let (d, k) = (masses.len(), orbit.k);
        let panels = dealias_m(k);
        let path = cc_synthesize(&orbit.coeff, k, d, panels)?;
        let out = evaluate(pes, &path, d, 2)?;
        let scale = (orbit.beta / (2.0 * PI)).powi(2);
        let curvature = mass_weighted(&out.hessian, masses, scale);
        let moments = cc_project(&curvature, panels, panels + 1, d * d, 1.0)?;
        let pull: Vec<f64> = cc_project(&out.gradient, panels, k, d, 1.0)?
            .iter()
            .enumerate()
            .map(|(i, mean)| 2.0 * scale * cosine_norm(i / d) * mean / masses[i % d].sqrt())
            .collect();
        let gradient = pull
            .iter()
            .zip(&orbit.coeff)
            .enumerate()
            .map(|(i, (pull, c))| pull + ((i / d) * (i / d)) as f64 * masses[i % d].sqrt() * c)
            .collect();
        Ok(Self {
            gradient,
            pull,
            hessian: parity_block(&moments, panels, d, Parity::Even, k - 1),
            orbit,
        })
    }

    /// The Newton step in `z` and in `ln β²`.
    fn step(&self, masses: &[f64], held: Held<'_>) -> Result<(Vec<f64>, f64), RateError> {
        let mut step: Vec<f64> = self.gradient.iter().map(|g| -g).collect();
        let Held::Size(mode) = held else {
            solve_linear(&self.hessian, &mut step)?;
            return Ok((step, 0.0));
        };
        // One unknown and one equation more. The unknown is `ln β²` times the
        // size, so that its column does not vanish with the orbit.
        let (d, order) = (masses.len(), step.len());
        let size = self.orbit.size(masses, mode);
        let mut bordered = Vec::with_capacity((order + 1) * (order + 1));
        for (row, pull) in self.hessian.chunks_exact(order).zip(&self.pull) {
            bordered.extend_from_slice(row);
            bordered.push(pull / size);
        }
        bordered.resize((order + 1) * (order + 1), 0.0);
        bordered[order * (order + 1) + d..][..d].copy_from_slice(mode);
        step.push(0.0);
        solve_linear(&bordered, &mut step)?;
        let stretch = step.pop().unwrap_or(0.0) / size;
        Ok((step, stretch))
    }
}

/// Newton's method for a stationary point of the action. A step is halved
/// until the gradient falls, and never longer than the orbit.
fn newton<P: Pes>(
    pes: &mut P,
    start: Orbit,
    masses: &[f64],
    held: Held<'_>,
) -> Result<Orbit, RateError> {
    let mut here = Linearised::new(pes, start, masses)?;
    for _ in 0..NEWTON_STEPS {
        let extent = norm(&here.orbit.lengths(masses)[1..]);
        if extent == 0.0 {
            return Err(GenericPesError::Solver(
                "the path came to rest on the saddle".into(),
            ));
        }
        let (step, stretch) = here.step(masses, held)?;
        let relative = (norm(&step) / extent).max(stretch.abs());
        if relative <= STEP_TOL {
            return Ok(here.orbit.moved(masses, &step, stretch, 1.0));
        }
        let residual = norm(&here.gradient);
        let mut length = relative.max(1.0).recip();
        let mut halvings = 0;
        here = loop {
            let trial = here.orbit.moved(masses, &step, stretch, length);
            let trial = Linearised::new(pes, trial, masses)?;
            if norm(&trial.gradient) < residual {
                break trial;
            }
            if halvings == 7 {
                return Err(GenericPesError::Solver(format!(
                    "Newton's method stalls at the residual {residual:.3e} before a step of relative length {relative:.1e}, with {} cosines",
                    here.orbit.k
                )));
            }
            halvings += 1;
            length *= 0.5;
        };
    }
    Err(GenericPesError::Solver(format!(
        "Newton stopped before the step tolerance with {} cosines",
        here.orbit.k
    )))
}

fn checked_log_positive(value: f64, context: &str) -> Result<f64, RateError> {
    if !value.is_normal() || value.is_sign_negative() {
        return Err(RateError::Numerical(format!(
            "{context} is not a positive normal value: {value}"
        )));
    }
    Ok(rgsafemath_core::ln_certified(value))
}

/// `ln κ` of an orbit. Its cosines and the window of the determinant double
/// together until the change of the result is small or no more than its
/// rounding error, which grows with the window.
fn score<P: Pes>(
    pes: &mut P,
    orbit: &Orbit,
    masses: &[f64],
    saddle_energy: f64,
    stable: &[f64],
) -> Result<LogRate, RateError> {
    let d = masses.len();
    let mut orbit = orbit.clone();
    let mut window = orbit.k.max(FIRST_WINDOW);
    let mut last = score_on(pes, &orbit, masses, saddle_energy, stable, window);
    let mut change = f64::INFINITY;
    let settled = |last: &Result<(f64, f64), RateError>, change: f64| matches!(last, Ok((_, rounding)) if change <= rounding.max(RESOLVED));
    while !settled(&last, change) && 2 * window * d <= DENSE_ORDER && finer_window_may_help(&last) {
        orbit = orbit.doubled(pes, masses, Held::Period)?;
        window *= 2;
        let next = score_on(pes, &orbit, masses, saddle_energy, stable, window);
        change = match (&last, &next) {
            (Ok((coarse, _)), Ok((fine, _))) => (fine - coarse).abs(),
            _ => f64::INFINITY,
        };
        last = next;
    }
    let (log_kappa, rounding) = last?;
    LogRate {
        log_kappa,
        uncertainty: change + rounding,
        cosines: orbit.k,
    }
    .resolved(&format!("{} cosines and {window} Fourier indices", orbit.k))
}

/// A longer window lets more eigenvalues fall below zero and none rise above
/// it, so an index above one is final.
fn finer_window_may_help(last: &Result<(f64, f64), RateError>) -> bool {
    matches!(
        last,
        Ok(_) | Err(RateError::SpectralExclusion(_) | RateError::Index { found: 0, .. })
    )
}

/// `ln κ` with the determinant on the Fourier indices up to `window`, and its
/// rounding error.
///
/// `ln κ = −½ D − (d − 1) ln 2π + ½ ln 2πB − S + Σ ln(2 sinh(βω_i/2))` with
/// the primed product `D` of [`primed_log_product`], `B = ∫ m ẋ² dτ` and the
/// action `S = ∫ (V − V‡) dτ + ½B`.
fn score_on<P: Pes>(
    pes: &mut P,
    orbit: &Orbit,
    masses: &[f64],
    saddle_energy: f64,
    stable: &[f64],
    window: usize,
) -> Result<(f64, f64), RateError> {
    let (d, beta) = (masses.len(), orbit.beta);
    let panels = 2 * window;
    let path = cc_synthesize(&orbit.coeff, orbit.k, d, panels)?;
    let out = evaluate(pes, &path, d, 2)?;
    let (_, _, weights) = half_period_grid(panels, beta)?;
    let mut potential = 0.0;
    for (energy, weight) in out.energy.iter().zip(&weights) {
        let above = finite_value(*energy, "the potential energy")? - saddle_energy;
        potential += weight * above;
    }
    let mut velocity: Vec<f64> = orbit.coeff[d..]
        .iter()
        .enumerate()
        .map(|(i, c)| masses[i % d].sqrt() * (i / d + 1) as f64 * c)
        .collect();
    velocity.resize(window * d, 0.0);
    let kinetic = 2.0 * PI * PI / beta * velocity.iter().map(|v| v * v).sum::<f64>();
    let curvature = mass_weighted(&out.hessian, masses, (beta / (2.0 * PI)).powi(2));
    let product = primed_log_product(&curvature, d, window, &velocity)?;
    let phase = 0.5 * checked_log_positive(2.0 * PI * kinetic, "instanton phase norm")?;
    let vibrations = transverse_log_sinh(stable, beta);
    let log_kappa =
        -0.5 * product.value - (d as f64 - 1.0) * rgsafemath_core::ln_certified(2.0 * PI) + phase
            - (potential + 0.5 * kinetic)
            + vibrations;
    let largest = out
        .energy
        .iter()
        .fold(saddle_energy.abs(), |m, e| m.max(e.abs()));
    let rounding =
        0.5 * product.rounding + f64::EPSILON * (beta * largest + kinetic + vibrations.abs());
    Ok((log_kappa, rounding))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bead_rate::KB_HARTREE;

    struct Eckart;

    impl Pes for Eckart {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for g in 0..n_geom {
                let q = x[g * n_dof];
                let c = 1.0 / q.cosh();
                let t = q.tanh();
                energy[g] = c * c;
                if deriv >= 1 {
                    gradient[g * n_dof] = -2.0 * c * c * t;
                }
                if deriv >= 2 {
                    hessian[(g * n_dof) * n_dof] = 2.0 * c * c * (2.0 * t * t - c * c);
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    #[test]
    fn transverse_log_sinh_stays_finite_for_a_stiff_mode_at_low_temperature() {
        // beta * omega / 2 = 1000, where (2 sinh x).ln() is infinite.
        let value = transverse_log_sinh(&[1.0], 2000.0);
        assert!(value.is_finite(), "{value}");
        assert!((value - 1000.0).abs() <= 1.0e-12 * 1000.0, "{value}");
        let small = transverse_log_sinh(&[1.0], 1.0);
        assert!((small - (2.0 * 0.5_f64.sinh()).ln()).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn a_temperature_without_a_period_is_refused() {
        let saddle = Station {
            x: vec![0.0],
            masses: vec![1.0],
        };
        let minima = [Station {
            x: vec![-12.0],
            masses: vec![1.0],
        }];
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let got = rate(
                &mut Eckart,
                &saddle,
                &minima,
                &[t_c * 0.5, bad],
                RigidFrame::Internal,
            );
            match got {
                Err(GenericPesError::InvalidInput(message)) => {
                    assert!(message.contains("not finite and positive"), "{message}")
                }
                other => panic!("temperature {bad}: {other:?}"),
            }
        }
    }

    /// Energy is the Eckart value at one geometry and NaN on a path sample.
    struct PathNan;

    impl Pes for PathNan {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut out = Eckart.evaluate(x, n_geom, n_dof, deriv);
            if n_geom > 1 {
                for value in &mut out.energy {
                    *value = f64::NAN;
                }
            }
            out
        }
    }

    struct NanEnergy;

    impl Pes for NanEnergy {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut out = Eckart.evaluate(x, n_geom, n_dof, deriv);
            for value in &mut out.energy {
                *value = f64::NAN;
            }
            out
        }
    }

    #[test]
    fn a_non_finite_potential_is_not_a_certified_rate() {
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let saddle = Station {
            x: vec![0.0],
            masses: vec![1.0],
        };
        let minima = [Station {
            x: vec![-12.0],
            masses: vec![1.0],
        }];
        for (label, temperature) in [("above", t_c * 1.5), ("below", t_c * 0.5)] {
            let err = rate(
                &mut NanEnergy,
                &saddle,
                &minima,
                &[temperature],
                RigidFrame::Internal,
            )
            .expect_err(label);
            match err {
                GenericPesError::Numerical(message) => {
                    assert_eq!(message, "the potential energy is not finite", "{label}")
                }
                other => panic!("{label}: {other:?}"),
            }
        }
        let points = rate(
            &mut PathNan,
            &saddle,
            &minima,
            &[t_c * 0.5],
            RigidFrame::Internal,
        )
        .expect("path");
        assert_eq!(points.len(), 1);
        let point = &points[0];
        assert!(point.log_kappa.is_none(), "{point:?}");
        assert!(!point.certified);
        match &point.error {
            Some(GenericPesError::Numerical(message)) => {
                assert_eq!(message, "the potential energy is not finite")
            }
            other => panic!("{other:?}"),
        }
    }

    /// Answers a number of calls and nothing after them, always without the
    /// second derivatives if `bare`.
    struct Exhausted {
        calls: usize,
        bare: bool,
    }

    impl Pes for Exhausted {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut out = Eckart.evaluate(x, n_geom, n_dof, deriv);
            if self.bare {
                out.hessian.clear();
            }
            if self.calls == 0 {
                out.energy.clear();
            }
            self.calls = self.calls.saturating_sub(1);
            out
        }
    }

    #[test]
    fn a_surface_that_returns_too_little_is_named_in_the_refusal() {
        let at = |q: f64| Station {
            x: vec![q],
            masses: vec![1.0],
        };
        let crossover = 2.0_f64.sqrt() / (2.0 * PI * KB_HARTREE);
        let sweep = |calls, bare| {
            rate_sweep(
                &mut Exhausted { calls, bare },
                &at(0.0),
                &[at(-12.0)],
                &[1.5, 0.5, 0.4].map(|ratio| ratio * crossover),
                RigidFrame::Internal,
            )
        };
        let refused = sweep(100, true);
        assert!(
            matches!(&refused, Err(GenericPesError::Surface(message)) if message.contains("a Hessian: 0 values instead of 1")),
            "{refused:?}"
        );
        // The two stationary points and a part of the way to the first orbit.
        let stopped = sweep(5, false).expect("the saddle and the minimum");
        let [above, below @ ..] = &stopped.points[..] else {
            panic!("{stopped:?}");
        };
        assert!(above.log_kappa.is_some(), "{above:?}");
        assert_eq!(below.len(), 2);
        for point in below {
            assert!(point.log_kappa.is_none(), "{point:?}");
            assert!(
                matches!(&point.error, Some(GenericPesError::Surface(message)) if message.contains("an energy")),
                "{point:?}"
            );
        }
    }

    #[test]
    fn above_crossover_is_finite_and_the_saddle_is_index_one() {
        let saddle = Station {
            x: vec![0.0],
            masses: vec![1.0],
        };
        let far = 12.0_f64;
        let minima = [
            Station {
                x: vec![-far],
                masses: vec![1.0],
            },
            Station {
                x: vec![far],
                masses: vec![1.0],
            },
        ];
        let mut pes = Eckart;
        // ω = √2, β_c = 2π/ω, crossover in kelvin is 1/(k_B β_c).
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let points = rate(
            &mut pes,
            &saddle,
            &minima,
            &[t_c * 1.5, t_c * 0.5],
            RigidFrame::Internal,
        )
        .expect("rate");
        assert_eq!(points.len(), 2);
        let above = points.iter().find(|p| p.regime == "above").expect("above");
        let log_kappa = above.log_kappa.expect("kappa");
        let exact = closed_uniform(1.5, above.beta);
        let bar = above.uncertainty.expect("bar");
        assert!(
            (log_kappa - exact).abs() <= bar,
            "{log_kappa} {exact} {bar:.2e}"
        );
        assert!(above.certified);
        assert!(above.error.is_none());
        let below = points.iter().find(|p| p.regime == "below").expect("below");
        // sech² is the symmetric Eckart barrier with α = π√2. At b=2 the
        // closed form is ln(2 sqrt(πα/b)) + α(b−1)²/b.
        let below_log = below.log_kappa.expect("below kappa");
        let closed = 3.886031740348542_f64;
        assert!((below_log - closed).abs() < 1.0e-6, "{below_log}");
        assert!(below.error.is_none());

        let invalid_saddle = Station {
            x: vec![far],
            masses: vec![1.0],
        };
        assert!(matches!(
            rate(
                &mut pes,
                &invalid_saddle,
                &minima,
                &[t_c],
                RigidFrame::Internal,
            )
            .expect_err("index-zero saddle"),
            RateError::Index {
                expected: 1,
                found: 0,
            }
        ));
    }

    /// Separable Eckart: `sech²(x) + ½ y²`. The transmission coefficient is the
    /// one-dimensional closed form. The transverse `ln(2 sinh(βω/2))` is what
    /// makes the free-particle Hill ratio agree with it.
    struct SeparableEckart;

    impl Pes for SeparableEckart {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for g in 0..n_geom {
                let q = x[g * n_dof];
                let y = x[g * n_dof + 1];
                let c = 1.0 / q.cosh();
                let t = q.tanh();
                energy[g] = c * c + 0.5 * y * y;
                if deriv >= 1 {
                    gradient[g * n_dof] = -2.0 * c * c * t;
                    gradient[g * n_dof + 1] = y;
                }
                if deriv >= 2 {
                    let base = g * n_dof * n_dof;
                    hessian[base] = 2.0 * c * c * (2.0 * t * t - c * c);
                    hessian[base + n_dof + 1] = 1.0;
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    struct BifurcatingEckart;

    impl Pes for BifurcatingEckart {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for (geometry, coordinates) in x.chunks_exact(n_dof).take(n_geom).enumerate() {
                let q = coordinates[0];
                let y = coordinates[1];
                let sech = 1.0 / q.cosh();
                let tanh = q.tanh();
                let gaussian = (-q * q).exp();
                let q2 = q * q;
                let transverse = 1.0 - 20.0 * q2 * gaussian;
                let transverse_prime = -40.0 * q * (1.0 - q2) * gaussian;
                let transverse_second = -40.0 * (1.0 - 5.0 * q2 + 2.0 * q2 * q2) * gaussian;
                energy[geometry] = sech * sech + 0.5 * transverse * y * y;
                if deriv >= 1 {
                    let base = geometry * n_dof;
                    gradient[base] = -2.0 * sech * sech * tanh + 0.5 * transverse_prime * y * y;
                    gradient[base + 1] = transverse * y;
                }
                if deriv >= 2 {
                    let base = geometry * n_dof * n_dof;
                    hessian[base] = 2.0 * sech * sech * (2.0 * tanh * tanh - sech * sech)
                        + 0.5 * transverse_second * y * y;
                    hessian[base + 1] = transverse_prime * y;
                    hessian[base + n_dof] = transverse_prime * y;
                    hessian[base + n_dof + 1] = transverse;
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    fn closed_eckart(alpha: f64, b: f64) -> f64 {
        (2.0 * (std::f64::consts::PI * alpha / b).sqrt()).ln() + alpha * (b - 1.0).powi(2) / b
    }

    #[test]
    fn gi_rate_matches_the_separable_eckart_transmission() {
        let saddle = Station {
            x: vec![0.0, 0.0],
            masses: vec![1.0, 1.0],
        };
        let far = 12.0_f64;
        let minima = [
            Station {
                x: vec![-far, 0.0],
                masses: vec![1.0, 1.0],
            },
            Station {
                x: vec![far, 0.0],
                masses: vec![1.0, 1.0],
            },
        ];
        let omega = 2.0_f64.sqrt();
        let t_c = omega / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let alpha = std::f64::consts::PI * omega;
        let mut pes = SeparableEckart;
        let ratios = [0.9_f64, 0.5, 0.2];
        let points = rate(
            &mut pes,
            &saddle,
            &minima,
            &ratios.iter().map(|r| t_c * r).collect::<Vec<_>>(),
            RigidFrame::Internal,
        )
        .expect("rate");
        let above = rate(
            &mut pes,
            &saddle,
            &minima,
            &[t_c * 1.5],
            RigidFrame::Internal,
        )
        .expect("above");
        let above_log = above[0].log_kappa.expect("uniform");
        // The uniform rate of the barrier alone.
        let exact = closed_uniform(1.5, above[0].beta);
        let bar = above[0].uncertainty.expect("bar");
        assert!(
            (above_log - exact).abs() <= bar,
            "{above_log} {exact} {bar:.2e}"
        );
        for (point, ratio) in points.iter().zip(ratios.iter()) {
            let b = 1.0 / ratio;
            let closed = closed_eckart(alpha, b);
            let log_kappa = point.log_kappa.expect("kappa");
            assert!(
                (log_kappa - closed).abs() < 1.0e-4,
                "b={b} rate {log_kappa} closed {closed}"
            );
            assert!(point.error.is_none(), "{:?}", point.error);
        }
    }

    #[test]
    fn rate_sweep_aborts_on_a_bifurcated_morse_sector() {
        let saddle = Station {
            x: vec![0.0, 0.0],
            masses: vec![1.0, 1.0],
        };
        let far = 12.0;
        let minima = [
            Station {
                x: vec![-far, 0.0],
                masses: vec![1.0, 1.0],
            },
            Station {
                x: vec![far, 0.0],
                masses: vec![1.0, 1.0],
            },
        ];
        let crossover = 2.0_f64.sqrt() / (2.0 * std::f64::consts::PI * KB_HARTREE);
        let mut pes = BifurcatingEckart;
        assert!(matches!(
            rate(
                &mut pes,
                &saddle,
                &minima,
                &[0.5 * crossover],
                RigidFrame::Internal,
            ),
            Err(GenericPesError::Index {
                expected: 1,
                found,
            }) if found != 1
        ));
    }

    #[test]
    fn inertia_refuses_nan_and_derives_rigid_translation_rank() {
        let nan_hess = [f64::NAN, 0.0, 0.0, 1.0];
        let err = inertia(&nan_hess, &[1.0, 1.0], &[0.0, 0.0], RigidFrame::Internal)
            .expect_err("NaN Hessian must fail");
        assert!(matches!(
            err,
            GenericPesError::Saddle(rgsaddle::SaddleError::NonFinite(_))
        ));
        let non_finite_ev =
            ensure_finite_eigenvalues(&[1.0, f64::NAN], "test").expect_err("NaN eigenvalue");
        assert!(matches!(non_finite_ev, GenericPesError::InvalidInput(_)));
        assert!(matches!(
            checked_min_positive_mass(&[1.0, f64::NAN, 2.0]),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            checked_min_positive_mass(&[1.0, f64::INFINITY, 2.0]),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            checked_min_positive_mass(&[1.0, 0.0, 2.0]),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0; 6],
                &[0.0, 0.0, 0.0, f64::NAN, 0.0, 0.0],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0, 1.0, 1.0, f64::NAN, 1.0, 1.0],
                &[0.0; 6],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0, f64::INFINITY],
                &[0.0, 0.0],
                &[],
                RigidFrame::Internal
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0, f64::INFINITY, 1.0, 1.0, 1.0, 1.0],
                &[0.0; 6],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));
        assert!(matches!(
            rigid_rotation_basis(
                &[1.0e200; 6],
                &[-1.0e200, 0.0, 0.0, 1.0e200, 0.0, 0.0],
                &[],
                RigidFrame::Molecule { linear: true }
            ),
            Err(GenericPesError::InvalidInput(_))
        ));

        // Two 3D atoms (d = 6) in a periodic cell: rigid_translation_basis derives 3 translational modes,
        // leaving 1 negative and 2 positive relative modes.
        let d = 6usize;
        let masses = [1.0_f64; 6];
        let x = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut hess = vec![0.0; d * d];
        let rates = [-2.0_f64, 3.0, 4.0];
        for (axis, &k_rel) in rates.iter().enumerate() {
            let i0 = axis;
            let i1 = 3 + axis;
            hess[i0 * d + i0] = k_rel;
            hess[i1 * d + i1] = k_rel;
            hess[i0 * d + i1] = -k_rel;
            hess[i1 * d + i0] = -k_rel;
        }
        let (n_neg, n_zero) =
            inertia(&hess, &masses, &x, RigidFrame::Periodic).expect("2-atom 3D periodic inertia");
        assert_eq!(n_neg, 1);
        assert_eq!(n_zero, 0);
        // For a molecule, non-zero curvature in the rotational subspace violates Schur separation.
        let mol_err = inertia(&hess, &masses, &x, RigidFrame::Molecule { linear: true })
            .expect_err("rotational modes above internal curvature must be refused");
        assert!(matches!(mol_err, GenericPesError::SpectralExclusion(_)));
    }

    #[test]
    fn degenerate_or_mismatched_molecular_rotation_basis_is_refused() {
        let masses = [1.0_f64; 9];
        let hess = vec![0.0; 9 * 9];

        // Collinear geometry declared nonlinear (keeps 2 rotations, expected 3).
        let collinear = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let trans =
            rigid_translation_basis(&masses, &collinear, RigidFrame::Molecule { linear: false })
                .expect("translations");
        let err = rigid_rotation_basis(
            &masses,
            &collinear,
            &trans,
            RigidFrame::Molecule { linear: false },
        )
        .expect_err("collinear declared nonlinear must fail");
        assert!(matches!(err, GenericPesError::DegenerateRotationBasis(_)));
        assert!(matches!(
            inertia(
                &hess,
                &masses,
                &collinear,
                RigidFrame::Molecule { linear: false }
            ),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));
        assert!(matches!(
            stable_saddle_frequencies(
                &hess,
                &masses,
                &collinear,
                RigidFrame::Molecule { linear: false }
            ),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));

        // Bent geometry declared linear (keeps 3 rotations, expected 2).
        let bent = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let trans_bent =
            rigid_translation_basis(&masses, &bent, RigidFrame::Molecule { linear: true })
                .expect("translations");
        let err_bent = rigid_rotation_basis(
            &masses,
            &bent,
            &trans_bent,
            RigidFrame::Molecule { linear: true },
        )
        .expect_err("bent declared linear must fail");
        assert!(matches!(
            err_bent,
            GenericPesError::DegenerateRotationBasis(_)
        ));
        assert!(matches!(
            inertia(&hess, &masses, &bent, RigidFrame::Molecule { linear: true }),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));
        assert!(matches!(
            stable_saddle_frequencies(&hess, &masses, &bent, RigidFrame::Molecule { linear: true }),
            Err(GenericPesError::DegenerateRotationBasis(_))
        ));

        // Coincident atoms (keeps 0 rotations, expected 2 or 3).
        let coincident = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
        for linear in [true, false] {
            let frame = RigidFrame::Molecule { linear };
            let trans_coinc =
                rigid_translation_basis(&masses, &coincident, frame).expect("translations");
            let err_coinc = rigid_rotation_basis(&masses, &coincident, &trans_coinc, frame)
                .expect_err("coincident atoms must fail");
            assert!(matches!(
                err_coinc,
                GenericPesError::DegenerateRotationBasis(_)
            ));
            assert!(matches!(
                inertia(&hess, &masses, &coincident, frame),
                Err(GenericPesError::DegenerateRotationBasis(_))
            ));
            assert!(matches!(
                stable_saddle_frequencies(&hess, &masses, &coincident, frame),
                Err(GenericPesError::DegenerateRotationBasis(_))
            ));
        }
    }

    #[test]
    fn checked_positive_log_refuses_zero_and_negative_values() {
        assert!(matches!(
            checked_log_positive(0.0, "zero test"),
            Err(RateError::Numerical(_))
        ));
        assert!(matches!(
            checked_log_positive(-1.0, "negative test"),
            Err(RateError::Numerical(_))
        ));
        assert_eq!(
            checked_log_positive(1.0, "positive test").expect("positive logarithm"),
            0.0
        );
    }

    #[test]
    fn rotational_noise_in_three_d_inertia_uses_certified_gap_or_refuses() {
        let d = 6usize;
        let masses = [1.0_f64; 6];
        let x = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let frame = RigidFrame::Molecule { linear: true };
        let build_hess = |rot1: f64, rot2: f64| -> Vec<f64> {
            let mut hess = vec![0.0; d * d];
            for (axis, k_rel) in [(-2.0_f64), rot1, rot2].into_iter().enumerate() {
                let i0 = axis;
                let i1 = 3 + axis;
                hess[i0 * d + i0] = k_rel;
                hess[i1 * d + i1] = k_rel;
                hess[i0 * d + i1] = -k_rel;
                hess[i1 * d + i0] = -k_rel;
            }
            hess
        };
        let build_offdiag_hess = |c1: f64, c2: f64| -> Vec<f64> {
            let mut hess = build_hess(0.0, 0.0);
            for (axis, coup) in [(1usize, c1), (2usize, c2)] {
                let ix0 = 0usize;
                let ix1 = 3usize;
                let ia0 = axis;
                let ia1 = 3 + axis;
                for (r, s, sign) in [
                    (ix0, ia0, 1.0),
                    (ix1, ia1, 1.0),
                    (ix0, ia1, -1.0),
                    (ix1, ia0, -1.0),
                ] {
                    hess[r * d + s] = sign * coup;
                    hess[s * d + r] = sign * coup;
                }
            }
            hess
        };
        // Exact or roundoff-scale rotational zeros and quadratically coupled
        // off-diagonal rotational residuals are certified by `roundoff + eigen_error`.
        for hess in [
            build_hess(0.0, 0.0),
            build_hess(1.0e-16, -1.0e-16),
            build_offdiag_hess(1.0e-9, 1.0e-9),
            build_offdiag_hess(-1.0e-9, 1.0e-9),
            build_offdiag_hess(1.0e-6, -1.0e-6),
        ] {
            let (n_neg, n_zero) = inertia(&hess, &masses, &x, frame)
                .unwrap_or_else(|e| panic!("certified rotational zero mode failed: {e}"));
            assert_eq!((n_neg, n_zero), (1, 2));
            let freqs = stable_saddle_frequencies(&hess, &masses, &x, frame)
                .expect("stable saddle frequencies with certified rotational zero modes");
            assert!(freqs.is_empty(), "unexpected frequencies: {freqs:?}");
        }
        // Genuine soft curvatures in the rotational subspace exceed the derived
        // zero-mode bound and must refuse with SpectralExclusion rather than be
        // silently projected out as zero modes.
        for (r1, r2) in [
            (1.0e-9, 1.0e-9),
            (1.0e-6, -1.0e-6),
            (1.0e-4, -1.0e-4),
            (0.01, 0.01),
            (0.02, 0.02),
            (0.03, 0.03),
            (0.05, 0.05),
            (0.06, -0.06),
            (0.1, -0.1),
            (0.01, 0.0),
            (1.0, 0.0),
            (1.9, 1.9),
            (4.0, 4.0),
            (5.0, -5.0),
        ] {
            let unresolved = build_hess(r1, r2);
            let err = inertia(&unresolved, &masses, &x, frame)
                .expect_err("soft rotational curvature must be refused without silent zeroing");
            assert!(matches!(err, GenericPesError::SpectralExclusion(_)));
            let freq_err = stable_saddle_frequencies(&unresolved, &masses, &x, frame)
                .expect_err("soft rotational curvature must be refused in saddle frequencies");
            assert!(matches!(freq_err, GenericPesError::SpectralExclusion(_)));
        }
        // Off-diagonal coupling exceeding internal curvature violates Schur separation
        // and must also refuse with SpectralExclusion rather than falling through to roundoff.
        for (c1, c2) in [(3.0, 0.0), (5.0, 5.0)] {
            let unseparated = build_offdiag_hess(c1, c2);
            let err = inertia(&unseparated, &masses, &x, frame)
                .expect_err("unseparated rotational coupling must be refused");
            assert!(matches!(err, GenericPesError::SpectralExclusion(_)));
            let freq_err = stable_saddle_frequencies(&unseparated, &masses, &x, frame).expect_err(
                "unseparated rotational coupling must be refused in saddle frequencies",
            );
            assert!(matches!(freq_err, GenericPesError::SpectralExclusion(_)));
        }
        // Direct certified_zero_floor tests for exact Schur Temple-Kato formula and boundary conditions.
        let u0 = vec![1.0, 0.0, 0.0];
        let u1 = vec![0.0, 1.0, 0.0];
        let rot_basis_2 = vec![u0.clone(), u1];
        let mut hw3 = vec![0.0_f64; 9];
        // Off-diagonal coupling between u0 (col 0) and internal mode (col 2) with residual 0.1
        hw3[6] = 0.1;
        hw3[2] = 0.1;
        hw3[8] = 2.0;
        let evs3 = [0.004, 0.005, 2.0];
        let order3 = [0usize, 1, 2];
        let roundoff3 = relative_zero_tolerance(2.0, 3);
        let expected_error = 2.0 * 0.1 * 0.1 / (2.0 - 0.1);
        let floor3 = certified_zero_floor(&hw3, &evs3, &order3, 0, &rot_basis_2)
            .expect("certified Temple-Kato floor");
        assert!(
            (floor3 - (roundoff3 + expected_error)).abs() <= 1.0e-15,
            "floor {floor3} vs expected {}",
            roundoff3 + expected_error
        );
        // Equality boundaries: rot_ev == floor must succeed; rot_residual == internal_ev or rot_ev == internal_ev must refuse.
        let evs_eq_floor = [0.0, floor3, 2.0];
        assert_eq!(
            certified_zero_floor(&hw3, &evs_eq_floor, &order3, 0, &rot_basis_2)
                .expect("rot_ev == floor is certified"),
            floor3
        );
        let evs_eq_internal = [0.0, 2.0, 2.0];
        assert!(matches!(
            certified_zero_floor(&hw3, &evs_eq_internal, &order3, 0, &rot_basis_2),
            Err(GenericPesError::SpectralExclusion(_))
        ));
        let mut hw3_eq_res = vec![0.0_f64; 9];
        hw3_eq_res[6] = 2.0;
        hw3_eq_res[2] = 2.0;
        hw3_eq_res[8] = 2.0;
        assert!(matches!(
            certified_zero_floor(&hw3_eq_res, &[0.0, 0.0, 2.0], &order3, 0, &rot_basis_2),
            Err(GenericPesError::SpectralExclusion(_))
        ));
        // A residual at or above the internal curvature with the rotational eigenvalue
        // below it: the Rayleigh quotient is resolved, so only the separation
        // guard stands between this spectrum and a zero floor of `roundoff`.
        let mut hw3_wide_res = vec![0.0_f64; 9];
        hw3_wide_res[8] = 3.0;
        for internal in [2.0, 3.0] {
            assert!(matches!(
                certified_zero_floor(
                    &hw3_wide_res,
                    &[0.0, internal, 3.0],
                    &order3,
                    0,
                    &[vec![0.0, 0.0, 1.0]]
                ),
                Err(GenericPesError::SpectralExclusion(_))
            ));
        }
        // No internal modes remaining (external + k_rot >= d) must refuse.
        assert!(matches!(
            certified_zero_floor(&hw3, &evs3, &order3, 1, &rot_basis_2),
            Err(GenericPesError::SpectralExclusion(_))
        ));
    }

    struct Bifurcated;

    impl Pes for Bifurcated {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for geometry in 0..n_geom {
                let q = x[geometry * n_dof];
                energy[geometry] = -50.0 * q * q;
                if deriv >= 2 {
                    hessian[geometry * n_dof * n_dof] = -100.0;
                }
            }
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }

    #[test]
    fn below_crossover_score_refuses_a_bifurcated_hill_matrix() {
        let orbit = Orbit {
            coeff: vec![0.0, 0.0],
            k: 2,
            beta: 4.0,
        };
        let mut pes = Bifurcated;
        let result = score(&mut pes, &orbit, &[1.0], 0.0, &[]);
        match result {
            Err(RateError::Index { expected: 1, found }) if found != 1 => {}
            Err(error) => panic!("bifurcated score returned {error}"),
            Ok(_) => panic!("bifurcated score was certified"),
        }
    }

    /// The transmission of [`uniform_kappa`] at `u = T/T_c`: the whole energy
    /// axis gives `(π/u)/sin(π/u)`, the part below the reactant is a
    /// geometric series.
    fn closed_uniform(u: f64, beta_v: f64) -> f64 {
        let whole = (PI / u) / (PI / u).sin();
        let below: f64 = (1..60)
            .map(|k| {
                let rate = f64::from(k) * u - 1.0;
                let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
                sign * (-rate * beta_v).exp() / rate
            })
            .sum();
        (whole - below).ln()
    }

    #[test]
    fn rate_sweep_keeps_the_rows_beside_an_orbit_of_another_index() {
        let at = |q: f64| Station {
            x: vec![q, 0.0],
            masses: vec![1.0, 1.0],
        };
        let crossover = 2.0_f64.sqrt() / (2.0 * PI * KB_HARTREE);
        // The second coordinate is bound along the small orbits only.
        let temperatures = [0.5, 1.5, 0.995].map(|ratio| ratio * crossover);
        let sweep = rate_sweep(
            &mut BifurcatingEckart,
            &at(0.0),
            &[at(-12.0)],
            &temperatures,
            RigidFrame::Internal,
        )
        .expect("sweep");
        assert!((sweep.omega - 2.0_f64.sqrt()).abs() < 1.0e-14);
        assert!((sweep.crossover_k - crossover).abs() < 1.0e-9 * crossover);
        assert!((sweep.barrier - 1.0).abs() < 1.0e-9);
        assert_eq!(sweep.stable, [1.0]);
        let [above, small, large] = &sweep.points[..] else {
            panic!("{:?}", sweep.points);
        };
        assert_eq!(
            [above.regime, small.regime, large.regime],
            ["above", "below", "below"]
        );
        assert!(above.log_kappa.is_some() && small.log_kappa.is_some());
        assert!(large.log_kappa.is_none() && large.uncertainty.is_none() && !large.certified);
        assert!(
            matches!(large.error, Some(RateError::Index { expected: 1, found }) if found > 1),
            "{large:?}"
        );
    }

    /// `−½x² + 0.9y² + 0.3x²y − 0.2xy² + ¼x⁴`.
    struct Coupled;

    impl Pes for Coupled {
        fn evaluate(&mut self, x: &[f64], _n_geom: usize, _n_dof: usize, _deriv: u8) -> PesOut {
            let mut out = PesOut {
                energy: Vec::new(),
                gradient: Vec::new(),
                hessian: Vec::new(),
            };
            for q in x.chunks_exact(2) {
                let (x, y) = (q[0], q[1]);
                out.energy.push(
                    -0.5 * x * x + 0.9 * y * y + 0.3 * x * x * y - 0.2 * x * y * y
                        + 0.25 * x.powi(4),
                );
                out.gradient.extend([
                    -x + 0.6 * x * y - 0.2 * y * y + x.powi(3),
                    1.8 * y + 0.3 * x * x - 0.4 * x * y,
                ]);
                let mixed = 0.6 * x - 0.4 * y;
                out.hessian
                    .extend([-1.0 + 0.6 * y + 3.0 * x * x, mixed, mixed, 1.8 - 0.4 * x]);
            }
            out
        }
    }

    #[test]
    fn the_newton_matrix_is_the_derivative_of_the_gradient() {
        let masses = [1.0, 3.7];
        let orbit = Orbit {
            coeff: vec![0.1, -0.05, 0.9, 0.3, 0.07, 0.11, -0.04, 0.02],
            k: 4,
            beta: 7.3,
        };
        let order = orbit.coeff.len();
        let here = Linearised::new(&mut Coupled, orbit.clone(), &masses).expect("orbit");
        let h = 1.0e-4;
        let slope = |step: &[f64], stretch: f64| -> Vec<f64> {
            let [up, down] = [h, -h].map(|length| {
                let moved = orbit.moved(&masses, step, stretch, length);
                Linearised::new(&mut Coupled, moved, &masses)
                    .expect("moved orbit")
                    .gradient
            });
            up.iter()
                .zip(&down)
                .map(|(u, d)| (u - d) / (2.0 * h))
                .collect()
        };
        for column in 0..order {
            let mut step = vec![0.0; order];
            step[column] = 1.0;
            for (row, expected) in slope(&step, 0.0).iter().enumerate() {
                let found = here.hessian[row * order + column];
                assert!(
                    (found - expected).abs() < 1.0e-7,
                    "{row} {column}: {found} {expected}"
                );
            }
        }
        for (found, expected) in here.pull.iter().zip(slope(&vec![0.0; order], 1.0)) {
            assert!(
                (found - expected).abs() < 1.0e-7,
                "period: {found} {expected}"
            );
        }
    }

    #[test]
    fn a_point_with_a_force_is_not_a_saddle_or_a_minimum() {
        let at = |q: f64| Station {
            x: vec![q],
            masses: vec![1.0],
        };
        for (saddle, minimum, named) in [(1.0e-4, -12.0, "the saddle"), (0.0, -5.0, "minimum 1")] {
            let refused = rate(
                &mut Eckart,
                &at(saddle),
                &[at(minimum)],
                &[300.0],
                RigidFrame::Internal,
            );
            assert!(
                matches!(&refused, Err(GenericPesError::InvalidInput(message))
                    if message.starts_with(named) && message.contains("not a stationary point")),
                "{refused:?}"
            );
        }
    }
}
